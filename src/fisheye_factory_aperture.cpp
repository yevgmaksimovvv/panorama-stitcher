#include "fisheye_factory_aperture.hpp"
#include "panorama/native_image_geometry.hpp"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <vector>

namespace panorama::fisheye_cli {
namespace {
// A monochromatic scene still illuminates the sensor. One and the same
// channel must exceed the rim detector's black level across the whole patch.
bool acquired_patch(const RgbImage &image,Point2d centre,double radius) {
    const auto left=int(std::floor(centre.x-radius)),right=int(std::ceil(centre.x+radius));
    const auto top=int(std::floor(centre.y-radius)),bottom=int(std::ceil(centre.y+radius));
    if (left<0 || top<0 || right>=int(image.width) || bottom>=int(image.height)) return false;
    std::array<std::uint8_t,3> lowest{255,255,255};
    for (int y=top;y<=bottom;++y) for (int x=left;x<=right;++x) {
        const auto p=3*(std::size_t(y)*image.width+std::size_t(x));
        for (std::size_t c=0;c<3;++c) lowest[c]=std::min(lowest[c],image.pixels[p+c]);
    }
    return std::ranges::max(lowest)>fisheye_rim_black_level_limit;
}

// Intersect a native scanline with the inward half-planes of a CCW hull.
// Convexity ensures that the whole interval lies between observed points.
void clip_row(const std::vector<cv::Point2f> &hull,double y,double inset,double &left,double &right) {
    for (std::size_t i=0;i<hull.size() && left<=right;++i) {
        const auto a=hull[i],b=hull[(i+1)%hull.size()];
        const double dx=b.x-a.x,dy=b.y-a.y;
        const double bound=dx*(y-a.y)-inset*std::hypot(dx,dy);
        if (dy>0.) right=std::min(right,a.x+bound/dy);
        else if (dy<0.) left=std::max(left,a.x+bound/dy);
        else if (bound<0.) {left=1.;right=0.;}
    }
}
}

FactoryInnerDisk measure_factory_inner_disk(const RgbImage &image,const FisheyeApertureReview &rims,
                                            std::size_t sensor,Point2d optical,double peer_cap) {
    FactoryInnerDisk result;
    result.sensor=sensor;
    result.centre=optical;
    result.peer_radius_bound=peer_cap;
    const auto step=rims.step;
    if (!image.width || !image.height || image.pixels.size()!=3*checked_area(image.width,image.height) ||
        !std::isfinite(step) || step<1. || !std::isfinite(peer_cap) || !(peer_cap>0.) ||
        !(optical.x>=0 && optical.x<image.width && optical.y>=0 && optical.y<image.height))
        return result;
    const Point2d middle{(image.width-1)*.5,(image.height-1)*.5};
    std::array<std::vector<cv::Point2f>,2> witnesses;
    for (const auto &rim:rims.observations) {
        if (rim.state!=FisheyeRimState::rim) continue;
        auto &fold=result.folds[rim.held_out];
        ++fold.rim_observations;
        if (!(rim.fit_error>=0. && rim.fit_error<=3.*step)) continue;
        const double x=rim.pixel.x-middle.x,y=rim.pixel.y-middle.y;
        const auto length=std::hypot(x,y);
        for (double radial=length-2.*step;radial>0.;radial-=step) {
            const Point2d sample{middle.x+radial*x/length,middle.y+radial*y/length};
            if (!acquired_patch(image,sample,step)) continue;
            witnesses[rim.held_out].emplace_back(float(sample.x),float(sample.y));
            ++fold.anchors_by_quadrant.at(rim.angle/90);
            break;
        }
    }
    std::array<std::vector<cv::Point2f>,2> hulls;
    for (std::size_t i=0;i<2;++i) {
        auto &fold=result.folds[i];
        if (std::ranges::min(fold.anchors_by_quadrant)<2) return result;
        auto &hull=hulls[i];
        cv::convexHull(witnesses[i],hull);
        if(hull.size()<3) return result;
        fold.hull_radius=cv::pointPolygonTest(hull,cv::Point2f(float(optical.x),float(optical.y)),true);
    }
    // Choose once on training. A smaller validation hull refuses the
    // proposal, rather than choosing a new radius on validation data.
    result.usable_radius=std::min(result.folds[0].hull_radius-2.*step,peer_cap);
    if (!(result.usable_radius>step) || result.folds[1].hull_radius<result.usable_radius+step) {
        result.decision="heldout_hull_does_not_enclose_disk";
        return result;
    }
    for (const auto &rim:rims.observations)
        if (rim.state==FisheyeRimState::rim &&
            std::hypot(rim.pixel.x-optical.x,rim.pixel.y-optical.y)>=result.usable_radius+step)
            ++result.folds[rim.held_out].supported_radius;
    for (const auto &fold:result.folds)
        if (fold.supported_radius<NativeImageGeometryConfig{}.minimum_match_fraction*fold.rim_observations) {
            result.decision="contradictory_radial_bounds";
            return result;
        }
    // Both fields identify the certified disk. The unobserved outer rim
    // is never exposed to code that extends an aperture towards its edge.
    result.disk=CircularFisheyeAperture{optical,result.usable_radius,result.usable_radius};
    // The disk certifies central support. Retain the extra observed arcs so
    // calibrated directions with texture remain available for independent matching.
    result.native_rows.resize(image.height);
    for (std::size_t y=0;y<image.height;++y) {
        const double dy=double(y)-optical.y;
        if (std::abs(dy)>peer_cap) continue;
        const auto dx=std::sqrt(std::max(0.,peer_cap*peer_cap-dy*dy));
        double left=std::max(0.,optical.x-dx),right=std::min(double(image.width-1),optical.x+dx);
        for (const auto &hull:hulls) clip_row(hull,double(y),step,left,right);
        if (std::ceil(left)>std::floor(right)) continue;
        auto &row=result.native_rows[y];
        row={std::size_t(std::ceil(left)),std::size_t(std::floor(right))};
        result.supported_centres+=row.last-row.first+1;
    }
    result.decision="independently_enclosed_inner_disk";
    return result;
}

void write_factory_inner_disk(const std::filesystem::path &file,const FactoryInnerDisk &proof) {
    std::ofstream out(file);
    out<<std::setprecision(17)<<"{\"sensor\":"<<proof.sensor<<",\"decision\":\""<<proof.decision
       <<"\",\"centre\":["<<proof.centre.x<<','<<proof.centre.y<<"],\"peer_radius_bound\":"<<proof.peer_radius_bound
       <<",\"proposed_radius\":"<<proof.usable_radius<<",\"used\":"<<std::boolalpha<<proof.disk.has_value()<<",\"folds\":[";
    for (std::size_t i=0;i<proof.folds.size();++i) {
        const auto &fold=proof.folds[i];
        out<<(i?",":"")<<"{\"role\":\""<<(i?"validation":"training")<<"\",\"hull_radius\":"<<fold.hull_radius
           <<",\"rim_observations\":"<<fold.rim_observations<<",\"supporting_radial_bounds\":"<<fold.supported_radius
           <<",\"lit_anchors_per_quadrant\":[";
        for (std::size_t q=0;q<4;++q) out<<(q?",":"")<<fold.anchors_by_quadrant[q];
        out<<"]}";
    }
    out<<"],\"verified_native_centres\":"<<proof.supported_centres;
    if (proof.disk) out<<",\"native_rows\":\"factory-inner-aperture-rows.csv\"";
    out<<"}\n";
    out.close();
    if (!out) throw std::runtime_error("Could not save independent aperture evidence");
    if (proof.disk) {
        std::ofstream rows(file.parent_path()/"factory-inner-aperture-rows.csv");
        rows<<"native_y,first_x,last_x\n";
        for (std::size_t y=0;y<proof.native_rows.size();++y) {
            const auto &r=proof.native_rows[y];
            if (r.first<=r.last) rows<<y<<','<<r.first<<','<<r.last<<'\n';
        }
        rows.close();
        if (!rows) throw std::runtime_error("Could not save measured native aperture rows");
    }
}
}
