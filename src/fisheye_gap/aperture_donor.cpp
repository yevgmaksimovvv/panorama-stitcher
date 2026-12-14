#include "planar_donor.hpp"
#include "../fisheye_mixed_export.hpp"
#include "panorama/codecs.hpp"
#include "panorama/resampling.hpp"

#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace panorama::fisheye_cli {
namespace {
using Json=nlohmann::json;

bool needs_inner_support(const PlanarDonorView &view) {
    // Don't override a measured circle, full sensor, inset or row constraint.
    return view.model.optical_to_reference && view.model.projection!=FisheyeProjection::rectilinear &&
           (!view.aperture_measured || !view.aperture.regions.empty()) &&
           !view.aperture.circle && !view.aperture.rectangular_inset && view.aperture.native_rows.empty();
}

// Low code alone is not proof of an optical boundary. Estimate a conservative
// *candidate* disk within both convex hulls of disjoint illuminated patches.
// No peer photo, extrapolated outer rim or camera-model-specific constants.
// Internal obstructions can violate convexity: never certify this as an aperture.
std::optional<CircularFisheyeAperture> candidate_disk(const RgbImage &source,Json &stats) {
    const auto side=std::min(source.width,source.height);
    if (side<16) return {};
    const double step=std::max(1.,side/1024.);
    const int r=int(std::ceil(step)),pitch=2*r+1;
    const cv::Point2f centre(.5f*float(source.width-1),.5f*float(source.height-1));
    std::array<std::vector<cv::Point2f>,2> dots;
    for (int y=r;y+r<int(source.height);y+=pitch)
        for (int x=r;x+r<int(source.width);x+=pitch)
            if (illuminated_fisheye_footprint(source,{double(x),double(y)},r))
                dots[(x/pitch+y/pitch)%2].emplace_back(float(x),float(y));

    double radius=.5*double(side-1);
    stats["patches"]={dots[0].size(),dots[1].size()};
    for (const auto &fold:dots) {
        if (fold.size()<3) return {};
        std::vector<cv::Point2f> hull;
        cv::convexHull(fold,hull);
        if (hull.size()<3) return {};
        const auto bound=cv::pointPolygonTest(hull,centre,true);
        stats["bounds"].push_back(bound);
        radius=std::min(radius,bound);
    }
    radius-=relative_rim_exterior_steps*step;
    if (!(radius>step)) return {};
    stats["candidate_radius_px"]=radius;
    return CircularFisheyeAperture{{centre.x,centre.y},radius,radius};
}
} // namespace

void write_aperture_donor_preview(const std::filesystem::path &result,std::span<const PlanarDonorView> views) {
    if (views.size()>254 || std::ranges::none_of(views,needs_inner_support)) return;
    const auto native=result/"panorama.png";
    const auto strict=cv::imread(native.string(),cv::IMREAD_UNCHANGED);
    const auto diagnosis=cv::imread((result/"coverage-diagnosis.png").string(),cv::IMREAD_COLOR);
    if (strict.empty() || strict.type()!=CV_8UC4 || diagnosis.size()!=strict.size() ||
        strict.cols!=2*strict.rows) throw std::runtime_error("Mismatched sensor review grids");
    // Only the inside_sensor_without_verified_aperture_sample class is eligible.
    cv::Mat eligible,alpha;
    cv::inRange(diagnosis,cv::Scalar(0,161,235),cv::Scalar(0,161,235),eligible);
    cv::extractChannel(strict,alpha,3);
    eligible&=(alpha==0);
    if (!cv::countNonZero(eligible)) return;
    cv::Mat labels=cv::Mat::zeros(strict.size(),CV_8U),preview=strict.clone();
    cv::Mat best=cv::Mat::zeros(strict.size(),CV_32F);
    Json attempts=Json::array(),sources=Json::array();
    for (std::size_t i=0;i<views.size();++i) {
        const auto &view=views[i];
        if (!needs_inner_support(view)) continue;
        if (file_sha256(view.original)!=view.sha256)
            throw std::runtime_error("Sensor support original changed");
        const auto image=read_rgb8(view.original,maximum_resampling_source_pixels);
        if (image.width!=view.aperture.width || image.height!=view.aperture.height)
            throw std::runtime_error("Sensor support dimensions changed");
        Json stats{{"source_code",i+1}};
        const auto disk=candidate_disk(image,stats);
        attempts.push_back(std::move(stats));
        if (!disk) continue;
        const auto &m=*view.model.optical_to_reference;
        const auto sensor=view.model.sensor();
        const auto work=view.model.working;
        for (int y=0;y<strict.rows;++y) for (int x=0;x<strict.cols;++x) {
            if (!eligible.at<unsigned char>(y,x)) continue;
            const auto v=equirectangular_direction({double(x),double(y)},strict.cols,strict.rows);
            const Direction3d local{m[0]*v.x+m[3]*v.y+m[6]*v.z,m[1]*v.x+m[4]*v.y+m[7]*v.z,
                                    m[2]*v.x+m[5]*v.y+m[8]*v.z};
            // Prefer a front-facing source closest to its central ray.
            auto &score=best.at<float>(y,x);
            if (!(local.z>score)) continue;
            const auto p=sensor.coordinate(local);
            if (!p) continue;
            const Point2d at{(p->x+.5)*image.width/work.width-.5,(p->y+.5)*image.height/work.height-.5};
            if (!disk->contains_interpolation_taps(at) ||
                (view.aperture_measured && view.aperture.contains_interpolation_taps(at))) continue;
            preview.at<cv::Vec4b>(y,x)=sample_donor_bgra(image,at);
            score=float(local.z);
            labels.at<unsigned char>(y,x)=static_cast<unsigned char>(i+1);
        }
    }
    const auto count=cv::countNonZero(labels);
    const auto active=labels!=0;
    if (cv::countNonZero(active&~eligible) || cv::norm(strict,preview,cv::NORM_INF,labels==0)!=0.)
        throw std::runtime_error("Sensor preview changed protected RGBA");
    // Do not hand out an apparently complete sphere from uncertain support.
    const bool partial=count>0 && count<cv::countNonZero(alpha==0);
    const auto imagePath=result/"aperture-donor-preview.png",labelsPath=result/"aperture-donor-labels.png";
    if (partial) {
        std::array<std::size_t,256> histogram{};
        for (const auto code:cv::Mat_<std::uint8_t>(labels)) ++histogram[code];
        for (std::size_t i=0;i<views.size();++i) if (histogram[i+1])
            sources.push_back({{"code",i+1},{"original",views[i].original.string()},
                {"sha256",views[i].sha256},{"pixels",histogram[i+1]}});
        if (!cv::imwrite(imagePath.string(),preview) || !cv::imwrite(labelsPath.string(),labels))
            throw std::runtime_error("Cannot encode sensor donor preview");
    }
    const Json report{{"schema","panorama-aperture-original-candidate-v1"},
        {"status",partial?"partial_original_rgb_aperture_unverified":
            count?"withheld_complete_unverified_raster":"no_supported_inner_disk_candidate"},
        {"strict_sha256",file_sha256(native)},{"candidate_pixels",partial?count:0},
        {"proposed_pixels",count},{"sources",sources},{"attempts",attempts},
        {"automatic_verified_publication",false},{"synthetic_pixels",0},
        {"image_sha256",partial?Json(file_sha256(imagePath)):Json(nullptr)},
        {"labels_sha256",partial?Json(file_sha256(labelsPath)):Json(nullptr)}};
    std::ofstream output(result/"aperture-donor-review.json");
    output<<report.dump(2)<<'\n';
    output.close();
    if (!output) throw std::runtime_error("Cannot write sensor donor report");
}
} // namespace panorama::fisheye_cli
