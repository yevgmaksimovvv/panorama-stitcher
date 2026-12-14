#include "planar_donor.hpp"
#include "sphere_gap.hpp"
#include "../fisheye_mixed_export.hpp"
#include "panorama/codecs.hpp"
#include "panorama/resampling.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <map>
#include <numbers>
#include <set>
#include <stdexcept>

namespace panorama::fisheye_cli {
namespace {
using Json=nlohmann::json;
using Point=cv::Point2d;
using Ray=cv::Vec3d;
using Matrix=cv::Matx33d;

constexpr double chart_side=800.,center=(chart_side-1.)/2.;
const double focal=center/std::tan(50.*std::numbers::pi/180.);
constexpr double inlier_pixels=3.;
constexpr std::size_t minimum_matches=8;

Ray as_ray(Direction3d ray) { return {ray.x,ray.y,ray.z}; }

struct Chart {
    Ray forward,right,down;
    explicit Chart(Ray center_ray) : forward(cv::normalize(center_ray)) {
        const Ray up=std::abs(forward[1])>.99 ? Ray(0,0,1) : Ray(0,1,0);
        right=cv::normalize(up.cross(forward));
        down=forward.cross(right);
    }
    Ray local(Ray ray) const { return {right.dot(ray),down.dot(ray),forward.dot(ray)}; }
};

std::optional<Point> chart_point(Ray ray) {
    if (!(ray[2]>0.)) return {};
    const Point p(center+focal*ray[0]/ray[2],center+focal*ray[1]/ray[2]);
    if (p.x>=0. && p.x<chart_side && p.y>=0. && p.y<chart_side) return p;
    return {};
}

Direction3d chart_ray(Point p) {
    return {(p.x-center)/focal,(p.y-center)/focal,1.};
}

Point2d native_point(Point2d work,const PlanarDonorView &view) {
    return {(work.x+.5)*view.aperture.width/view.model.working.width-.5,
            (work.y+.5)*view.aperture.height/view.model.working.height-.5};
}

bool observed_taps(const cv::Mat &strict,Point2d p) {
    const auto x=int(std::floor(p.x)),y=int(std::floor(p.y));
    if (y<0 || y+1>=strict.rows) return false;
    for (int dy=0;dy<=1;++dy)
        for (int dx=0;dx<=1;++dx)
            if (strict.at<cv::Vec4b>(y+dy,(x+dx+strict.cols)%strict.cols)[3]!=255) return false;
    return true;
}

double median(std::vector<double> values) {
    auto middle=values.begin()+values.size()/2;
    std::ranges::nth_element(values,middle);
    const auto lower=values.size()%2 ? *middle : *std::max_element(values.begin(),middle);
    return .5*(lower+*middle);
}

std::optional<MixedOpticsCamera> donor_model(const PlanarDonorView &donor,std::span<const PlanarDonorView> views) {
    std::array<std::vector<double>,4> values;
    for (const auto &view:views) {
        const auto &m=view.model;
        if (!view.aperture_measured || !m.optical_to_reference || m.projection!=donor.model.projection ||
            m.working.width!=donor.model.working.width || m.working.height!=donor.model.working.height) continue;
        values[0].push_back(m.focal);
        values[1].push_back(m.cubic);
        values[2].push_back(m.centre.x);
        values[3].push_back(m.centre.y);
    }
    if (values[0].size()<3) return {};
    return MixedOpticsCamera{donor.model.working,median(values[0]),median(values[1]),
        {median(values[2]),median(values[3])},std::nullopt,donor.model.projection};
}

struct Evidence {
    Point donor,world;
    std::size_t source,fold;
    double optical_z;
};

std::array<std::vector<Evidence>,2> collect_claims(std::size_t index,const MixedOpticsCamera &optics,
    std::span<const PlanarDonorView> views,std::span<const SeriesFitMatch> matches,const Chart &chart,
    const cv::Mat &strict,bool prefer_frontal) {
    std::map<std::pair<int,int>,std::vector<Evidence>> tracks;
    const auto donor=optics.sensor();
    for (const auto &claim:matches) {
        if (claim.source!=index && claim.target!=index) continue;
        const bool first=claim.source==index;
        const auto sibling=first?claim.target:claim.source;
        const auto &other=views[sibling];
        if (!other.model.optical_to_reference || !other.aperture_measured) continue;
        const auto p=first?claim.points.left:claim.points.right;
        const auto q=first?claim.points.right:claim.points.left;
        const auto native=native_point(p,views[index]);
        if (!views[index].aperture.contains_interpolation_taps(native) ||
            !other.aperture.contains_interpolation_taps(native_point(q,other))) continue;
        const auto a=donor.direction(p),b=other.model.sensor().direction(q);
        if (!a || !b) continue;
        const auto p_chart=chart_point(as_ray(*a));
        const auto world=Matrix(other.model.optical_to_reference->data())*as_ray(*b);
        const auto q_chart=chart_point(chart.local(world));
        if (!p_chart || !q_chart || !observed_taps(strict,equirectangular_coordinate(
            {world[0],world[1],world[2]},strict.cols,strict.rows))) continue;
        constexpr int tile=80,margin=10;
        const int col=int(q_chart->x),row=int(q_chart->y);
        if (col%tile<margin || row%tile<margin || col%tile>=tile-margin || row%tile>=tile-margin) continue;
        tracks[{int(native.x)/8,int(native.y)/8}].push_back({*p_chart,*q_chart,sibling,
            std::size_t((col/tile+row/tile)%2),b->z});
    }
    std::array<std::vector<Evidence>,2> folds;
    for (const auto &[cell,track]:tracks) {
        const auto &first=track.front();
        if (std::ranges::any_of(track,[&](const auto &entry){return entry.fold!=first.fold;})) continue;
        if (prefer_frontal) {
            // Different virtual charts can rediscover this patch. Prefer the least
            // oblique physical observation, not the first entry in the ledger.
            const auto best=std::ranges::min_element(track,{},[](const Evidence& e){
                return std::tuple(-e.optical_z,e.donor.x,e.donor.y,e.world.x,e.world.y,e.source);
            });
            folds[first.fold].push_back(*best);
        } else folds[first.fold].push_back(first);
    }
    return folds;
}

std::optional<Point> project(const Matrix &transform,Point p) {
    const auto q=transform*Ray(p.x,p.y,1.);
    if (std::abs(q[2])<1.e-9) return {};
    const Point out(q[0]/q[2],q[1]/q[2]);
    if (!std::isfinite(out.x) || !std::isfinite(out.y)) return {};
    return out;
}

struct Plane {
    Matrix inverse;
    std::vector<cv::Point2f> hull;
    std::size_t confirmed=0;
};

std::optional<Plane> fit_plane(std::span<const Evidence> train,std::span<const Evidence> hold) {
    if (train.size()<minimum_matches || hold.size()<minimum_matches) return {};
    std::vector<Point> first,second;
    for (const auto &pair:train) {
        first.push_back(pair.donor);
        second.push_back(pair.world);
    }
    cv::UsacParams settings;
    settings.threshold=inlier_pixels;
    settings.score=cv::SCORE_METHOD_MAGSAC;
    settings.randomGeneratorState=0;
    const auto proposal=cv::findHomography(first,second,cv::noArray(),settings);
    if (proposal.empty()) return {};
    Matrix h;
    proposal.copyTo(h);
    bool inverted=false;
    const auto inverse=h.inv(cv::DECOMP_LU,&inverted);
    if (!inverted) return {};
    const auto fits=[&](const Evidence &e) {
        const auto a=project(h,e.donor),b=project(inverse,e.world);
        return a && b && cv::norm(*a-e.world)<=inlier_pixels && cv::norm(*b-e.donor)<=inlier_pixels;
    };
    std::set<std::size_t> owners;
    std::size_t count=0;
    for (const auto &entry:hold) if (fits(entry)) {
        owners.insert(entry.source);
        ++count;
    }
    if (count<minimum_matches || 4*count<3*hold.size() || owners.size()<2) return {};
    std::vector<cv::Point2f> support,hull;
    for (const auto &entry:train) if (fits(entry)) support.emplace_back(entry.world);
    if (support.size()<minimum_matches) return {};
    cv::convexHull(support,hull);
    if (hull.size()<3) return {};
    return Plane{inverse,std::move(hull),count};
}

std::optional<Point> checked_map(const Plane &plane,Point p) {
    if (cv::pointPolygonTest(plane.hull,p,false)<0.) return {};
    const auto q=project(plane.inverse,p),x=project(plane.inverse,p+Point(1,0)),
        y=project(plane.inverse,p+Point(0,1));
    if (q && x && y && (*x-*q).cross(*y-*q)>0.) return q;
    return {};
}

}  // namespace

cv::Vec4b sample_donor_bgra(const RgbImage &source,Point2d p) {
    const auto x=std::size_t(std::floor(p.x)),y=std::size_t(std::floor(p.y));
    const auto u=p.x-x,v=p.y-y;
    cv::Vec4b color(0,0,0,255);
    for (std::size_t c=0;c<3;++c) {
        const auto at=[&](std::size_t a,std::size_t b){return source.pixels[3*(b*source.width+a)+c];};
        color[2-c]=cv::saturate_cast<std::uint8_t>(
            (1.-v)*((1.-u)*at(x,y)+u*at(x+1,y))+v*((1.-u)*at(x,y+1)+u*at(x+1,y+1)));
    }
    return color;
}

void write_planar_donor_preview(const std::filesystem::path &result,
    std::span<const PlanarDonorView> views,std::span<const SeriesFitMatch> matches,
    const std::filesystem::path& source_directory,const PlanarOverlapReview& review) {
    if (views.size()>254 || std::ranges::none_of(views,[](const auto &v){
        return v.aperture_measured && !v.model.optical_to_reference;
    })) return;
    const auto& base=source_directory.empty()?result:source_directory;
    const auto native=base/"panorama.png";
    const auto strict=cv::imread(native.string(),cv::IMREAD_UNCHANGED);
    const auto visibility=cv::imread((base/"coverage-diagnosis.png").string(),cv::IMREAD_COLOR);
    if (strict.type()!=CV_8UC4 || visibility.size()!=strict.size() || visibility.type()!=CV_8UC3)
        throw std::runtime_error("Planar donor input does not match the mixed visibility raster");
    cv::Mat uncertain,possible;
    // The audited native absence classes. Do not repair over measured RGB,
    // a known in-export donor failure, or a certified no-donor component.
    cv::inRange(visibility,cv::Scalar(168,72,130),cv::Scalar(168,72,130),uncertain);
    cv::inRange(visibility,cv::Scalar(0,161,235),cv::Scalar(0,161,235),possible);
    uncertain|=possible;
    cv::Mat alpha;
    cv::extractChannel(strict,alpha,3);
    const cv::Mat eligible=uncertain&(alpha==0);
    auto preview=strict.clone();
    cv::Mat labels=cv::Mat::zeros(strict.size(),CV_8U);
    Json attempts=Json::array(),sources=Json::array();
    const auto gaps=missing::sphereHoles(eligible);
    for (std::size_t i=0;i<views.size();++i) {
        const auto &view=views[i];
        if (view.model.optical_to_reference || !view.aperture_measured) continue;
        const auto model=donor_model(view,views);
        if (!model) continue;
        bool source_used=false;
        const auto sensor=model->sensor();
        std::optional<RgbImage> image;
        for (const auto &gap:gaps) {
            const Chart chart(gap.direction);
            const auto folds=collect_claims(i,*model,views,matches,chart,strict,bool(review));
            const auto a=fit_plane(folds[0],folds[1]),b=fit_plane(folds[1],folds[0]);
            Json entry{{"source_code",i+1},{"pending_rays",gap.pixels.size()},
                {"matches",{folds[0].size(),folds[1].size()}},
                {"heldout_inliers",{a?a->confirmed:0,b?b->confirmed:0}}};
            if (!a || !b) {
                entry["status"]="insufficient_independent_planar_support";
                attempts.push_back(std::move(entry));
                continue;
            }
            std::size_t sampled=0;
            const auto coordinate=[&](cv::Point pixel)->std::optional<Point2d> {
                const auto ray=equirectangular_direction({double(pixel.x),double(pixel.y)},strict.cols,strict.rows);
                const auto p=chart_point(chart.local(as_ray(ray)));
                if (!p) return {};
                const auto one=checked_map(*a,*p),two=checked_map(*b,*p);
                if (!one || !two || cv::norm(*one-*two)>inlier_pixels) return {};
                const auto local=sensor.coordinate(chart_ray((*one+*two)*.5));
                if (!local) return {};
                const auto at=native_point(*local,view);
                if (!view.aperture.contains_interpolation_taps(at)) return {};
                return at;
            };
            for (const auto pixel:gap.pixels) {
                const auto at=coordinate(pixel);
                if (!at) continue;
                auto &label=labels.at<std::uint8_t>(pixel);
                auto &rgb=preview.at<cv::Vec4b>(pixel);
                if (label!=0) {
                    label=255;
                    rgb=strict.at<cv::Vec4b>(pixel);
                    continue;
                }
                if (!image) {
                    if (file_sha256(view.original)!=view.sha256)
                        throw std::runtime_error("Planar donor original changed during export");
                    image=read_rgb8(view.original,maximum_resampling_source_pixels);
                    if (image->width!=view.aperture.width || image->height!=view.aperture.height)
                        throw std::runtime_error("Planar donor raster size changed during export");
                }
                label=std::uint8_t(i+1);
                rgb=sample_donor_bgra(*image,*at);
                ++sampled;
            }
            if (review && sampled) {
                cv::Mat overlap=cv::Mat::zeros(strict.size(),CV_8UC4);
                cv::Mat component=cv::Mat::zeros(strict.size(),CV_8U);
                for(const auto pixel:gap.pixels)
                    if(labels.at<std::uint8_t>(pixel)==i+1)component.at<std::uint8_t>(pixel)=255;
                for(int y=0;y<overlap.rows;++y)for(int x=0;x<overlap.cols;++x) {
                    const auto at=coordinate({x,y});
                    if(at)overlap.at<cv::Vec4b>(y,x)=sample_donor_bgra(*image,*at);
                }
                review(strict,overlap,component,gap.direction);
            }
            entry["status"]=sampled?"geometric_candidate":"no_interior_agreement";
            entry["proposed_before_overlap_rejection"]=sampled;
            attempts.push_back(std::move(entry));
            source_used|=sampled>0;
        }
        if (source_used) sources.push_back({{"code",i+1},{"original",view.original.string()},{"sha256",view.sha256}});
    }
    labels.setTo(0,labels==255);
    const int count=cv::countNonZero(labels);
    if (count) {
        if (cv::countNonZero(labels&~eligible) || cv::norm(strict,preview,cv::NORM_INF,labels==0)!=0.)
            throw std::runtime_error("Planar donor proposal touches protected RGB");
        if (!cv::imwrite((result/"planar-donor-preview.png").string(),preview) ||
            !cv::imwrite((result/"planar-donor-labels.png").string(),labels))
            throw std::runtime_error("Cannot encode planar donor preview");
    }
    const Json report{{"schema","panorama-planar-original-candidate-v1"},
        {"status",count?"original_rgb_candidate_surface_unverified":"no_geometrically_supported_candidate"},
        {"strict_sha256",file_sha256(native)},{"candidate_pixels",count},
        {"sources",sources},{"attempts",attempts},{"automatic_verified_publication",false},
        {"image_sha256",count?Json(file_sha256(result/"planar-donor-preview.png")):Json(nullptr)},
        {"labels_sha256",count?Json(file_sha256(result/"planar-donor-labels.png")):Json(nullptr)}};
    std::ofstream output(result/"planar-donor-review.json");
    output << report.dump(2) << '\n';
    output.close();
    if (!output) throw std::runtime_error("Cannot write planar donor report");
}

}  // namespace panorama::fisheye_cli
