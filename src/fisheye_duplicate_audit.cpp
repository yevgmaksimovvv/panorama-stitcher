#include "fisheye_duplicate_audit.hpp"

#include "features.hpp"
#include "panorama/codecs.hpp"
#include "panorama/fisheye_aperture.hpp"
#include "panorama/resampling.hpp"
#include "panorama/spherical_view.hpp"
#include "panorama/spherical_capacity.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <numbers>
#include <stdexcept>
#include <tuple>

namespace panorama::fisheye_cli {

namespace {
namespace fs = std::filesystem;
using Pair = std::pair<std::size_t,std::size_t>;
constexpr double rad = std::numbers::pi/180.;

struct Original {
    RgbImage rgb;
    FisheyeAcquiredAperture aperture;
    DuplicateAuditCamera camera;
};

std::optional<Original> read_original(const fs::path &path,
                                      const std::optional<DuplicateAuditCamera> &camera) {
    if (!camera)
        return {};
    auto rgb=read_rgb8(path,maximum_resampling_source_pixels);
    if (rgb.width!=camera->width || rgb.height!=camera->height ||
        rgb8_fingerprint(rgb,maximum_resampling_source_pixels)!=camera->fingerprint)
        throw std::runtime_error("Original pixels differ from the calibrated duplicate audit input");
    if (camera->certified_circle)
        return Original{std::move(rgb),{camera->width,camera->height,camera->certified_circle},*camera};
    const auto measured=measure_fisheye_aperture(rgb,true,false);
    if (!measured.aperture && !measured.rectangular_corners)
        return {};
    const FisheyeAcquiredAperture aperture{rgb.width,rgb.height,measured.aperture};
    return Original{std::move(rgb),aperture,*camera};
}

constexpr int chart_size=512;
constexpr int patch_radius=9;
constexpr double chart_fov=46.*rad;
constexpr double minimum_patch_agreement=.63;
using Vector=cv::Vec3d;

struct Chart {
    Vector forward,right,down;
    double step=2.*std::tan(chart_fov/2)/chart_size;
    explicit Chart(Vector direction):forward(cv::normalize(direction)) {
        const auto vertical=std::abs(forward[1])>.97 ? Vector{0.,0.,-1.} : Vector{0.,1.,0.};
        right=cv::normalize(vertical.cross(forward));
        down=forward.cross(right);
    }
    Direction3d ray(cv::Point2d p) const {
        const auto q=forward+step*((p.x+.5-chart_size*.5)*right+(p.y+.5-chart_size*.5)*down);
        return {q[0],q[1],q[2]};
    }
};
struct ChartKey {
    Pair pair;
    int longitude,latitude;
    auto operator<=>(const ChartKey &) const =default;
};
struct Visible {
    cv::Mat rgba,label,shade;
};
struct Photo {
    cv::Mat shade,valid,gradient,descriptors;
    std::vector<cv::KeyPoint> features;
};
struct Evidence {
    Pair pair;
    Point2d first,second;
    std::array<double,3> correlations;
    double gap;
    double score() const {return *std::ranges::min_element(correlations);}
};

cv::Mat detail(const cv::Mat &shade) {
    cv::Mat smooth,x,y,out;
    cv::GaussianBlur(shade,smooth,{5,5},1.);
    cv::Sobel(smooth,x,CV_32F,1,0,3,.125);
    cv::Sobel(smooth,y,CV_32F,0,1,3,.125);
    cv::merge(std::vector<cv::Mat>{x,y},out);
    return out;
}
Visible project_visible(const Chart &chart,const cv::Mat &rgba,const cv::Mat &label) {
    cv::Mat lookups(chart_size,chart_size,CV_32FC2);
    for (int y=0;y<chart_size;++y) for (int x=0;x<chart_size;++x) {
        const auto q=equirectangular_coordinate(chart.ray({double(x),double(y)}),rgba.cols,rgba.rows);
        lookups.at<cv::Vec2f>(y,x)={float(q.x),float(std::clamp(q.y,0.,rgba.rows-1.))};
    }
    Visible out;
    // Longitude wraps. Latitude has already been clamped at the two poles.
    cv::remap(rgba,out.rgba,lookups,{},cv::INTER_LINEAR,cv::BORDER_WRAP);
    cv::remap(label,out.label,lookups,{},cv::INTER_NEAREST,cv::BORDER_WRAP);
    cv::cvtColor(out.rgba,out.shade,cv::COLOR_RGBA2GRAY);
    return out;
}
Photo project_photo(const Original &photo,const Chart &chart) {
    cv::Mat map(chart_size,chart_size,CV_32FC2);
    Photo out;
    out.valid=cv::Mat(chart_size,chart_size,CV_8U,cv::Scalar(0));
    for (int y=0;y<chart_size;++y) for (int x=0;x<chart_size;++x) {
        const auto ray=chart.ray({double(x),double(y)});
        const auto p=photo.camera.native_coordinate(ray);
        auto &sample=map.at<cv::Vec2f>(y,x);
        sample={-1.f,-1.f};
        if (!p || !photo.aperture.contains_interpolation_taps(*p)) continue;
        sample={float(p->x),float(p->y)};
        out.valid.at<std::uint8_t>(y,x)=255;
    }
    const cv::Mat rgb(int(photo.rgb.height),int(photo.rgb.width),CV_8UC3,
                      const_cast<std::uint8_t *>(photo.rgb.pixels.data()));
    cv::Mat chart_rgb;
    cv::remap(rgb,chart_rgb,map,{},cv::INTER_LINEAR);
    cv::cvtColor(chart_rgb,out.shade,cv::COLOR_RGB2GRAY);
    out.gradient=detail(out.shade);
    const auto kernel=cv::getStructuringElement(cv::MORPH_RECT,{2*patch_radius+5,2*patch_radius+5});
    cv::erode(out.valid,out.valid,kernel,{},1,cv::BORDER_CONSTANT,cv::Scalar(0));
    vendor::opencv_features::detect_sift(out.shade,out.valid,500,out.features,out.descriptors);
    return out;
}
double correlation(const cv::Mat &a,cv::Point2f p,const cv::Mat &b,cv::Point2f q) {
    constexpr int size=2*patch_radius+1;
    const auto round=[](cv::Point2f pt){return cv::Point(cvRound(pt.x),cvRound(pt.y));};
    const cv::Rect first(round(p)-cv::Point(patch_radius,patch_radius),cv::Size(size,size));
    const cv::Rect second(round(q)-cv::Point(patch_radius,patch_radius),cv::Size(size,size));
    cv::Mat score;
    cv::matchTemplate(a(first),b(second),score,cv::TM_CCORR_NORMED);
    return double(score.at<float>(0));
}
cv::Mat opaque_owner(const Visible &visible,std::size_t frame) {
    cv::Mat alpha;
    cv::extractChannel(visible.rgba,alpha,3);
    cv::Mat mask=(alpha==255) & (visible.label==frame+1);
    const auto kernel=cv::getStructuringElement(cv::MORPH_RECT,{2*patch_radius+5,2*patch_radius+5});
    cv::erode(mask,mask,kernel,{},1,cv::BORDER_CONSTANT,cv::Scalar(0));
    return mask;
}
bool crosses_pair(const Visible &visible, cv::Point2f a,cv::Point2f b,Pair pair) {
    cv::LineIterator path(visible.label,cv::Point(a),cv::Point(b));
    std::size_t changes=0;
    auto label=pair.first+1;
    for (int i=0;i<path.count;++i,++path) {
        const auto here=std::size_t(**path);
        if ((here!=pair.first+1 && here!=pair.second+1) ||
            visible.rgba.at<cv::Vec4b>(path.pos())[3]!=255)
            return false;
        if (here!=label) {
            ++changes;
            label=here;
        }
    }
    return changes==1 && label==pair.second+1;
}
std::map<ChartKey,Vector> find_charts(const cv::Mat &rgba,const cv::Mat &label) {
    // Tile only observed source boundaries. Modulo neighbours include the
    // cyclic seam; projection below uses a local tangent chart at the poles.
    constexpr int bins_x=16,bins_y=8;
    std::map<ChartKey,Vector> sums;
    for (int y=0;y<label.rows;++y) for (int x=0;x<label.cols;++x) {
        if (!label.at<std::uint8_t>(y,x) || rgba.at<cv::Vec4b>(y,x)[3]!=255) continue;
        const auto consider=[&](int u,int v) {
            const auto a=label.at<std::uint8_t>(y,x),b=label.at<std::uint8_t>(v,u);
            if (!b || a==b || rgba.at<cv::Vec4b>(v,u)[3]!=255) return;
            const ChartKey key{{std::size_t(std::min(a,b)-1),std::size_t(std::max(a,b)-1)},
                               x*bins_x/label.cols,y*bins_y/label.rows};
            const auto ray=equirectangular_direction({double(x),double(y)},label.cols,label.rows);
            sums[key]+=Vector(ray.x,ray.y,ray.z);
        };
        consider((x+1)%label.cols,y);
        if (y+1<label.rows) consider(x,y+1);
    }
    return sums;
}
double best_colocated(const Photo &source,cv::Point2f position,const Photo &target) {
    const auto center=cv::Point(position);
    double best=-1.;
    for (int dy=-patch_radius;dy<=patch_radius;++dy)
        for (int dx=-patch_radius;dx<=patch_radius;++dx) {
            const auto probe=center+cv::Point(dx,dy);
            if (!cv::Rect({},target.valid.size()).contains(probe) || !target.valid.at<std::uint8_t>(probe))
                continue;
            best=std::max(best,correlation(source.gradient,position,target.gradient,cv::Point2f(probe)));
        }
    return best;
}
void test_chart(Pair pair,const Chart &chart,const Visible &visible,
                const Photo &first,const Photo &second,cv::Size sphere_size,
                std::vector<Evidence> &evidence,DuplicateAudit &count) {
    if (first.descriptors.rows<2 || second.descriptors.rows<2) return;
    const auto rendered=detail(visible.shade);
    const auto a_visible=opaque_owner(visible,pair.first);
    const auto b_visible=opaque_owner(visible,pair.second);
    const auto forward=vendor::opencv_features::two_neighbours(first.descriptors,second.descriptors);
    const auto reverse=vendor::opencv_features::two_neighbours(second.descriptors,first.descriptors);
    const auto unique=[](const auto &neighbours) {
        return neighbours[0].index>=0 && neighbours[1].index>=0 &&
               neighbours[0].distance<.75f*neighbours[1].distance;
    };
    for (std::size_t i=0;i<forward.size();++i) {
        const auto &option=forward[i];
        if (!unique(option)) continue;
        const auto target=std::size_t(option[0].index);
        const auto &back=reverse[target];
        if (!unique(back) || std::size_t(back[0].index)!=i) continue;
        const auto p=first.features[i].pt,q=second.features[target].pt;
        const auto in_chart=[](cv::Point2f v) {
            return v.x>=patch_radius+2 && v.y>=patch_radius+2 &&
                v.x<chart_size-patch_radius-2 && v.y<chart_size-patch_radius-2;
        };
        if (!in_chart(p) || !in_chart(q)) continue;
        if (!a_visible.at<std::uint8_t>(cv::Point(p)) || !b_visible.at<std::uint8_t>(cv::Point(q)))
            continue;
        const auto difference=cv::norm(p-q);
        if (difference<=2*patch_radius+1 || !crosses_pair(visible,p,q,pair))
            continue;
        ++count.tested_pairs;
        const std::array<double,3> agreement{
            correlation(first.gradient,p,second.gradient,q),
            correlation(first.gradient,p,rendered,p),
            correlation(second.gradient,q,rendered,q)
        };
        // A coloured transition alone is insufficient. The same signed
        // texture must be present in two raw images and twice in the output.
        if (!std::ranges::all_of(agreement,[](double score) {return score>=minimum_patch_agreement;}))
            continue;
        const auto ra=chart.ray(p),rb=chart.ray(q);
        const auto va=Vector{ra.x,ra.y,ra.z},vb=Vector{rb.x,rb.y,rb.z};
        const auto angle=std::atan2(cv::norm(va.cross(vb)),va.dot(vb));
        const auto xa=equirectangular_coordinate(ra,sphere_size.width,sphere_size.height);
        const auto xb=equirectangular_coordinate(rb,sphere_size.width,sphere_size.height);
        const auto same_ray_first=best_colocated(first,p,second);
        const auto same_ray_second=best_colocated(second,q,first);
        const auto same_ray=std::max(same_ray_first,same_ray_second);
        // A second valid location near the same ray makes the identity
        // ambiguous, even when the displaced patch scores higher.
        if (same_ray>=minimum_patch_agreement || same_ray<=-1.)
            continue;
        evidence.push_back({pair,xa,xb,agreement,angle/rad});
    }
}

} // namespace

DuplicateAudit audit_visible_duplicates(std::span<const std::uint8_t> rgba,
        std::size_t width,std::size_t height,std::span<const std::uint8_t> owners,
        std::span<const fs::path> originals,std::span<const std::optional<DuplicateAuditCamera>> cameras,
        const fs::path &output) {
    if (!height || width>std::numeric_limits<int>::max() || width%2 || height!=width/2 ||
        width>std::numeric_limits<std::size_t>::max()/4/height)
        throw std::invalid_argument("Duplicate review requires a 2:1 RGBA raster");
    const auto area=width*height;
    if (rgba.size()!=4*area || owners.size()!=area || cameras.size()!=originals.size() ||
        originals.size()>maximum_spherical_sources)
        throw std::invalid_argument("Duplicate review source labels do not match the raster or cameras");
    const cv::Mat raster(int(height),int(width),CV_8UC4,const_cast<std::uint8_t *>(rgba.data()));
    const cv::Mat labels(int(height),int(width),CV_8UC1,const_cast<std::uint8_t *>(owners.data()));
    const auto directions=find_charts(raster,labels);
    DuplicateAudit result{directions.size()};
    std::vector<Evidence> evidence;
    std::optional<Pair> current_pair;
    std::array<std::optional<Original>,2> photos;
    for (const auto &[key,direction]:directions) {
        const auto pair=key.pair;
        if (!current_pair || pair!=*current_pair) {
            if (pair.second>=cameras.size())
                throw std::runtime_error("Duplicate review owner refers to an unlisted camera");
            photos={};
            photos[0]=read_original(originals[pair.first],cameras[pair.first]);
            photos[1]=read_original(originals[pair.second],cameras[pair.second]);
            current_pair=pair;
        }
        if (!photos[0] || !photos[1] || cv::norm(direction)<1e-12)
            continue;
        ++result.charts_with_sources;
        const Chart chart(direction);
        test_chart(pair,chart,project_visible(chart,raster,labels),project_photo(*photos[0],chart),
                   project_photo(*photos[1],chart),raster.size(),evidence,result);
    }

    std::ranges::sort(evidence,[](const Evidence &a,const Evidence &b) {
        return std::tuple{-a.score(),a.pair,a.first.x,a.first.y,a.second.x,a.second.y} <
               std::tuple{-b.score(),b.pair,b.first.x,b.first.y,b.second.x,b.second.y};
    });
    const auto proximity=std::cos(2.*patch_radius*std::tan(chart_fov/2)/chart_size);
    const auto near=[&](Point2d p,Point2d q) {
        const auto a=equirectangular_direction(p,width,height);
        const auto b=equirectangular_direction(q,width,height);
        return a.x*b.x+a.y*b.y+a.z*b.z>proximity;
    };
    std::map<Pair,std::vector<Evidence>> accepted;
    std::ofstream witnesses(output/"duplicate-witnesses.csv");
    witnesses<<std::setprecision(12)
             <<"first_source,second_source,first_x,first_y,second_x,second_y,separation_degrees,"
               "raw_agreement,first_encoded_agreement,second_encoded_agreement\n";
    RgbImage mask{width,height,std::vector<std::uint8_t>(3*area)};
    cv::Mat marks(int(height),int(width),CV_8UC3,mask.pixels.data());
    const auto mark=[&](Point2d p,cv::Scalar colour) {
        for (const int offset:{-raster.cols,0,raster.cols})
            cv::circle(marks,{cvRound(p.x)+offset,std::clamp(cvRound(p.y),0,raster.rows-1)},4,colour,-1);
    };
    for (const auto &row:evidence) {
        auto &windows=accepted[row.pair];
        if (std::ranges::any_of(windows,[&](const Evidence &prior) {
                return near(row.first,prior.first) && near(row.second,prior.second);
            }))
            continue;
        windows.push_back(row);
        ++result.witnesses;
        witnesses<<row.pair.first<<','<<row.pair.second<<','<<row.first.x<<','<<row.first.y<<','
                 <<row.second.x<<','<<row.second.y<<','<<row.gap<<','<<row.correlations[0]<<','
                 <<row.correlations[1]<<','<<row.correlations[2]<<'\n';
        mark(row.first,{35,196,230});
        mark(row.second,{250,180,20});
    }
    witnesses.close();
    if (!witnesses)
        throw std::runtime_error("Could not write duplicate witness coordinates");
    write_rgb_png(output/"duplicate-witness-mask.png",mask);
    return result;
}

} // namespace panorama::fisheye_cli
