#include "fisheye_factory_geometry.hpp"
#include "fisheye_factory_orientation.hpp"
#include "panorama/codecs.hpp"

#include <opencv2/imgproc.hpp>
#include <stb_image.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <memory>
#include <numbers>

namespace panorama::fisheye_cli {
namespace {
using capture_calibration::Ray;

constexpr int chart_side=65,template_radius=10,maximum_shift=8,validation_offset=12;
constexpr double angular_step=2.*capture_calibration::pi/2048.;
constexpr double maximum_aligned_displacement=2.;

using Evidence=FactoryEdgeStatus;
enum class Failure { none,outside_common_aperture,insufficient_texture,inconsistent_match };
std::string_view label(Evidence evidence) {
    switch(evidence) {
        case Evidence::aligned: return "aligned";
        case Evidence::unmeasured: return "unmeasured";
        case Evidence::displaced: return "displaced";
        default: return "";
    }
}
std::string_view reason(Failure failure) {
    switch(failure) {
        case Failure::outside_common_aperture: return "outside_common_aperture";
        case Failure::insufficient_texture: return "insufficient_texture";
        case Failure::inconsistent_match: return "inconsistent_match";
        default: return "";
    }
}

using Pair=std::array<std::size_t,2>;

std::optional<std::array<cv::Mat,2>> sample_charts(std::span<const cv::Mat> gray,
        const Pair &pair,Ray centre,const SeamSourceProjection &project,double angle) {
    const double longitude=std::atan2(centre[0],centre[2]);
    const Ray east{std::cos(longitude),0.,-std::sin(longitude)};
    const Ray south=centre.cross(east);
    const auto right=std::cos(angle)*east+std::sin(angle)*south;
    const auto down=std::cos(angle)*south-std::sin(angle)*east;
    std::array<cv::Mat,2> charts;
    cv::Mat map(chart_side,chart_side,CV_32FC2,cv::Scalar(-1,-1));
    constexpr int half=chart_side/2;
    constexpr int search_radius=template_radius+maximum_shift;
    constexpr int vertical_radius=search_radius+validation_offset;
    static_assert(vertical_radius<=half);
    for (std::size_t f=0;f<charts.size();++f) {
        for (int y=-vertical_radius;y<=vertical_radius;++y) {
            for (int x=-search_radius;x<=search_radius;++x) {
                // The first source supplies both forward templates and the reverse search.
                const bool reverse_search=std::abs(y)<=search_radius;
                const bool forward_template=std::abs(x)<=template_radius &&
                    (std::abs(y-validation_offset)<=template_radius ||
                     std::abs(y+validation_offset)<=template_radius);
                if (f==0 && !reverse_search && !forward_template)
                    continue;
                const auto ray=centre+angular_step*(x*right+y*down);
                const auto q=project(pair[f],ray);
                if (!q)
                    return {};
                map.at<cv::Vec2f>(half+y,half+x)={float(q->x),float(q->y)};
            }
        }
        cv::remap(gray[pair[f]],charts[f],map,{},cv::INTER_LINEAR);
    }
    return charts;
}

struct Peak {
    cv::Point shift;
    double score, separation;
};

std::optional<Peak> compare_charts(const cv::Mat &first,const cv::Mat &second,int vertical_offset) {
    const int x=chart_side/2-template_radius,y=x+vertical_offset;
    constexpr int size=2*template_radius+1;
    const auto target=first(cv::Rect(x,y,size,size));
    cv::Scalar mean,noise;
    cv::meanStdDev(target,mean,noise);
    if (noise[0]<3. || mean[0]<5. || mean[0]>250.)
        return {};
    const auto search=second(cv::Rect(x-maximum_shift,y-maximum_shift,size+2*maximum_shift,size+2*maximum_shift));
    cv::Mat correlation;
    cv::matchTemplate(search,target,correlation,cv::TM_CCOEFF_NORMED);
    double score=0.,second_score=-1.;
    cv::Point point;
    cv::minMaxLoc(correlation,nullptr,&score,nullptr,&point);
    for (int row=0;row<correlation.rows;++row) for (int column=0;column<correlation.cols;++column)
        if (std::max(std::abs(row-point.y),std::abs(column-point.x))>2)
            second_score=std::max(second_score,double(correlation.at<float>(row,column)));
    return Peak{point-cv::Point(maximum_shift,maximum_shift),score,score-second_score};
}

struct Match {
    Evidence evidence;
    Failure failure;
    cv::Point shift = {};
};

Match classify(std::span<const cv::Mat> gray,const Pair &pair,Ray centre,
               const SeamSourceProjection &project,double angle=0.) {
    const auto charts=sample_charts(gray,pair,centre,project,angle);
    if (!charts)
        return {Evidence::unmeasured,Failure::outside_common_aperture};
    const auto fit=compare_charts((*charts)[0],(*charts)[1],-validation_offset);
    const auto heldout=compare_charts((*charts)[0],(*charts)[1],validation_offset);
    const auto inverse=compare_charts((*charts)[1],(*charts)[0],0);
    if (!fit || !heldout || !inverse)
        return {Evidence::unmeasured,Failure::insufficient_texture};
    const auto reliable=[](const Peak &peak) {
        return peak.score>=.85 && peak.separation>=.03 &&
               std::abs(peak.shift.x)<maximum_shift && std::abs(peak.shift.y)<maximum_shift;
    };
    if (!reliable(*fit) || !reliable(*heldout) || !reliable(*inverse) ||
        cv::norm(fit->shift-heldout->shift)>1. || cv::norm(fit->shift+inverse->shift)>1.)
        return {Evidence::unmeasured,Failure::inconsistent_match};
    // A borderline shift is inconclusive when the independent windows
    // disagree about which side of the geometric limit it falls on.
    const auto within=[&](const Peak &peak) {return cv::norm(peak.shift)<=maximum_aligned_displacement;};
    const auto aligned=within(*fit);
    if (within(*heldout)!=aligned || within(*inverse)!=aligned)
        return {Evidence::unmeasured,Failure::inconsistent_match};
    return {aligned ? Evidence::aligned : Evidence::displaced,Failure::none,fit->shift};
}

struct DirectionalWitness {
    Evidence evidence;
    cv::Point2d shift;
};

std::optional<DirectionalWitness> additional_witness(std::span<const cv::Mat> gray,
        const Pair &pair,Ray centre,const SeamSourceProjection &project) {
    std::optional<DirectionalWitness> witness;
    for (const double angle:{std::numbers::pi/2,std::numbers::pi/4,-std::numbers::pi/4}) {
        const auto reply=classify(gray,pair,centre,project,angle);
        if (reply.evidence==Evidence::unmeasured) continue;
        const auto s=std::sin(angle),c=std::cos(angle);
        const cv::Point2d shift(c*reply.shift.x-s*reply.shift.y,s*reply.shift.x+c*reply.shift.y);
        if (witness && (witness->evidence!=reply.evidence || cv::norm(witness->shift-shift)>1.))
            return {};
        if (!witness) witness=DirectionalWitness{reply.evidence,shift};
    }
    return witness;
}

void require(bool ready, const char *message) {
    if (!ready)
        throw std::runtime_error(message);
}
FactorySeamGeometry review_native_seam_geometry(const std::filesystem::path &image,
        const RgbImage &owners,std::span<const RgbImage *const> sources,
        const SeamSourceProjection &project,bool additional,bool record_pair) {
    int w=0,h=0,channels=0;
    const std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> rgba(
        stbi_load(image.string().c_str(),&w,&h,&channels,4),stbi_image_free);
    require(rgba && channels==4 && w==2*h && h>0 &&
            owners.width==std::size_t(w) && owners.height==std::size_t(h) &&
            owners.pixels.size()==3*owners.width*owners.height,
            "Seam geometry requires the exact selected RGBA and owner map");
    const auto width=owners.width,height=owners.height,area=width*height;
    for (std::size_t p=0;p<area;++p) {
        const auto alpha=rgba.get()[4*p+3],owner=owners.pixels[3*p+1];
        require((alpha==0 && owner==0) || (alpha==255 && owner>0 && owner<=sources.size()),
                "Seam geometry found an unknown owner or inconsistent alpha");
    }

    std::vector<cv::Mat> gray(sources.size());
    for (std::size_t f=0;f<gray.size();++f) {
        const auto &sensor=*sources[f];
        const cv::Mat rgb(int(sensor.height),int(sensor.width),CV_8UC3,
                          const_cast<std::uint8_t *>(sensor.pixels.data()));
        cv::cvtColor(rgb,gray[f],cv::COLOR_RGB2GRAY);
    }
    std::ofstream edges(image.parent_path()/"seam-geometry.csv");
    edges<<"from,to,wrap,status,reason,right_px_at_2048,down_px_at_2048";
    if (record_pair) edges<<",first_source,second_source";
    edges<<'\n';
    std::vector<Evidence> mask(area,Evidence::no_evidence);
    std::ofstream extra;
    std::vector<Evidence> additional_mask;
    if (additional) {
        extra.open(image.parent_path()/"seam-geometry-additional.csv");
        extra<<"from,to,wrap,old_status,old_reason,oblique_status,right_px_at_2048,down_px_at_2048\n"
             <<std::setprecision(17);
        additional_mask.resize(area,Evidence::no_evidence);
    }
    FactorySeamGeometry count;
    const auto direction=[&](std::size_t p) {
        const auto q=equirectangular_direction({double(p%width),double(p/width)},width,height);
        return Ray(q.x,q.y,q.z);
    };
    const auto check=[&](std::size_t a,std::size_t b,bool wrap) {
        const auto first=owners.pixels[3*a+1],second=owners.pixels[3*b+1];
        if (!first || !second || first==second)
            return;
        const auto centre=cv::normalize(direction(a)+direction(b));
        const Pair pair{std::size_t(std::min(first,second)-1),std::size_t(std::max(first,second)-1)};
        const auto result=classify(gray,pair,centre,project);
        count.wrap_edges+=wrap;
        count.aligned+=result.evidence==Evidence::aligned;
        count.displaced+=result.evidence==Evidence::displaced;
        count.unmeasured+=result.evidence==Evidence::unmeasured;
        for (auto p:{a,b})
            mask[p]=std::max(mask[p],result.evidence);
        edges<<a<<','<<b<<','<<wrap<<','<<label(result.evidence)<<','<<reason(result.failure)<<',';
        if (result.evidence==Evidence::unmeasured)
            edges<<',';
        else
            edges<<result.shift.x<<','<<result.shift.y;
        if (record_pair) edges<<','<<pair[0]<<','<<pair[1];
        edges<<'\n';
        if (additional) {
            auto measured=result.evidence;
            if (measured==Evidence::unmeasured) {
                if (const auto witness=additional_witness(gray,pair,centre,project)) {
                    measured=witness->evidence;
                    extra<<a<<','<<b<<','<<wrap<<','<<label(result.evidence)<<','<<reason(result.failure)
                        <<','<<label(measured)<<','<<witness->shift.x<<','<<witness->shift.y<<'\n';
                    for (const auto p:{a,b}) additional_mask[p]=std::max(additional_mask[p],measured);
                }
            }
            count.edges.push_back({a,b,result.evidence,measured});
        } else if (record_pair && result.evidence==Evidence::aligned) {
            count.edges.push_back({a,b,result.evidence,result.evidence});
        }
    };
    for (std::size_t p=0;p<area;++p) {
        const auto col=p%width;
        check(p,p-col+(col+1)%width,col+1==width);
        if (p+width<area)
            check(p,p+width,false);
    }
    edges.close();
    require(bool(edges),"Could not write seam geometry evidence");
    constexpr std::array<std::array<std::uint8_t,3>,4> colours{{{0,0,0},{0,220,80},{250,165,35},{255,35,45}}};
    RgbImage review{width,height,std::vector<std::uint8_t>(3*area)};
    for (std::size_t p=0;p<area;++p)
        std::ranges::copy(colours[std::size_t(mask[p])],review.pixels.begin()+3*p);
    write_rgb_png(image.parent_path()/"seam-geometry.png",review);
    if (additional) {
        extra.close();
        require(bool(extra),"Could not write additional seam geometry evidence");
        for (std::size_t p=0;p<area;++p)
            std::ranges::copy(colours[std::size_t(additional_mask[p])],review.pixels.begin()+3*p);
        write_rgb_png(image.parent_path()/"seam-geometry-additional.png",review);
    }
    return count;
}
} // namespace

FactorySeamGeometry review_factory_seam_geometry(const FactoryCapture &capture,
        const std::filesystem::path &image,const RgbImage &owners,const FactoryRayMap *ray_map,bool additional) {
    const std::array<const RgbImage*,2> sources{&capture.image[0],&capture.image[1]};
    const auto project=[&](std::size_t frame,Ray ray)->std::optional<cv::Point2d> {
        const auto direction=ray_map ? (*ray_map)(frame,ray) : capture.camera[frame]*ray;
        const auto point=capture_calibration::project(capture.calibration.lenses[frame],direction);
        if (!point || !capture.aperture[frame].contains_interpolation_taps({point->x,point->y}))
            return {};
        return point;
    };
    return review_native_seam_geometry(image,owners,sources,project,additional,false);
}

double mixed_seam_chart_radius() {
    const auto horizontal=template_radius+maximum_shift;
    return std::atan(angular_step*std::hypot(double(horizontal),double(horizontal+validation_offset)));
}

FactorySeamGeometry review_mixed_seam_geometry(const std::filesystem::path &image,
        const RgbImage &owners,std::span<const RgbImage *const> sources,const SeamSourceProjection &project) {
    return review_native_seam_geometry(image,owners,sources,project,false,true);
}
} // namespace panorama::fisheye_cli
