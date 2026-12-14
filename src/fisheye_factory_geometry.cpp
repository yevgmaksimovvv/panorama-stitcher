#include "fisheye_factory_geometry.hpp"
#include "fisheye_factory_local_reprojection.hpp"
#include "fisheye_factory_reciprocal.hpp"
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

#include "fisheye_factory_reciprocal.inc"

void require(bool ready, const char *message) {
    if (!ready)
        throw std::runtime_error(message);
}
FactorySeamGeometry review_native_seam_geometry(const std::filesystem::path &image,
        const RgbImage &owners,std::span<const RgbImage *const> sources,
        const SeamSourceProjection &project,bool additional,bool record_pair,ObliqueSeamEvidence *oblique=nullptr,
        std::vector<NativeSeamObservation> *records=nullptr,std::size_t streamed_count=0,
        const std::function<cv::Mat(std::size_t)> *load_gray=nullptr,bool unit_oblique_rays=false) {
    const auto source_count=load_gray ? streamed_count : sources.size();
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
        require((alpha==0 && owner==0) || (alpha==255 && owner>0 && owner<=source_count),
                "Seam geometry found an unknown owner or inconsistent alpha");
    }

    std::vector<cv::Mat> gray(source_count);
    for (std::size_t f=0;f<sources.size();++f) {
        const auto &sensor=*sources[f];
        const cv::Mat rgb(int(sensor.height),int(sensor.width),CV_8UC3,
                          const_cast<std::uint8_t *>(sensor.pixels.data()));
        cv::cvtColor(rgb,gray[f],cv::COLOR_RGB2GRAY);
    }
    std::vector<std::size_t> last_used(source_count);
    std::size_t tick=0,resident=0;
    const auto prime_pair=[&](const Pair &pair) {
        if(!load_gray)return;
        constexpr std::size_t capacity=4;
        for(const auto f:pair) {
            if(gray[f].empty()) {
                if(resident>=capacity) {
                    auto oldest=source_count;
                    for(std::size_t i=0;i<source_count;++i)
                        if(i!=pair[0]&&i!=pair[1]&&!gray[i].empty()&&
                           (oldest==source_count||last_used[i]<last_used[oldest]))
                            oldest=i;
                    if(oldest==source_count)throw std::logic_error("Cannot free an unused grayscale source");
                    gray[oldest].release();
                    --resident;
                }
                gray[f]=(*load_gray)(f);
                if(gray[f].empty()||gray[f].type()!=CV_8U)
                    throw std::runtime_error("Missing native grayscale source for seam verification");
                ++resident;
            }
            last_used[f]=++tick;
        }
    };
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
    struct Measurement {
        Match primary;
        std::optional<DirectionalWitness> extra;
    };
    const SeamSourceProjection unit_project=[&](std::size_t source,Ray ray) {
        return project(source,cv::normalize(ray));
    };
    const auto &oblique_project=unit_oblique_rays?unit_project:project;
    const auto observe=[&](std::size_t a,std::size_t b,const Pair &pair) {
        const auto centre=cv::normalize(direction(a)+direction(b));
        prime_pair(pair);
        Measurement result{classify(gray,pair,centre,project),std::nullopt};
        if(additional && result.primary.evidence==Evidence::unmeasured)
            result.extra=additional_witness(gray,pair,centre,oblique_project);
        return result;
    };
    struct Query {std::size_t first,second;Measurement measurement;};
    std::vector<Query> queries;
    if(load_gray) {
        std::vector<std::vector<std::size_t>> buckets(source_count*source_count);
        const auto queue=[&](std::size_t a,std::size_t b) {
            const auto first=owners.pixels[3*a+1],second=owners.pixels[3*b+1];
            if(!first || !second || first==second)
                return;
            buckets[(std::size_t(std::min(first,second))-1)*source_count+std::max(first,second)-1]
                .push_back(queries.size());
            queries.push_back({a,b,{}});
        };
        for(std::size_t p=0;p<area;++p) {
            const auto col=p%width;
            queue(p,p-col+(col+1)%width);
            if(p+width<area)queue(p,p+width);
        }
        // Native sources are decoded in camera-pair order. Result rows are
        // emitted in the original raster order using their saved positions.
        for(std::size_t k=0;k<buckets.size();++k) {
            const Pair pair{k/source_count,k%source_count};
            for(const auto index:buckets[k]) {
                auto &q=queries[index];
                q.measurement=observe(q.first,q.second,pair);
            }
        }
    }
    std::size_t next_query=0;
    const auto check=[&](std::size_t a,std::size_t b,bool wrap) {
        const auto first=owners.pixels[3*a+1],second=owners.pixels[3*b+1];
        if (!first || !second || first==second)
            return;
        const Pair pair{std::size_t(std::min(first,second)-1),std::size_t(std::max(first,second)-1)};
        if(load_gray && (queries.at(next_query).first!=a || queries[next_query].second!=b))
            throw std::logic_error("Streamed seam evidence selects a different raster edge");
        const auto measurement=load_gray ? queries[next_query++].measurement : observe(a,b,pair);
        const auto &result=measurement.primary;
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
        auto measured=result.evidence;
        if (additional) {
            if (measured==Evidence::unmeasured) {
                if (const auto &witness=measurement.extra) {
                    measured=witness->evidence;
                    if (oblique) {
                        oblique->aligned+=measured==Evidence::aligned;
                        oblique->displaced+=measured==Evidence::displaced;
                    }
                    extra<<a<<','<<b<<','<<wrap<<','<<label(result.evidence)<<','<<reason(result.failure)
                        <<','<<label(measured)<<','<<witness->shift.x<<','<<witness->shift.y<<'\n';
                    for (const auto p:{a,b}) additional_mask[p]=std::max(additional_mask[p],measured);
                }
            }
            if (!record_pair)
                count.edges.push_back({a,b,result.evidence,measured});
        }
        if (record_pair && result.evidence==Evidence::aligned) {
            count.edges.push_back({a,b,result.evidence,result.evidence});
        }
        if(records)records->push_back({{a,b,result.evidence,measured},reason(result.failure)});
    };
    for (std::size_t p=0;p<area;++p) {
        const auto col=p%width;
        check(p,p-col+(col+1)%width,col+1==width);
        if (p+width<area)
            check(p,p+width,false);
    }
    require(next_query==queries.size(),"Streamed seam observations changed raster order");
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
        const std::filesystem::path &image,const RgbImage &owners,const FactoryRayMap *ray_map,bool additional,bool unit_oblique_rays) {
    const std::array<const RgbImage*,2> sources{&capture.image[0],&capture.image[1]};
    const auto project=[&](std::size_t frame,Ray ray)->std::optional<cv::Point2d> {
        const auto direction=ray_map ? (*ray_map)(frame,ray) : capture.camera[frame]*ray;
        const auto point=capture_calibration::project(capture.calibration.lenses[frame],direction);
        if (!point || !capture.aperture[frame].contains_interpolation_taps({point->x,point->y}))
            return {};
        return point;
    };
    return review_native_seam_geometry(image,owners,sources,project,additional,false,
                                       nullptr,nullptr,0,nullptr,unit_oblique_rays);
}

ReciprocalSeamEvidence review_reciprocal_factory_seams(const FactoryCapture& capture,
        const std::filesystem::path& directory,const RgbImage& owners,const FactoryRayMap& ray_map,
        std::span<const FactorySeamEdge> previous,bool observe_depth) {
    const auto w=owners.width,h=owners.height;
    const auto area=w*h;
    require(w && h && owners.pixels.size()==3*area,"Reciprocal seam review requires an acquired source map");
    std::array<cv::Mat,2> gray;
    for (std::size_t source=0;source<gray.size();++source) {
        const auto& sensor=capture.image[source];
        const cv::Mat rgb(int(sensor.height),int(sensor.width),CV_8UC3,
                          const_cast<std::uint8_t*>(sensor.pixels.data()));
        cv::cvtColor(rgb,gray[source],cv::COLOR_RGB2GRAY);
    }
    const SeamSourceProjection project=[&](std::size_t source,Ray ray)->std::optional<cv::Point2d> {
        const auto point=capture_calibration::project(capture.calibration.lenses[source],ray_map(source,ray));
        if (!point || !capture.aperture[source].contains_interpolation_taps({point->x,point->y}))
            return {};
        return point;
    };
    const auto direction=[&](std::size_t offset){
        const auto d=equirectangular_direction({double(offset%w),double(offset/w)},w,h);
        return Ray{d.x,d.y,d.z};
    };
    std::ofstream edges(directory/"seam-reciprocal.csv");
    require(bool(edges),"Could not open reciprocal seam evidence");
    edges<<"from,to,status,reason,fit_right_px_at_2048,fit_down_px_at_2048,"
           "heldout_right_px_at_2048,heldout_down_px_at_2048,maximum_round_trip_px_at_2048\n"
         <<std::setprecision(17);
    ReciprocalSeamEvidence count;
    const auto t0=capture.calibration.lenses[0].translation,t1=capture.calibration.lenses[1].translation;
    const Ray baseline{t1[0]-t0[0],t1[1]-t0[1],t1[2]-t0[2]};
    if(observe_depth&&cv::norm(baseline)>0.)count.depth.emplace();
    std::vector<std::size_t> ambiguous_pixels;
    std::vector<Evidence> mask(area);
    for (const auto& edge:previous) {
        if (edge.measured!=Evidence::unmeasured) continue;
        require(edge.from<area && edge.to<area,"Reciprocal seam lies outside the selected source map");
        const auto a=owners.pixels[3*edge.from+1],b=owners.pixels[3*edge.to+1];
        require(a && b && a<=2 && b<=2 && a!=b,"Reciprocal seam does not separate measured lenses");
        const auto centre=cv::normalize(direction(edge.from)+direction(edge.to));
        std::optional<double> line_motion;
        std::optional<cv::Point2d> epipolar;
        if(count.depth) {
            const auto lon=std::atan2(centre[0],centre[2]);
            const Ray east{std::cos(lon),0.,-std::sin(lon)};
            const auto down=centre.cross(east);
            const cv::Point2d axis(baseline.dot(east),baseline.dot(down));
            if(cv::norm(axis)>1.e-12)epipolar=axis/cv::norm(axis);
        }
        const auto result=reciprocal_witness(gray,centre,project,epipolar,&line_motion);
        if(count.depth&&epipolar&&result.status==Evidence::unmeasured) {
            ++count.depth->evaluated;
            if(line_motion) {
                ++count.depth->one_directional;
                if(*line_motion<=maximum_aligned_displacement) {
                    ++count.depth->ambiguous;
                    ambiguous_pixels.push_back(edge.from);
                    ambiguous_pixels.push_back(edge.to);
                }
            }
        }
        ++count.attempted;
        count.aligned+=result.status==Evidence::aligned;
        count.displaced+=result.status==Evidence::displaced;
        edges<<edge.from<<','<<edge.to<<','<<label(result.status)<<','<<result.reason;
        if (result.status==Evidence::unmeasured) edges<<",,,,,";
        else edges<<','<<result.fit.x<<','<<result.fit.y<<','<<result.heldout.x<<','<<result.heldout.y
                  <<','<<result.maximum_round_trip;
        edges<<'\n';
        for (const auto p:{edge.from,edge.to}) mask[p]=std::max(mask[p],result.status);
    }
    edges.close();
    require(bool(edges),"Could not write reciprocal seam evidence");
    constexpr std::array<std::array<std::uint8_t,3>,4> colours{{{0,0,0},{0,220,80},{250,165,35},{255,35,45}}};
    RgbImage review{w,h,std::vector<std::uint8_t>(3*area)};
    for (std::size_t p=0;p<area;++p)
        std::ranges::copy(colours[std::size_t(mask[p])],review.pixels.begin()+3*p);
    write_rgb_png(directory/"seam-reciprocal.png",review);
    if(!ambiguous_pixels.empty()) {
        RgbImage locations{w,h,std::vector<std::uint8_t>(3*area)};
        for(const auto p:ambiguous_pixels)
            std::fill_n(locations.pixels.begin()+3*p,3,std::uint8_t(255));
        write_rgb_png(directory/reciprocal_depth_mask_name,locations);
    }
    return count;
}

NewFactorySeamEvidence inspect_new_factory_seams(const FactoryCapture& capture,
        const RgbImage& before,const RgbImage& after,const FactoryRayMap& map) {
    const auto w=before.width,h=before.height,area=checked_area(w,h);
    require(w&&h&&after.width==w&&after.height==h&&before.pixels.size()==3*area&&after.pixels.size()==3*area,
            "Factory source maps are not comparable");
    const auto changed=[&](std::size_t p,std::size_t q) {
        const auto a=after.pixels[3*p+1],b=after.pixels[3*q+1];
        return a&&b&&a!=b&&before.pixels[3*p+1]==before.pixels[3*q+1];
    };
    std::vector<std::pair<std::size_t,std::size_t>> newEdges;
    for(std::size_t p=0;p<area;++p) {
        const auto q=p-p%w+(p+1)%w;
        if(changed(p,q))newEdges.emplace_back(p,q);
        if(p+w<area&&changed(p,p+w))newEdges.emplace_back(p,p+w);
    }
    NewFactorySeamEvidence result;
    if(newEdges.empty())return result;
    std::array<cv::Mat,2> gray;
    for(std::size_t lens=0;lens<gray.size();++lens) {
        const auto& source=capture.image[lens];
        const cv::Mat rgb(int(source.height),int(source.width),CV_8UC3,
                          const_cast<std::uint8_t*>(source.pixels.data()));
        cv::cvtColor(rgb,gray[lens],cv::COLOR_RGB2GRAY);
    }
    const SeamSourceProjection project=[&](std::size_t lens,Ray ray)->std::optional<cv::Point2d> {
        const auto q=capture_calibration::project(capture.calibration.lenses[lens],map(lens,ray));
        if(!q||!capture.aperture[lens].contains_interpolation_taps({q->x,q->y}))return {};
        return q;
    };
    const SeamSourceProjection unit=[&](std::size_t lens,Ray ray){return project(lens,cv::normalize(ray));};
    const auto direction=[&](std::size_t p) {
        const auto ray=equirectangular_direction({double(p%w),double(p/w)},w,h);
        return Ray{ray.x,ray.y,ray.z};
    };
    for(const auto& [p,q]:newEdges) {
        const Pair lensPair{0,1};
        const auto centre=cv::normalize(direction(p)+direction(q));
        const auto primary=classify(gray,lensPair,centre,project).evidence;
        auto measured=primary;
        if(measured==Evidence::unmeasured)
            if(const auto oblique=additional_witness(gray,lensPair,centre,unit))measured=oblique->evidence;
        if(measured==Evidence::unmeasured)measured=reciprocal_witness(gray,centre,project).status;
        result.aligned+=measured==Evidence::aligned;
        result.unmeasured+=measured==Evidence::unmeasured;
        result.displaced+=measured==Evidence::displaced;
        if(measured==Evidence::displaced&&!result.first_displaced)
            result.first_displaced=FactorySeamEdge{p,q,primary,measured};
    }
    return result;
}

std::vector<NativeWindowMatch> recover_factory_windows(const std::array<cv::Mat,2>& gray,
        Ray centre,const SeamSourceProjection& project,NativeWindowKind kind,FactoryEdgeStatus expected) {
    constexpr Pair pair{0,1};
    const SeamSourceProjection unit_project=[&](std::size_t source,Ray ray){return project(source,cv::normalize(ray));};
    if (kind==NativeWindowKind::reciprocal) {
        const auto evidence=reciprocal_witness(gray,centre,unit_project);
        if (evidence.status!=expected) return {};
        const auto c=std::cos(evidence.angle),s=std::sin(evidence.angle);
        const auto local=[&](cv::Point2d p){return cv::Point2d(c*p.x+s*p.y,-s*p.x+c*p.y);};
        return {{evidence.angle,local(evidence.fit),local(evidence.heldout)}};
    }
    const auto& mapping=kind==NativeWindowKind::primary?project:unit_project;
    const auto angles=kind==NativeWindowKind::primary?std::vector<double>{0.}:
        std::vector<double>{std::numbers::pi/2,std::numbers::pi/4,-std::numbers::pi/4};
    std::vector<NativeWindowMatch> matches;
    for (const auto angle:angles) {
        if (classify(gray,pair,centre,mapping,angle).evidence!=expected) continue;
        const auto chart=sample_charts(gray,pair,centre,mapping,angle);
        if (!chart) continue;
        const auto fit=compare_charts((*chart)[0],(*chart)[1],-validation_offset);
        const auto heldout=compare_charts((*chart)[0],(*chart)[1],validation_offset);
        if (fit&&heldout) matches.push_back({angle,cv::Point2d(fit->shift),cv::Point2d(heldout->shift)});
    }
    return matches;
}

void verify_legacy_v1_overlap(const FactoryCapture &capture,const std::filesystem::path &logs) {
    std::array<cv::Mat,2> gray;
    for (std::size_t f=0;f<gray.size();++f) {
        const auto &sensor=capture.image[f];
        const cv::Mat source(int(sensor.height),int(sensor.width),CV_8UC3,
                             const_cast<std::uint8_t *>(sensor.pixels.data()));
        cv::cvtColor(source,gray[f],cv::COLOR_RGB2GRAY);
    }
    const SeamSourceProjection project=[&](std::size_t f,Ray ray)->std::optional<cv::Point2d> {
        const auto point=capture_calibration::project(capture.calibration.lenses[f],capture.camera[f]*ray);
        if (!point || !capture.aperture[f].contains_interpolation_taps({point->x,point->y}))
            return {};
        return point;
    };

    constexpr int sectors=16, columns=8;
    constexpr double rad=std::numbers::pi/180.;
    struct Support {
        std::size_t aligned=0, displaced=0, unmeasured=0, supported_sectors=0;
        // The same minimum support used by the other factory overlap checks.
        bool verified() const {
            const auto measured=aligned+displaced;
            return measured>=8 && aligned*5>=measured*4 && supported_sectors>=3;
        }
    };
    std::array<Support,2> folds{};
    std::ofstream windows(logs/"factory-v1-alignment-windows.csv");
    windows<<"sector,azimuth_degrees,elevation_degrees,primary,primary_reason,measured,right_px,down_px\n";
    for (int sector=0;sector<sectors;++sector) {
        auto &fold=folds[sector%2];
        const auto initial_aligned=fold.aligned;
        for (int column=0;column<columns;++column) {
            const auto azimuth=(sector*columns+column+.5)*360./(sectors*columns);
            const auto theta=azimuth*rad;
            for (double elevation:{-6.,-3.,0.,3.,6.}) {
                const auto phi=elevation*rad;
                const Ray ray{std::cos(phi)*std::cos(theta),std::cos(phi)*std::sin(theta),std::sin(phi)};
                const auto primary=classify(gray,{0,1},ray,project);
                DirectionalWitness witness{primary.evidence,cv::Point2d(primary.shift)};
                if (primary.evidence==Evidence::unmeasured)
                    if (const auto extra=additional_witness(gray,{0,1},ray,project))
                        witness=*extra;
                fold.aligned+=witness.evidence==Evidence::aligned;
                fold.displaced+=witness.evidence==Evidence::displaced;
                fold.unmeasured+=witness.evidence==Evidence::unmeasured;
                windows<<sector<<','<<azimuth<<','<<elevation<<','<<label(primary.evidence)
                       <<','<<reason(primary.failure)<<','<<label(witness.evidence)<<',';
                if (witness.evidence==Evidence::unmeasured)
                    windows<<',';
                else
                    windows<<witness.shift.x<<','<<witness.shift.y;
                windows<<'\n';
            }
        }
        fold.supported_sectors+=fold.aligned>initial_aligned;
    }
    const bool accepted=std::ranges::all_of(folds,[](const auto &fold){return fold.verified();});
    std::ofstream report(logs/"factory-v1-alignment.json");
    report<<"{\"status\":\""<<(accepted?"verified_overlap":"insufficient_source_alignment")
          <<"\",\"folds\":[";
    for (std::size_t i=0;i<folds.size();++i) {
        if (i) report<<',';
        const auto &fold=folds[i];
        report<<"{\"aligned\":"<<fold.aligned<<",\"displaced\":"<<fold.displaced
              <<",\"unmeasured\":"<<fold.unmeasured<<",\"supported_sectors\":"<<fold.supported_sectors
              <<",\"accepted\":"<<std::boolalpha<<fold.verified()<<'}';
    }
    report<<"],\"coordinates\":\"factory-v1-alignment-windows.csv\"}\n";
    windows.close();
    report.close();
    require(windows && report,"Could not record V1 overlap evidence");
    require(accepted,"V1 sensor alignment not confirmed in both sector groups. See logs/factory-v1-alignment.json");
}

double mixed_seam_chart_radius() {
    const auto horizontal=template_radius+maximum_shift;
    return std::atan(angular_step*std::hypot(double(horizontal),double(horizontal+validation_offset)));
}

FactorySeamGeometry review_mixed_seam_geometry(const std::filesystem::path &image,
        const RgbImage &owners,std::span<const RgbImage *const> sources,const SeamSourceProjection &project) {
    return review_native_seam_geometry(image,owners,sources,project,false,true);
}

FactorySeamGeometry review_mixed_seam_geometry(const std::filesystem::path &image,
        const RgbImage &owners,std::span<const RgbImage *const> sources,
        const SeamSourceProjection &project,ObliqueSeamEvidence &oblique) {
    oblique={};
    return review_native_seam_geometry(image,owners,sources,project,true,true,&oblique);
}
FactorySeamGeometry review_mixed_seam_geometry_with_records(const std::filesystem::path &image,
        const RgbImage &owners,std::span<const RgbImage *const> sources,const SeamSourceProjection &project,
        std::vector<NativeSeamObservation> &records,ObliqueSeamEvidence *oblique) {
    records.clear();
    if(oblique)*oblique={};
    return review_native_seam_geometry(image,owners,sources,project,oblique!=nullptr,true,oblique,&records);
}
FactorySeamGeometry review_mixed_streamed_seam_geometry(const std::filesystem::path& image,
        const RgbImage& owners,std::size_t source_count,const std::function<cv::Mat(std::size_t)>& load,
        const SeamSourceProjection& project,std::vector<NativeSeamObservation>* records,ObliqueSeamEvidence* oblique) {
    if(records)records->clear();
    if(oblique)*oblique={};
    return review_native_seam_geometry(image,owners,{},project,oblique!=nullptr,true,oblique,records,source_count,&load);
}
} // namespace panorama::fisheye_cli
