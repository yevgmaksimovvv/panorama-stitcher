#include "fisheye_factory_local_reprojection.hpp"

#include "fisheye_factory.hpp"
#include "fisheye_factory_export_review.hpp"
#include "fisheye_mixed_export.hpp"
#include "fisheye_factory_orientation.hpp"
#include "fisheye_factory_reciprocal.hpp"
#include "fisheye_factory_ring.hpp"
#include "fisheye_seam_replay.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/fisheye_native_matching.hpp"
#include "panorama/native_blend.hpp"
#include "panorama/spherical_view_manifest.hpp"

#include <nlohmann/json.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/optim.hpp>
#include <opencv2/imgproc.hpp>
#ifdef PANORAMA_HAVE_FACTORY_WALL
#include <opencv2/video/tracking.hpp>
#endif
#include <stb_image.h>
#include <stb_image_write.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <numbers>
#include <ranges>
#include <set>
#include <stdexcept>

namespace panorama::fisheye_cli {
SeamNeighbourhoodReview review_wide_factory_seams(const std::filesystem::path&,std::span<const std::uint8_t>,
    const RgbImage&,std::span<const RgbImage* const>,const SeamSourceProjection&,SeamNeighbourhoodGrid,
    std::vector<SeamLandmark>*);

namespace {
using Json=nlohmann::json;
using capture_calibration::Ray;
using State=FactoryEdgeStatus;
using Edge=std::pair<std::size_t,std::size_t>;
namespace fs=std::filesystem;
constexpr double step=2.*std::numbers::pi/2048.;
constexpr double radius=10.,window_offset=12.,tolerance=2.;
constexpr auto colour_limit=NativeBlendConfig{}.maximum_colour_difference;

void require(bool valid,const char* reason) {
    if (!valid) throw std::runtime_error(reason);
}

Json read_json(const fs::path& path) {
    std::ifstream input(path);
    require(bool(input),"Cannot read selected reprojection evidence");
    return Json::parse(input);
}
void write_json(const fs::path& path,const Json& value) {
    std::ofstream out(path);
    out<<value.dump(2)<<'\n';
    out.close();
    require(bool(out),"Cannot write local reprojection evidence");
}
struct Temporary {
    fs::path where;
    ~Temporary() {
        std::error_code error;
        fs::remove_all(where,error);
    }
};
struct Observation {
    State status;
    NativeWindowKind kind;
    cv::Point2d shift;
};
using Ledger=std::map<Edge,Observation>;

State read_state(const std::string& value) {
    if (value=="aligned") return State::aligned;
    if (value=="displaced") return State::displaced;
    require(value=="unmeasured","Malformed local reprojection seam claim");
    return State::unmeasured;
}
std::string_view direction_state(State state) {
    return state==State::aligned?"aligned":state==State::displaced?"displaced":"unmeasured";
}

void read_ledger(Ledger& ledger,const fs::path& file,NativeWindowKind kind,std::size_t state_column,
                 std::size_t shift_column) {
    std::ifstream input(file);
    require(bool(input),"Cannot read native seam claims");
    std::string line;
    std::getline(input,line);
    while (std::getline(input,line)) {
        std::vector<std::string> row;
        std::size_t p=0;
        for(auto q=line.find(',');q!=std::string::npos;q=line.find(',',p)) {
            row.push_back(line.substr(p,q-p));
            p=q+1;
        }
        row.push_back(line.substr(p));
        const Edge key{std::stoull(row.at(0)),std::stoull(row.at(1))};
        const auto status=read_state(row.at(state_column));
        cv::Point2d shift;
        if (status!=State::unmeasured)
            shift={std::stod(row.at(shift_column)),std::stod(row.at(shift_column+1))};
        const Observation claim{status,kind,shift};
        if (kind==NativeWindowKind::primary)
            require(ledger.emplace(key,claim).second,"Repeated native seam edge");
        else {
            auto& base=ledger.at(key);
            require(base.status==State::unmeasured,"Supplement replaced measured geometry");
            base=claim;
        }
    }
}

Ledger read_ledger(const fs::path& result) {
    Ledger out;
    read_ledger(out,result/"seam-geometry.csv",NativeWindowKind::primary,3,5);
    read_ledger(out,result/"seam-geometry-additional.csv",NativeWindowKind::oblique,5,6);
    read_ledger(out,result/"seam-reciprocal.csv",NativeWindowKind::reciprocal,2,4);
    return out;
}

using OwnedImage=std::unique_ptr<stbi_uc,decltype(&stbi_image_free)>;

OwnedImage read_rgba(const fs::path& path,std::size_t w,std::size_t h) {
    int width=0,height=0,channels=0;
    OwnedImage image(stbi_load(path.string().c_str(),&width,&height,&channels,4),stbi_image_free);
    require(image&&channels==4&&std::size_t(width)==w&&std::size_t(height)==h,"Need the selected RGBA panorama");
    return image;
}

std::vector<std::uint8_t> png_bytes(const fs::path& file) {
    std::ifstream input(file,std::ios::binary);
    require(bool(input),"Cannot read exact encoded local reprojection");
    return {std::istreambuf_iterator<char>(input),{}};
}

Ray direction(std::size_t pixel,std::size_t w,std::size_t h) {
    const auto d=equirectangular_direction({double(pixel%w),double(pixel/w)},w,h);
    return {d.x,d.y,d.z};
}
Ray centre(Edge edge,const RgbImage& owners) {
    const auto w=owners.width,h=owners.height;
    require(edge.first<w*h&&edge.second<w*h&&owners.pixels[3*edge.first+1]!=owners.pixels[3*edge.second+1],
            "Unbound local reprojection edge");
    return cv::normalize(direction(edge.first,w,h)+direction(edge.second,w,h));
}

struct Chart {
    Ray front,right,down;
    explicit Chart(Ray unit,double angle=0.):front(unit) {
        const auto longitude=std::atan2(unit[0],unit[2]);
        const Ray east{std::cos(longitude),0.,-std::sin(longitude)},south=unit.cross(east);
        const auto c=std::cos(angle),s=std::sin(angle);
        right=c*east+s*south;
        down=c*south-s*east;
    }
    Ray ray(cv::Point2d p) const {
        return cv::normalize(front+step*(p.x*right+p.y*down));
    }
    cv::Point2d coordinate(Ray world) const {
        const auto front_component=step*world.dot(front);
        return {world.dot(right)/front_component,world.dot(down)/front_component};
    }
    Ray shift(cv::Point2d p) const {return step*(p.x*right+p.y*down);}
};

struct Region {
    Chart chart;
    Ray offset;
    double taper;

    double weight(Ray ray) const {
        if (ray.dot(chart.front)<=0.) return 0.;
        const auto p=chart.coordinate(ray);
        const auto distance=std::hypot(std::max(0.,std::abs(p.x)-radius),
                                       std::max(0.,std::abs(p.y)-radius-window_offset));
        if (distance>=taper) return 0.;
        const auto t=1.-distance/taper;
        return t*t*(3.-2.*t);
    }

};

Ray move(Ray input,std::span<const Region> regions,bool coherent) {
    const auto unit=cv::normalize(input);
    Ray movement{};
    double sum=0.;
    for (const auto& region:regions) {
        const auto w=region.weight(unit);
        if (coherent) {
            if (w>sum) {
                sum=w;
                movement=w*region.offset;
            }
        } else {
            sum+=w;
            movement+=w*region.offset;
        }
    }
    if (!coherent) movement/=std::max(1.,sum);
    return movement==Ray{}?input:cv::normalize(unit+movement);
}

std::array<cv::Mat,2> native_gray(const FactoryCapture& capture) {
    std::array<cv::Mat,2> gray;
    for (std::size_t lens=0;lens<2;++lens) {
        const auto& input=capture.image[lens];
        const cv::Mat rgb(int(input.height),int(input.width),CV_8UC3,const_cast<std::uint8_t*>(input.pixels.data()));
        cv::cvtColor(rgb,gray[lens],cv::COLOR_RGB2GRAY);
    }
    return gray;
}

SeamSourceProjection project_native(const FactoryCapture& capture,const FactoryRayMap& map) {
    return [&capture,&map](std::size_t sensor,Ray ray)->std::optional<cv::Point2d> {
        const auto point=capture_calibration::project(capture.calibration.lenses[sensor],map(sensor,ray));
        if (!point || !capture.aperture[sensor].contains_interpolation_taps({point->x,point->y})) return {};
        return point;
    };
}

std::vector<Region> measured_regions(const Ledger& ledger,NativeWindowKind kind,const RgbImage& owners,
        const std::array<cv::Mat,2>& gray,const SeamSourceProjection& project) {
    std::vector<Region> regions;
    for (const auto& [edge,state]:ledger) {
        if (state.kind!=kind || state.status!=State::displaced) continue;
        const auto middle=centre(edge,owners);
        const auto found=recover_factory_windows(gray,middle,project,kind,state.status);
        require(!found.empty(),"Measured displacement has no reproducible source template");
        const auto& witness=found.front();
        const Chart chart(middle,witness.angle);
        const auto value=kind==NativeWindowKind::oblique?witness.first_shift:(witness.first_shift+witness.second_shift)*.5;
        const auto taper=2.*(kind==NativeWindowKind::oblique?cv::norm(value):
            std::max(cv::norm(witness.first_shift),cv::norm(witness.second_shift)));
        regions.push_back({chart,chart.shift(value),taper});
    }
    return regions;
}

void connect_coherent_regions(std::vector<Region>& regions,const Ledger& ledger,const RgbImage& owners,
        const std::array<cv::Mat,2>& gray,const SeamSourceProjection& project) {
    std::set<Edge> added;
    for (bool expanded=true;expanded;) {
        expanded=false;
        for (const auto& [edge,state]:ledger) {
            if (state.kind!=NativeWindowKind::oblique || state.status!=State::aligned || added.contains(edge)) continue;
            const auto middle=centre(edge,owners);
            const auto value=Chart(middle).shift(state.shift);
            const Region* nearest=nullptr;
            double distance=2.*radius*step;
            for (const auto& region:regions) {
                const auto angle=std::atan2(cv::norm(middle.cross(region.chart.front)),middle.dot(region.chart.front));
                if (angle<distance && cv::norm(region.offset-value)<=step) {
                    nearest=&region;
                    distance=angle;
                }
            }
            if (!nearest) continue;
            const auto support=*nearest;
            const auto found=recover_factory_windows(gray,middle,project,state.kind,state.status);
            require(!found.empty(),"Connected seam evidence has no reproducible template");
            for (const auto& witness:found)
                regions.push_back({Chart(middle,witness.angle),support.offset,support.taper});
            added.insert(edge);
            expanded=true;
        }
    }
}

std::array<double,3> source_rgb(const FactoryCapture& capture,std::size_t source,cv::Point2d p) {
    static const auto linear=detail::native_fisheye::linear_table();
    return detail::native_fisheye::native_rgb(capture.image[source],{p.x,p.y},linear);
}

std::uint8_t code(double value) {
    return std::uint8_t(std::lround(255.*linear_to_srgb(std::clamp(value,0.,1.))));
}

void write_oblique(const fs::path& directory,const FactorySeamGeometry& geometry,const ReciprocalSeamEvidence& reciprocal) {
    std::size_t aligned=0,displaced=0;
    for (const auto& edge:geometry.edges) if (edge.primary==State::unmeasured) {
        aligned+=edge.measured==State::aligned;
        displaced+=edge.measured==State::displaced;
    }
    Json report={
        {"status","measured"},{"image","panorama.png"},{"owners","source-map.png"},
        {"scope","previously_unmeasured_source_boundaries"},{"method","bidirectional_native_patch_correlation_at_oblique_angles"},
        {"ray_convention","unit_world_direction"},{"primary_edges","seam-geometry.csv"},
        {"edges","seam-geometry-additional.csv"},{"mask","seam-geometry-additional.png"},
        {"previously_unmeasured",geometry.unmeasured},{"additional_aligned",aligned},
        {"additional_displaced",displaced},{"still_unmeasured",reciprocal.attempted},
        {"reciprocal",{{"status","measured"},{"scope","unmeasured_after_oblique_review"},
            {"edges","seam-reciprocal.csv"},{"mask","seam-reciprocal.png"},{"attempted",reciprocal.attempted},
            {"aligned",reciprocal.aligned},{"displaced",reciprocal.displaced},
            {"unmeasured",reciprocal.attempted-reciprocal.aligned-reciprocal.displaced}}}};
    if(reciprocal.depth) {
        const auto& evidence=*reciprocal.depth;
        auto& depth=report["reciprocal"]["depth_observability"];
        depth={{"scope","unmeasured_reciprocal_edges"},{"evaluated",evidence.evaluated},
               {"directional_texture",evidence.one_directional},{"insufficient_normal_motion",evidence.ambiguous}};
        if(evidence.ambiguous)depth["mask"]=reciprocal_depth_mask_name;
    }
    write_json(directory/"oblique-seam-review.json",report);
}

struct SourceGradient {Ray low,high;};
using GradientAt=std::function<std::optional<SourceGradient>(std::size_t,std::size_t)>;
using SourceColour=std::function<std::optional<Ray>(std::size_t,std::size_t)>;

std::array<std::size_t,4> adjacent_pixels(std::size_t p,std::size_t w,std::size_t h) {
    const auto x=p%w,row=p-x;
    return {row+(x+w-1)%w,row+(x+1)%w,p>=w?p-w:w*h,p+w};
}

double gradient_error(const SourceGradient& gradient,const std::uint8_t* image,Edge edge) {
    static const auto linear=detail::native_fisheye::linear_table();
    const auto [p,q]=edge;
    double excess=0.;
    for(std::size_t c=0;c<3;++c) {
        const auto slope=linear[image[4*p+c]]-linear[image[4*q+c]];
        excess=std::max({excess,gradient.low[c]-slope,slope-gradient.high[c]});
    }
    return excess;
}

std::optional<double> gradient_error(const GradientAt& source,const std::uint8_t* image,Edge edge) {
    const auto measured=source(edge.first,edge.second);
    if (!measured) return {};
    return gradient_error(*measured,image,edge);
}

bool new_colour_excess(std::optional<double> before,std::optional<double> after) {
    return !after || (*after>colour_limit&&(!before||*after>*before+1.e-12));
}

struct GradientCorrection {
    std::vector<std::size_t> pixels;
    Json attempts=Json::array();
};

GradientCorrection project_source_gradients(Edge conflict,const RgbImage& owners,const RgbImage& nadir,
        std::span<const std::uint8_t> support,const std::uint8_t* basis,std::vector<std::uint8_t>& selected,
        const SourceColour& sample,const GradientAt& original,const GradientAt& projected) {
    struct Pixel {
        std::size_t index,depth;
        Ray principal,difference;
        double prior_fraction;
    };
    static const auto linear=detail::native_fisheye::linear_table();
    const auto [p,q]=conflict;
    const auto w=owners.width,h=owners.height;
    const auto read=[&](std::size_t k) {
        return Ray{linear[selected[4*k]],linear[selected[4*k+1]],linear[selected[4*k+2]]};
    };
    std::vector<Pixel> pixels;
    std::map<std::size_t,std::size_t> index;
    const auto add=[&](std::size_t k,std::size_t depth) {
        if(k>=w*h||!support[k]||nadir.pixels[3*k]||index.contains(k))return;
        const auto owner=owners.pixels[3*k+1]-1;
        const auto a=sample(owner,k),b=sample(1-owner,k);
        if(!a||!b)return;
        const auto difference=*b-*a;
        const auto norm=difference.dot(difference);
        const auto prior=norm>0.?std::clamp((read(k)-*a).dot(difference)/norm,0.,.5):0.;
        index.emplace(k,pixels.size());
        pixels.push_back({k,depth,*a,difference,prior});
    };
    add(p,0);add(q,0);
    GradientCorrection proof;
    if(pixels.empty())return proof;
    const auto rejects=[&](Edge e) {
        return new_colour_excess(gradient_error(original,basis,e),gradient_error(projected,selected.data(),e));
    };
    // Use existing template support for the search cap and reserve one final RGB
    // quantization step in linear light. Verify the actual codes independently.
    const auto reserve=linear[255]-linear[254];
    for(std::size_t depth=0;depth<=std::size_t(radius);++depth) {
        for(std::size_t i=0;i<pixels.size();++i) {
            const auto one=pixels[i];
            if(one.depth>=depth)continue;
            for(const auto neighbour:adjacent_pixels(one.index,w,h))add(neighbour,one.depth+1);
        }
        // Keep the dense local optimization bounded. Larger regions need
        // a sparse solver before they can be considered for publication.
        if(pixels.size()>32) {
            proof.attempts.push_back({{"depth",depth},{"pixels",pixels.size()},{"status","local_solver_budget"}});
            break;
        }
        const int dimension=int(pixels.size()),constant=2*dimension;
        cv::Mat objective=cv::Mat::zeros(1,constant,CV_64F),matrix,solution;
        std::vector<cv::Mat> rows;
        const auto row=[&]()->cv::Mat {return cv::Mat::zeros(1,constant+1,CV_64F);};
        bool have_bounds=true;
        for(int i=0;i<dimension;++i) {
            const auto pixel=pixels[i];
            const int deviation=dimension+i;
            auto upper=row(),lower=row(),range=row();
            range.at<double>(0,i)=1.; range.at<double>(0,constant)=.5;
            upper.at<double>(0,i)=1.; upper.at<double>(0,deviation)=-1.;
            upper.at<double>(0,constant)=pixel.prior_fraction;
            lower.at<double>(0,i)=-1.; lower.at<double>(0,deviation)=-1.;
            lower.at<double>(0,constant)=-pixel.prior_fraction;
            rows.push_back(range);rows.push_back(upper);rows.push_back(lower);
            objective.at<double>(0,deviation)=-std::max(cv::norm(pixel.difference),1./255.);
            for(const auto neighbour:adjacent_pixels(pixel.index,w,h)) {
                if(neighbour>=w*h)continue;
                const auto hit=index.find(neighbour);
                if(hit!=index.end()&&hit->second<=std::size_t(i))continue;
                const auto after=projected(pixel.index,neighbour);
                if(!after){have_bounds=false;continue;}
                const auto before=gradient_error(original,basis,{pixel.index,neighbour});
                const auto allowance=std::max(colour_limit,before.value_or(0.))-reserve;
                const auto offset=pixel.principal-(hit!=index.end()?pixels[hit->second].principal:read(neighbour));
                for(std::size_t c=0;c<3;++c) {
                    auto hi=row(),lo=row();
                    hi.at<double>(0,i)=pixel.difference[c];lo.at<double>(0,i)=-pixel.difference[c];
                    if(hit!=index.end()) {
                        const auto j=int(hit->second);
                        const auto delta=pixels[j].difference[c];
                        hi.at<double>(0,j)=-delta;lo.at<double>(0,j)=delta;
                    }
                    hi.at<double>(0,constant)=after->high[c]+allowance-offset[c];
                    lo.at<double>(0,constant)=offset[c]-after->low[c]+allowance;
                    rows.push_back(hi);rows.push_back(lo);
                }
            }
        }
        Json attempt={{"depth",depth},{"pixels",dimension},{"inequalities",rows.size()}};
        if(!have_bounds) {
            attempt["status"]="missing_source_gradient";
            proof.attempts.push_back(attempt);
            continue;
        }
        cv::vconcat(rows,matrix);
        const auto status=cv::solveLP(objective,matrix,solution);
        attempt["lp_status"]=status;
        if(status<0) {
            attempt["status"]="infeasible_source_mixes";
            proof.attempts.push_back(attempt);
            continue;
        }
        if(solution.rows!=constant||solution.cols!=1||solution.type()!=CV_64F||!cv::checkRange(solution)) {
            attempt["status"]="nonfinite_source_mix_solution";
            proof.attempts.push_back(attempt);
            continue;
        }
        std::vector<std::array<std::uint8_t,3>> previous;
        previous.reserve(pixels.size());
        bool clipped=false;
        for(int i=0;i<dimension;++i) {
            const auto& pixel=pixels[i];
            auto* rgb=selected.data()+4*pixel.index;
            previous.push_back({rgb[0],rgb[1],rgb[2]});
            const auto f=std::clamp(solution.at<double>(i,0),0.,.5);
            for(std::size_t c=0;c<3;++c) {
                rgb[c]=code(pixel.principal[c]+f*pixel.difference[c]);
                clipped|=(rgb[c]==0||rgb[c]==255)&&rgb[c]!=previous.back()[c];
            }
        }
        bool passes=!clipped&&!rejects(conflict);
        for(const auto& pixel:pixels)for(const auto neighbour:adjacent_pixels(pixel.index,w,h)) {
            if(neighbour<w*h)passes&=!rejects({pixel.index,neighbour});
        }
        attempt["status"]=passes?"selected":"encoded_gradient_refused";
        proof.attempts.push_back(attempt);
        if(passes) {
            for(std::size_t i=0;i<pixels.size();++i) {
                const auto at=pixels[i].index;
                if(!std::equal(previous[i].begin(),previous[i].end(),selected.data()+4*at))proof.pixels.push_back(at);
            }
            return proof;
        }
        for(std::size_t i=0;i<pixels.size();++i)
            std::copy(previous[i].begin(),previous[i].end(),selected.data()+4*pixels[i].index);
    }
    return proof;
}

struct Rendered {
    fs::path directory;
    FactorySeamGeometry geometry;
    Ledger claims;
    std::size_t changed=0,affected_edges=0;
    Json gradient_corrections=Json::array();
};

Rendered render_trial(const fs::path& directory,const fs::path& prior,const FactoryCapture& capture,
        const RgbImage& owners,std::span<const std::array<double,3>> gains,
        const FactoryRayMap& before,const FactoryRayMap& map,std::span<const Region> regions,
        const std::function<bool(Ray)>& external_support={},bool observe_depth=false) {
    require(fs::create_directories(directory),"Cannot stage local reprojection candidate");
    const auto w=owners.width,h=owners.height,area=w*h;
    const auto project=project_native(capture,map);
    const auto previous_project=project_native(capture,before);
    const auto coverage=read_rgb8(prior/"export-coverage.png");
    const auto nadir=read_rgb8(prior/"nadir-review.png");
    auto aperture=read_rgb8(prior/"aperture-count.png");
    require(coverage.width==w&&coverage.height==h&&nadir.width==w&&nadir.height==h&&aperture.width==w&&aperture.height==h,
            "The original masks differ from the selected output grid");
    const auto old=read_rgba(prior/"panorama.png",w,h);
    const auto sample=[&](std::size_t lens,std::size_t p,std::size_t width)->std::optional<SphericalSourceSample> {
        require(width==w,"Fixed owners use the selected output resolution");
        const auto ray=direction(p,w,h);
        const auto d=map(lens,ray);
        const auto pixel=capture_calibration::project(capture.calibration.lenses[lens],d);
        if (!pixel||!capture.aperture[lens].contains_interpolation_taps({pixel->x,pixel->y})) return {};
        auto colour=source_rgb(capture,lens,*pixel);
        for(auto& channel:colour) {
            require(std::isfinite(channel)&&channel>=-1.e-12&&channel<=1.+1.e-12,
                "Invalid linear native colour in meridian render");
            channel=std::clamp(channel,0.,1.);
        }
        return SphericalSourceSample{colour,1.-d[2]};
    };
    SphericalComposition composition;
    composition.applied_gains.assign(gains.begin(),gains.end());
    composition.owner.resize(area);
    composition.rgb={w,h,std::vector<std::uint8_t>(3*area)};
    std::vector<std::uint8_t> support(area);
    for (std::size_t p=0;p<area;++p) {
        const auto owner=owners.pixels[3*p+1];
        const std::array acquired{sample(0,p,w),sample(1,p,w)};
        const auto count=unsigned(bool(acquired[0]))+unsigned(bool(acquired[1]));
        require(owner>0 && owner<=2 && acquired[owner-1] && count && old.get()[4*p+3]==255&&
                coverage.pixels[3*p]==255,"Local reprojection lost acquired support");
        ++composition.covered;
        composition.overlaps+=count==2;
        composition.owner[p]=owner-1;
        const auto& native=acquired[owner-1]->linear_rgb;
        for (std::size_t c=0;c<3;++c)
            composition.rgb.pixels[3*p+c]=code(native[c]*gains[owner-1][c]);
        const auto d=direction(p,w,h);
        support[p]=external_support?external_support(d):std::ranges::any_of(regions,[&](const auto& region){return region.weight(d)>0.;});
        if (support[p]) std::fill_n(aperture.pixels.begin()+3*p,3,std::uint8_t(127*count));
    }
    const auto direct=directory/"direct.png",blend=directory/"blend",result=directory/"result";
    write_coverage_png(direct,composition.rgb,coverage);
    const auto audit=blend_factory_capture(direct,blend,owners,composition,sample,true);
    const auto image=audit.used_local_tone?blend/"direct-tone.png":
        audit.used_multiband?blend/"transition-preview.png":direct;
    const auto rendered=read_rgba(image,w,h);
    std::vector<std::uint8_t> selected(old.get(),old.get()+4*area),changed(area);
    Rendered proof;
    proof.directory=result;
    for (std::size_t p=0;p<area;++p) {
        require(rendered.get()[4*p+3]==old.get()[4*p+3],"Local blend changed alpha");
        if (!support[p]) continue;
        const auto source=rendered.get()+4*p,previous=old.get()+4*p;
        if (std::equal(previous,previous+3,source)) continue;
        require(!nadir.pixels[3*p],"Local reprojection changed the nadir review area");
        changed[p]=1;
        ++proof.changed;
        const auto owner=owners.pixels[3*p+1]-1;
        const auto p0=project(owner,direction(p,w,h));
        require(p0.has_value(),"Changed colour lacks a selected native lens");
        const auto raw=source_rgb(capture,owner,*p0);
        for (std::size_t c=0;c<3;++c) {
            if ((source[c]==0||source[c]==255)&&previous[c]!=0&&previous[c]!=255)
                require(code(raw[c]*gains[owner][c])==source[c],"New extreme colour lacks native support");
        }
        std::copy_n(source,4,selected.data()+4*p);
    }
    require(proof.changed>0,"Local reprojection changed no encoded pixels");
    const auto source_colour=[&](const SeamSourceProjection& mapping,std::size_t lens,std::size_t p)->std::optional<Ray> {
        const auto at=mapping(lens,direction(p,w,h));
        if(!at)return {};
        const auto raw=source_rgb(capture,lens,*at);
        Ray rgb;
        for(std::size_t c=0;c<3;++c)rgb[c]=std::clamp(raw[c]*gains[lens][c],0.,1.);
        return rgb;
    };
    const SourceColour sample_projected=[&](std::size_t lens,std::size_t p){return source_colour(project,lens,p);};
    const auto measure=[&](const SeamSourceProjection& mapping,std::size_t p,std::size_t q)->std::optional<SourceGradient> {
        std::optional<SourceGradient> bounds;
        for(std::size_t lens=0;lens<2;++lens) {
            const auto one=source_colour(mapping,lens,p),two=source_colour(mapping,lens,q);
            if(!one||!two)continue;
            const auto slope=*one-*two;
            if(!bounds)bounds=SourceGradient{slope,slope};
            else for(std::size_t c=0;c<3;++c) {
                bounds->low[c]=std::min(bounds->low[c],slope[c]);
                bounds->high[c]=std::max(bounds->high[c],slope[c]);
            }
        }
        return bounds;
    };
    const GradientAt prior_gradient=[&](std::size_t p,std::size_t q){return measure(previous_project,p,q);};
    const GradientAt projected_gradient=[&](std::size_t p,std::size_t q){return measure(project,p,q);};
    const auto check_colour=[&] {
        Json failures=Json::array();
        proof.affected_edges=0;
        for(std::size_t p=0;p<area;++p)for(const auto q:{p-p%w+(p+1)%w,p+w}) {
            if(q>=area||(!changed[p]&&!changed[q]))continue;
            ++proof.affected_edges;
            const auto old_error=gradient_error(prior_gradient,old.get(),{p,q});
            const auto new_error=gradient_error(projected_gradient,selected.data(),{p,q});
            if(new_colour_excess(old_error,new_error))failures.push_back({{"edge",{p,q}},
                {"before",old_error?Json(*old_error):Json(nullptr)},{"candidate",new_error?Json(*new_error):Json(nullptr)}});
        }
        return failures;
    };
    auto colour_failures=check_colour();
    if(!colour_failures.empty()) {
        for(const auto& failure:colour_failures) {
            const auto endpoints=failure.at("edge").get<std::array<std::size_t,2>>();
            const Edge edge{endpoints[0],endpoints[1]};
            if(!new_colour_excess(gradient_error(prior_gradient,old.get(),edge),
                                  gradient_error(projected_gradient,selected.data(),edge)))continue;
            const auto correction=project_source_gradients(edge,owners,nadir,support,old.get(),selected,
                                                           sample_projected,prior_gradient,projected_gradient);
            proof.gradient_corrections.push_back({{"edge",endpoints},{"pixels",correction.pixels.size()},
                                                   {"attempts",correction.attempts}});
            for(const auto at:correction.pixels)
                changed[at]=!std::equal(old.get()+4*at,old.get()+4*at+3,selected.data()+4*at);
        }
        proof.changed=std::count(changed.begin(),changed.end(),1);
        colour_failures=check_colour();
    }
    if(!proof.gradient_corrections.empty())
        write_json(directory/"gradient-corrections.json",proof.gradient_corrections);
    if (!colour_failures.empty()) {
        write_json(directory/"colour-refusal.json",{{"stage",directory.filename().string()},
            {"candidate_edges",proof.affected_edges},{"refused_edges",colour_failures}});
        throw std::runtime_error("Local reprojection created or worsened an encoded colour transition");
    }
    require(fs::create_directory(result),"Could not stage checked local warp");
    require(stbi_write_png((result/"panorama.png").string().c_str(),int(w),int(h),4,selected.data(),int(4*w)),
            "Could not write corrected RGBA");
    for (const char* mask:{"source-map.png","export-coverage.png","nadir-review.png"})
        fs::create_hard_link(prior/mask,result/mask);
    write_rgb_png(result/"aperture-count.png",aperture);
    write_spherical_view_manifest(result,"panorama");
    proof.geometry=review_factory_seam_geometry(capture,result/"panorama.png",owners,&map,true,true);
    const auto reciprocal=review_reciprocal_factory_seams(capture,result,owners,map,proof.geometry.edges,observe_depth);
    write_oblique(result,proof.geometry,reciprocal);
    proof.claims=read_ledger(result);
    return proof;
}

double angular_error(Ray a,Ray b) {return std::atan2(cv::norm(a.cross(b)),a.dot(b))/step;}

template<class Pullback>
double mapping_topology(const RgbImage& owners,const Pullback& pullback) {
    const auto w=owners.width,h=owners.height;
    struct Vertex {Ray basis,changed;bool supported;};
    const auto row=[&](std::size_t y,std::vector<Vertex>& nodes) {
        for(std::size_t x=0;x<w;++x) {
            const auto v=direction(y*w+x,w,h);
            const auto b=pullback(v);
            nodes[x]={v,b,cv::norm(v-b)>1.e-13};
        }
    };
    constexpr std::array triangles{std::array{0,1,2},std::array{1,3,2},std::array{0,1,3},std::array{0,3,2}};
    const auto area=[](const std::array<Ray,4>& positions,const std::array<int,3>& ids) {
        const auto& a=positions[ids[0]];
        return a.dot((positions[ids[1]]-a).cross(positions[ids[2]]-a));
    };
    std::vector<Vertex> upper(w),lower(w);
    row(0,upper);
    double minimum=1.;
    for(std::size_t y=1;y<h;++y) {
        row(y,lower);
        for(std::size_t x=0;x<w;++x) {
            const auto q=(x+1)%w;
            const auto &a=upper[x],&b=upper[q],&c=lower[x],&d=lower[q];
            if(!(a.supported||b.supported||c.supported||d.supported))continue;
            const std::array base{a.basis,b.basis,c.basis,d.basis},changed{a.changed,b.changed,c.changed,d.changed};
            for(const auto& triple:triangles) {
                const auto original=area(base,triple);
                require(std::isfinite(original)&&original!=0.,"Base projection has a degenerate cell");
                const auto ratio=area(changed,triple)/original;
                require(std::isfinite(ratio)&&ratio>0.,"Local reprojection folds a spherical cell");
                minimum=std::min(minimum,ratio);
            }
        }
        std::swap(upper,lower);
    }
    return minimum;
}

double topology(const RgbImage& owners,std::span<const Region> first,std::span<const Region> second) {
    return mapping_topology(owners,[&](Ray ray){return move(move(ray,second,true),first,false);});
}

std::optional<Ray> inverse(Ray target,const std::function<Ray(Ray)>& map) {
    const Chart chart(target);
    auto at=target;
    const auto sample=[&](Ray ray) {
        const auto v=map(ray);
        return cv::Point2d(v.dot(chart.right),v.dot(chart.down));
    };
    constexpr double delta=step/16.;
    for (int pass=0;pass<32;++pass) {
        const auto error=cv::norm(map(at)-target);
        if (error<1.e-10) return at;
        const Chart current(at);
        const auto shifted=[&](double x,double y){return cv::normalize(at+x*current.right+y*current.down);};
        const auto dx=(sample(shifted(delta,0.))-sample(shifted(-delta,0.)))/(2.*delta);
        const auto dy=(sample(shifted(0.,delta))-sample(shifted(0.,-delta)))/(2.*delta);
        const auto residual=sample(at);
        const auto determinant=dx.cross(dy);
        if (std::abs(determinant)<=1.e-8) return {};
        const auto x=-residual.cross(dy)/determinant,y=-dx.cross(residual)/determinant;
        bool improved=false;
        for (double fraction=1.;fraction>=1./256.;fraction*=.5) {
            const auto update=shifted(fraction*x,fraction*y);
            if (cv::norm(map(update)-target)>=error) continue;
            at=update;
            improved=true;
            break;
        }
        if (!improved) return {};
    }
    return {};
}

constexpr int anchor_side=65;

struct AnchorChart {
    std::array<cv::Mat,3> gray;
    cv::Mat safe;
};

AnchorChart project_anchor(const Chart& chart,const std::array<cv::Mat,2>& native,const cv::Mat& encoded,
                            const SeamSourceProjection& project,int side=anchor_side) {
    AnchorChart result;
    cv::Mat valid(side,side,CV_8U,cv::Scalar(255));
    cv::Mat map(side,side,CV_32FC2,cv::Scalar(-1,-1));
    for(std::size_t lens=0;lens<2;++lens) {
        map.setTo(cv::Scalar(-1,-1));
        for(int y=0;y<side;++y)for(int x=0;x<side;++x) {
            const auto ray=chart.ray({double(x-side/2),double(y-side/2)});
            const auto point=project(lens,ray);
            if(!point){valid.at<std::uint8_t>(y,x)=0;continue;}
            map.at<cv::Vec2f>(y,x)={float(point->x),float(point->y)};
        }
        cv::remap(native[lens],result.gray[lens],map,{},cv::INTER_LINEAR);
    }
    cv::Mat padded;
    cv::copyMakeBorder(encoded,padded,0,0,1,1,cv::BORDER_WRAP);
    for(int y=0;y<side;++y)for(int x=0;x<side;++x) {
        const auto ray=chart.ray({double(x-side/2),double(y-side/2)});
        const auto p=equirectangular_coordinate({ray[0],ray[1],ray[2]},encoded.cols,encoded.rows);
        map.at<cv::Vec2f>(y,x)={float(p.x+1.),float(p.y)};
    }
    cv::remap(padded,result.gray[2],map,{},cv::INTER_LINEAR,cv::BORDER_REPLICATE);
    constexpr int size=2*int(radius)+1;
    cv::erode(valid,result.safe,cv::Mat::ones(size,size,CV_8U),{-1,-1},1,cv::BORDER_CONSTANT,cv::Scalar(0));
    return result;
}

Json replay_anchor(Edge edge,const Observation& proof,const RgbImage& owners,const std::array<cv::Mat,2>& gray,
        const cv::Mat& output,const SeamSourceProjection& previous,const SeamSourceProjection& selected,
        const std::function<Ray(Ray)>& pullback) {
    const auto mid=centre(edge,owners);
    const auto possibilities=recover_factory_windows(gray,mid,previous,proof.kind,proof.status);
    for (const auto& source:possibilities) {
        const Chart chart(mid,source.angle);
        const auto layers=project_anchor(chart,gray,output,selected);
        const std::array shifts{source.first_shift,source.second_shift};
        Json windows=Json::array();
        for (std::size_t i=0;i<shifts.size();++i) {
            const cv::Point2d at{0.,i==0?-window_offset:window_offset};
            const auto a=chart.ray(at),b=chart.ray(at+shifts[i]);
            const auto corrected=inverse(b,pullback);
            if (!corrected || angular_error(a,*corrected)>tolerance) break;
            const auto predicted=chart.coordinate(*corrected)+cv::Point2d(anchor_side/2,anchor_side/2);
            const cv::Point first(anchor_side/2,anchor_side/2+int(at.y));
            const cv::Point second(cvRound(predicted.x),cvRound(predicted.y));
            constexpr export_review::CorrelationWindow test{int(radius),8,.85,.03};
            const auto left=export_review::reciprocal_match(layers.gray[0],layers.gray[2],layers.safe,first,test);
            const auto right=export_review::reciprocal_match(layers.gray[1],layers.gray[2],layers.safe,second,test);
            if (!left||!right||cv::norm(*left-first)>tolerance||cv::norm(cv::Point2d(*right)-predicted)>tolerance||
                cv::norm(*left-*right)>tolerance) break;
            windows.push_back({{"window",i},{"native_before_px",angular_error(a,b)},
                {"native_after_px",angular_error(a,*corrected)},{"encoded_first_error_px",cv::norm(*left-first)},
                {"encoded_second_error_px",cv::norm(cv::Point2d(*right)-predicted)},
                {"encoded_between_sources_px",cv::norm(*left-*right)}});
        }
        if (windows.size()==shifts.size())return {{"edge",{edge.first,edge.second}},
            {"previous",direction_state(proof.status)},{"windows",windows}};
    }
    return nullptr;
}

void verify_claims(const Ledger& before,const Ledger& selected,const RgbImage& owners,
        const std::array<cv::Mat,2>& gray,const cv::Mat& output,const SeamSourceProjection& prior,
        const SeamSourceProjection& after,const std::function<Ray(Ray)>& move_to_prior,std::string_view basis,Json& evidence) {
    require(before.size()==selected.size(),"Local reprojection changed seam topology or ownership");
    for (const auto& [edge,state]:before) {
        const auto final=selected.at(edge).status;
        require(final!=State::displaced,"Local reprojection retains a measured displacement");
        if (state.status==State::unmeasured || final==State::aligned)continue;
        auto proof=replay_anchor(edge,state,owners,gray,output,prior,after,move_to_prior);
        require(!proof.is_null(),"A measured transition lost its encoded anchor");
        proof["basis"]=basis;
        evidence.push_back(std::move(proof));
    }
}

std::size_t verify_fixed_windows(const fs::path& work,const fs::path& before,const fs::path& after,
        const RgbImage& owners,const FactoryCapture& capture,const FactoryRayMap& prior,const FactoryRayMap& selected) {
    const auto baseline=png_bytes(before/"panorama.png"),candidate=png_bytes(after/"panorama.png");
    const auto first=project_native(capture,prior),second=project_native(capture,selected);
    const std::array<const RgbImage*,2> images{&capture.image[0],&capture.image[1]};
    constexpr std::array<std::array<double,2>,4> grids{{{-33.,17.},{17.,-33.},{0.,0.},{33.,-17.}}};
    std::size_t confirmations=0;
    for(std::size_t fold=0;fold<grids.size();++fold) {
        const SeamNeighbourhoodGrid grid{grids[fold][0],grids[fold][1],{}};
        const auto source=work/("fold-"+std::to_string(fold)+"-before");
        const auto output=work/("fold-"+std::to_string(fold)+"-after");
        fs::create_directory(source);
        fs::create_directory(output);
        std::vector<SeamLandmark> queries;
        const auto measured=review_wide_factory_seams(source,baseline,owners,images,first,grid,&queries);
        std::erase_if(queries,[](const auto& p){return p.status!=SeamLandmarkStatus::confirmed;});
        require(!queries.empty()&&queries.size()==measured.confirmed,"Missing fixed native controls");
        const auto replayed=replay_wide_factory_seams(output,candidate,owners,images,second,grid,queries);
        require(replayed.confirmed==queries.size(),"A fixed native or encoded correspondence regressed");
        confirmations+=replayed.confirmed;
    }
    return confirmations;
}

#include "fisheye_factory_verified_plane.inc"
#ifdef PANORAMA_HAVE_FACTORY_WALL
#include "fisheye_factory_observed_wall.inc"
Json replay_reversed(Edge edge,const Observation& proof,const RgbImage& owners,const std::array<cv::Mat,2>& gray,
        const cv::Mat& output,const SeamSourceProjection& previous,const SeamSourceProjection& selected,
        const std::function<Ray(Ray)>& pullback) {
    const auto mid=centre(edge,owners);
    for(const auto& source:recover_factory_windows(gray,mid,previous,proof.kind,proof.status)) {
        const Chart chart(mid,source.angle);
        const auto layers=project_anchor(chart,gray,output,selected);
        const std::array shifts{source.first_shift,source.second_shift};
        Json windows=Json::array();
        for(std::size_t i=0;i<shifts.size();++i){
            const cv::Point2d at{0.,i==0?-window_offset:window_offset};
            const auto prior=chart.ray(at),b=chart.ray(at+shifts[i]);
            const auto a=inverse(prior,pullback);
            if(!a||angular_error(*a,b)>tolerance)break;
            const auto first=chart.coordinate(*a)+cv::Point2d(anchor_side/2,anchor_side/2);
            const auto second=chart.coordinate(b)+cv::Point2d(anchor_side/2,anchor_side/2);
            const cv::Point left_cell(cvRound(first.x),cvRound(first.y)),right_cell(cvRound(second.x),cvRound(second.y));
            constexpr export_review::CorrelationWindow test{int(radius),8,.85,.03};
            const auto left=export_review::reciprocal_match(layers.gray[0],layers.gray[2],layers.safe,left_cell,test);
            const auto right=export_review::reciprocal_match(layers.gray[1],layers.gray[2],layers.safe,right_cell,test);
            if(!left||!right||cv::norm(cv::Point2d(*left)-first)>tolerance||
                cv::norm(cv::Point2d(*right)-second)>tolerance||cv::norm(*left-*right)>tolerance)break;
            windows.push_back({{"native_before_px",angular_error(prior,b)},{"native_after_px",angular_error(*a,b)}});
        }
        if(windows.size()==shifts.size())return {{"edge",{edge.first,edge.second}},{"windows",windows}};
    }
    return nullptr;
}
#endif

void publish(const fs::path& output,const fs::path& prior,const Rendered& result,Json evidence, const char* backup_name="factory-local-basis") {
    const auto& directory=result.directory;
    const auto source=read_json(prior/"export-report.json");
    auto report=source;
    for(const char* item:{"encoded_landmark_review","selected_seam_review","review_mask"})report.erase(item);
    for(const char* item:{"sources.csv","factory-inner-aperture.json","factory-ring-selection.json",
          "ring-validation.csv","ring-attempts.csv","ring-sift-validation.csv","ring-patch-validation.csv",
          "ring-axial-folds.csv","ring-axial-grid.csv","factory-shared-wide-seams.csv",
          "ring-refined-local-folds.csv","ring-refined-axial-folds.csv","ring-refined-local-grid.csv",
          "ring-refined-axial-grid.csv","factory-imu-horizon.json","factory-imu-window.json","factory-imu-lines.csv"})
        if(fs::is_regular_file(prior/item))fs::create_hard_link(prior/item,directory/item);
    if(evidence.value("scope","")=="observed_wall_fixed_owners") {
        report["model"]="capture_metadata_v3_observed_vertical_plane";
        report["geometry_review"]["kind"]="heldout_local_plane_fixed_owners";
    }
    if(evidence.value("scope","")=="observed_horizontal_fixed_owners") {
        report["model"]="capture_metadata_v3_observed_vertical_and_horizontal_planes";
        report["geometry_review"]["kind"]="heldout_local_planes_fixed_owners";
    }
    if(evidence.value("scope","")=="observed_connected_fixed_owners")
        report["model"]="capture_metadata_v3_connected_observed_planes";
    const auto scope=evidence.value("scope","");
    if(scope=="verified_ring_normal_seam"||scope=="verified_ring_ridge_seam"){
        report["model"]="capture_metadata_v3_"+scope;
        report["geometry_review"]["kind"]=scope=="verified_ring_ridge_seam"?
            "heldout_native_and_encoded_ridge_normal":"heldout_native_and_encoded_board_normal";
        for(const auto* name:{"ring-patch-boundary-changes.csv","ring-shared-boundary-changes.csv",
                             "ring-refined-boundary-changes.csv","ring-refined-guard-boundary-changes.csv"})
            if(fs::is_regular_file(prior/name))fs::create_hard_link(prior/name,directory/name);
    }
    report["basis_report"]=std::string("../")+backup_name+"/export-report.json";
    report["local_reprojection"]="factory-local-reprojection.json";
    report["review_mask"]="seam-geometry.png";
    report["oblique_seam_review"]="oblique-seam-review.json";
    const auto& native=result.geometry;
    auto& seam=report["geometry_review"]["seams"];
    seam["aligned"]=native.aligned;seam["displaced"]=native.displaced;seam["unmeasured"]=native.unmeasured;
    seam["wrap_edges"]=native.wrap_edges;
    const auto aperture=read_rgb8(directory/"aperture-count.png");
    std::size_t overlaps=0;
    for(std::size_t p=0;p<aperture.width*aperture.height;++p)overlaps+=aperture.pixels[3*p]==254;
    report["overlap_pixels"]=overlaps;
    write_json(directory/"export-report.json",report);
    write_json(directory/"factory-local-reprojection.json",evidence);
    const auto backup=output/backup_name;
    fs::rename(prior,backup);
    try {fs::rename(directory,prior);}
    catch(...) {fs::rename(backup,prior);throw;}
}

#ifdef PANORAMA_HAVE_FACTORY_WALL
#include "fisheye_factory_observed_horizontal.inc"
#include "fisheye_factory_ring_structure.inc"
#endif

} // namespace

void write_factory_acceptance_review(const fs::path& output) {
    const auto route=output/"route-selection.json";
    if(!fs::is_regular_file(route)||read_json(route).value("selected","")!="factory_packed_capture")return;
    const auto result=output/"result";
    const auto report=read_json(result/"export-report.json");
    const auto image=report.at("image").get<std::string>();
    require(image=="panorama.png","Unexpected selected factory raster");
    const auto width=report.at("width").get<std::size_t>(),height=report.at("height").get<std::size_t>();
    const auto rgba=read_rgba(result/image,width,height);
    std::size_t opaque=0,transparent=0;
    for(std::size_t i=0;i<width*height;++i) {
        const auto alpha=rgba.get()[4*i+3];
        opaque+=alpha==255;
        transparent+=alpha==0;
    }
    const auto partial=width*height-opaque-transparent;
    Json issues=Json::array(),stages=Json::array();
    Json review={{"schema","panorama-factory-acceptance-review-v1"},{"image",image},
        {"image_sha256",file_sha256(result/image)},{"export_status",report.at("status")},
        {"coverage",{{"opaque",opaque},{"transparent",transparent},{"partial",partial},
                     {"mask",report.at("coverage_mask")}}}};
    if(transparent||partial)
        issues.push_back({{"code","incomplete_coverage"},{"pixels",transparent+partial},
                          {"mask",report.at("coverage_mask")}});

    try {
        Ledger ledger;
        const auto load=[&](const char* edges,const char* mask,NativeWindowKind kind,
                            std::size_t state_column,std::size_t shift_column) {
            if(!fs::is_regular_file(result/edges))return;
            require(fs::is_regular_file(result/mask),"Seam ledger lacks its review mask");
            read_ledger(ledger,result/edges,kind,state_column,shift_column);
            stages.push_back({{"edges",edges},{"mask",mask}});
        };
        load("seam-geometry.csv","seam-geometry.png",NativeWindowKind::primary,3,5);
        load("seam-geometry-additional.csv","seam-geometry-additional.png",NativeWindowKind::oblique,5,6);
        load("seam-reciprocal.csv","seam-reciprocal.png",NativeWindowKind::reciprocal,2,4);
        require(!ledger.empty(),"No native seam edges available");
        require(ledger.size()==report.at("seam_edges"),"Native seam ledger disagrees with selected export");

        const auto owners=read_rgb8(result/"source-map.png");
        require(owners.width==width&&owners.height==height,"Seam source map differs from selected PNG");
        std::size_t aligned=0,unmeasured=0,displaced=0,wrap_displaced=0,wrap_edges=0;
        std::vector<std::pair<Edge,double>> locations;
        for(const auto& [edge,state]:ledger) {
            const auto [p,q]=edge;
            require(p<width*height&&q<width*height,"Seam edge outside the export");
            const auto row=p/width,col=p%width;
            const auto owner=[&](std::size_t index) {return owners.pixels[3*index+1];};
            require(owner(p)&&owner(q)&&owner(p)!=owner(q),"Seam ledger and source map disagree");
            require(q==row*width+(col+1)%width||q==p+width,"Nonadjacent seam edge");
            const bool wrap=q==row*width&&col+1==width;
            wrap_edges+=wrap;
            aligned+=state.status==State::aligned;
            unmeasured+=state.status==State::unmeasured;
            if(state.status==State::displaced) {
                require(std::isfinite(cv::norm(state.shift)),"Nonfinite native seam displacement");
                ++displaced;
                wrap_displaced+=wrap;
                locations.emplace_back(edge,cv::norm(state.shift));
            }
        }
        require(wrap_edges==report.at("wrap_seam_edges"),"Longitude seam count disagrees with selected export");
        std::ranges::stable_sort(locations,std::greater{},&std::pair<Edge,double>::second);
        Json strongest=Json::array();
        for(const auto& [edge,amount]:locations|std::views::take(8)) {
            const auto [one,two]=edge;
            strongest.push_back({{"from",{one%width,one/width}},{"to",{two%width,two/width}},
                                 {"displacement_px_at_2048",amount}});
        }
        review["boundaries"]={{"aligned",aligned},{"displaced",displaced},{"unmeasured",unmeasured},
            {"longitude_wrap_edges",wrap_edges},{"displaced_at_longitude_wrap",wrap_displaced},
            {"stages",stages},{"largest_displacements",strongest}};
        if(displaced)issues.push_back({{"code","native_seam_displacement"},{"edges",displaced}});
        if(unmeasured)issues.push_back({{"code","native_seam_not_measured"},{"edges",unmeasured}});
    } catch(const std::exception& error) {
        issues.push_back({{"code","native_seam_evidence_unavailable"},{"diagnostic",error.what()}});
    }

    const auto oblique=result/"oblique-seam-review.json";
    if(review.contains("boundaries")&&fs::is_regular_file(oblique)) {
        const auto evidence=read_json(oblique);
        if(evidence.contains("reciprocal")&&evidence["reciprocal"].contains("depth_observability")) {
            const auto& depth=evidence["reciprocal"]["depth_observability"];
            const auto count=depth.at("insufficient_normal_motion").get<std::size_t>();
            review["boundaries"]["depth_observability"]=depth;
            if(count)issues.push_back({{"code","weak_epipolar_depth_signal"},{"edges",count},
                                       {"mask",depth.at("mask")}});
        }
    }

    if(report.contains("nadir_review")) {
        const auto& nadir=report.at("nadir_review");
        review["nadir"]=nadir;
        if(nadir.value("status","")=="clean_floor_unverified")
            issues.push_back({{"code","clean_floor_unverified"},{"mask",nadir.at("mask")}});
    }
    if(report.contains("floor_provenance")) {
        const auto& floor=report.at("floor_provenance");
        review["floor_provenance"]=floor;
        if(!report.contains("nadir_review")&&!floor.value("clean_floor_verified",false))
            issues.push_back({{"code","nadir_evidence_unavailable"}});
    }
    if(report.contains("horizon")) {
        const auto& horizon=report.at("horizon");
        review["horizon"]=horizon;
        if(horizon.value("status","")=="unverified") {
            Json issue={{"code","orientation_unverified"}};
            Json attempts=Json::object();
            const auto collect=[&](const char* key,const char* filename) {
                const auto relative=fs::path("..")/"logs"/filename;
                const auto path=result/relative;
                if(!fs::is_regular_file(path))return;
                Json diagnostic={{"file",relative.generic_string()}};
                try {
                    const auto observation=read_json(path);
                    require(observation.is_object(),"Expected an orientation diagnostic object");
                    diagnostic["sha256"]=file_sha256(path);
                    diagnostic["observation"]=observation;
                } catch(const std::exception& error) {
                    diagnostic["read_error"]=error.what();
                }
                attempts[key]=std::move(diagnostic);
            };
            collect("imu_measurement","factory-imu-horizon.json");
            collect("imu_window","factory-imu-window.json");
            collect("visual_geometry","factory-orientation.json");
            collect("factory_posture","factory-photo-posture.json");
            if(!attempts.empty())issue["orientation_attempts"]=std::move(attempts);
            issues.push_back(std::move(issue));
        }
    }

    const auto& geometry=report.at("geometry_review");
    if(geometry.contains("neighbourhood")) {
        const auto& nearby=geometry.at("neighbourhood");
        review["neighbourhood_windows"]=nearby;
        if(nearby.at("counts").value("crossing_displaced",std::size_t(0)))
            issues.push_back({{"code","object_crosses_source_boundary"},{"mask",nearby.at("mask")},
                              {"windows",nearby.at("counts").at("crossing_displaced")}});
    }
    review["issues"]=std::move(issues);
    const auto pending=result/".acceptance-review.tmp";
    write_json(pending,review);
    fs::rename(pending,result/"acceptance-review.json");
}

#ifdef PANORAMA_HAVE_FACTORY_WALL

void refine_factory_ring_structure(const fs::path& output,const FactoryCapture& capture,
        std::span<const std::array<double,3>> gains,const FactoryRingAlignment& ring) {
    try {
        const auto report=read_json(output/"result/export-report.json");
        if(report.at("horizon").at("status")!="signed_orientation_candidate")return;
        const FactoryRayMap prior=[&](std::size_t lens,Ray ray){return ring.camera_ray(capture,lens,ray);};
        refine_factory_ring_structure_impl(output,capture,gains,prior);
    } catch(const std::exception& e) {
        write_json(output/"logs/factory-ring-structure-refusal.json",{{"status","basis_retained"},{"reason",e.what()}});
    }
}

void refine_factory_observed_wall(const fs::path& output,const FactoryCapture& capture,
        std::span<const std::array<double,3>> gains) {
    const auto original=output/"result";
    const auto work=output/".observed-wall-reprojection";
    if(!fs::create_directory(work))return;
    const Temporary cleanup{work};
    try {
        const auto report=read_json(original/"export-report.json");
        if(report.at("horizon").at("status")!="signed_orientation_candidate")return;
        const auto owners=read_rgb8(original/"source-map.png");
        const auto before=read_ledger(original);
        std::vector<std::pair<double,Edge>> displaced;
        for(const auto& [edge,state]:before)if(state.status==State::displaced)
            displaced.emplace_back(cv::norm(state.shift),edge);
        if(displaced.empty())return;
        std::ranges::stable_sort(displaced,std::greater{},&std::pair<double,Edge>::first);
        const auto& horizon=report.at("horizon");
        const auto pitch=horizon.at("pitch").get<double>()*tau/360.,roll=horizon.at("roll").get<double>()*tau/360.;
        const Ray world_down(std::sin(roll),std::cos(pitch)*std::cos(roll),-std::sin(pitch)*std::cos(roll));
        const auto u=cv::normalize(Ray(1.,0.,0.)-world_down[0]*world_down),v=world_down.cross(u);
        const auto& t0=capture.calibration.lenses[0].translation;
        const auto& t1=capture.calibration.lenses[1].translation;
        const Ray baseline(t1[0]-t0[0],t1[1]-t0[1],t1[2]-t0[2]);
        if(cv::norm(baseline)<1.e-9)return;
        const auto w=owners.width,h=owners.height;
        std::vector<Ray> axes;
        for(const auto& [strength,edge]:displaced|std::views::take(8)){
            axes.push_back(direction(edge.first,w,h));
        }
        const auto support_radius=mixed_seam_chart_radius();
        const auto samples=independent_wall_points(capture,baseline,axes,support_radius);
        if(samples.size()<5)return;
        Json depth_controls=Json::array();
        for(int fold:{0,1}){
            const auto normal=fit_wall(samples,u,v,fold);
            for(std::size_t i=std::size_t(fold);i<samples.size();i+=2){
                const auto& item=samples[i];
                const auto depth=normal.dot(item.match.first);
                const auto expected=cv::normalize(item.match.first-baseline*depth);
                const auto error=angular_error(expected,item.match.second);
                depth_controls.push_back({{"fold",fold},{"angular_error_px_at_2048",error}});
                if(depth<=0.||error>tolerance)return;
            }
        }
        const auto normal=fit_wall(samples,u,v,-1);
        const auto lines=confirmed_wall_lines(capture,axes.front(),samples,normal,baseline,support_radius);
        if(lines.empty())return;
        std::vector<Ray> preserve;
        const auto same=std::cos(.25*support_radius);
        for(const auto& [edge,state]:before)if(state.status==State::aligned) {
            const auto d=centre(edge,owners);
            if(std::ranges::none_of(preserve,[&](auto old){return old.dot(d)>=same;}))preserve.push_back(d);
        }
        const auto nadir=read_rgb8(original/"nadir-review.png");
        const auto inner=std::cos(.5*support_radius),outer=std::cos(support_radius);
        const FactoryRayMap nominal=[&](std::size_t lens,Ray ray){return capture.camera[lens]*ray;};

        const auto inv=(cv::Matx33d::eye() - cv::Matx31d(baseline[0],baseline[1],baseline[2])*
                        cv::Matx13d(normal[0],normal[1],normal[2])).inv();
        const auto make_map=[&](std::size_t moving)->FactoryRayMap {
            return [&,moving](std::size_t lens,Ray ray)->Ray{
                const auto before=nominal(lens,ray);
                if(lens!=moving)return before;
                double proximity=-1.;
                for(const auto& item:samples)
                    proximity=std::max(proximity,ray.dot(moving==0?item.match.second:item.match.first));
                const auto depth=normal.dot(ray);
                if(proximity<=outer || depth<=0.)return before;
                if(std::ranges::any_of(preserve,[&](auto axis){return ray.dot(axis)>outer;}))return before;
                const auto where=equirectangular_coordinate({ray[0],ray[1],ray[2]},w,h);
                const auto col=(std::lround(where.x)+long(w))%long(w);
                const auto row=std::clamp(std::lround(where.y),0L,long(h-1));
                if(nadir.pixels[3*(std::size_t(row)*w+std::size_t(col))])return before;
                const auto t=std::clamp((proximity-outer)/(inner-outer),0.,1.);
                const auto weight=t*t*(3.-2.*t);
                const auto target=moving==0?cv::normalize(inv*ray):ray-baseline*depth;
                const auto after=capture.camera[lens]*cv::normalize((1.-weight)*ray+weight*target);
                const auto tap=capture_calibration::project(capture.calibration.lenses[lens],after);
                if(!tap||!capture.aperture[lens].contains_interpolation_taps({tap->x,tap->y}))return before;
                return after;
            };
        };
        const auto move_first=make_map(0),move_second=make_map(1);
        const auto first=measure_direction(capture,owners,axes.front(),move_first,0);
        const auto second=measure_direction(capture,owners,axes.front(),move_second,1);
        const auto cost=[](const LineDeflection& x){
            return x.opened?std::numeric_limits<double>::infinity():x.worst;
        };
        const auto direction_json=[](const LineDeflection& x){
            return Json{{"detected_on_modified_area",x.visited},{"verified_curvature",x.measured},
                        {"unmeasured_segments",x.opened},{"max_bend_px_at_2048",x.worst}};
        };
        const Json shape={{"move_first",direction_json(first)},{"move_second",direction_json(second)}};
        const bool preserve_second=cost(first)<cost(second);
        require(std::min(cost(first),cost(second))<=tolerance,"Both directions bend an observed long line");
        const auto moving=std::size_t(preserve_second?0:1);
        const auto& selected=preserve_second?move_first:move_second;
        const auto support=[&](Ray ray){return cv::norm(selected(moving,ray)-nominal(moving,ray))>1.e-12;};
        const auto pullback=[&](Ray ray){return capture.camera[moving].t()*selected(moving,ray);};
        const auto minimum=mapping_topology(owners,pullback);
        const auto candidate=render_trial(work/"render",original,capture,owners,gains,nominal,selected,{},support,true);
        require(candidate.claims.size()==before.size(),"Observed plane changed the source-owner graph");
        const auto gray=native_gray(capture);
        const auto rgba=read_rgba(candidate.directory/"panorama.png",w,h);
        cv::Mat encoded;
        cv::cvtColor(cv::Mat(int(h),int(w),CV_8UC4,rgba.get()),encoded,cv::COLOR_RGBA2GRAY);
        const auto old_project=project_native(capture,nominal),new_project=project_native(capture,selected);
        std::size_t corrected=0,became_unknown=0,encoded_proven=0;
        Json anchors=Json::array();
        for(const auto& [edge,old]:before){
            const auto now=candidate.claims.at(edge).status;
            require(old.status!=State::aligned||now==State::aligned,"Observed plane lost a confirmed transition");
            require(now!=State::displaced||old.status==State::displaced,"Observed plane generated a new displacement");
            if(old.status!=State::displaced)continue;
            became_unknown+=now==State::unmeasured;
            if(now!=State::aligned)continue;
            ++corrected;
            auto proof=preserve_second?replay_reversed(edge,old,owners,gray,encoded,old_project,new_project,pullback)
                                      :replay_anchor(edge,old,owners,gray,encoded,old_project,new_project,pullback);
            if(!proof.is_null()){++encoded_proven;anchors.push_back(std::move(proof));}
        }
        require(corrected>became_unknown&&encoded_proven>became_unknown+
                (corrected-encoded_proven),"Observed plane did not verify most disputed transitions on the PNG");
        const auto stable=verify_fixed_windows(work,original,candidate.directory,owners,capture,nominal,selected);
        const auto original_png=png_bytes(original/"panorama.png"),new_png=png_bytes(candidate.directory/"panorama.png");
        const std::array<const RgbImage*,2> images={&capture.image[0],&capture.image[1]};
        constexpr std::array<std::array<double,2>,4> grids{{{-33.,17.},{17.,-33.},{0.,0.},{33.,-17.}}};
        Json wide=Json::array();
        std::size_t earlier_crossings=0,later_crossings=0;
        for(std::size_t fold=0;fold<grids.size();++fold){
            const SeamNeighbourhoodGrid grid{grids[fold][0],grids[fold][1],{}};
            const auto before_dir=work/("wide-"+std::to_string(fold)+"-before");
            const auto after_dir=work/("wide-"+std::to_string(fold)+"-after");
            fs::create_directory(before_dir);fs::create_directory(after_dir);
            const auto earlier=review_wide_factory_seams(before_dir,original_png,owners,images,old_project,grid,nullptr);
            const auto later=review_wide_factory_seams(after_dir,new_png,owners,images,new_project,grid,nullptr);
            require(later.crossing_displaced<=earlier.crossing_displaced&&later.export_displaced<=earlier.export_displaced&&
                later.export_unconfirmed<=earlier.export_unconfirmed,"An independent encoded neighbourhood regressed");
            earlier_crossings+=earlier.crossing_displaced;later_crossings+=later.crossing_displaced;
            wide.push_back({{"fold",fold},{"before",earlier.crossing_displaced},{"after",later.crossing_displaced}});
        }
        require(later_crossings<earlier_crossings,"No independently verified neighbourhood improvement");
        const auto changed_pixels=candidate.changed;
        publish(output,original,candidate,{{"status","selected"},{"scope","observed_wall_fixed_owners"},
            {"basis_sha256",file_sha256(original/"panorama.png")},
            {"selected_sha256",file_sha256(candidate.directory/"panorama.png")},
            {"matched_depth_windows",samples.size()},{"confirmed_native_lines",lines.size()},
            {"anchor_lens",1-moving},{"line_deflection",shape},
            {"minimum_oriented_cell_area_ratio",minimum},
            {"holdouts",depth_controls},{"changed_rgb",changed_pixels},{"corrected",corrected},
            {"became_unmeasured",became_unknown},{"encoded_replayed",encoded_proven},
            {"fixed_confirmations",stable},{"wide",wide},{"anchors",anchors}});
        refine_factory_observed_horizontal(output,capture,gains,selected,world_down,baseline);
    } catch(const std::exception& e) {
        write_json(output/"logs/factory-observed-wall-refusal.json",{{"status","basis_retained"},{"reason",e.what()}});
    }
}
#endif

void refine_factory_local_reprojection(const fs::path& output,const FactoryCapture& capture,
        const FactoryRingAlignment& alignment,std::span<const std::array<double,3>> gains) {
    const auto original=output/"result";
    const auto work=output/".factory-local-reprojection";
    require(fs::create_directory(work),"Factory local reprojection working directory already exists");
    const Temporary cleanup{work};
    try {
        require(gains.size()==2 && std::ranges::all_of(gains,[](const auto& g){
            return std::ranges::all_of(g,[](double k){return k>0.&&std::isfinite(k);});
        }),"Local reprojection requires a measured two-lens gain model");
        const auto owners=read_rgb8(original/"source-map.png");
        const auto before=read_ledger(original);
        const auto gray=native_gray(capture);
        const FactoryRayMap legacy=[&](std::size_t sensor,Ray ray){return alignment.camera_ray(capture,sensor,ray);};
        const auto initial_project=project_native(capture,legacy);
        const auto first=measured_regions(before,NativeWindowKind::oblique,owners,gray,initial_project);
        require(!first.empty(),"No measured oblique displacement to correct");
        const FactoryRayMap first_map=[&](std::size_t sensor,Ray ray){
            return legacy(sensor,sensor==1?move(ray,first,false):ray);
        };
        auto rendered=render_trial(work/"first",original,capture,owners,gains,legacy,first_map,first);
        const auto first_claims=rendered.claims;
        const auto intermediate=project_native(capture,first_map);
        auto second=measured_regions(first_claims,NativeWindowKind::reciprocal,owners,gray,intermediate);
        connect_coherent_regions(second,first_claims,owners,gray,intermediate);
        const FactoryRayMap combined=[&](std::size_t sensor,Ray ray){
            return first_map(sensor,sensor==1?move(ray,second,true):ray);
        };
        const auto minimum=topology(owners,first,second);
        const auto first_regions=first.size();
        const auto second_regions=second.size();
        const auto changed_first=rendered.changed;
        const auto first_colour=rendered.gradient_corrections;
        if(!second.empty()) rendered=render_trial(work/"second",rendered.directory,capture,owners,gains,first_map,combined,second);
        const auto project=project_native(capture,combined);
        const auto encoded=read_rgba(rendered.directory/"panorama.png",owners.width,owners.height);
        cv::Mat gray_export;
        cv::cvtColor(cv::Mat(int(owners.height),int(owners.width),CV_8UC4,encoded.get()),
                     gray_export,cv::COLOR_RGBA2GRAY);
        Json anchors=Json::array();
        const auto anchor_from_base=[&](Ray r){return move(move(r,second,true),first,false);};
        verify_claims(before,rendered.claims,owners,gray,gray_export,initial_project,project,anchor_from_base,"ring_alignment",anchors);
        if(!second.empty()) {
            const auto anchor_from_first=[&](Ray r){return move(r,second,true);};
            verify_claims(first_claims,rendered.claims,owners,gray,gray_export,intermediate,project,anchor_from_first,"first_local_pass",anchors);
        }
        const auto confirmed=verify_fixed_windows(work,original,rendered.directory,owners,capture,legacy,combined);
        publish(output,original,rendered,{{"status","selected"},{"scope","previously_measured_source_boundaries"},
            {"first_regions",first_regions},{"connected_regions",second_regions},{"first_rgb_edits",changed_first},
            {"last_rgb_edits",rendered.changed},{"affected_edges",rendered.affected_edges},
            {"minimum_oriented_cell_area_ratio",minimum},{"fixed_confirmations",confirmed},{"anchors",anchors},
            {"first_gradient_corrections",first_colour},{"last_gradient_corrections",rendered.gradient_corrections}});
    } catch (const std::exception& error) {
        std::string meridian_reason;
        try {
            const auto stage=work/"meridian";
            fs::create_directory(stage);
            auto proof=refine_verified_meridians(stage,original,capture,alignment,gains);
            proof.evidence["ring_local_rejection"]=error.what();
            proof.evidence["gradient_corrections"]=proof.rendered.gradient_corrections;
            proof.evidence["meridian_grid"]=proof.field.evidence();
            publish(output,original,proof.rendered,std::move(proof.evidence));
            return;
        } catch(const std::exception& alternative) {
            meridian_reason=alternative.what();
        }
        const auto path=work/"refused.json";
        Json decision={{"status","basis_retained"},{"reason",error.what()},{"meridian_refusal",meridian_reason}};
        const auto identity=work/"meridian/native-match-identity.json";
        if(fs::is_regular_file(identity))decision["native_match_identity"]=read_json(identity);
        for (const auto* stage:{"first","second"}) {
            const auto colour=work/stage/"colour-refusal.json";
            if (fs::is_regular_file(colour)) decision["colour_guard"]=read_json(colour);
            const auto correction=work/stage/"gradient-corrections.json";
            if(fs::is_regular_file(correction))decision[std::string(stage)+"_gradient_corrections"]=read_json(correction);
        }
        write_json(path,decision);
        fs::rename(path,original/"factory-local-reprojection.json");
    }
}
} // namespace panorama::fisheye_cli
