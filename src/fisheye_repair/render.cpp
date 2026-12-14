#include "input.hpp"
#include "../fisheye_mixed_export.hpp"
#include "panorama/native_blend.hpp"
#include "panorama/spherical_composition.hpp"
#include "panorama/detail/fisheye_native_matching.hpp"

#include <iomanip>
#include <bit>
#include <set>
#include <tuple>

namespace {
struct Witness {
    Edge edge;
    Ray ray,shifted;
    cv::Point2d shift;
    int fold;
};
}

namespace {
double angle_between(Ray u,Ray v) {return std::atan2(cv::norm(u.cross(v)),u.dot(v));}
}
#include "colour_audit.hpp"
#include "ground_projection.hpp"
namespace {

std::vector<Witness> measured_shifts(const fs::path &directory,const Rig &rig,
        const std::map<Edge,EdgeEvidence> &edges,std::pair<std::size_t,std::size_t> owners,std::size_t moving) {
    std::map<Edge,cv::Point2d> directions;
    for (const bool oblique:{false,true}) {
        std::ifstream input(directory/(oblique?"seam-geometry-additional.csv":"seam-geometry.csv"));
        std::string line;
        std::getline(input,line);
        while (std::getline(input,line)) {
            const auto row=split(line);
            if (row.at(oblique?5:3)!="displaced") continue;
            const Edge edge{std::stoull(row.at(0)),std::stoull(row.at(1))};
            if (edges.at(edge).pair!=owners) continue;
            const cv::Point2d delta{std::stod(row.at(oblique?6:5)),std::stod(row.at(oblique?7:6))};
            if (!directions.emplace(edge,delta).second) throw std::runtime_error("Repeated displaced witness");
        }
    }
    const auto w=rig.owners.width,h=rig.owners.height;
    const auto radius=mixed_seam_chart_radius();
    const auto tile=std::size_t(std::ceil(8*radius/(2.*std::numbers::pi/w)));
    const auto sign=moving==owners.first?-1.:1.;
    std::vector<Witness> result;
    for (const auto &[edge,d]:directions) {
        const auto ray=edge_ray(w,h,edge);
        const auto lon=std::atan2(ray[0],ray[2]);
        const Ray east{std::cos(lon),0.,-std::sin(lon)};
        const auto south=ray.cross(east);
        const auto shifted=cv::normalize(ray+sign*chart_step*(d.x*east+d.y*south));
        result.push_back({edge,ray,shifted,d,int((edge.first%w/tile+edge.first/w/tile)%2)});
    }
    return result;
}

class Motion {
public:
    Motion(const Rig &rig,std::span<const Witness> training,std::span<const Ray> pins,
           std::size_t moving,std::size_t witness,bool local,double support=3.)
        :rig_(rig),training_(training),pins_(pins),moving_(moving),witness_(witness),local_(local),support_(support) {
        auto covariance=cv::Matx33d::zeros();
        for (const auto &w:training) covariance+=w.shifted*w.ray.t();
        cv::Matx33d u,v,sign=cv::Matx33d::eye();
        cv::Vec3d singular;
        cv::SVD::compute(covariance,singular,u,v);
        sign(2,2)=cv::determinant(u*v)<0?-1:1;
        rotation_=u*sign*v;
    }

    std::optional<cv::Point2d> project(std::size_t slot,Ray input) const {
        const auto original=rig_.project(slot,input);
        if (slot!=moving_ || !original || !rig_.project(witness_,input)) return original;
        const auto unit=cv::normalize(input);
        const auto inner=std::cos(radius_),outer=std::cos(2*radius_);
        double protection=1.;
        for (const auto &fixed:pins_) {
            const auto d=unit.dot(fixed);
            if (d>=inner) return original;
            if (d>outer) protection=std::min(protection,smooth((inner-d)/(inner-outer)));
        }
        cv::Vec3d delta{};
        double weight=0.,nearest=0.;
        const auto cutoff=std::cos(support_*radius_);
        for (const auto &w:training_) {
            const auto similarity=unit.dot(w.ray);
            if (similarity<=cutoff) continue;
            const auto contribution=smooth((similarity-cutoff)/(1-cutoff));
            delta+=contribution*(w.shifted-w.ray);
            weight+=contribution;
            nearest=std::max(nearest,contribution);
        }
        if (!weight) return original;
        const auto offset=local_ ? delta/weight : rotation_*unit-unit;
        const auto moved=cv::norm(input)*cv::normalize(unit+protection*nearest*offset);
        const auto sample=rig_.project(slot,moved);
        return sample?sample:original;
    }

private:
    const Rig &rig_;
    std::span<const Witness> training_;
    std::span<const Ray> pins_;
    std::size_t moving_,witness_;
    bool local_;
    double support_;
    double radius_=mixed_seam_chart_radius();
    cv::Matx33d rotation_;
};

void render(const fs::path &out,const Rig &rig,const fs::path &original,
        const std::map<Edge,EdgeEvidence> &before,std::span<const Witness> observed,
        std::span<const Ray> pins,std::size_t moving,std::size_t witness,std::string_view mode,
        const fs::path &ground_model,const fs::path &ground_edges,const fs::path &screened_result,
        const fs::path &ground_feedback) {
    const auto width=rig.owners.width,height=rig.owners.height,area=width*height;
    const auto radius=mixed_seam_chart_radius();
    const auto separate=std::cos(4*radius);
    const bool other_pair=mode=="--blend-ground-hull-cross";
    const bool hull=mode=="--blend-ground-hull" || other_pair;
    const bool floor=mode=="--blend-ground-inverse" || hull;
    std::optional<GroundProjection> ground;
    if (floor) {
        ground.emplace(rig,ground_model,ground_edges,evidence(screened_result),ground_feedback,
                       out/"protected-ground-transitions.csv",true,false,hull,other_pair);
        if (ground->moving()==moving) throw std::runtime_error("Ground fit may not replace the first correction");
    }
    std::vector<std::vector<Witness>> regions;
    std::vector<bool> assigned(observed.size());
    for (std::size_t i=0;i<observed.size();++i) {
        if (assigned[i]) continue;
        auto &region=regions.emplace_back();
        region.push_back(observed[i]);
        assigned[i]=true;
        for (std::size_t j=0;j<region.size();++j) {
            for (std::size_t k=i+1;k<observed.size();++k) {
                if (assigned[k] || region[j].ray.dot(observed[k].ray)<=separate) continue;
                assigned[k]=true;
                region.push_back(observed[k]);
            }
        }
    }
    std::vector<Motion> models;
    std::ofstream grouping(out/"groups.csv");
    grouping<<"group,observed_failing_edges,fitted\n";
    for (std::size_t i=0;i<regions.size();++i) {
        const auto &region=regions[i];
        grouping<<i<<','<<region.size()<<','<<(region.size()>=3)<<'\n';
        if (region.size()>=3) models.emplace_back(rig,region,pins,moving,witness,false,2.);
    }
    grouping.close();
    const auto projection=[&](std::size_t f,Ray q) {
        const auto old=rig.project(f,q);
        if (f!=moving) return old;
        for (const auto &model:models) {
            const auto next=model.project(f,q);
            if (next!=old) return next;
        }
        return old;
    };
    using detail::native_fisheye::linear_table;
    using detail::native_fisheye::native_rgb;
    const auto lut=linear_table();
        const auto unmodified=[&](std::size_t f,std::size_t p,std::size_t w)->std::optional<SphericalSourceSample> {
            const auto ray=raster_ray(w,w/2,p);
            const auto xy=rig.project(f,ray);
            if (!xy) return {};
            const auto &m=*rig.cameras[f].model.optical_to_reference;
            const auto optical_z=m[2]*ray[0]+m[5]*ray[1]+m[8]*ray[2];
            return SphericalSourceSample{native_rgb(rig.decoded[f],{xy->x,xy->y},lut),1.-optical_z};
        };
        SphericalCompositionConfig config;
        config.width=width;
        auto composition=compose_spherical_samples(rig.cameras.size(),unmodified,config);
        for (std::size_t p=0;p<area;++p) {
            const auto reference=rig.owners.pixels[3*p+1];
            if (!reference || composition.owner[p]!=reference-1)
                throw std::runtime_error("Baseline owner differs from the frozen source map");
        }
        const auto apply=[&](std::size_t f,Ray q,bool add_ground)->std::optional<cv::Point2d> {
            const auto original=rig.project(f,q);
            if (!original) return original;
            const bool use_ground=add_ground && ground && f==ground->moving();
            if (f!=moving && !use_ground) return original;
            const auto next=use_ground?ground->project(q,original):projection(f,q);
            if (!next || next==original) return next;
            const auto &gain=composition.applied_gains[f];
            const auto &jpeg=rig.decoded[f];
            const auto original_rgb=native_rgb(jpeg,{original->x,original->y},lut);
            const auto code=[](double linear) {
                return std::lround(255*linear_to_srgb(std::clamp(linear,0.,1.)));
            };
            const auto &aperture=rig.cameras[f].aperture;
            auto candidate=*next;
            // Attenuate the displacement if sampling the new ray would introduce
            // an endpoint code in an originally textured channel.
            for (int step=0; step<8; ++step) {
                if (aperture.contains_interpolation_taps({candidate.x,candidate.y})) {
                    const auto rgb=native_rgb(jpeg,{candidate.x,candidate.y},lut);
                    bool safe=true;
                    for (std::size_t c=0;c<3;++c) {
                        const auto next_code=code(rgb[c]*gain[c]);
                        const auto old_code=code(original_rgb[c]*gain[c]);
                        safe &= (next_code!=0 && next_code!=255) || next_code==old_code;
                    }
                    if (safe) return candidate;
                }
                candidate=(*original+candidate)*.5;
            }
            return original;
        };
        const SeamSourceProjection applied=[&](std::size_t f,Ray q) {return apply(f,q,true);};
        const auto corrected_source=[&](std::size_t f,std::size_t p,std::size_t w,bool add_ground)
            ->std::optional<SphericalSourceSample> {
            const auto reference=unmodified(f,p,w);
            if (!reference || (f!=moving && !(add_ground && ground && f==ground->moving()))) return reference;
            const auto xy=apply(f,raster_ray(w,w/2,p),add_ground);
            if (!xy) throw std::logic_error("The warp lost an originally acquired sample");
            auto result=*reference;
            result.linear_rgb=native_rgb(rig.decoded[f],{xy->x,xy->y},lut);
            return result;
        };
        const SphericalSourceSampler source=[&](auto f,auto p,auto w) {return corrected_source(f,p,w,true);};
        const SphericalSourceSampler selected=[&](auto f,auto p,auto w) {return corrected_source(f,p,w,false);};
        std::size_t remapped=0,ground_remapped=0,clipped=0;
        for (std::size_t p=0;p<area;++p) {
            const auto f=composition.owner[p];
            if (f!=moving && !(ground && f==ground->moving())) continue;
            const auto ray=raster_ray(width,height,p);
            if (applied(f,ray)==rig.project(f,ray)) continue;
            const auto colour=source(f,p,width)->linear_rgb;
            const auto old=unmodified(f,p,width)->linear_rgb;
            for (std::size_t c=0;c<3;++c) {
                const auto gain=composition.applied_gains[f][c];
                const auto v=colour[c]*gain;
                clipped+=v>1. && old[c]*gain<=1.;
                composition.rgb.pixels[3*p+c]=std::uint8_t(std::lround(255*linear_to_srgb(std::clamp(v,0.,1.))));
            }
            ++remapped;
            ground_remapped+=f!=moving;
        }
        fs::create_directories(out);
        const auto direct=out/"direct.png";
        const std::vector<double> alpha(area,1.);
        write_fractional_coverage_png(direct,composition.rgb,alpha);
        std::vector<const RgbImage *> images;
        for (const auto &image:rig.decoded) images.push_back(&image);
        const auto geometry=review_mixed_seam_geometry(direct,rig.owners,images,applied);
        const auto mixed=select_mixed_colour(direct,out/"blend",rig.owners,composition,source,
                                            true,&geometry,{},true);
        if (mixed.selected!=direct) fs::rename(mixed.selected,out/"panorama.png");
        else fs::copy_file(direct,out/"panorama.png");
        if (ground) {
            compare_encoded_transitions(screened_result/"panorama.png",out/"panorama.png",out,composition,selected,source);
        } else
            compare_encoded_transitions(original,out/"panorama.png",out,composition,unmodified,source);
        ObliqueSeamEvidence oblique;
        review_mixed_seam_geometry(out/"panorama.png",rig.owners,images,applied,oblique);
        std::ofstream delta(out/"delta.json"),report(out/"render.json");
        const auto after=evidence(out);
        if (ground) {
            std::ofstream initial(out/"initial-delta.json");
            compare(before,after,initial);
            compare(evidence(screened_result),after,delta);
        } else compare(before,after,delta);
        {
            std::ofstream edges(out/"colour-conflicts.csv");
            edges<<"from,to\n";
            for (const auto &[a,b]:mixed.colour_conflict_edges) edges<<a<<','<<b<<'\n';
        }
        report<<"{\"remapped_pixels\":"<<remapped<<",\"ground_remapped_pixels\":"<<ground_remapped<<",\"new_clipped_channels\":"<<clipped
              <<",\"colour_conflicts_direct\":"<<mixed.before<<",\"colour_conflicts_selected\":"<<mixed.after
              <<",\"checked_detail_edges\":"<<mixed.measured_details<<"}\n";
}
}

void add_screening_pins(const fs::path &ledger,const fs::path &out,
        const Rig &rig,const std::map<Edge,EdgeEvidence> &before,std::size_t moving,
        std::span<const Witness> witnesses,std::vector<Ray> &pins) {
    std::ifstream input(ledger);
    std::ofstream record(out/"protected-transitions.csv");
    std::string line;
    if (!std::getline(input,line) || !record)
        throw std::runtime_error("Need the encoded trial transition ledger");
    record<<"from,to,first_source,second_source,baseline_excess,trial_excess,nearest_fit_degrees\n"
          <<std::setprecision(17);
    std::set<Edge> seen;
    while (std::getline(input,line)) {
        const auto row=split(line);
        const auto previously_failed=row.at(6)=="1", presently_failed=row.at(7)=="1";
        const auto previous_excess=std::stod(row.at(4)), present_excess=std::stod(row.at(5));
        if (!presently_failed || (previously_failed && present_excess<=previous_excess)) continue;
        const Edge edge{std::stoull(row.at(0)),std::stoull(row.at(1))};
        const auto found=before.find(edge);
        if (found==before.end() || !seen.insert(edge).second)
            throw std::runtime_error("Export transition ledger does not match the frozen owner edges");
        const auto &[first,second]=found->second.pair;
        const auto a=std::stoull(row.at(2)),b=std::stoull(row.at(3));
        if (std::minmax(first,second)!=std::minmax(std::size_t(a),std::size_t(b)))
            throw std::runtime_error("Transition owners changed between the report and the frozen export");
        if (moving!=first && moving!=second) continue;
        const auto centre=edge_ray(rig.owners.width,rig.owners.height,edge);
        pins.push_back(centre);
        double nearest=std::numbers::pi;
        for (const auto &w:witnesses)
            nearest=std::min(nearest,angle_between(centre,w.ray));
        record<<edge.first<<','<<edge.second<<','<<first<<','<<second<<','<<previous_excess<<','
              <<present_excess<<','<<nearest*180./std::numbers::pi<<'\n';
    }
}

int panorama_repair_render(int argc,char **argv) try {
    const std::string_view mode=argc>=5?argv[4]:"";
    const bool floor=mode=="--blend-ground-inverse" || mode=="--blend-ground-hull" || mode=="--blend-ground-hull-cross";
    if (!((argc==5 && mode=="--blend-grouped-tone") || (argc==6 && mode=="--blend-screen") ||
          ((argc==9 || argc==10) && floor)))
        throw std::invalid_argument("Invalid local repair render stage");
    cv::setNumThreads(3);
    const fs::path run(argv[1]),out(argv[2]);
    fs::create_directories(out);
    const auto moving=std::stoull(argv[3]);
    const Rig rig(run);
    const auto before=evidence(run/"result");
    std::optional<std::pair<std::size_t,std::size_t>> owners;
    std::vector<Ray> pins;
    const auto width=rig.owners.width,height=rig.owners.height;
    for (const auto &[edge,e]:before) {
        if (e.state==FactoryEdgeStatus::aligned && (e.pair.first==moving || e.pair.second==moving))
            pins.push_back(edge_ray(width,height,edge));
        if (e.state==FactoryEdgeStatus::displaced) {
            if (owners && *owners!=e.pair) throw std::runtime_error("Use one affected owner pair at a time");
            owners=e.pair;
        }
    }
    if (!owners || (moving!=owners->first && moving!=owners->second)) throw std::runtime_error("Moving source not on displaced seam");
    const auto witness=owners->first==moving?owners->second:owners->first;
    const auto observed=measured_shifts(run/"result",rig,before,*owners,moving);
    if (mode=="--blend-screen" || floor)
        add_screening_pins(argv[5],out,rig,before,moving,observed,pins);
    render(out,rig,run/"result/panorama.png",before,observed,pins,moving,witness,mode,
        argc>=9?argv[6]:"",argc>=9?argv[7]:"",argc>=9?argv[8]:"",argc==10?argv[9]:"");
    return 0;
} catch (const std::exception &error) {
    std::cerr<<error.what()<<'\n';
    return 2;
}
