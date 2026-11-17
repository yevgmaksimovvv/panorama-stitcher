#include "panorama/projective_local_features.hpp"
#include "panorama/rotation_camera_validation.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace panorama {
namespace {
void require(bool v,const char*m){if(!v)throw std::invalid_argument(m);}
using Key=std::pair<std::size_t,std::size_t>;
bool source_alias(std::span<const SeriesFitMatch> known,std::size_t source,std::size_t target,Point2d p) {
    for(const auto&m:known) {
        std::optional<Point2d> q;
        if(m.source==source&&m.target==target)q=m.points.left;
        else if(m.source==target&&m.target==source)q=m.points.right;
        if(q&&std::hypot(p.x-q->x,p.y-q->y)<=3)return true;
    }
    return false;
}
}
ProjectiveLocalFeatures collect_projective_local_features(
    std::span<const RgbImage> images,std::span<const ProjectiveLensSource> global,
    std::span<const SeriesFitMatch> coarse,std::span<const PlanarMotionPairDiscovery> motions,
    std::span<const Homography> sampling) {
    require(global.size()>=2&&global.size()<=15&&images.size()==global.size()&&sampling.size()==images.size()&&
        coarse.size()<=4096,"Invalid local image fitting dimensions/budget");
    ProjectiveLocalFeatures out;out.original_coarse.assign(coarse.begin(),coarse.end());out.fitting=out.original_coarse;
    for(std::size_t f=0;f<images.size();++f) {
        require(images[f].width==global[f].width()&&images[f].height==global[f].height()&&
            images[f].pixels.size()==3*checked_area(images[f].width,images[f].height)&&global[f].certificate().injective,
            "Local image fitting global source/RGB context differs");
        out.original_fingerprints.push_back(rgb8_fingerprint(images[f]));
    }
    auto config=rotation_camera_native_config();
    config.query_placement=NativeQueryPlacement::grid_centres; // Explicit caller-owned fitting locations.
    const auto reference=[&](std::size_t a,std::size_t b){
        const auto inverse=invert_homography(sampling[b]);const auto h=inverse?multiply_homographies(*inverse,sampling[a]):std::nullopt;
        require(h.has_value(),"Local fitting frozen sampling chart is singular");return *h;
    };
    const auto measure=[&](std::size_t a,std::size_t b,std::span<const Point2d> queries,
                            const ProjectiveLensSource &from,const ProjectiveLensSource &to){
        const ProjectiveLensPair map(from,to);
        return measure_native_mapped_points(images[a],images[b],queries,
            [&](Point2d p){return map.forward(p);},[&](Point2d p){return map.backward(p);},config,{},reference(a,b));
    };
    std::map<Key,std::vector<std::size_t>> coarse_groups;
    std::map<Key,std::vector<double>> weights;
    for(std::size_t i=0;i<coarse.size();++i) {
        const auto&m=coarse[i];require(m.source<images.size()&&m.target<images.size()&&m.source!=m.target&&
            std::isfinite(m.weight)&&m.weight>0&&m.weight<=1,"Invalid local original fitting row");
        coarse_groups[{m.source,m.target}].push_back(i);weights[std::minmax(m.source,m.target)].push_back(m.weight);
    }
    for(const auto &[edge,rows]:coarse_groups) {
        std::vector<Point2d> queries;for(auto i:rows)queries.push_back(coarse[i].points.left);
        const auto measurements=measure(edge.first,edge.second,queries,global[edge.first],global[edge.second]);
        require(measurements.size()==rows.size(),"Local image fitting lost a predeclared coarse source query");
        for(std::size_t k=0;k<rows.size();++k) {
            const auto row=rows[k];const auto&m=coarse[row];const auto &o=measurements[k];
            if(o.match_valid)out.fitting[row].points.right=o.matched;
            out.attempts.push_back({true,true,o.match_valid,0,row,m.source,m.target,m.points,o,
                o.match_valid?"coarse_target_refined_from_original_rgb":"original_coarse_target_retained"});
        }
    }
    for(auto &[edge,w]:weights)std::sort(w.begin(),w.end());
    for(std::size_t p=0;p<motions.size();++p) {
        const auto&pair=motions[p];require(pair.source<pair.target&&pair.target<images.size(),"Invalid additional raw image pair");
        const auto a=pair.source,b=pair.target;auto policy=pair.discovery.configuration;
        require(policy.source_division_coefficient==global[a].division_coefficient()&&
            policy.target_division_coefficient==global[b].division_coefficient()&&
            discover_planar_motions(pair.raw_matches,images[a].width,images[a].height,images[b].width,images[b].height,policy)==pair.discovery,
            "Additional raw image motion snapshot/lens context changed");
        const auto key=Key{a,b};
        const auto weight=weights.contains(key)?weights.at(key)[(weights.at(key).size()-1)/2]:
            1/std::sqrt(double(std::max<std::size_t>(1,pair.raw_matches.size())));
        for(const auto&group:pair.discovery.clusters) {
            std::vector<Point2d> queries;std::vector<std::size_t> attempt_indices;
            for(auto row:group.members) {
                const auto q=pair.raw_matches[row];ProjectiveLocalFeatureAttempt attempt;
                attempt.pair=p;attempt.row=row;attempt.source=a;attempt.target=b;attempt.original=q;
                attempt.status="unqualified_motion_group";
                if(pair.discovery.completed&&group.refit_retains_all_members&&group.least_squares_model) {
                    if(source_alias(out.fitting,a,b,q.left))attempt.status="already_measured_source_feature";
                    else {attempt.status="native_fitting_query_requested";attempt_indices.push_back(out.attempts.size());queries.push_back(q.left);}
                }
                out.attempts.push_back(attempt);
            }
            if(queries.empty())continue;
            const auto inverse=invert_homography(*group.least_squares_model);require(inverse.has_value(),"Additional motion refit is singular");
            const ProjectiveLensSource from({images[a].width,images[a].height},identity_homography,global[a].division_coefficient()),
                to({images[b].width,images[b].height},*inverse,global[b].division_coefficient());
            if(!from.certificate().injective||!to.certificate().injective) {
                for(auto i:attempt_indices)out.attempts[i].status="unproved_additional_patch_map";
                continue;
            }
            const auto measured=measure(a,b,queries,from,to);
            for(std::size_t k=0;k<measured.size();++k) {
                auto &attempt=out.attempts[attempt_indices[k]];attempt.measured=true;attempt.measurement=measured[k];
                attempt.status="additional_original_rgb_match_failed";
                if(measured[k].match_valid) {
                    if(source_alias(out.fitting,a,b,queries[k]))attempt.status="already_measured_source_feature";
                    else {
                        require(out.fitting.size()<4096,"Complete local image fitting cohort exceeded its work budget");
                        out.fitting.push_back({a,b,{queries[k],measured[k].matched},weight});
                        attempt.used=true;attempt.status="additional_original_rgb_fitting_match";
                    }
                }
            }
        }
    }
    return out;
}
} // namespace panorama
