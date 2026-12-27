#include "panorama/projective_local_refinement.hpp"
#include "projective_local_decision.hpp"
#include "panorama/native_window_mean_supplement.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <utility>

namespace panorama {
namespace {
void require(bool v,const char*m){if(!v)throw std::invalid_argument(m);}
bool aliases(const SeriesFitMatch &known,std::size_t source,std::size_t target,
              const PointPair &p,double radius) {
    PointPair q;
    if(known.source==source&&known.target==target)q=known.points;
    else if(known.source==target&&known.target==source)q={known.points.right,known.points.left};
    else return false;
    return std::hypot(p.left.x-q.left.x,p.left.y-q.left.y)<=radius&&
           std::hypot(p.right.x-q.right.x,p.right.y-q.right.y)<=radius;
}
}
ProjectiveLocalRefinement refine_projective_lens_local(
    std::span<const ProjectiveLensSource> global,std::span<const SeriesFitMatch> coarse,
    std::span<const PlanarMotionPairDiscovery> motions,std::size_t reference,const ProjectiveLocalConfig &c) {
    require(global.size()>=2&&global.size()<=15&&reference<global.size()&&coarse.size()>=8&&
        c.grid_step>=4&&c.grid_step<=64&&c.maximum_frame_vertices>=4&&c.maximum_frame_vertices<=8192&&
        std::isfinite(c.alias_radius)&&c.alias_radius==3&&!c.optimizer.refine_global_poses&&c.optimizer.refine_local_fields,
        "Invalid projective lens local-refinement input/configuration");
    ProjectiveLocalRefinement out;out.reference=reference;out.configuration=c;
    for(std::size_t f=0;f<global.size();++f) {
        require(global[f].certificate().injective,"Local refinement global source is uncertified");
        out.frames.push_back({global[f].width(),global[f].height(),global[f].homography(),{},f==reference,global[f].division_coefficient()});
    }
    out.fitting.assign(coarse.begin(),coarse.end());
    std::map<std::pair<std::size_t,std::size_t>,double> edge_weight;
    for(const auto &m:coarse) {
        require(m.source<global.size()&&m.target<global.size()&&m.source!=m.target&&
            std::isfinite(m.weight)&&m.weight>0&&m.weight<=1,"Invalid original local fitting row/weight");
        edge_weight.try_emplace(std::minmax(m.source,m.target),m.weight);
    }
    if(out.fitting.size()>4096){out.status="refused_complete_local_fitting_budget";out.completed=true;return out;}
    for(std::size_t p=0;p<motions.size();++p) {
        const auto &pair=motions[p];require(pair.source<pair.target&&pair.target<global.size(),"Invalid local raw source pair");
        auto policy=pair.discovery.configuration;
        require(policy.source_division_coefficient==global[pair.source].division_coefficient()&&
            policy.target_division_coefficient==global[pair.target].division_coefficient()&&
            policy.inlier_threshold==GeometryConfig{}.inlier_threshold,"Raw motion lens/geometry context differs");
        require(discover_planar_motions(pair.raw_matches,global[pair.source].width(),global[pair.source].height(),
            global[pair.target].width(),global[pair.target].height(),policy)==pair.discovery,
            "Local fitting raw motion snapshot changed");
        const auto weight=edge_weight.contains({pair.source,pair.target})?edge_weight.at({pair.source,pair.target}):
            1/std::sqrt(double(std::max<std::size_t>(1,pair.raw_matches.size())));
        for(std::size_t cluster=0;cluster<pair.discovery.clusters.size();++cluster) {
            const auto &group=pair.discovery.clusters[cluster];
            for(auto row:group.members) {
                LocalRawMatchAttempt attempt{p,cluster,row,false,"unqualified_motion_group"};
                if(pair.discovery.completed&&group.refit_retains_all_members&&group.least_squares_model) {
                    const auto &point=pair.raw_matches[row];
                    const bool alias=std::any_of(out.fitting.begin(),out.fitting.end(),[&](const auto &m){
                        return aliases(m,pair.source,pair.target,point,c.alias_radius);
                    });
                    if(alias)attempt.status="already_measured_fitting_track";
                    else {
                        attempt.included=true;attempt.status="additional_image_fitting_match";
                        out.fitting.push_back({pair.source,pair.target,point,weight});
                    }
                }
                out.raw_attempts.push_back(attempt);
            }
        }
    }
    if(out.fitting.size()>4096){out.status="refused_complete_local_fitting_budget";out.completed=true;return out;}
    std::vector<CoupledDeformationObservation> fitting;std::vector<double> multipliers;
    for(const auto&m:out.fitting) {
        fitting.push_back({m.source,m.target,m.points.left,m.points.right});
        // Coupled QR uses row-multiplier squared; SeriesFitMatch stores the
        // objective weight. Preserve the existing weight, not its square.
        multipliers.push_back(std::sqrt(m.weight));
    }
    out.local=refine_coupled_deformations(out.frames,fitting,reference,c.optimizer,multipliers);
    out.completed=true;
    if(!out.local.available||out.local.proposed.size()!=global.size()) {
        out.status=out.local.status;return out;
    }
    for(std::size_t f=0;f<global.size();++f) {
        const auto &frame=out.frames[f];const auto *field=out.local.proposed[f]?&*out.local.proposed[f]:nullptr;
        require(certify_coupled_source_chart(frame,field),"Local solver returned an uncertified complete lens chart");
        const auto grid_size = [&](std::size_t step) {
            return std::array{(frame.width - 1) / step + 2, (frame.height - 1) / step + 2};
        };
        const auto fits = [&](std::size_t step) {
            const auto [columns, rows] = grid_size(step);
            return columns <= 1025 && rows <= 1025 && columns <= c.maximum_frame_vertices / rows;
        };
        // For large sensors use the finest spacing that fits the same vertex
        // budget. The source chart and the native RGB acceptance stay fixed.
        std::size_t minimum_step = 4, upper = std::max({minimum_step, frame.width, frame.height});
        while (minimum_step < upper) {
            const auto middle = minimum_step + (upper - minimum_step) / 2;
            if (fits(middle))
                upper = middle;
            else
                minimum_step = middle + 1;
        }
        bool built=false;
        for (auto step = std::max(c.grid_step, minimum_step);; step = std::max(minimum_step, step / 2)) {
            const auto [nx, ny] = grid_size(step);
            std::vector<Point2d> vertices;vertices.reserve(nx*ny);
            for(std::size_t y=0;y<ny;++y)for(std::size_t x=0;x<nx;++x) {
                const Point2d p{-.5+double(frame.width)*x/(nx-1),-.5+double(frame.height)*y/(ny-1)};
                const auto q=coupled_source_coordinate(frame,field,p);
                require(q.has_value(),"Complete local lens source node disappeared");vertices.push_back(*q);
            }
            ForwardSourceMesh mesh(frame.width,frame.height,nx,ny,vertices);
            if(mesh.certificate().injective) {
                out.meshes.push_back(std::move(mesh));out.mesh_steps.push_back(step);built=true;break;
            }
            if (step == minimum_step)
                break;
        }
        if(!built){out.meshes.clear();out.mesh_steps.clear();out.status="refused_local_lens_mesh_certificate_or_budget";return out;}
    }
    out.mesh_proposal_available=true;out.status="certified_local_projective_lens_mesh_proposal";return out;
}
bool detail::decide_projective_local_mesh(const NativeImageGeometryAudit &baseline,
                                          const NativeImageGeometryAudit &proposal,
                                          const NativeWindowMeanSupplement *baseline_supplement,
                                          const NativeWindowMeanSupplement *proposal_supplement,
                                          NativeRefinementGuard *evidence) {
    const bool image_supported = proposal.image_alignment_supported ||
        (proposal_supplement && proposal_supplement->image_alignment_supported);
    const bool eligible = baseline.processing_completed && proposal.processing_completed && image_supported &&
        proposal.required_graph_connected && proposal.source_meshes.size() == baseline.original_sizes.size() &&
        proposal.source_cameras.empty() && proposal.source_projective_lenses.empty();
    if (!eligible && !evidence)
        return false;
    auto guard = assess_native_refinement(baseline, proposal, baseline_supplement, proposal_supplement);
    const bool adopt = eligible && guard.nonregressing && guard.material_gain;
    if (evidence)
        *evidence = std::move(guard);
    return adopt;
}
bool may_adopt_projective_local_mesh(const NativeImageGeometryAudit &baseline,
                                      const NativeImageGeometryAudit &proposal,
                                      const NativeWindowMeanSupplement *baseline_supplement,
                                      const NativeWindowMeanSupplement *proposal_supplement) {
    return detail::decide_projective_local_mesh(baseline, proposal, baseline_supplement, proposal_supplement,
                                                nullptr);
}
} // namespace panorama
