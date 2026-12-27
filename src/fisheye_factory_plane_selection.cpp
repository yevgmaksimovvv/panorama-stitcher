#include "fisheye_factory_plane.hpp"
#include "fisheye_factory_orientation.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/fisheye_native_matching.hpp"
#include "panorama/rotation_camera.hpp"

#include <algorithm>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>

namespace panorama::fisheye_cli {
namespace {
namespace fs=std::filesystem;
using capture_calibration::Ray;
using detail::native_fisheye::linear_table;
using detail::native_fisheye::native_rgb;

struct GeometryChange {
    std::size_t corrected=0,remaining=0,became_unknown=0,new_displacement=0,lost=0;
    bool improves() const { return corrected && !new_displacement && !lost; }
};

GeometryChange compare_geometry(std::span<const FactorySeamEdge> before,std::span<const FactorySeamEdge> after) {
    if (before.size()!=after.size()) throw std::runtime_error("Plane altered the owner edge inventory");
    GeometryChange result;
    for (std::size_t i=0;i<before.size();++i) {
        const auto &a=before[i];
        const auto &b=after[i];
        if (a.from!=b.from || a.to!=b.to) throw std::runtime_error("Plane altered edge ordering");
        using Status=FactoryEdgeStatus;
        result.remaining+=b.measured==Status::displaced;
        if (a.measured==Status::displaced) {
            result.corrected+=b.measured==Status::aligned;
            result.became_unknown+=b.measured==Status::unmeasured;
        } else {
            result.new_displacement+=b.measured==Status::displaced;
            result.lost+=a.measured==Status::aligned && b.measured!=Status::aligned;
        }
    }
    return result;
}

bool no_colour_regression(const ColourAudit &before,const ColourAudit &after) {
    using Coordinates=std::pair<std::size_t,std::size_t>;
    std::map<Coordinates,double> allowed;
    for (const auto &edge:before.residuals)
        if (!edge.subpixel_witness) allowed[{edge.from,edge.to}]=edge.after;
    for (const auto &edge:after.residuals) {
        if (edge.subpixel_witness)continue;
        const auto old=allowed.find({edge.from,edge.to});
        if (old==allowed.end() || edge.after>old->second)return false;
    }
    const std::set unknown(before.unmeasured_cross_edges.begin(),before.unmeasured_cross_edges.end());
    return std::ranges::all_of(after.unmeasured_cross_edges,[&](const auto &edge){return unknown.contains(edge);});
}

} // namespace

std::optional<FactoryPlaneExport> select_factory_plane(std::ostream &diagnostics,const FactoryCapture &capture,const fs::path &base,
        const fs::path &scratch,const fs::path &logs,const RgbImage &owners,const RgbImage &coverage,
        const SphericalComposition &composition,const FactoryBlendAudit &colour,const FactorySeamGeometry &geometry,
        bool constrain_edges) {
    std::vector<std::size_t> colour_centres;
    for (const auto &edge:colour.selected.residuals) if (!edge.subpixel_witness) {
        colour_centres.push_back(edge.from);
        colour_centres.push_back(edge.to);
    }
    const auto w=owners.width,h=owners.height,area=w*h;
    const auto search=fit_factory_planes(capture,w,geometry.edges,colour_centres,logs);
    std::ofstream ledger(logs/"factory-plane-candidates.csv");
    ledger<<"seed,decision,corrected,still_displaced,became_unknown,new_displacement,lost_aligned,decoded_windows,decoded_matches\n";
    const auto record=[&](std::size_t seed,std::string_view reason,GeometryChange change={},FactoryMotionAudit motion={}) {
        ledger<<seed<<','<<reason<<','<<change.corrected<<','<<change.remaining<<','<<change.became_unknown<<','
              <<change.new_displacement<<','<<change.lost<<','<<motion.controlled<<','<<motion.confirms<<'\n';
    };
    std::optional<FactoryPlaneExport> selected;
    if (!search.planes.empty()) fs::create_directories(scratch);
    const auto linear=linear_table();
    for (const auto &plane:search.planes) {
        const auto directory=scratch/std::to_string(plane.seed);
        if (!fs::create_directory(directory)) throw std::runtime_error("Factory plane trial directory already exists");
        const FactoryRayMap map=[&](std::size_t f,Ray ray) {return plane.apply(capture,f,ray);};
        const SphericalSourceSampler sample=[&](std::size_t f,std::size_t p,std::size_t width)
            ->std::optional<SphericalSourceSample> {
            const auto direction=equirectangular_direction({double(p%width),double(p/width)},width,width/2);
            const auto raw=map(f,Ray(direction.x,direction.y,direction.z));
            const auto coord=capture_calibration::project(capture.calibration.lenses[f],raw);
            if (!coord || !capture.aperture[f].contains_interpolation_taps({coord->x,coord->y}))return {};
            return SphericalSourceSample{native_rgb(capture.image[f],{coord->x,coord->y},linear),
                                         1.-cv::normalize(raw)[2]};
        };
        SphericalComposition candidate;
        candidate.owner=composition.owner;
        candidate.applied_gains=composition.applied_gains;
        candidate.covered=composition.covered;
        candidate.rgb={w,h,std::vector<std::uint8_t>(3*area)};
        RgbImage aperture=candidate.rgb;
        bool complete=true;
        for (std::size_t p=0;p<area;++p) {
            const auto owner=owners.pixels[3*p+1];
            const std::array hits{sample(0,p,w),sample(1,p,w)};
            const auto count=unsigned(bool(hits[0]))+unsigned(bool(hits[1]));
            if (bool(owner)!=bool(count) || (owner && !hits[owner-1])) {
                complete=false;
                break;
            }
            candidate.overlaps+=count==2;
            std::fill_n(aperture.pixels.begin()+3*p,3,std::uint8_t(127*count));
            if (!owner)continue;
            const auto &value=hits[owner-1]->linear_rgb;
            for (std::size_t c=0;c<3;++c) {
                const auto gained=std::clamp(value[c]*candidate.applied_gains[owner-1][c],0.,1.);
                candidate.rgb.pixels[3*p+c]=std::uint8_t(std::lround(255.*linear_to_srgb(gained)));
            }
        }
        if (!complete) {
            record(plane.seed,"coverage_changed");
            continue;
        }
        const auto direct=directory/"direct.png";
        write_coverage_png(direct,candidate.rgb,coverage);
        auto check=review_factory_seam_geometry(capture,direct,owners,&map,true);
        const auto change=compare_geometry(geometry.edges,check.edges);
        if (!change.improves()) {
            record(plane.seed,"geometry_refused",change);
            continue;
        }
        if (selected && std::tuple(-std::ptrdiff_t(change.corrected),change.remaining,change.became_unknown,plane.seed)>=
            std::tuple(-std::ptrdiff_t(selected->corrected),selected->still_displaced,selected->became_unknown,selected->seed)) {
            record(plane.seed,"lower_rank",change);
            continue;
        }
        const auto blend_dir=directory/"blend";
        auto blended=blend_factory_capture(diagnostics,direct,blend_dir,owners,candidate,sample,constrain_edges);
        if (!no_colour_regression(colour.selected,blended.selected)) {
            record(plane.seed,"colour_refused",change);
            continue;
        }
        const auto raster=blended.used_local_tone ? blend_dir/"direct-tone.png"
            : blended.used_multiband ? blend_dir/"transition-preview.png" : direct;
        const auto motion=verify_factory_plane_motion(capture,plane,base,raster,owners,geometry.edges,check.edges,
                                                       directory/"factory-plane-motion.csv");
        if (!motion.confirms || motion.confirms!=motion.controlled) {
            record(plane.seed,"decoded_motion_refused",change,motion);
            continue;
        }
        fs::rename(raster,directory/"panorama.png");
        record(plane.seed,"passed",change,motion);
        selected=FactoryPlaneExport{plane.seed,change.corrected,change.remaining,change.became_unknown,
            candidate.overlaps,directory,std::move(aperture),std::move(blended),std::move(check),motion};
    }
    ledger.close();
    if (!ledger) throw std::runtime_error("Could not write factory plane candidate ledger");
    std::ofstream decision(logs/"factory-auto-plane.json");
    decision<<"{\"status\":\""<<(selected?"comparison_candidate":"retained_reference")<<"\",\"models\":"
            <<search.planes.size();
    if (selected)
        decision<<",\"seed\":"<<selected->seed<<",\"corrected\":"<<selected->corrected
                <<",\"remaining\":"<<selected->still_displaced
                <<",\"became_unknown\":"<<selected->became_unknown
                <<",\"decoded_matches\":"<<selected->motion.confirms
                <<",\"distinct_windows\":"<<selected->motion.distinct_windows;
    else
        decision<<",\"reason\":\""<<(search.planes.empty()?search.reason:"no_candidate_passed_geometry_colour_and_decoding")<<'"';
    decision<<"}\n";
    decision.close();
    if (!decision) throw std::runtime_error("Could not write factory plane decision");
    return selected;
}
} // namespace panorama::fisheye_cli
