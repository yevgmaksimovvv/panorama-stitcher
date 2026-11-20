#include "panorama/scene_depth_surface.hpp"
#include "panorama/scene_depth_sweep.hpp"
#include "panorama/scene_depth_refinement.hpp"
#include "panorama/scene_native_reanchor.hpp"
#include "panorama/native_image_geometry.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
using namespace panorama;
constexpr PinholeIntrinsics intrinsics{241,201,100,100,120,100};
const RotationCamera camera(intrinsics,identity_homography);
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
Direction3d landmark(Point2d p, double z) {
    return {(p.x-intrinsics.cx)*z/intrinsics.fx,(p.y-intrinsics.cy)*z/intrinsics.fy,z};
}
void plane() {
    std::vector<Direction3d> points;
    for (const auto y : {60.,80.,100.,120.,140.})
        for (const auto x : {60.,80.,100.,120.,140.})
            points.push_back(landmark({x,y},4));
    const SceneDepthSurface surface(camera,camera,{0,0,0},{.4,0,0},points,18,12);
    require(surface.facet_count() == 32 && surface.available_landmarks() == 25,
            "Planar grid did not produce its shared triangles");
    for (const auto p : {Point2d{83.3,77.9},Point2d{115.4,107.7},Point2d{136,132},Point2d{100,100}}) {
        const auto target = surface.transfer(0,p).pixel;
        require(target && std::hypot(target->x-p.x+10,target->y-p.y) < 1e-9,
                "Physical plane transfer is not the independent analytic translation");
        const auto original = surface.transfer(1,*target).pixel;
        require(original && std::hypot(original->x-p.x,original->y-p.y) < 1e-9,
                "Shared plane does not invert to the original acquired pixel");
    }
    require(!surface.transfer(0,{151,111}).pixel,
            "A ray beyond the supported convex hull was extrapolated");
}
void occlusion() {
    std::vector<Direction3d> points;
    // Both triangular layers project around x=140 in the displaced view.
    // In the first view, their centres are separated by 25 pixels.
    for (const auto p : {Point2d{184,96},Point2d{196,96},Point2d{190,108}})
        points.push_back(landmark(p,2));
    for (const auto p : {Point2d{159,96},Point2d{171,96},Point2d{165,108}})
        points.push_back(landmark(p,4));
    const SceneDepthSurface surface(camera,camera,{0,0,0},{1,0,0},points,32,32);
    require(surface.facet_count() == 2 && surface.rejected_facets() > 0,
            "Wide unsupported facets bridged the two depth layers");
    const auto near = surface.transfer(0,{190,101});
    const auto far = surface.transfer(0,{165,101});
    require(near.pixel && std::abs(near.pixel->x-140) < 1e-9 && !far.pixel &&
                far.status == "target_surface_occlusion",
            "Near/far visibility was not reciprocal across the sensors");
    const auto reverse = surface.transfer(1,{140,101}).pixel;
    require(reverse && std::abs(reverse->x-190) < 1e-9,
            "The farther patch replaced the nearest visible surface");
    const SceneDepthSurface prior(camera,camera,{0,0,0},{1,0,0},std::span(points).last(3),32,32);
    const auto preserved = prior.transfer(0,{165,101},&surface);
    const auto conflicts = prior.transfer(0,{190,101},&surface);
    require(preserved.pixel && std::abs(preserved.pixel->x-140) < 1e-9 &&
                !conflicts.pixel && conflicts.status == "target_surface_occlusion",
            "An extension overwrote an established surface or crossed a conflicting inverse projection");
}
void native_lift() {
    const RotationCamera small(intrinsics,identity_homography,-.16);
    const RotationCamera large({2*intrinsics.width,2*intrinsics.height,2*intrinsics.fx,2*intrinsics.fy,
        2*(intrinsics.cx+.5)-.5,2*(intrinsics.cy+.5)-.5},identity_homography,-.16);
    std::vector<Direction3d> points;
    for (const auto y : {50.,70.,90.,110.,130.,150.})
        for (const auto x : {50.,70.,90.,110.,130.,150.})
            points.push_back(landmark({x,y},4));
    const SceneDepthSurface prepared(small,small,{0,0,0},{.34,0,0},points,18,12);
    const SceneDepthSurface native(large,large,{0,0,0},{.34,0,0},points,18,12);
    const auto world = landmark({103.2,91.7},4);
    const auto small_query = small.original_coordinate(world);
    const auto exact_target = large.original_coordinate({world.x-.34,world.y,world.z});
    require(small_query && exact_target,"Lift control escaped the acquired aperture");
    const auto before = prepared.transfer(0,*small_query).pixel;
    const auto after = native.transfer(0,{2*(small_query->x+.5)-.5,2*(small_query->y+.5)-.5}).pixel;
    require(before && after && std::hypot(after->x-exact_target->x,after->y-exact_target->y) < 1e-9 &&
                std::hypot(after->x-(2*(before->x+.5)-.5),after->y-(2*(before->y+.5)-.5)) < 1e-9,
            "Uniform lift changed the physical depth transfer or radial lens");
}
RgbImage analytic_photo(double centre_x) {
    RgbImage im{intrinsics.width,intrinsics.height,std::vector<std::uint8_t>(3*intrinsics.width*intrinsics.height)};
    for (std::size_t y = 0; y < im.height; ++y)
        for (std::size_t x = 0; x < im.width; ++x) {
            const auto u = (double(x)-120)*.04+centre_x, v = (double(y)-100)*.04;
            const auto c = .50+.16*std::sin(15*u+3*v)+.17*std::cos(11*v-4*u)+.11*std::sin(3*u*v+17*u);
            for (std::size_t ch = 0; ch < 3; ++ch)
                im.pixels[3*(im.width*y+x)+ch] = std::uint8_t(std::lround(c*255));
        }
    return im;
}
void rgb() {
    std::vector<Direction3d> points;
    for (const auto y : {40.,60.,80.,100.,120.,140.,160.})
        for (const auto x : {40.,60.,80.,100.,120.,140.,160.,180.})
            points.push_back(landmark({x,y},4));
    const SceneDepthSurface surface(camera,camera,{0,0,0},{.4,0,0},points,18,12);
    const auto a = analytic_photo(0);
    auto b = analytic_photo(.4);
    const std::vector<Point2d> queries{{78,75},{91,83},{111,92},{125,109},{150,123}};
    NativeImageGeometryConfig config;
    config.sampling = NativePatchSampling::common_footprint;
    config.descriptor = NativePatchDescriptor::gaussian_grid;
    const auto measure = [&](const RgbImage &target) {
        return measure_native_mapped_points(a,target,queries,[&](Point2d p) { return surface.transfer(0,p).pixel; },
            [&](Point2d p) { return surface.transfer(1,p).pixel; },config,{},identity_homography);
    };
    std::size_t good = 0;
    for (const auto &row : measure(b)) {
        good += row.match_valid && row.symmetric_drift < 1e-6;
        if (!row.match_valid || row.symmetric_drift >= 1e-6)
            std::cerr << row.source_point.x << ',' << row.source_point.y << ' ' << row.status
                      << ' ' << row.symmetric_drift << '\n';
    }
    require(good == queries.size(),"Independent RGB did not recover the analytically aligned planar detail");
    std::ranges::fill(b.pixels,127);
    for (const auto &row : measure(b))
        require(!row.match_valid,"A blank photo passed a predicted depth patch");
}
void sweep() {
    NativeImageGeometryConfig config;
    config.sampling = NativePatchSampling::common_footprint;
    config.descriptor = NativePatchDescriptor::gaussian_grid;
    const auto a = analytic_photo(0);
    auto b = analytic_photo(.4);
    const std::vector<Point2d> queries{{78,75},{91,83},{111,92},{125,109},{150,123}};
    const auto measure = [&](const RgbImage &target, Direction3d centre, InverseDepthRange range) {
        return sweep_scene_depth(a,target,camera,camera,{0,0,0},centre,range,range,identity_homography,queries,config);
    };
    const auto correct = measure(b,{.4,0,0},{.09,.45});
    require(correct.size() == queries.size(),"Sweep did not retain its fixed queries");
    for (const auto &r : correct) {
        require(r.landmark && r.status == "depth_reciprocal_confirmed" &&
                    std::abs(r.landmark->z-4) < .01 && std::abs(r.target.x-r.source.x+10) < .02 &&
                    r.roundtrip <= config.maximum_roundtrip,
                "Reciprocal depth sweep did not recover known positive depth");
    }
    for (const auto &r : measure(a,{0,0,0},{.09,.45}))
        require(!r.landmark && r.status == "depth_parallax_unobservable",
                "A co-located camera fabricated depth");
    for (const auto &r : measure(b,{.4,0,0},{.115,.215}))
        require(!r.landmark,"Search returned depth outside its calibrated domain");
    std::ranges::fill(b.pixels,127);
    for (const auto &r : measure(b,{.4,0,0},{.09,.45}))
        require(!r.landmark,"Textureless target fabricated a reciprocal depth");
    const auto periodic = [](std::size_t shift) {
        RgbImage image{intrinsics.width,intrinsics.height,
                       std::vector<std::uint8_t>(3*intrinsics.width*intrinsics.height)};
        for (std::size_t y = 0; y < image.height; ++y)
            for (std::size_t x = 0; x < image.width; ++x) {
                const auto u = double((x+shift)%12);
                const auto value = .5+.19*std::sin(.5235987755982988*u+.13*y) +
                    .16*std::cos(1.0471975511965976*u-.38*y)+.09*std::sin(.29*y);
                for (std::size_t ch = 0; ch < 3; ++ch)
                    image.pixels[3*(image.width*y+x)+ch] = std::uint8_t(std::lround(255*value));
            }
        return image;
    };
    const auto repeating = sweep_scene_depth(periodic(0),periodic(10),camera,camera,{0,0,0},{.4,0,0},
        {.05,.85},{.05,.85},identity_homography,queries,config);
    for (const auto &r : repeating)
        require(!r.landmark && (r.status == "depth_ambiguous" || r.status == "depth_search_boundary"),
                "A repeated texture silently chose one of several depths");
}
void depth_residual() {
    const std::array<NativeCoordinateMap,2> base{
        [](Point2d p) -> std::optional<Point2d> { return Point2d{p.x-10,p.y}; },
        [](Point2d p) -> std::optional<Point2d> { return Point2d{p.x+10,p.y}; }};
    // Independent compact Wendland target, with one occupied basis cell.
    const auto measured = [](Point2d q) {
        const auto t = std::hypot((q.x+.5)/intrinsics.width-14.5/32,
                                  (q.y+.5)/intrinsics.height-10.5/24)/.125;
        const auto u = std::max(0.,1-t);
        const auto k = u*u*u*u*(4*t+1);
        return Point2d{q.x+2.4*k,q.y-1.1*k};
    };
    std::vector<SceneDepthResidualAnchor> anchors;
    for (const auto x : {105.,107.,109.,111.})
        for (const auto y : {85.,87.,89.})
            anchors.push_back({{x,y},measured({x,y})});
    const auto fit = fit_scene_depth_residual(anchors,intrinsics.width,intrinsics.height);
    require(fit.available && fit.fitting_residuals.size() == anchors.size(),
            "The original RGB displacement did not produce a certified residual field");
    const Point2d p{128,94}, expected = measured(*base[0](p));
    const auto q = corrected_scene_depth_transfer(0,p,base[0],intrinsics.width,intrinsics.height,fit.proposed,64);
    require(q && std::hypot(q->x-expected.x,q->y-expected.y) < .06,
            "Residual fit did not transfer to the held-out point");
    const auto reverse = corrected_scene_depth_transfer(1,*q,base[1],intrinsics.width,intrinsics.height,fit.proposed,64);
    require(reverse && std::hypot(reverse->x-p.x,reverse->y-p.y) < 1e-8,
            "Depth residual inverse did not use the same target field");
    const Point2d boundary{-.5,88};
    const auto preserved = deform_image_coordinate(&fit.proposed,intrinsics.width,intrinsics.height,boundary);
    require(preserved.x == boundary.x && preserved.y == boundary.y,
            "The residual moved an acquired aperture border");
}
void refinement_guard() {
    const std::array<NativeCoordinateMap,2> base{
        [](Point2d p){ return std::optional(p); },
        [](Point2d p){ return std::optional(p); }};
    const auto shift = [](double dx) -> std::array<NativeCoordinateMap,2> {
        return {[dx](Point2d p){ return std::optional(Point2d{p.x+dx,p.y}); },
                [dx](Point2d p){ return std::optional(Point2d{p.x-dx,p.y}); }};
    };
    NativeGeometryObservation old;
    old.source_point = {30,20};
    old.matched = {33,20};
    old.eligible = old.match_valid = true;
    old.symmetric_drift = 3;
    auto good = old;
    good.symmetric_drift = 0;
    const std::array gained{SceneDepthRgbComparison{0,old,good}};
    const auto accepted = assess_scene_depth_refinement(gained,base,shift(3),2);
    require(accepted.accepted && accepted.frozen_p95_before == 3 && accepted.frozen_p95_after == 0,
            "A nonregressing improvement should pass the frozen-target audit");
    good.matched = {22,20};
    const std::array replacement{SceneDepthRgbComparison{0,old,good}};
    const auto refused = assess_scene_depth_refinement(replacement,base,shift(-8),2);
    require(!refused.accepted && refused.worsened_exceedances == 1 && refused.frozen_p95_after == 11,
            "A different RGB match concealed regression of a frozen target");
    old.matched = {31,20};
    old.symmetric_drift = 1;
    auto lost = old;
    lost.match_valid = false;
    const auto loss = assess_scene_depth_refinement(std::array{SceneDepthRgbComparison{0,old,lost}},base,shift(1),2);
    require(!loss.accepted && loss.lost_matches == 1 && loss.lost_within == 1,
            "A previous RGB confirmation was dropped");
}
void reanchor() {
    const Direction3d a{0,0,0}, b{.4,0,0}, normal{0,0,1};
    const auto layered = [](double centre) {
        RgbImage image{intrinsics.width,intrinsics.height,
                       std::vector<std::uint8_t>(3*intrinsics.width*intrinsics.height)};
        for (std::size_t y = 0; y < image.height; ++y)
            for (std::size_t x = 0; x < image.width; ++x) {
                const auto scale = y < 100 ? .04 : .02;
                const auto u = (double(x)-120)*scale+centre, v = (double(y)-100)*scale;
                const auto colour = .5+.16*std::sin(17*u+3*v)+.18*std::cos(19*v-4*u)+.11*std::sin(27*u-11*v);
                for (auto ch = 0; ch < 3; ++ch)
                    image.pixels[3*(image.width*y+x)+ch] = std::uint8_t(std::lround(colour*255));
            }
        return image;
    };
    std::vector<NativeMappedPointQuery> queries;
    const std::array source{Point2d{95,66},Point2d{142,142},Point2d{126,79},Point2d{171,153}};
    for (const auto p : source) {
        const Direction3d plane{0,0,p.y < 100 ? 4. : 2.};
        queries.push_back({p,
            [=](Point2d q){return map_scene_landmark_plane(camera,camera,a,b,plane,normal,q);},
            [=](Point2d q){return map_scene_landmark_plane(camera,camera,b,a,plane,normal,q);}});
    }
    NativeImageGeometryConfig config;
    config.sampling = NativePatchSampling::common_footprint;
    config.descriptor = NativePatchDescriptor::gaussian_grid;
    const auto measured = measure_native_mapped_queries(layered(0),layered(.4),queries,config,{},identity_homography);
    const std::array cameras{camera,camera};
    const std::array centres{a,b};
    for (std::size_t i = 0; i < measured.size(); ++i) {
        const auto &m = measured[i];
        const auto z = source[i].y < 100 ? 4. : 2.;
        require(m.match_valid && std::hypot(m.matched.x-source[i].x+40/z,m.matched.y-source[i].y) < 1e-6,
                "Two depths in the same native batch did not keep their own RGB maps");
        const std::array observations{SceneTrackObservation{0,m.source_point,1},SceneTrackObservation{1,m.matched,1}};
        const auto reconstructed = triangulate_fixed_scene_track(cameras,centres,observations);
        require(reconstructed && std::abs(reconstructed->z-z) < 1e-6,
                "The native remeasurements did not recover the original scene depth");
    }
    require(!map_scene_landmark_plane(camera,camera,a,b,{0,0,-4},normal,{120,100}),
            "A plane behind the camera created a native patch prediction");
    const std::array parallel{SceneTrackObservation{0,{120,100},1},SceneTrackObservation{1,{120,100},1}};
    require(!triangulate_fixed_scene_track(cameras,centres,parallel),"Parallel rays fabricated finite depth");
}
} // namespace
int main(int argc, char **argv) try {
    require(argc == 2,"Supply a scene depth case");
    const std::string_view name(argv[1]);
    if (name == "plane")
        plane();
    else if (name == "occlusion")
        occlusion();
    else if (name == "rgb")
        rgb();
    else if (name == "native_lift")
        native_lift();
    else if (name == "sweep")
        sweep();
    else if (name == "depth_residual")
        depth_residual();
    else if (name == "refinement_guard")
        refinement_guard();
    else if (name == "reanchor")
        reanchor();
    else
        throw std::invalid_argument("Unknown scene depth test");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
