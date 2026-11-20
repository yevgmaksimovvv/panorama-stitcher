#include "panorama/scene_position_seed.hpp"
#include "panorama/scene_bundle.hpp"
#include "panorama/scene_bundle_validation.hpp"
#include "panorama/detail/scene_bundle_projection.hpp"
#include "panorama/scene_track_extension.hpp"
#include "panorama/rotation_camera_validation.hpp"
#include "panorama/rotation_translation.hpp"
#include "panorama/detail/native_harris_queries.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <ranges>
#include <stdexcept>

namespace {
using namespace panorama;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
void assembly() {
    const std::vector<SeriesFrame> frames(4,{360,240});
    const std::vector<SeriesFitMatch> matches{
        {0,1,{{10,10},{12,10}},.25}, {1,2,{{13,10},{16,10}},.75},
        {0,1,{{90,80},{100,80}},1}, {1,2,{{102,80},{103,80}},1},
        {1,3,{{104,80},{106,80}},1},
        {0,1,{{230,210},{240,210}},1}};
    const auto grouped = assemble_scene_tracks(frames,matches);
    require(grouped.completed && grouped.tracks.size() == 3 && grouped.match_tracks.size() == matches.size(),
            "Track assembly lost correspondence ancestry");
    const auto &triple = grouped.tracks[grouped.match_tracks[0]];
    require(grouped.match_tracks[0] == grouped.match_tracks[1] && triple.observations.size() == 3 &&
                triple.observations[1].pixel.x == 13 && triple.observations[1].weight == .75,
            "Triple did not retain an actual weighted in-frame observation");
    const auto conflict = grouped.match_tracks[2];
    require(conflict == grouped.match_tracks[3] && conflict == grouped.match_tracks[4] &&
                grouped.tracks[conflict].status == SceneTrackStatus::conflicting_observations &&
                grouped.tracks[conflict].observations.empty(),
            "An in-frame chain slipped beyond the legal track diameter");
    auto reversed = matches;
    std::ranges::reverse(reversed);
    for (auto &m : reversed) {
        std::swap(m.source,m.target);
        std::swap(m.points.left,m.points.right);
    }
    const auto other = assemble_scene_tracks(frames,reversed);
    require(std::ranges::equal(grouped.match_tracks,other.match_tracks|std::views::reverse),
            "Endpoint order changed the track assignments");
    const auto budget = assemble_scene_tracks(frames,matches,3,1);
    require(!budget.completed && budget.tracks.empty() && budget.match_tracks.empty(),
            "An exhausted work budget exposed partial tracks");
}

using Vector = std::array<double,3>;
constexpr std::array<Vector,5> known_centres{{{0,0,0},{.23,.02,.05},{.41,-.08,.12},
                                               {.37,.16,-.03},{.09,.21,.08}}};
constexpr std::array angles{.02,-.06,.12,.03,-.07};
constexpr PinholeIntrinsics k{684,512,650,621,341.5,255.5};

std::vector<RotationCamera> analytic_cameras() {
    std::vector<RotationCamera> cameras;
    for (const auto yaw : angles) {
        const auto c = std::cos(yaw), s = std::sin(yaw);
        cameras.emplace_back(k,Homography{c,0,s,0,1,0,-s,0,c});
    }
    return cameras;
}
Point2d independent_pixel(Vector point, Vector centre, double angle) {
    const auto x = point[0]-centre[0], y = point[1]-centre[1], z = point[2]-centre[2];
    const auto c = std::cos(angle), s = std::sin(angle), depth = s*x+c*z;
    return {k.cx+k.fx*(c*x-s*z)/depth,k.cy+k.fy*y/depth};
}
Vector point(std::size_t i) {
    return {.18*double(i%8)-.67, .13*double(i/8)-.41, 3.2+.57*double(i%7)};
}
std::vector<SceneTrack> scene(bool translated) {
    std::vector<SceneTrack> tracks;
    for (std::size_t i = 0; i < 64; ++i) {
        SceneTrack track;
        for (std::size_t f = 0; f < known_centres.size(); ++f)
            track.observations.push_back({f,independent_pixel(point(i),translated ? known_centres[f] : Vector{},angles[f])});
        tracks.push_back(std::move(track));
    }
    return tracks;
}
double length(Vector v) { return std::hypot(v[0],v[1],v[2]); }
void position() {
    const auto cameras = analytic_cameras();
    const auto points = scene(true);
    const auto result = seed_scene_positions(cameras,points);
    require(result.status == "finite_position_seed" && result.numerical_rank == result.required_rank &&
                result.fully_projected_tracks == points.size() && result.projected_p95_px < 1e-7,
            "Full-rank analytic scene did not produce physical camera centres");
    double maximum = 0;
    for (const auto &c : known_centres)
        maximum = std::max(maximum,length(c));
    for (std::size_t f = 0; f < cameras.size(); ++f) {
        const auto c = result.centres[f];
        const auto &truth = known_centres[f];
        require(std::hypot(c.x-truth[0]/maximum,c.y-truth[1]/maximum,c.z-truth[2]/maximum) < 1e-7,
                "Recovered scene centre differs after scale alignment");
    }
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto p = *result.points[i];
        const auto truth = point(i);
        require(std::hypot(p.x-truth[0]/maximum,p.y-truth[1]/maximum,p.z-truth[2]/maximum) < 1e-6,
                "Recovered 3D point has incorrect multi-view depth");
    }
    const Vector heldout{.37,-.19,6.22};
    const auto a = result.centres[1], b = result.centres[4];
    RotationTranslationFit fixed_baseline;
    fixed_baseline.available = true;
    fixed_baseline.baseline = {b.x-a.x,b.y-a.y,b.z-a.z};
    const auto pair = measure_rotation_translation(cameras[1],cameras[4],fixed_baseline,
        {independent_pixel(heldout,known_centres[1],angles[1]),
         independent_pixel(heldout,known_centres[4],angles[4])});
    require(pair.status == "measured" && pair.translation_correction_px < 1e-7 &&
                pair.rotation_correction_px > 1,
            "Recovered centres did not transfer to a held-out two-view observation");
    std::cout << "Analytic full-rank " << result.numerical_rank << '/' << result.required_rank
              << ", projected P95 " << result.projected_p95_px << " px\n";
}
void rank() {
    const auto cameras = analytic_cameras();
    const auto pure = seed_scene_positions(cameras,scene(false));
    require(pure.centres.empty() && pure.parallel_tracks == 64 && pure.structural_rank_bound == 0,
            "Pure rotation fabricated finite depths");
    std::vector<SceneTrack> ring;
    for (std::size_t e = 0; e < cameras.size(); ++e) {
        const auto next = (e+1)%cameras.size();
        const auto a = std::min(e,next), b = std::max(e,next);
        for (std::size_t i = 0; i < 9; ++i) {
            const auto p = point(9*e+i);
            SceneTrack track;
            track.observations = {{a,independent_pixel(p,known_centres[a],angles[a])},
                                  {b,independent_pixel(p,known_centres[b],angles[b])}};
            ring.push_back(std::move(track));
        }
    }
    const auto deficient = seed_scene_positions(cameras,ring);
    require(deficient.centres.empty() && deficient.structural_rank_bound == 10 && deficient.required_rank == 11,
            "Two-view-only five-camera ring gained a nonexistent scale relation");
}
RgbImage textured_image(std::size_t width, std::size_t height) {
    RgbImage original{width,height,std::vector<std::uint8_t>(3*width*height)};
    for (std::size_t y = 0; y < height; ++y)
        for (std::size_t x = 0; x < width; ++x) {
            const double linear = .51+.21*std::sin(.48*x+.19*y)+.16*std::cos(.16*x-.52*y)+
                                  .10*std::sin(.093*x*y);
            const auto byte = std::uint8_t(std::lround(255*std::clamp(linear,0.,1.)));
            for (std::size_t c = 0; c < 3; ++c)
                original.pixels[3*(width*y+x)+c] = byte;
        }
    return original;
}
void extension() {
    constexpr std::size_t width = 245, height = 181;
    const RotationCamera camera({width,height,220,220,122,90},identity_homography);
    const std::vector<RotationCamera> cameras(3,camera);
    auto images = std::vector<RgbImage>(3,textured_image(width,height));
    std::vector<SceneTrack> tracks;
    for (const auto y : {40.,70.,100.,130.})
        for (const auto x : {40.,80.,120.,160.,200.}) {
            SceneTrack t;
            t.observations = {{0,{x,y}},{1,{x,y}}};
            tracks.push_back(std::move(t));
        }
    auto config = rotation_camera_native_config();
    config.columns = config.rows = 4;
    const auto good = extend_ordered_scene_tracks(images,cameras,tracks,config);
    require(good.attempts.size() == tracks.size() && !good.added.empty() && good.added.size()%2 == 0,
            "Three identical acquired views did not confirm a reserved-independent third observation");
    for (const auto &a : good.attempts)
        if (a.status == "third_view_confirmed")
            require(a.agreement_px < 1e-9 && a.measurements[0].match_valid && a.measurements[1].match_valid,
                    "Third view was accepted without both independent template checks");
    std::ranges::fill(images.back().pixels,128);
    const auto bad = extend_ordered_scene_tracks(images,cameras,tracks,config);
    require(bad.attempts.size() == good.attempts.size() && bad.added.empty(),
            "A blank third frame looked like a confirmed multi-view track");
}
void direct_triplets() {
    constexpr std::size_t width = 245, height = 181;
    const PinholeIntrinsics intrinsics{width,height,220,220,122,90};
    const RotationCamera camera(intrinsics,identity_homography);
    auto cameras = std::vector<RotationCamera>(3,camera);
    auto images = std::vector<RgbImage>(3,textured_image(width,height));
    auto config = rotation_camera_native_config();
    config.columns = config.rows = 4;
    const auto reserved = detail::native_harris_queries(images[0],config);
    const auto original_only = [&](Point2d p, double radius) {
        return std::ranges::none_of(reserved,[&](const auto &r) {
            return r && std::max(std::abs(r->x-p.x),std::abs(r->y-p.y)) <= radius;
        });
    };
    const auto good = discover_ordered_scene_triplets(images,cameras,config);
    std::size_t confirmed = 0;
    for (const auto &a : good.attempts) {
        if (a.status != "rgb_triangle_confirmed")
            continue;
        ++confirmed;
        require(a.to_previous.match_valid && a.to_next.match_valid && a.cross_check &&
                    a.cross_check->match_valid && a.closure_error_px < 1e-9,
                "Accepted triplet lacks a third independent RGB measurement");
        const auto radius = good.reservation_radius_px;
        require(original_only(a.to_previous.source_point,radius) &&
                    original_only(a.to_previous.matched,radius) && original_only(a.to_next.matched,radius) &&
                    original_only(a.cross_check->matched,radius),
                "A triplet attempted to use a reserved original audit centre");
    }
    const auto collection = assemble_scene_tracks(std::vector<SeriesFrame>(3,{width,height}),good.added);
    require(confirmed > 0 && good.added.size() == 3*confirmed && collection.completed &&
                std::ranges::all_of(collection.tracks,[](const auto &t) { return t.observations.size() == 3; }),
            "Direct discovery failed to construct all three-view tracks without a prior pair");

    cameras[2] = RotationCamera(intrinsics,{-1,0,0,0,1,0,0,0,-1});
    const auto absent = discover_ordered_scene_triplets(images,cameras,config);
    require(absent.attempts.empty() && absent.added.empty(),
            "Antipodal third camera allocated fitting points outside common acquisition");
    cameras[2] = camera;
    std::ranges::fill(images[2].pixels,128);
    const auto contradicted = discover_ordered_scene_triplets(images,cameras,config);
    require(!contradicted.attempts.empty() && contradicted.added.empty(),
            "Projection overlap alone was enough to accept a blank third image");
}
void bundle_jacobian() {
    const auto c = analytic_cameras()[2];
    const RotationCamera camera(c.intrinsics(),c.camera_to_world(),.19);
    const Direction3d centre{.25,-.12,.02}, point{.87,.23,3.6};
    const auto actual = detail::scene_bundle_projection(camera,centre,point);
    require(actual.has_value(),"Jacobian control point is outside acquisition");
    const auto native = camera.original_coordinate({point.x-centre.x,point.y-centre.y,point.z-centre.z});
    require(native && std::hypot(actual->pixel.x-native->x,actual->pixel.y-native->y) < 1e-10,
            "Joint projection disagrees with the camera's owned projection");
    constexpr double h = 1e-6;
    for (std::size_t k = 0; k < 3; ++k) {
        Vector step{};
        step[k] = h;
        const auto plus = detail::scene_bundle_projection(camera,centre,{point.x+step[0],point.y+step[1],point.z+step[2]});
        const auto minus = detail::scene_bundle_projection(camera,centre,{point.x-step[0],point.y-step[1],point.z-step[2]});
        const auto rplus = increment_rotation_camera(camera,{step[0],step[1],step[2]},0);
        const auto rminus = increment_rotation_camera(camera,{-step[0],-step[1],-step[2]},0);
        const auto a = detail::scene_bundle_projection(rplus,centre,point);
        const auto b = detail::scene_bundle_projection(rminus,centre,point);
        require(plus && minus && a && b,"Finite difference left sensor");
        const std::array numeric_point{(plus->pixel.x-minus->pixel.x)/(2*h),(plus->pixel.y-minus->pixel.y)/(2*h)};
        const std::array numeric_rot{(a->pixel.x-b->pixel.x)/(2*h),(a->pixel.y-b->pixel.y)/(2*h)};
        for (std::size_t row = 0; row < 2; ++row)
            require(std::abs(numeric_point[row]-actual->point_jacobian[row][k]) < 1e-6 &&
                        std::abs(numeric_rot[row]-actual->rotation_jacobian[row][k]) < 1e-6,
                    "Joint analytic projection derivative disagrees with numeric differentiation");
    }
}
void joint_bundle() {
    const auto truth = analytic_cameras();
    auto cameras = truth;
    const auto tracks = scene(true);
    ScenePositionSeed seed;
    for (const auto &centre : known_centres)
        seed.centres.push_back({centre[0],centre[1],centre[2]});
    for (std::size_t f = 1; f < cameras.size(); ++f) {
        const auto sign = f%2 ? 1. : -1.;
        cameras[f] = increment_rotation_camera(cameras[f],{sign*.009,sign*.014,-sign*.005},0);
        auto &c = seed.centres[f];
        if (f != 2)
            c.x += .019*sign;
        c.y -= .016*sign;
        c.z += .019*sign;
    }
    for (std::size_t i = 0; i < tracks.size(); ++i) {
        const auto v = point(i);
        seed.points.push_back(Direction3d{v[0]+.024,v[1]-.013,v[2]+.027});
    }
    seed.points.back().reset();
    const auto result = refine_scene_bundle(cameras,tracks,seed);
    require(result.improved && result.active_tracks+1 == tracks.size() &&
                result.active_observations == 5*result.active_tracks && !result.points.back() &&
                result.numerical_rank == result.camera_parameters && result.final_loss < 1e-10,
            "Joint fit did not recover the initialized analytic cohort without dropping observations");
    auto lifted = tracks;
    std::vector<RotationCamera> doubled;
    for (const auto &camera : cameras) {
        auto k = camera.intrinsics();
        k.width *= 2;
        k.height *= 2;
        k.fx *= 2;
        k.fy *= 2;
        k.cx = 2*(k.cx+.5)-.5;
        k.cy = 2*(k.cy+.5)-.5;
        doubled.emplace_back(k,camera.camera_to_world(),camera.division_coefficient());
    }
    for (auto &track : lifted)
        for (auto &o : track.observations) {
            o.pixel = {2*(o.pixel.x+.5)-.5,2*(o.pixel.y+.5)-.5};
            o.pixel_sigma = 2;
        }
    const auto scaled = refine_scene_bundle(doubled,lifted,seed);
    require(scaled.improved && std::abs(scaled.initial_loss-result.initial_loss) < 1e-8 &&
                scaled.final_loss < 1e-10 && scaled.numerical_rank == result.numerical_rank,
            "Native pixel lift changed the uncertainty-normalized joint fitting problem");
    require(result.cameras.front() == cameras.front() && result.centres.front().x == seed.centres.front().x &&
                result.gauge_frame == 2 && result.gauge_axis == 0 &&
                result.centres[2].x == seed.centres[2].x,
            "Joint fit changed the world or scale gauge");
    for (std::size_t f = 0; f < cameras.size(); ++f) {
        require(result.cameras[f].intrinsics() == truth[f].intrinsics() &&
                    std::abs(result.cameras[f].camera_to_world()[2]-truth[f].camera_to_world()[2]) < 1e-7 &&
                    std::hypot(result.centres[f].x-known_centres[f][0],result.centres[f].y-known_centres[f][1],
                               result.centres[f].z-known_centres[f][2]) < 1e-6,
                "Joint fit failed to recover a known camera");
    }
    const Vector p{.31,.27,5.27};
    const auto &left = result.centres[1], &right = result.centres[4];
    RotationTranslationFit final;
    final.available = true;
    final.baseline = {right.x-left.x,right.y-left.y,right.z-left.z};
    const auto heldout = measure_rotation_translation(result.cameras[1],result.cameras[4],final,
        {independent_pixel(p,known_centres[1],angles[1]),independent_pixel(p,known_centres[4],angles[4])});
    require(heldout.translation_correction_px >= 0 && heldout.translation_correction_px < 1e-6,
            "Refined extrinsics did not transfer to an unused two-view measurement");
    auto incomplete = tracks;
    for (auto &t : incomplete)
        t.observations.pop_back();
    const auto rank = refine_scene_bundle(cameras,incomplete,seed);
    require(!rank.improved && rank.status == "refused_unobservable_cameras" &&
                rank.numerical_rank < rank.camera_parameters,
            "Damping concealed an unobserved camera");
    std::cout << "Joint analytic loss " << result.initial_loss << " -> " << result.final_loss
              << ", held-out correction " << heldout.translation_correction_px << " px\n";
}
void bundle_validation() {
    const auto cameras = analytic_cameras();
    auto all = scene(true);
    const auto multiview = all.size();
    constexpr std::size_t two_view = 42;
    for (std::size_t i = 0; i < two_view; ++i) {
        const Vector p{.34*double(i%7)-.94,.25*double(i/7)-.56,4.0+.63*(i%5)};
        const auto a = i%3, b = a+2;
        SceneTrack t;
        t.observations = {{a,independent_pixel(p,known_centres[a],angles[a])},
                          {b,independent_pixel(p,known_centres[b],angles[b])}};
        all.push_back(std::move(t));
    }
    const auto result = validate_scene_bundle_with_two_view_holdout(cameras,all);
    require(result.folds.size() == 3 && result.observations.size() == two_view,
            "Crossfit did not preserve every complete two-view track");
    std::vector<std::size_t> withheld(result.folds.size());
    for (std::size_t i = 0; i < result.observations.size(); ++i) {
        const auto &observation = result.observations[i];
        require(observation.track == i+multiview && observation.fold < result.folds.size() &&
                    observation.joint.translation_correction_px >= 0 &&
                    observation.joint.translation_correction_px < 1e-6,
                "An unseen analytic camera observation was not recovered once");
        ++withheld[observation.fold];
        for (std::size_t f = 0; f < result.folds.size(); ++f)
            require(std::ranges::binary_search(result.folds[f].fitting_track_ids,observation.track) ==
                        (f != observation.fold), "A held-out track leaked into its position or bundle fitting set");
    }
    for (std::size_t f = 0; f < withheld.size(); ++f)
        require(withheld[f] > 0 && result.folds[f].heldout_two_view == withheld[f] &&
                    result.folds[f].fitting_multiview == multiview,
                "The spatial folds do not cover the analytical holdout");
}
void anchored_scale() {
    auto cameras = analytic_cameras();
    auto tracks = scene(true);
    ScenePositionSeed seed;
    for (const auto &c : known_centres)
        seed.centres.push_back({c[0],c[1],c[2]});
    for (std::size_t frame = 1; frame < cameras.size(); ++frame)
        cameras[frame] = increment_rotation_camera(cameras[frame],{.007,-.005,.003},0);
    // Two independent landmark populations meet only in frame zero.
    // Their relative translation scale is not observed by the RGB bearings.
    for (std::size_t i = 0; i < tracks.size(); ++i) {
        std::erase_if(tracks[i].observations,[i](const auto &o) {
            return o.frame != 0 && ((o.frame <= 2) != (i%2 == 0));
        });
        const auto v = point(i);
        seed.points.push_back(Direction3d{v[0]+.01,v[1]-.01,v[2]+.06});
    }
    const auto free_fit = refine_scene_bundle(cameras,tracks,seed);
    require(!free_fit.improved && free_fit.numerical_rank+1 == free_fit.camera_parameters,
            "An independent relative scale was falsely declared observable");
    SceneBundleConfig config;
    config.anchor_one_unobservable_centre = true;
    const auto fixed = refine_scene_bundle(cameras,tracks,seed,0,config);
    require(fixed.improved && fixed.initial_unconstrained_rank == free_fit.numerical_rank &&
                fixed.unconstrained_parameters == free_fit.camera_parameters &&
                fixed.numerical_rank == fixed.camera_parameters && fixed.anchored_centre_frame &&
                *fixed.anchored_centre_frame >= 3 && fixed.anchored_centre_axis && fixed.final_loss < 1e-10,
            "One prior centre coordinate did not restore the conditional camera fit");
    const auto held = *fixed.anchored_centre_frame, axis = *fixed.anchored_centre_axis;
    const auto old = seed.centres[held], fit = fixed.centres[held];
    const std::array a{old.x,old.y,old.z}, b{fit.x,fit.y,fit.z};
    require(a[axis] == b[axis],"The rank anchor moved during optimization");

    for (auto &track : tracks)
        std::erase_if(track.observations,[](auto o) { return o.frame == 4; });
    const auto missing = refine_scene_bundle(cameras,tracks,seed,0,config);
    require(!missing.improved && !missing.anchored_centre_frame,
            "The single-coordinate anchor hid an unobserved camera");
}
} // namespace

int main(int argc, char **argv) try {
    require(argc == 2,"Supply scene-track test case");
    const std::string_view name(argv[1]);
    if (name == "assembly")
        assembly();
    else if (name == "position")
        position();
    else if (name == "rank")
        rank();
    else if (name == "extension")
        extension();
    else if (name == "direct_triplets")
        direct_triplets();
    else if (name == "bundle_jacobian")
        bundle_jacobian();
    else if (name == "joint_bundle")
        joint_bundle();
    else if (name == "bundle_validation")
        bundle_validation();
    else if (name == "anchored_scale")
        anchored_scale();
    else
        throw std::invalid_argument("Unknown scene-track test");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
