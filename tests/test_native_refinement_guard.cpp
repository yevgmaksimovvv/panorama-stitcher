#include "panorama/native_refinement_guard.hpp"
#include "native_guard_diagnostics.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
namespace {
using namespace panorama;
void require(bool v, const char *m) {
    if (!v)
        throw std::runtime_error(m);
}
template <class F> void rejects(F fn) {
    bool bad = false;
    try {
        fn();
    } catch (const std::invalid_argument &) {
        bad = true;
    }
    require(bad, "Native update accepted incompatible audits");
}
struct Fixture {
    std::vector<RgbImage> images;
    std::vector<Homography> poses{identity_homography, identity_homography};
    std::vector<NativeGeometryPair> pairs{{0, 1, true}};
    NativeImageGeometryConfig config;
    Fixture() {
        RgbImage a{192, 160, std::vector<std::uint8_t>(192 * 160 * 3)};
        for (std::size_t y = 0; y < a.height; ++y)
            for (std::size_t x = 0; x < a.width; ++x) {
                const auto v = .45 + .12 * std::sin(.23 * x + .05 * y) + .10 * std::cos(.15 * y - .07 * x) +
                               .08 * std::sin(.11 * x + .31 * y) + .06 * std::cos(.53 * x - .17 * y);
                for (std::size_t c = 0; c < 3; ++c)
                    a.pixels[3 * (y * a.width + x) + c] = std::uint8_t(std::lround(255 * linear_to_srgb(v)));
            }
        images = {a, a};
        config.columns = 8;
        config.rows = 6;
    }
    NativeImageGeometryAudit run(double bias) {
        poses[1][2] = -bias;
        return audit_native_image_geometry(images, poses, pairs, config);
    }
};
void tests() {
    Fixture f;
    const auto bad = f.run(3.25), good = f.run(0);
    const auto fixed = assess_native_refinement(bad, good), broken = assess_native_refinement(good, bad),
               same = assess_native_refinement(good, good);
    require(fixed.nonregressing && fixed.material_gain && fixed.points.size() == bad.pairs[0].matched &&
                fixed.pairs[0].p95_before > 3 && fixed.pairs[0].p95_after < 1e-8,
            "Native update did not recover known original-pixel error on frozen targets");
    require(!broken.nonregressing && broken.regressed_pairs && same.nonregressing && !same.material_gain,
            "Native guard accepted harmful/no-gain geometry");
    using verification::native_guard::inspect;
    // Keep the search evidence identical to isolate measured regression from loss of support.
    auto displaced = good;
    displaced.original_poses = bad.original_poses;
    const auto worse = inspect(good, displaced, assess_native_refinement(good, displaced));
    require(worse.first_failure == "regression:0" && worse.pairs[0].median_regressed &&
                worse.pairs[0].tail_regressed && !worse.pairs[0].lost_projections,
            "Measured regression was not isolated from lack of gain");
    require(inspect(good, good, same).first_failure == "no_material_gain" &&
                inspect(bad, good, fixed).first_failure.empty(),
            "Native guard report confused an unchanged model with a correction");
    auto tampered = good;
    tampered.pairs[0].matched = 0;
    tampered.pairs[0].p95_drift = 1e9;
    tampered.image_alignment_supported = false;
    const auto uncached = assess_native_refinement(bad, tampered);
    require(uncached.nonregressing == fixed.nonregressing && uncached.points.size() == fixed.points.size(),
            "Native incremental guard trusted cached aggregate statistics");
    tampered = good;
    tampered.observations[0].source_point.x += .1;
    rejects([&] { (void)assess_native_refinement(bad, tampered); });
    tampered = good;
    tampered.original_fingerprints[0] ^= 1;
    rejects([&] { (void)assess_native_refinement(bad, tampered); });
    tampered = good;
    tampered.configuration.maximum_p95_drift = 3;
    rejects([&] { (void)assess_native_refinement(bad, tampered); });
    tampered = good;
    tampered.configuration.channel = 0;
    rejects([&] { (void)assess_native_refinement(bad, tampered); });
    tampered = good;
    tampered.configuration.maximum_inverse_iterations = 1;
    rejects([&] { (void)assess_native_refinement(bad, tampered); });
    tampered = good;
    tampered.observations.pop_back();
    rejects([&] { (void)assess_native_refinement(bad, tampered); });
    tampered = good;
    tampered.pairs[0].required = false;
    rejects([&] { (void)assess_native_refinement(bad, tampered); });
    tampered = good;
    tampered.observations[0].match_valid = false;
    require(!assess_native_refinement(bad, tampered).nonregressing,
            "Native update lost old measured target and still passed");
    const auto failed = inspect(bad, tampered, assess_native_refinement(bad, tampered));
    require(failed.first_failure == "missing_matches:0" && failed.first_frozen_failure.empty(),
            "Failed remeasurement was reported as displacement");
    tampered = good;
    tampered.observations[0].eligible = false;
    require(!assess_native_refinement(bad, tampered).nonregressing,
            "Native update escaped frozen overlap and still passed");
    require(assess_native_refinement(bad, tampered).frozen_targets_nonregressing,
            "Lost after-matchability erased baseline targets from the geometry-only guard");
    require(inspect(bad, tampered, assess_native_refinement(bad, tampered)).first_failure == "missing_eligible:0",
            "A lost observation was reported as a failed match");
    std::vector<ForwardSourceMesh> tiny_warp;
    for (unsigned frame = 0; frame < 2; ++frame) {
        std::vector<Point2d> vertices;
        for (unsigned y = 0; y < 29; ++y)
            for (unsigned x = 0; x < 33; ++x)
                vertices.push_back({-.5 + 6. * x + (frame == 1 && x == 4 && y == 4 ? 4. : 0.),
                                    -.5 + 160. * y / 28});
        tiny_warp.emplace_back(192, 160, 33, 29, vertices);
        require(tiny_warp.back().certificate().injective, "Small frozen-point test warp is not injective");
    }
    auto single_bad = good;
    single_bad.source_meshes = tiny_warp;
    const auto protected_tail = assess_native_refinement(good, single_bad);
    require(protected_tail.regressed_pairs == 0 && protected_tail.newly_exceeded_frozen_points > 0 &&
                !protected_tail.frozen_targets_nonregressing && !protected_tail.nonregressing,
            "A small critical frozen-point regression hid below pair medians/95th percentiles");
    require(inspect(good, single_bad, protected_tail).first_failure == "frozen_point_exceeded:0",
            "A critical frozen point was not identified in the diagnostic");
    auto shifted = good;
    const Homography gauge{1, 0, 17, 0, 1, -9, 0, 0, 1};
    for (auto &h : shifted.original_poses)
        h = *multiply_homographies(gauge, h);
    const auto rebased = assess_native_refinement(good, shifted);
    require(rebased.nonregressing && !rebased.material_gain,
            "Native frozen guard depends on reference coordinate gauge");
    LocalDeformation field;
    field.radius = .4;
    field.centres = {{.5, .5}};
    field.coefficients = {{.015, .006}};
    require(certify_local_deformation(field), "Native guard test field is not certified");
    const std::array<std::optional<LocalDeformation>, 2> fields{field, std::nullopt};
    const auto nonlinear =
        audit_native_image_geometry(f.images, good.original_poses, f.pairs, f.config, {}, fields);
    const auto harmed = assess_native_refinement(good, nonlinear),
               repaired = assess_native_refinement(nonlinear, good);
    require(!harmed.nonregressing && harmed.regressed_pairs && repaired.material_gain &&
                repaired.nonregressing,
            "Frozen native guard silently ignored the nonlinear part of the candidate geometry");
    tampered = nonlinear;
    tampered.original_sizes[0][0] += 1;
    rejects([&] { (void)assess_native_refinement(good, tampered); });
    tampered = nonlinear;
    tampered.source_deformations.pop_back();
    rejects([&] { (void)assess_native_refinement(good, tampered); });
    tampered = good;
    tampered.original_poses[1] = {};
    require(!assess_native_refinement(good, tampered).nonregressing,
            "Native guard treated an undefined frozen projection as zero error");
    const auto lost = inspect(good, tampered, assess_native_refinement(good, tampered));
    require(lost.first_failure == "lost_projection:0" && !lost.pairs[0].median_gain && !lost.pairs[0].tail_gain,
            "Missing projection was labelled as a measured gain");
    std::vector<ForwardSourceMesh> meshes;
    for(unsigned frame=0;frame<2;++frame) {
        std::vector<Point2d> nodes;
        for(unsigned y=0;y<3;++y)for(unsigned x=0;x<3;++x)nodes.push_back({-.5+96*x+(frame?3.25:0),-.5+80*y});
        meshes.emplace_back(192,160,3,3,nodes);
    }
    const auto mesh_bad=audit_native_image_geometry(f.images,good.original_poses,f.pairs,f.config,{},{},meshes);
    const auto mesh_harmed=assess_native_refinement(good,mesh_bad),mesh_fixed=assess_native_refinement(mesh_bad,good);
    require(!mesh_harmed.nonregressing && mesh_harmed.regressed_pairs && mesh_fixed.nonregressing && mesh_fixed.material_gain,
            "Frozen native guard ignored source mesh coordinates when base H stayed unchanged");
    auto malformed=mesh_bad;malformed.source_meshes.pop_back();
    rejects([&]{(void)assess_native_refinement(good,malformed);});
    auto common=f.config;common.sampling=NativePatchSampling::common_footprint;
    const auto common_base=audit_native_image_geometry(f.images,good.original_poses,f.pairs,common);
    auto shifted_poses=good.original_poses;shifted_poses[1][2]=3.25;
    const auto common_bad=audit_native_image_geometry(f.images,shifted_poses,f.pairs,common,{}, {},{},good.original_poses);
    require(common_base.image_alignment_supported && !common_bad.image_alignment_supported &&
            !assess_native_refinement(common_base,common_bad).nonregressing,
            "Common-band filtering accepted a known wrong native displacement");
    const auto unfrozen=audit_native_image_geometry(f.images,shifted_poses,f.pairs,common);
    rejects([&]{(void)assess_native_refinement(common_base,unfrozen);});
    auto gaussian = common; gaussian.descriptor = NativePatchDescriptor::gaussian_grid;
    const auto gaussian_base = audit_native_image_geometry(f.images, good.original_poses, f.pairs, gaussian);
    const auto gaussian_bad = audit_native_image_geometry(f.images, shifted_poses, f.pairs, gaussian, {}, {}, {}, good.original_poses);
    require(gaussian_base.image_alignment_supported && !gaussian_bad.image_alignment_supported &&
                !assess_native_refinement(gaussian_base, gaussian_bad).nonregressing,
            "Gaussian descriptor accepted known native drift or escaped its frozen guard");
    rejects([&] { (void)assess_native_refinement(common_base, gaussian_base); });
    auto harris = gaussian; harris.query_placement = NativeQueryPlacement::source_harris;
    const auto harris_base = audit_native_image_geometry(f.images, good.original_poses, f.pairs, harris);
    const auto harris_bad = audit_native_image_geometry(f.images, shifted_poses, f.pairs, harris, {}, {}, {}, good.original_poses);
    require(harris_base.pairs[0].matched > 0 && harris_bad.pairs[0].p95_drift > 3 &&
                !assess_native_refinement(harris_base, harris_bad).nonregressing,
            "Source-Harris query placement escaped its frozen refinement guard");
    rejects([&] { (void)assess_native_refinement(gaussian_base, harris_base); });
    for (auto &image : f.images)
        std::fill(image.pixels.begin(), image.pixels.end(), 128);
    const auto unknown = f.run(0);
    const auto no_evidence = assess_native_refinement(unknown, unknown);
    require(!no_evidence.nonregressing && !no_evidence.material_gain && no_evidence.points.empty(),
            "Native guard treated missing image evidence as a safe geometry improvement");
    require(inspect(unknown, unknown, no_evidence).first_failure == "no_observation",
            "An unobserved model was reported as no gain");
    std::cout << "native refinement frozen-target guard controls passed\n";
}
} // namespace
int main() {
    try {
        tests();
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
