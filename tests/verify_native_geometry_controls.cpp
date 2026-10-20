#include "evidence_space.hpp"
#include "panorama/codecs.hpp"
#include "panorama/native_image_geometry_io.hpp"
#include "panorama/native_refinement_guard.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace panorama;
namespace fs = std::filesystem;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
template <class F> void rejects(F fn) {
    bool bad = false;
    try {
        fn();
    } catch (const std::exception &) {
        bad = true;
    }
    require(bad, "Native geometry contract accepted mismatched evidence");
}
RgbImage cropped(const RgbImage &im, std::size_t x, std::size_t y, std::size_t w, std::size_t h) {
    require(x + w <= im.width && y + h <= im.height, "Native geometry control crop is outside photo");
    RgbImage out{w, h, std::vector<std::uint8_t>(3 * w * h)};
    for (std::size_t yy = 0; yy < h; ++yy)
        for (std::size_t xx = 0; xx < w; ++xx)
            for (std::size_t c = 0; c < 3; ++c)
                out.pixels[3 * (yy * w + xx) + c] = im.pixels[3 * ((y + yy) * im.width + x + xx) + c];
    return out;
}
struct Gray {
    std::size_t width, height;
    std::vector<long double> values;
    explicit Gray(const RgbImage &im) : width(im.width), height(im.height), values(width * height) {
        long double table[256];
        for (std::size_t i = 0; i < 256; ++i) {
            const auto x = i / 255.L;
            table[i] = x <= .04045L ? x / 12.92L : std::pow((x + .055L) / 1.055L, 2.4L);
        }
        for (std::size_t p = 0; p < values.size(); ++p)
            values[p] = .2126L * table[im.pixels[3 * p]] + .7152L * table[im.pixels[3 * p + 1]] +
                        .0722L * table[im.pixels[3 * p + 2]];
    }
    long double at(long double x, long double y) const {
        require(x >= 0 && y >= 0 && x <= width - 1 && y <= height - 1,
                "Native reference sampled outside original photo");
        const auto ix = std::size_t(x), iy = std::size_t(y), jx = std::min(ix + 1, width - 1),
                   jy = std::min(iy + 1, height - 1);
        const auto u = x - ix, v = y - iy;
        return (1 - u) * (1 - v) * values[iy * width + ix] + u * (1 - v) * values[iy * width + jx] +
               (1 - u) * v * values[jy * width + ix] + u * v * values[jy * width + jx];
    }
};
double normalized_distance(const Gray &a, const Gray &b, Point2d centre, long double tx, long double ty,
                           std::size_t radius, double minimum_stddev) {
    std::vector<long double> first, second;
    long double ma = 0, mb = 0;
    for (int y = -int(radius); y <= int(radius); ++y)
        for (int x = -int(radius); x <= int(radius); ++x) {
            first.push_back(a.at(centre.x + x, centre.y + y));
            second.push_back(b.at(centre.x + x + tx, centre.y + y + ty));
            ma += first.back();
            mb += second.back();
        }
    ma /= first.size();
    mb /= second.size();
    long double aa = 0, bb = 0;
    for (std::size_t i = 0; i < first.size(); ++i) {
        aa += (first[i] - ma) * (first[i] - ma);
        bb += (second[i] - mb) * (second[i] - mb);
    }
    if (aa < minimum_stddev * minimum_stddev * first.size() ||
        bb < minimum_stddev * minimum_stddev * first.size())
        return -1;
    long double error = 0;
    for (std::size_t i = 0; i < first.size(); ++i) {
        const auto d = (first[i] - ma) / std::sqrt(aa) - (second[i] - mb) / std::sqrt(bb);
        error += d * d;
    }
    return double(std::sqrt(error));
}
void check(const fs::path &file, const fs::path &root) {
    const auto checksum = verification::file_sha256(file);
    const auto photo = read_rgb8(file, 1'000'000);
    require(photo.width > 100 && photo.height > 100, "Native geometry control photo too small");
    constexpr std::size_t dx = 48, dy = 32;
    const auto w = photo.width - dx, h = photo.height - dy;
    const std::vector<RgbImage> images{cropped(photo, 0, 0, w, h), cropped(photo, dx, dy, w, h)};
    const Gray reference_a(images[0]), reference_b(images[1]);
    std::vector<Homography> poses(2, identity_homography);
    poses[1][2] = dx;
    poses[1][5] = dy;
    const std::vector<NativeGeometryPair> pairs{{0, 1, true}};
    NativeImageGeometryConfig config;
    const auto good = audit_native_image_geometry(images, poses, pairs, config);
    auto wrong_poses = poses;
    wrong_poses[1][2] -= 3.25;
    const auto bad = audit_native_image_geometry(images, wrong_poses, pairs, config);
    require(good.image_alignment_supported && good.pairs[0].matched >= 32 && good.pairs[0].p95_drift <= .125,
            "Known exact real-photo crop geometry did not pass native audit");
    require(!bad.image_alignment_supported && bad.pairs[0].matched >= 32 && bad.pairs[0].p95_drift >= 3.125 &&
                bad.pairs[0].p95_drift <= 3.375 && bad.pairs[0].drift_exceeded > 0,
            "Known 3.25-pixel native error was not measured and refused on a real photo");
    require(good.observations.size() == 2 * config.columns * config.rows &&
                bad.observations.size() == good.observations.size(),
            "Native image audit dropped fixed grid attempts");
    double maximum_distance_error = 0, maximum_position_error = 0;
    std::size_t distances = 0, positions = 0;
    for (const auto *result : {&good, &bad})
        for (const auto &o : result->observations) {
            const auto extra = result == &bad ? 3.25 : 0.;
            const long double tx = o.reverse ? double(dx) - extra : -double(dx) + extra,
                              ty = o.reverse ? double(dy) : -double(dy);
            if (o.eligible) {
                const auto distance =
                    o.reverse ? normalized_distance(reference_b, reference_a, o.source_point, tx, ty,
                                                    config.patch_radius, config.minimum_stddev)
                              : normalized_distance(reference_a, reference_b, o.source_point, tx, ty,
                                                    config.patch_radius, config.minimum_stddev);
                if (distance >= 0 && o.predicted_distance >= 0) {
                    const auto error = std::abs(distance - o.predicted_distance);
                    maximum_distance_error = std::max(maximum_distance_error, error);
                    require(error < 2e-5,
                            "Native patch distance disagrees with independent long-double RGB oracle");
                    ++distances;
                }
            }
            if (o.match_valid) {
                const Point2d expected{o.source_point.x + (o.reverse ? double(dx) : -double(dx)),
                                       o.source_point.y + (o.reverse ? double(dy) : -double(dy))};
                const auto error = std::hypot(o.matched.x - expected.x, o.matched.y - expected.y);
                maximum_position_error = std::max(maximum_position_error, error);
                if (error >= 1e-8)
                    std::cerr << file.filename() << " control " << (result == &bad ? "wrong" : "correct")
                              << " direction " << o.reverse << " cell " << o.cell << " source "
                              << o.source_point.x << ',' << o.source_point.y << " expected " << expected.x
                              << ',' << expected.y << " measured " << o.matched.x << ',' << o.matched.y
                              << " error " << error << " cost " << o.best_distance << " roundtrip "
                              << o.roundtrip << '\n';
                require(error < 1e-8,
                        "Native local correspondence did not recover known exact original-pixel location");
                require(o.roundtrip < 1e-8,
                        "Native real-photo roundtrip did not return to frozen source point");
                ++positions;
            }
        }
    require(distances >= 64 && positions >= 64, "Native original-photo oracle coverage was insufficient");
    const auto repaired = assess_native_refinement(bad, good), worsened = assess_native_refinement(good, bad);
    require(repaired.material_gain && repaired.points.size() == bad.pairs[0].matched &&
                !worsened.nonregressing && worsened.regressed_pairs > 0,
            "Native frozen-target guard failed cropped-photo regression control");
    // A correct pose can move an OLD search envelope beyond a cropped source.
    // Keep that refusal; the separate full-frame control has >12.25px margins.
    require(repaired.nonregressing ==
                (!repaired.missing_eligible && !repaired.missing_matches && !repaired.regressed_pairs),
            "Native guard hid cropped-photo overlap/match loss");
    const std::vector<RgbImage> identical_photos{photo, photo};
    const std::vector<Homography> exact_poses(2, identity_homography);
    auto wrong_full = exact_poses;
    wrong_full[1][2] = -3.25;
    const auto full_good = audit_native_image_geometry(identical_photos, exact_poses, pairs, config),
               full_bad = audit_native_image_geometry(identical_photos, wrong_full, pairs, config);
    const auto full_repair = assess_native_refinement(full_bad, full_good);
    require(full_repair.nonregressing && full_repair.material_gain &&
                full_repair.points.size() == full_bad.pairs[0].matched,
            "Native frozen-target guard failed full-frame real-photo known repair");
    write_native_image_geometry(root / "frozen-guard-correct", identical_photos, exact_poses, full_good,
                                config);
    write_native_image_geometry(root / "frozen-guard-wrong-3.25px", identical_photos, wrong_full, full_bad,
                                config);
    write_native_image_geometry(root / "correct", images, poses, good, config);
    write_native_image_geometry(root / "wrong-3.25px", images, wrong_poses, bad, config);
    auto wrong_config = config;
    wrong_config.maximum_p95_drift = 1.5;
    rejects([&] { write_native_image_geometry(root / "invalid-config", images, poses, good, wrong_config); });
    rejects([&] {
        write_native_image_geometry(root / "invalid-pose-binding", images, wrong_poses, good, config);
    });
    require(!fs::exists(root / "invalid-config") && !fs::exists(root / "invalid-pose-binding"),
            "Invalid native export created a misleading artifact");
    write_rgb_png(root / "crop-A.png", images[0]);
    write_rgb_png(root / "crop-B.png", images[1]);
    require(verification::file_sha256(file) == checksum,
            "Native geometry controls modified original real photo");
    std::ofstream json(root / "verification.json");
    json << std::setprecision(17)
         << "{\"real_photo_control\":true,\"derived_crops_of_one_photo\":true,\"independent_captures\":false,"
            "\"automatic_alignment_test\":false,\"known_crop_dx\":48,\"known_crop_dy\":32,\"known_pose_"
            "error\":3.25,\"correct_supported\":true,\"wrong_supported\":false,\"correct_p95\":"
         << good.pairs[0].p95_drift << ",\"wrong_p95\":" << bad.pairs[0].p95_drift
         << ",\"independent_distances_checked\":" << distances
         << ",\"independent_positions_checked\":" << positions
         << ",\"maximum_distance_error\":" << maximum_distance_error
         << ",\"maximum_position_error\":" << maximum_position_error
         << ",\"oracle_significand_bits\":" << std::numeric_limits<long double>::digits
         << ",\"native_frozen_update_guard_checked\":true"
         << ",\"crop_repair_lost_eligible\":" << repaired.missing_eligible
         << ",\"crop_repair_lost_matches\":" << repaired.missing_matches
         << ",\"full_frame_guard_positive_control\":true,\"full_frame_duplicated_single_photo\":true"
         << ",\"full_frame_frozen_targets\":" << full_repair.points.size()
         << ",\"all_grid_attempts_retained\":true,\"pose_and_config_binding_checked\":true,\"native_geometry_"
            "certified\":false}\n";
    json.flush();
    require(bool(json), "Cannot save native geometry photo-control oracle");
    std::cout << file.filename() << " correct " << good.pairs[0].matched << '/' << good.pairs[0].eligible
              << " p95 " << good.pairs[0].p95_drift << " / wrong p95 " << bad.pairs[0].p95_drift
              << " / independent distances " << distances << " max error " << maximum_distance_error
              << std::endl;
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 3, "Usage: panorama_verify_native_geometry_controls REAL_PHOTO_DIR EVIDENCE_PARENT");
        const auto root =
            fs::absolute(argv[2]) /
            ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        verification::require_evidence_space(root, 256ULL * 1024 * 1024);
        require(!fs::exists(root), "Native geometry control output already exists");
        for (const auto *name : {"coffee", "camera", "astronaut"})
            check(fs::path(argv[1]) / (std::string(name) + ".png"), root / name);
        std::cout << "evidence " << root << std::endl;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
