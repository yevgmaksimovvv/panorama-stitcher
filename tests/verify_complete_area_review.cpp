#include "colour_render_contract.hpp"
#include "image_feature_fixture.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/series_area_borders.hpp"
#include "projective_review_fixture.hpp"
#include "reference_complete_area.hpp"
#include <bit>
#include <iomanip>
#include <iostream>
using namespace panorama;
using namespace verification::native_io;
namespace {
std::uint8_t encode(double v) {
    return std::uint8_t(std::lround(255 * linear_to_srgb(std::clamp(v, 0., 1.))));
}
void compare_review(const SeriesAreaBorderReview &r, const fs::path &reference, const fs::path &output) {
    std::ifstream vf(reference / "independent-verification.json");
    const std::string text((std::istreambuf_iterator<char>(vf)), {});
    require(
        verification::json_root_flag(text, "own_cpp_original_pixel_partition_and_halfplane_hull_reference"),
        "Comparison requires an independently verified complete-area reference");
    if (r.source_kind == SeriesAreaSourceKind::native_mesh) {
        const auto stored = verification::source_mesh_fixture(reference / "source-mesh");
        require(stored.size() == r.source_meshes.size(), "Complete-area comparison source slots differ");
        for (std::size_t f = 0; f < stored.size(); ++f)
            require(same_source_mesh(stored[f], r.source_meshes[f]),
                    "Complete-area comparison source maps differ");
    } else {
        require(!fs::exists(reference / "source-mesh"),
                "Projective reference must not contain a bilinear source proxy");
        const auto stored = csv(reference / "source-poses.csv", 10);
        require(stored.size() == r.source_homographies.size(), "Projective comparison slots differ");
        for (std::size_t f = 0; f < stored.size(); ++f)
            for (unsigned c = 0; c < 9; ++c)
                require(number(stored[f][c + 1]) == r.source_homographies[f][c],
                        "Projective comparison actual H differs");
    }
    const auto colours = csv(reference / "colour-maps.csv", 8);
    require(colours.size() == r.frames, "Complete-area comparison colour slots differ");
    for (std::size_t f = 0; f < r.frames; ++f) {
        require(colours[f][1] == std::to_string(r.original_fingerprints[f]),
                "Comparison original RGB identity differs");
        for (unsigned c = 0; c < 3; ++c)
            require(number(colours[f][2 + c]) == r.colour_maps[f].gain[c] &&
                        number(colours[f][5 + c]) == r.colour_maps[f].bias[c],
                    "Comparison calibrated colour map differs");
    }
    const auto rgb = pfm(reference / "review-linear.pfm", r.width, r.height);
    const auto risk = read_rgb8(reference / "risk-bits.png");
    require(risk.width == r.width && risk.height == r.height, "Comparison risk shape differs");
    std::ifstream af(reference / "acquired-coverage.pfm", std::ios::binary);
    std::string magic;
    std::size_t width = 0, height = 0;
    double scale = 0;
    af >> magic >> width >> height >> scale;
    af.get();
    require(af && magic == "Pf" && width == r.width && height == r.height &&
                scale == (std::endian::native == std::endian::little ? -1. : 1.),
            "Comparison alpha PFM format differs");
    std::vector<float> alpha(width * height);
    for (std::size_t y = height; y-- > 0;)
        af.read(reinterpret_cast<char *>(alpha.data() + y * width), std::streamsize(width * sizeof(float)));
    require(bool(af), "Incomplete comparison alpha PFM");
    double rgb_error = 0, alpha_error = 0;
    std::size_t differing_rgb = 0, differing_alpha = 0;
    for (std::size_t p = 0; p < width * height; ++p) {
        require(std::isfinite(alpha[p]), "Nonfinite reference alpha");
        alpha_error = std::max(alpha_error, std::abs(double(alpha[p]) - r.acquired_coverage.coverage[p]));
        differing_alpha += alpha[p] != float(r.acquired_coverage.coverage[p]);
        for (unsigned c = 0; c < 3; ++c) {
            rgb_error = std::max(rgb_error, std::abs(double(rgb[p][c]) - r.reconstruction.rgb[p][c]));
            differing_rgb += rgb[p][c] != r.reconstruction.rgb[p][c];
            require(risk.pixels[3 * p + c] == r.risk[p],
                    "Build configurations disagree on observed/unproved risk");
        }
    }
    require(rgb_error < 2e-6 && alpha_error < 2 * std::numeric_limits<float>::epsilon(),
            "Build configurations disagree on complete acquired RGBA");
    fs::create_directories(output);
    std::ofstream out(output / "compare-verification.json");
    out << std::setprecision(17) << "{\"all_rgba_pixels_checked\":" << width * height
        << ",\"rgb_channels_checked\":" << 3 * width * height << ",\"maximum_rgb_error\":" << rgb_error
        << ",\"maximum_alpha_to_reference_float_error\":" << alpha_error
        << ",\"different_rgb_float_channels\":" << differing_rgb
        << ",\"different_alpha_float_pixels\":" << differing_alpha
        << ",\"risk_map_identical\":true,\"runtime_transitions_supported\":"
        << (r.transitions_supported ? "true" : "false") << ",\"native_unknown_edges\":" << r.unknown
        << ",\"unproved_edges\":" << r.unproved_transitions
        << ",\"publication_permitted\":false,\"quality_thresholds_changed\":false}\n";
    finish(out);
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 5 || (argc == 7 && std::string_view(argv[5]) == "--compare-review"),
                "Usage: panorama_verify_complete_area_review FEATURES SAVED_POINT_RENDER COLOUR_CONTRACT "
                "NEW_OUTPUT [--compare-review INDEPENDENTLY_VERIFIED_REVIEW]; or "
                "--captured-projective IMAGE_ONLY_WORKING_GRAPH FEATURES NEW_OUTPUT "
                "[--compare-review INDEPENDENTLY_VERIFIED_REVIEW]");
        const bool captured = std::string_view(argv[1]) == "--captured-projective";
        const auto features = fs::canonical(captured ? argv[3] : argv[1]), render = fs::canonical(argv[2]),
                   root = fs::weakly_canonical(argv[4]);
        require(!fs::exists(root), "Complete area review output must be new");
        const auto data = verification::image_feature_fixture(features);
        SeriesPhotometry photo;
        SeriesComposition base;
        if (captured) {
            auto fixture = verification::projective_review_fixture(
                data, render, features,
                argc == 7 ? std::optional<fs::path>{}
                          : root.parent_path() / (root.filename().string() + "-point-baseline"));
            base = std::move(fixture.baseline);
            photo = std::move(fixture.photometry);
        } else {
            const auto contract = fs::canonical(argv[3]);
            const bool has_mesh = fs::exists(render / "composition/source-mesh");
            const auto meshes = has_mesh
                                    ? verification::source_mesh_fixture(render / "composition/source-mesh")
                                    : std::vector<ForwardSourceMesh>{};
            std::vector<Homography> poses;
            if (fs::exists(render / "composition/source-poses.csv")) {
                const auto rows = csv(render / "composition/source-poses.csv", 10);
                require(rows.size() == data.images.size(), "Saved point global pose slots differ");
                for (std::size_t f = 0; f < rows.size(); ++f) {
                    require(index(rows[f][0]) == f, "Saved point global pose order differs");
                    Homography h{};
                    for (unsigned c = 0; c < 9; ++c)
                        h[c] = number(rows[f][c + 1]);
                    poses.push_back(h);
                }
                base.source_poses = poses;
            } else {
                require(has_mesh, "Projective point baseline lost its owned exact global poses");
                for (const auto &f : data.frames)
                    poses.push_back(f.pose);
            }
            photo = verification::colour_contract::read(contract, csv(features / "training-inputs.csv", 3),
                                                        data.images, poses, {}, meshes)
                        .photo;
            const auto chart = csv(render / "canvas.csv", 4);
            require(chart.size() == 1, "Missing source-bound chart");
            base.completed = true;
            base.native_geometry_review = true;
            base.origin_x = std::llround(number(chart[0][0]));
            base.origin_y = std::llround(number(chart[0][1]));
            base.panorama = read_rgb8(render / "composition/refused-candidate.png");
            require(base.panorama.width == index(chart[0][2]) && base.panorama.height == index(chart[0][3]),
                    "Saved point chart dimensions differ");
            base.source_meshes = meshes;
            const auto w = base.panorama.width, h = base.panorama.height;
            const auto slots = read_rgb8(render / "composition/source-slots.png");
            require(slots.width == w && slots.height == h, "Saved source slots differ");
            base.source_index.resize(w * h, 255);
            for (std::size_t p = 0; p < w * h; ++p) {
                const auto f = slots.pixels[3 * p];
                require(f <= data.images.size() && slots.pixels[3 * p + 1] == f &&
                            slots.pixels[3 * p + 2] == f,
                        "Invalid source slot channels");
                if (f)
                    base.source_index[p] = std::uint8_t(f - 1);
            }
            base.linear_rgb = pfm(render / "composition/refused-linear.pfm", w, h);
            require(csv(render / "composition/blend-weights.csv", 3).empty(),
                    "Complete area verifier requires a no-feather baseline");
            if (fs::exists(render / "composition/convex-handoffs.csv"))
                for (const auto &r :
                     csv(render / "composition/convex-handoffs.csv", data.images.size() + 4)) {
                    SeriesBlendPixel b;
                    b.pixel = index(r[0]);
                    for (std::size_t f = 0; f < data.images.size(); ++f)
                        b.weights[f] = float(number(r[f + 1]));
                    base.convex_handoffs.push_back(b);
                }
        }
        const auto w = base.panorama.width, h = base.panorama.height;
        const auto result = review_series_area_borders(
            data.images, base, photo, .06, 32'000'000, [](auto stage, auto done, auto total) {
                std::cout << stage << ' ' << done << '/' << total << std::endl;
            });
        if (argc == 7) {
            require(result.completed && result.review_available,
                    "Comparison runtime did not produce acquired-area data");
            compare_review(result, fs::canonical(argv[6]), root);
            return 0;
        }
        write_series_area_border_review(root, result);
        if (result.completed && result.review_available) {
            const auto checked = verification::complete_area_oracle::check(
                result, data.images, base, [](auto done, auto total) {
                    std::cout << "independent_original_pixel_area " << done << '/' << total << std::endl;
                });
            std::ofstream verification(root / "independent-verification.json");
            verification
                << std::setprecision(17)
                << "{\"own_cpp_original_pixel_partition_and_halfplane_hull_reference\":true,\"all_canvas_"
                   "alpha_checks\":"
                << checked.canvas_alpha_checks
                << ",\"source_moment_channels_checked\":" << checked.source_moment_channels
                << ",\"changed_rgba_pixels_checked\":" << checked.changed_rgba_checks
                << ",\"untouched_baseline_channels_checked\":" << checked.unchanged_rgb_channels
                << ",\"maximum_source_alpha_error\":" << checked.maximum_source_alpha_error
                << ",\"maximum_source_raw_integral_error\":" << checked.maximum_source_integral_error
                << ",\"maximum_union_alpha_error\":" << checked.maximum_union_alpha_error
                << ",\"maximum_premultiplied_rgb_error\":" << checked.maximum_premultiplied_error
                << ",\"reference_intersections\":" << checked.intersection_work
                << ",\"maximum_reference_coobserved_views\":" << checked.maximum_views
                << ",\"registration_accuracy_claimed\":false,\"quality_thresholds_changed\":false}\n";
            finish(verification);
        }
        std::cout << result.status << " / original point pixels " << result.original_covered
                  << " / added acquired-area pixels " << result.area_only_pixels_added << " / conflicts "
                  << result.conflicts << " / unknown " << result.unknown << std::endl;
        if (result.preference.blocking_edge) {
            for (auto p : *result.preference.blocking_edge) {
                std::cout << std::setprecision(17) << "BLOCK pixel " << p << " x/y " << p % result.width
                          << '/' << p / result.width << " area_only " << unsigned(result.area_only[p])
                          << " alpha " << result.acquired_coverage.coverage[p] << " primary "
                          << unsigned(result.primary[p]) << std::endl;
                for (const auto &s : result.area_samples)
                    if (s.pixel == p)
                        std::cout << " SOURCE " << s.source << " mass " << s.coverage << " mean "
                                  << s.native_linear_integral[0] / s.coverage << ','
                                  << s.native_linear_integral[1] / s.coverage << ','
                                  << s.native_linear_integral[2] / s.coverage << std::endl;
            }
        }
        if (!result.completed || !result.review_available)
            return 2;
        const auto area = result.width * result.height;
        RgbImage before{result.width, result.height, std::vector<std::uint8_t>(3 * area)}, after = before,
                                                                                           alpha = before;
        std::size_t marker = 0;
        double maximum_added_alpha = -1;
        for (std::size_t p = 0; p < area; ++p) {
            const auto wx = result.origin_x + static_cast<long long>(p % result.width),
                       wy = result.origin_y + static_cast<long long>(p / result.width);
            const auto x = wx - base.origin_x, y = wy - base.origin_y;
            const bool inside = x >= 0 && y >= 0 && std::size_t(x) < w && std::size_t(y) < h;
            const auto old = inside ? std::size_t(y) * w + std::size_t(x) : 0;
            const auto a = result.acquired_coverage.coverage[p];
            const auto background = srgb_to_linear(((static_cast<long long>(std::floor(double(wx) / 8)) +
                                                     static_cast<long long>(std::floor(double(wy) / 8))) %
                                                    2)
                                                       ? .84
                                                       : .68);
            for (unsigned c = 0; c < 3; ++c) {
                before.pixels[3 * p + c] = inside && base.source_index[old] != 255
                                               ? encode(base.linear_rgb[old][c])
                                               : encode(background);
                after.pixels[3 * p + c] = encode(a * result.reconstruction.rgb[p][c] + (1 - a) * background);
                alpha.pixels[3 * p + c] = std::uint8_t(std::lround(255 * a));
            }
            if (result.area_only[p] && a > maximum_added_alpha) {
                maximum_added_alpha = a;
                marker = p;
            }
        }
        detail::raster::Canvas sheet(1680, 1130);
        sheet.text(20, 15, "COMPLETE ACQUIRED AREA / TRUE UNION ALPHA / OWN CPP", 2);
        sheet.text(20, 53, "PREVIOUS CENTRE COVERAGE / SAME WORLD CHART", 1);
        sheet.text(860, 53, "NEW COVERAGE AND VISIBLE-SOURCE AREA INTEGRATION", 1);
        sheet.fit(before, 20, 75, 800, 600);
        sheet.fit(after, 860, 75, 800, 600);
        const auto side = std::min<std::size_t>({64, result.width, result.height}),
                   x0 = std::min(result.width - side,
                                 marker % result.width > side / 2 ? marker % result.width - side / 2 : 0),
                   y0 = std::min(result.height - side,
                                 marker / result.width > side / 2 ? marker / result.width - side / 2 : 0);
        const auto crop = [&](const RgbImage &im) {
            RgbImage out{side, side, std::vector<std::uint8_t>(3 * side * side)};
            for (std::size_t y = 0; y < side; ++y)
                std::copy_n(im.pixels.begin() + std::ptrdiff_t(3 * ((y0 + y) * result.width + x0)), 3 * side,
                            out.pixels.begin() + std::ptrdiff_t(3 * y * side));
            return out;
        };
        sheet.text(20, 700, "OLD EDGE / MISSING AREA SAMPLES", 1);
        sheet.text(440, 700, "NEW EDGE / MEASURED PARTIAL PIXELS", 1);
        sheet.text(860, 700, "TRUE AREA ALPHA / WHITE = FULL / BLACK = NONE", 1);
        sheet.fit(crop(before), 20, 723, 360, 360, true);
        sheet.fit(crop(after), 440, 723, 360, 360, true);
        sheet.fit(crop(alpha), 860, 723, 360, 360, true);
        sheet.text(
            20, 1096,
            "COLOUR FOLLOWS ACQUIRED GEOMETRY / NO INPAINTING / NO SOURCE COORDINATE OR QUALITY LIMIT CHANGE",
            1);
        sheet.text(
            20, 1112,
            "COVERAGE IS CONDITIONAL ON THE SOURCE MAPS / NO REGISTRATION OR SPHERICAL COVERAGE UPGRADE", 1);
        write_rgb_png(root / "comparison.png", sheet.image);
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
