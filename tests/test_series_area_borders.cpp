#include "json_root_flag.hpp"
#include "panorama/codecs.hpp"
#include "panorama/native_border_reconstruction.hpp"
#include "panorama/series_area_borders.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stb_image.h>
#include <stdexcept>
using namespace panorama;
namespace {
void require(bool v, const char *m) {
    if (!v)
        throw std::runtime_error(m);
}
template <class F> void rejects(F f) {
    bool failed = false;
    try {
        f();
    } catch (const std::exception &) {
        failed = true;
    }
    require(failed, "Invalid or stale area review was accepted");
}
struct Fixture {
    std::vector<RgbImage> images;
    SeriesComposition base;
    SeriesPhotometry colour;
};
Fixture fixture() {
    Fixture f;
    const std::size_t w = 29, h = 21, width = 31, height = 23;
    RgbImage im{w, h, std::vector<std::uint8_t>(3 * w * h)};
    for (std::size_t y = 0; y < h; ++y)
        for (std::size_t x = 0; x < w; ++x)
            for (unsigned c = 0; c < 3; ++c)
                im.pixels[3 * (y * w + x) + c] = std::uint8_t(40 + (x * 3 + y * 5 + c * 17) % 150);
    const std::array<Point2d, 4> vertices{{{-.2, -.3}, {w - .2, -.3}, {-.2, h - .3}, {w - .2, h - .3}}};
    const ForwardSourceMesh mesh(w, h, 2, 2, vertices);
    f.base.completed = true;
    f.base.native_geometry_review = true;
    f.base.panorama = {width, height, std::vector<std::uint8_t>(3 * width * height)};
    f.base.source_index.assign(width * height, 255);
    f.base.linear_rgb.resize(width * height);
    f.colour.supported = true;
    f.colour.reference = 0;
    f.colour.sampling_geometry = "mesh_series_poses";
    for (std::size_t i = 0; i < 5; ++i) {
        f.images.push_back(im);
        f.base.source_meshes.push_back(mesh);
        f.colour.source_meshes.push_back(mesh);
        auto pose = identity_homography;
        pose[2] = .3;
        pose[5] = .2;
        f.colour.sampling_poses.push_back(pose);
        SeriesColourFrame frame;
        frame.native_measured = true;
        frame.measurements = 256;
        frame.canonical_quantization_sigma = .001;
        frame.stable_key = rgb8_fingerprint(im);
        f.colour.frames.push_back(frame);
    }
    std::array<double, 256> lut{};
    for (unsigned i = 0; i < 256; ++i)
        lut[i] = srgb_to_linear(i / 255.);
    for (std::size_t y = 0; y < height; ++y)
        for (std::size_t x = 0; x < width; ++x) {
            const auto q = source_mesh_original_coordinate(mesh, {double(x), double(y)}, 256);
            if (!q)
                continue;
            const auto p = y * width + x;
            f.base.source_index[p] = 0;
            const auto value =
                reconstruct_native_border(im, q->x, q->y, lut, NativeBorderReconstruction::constant_edge)
                    .linear_rgb;
            for (unsigned c = 0; c < 3; ++c)
                f.base.linear_rgb[p][c] = float(value[c]);
        }
    return f;
}
void runtime() {
    const auto f = fixture();
    const auto original = f.base.linear_rgb;
    const auto r = review_series_area_borders(f.images, f.base, f.colour);
    require(r.completed && r.transitions_supported && r.preference.feasible && r.conflicts == 0 &&
                r.unknown == 0,
            "Runtime native area review refused a known aligned fixture");
    require(r.baseline_rgb_channels_checked == 3 * r.original_covered &&
                r.maximum_baseline_rgb_error < 1e-7 && r.reconstruction.changed_pixels > 0 &&
                r.reconstruction.unrepresented_area_pixels == 0 && r.area_only_pixels_added > 0 &&
                r.complete_area_export && std::abs(r.acquired_coverage.acquired_union_area - 29 * 21) < 1e-10,
            "Runtime area baseline proof or fractional support is vacuous");
    require(r.preference.mixed_components == 0 && r.preference.primary_only_components > 0 &&
                r.edges.size() > 0 && !r.area_samples.empty(),
            "Runtime unnecessarily mixed identical source evidence");
    // All five views cover the same rectangle. Count each box intersection once.
    require(r.origin_x == 0 && r.origin_y == 0 && r.width == 31 && r.height == 23 &&
                r.original_covered == 29 * 21 && r.acquired_coverage.covered_pixels == 30 * 22 &&
                r.acquired_coverage.fractional_pixels == 30 * 22 - 28 * 20,
            "Area review changed the source rectangle or the extent of its fractional border");
    for (std::size_t p = 0; p < r.width * r.height; ++p) {
        const double x = p % r.width, y = p / r.width;
        const double dx = std::max(0., std::min(x + .5, 28.8) - std::max(x - .5, -.2));
        const double dy = std::max(0., std::min(y + .5, 20.7) - std::max(y - .5, -.3));
        const double alpha = dx * dy;
        const bool observed = f.base.source_index[p] != 255;
        require(std::abs(r.acquired_coverage.coverage[p] - alpha) < 1e-12 &&
                    r.area_only[p] == (alpha > 0 && !observed) &&
                    r.reconstruction.changed[p] == (alpha > 0 && alpha < 1) &&
                    r.primary[p] == (alpha > 0 ? 0 : 255) && !r.risk[p],
                "Point, fractional or empty support disagrees with the source rectangle");
    }
    require(f.base.linear_rgb == original && f.base.native_geometry_review &&
                !f.base.native_geometry_supported && !series_panorama_permitted(f.base),
            "Runtime area review mutated baseline or upgraded geometry/publication");
}
void closure() {
    Fixture f;
    f.colour.attempts = 5;
    f.base.completed = true;
    f.base.native_geometry_review = true;
    f.base.original_colours_for_review = true;
    f.base.panorama = {2, 1, std::vector<std::uint8_t>(6)};
    f.base.source_index = {0, 255};
    f.base.linear_rgb.resize(2);
    f.base.linear_rgb[0].fill(float(srgb_to_linear(137 / 255.)));
    const std::array<Point2d, 4> main_vertices{{{-.5, -.5}, {.5, -.5}, {-.5, .5}, {.5, .5}}},
        partial_vertices{{{.25, .25}, {1.5, .25}, {.25, .45}, {1.5, .45}}};
    for (unsigned i = 0; i < 5; ++i) {
        RgbImage im{1, 1, {137, 137, 137}};
        f.images.push_back(im);
        f.base.source_meshes.emplace_back(1, 1, 2, 2, i == 4 ? partial_vertices : main_vertices);
        SeriesColourFrame frame;
        frame.native_measured = true;
        frame.stable_key = rgb8_fingerprint(im);
        f.colour.frames.push_back(frame);
    }
    require(!source_mesh_original_coordinate(f.base.source_meshes[4], {0, 0}) &&
                !source_mesh_original_coordinate(f.base.source_meshes[4], {1, 0}),
            "Partial source geometry control unexpectedly contains a pixel centre");
    const auto r = review_series_area_borders(f.images, f.base, f.colour);
    require(r.completed && r.transitions_supported && r.operator_closure_pixels_added == 1 &&
                r.area_only_pixels_added == 1 && r.complete_area_export && r.unknown == 1 &&
                r.absolute_jump_bound_edges == 1 && r.unproved_transitions == 0,
            "Small absolute jump was not proved conservatively or was falsely called a native observation");
    require(std::abs(r.acquired_coverage.acquired_union_area - 1.2) < 1e-14 && r.area_only[1] &&
                r.primary[1] == 4,
            "Area-only evidence was replaced with a fictitious source-centre observation");
    f.images[4].pixels = {0, 0, 0};
    f.colour.frames[4].stable_key = rgb8_fingerprint(f.images[4]);
    const auto refused = review_series_area_borders(f.images, f.base, f.colour);
    require(refused.completed && !refused.transitions_supported && !refused.preference.feasible &&
                refused.review_available && refused.unproved_transitions == 0 && refused.conflicts == 1 &&
                refused.area_bridges.size()==1 && refused.area_bridges.front().colour_gap>.2 &&
                refused.maximum_overlap_disagreement > .2 && (refused.risk[0] & 4) &&
                refused.reconstruction.rgb[1] == std::array<float, 3>{},
            "Shared subpixel RGB disagreement was not retained as a measured conflict");
    const std::array<Point2d,4> separated{{{.75,.25},{1.5,.25},{.75,.45},{1.5,.45}}};
    f.base.source_meshes[4]=ForwardSourceMesh(1,1,2,2,separated);
    const auto disjoint=review_series_area_borders(f.images,f.base,f.colour);
    require(disjoint.completed && !disjoint.transitions_supported && disjoint.area_bridges.empty() &&
                disjoint.unproved_transitions==1 && disjoint.conflicts==0,
            "Disjoint original apertures were reported as an observed RGB transition");

    const std::array<Point2d,4> bright{{{-.5,-.5},{1.35,-.5},{-.5,.5},{1.35,.5}}},
        dark{{{.7,-.25},{1.5,-.25},{.7,.25},{1.5,.25}}};
    for (std::size_t i=0;i<f.base.source_meshes.size();++i)
        f.base.source_meshes[i]=ForwardSourceMesh(1,1,2,2,i==4 ? dark : bright);
    f.base.source_index[1]=4;
    const auto repaired=review_series_area_borders(f.images,f.base,f.colour);
    require(repaired.completed && repaired.transitions_supported && repaired.conflicts==0 &&
                repaired.priority_repairs.size()==1 && repaired.priority_repairs.front().pixel==1 &&
                repaired.primary[1]==0 && std::abs(repaired.acquired_coverage.coverage[1]-.925)<1e-14,
            "The exact-area priority repair changed coverage or missed a safe native handoff");
    require(repaired.area_bridges.size()==1 && repaired.area_bridges.front().selected_mixture_checked &&
                repaired.area_bridges.front().colour_gap>.2 && repaired.area_bridges.front().rendered_colour_gap<.06 &&
                (repaired.risk[1]&4),
            "The accepted output mixture hid the measured disagreement of the original sources");
}
void measured() {
    Fixture f;
    f.colour.attempts = 5;
    f.base.completed = true;
    f.base.original_colours_for_review = true;
    f.base.native_geometry_review = true;
    f.base.panorama = {2, 1, std::vector<std::uint8_t>(6)};
    f.base.source_index = {0, 4};
    f.base.linear_rgb.resize(2);
    f.base.linear_rgb[0].fill(float(srgb_to_linear(137 / 255.)));
    const std::array<Point2d, 4> quad{{{-.5, -.5}, {1.5, -.5}, {-.5, .5}, {1.5, .5}}};
    for (unsigned i = 0; i < 5; ++i) {
        RgbImage im{1, 1, std::vector<std::uint8_t>(3, i == 4 ? 0 : 137)};
        f.images.push_back(im);
        f.base.source_meshes.emplace_back(1, 1, 2, 2, quad);
        SeriesColourFrame frame;
        frame.native_measured = true;
        frame.stable_key = rgb8_fingerprint(im);
        f.colour.frames.push_back(frame);
    }
    const auto r = review_series_area_borders(f.images, f.base, f.colour);
    require(r.acquired_coverage.coverage == std::vector<double>{1., 1.} &&
                r.primary == f.base.source_index && !r.area_only_pixels_added &&
                !r.reconstruction.changed_pixels && !r.native_fragments,
            "Full source coverage produced a spurious area reconstruction");
    require(r.completed && r.review_available && !r.transitions_supported && r.conflicts == 1 &&
                r.unknown == 0 && r.unproved_transitions == 0 && (r.risk[0] & 1) && (r.risk[1] & 1) &&
                r.reconstruction.rgb == f.base.linear_rgb,
            "Measured full-aperture colour contradiction was reclassified as unknown, repainted or approved");
}
void stale() {
    auto f = fixture();
    f.images[0].pixels[10] ^= 1;
    rejects([&] { (void)review_series_area_borders(f.images, f.base, f.colour); });
    f = fixture();
    for (std::size_t p = 0; p < f.base.linear_rgb.size(); ++p)
        if (f.base.source_index[p] != 255) {
            f.base.linear_rgb[p][0] += .01F;
            break;
        }
    rejects([&] { (void)review_series_area_borders(f.images, f.base, f.colour); });
    f = fixture();
    f.colour.frames[1].map.bias[0] = .01;
    f.base.source_index[0] = 1;
    rejects([&] { (void)review_series_area_borders(f.images, f.base, f.colour); });
    f = fixture();
    const auto refused = review_series_area_borders(f.images, f.base, f.colour, .06, 100);
    require(!refused.completed && refused.status == "refused_area_source_canvas_work_budget",
            "Area allocation work budget changed acceptance instead of explicit refusal");
    f.base.source_meshes.clear();
    const auto missing = review_series_area_borders(f.images, f.base, f.colour);
    require(!missing.completed && missing.status == "refused_area_missing_owned_source_model",
            "Area reconstruction silently substituted a planar approximation");
}
void writer(const std::filesystem::path &root) {
    namespace fs = std::filesystem;
    const auto directory =
        root / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    auto f = fixture();
    const auto r = review_series_area_borders(f.images, f.base, f.colour);
    write_series_area_border_review(directory / "valid", r);
    std::ifstream in(directory / "valid/metrics.json");
    const std::string meta((std::istreambuf_iterator<char>(in)), {});
    require(verification::json_root_flag(meta, "completed") &&
                verification::json_root_flag(meta, "transitions_supported") &&
                !verification::json_root_flag(meta, "publication_permitted") &&
                !verification::json_root_flag(meta, "geometry_upgraded") &&
                verification::json_root_flag(meta, "complete_area_export_certified"),
            "Area writer conflated transition support with final panorama certification");
    require(fs::exists(directory / "valid/review-linear.pfm") &&
                fs::exists(directory / "valid/native-area-samples.csv") &&
                fs::exists(directory / "valid/source-mesh/vertices.csv") &&
                !fs::exists(directory / "valid/metrics.json.tmp"),
            "Area writer omitted source provenance or completion marker");
    int width = 0, height = 0, channels = 0;
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> decoded(
        stbi_load((directory / "valid/review-covered.png").string().c_str(), &width, &height, &channels, 4),
        stbi_image_free);
    require(decoded && width == int(r.width) && height == int(r.height) && channels == 4,
            "Fractional area PNG did not round-trip as RGBA");
    const auto p = 10 * r.width + 29;
    const auto alpha = decoded.get()[4 * p + 3];
    require(alpha > 0 && alpha < 255 && alpha == std::lround(255 * r.acquired_coverage.coverage[p]),
            "Area-only output pixel was dropped or exported with binary opacity");
    for (unsigned c = 0; c < 3; ++c)
        require(decoded.get()[4 * p + c] ==
                    std::lround(255 * linear_to_srgb(std::clamp(double(r.reconstruction.rgb[p][c]), 0., 1.))),
                "PNG writer premultiplied straight RGB and darkened the acquired edge");
    const RgbImage straight{4, 1, {221, 117, 46, 7, 88, 213, 110, 55, 199, 255, 1, 17}};
    const std::array<double, 4> fractions{0, .25, .5, 1};
    write_fractional_coverage_png(directory / "straight.png", straight, fractions);
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> rgba(
        stbi_load((directory / "straight.png").string().c_str(), &width, &height, &channels, 4),
        stbi_image_free);
    require(rgba && width == 4 && height == 1 && channels == 4,
            "Fractional codec control did not decode as RGBA");
    const std::array<unsigned, 4> codes{0, 64, 128, 255};
    for (unsigned p = 0; p < 4; ++p) {
        require(rgba.get()[4 * p + 3] == codes[p], "Fractional alpha was binarized or rounded incorrectly");
        for (unsigned c = 0; c < 3; ++c)
            require(rgba.get()[4 * p + c] == straight.pixels[3 * p + c],
                    "Straight RGB under fractional alpha was modified");
    }
    for (double bad : {-.01, 1.01, std::numeric_limits<double>::quiet_NaN()}) {
        auto invalid = fractions;
        invalid[1] = bad;
        rejects([&] { write_fractional_coverage_png(directory / "invalid-alpha.png", straight, invalid); });
        require(!fs::exists(directory / "invalid-alpha.png"),
                "Invalid alpha produced a partially accepted image");
    }
    auto broken = r;
    broken.reconstruction.rgb.clear();
    rejects([&] { write_series_area_border_review(directory / "broken", broken); });
    require(!fs::exists(directory / "broken/metrics.json"),
            "Malformed/partial area output wrote a completed metadata marker");
    SeriesAreaBorderReview refused;
    refused.status = "refused_control";
    write_series_area_border_review(directory / "refused", refused);
    require(fs::exists(directory / "refused/metrics.json") && !fs::exists(directory / "refused/review.png"),
            "Refused area review wrote candidate pixels");
    fs::remove_all(directory);
}
void expansion() {
    auto f = fixture();
    const auto original = f.base;
    const auto crop = [&](std::size_t x0, std::size_t y0, std::size_t w, std::size_t h) {
        f.base.origin_x = static_cast<long long>(x0);
        f.base.origin_y = static_cast<long long>(y0);
        f.base.panorama = {w, h, std::vector<std::uint8_t>(3 * w * h)};
        f.base.source_index.resize(w * h);
        f.base.linear_rgb.resize(w * h);
        for (std::size_t y = 0; y < h; ++y)
            for (std::size_t x = 0; x < w; ++x) {
                const auto p = (y + y0) * original.panorama.width + x + x0;
                f.base.source_index[y * w + x] = original.source_index[p];
                f.base.linear_rgb[y * w + x] = original.linear_rgb[p];
            }
    };
    crop(0, 0, 29, 21);
    constexpr std::size_t original_budget = 29 * 21 * 5;
    const auto refused = review_series_area_borders(f.images, f.base, f.colour, .06, original_budget);
    require(!refused.completed && !refused.review_available &&
                refused.status == "refused_complete_area_canvas_work_budget" &&
                refused.width == 29 && refused.height == 21 && refused.primary == f.base.source_index &&
                refused.baseline_rgb_channels_checked == 3 * 29 * 21 && refused.acquired_coverage.coverage.empty(),
            "Chart expansion lost the verified baseline or bypassed its own work budget");
    const auto r = review_series_area_borders(f.images, f.base, f.colour, .06, 30 * 22 * 5);
    require(r.completed && r.transitions_supported && r.complete_area_export && r.width == 30 &&
                r.height == 22 && r.area_only_pixels_added == 51 &&
                std::abs(r.acquired_coverage.acquired_union_area - 609) < 1e-10,
            "Complete acquired-area export cropped the last measured source boxes instead of extending its "
            "chart");

    // The top-left point is a convex handoff. Its world position survives a change of raster origin.
    crop(1, 1, 28, 20);
    f.base.convex_handoffs.push_back({0, {.75F, .25F}});
    const auto shifted = review_series_area_borders(f.images, f.base, f.colour);
    const auto p = shifted.width + 1;
    require(shifted.completed && shifted.transitions_supported && shifted.origin_x == 0 &&
                shifted.origin_y == 0 && shifted.width == r.width && shifted.height == r.height &&
                shifted.acquired_coverage.coverage == r.acquired_coverage.coverage &&
                shifted.area_only[0] && !shifted.area_only[p] && !shifted.reconstruction.changed[p] &&
                shifted.reconstruction.contributors[p] == 3 && shifted.reconstruction.rgb[p] == f.base.linear_rgb[0],
            "Moving the chart origin lost a measured point or shifted its contributor mask");
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc >= 2, "Supply series area review test case");
        const std::string_view name(argv[1]);
        if (name == "runtime")
            runtime();
        else if (name == "measured")
            measured();
        else if (name == "closure")
            closure();
        else if (name == "expansion")
            expansion();
        else if (name == "stale")
            stale();
        else if (name == "writer" && argc == 3)
            writer(argv[2]);
        else
            throw std::invalid_argument("Unknown series area review test");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
