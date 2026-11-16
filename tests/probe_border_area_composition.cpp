#include "colour_render_contract.hpp"
#include "image_feature_fixture.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/native_area_guard.hpp"
#include "panorama/native_area_raster.hpp"
#include "panorama/native_border_reconstruction.hpp"
#include "panorama/series_composition.hpp"
#include "reference_native_area.hpp"
#include <bit>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
using namespace panorama;
using namespace verification::native_io;
namespace {
struct Evidence {
    bool known = false;
    std::array<double, 3> contrast{};
};
std::uint64_t key(std::size_t p, std::size_t q) { return (std::uint64_t(p) << 32) | q; }
std::uint8_t encode(double v) {
    return std::uint8_t(std::lround(255 * linear_to_srgb(std::clamp(v, 0., 1.))));
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc >= 5 && argc <= 7,
                "Usage: panorama_probe_border_area_composition FEATURES SAVED_RENDER COLOUR_CONTRACT "
                "NEW_OUTPUT [--prefer-primary] [--no-raster-output]");
        bool prefer_primary = false, no_raster = false;
        for (int i = 5; i < argc; ++i) {
            const std::string_view option(argv[i]);
            if (option == "--prefer-primary")
                prefer_primary = true;
            else if (option == "--no-raster-output")
                no_raster = true;
            else
                throw std::invalid_argument("Unknown area probe option");
        }
        const auto features = fs::canonical(argv[1]), render = fs::canonical(argv[2]),
                   contract = fs::canonical(argv[3]), root = fs::weakly_canonical(argv[4]);
        require(!fs::exists(root), "Area composition probe output must be new");
        const auto data = verification::image_feature_fixture(features);
        const auto meshes = verification::source_mesh_fixture(render / "composition/source-mesh");
        std::vector<Homography> poses;
        for (const auto &f : data.frames)
            poses.push_back(f.pose);
        const auto colour =
            verification::colour_contract::read(contract, csv(features / "training-inputs.csv", 3),
                                                data.images, poses, {}, meshes)
                .photo;
        const auto coords = csv(render / "canvas.csv", 4);
        require(coords.size() == 1, "Missing saved chart");
        const auto ox = number(coords[0][0]), oy = number(coords[0][1]);
        const auto width = index(coords[0][2]), height = index(coords[0][3]), area = width * height;
        require(area <= 8'000'000, "Area composition canvas budget exceeded");
        const auto before = read_rgb8(render / "composition/refused-candidate.png"),
                   slots = read_rgb8(render / "composition/source-slots.png");
        auto rgb = pfm(render / "composition/refused-linear.pfm", width, height);
        const auto baseline_rgb = rgb;
        require(before.width == width && before.height == height && slots.width == width &&
                    slots.height == height,
                "Area composition saved dimensions differ");
        std::vector<std::uint16_t> bits(area);
        std::vector<std::uint8_t> primary(area, 255), changed(area);
        for (std::size_t p = 0; p < area; ++p) {
            const auto s = slots.pixels[3 * p];
            require(s <= data.images.size(), "Invalid saved primary source");
            if (s) {
                primary[p] = std::uint8_t(s - 1);
                bits[p] = std::uint16_t(1U << (s - 1));
            }
        }
        if (fs::exists(render / "composition/convex-handoffs.csv"))
            for (const auto &r : csv(render / "composition/convex-handoffs.csv", data.images.size() + 4)) {
                const auto p = index(r[0]);
                require(p < area, "Invalid saved handoff pixel");
                bits[p] = 0;
                for (std::size_t f = 0; f < data.images.size(); ++f)
                    if (number(r[f + 1]) > 0) {
                        bits[p] |= std::uint16_t(1U << f);
                    }
            }
        require(csv(render / "composition/blend-weights.csv", 3).empty(),
                "Area probe currently requires a no-feather saved atlas");
        std::map<std::uint64_t, Evidence> old_evidence;
        {
            std::ifstream in(render / "composition/raw-seam-observations.csv");
            std::string line;
            require(bool(std::getline(in, line)), "Missing original seam ledger");
            while (std::getline(in, line)) {
                const auto r = row(line);
                require(r.size() == 11, "Invalid original seam ledger");
                auto &e = old_evidence[key(index(r[0]), index(r[1]))];
                if (index(r[3]) && index(r[4])) {
                    e.known = true;
                    for (unsigned c = 0; c < 3; ++c)
                        e.contrast[c] =
                            std::max(e.contrast[c], std::abs(number(r[5 + c]) - number(r[8 + c])));
                }
            }
        }
        if (fs::exists(render / "composition/subpixel-seam-observations.csv"))
            for (const auto &r : csv(render / "composition/subpixel-seam-observations.csv", 23)) {
                auto &e = old_evidence.at(key(index(r[0]), index(r[1])));
                if (!e.known) {
                    e.known = true;
                    for (unsigned c = 0; c < 3; ++c)
                        e.contrast[c] = number(r[8 + c]);
                }
            }
        std::vector<NativeAreaRaster> rasters;
        for (std::size_t f = 0; f < data.images.size(); ++f) {
            std::cout << "Complete native area raster " << f << '/' << data.images.size() << std::endl;
            rasters.push_back(
                rasterize_native_pixel_areas(data.images[f], meshes[f], {ox, oy, width, height}));
            require(std::abs(rasters.back().complete_mapped_area - rasters.back().retained_mapped_area) <
                        1e-8 * rasters.back().complete_mapped_area,
                    "Saved canvas cropped acquired source-cell area");
        }
        std::vector<radiometry::ColourMap> maps;
        for (const auto &f : colour.frames)
            maps.push_back(f.map);
        const auto borders = reconstruct_native_area_borders(rasters, maps, primary, bits, rgb);
        rgb = borders.rgb;
        changed = borders.changed;
        bits = borders.contributors;
        const auto modified = borders.changed_pixels;
        auto maximum_change = borders.maximum_change;
        const auto original_covered =
            std::count_if(primary.begin(), primary.end(), [](auto p) { return p != 255; });
        double maximum_area_error = 0, maximum_integral_error = 0, maximum_rgb_error = 0;
        std::vector<double> oracle_mass(area);
        std::vector<std::array<double, 3>> oracle_values(area);
        std::vector<std::array<double, 3>> oracle_primary;
        if (prefer_primary)
            oracle_primary.resize(area);
        for (std::size_t f = 0; f < data.images.size(); ++f) {
            std::cout << "Independent intersection/hull area oracle " << f << '/' << data.images.size()
                      << std::endl;
            const auto independent = verification::area_oracle::raster(data.images[f], meshes[f],
                                                                       {ox, oy, width, height}, changed);
            for (std::size_t p = 0; p < area; ++p)
                if (changed[p]) {
                    maximum_area_error = std::max(maximum_area_error,
                                                  std::abs(independent.coverage[p] - rasters[f].coverage[p]));
                    oracle_mass[p] += independent.coverage[p];
                    for (unsigned c = 0; c < 3; ++c) {
                        maximum_integral_error =
                            std::max(maximum_integral_error, std::abs(independent.linear_integral[p][c] -
                                                                      rasters[f].linear_integral[p][c]));
                        oracle_values[p][c] +=
                            colour.frames[f].map.gain[c] * independent.linear_integral[p][c] +
                            colour.frames[f].map.bias[c] * independent.coverage[p];
                        if (prefer_primary && primary[p] == f) {
                            require(independent.coverage[p] > 0,
                                    "Independent primary area lost acquired coverage");
                            oracle_primary[p][c] = colour.frames[f].map.gain[c] *
                                                       independent.linear_integral[p][c] /
                                                       independent.coverage[p] +
                                                   colour.frames[f].map.bias[c];
                        }
                    }
                }
        }
        for (std::size_t p = 0; p < area; ++p)
            if (changed[p]) {
                require(oracle_mass[p] > 0, "Independent source area oracle lost coverage");
                for (unsigned c = 0; c < 3; ++c)
                    maximum_rgb_error = std::max(maximum_rgb_error,
                                                 std::abs(oracle_values[p][c] / oracle_mass[p] - rgb[p][c]));
            }
        require(maximum_area_error < 2e-8 && maximum_integral_error < 2e-8 && maximum_rgb_error < 2e-6,
                "Independent area oracle refutes new border RGB");
        std::array<double, 256> lookup{};
        for (std::size_t i = 0; i < 256; ++i)
            lookup[i] = srgb_to_linear(i / 255.);
        const auto sample = [&](std::size_t f, std::size_t p) -> std::optional<std::array<double, 3>> {
            std::array<double, 3> value{};
            if (changed[p]) {
                const auto &r = rasters[f];
                if (!r.coverage[p])
                    return {};
                for (unsigned c = 0; c < 3; ++c)
                    value[c] = r.linear_integral[p][c] / r.coverage[p];
            } else {
                const auto q =
                    source_mesh_original_coordinate(meshes[f], {ox + p % width, oy + p / width}, 256);
                if (!q)
                    return {};
                value = reconstruct_native_border(data.images[f], q->x, q->y, lookup,
                                                  NativeBorderReconstruction::constant_edge)
                            .linear_rgb;
            }
            for (unsigned c = 0; c < 3; ++c)
                value[c] = colour.frames[f].map.gain[c] * value[c] + colour.frames[f].map.bias[c];
            return value;
        };
        NativeAreaGuardResult preference;
        if (prefer_primary) {
            auto preferred = baseline_rgb;
            std::vector<std::uint8_t> observed(area);
            for (std::size_t p = 0; p < area; ++p) {
                observed[p] = primary[p] != 255;
                if (changed[p]) {
                    const auto value = sample(primary[p], p);
                    require(value.has_value(), "Selected primary area is not acquired");
                    for (unsigned c = 0; c < 3; ++c)
                        preferred[p][c] = float((*value)[c]);
                }
            }
            const NativeAreaContrast contrast =
                [&](std::size_t p, std::size_t q, bool primary_only) -> std::optional<std::array<double, 3>> {
                const auto used = [&](std::size_t pixel) {
                    return primary_only && changed[pixel] ? std::uint16_t(1U << primary[pixel]) : bits[pixel];
                };
                bool known = false;
                std::array<double, 3> native{};
                for (std::size_t f = 0; f < data.images.size(); ++f)
                    if ((used(p) | used(q)) & (1U << f)) {
                        const auto a = sample(f, p), b = sample(f, q);
                        if (a && b) {
                            known = true;
                            for (unsigned c = 0; c < 3; ++c)
                                native[c] = std::max(native[c], std::abs((*a)[c] - (*b)[c]));
                        }
                    }
                return known ? std::optional{native} : std::nullopt;
            };
            preference =
                guard_native_area_preference(width, height, observed, changed, preferred, rgb, contrast);
            std::cout << "Primary-area preference " << preference.status << " / pure components "
                      << preference.primary_only_components << " / mixed components "
                      << preference.mixed_components << std::endl;
            require(preference.feasible, "Area primary preference has no supported float witness");
            rgb = preference.rgb;
            maximum_change = 0;
            maximum_rgb_error = 0;
            for (std::size_t p = 0; p < area; ++p)
                if (changed[p]) {
                    const auto weight = preference.primary_weights[preference.component[p]];
                    if (weight == 1)
                        bits[p] = std::uint16_t(1U << primary[p]);
                    for (unsigned c = 0; c < 3; ++c) {
                        const auto expected = std::lerp(oracle_values[p][c] / oracle_mass[p],
                                                        oracle_primary[p][c], double(weight));
                        maximum_rgb_error = std::max(maximum_rgb_error, std::abs(expected - rgb[p][c]));
                        maximum_change =
                            std::max(maximum_change, std::abs(double(rgb[p][c]) - baseline_rgb[p][c]));
                    }
                }
            require(maximum_rgb_error < 2e-6, "Independent area oracle refutes guarded border RGB");
        }
        fs::create_directories(root);
        std::ofstream bad(root / "conflicting-edges.csv"), resolved(root / "previous-border-conflicts.csv");
        bad << std::setprecision(17) << "first,second,changed_first,changed_second,known,excess\n";
        resolved << std::setprecision(17)
                 << "first,second,previous_point_excess,new_area_excess,new_cross_jump,unchanged_limit\n";
        std::map<std::uint64_t, double> previous_conflicts;
        if (fs::exists(render / "composition/forced-native-border-conflicts.csv"))
            for (const auto &r : csv(render / "composition/forced-native-border-conflicts.csv", 11))
                previous_conflicts[key(index(r[0]), index(r[1]))] = number(r[9]);
        std::size_t seams = 0, conflicts = 0, unknown = 0, changed_edges = 0;
        double maximum_excess = 0;
        for (std::size_t p = 0; p < area; ++p)
            if (primary[p] != 255)
                for (auto q : {p % width + 1 < width ? p + 1 : area, p + width < area ? p + width : area}) {
                    if (q == area || primary[q] == 255 ||
                        (!changed[p] && !changed[q] && bits[p] == bits[q] && std::has_single_bit(bits[p])))
                        continue;
                    ++seams;
                    Evidence e;
                    if (!changed[p] && !changed[q]) {
                        const auto found = old_evidence.find(key(p, q));
                        require(found != old_evidence.end(),
                                "Unchanged output seam lost its immutable source ledger");
                        e = found->second;
                    } else {
                        ++changed_edges;
                        for (std::size_t f = 0; f < data.images.size(); ++f)
                            if ((bits[p] | bits[q]) & (1U << f)) {
                                const auto a = sample(f, p), b = sample(f, q);
                                if (a && b) {
                                    e.known = true;
                                    for (unsigned c = 0; c < 3; ++c)
                                        e.contrast[c] = std::max(e.contrast[c], std::abs((*a)[c] - (*b)[c]));
                                }
                            }
                    }
                    double excess = 0;
                    for (unsigned c = 0; c < 3; ++c)
                        excess = std::max(excess, std::abs(double(rgb[p][c]) - rgb[q][c]) - e.contrast[c]);
                    maximum_excess = std::max(maximum_excess, excess);
                    unknown += !e.known;
                    const bool failed = e.known && excess > SeriesCompositionConfig{}.conflict_threshold;
                    conflicts += failed;
                    if (failed || !e.known)
                        bad << p << ',' << q << ',' << unsigned(changed[p]) << ',' << unsigned(changed[q])
                            << ',' << e.known << ',' << excess << '\n';
                    if (const auto old = previous_conflicts.find(key(p, q));
                        old != previous_conflicts.end()) {
                        double jump = 0;
                        for (unsigned c = 0; c < 3; ++c)
                            jump = std::max(jump, std::abs(double(rgb[p][c]) - rgb[q][c]));
                        resolved << p << ',' << q << ',' << old->second << ',' << excess << ',' << jump
                                 << ",0.06\n";
                    }
                }
        finish(bad);
        finish(resolved);
        RgbImage after{width, height, std::vector<std::uint8_t>(3 * area)}, mask = after;
        for (std::size_t p = 0; p < area; ++p)
            for (unsigned c = 0; c < 3; ++c) {
                after.pixels[3 * p + c] = primary[p] == 255 ? before.pixels[3 * p + c] : encode(rgb[p][c]);
                mask.pixels[3 * p + c] = changed[p] ? 255 : 0;
            }
        if (!no_raster) {
            write_rgb_png(root / "candidate.png", after);
            write_rgb_png(root / "changed-border-pixels.png", mask);
        }
        if (!conflicts && !unknown && !prefer_primary && !no_raster)
            write_rgb_pfm(root / "candidate-linear.pfm", width, height, rgb);
        if (!no_raster) {
            detail::raster::Canvas sheet(1680, 1130);
            sheet.text(20, 15, "FRACTIONAL NATIVE PIXEL AREAS / SAME MESH AND COLOUR MAPS", 2);
            sheet.text(20, 53, "PREVIOUS POINT RECONSTRUCTION", 1);
            sheet.text(860, 53, "NEW AREA BORDER RECONSTRUCTION / GEOMETRY STILL REVIEW", 1);
            sheet.fit(before, 20, 75, 800, 600);
            sheet.fit(after, 860, 75, 800, 600);
            std::size_t marker = 0;
            if (!previous_conflicts.empty())
                marker = std::size_t(previous_conflicts.begin()->first >> 32);
            else
                for (std::size_t p = 0; p < area; ++p)
                    if (changed[p] && !std::has_single_bit(bits[p])) {
                        marker = p;
                        break;
                    }
            const auto side = std::min<std::size_t>({64, width, height}),
                       x0 = std::min(width - side, marker % width > side / 2 ? marker % width - side / 2 : 0),
                       y0 =
                           std::min(height - side, marker / width > side / 2 ? marker / width - side / 2 : 0);
            const auto crop = [&](const RgbImage &im) {
                RgbImage cut{side, side, std::vector<std::uint8_t>(3 * side * side)};
                for (std::size_t y = 0; y < side; ++y)
                    std::copy_n(im.pixels.begin() + std::ptrdiff_t(3 * ((y0 + y) * width + x0)), 3 * side,
                                cut.pixels.begin() + std::ptrdiff_t(3 * y * side));
                return cut;
            };
            sheet.text(20, 700, "PREVIOUS EDGE / ORIGINAL PIXELS ENLARGED", 1);
            sheet.text(440, 700, "NEW EDGE / ORIGINAL PIXELS ENLARGED", 1);
            sheet.text(860, 700, "CHANGED BORDER PIXELS / WHITE", 1);
            sheet.fit(crop(before), 20, 723, 360, 360, true);
            sheet.fit(crop(after), 440, 723, 360, 360, true);
            sheet.fit(mask, 860, 723, 780, 360, true);
            std::ostringstream label;
            label << "CHECKED TRANSITIONS " << seams << " / CONFLICTS " << conflicts << " / UNKNOWN "
                  << unknown << " / LIMIT 0.06 UNCHANGED";
            sheet.text(20, 1096, label.str(), 1);
            sheet.text(20, 1112, "SEAM TEST IS NOT GEOMETRY, DETAIL OR COMPLETE-AREA EXPORT CERTIFICATION.",
                       1);
            write_rgb_png(root / "comparison.png", sheet.image);
        }
        // Historical centre-mask experiment. Its normalized partial-view
        // means are not the current complete-aperture renderer. The separate
        // panorama_verify_complete_area_review validates the production stage.
        std::ofstream weights(root / "reconstruction-weights.csv");
        weights << std::setprecision(17) << "pixel,component,primary,retained_primary_weight,contributors\n";
        for (std::size_t p = 0; p < area; ++p)
            if (changed[p]) {
                const auto id = prefer_primary ? preference.component[p] : 0;
                const auto weight = prefer_primary ? preference.primary_weights[id] : 0;
                weights << p << ',' << id << ',' << unsigned(primary[p]) << ',' << weight << ',' << bits[p]
                        << '\n';
            }
        finish(weights);
        std::ofstream meta(root / "result.json");
        meta << std::setprecision(17) << "{\"original_covered_pixels\":" << original_covered
             << ",\"changed_fractional_border_pixels\":" << modified
             << ",\"maximum_linear_change\":" << maximum_change
             << ",\"independent_area_coverage_maximum_error\":" << maximum_area_error
             << ",\"independent_area_integral_maximum_error\":" << maximum_integral_error
             << ",\"independent_changed_rgb_maximum_error\":" << maximum_rgb_error
             << ",\"primary_preference_requested\":" << (prefer_primary ? "true" : "false")
             << ",\"primary_only_components\":" << preference.primary_only_components
             << ",\"mixed_components\":" << preference.mixed_components
             << ",\"unrepresented_area_only_pixels\":" << borders.unrepresented_area_pixels
             << ",\"legacy_centre_mask_only\":true,\"runtime_baseline_rgb_channels_checked\":null,\"runtime_"
                "rgb_maximum_error\":null"
             << ",\"all_actual_transition_edges_checked\":" << seams
             << ",\"transitions_using_area_operator\":" << changed_edges
             << ",\"conflicting_edges\":" << conflicts << ",\"unknown_edges\":" << unknown
             << ",\"maximum_excess\":" << maximum_excess
             << ",\"unchanged_excess_limit\":0.06,\"all_native_pixel_cells_retained_in_chart\":true,\"centre_"
                "coverage_mask_retained\":true,\"additional_subpixel_only_coverage_not_exported\":true,"
                "\"geometry_certification_claimed\":false,\"detail_preservation_certified\":false,"
             << "\"production_runtime_stage_used\":false"
             << ",\"default_renderer_changed\":false,\"quality_thresholds_changed\":false}\n";
        finish(meta);
        std::cout << "Area-border proposal: " << modified << " changed pixels / " << seams
                  << " transitions / " << conflicts << " conflicts / " << unknown
                  << " unknown / maximum excess " << maximum_excess << std::endl;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
