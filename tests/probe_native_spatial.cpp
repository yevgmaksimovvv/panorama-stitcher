#include "evidence_space.hpp"
#include "json_root_flag.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/framing.hpp"
#include "panorama/series_surface.hpp"
#include "panorama/spatial_radiometry.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace {
using namespace panorama;
namespace fs = std::filesystem;
using Colour = std::array<double, 3>;
using FloatColour = std::array<float, 3>;
using Table = std::vector<std::vector<std::string>>;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
void finish(std::ofstream &out) {
    out.flush();
    require(bool(out), "Cannot save native spatial evidence");
}
std::string read_text(const fs::path &path) {
    require(fs::file_size(path) < 16'000'000, "Oversize native spatial text input");
    std::ifstream in(path);
    require(bool(in), "Cannot read native spatial text");
    return {std::istreambuf_iterator<char>(in), {}};
}
std::string quote(const std::string &s) {
    std::string out = "\"";
    for (auto c : s) {
        out += c;
        if (c == '"')
            out += '"';
    }
    return out + '"';
}
std::vector<std::string> row(std::string_view line) {
    std::vector<std::string> out;
    std::string cell;
    bool quoted = false, closed = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const auto c = line[i];
        if (quoted) {
            if (c != '"')
                cell += c;
            else if (i + 1 < line.size() && line[i + 1] == '"') {
                cell += c;
                ++i;
            } else {
                quoted = false;
                closed = true;
            }
        } else if (c == ',') {
            out.push_back(cell);
            cell.clear();
            closed = false;
        } else if (c == '"') {
            require(cell.empty() && !closed, "Bad native spatial CSV quote");
            quoted = true;
        } else {
            require(!closed, "Text after CSV quote");
            cell += c;
        }
    }
    require(!quoted, "Unclosed native spatial CSV quote");
    out.push_back(cell);
    return out;
}
Table csv(const fs::path &path, std::size_t columns) {
    require(fs::file_size(path) < 1'000'000, "Oversize frozen native metadata");
    std::ifstream in(path);
    std::string line;
    require(bool(std::getline(in, line)) && row(line).size() == columns, "Native metadata header differs");
    Table out;
    while (std::getline(in, line)) {
        auto r = row(line);
        require(r.size() == columns, "Native metadata schema differs");
        out.push_back(std::move(r));
    }
    require(!in.bad(), "Cannot read native metadata");
    return out;
}
double number(const std::string &s) {
    std::size_t end = 0;
    const auto value = std::stod(s, &end);
    require(end == s.size() && std::isfinite(value), "Invalid native spatial number");
    return value;
}
std::size_t integer(const std::string &s) {
    const auto x = number(s);
    require(x >= 0 && x <= 256'000'000 && std::floor(x) == x, "Invalid native spatial index");
    return std::size_t(x);
}
std::uint8_t encode(double x) {
    return std::uint8_t(std::lround(255 * linear_to_srgb(std::clamp(x, 0., 1.))));
}
struct Sample {
    Colour rgb{};
    SpatialColourBasis basis{};
    std::uint8_t eligible = 7;
    std::array<std::size_t, 4> taps{};
    std::size_t tap_count = 0;
};
struct Scene {
    std::size_t width, height, reference;
    long long x, y;
    SeriesSurface surface;
    std::vector<RgbImage> originals;
    std::vector<Homography> backwards;
    std::vector<std::array<double, 6>> maps;
    std::array<double, 256> linear{};
    std::optional<Sample> sample(std::size_t s, Point2d chart) const {
        const auto ref = series_reference_point(surface, chart);
        auto p = ref ? project(backwards[s], *ref) : std::nullopt;
        const auto &im = originals[s];
        if (!p || p->x < -1e-9 || p->y < -1e-9 || p->x > im.width - 1 + 1e-9 || p->y > im.height - 1 + 1e-9)
            return {};
        p->x = std::clamp(p->x, 0., double(im.width - 1));
        p->y = std::clamp(p->y, 0., double(im.height - 1));
        const auto xx = std::size_t(p->x), yy = std::size_t(p->y);
        Sample out;
        for (std::size_t dy = 0; dy < 2; ++dy)
            for (std::size_t dx = 0; dx < 2; ++dx) {
                const auto w = (dx ? p->x - xx : 1 - (p->x - xx)) * (dy ? p->y - yy : 1 - (p->y - yy));
                if (!w)
                    continue;
                const auto u = std::min(xx + dx, im.width - 1), v = std::min(yy + dy, im.height - 1),
                           tap = v * im.width + u;
                out.taps[out.tap_count++] = tap;
                const auto basis =
                    spatial_colour_basis(2. * u / (im.width - 1) - 1, 2. * v / (im.height - 1) - 1);
                for (std::size_t k = 0; k < 6; ++k)
                    out.basis[k] += w * basis[k];
                for (std::size_t c = 0; c < 3; ++c) {
                    const auto code = im.pixels[3 * tap + c];
                    out.rgb[c] += w * linear[code];
                    if (code <= 8 || code >= 250)
                        out.eligible &= std::uint8_t(~(1U << c));
                }
            }
        for (std::size_t c = 0; c < 3; ++c)
            out.rgb[c] = maps[s][c] * out.rgb[c] + maps[s][3 + c];
        return out;
    }
    Point2d chart(std::size_t p) const { return {double(x) + p % width, double(y) + p / width}; }
};
FloatColour corrected(const Sample &sample, const SpatialColourField &field) {
    FloatColour out;
    for (std::size_t c = 0; c < 3; ++c)
        out[c] = float(sample.rgb[c] + spatial_colour_value(field[c], sample.basis));
    return out;
}
double excess(const std::array<std::optional<FloatColour>, 4> &v) {
    require(v[0] && v[3], "Native spatial seam lost selected original samples");
    const bool a = v[0] && v[1], b = v[2] && v[3];
    if (!a && !b)
        return -1;
    double e = 0;
    for (std::size_t c = 0; c < 3; ++c) {
        double g = 0;
        if (a)
            g = std::abs(double((*v[0])[c]) - (*v[1])[c]);
        if (b)
            g = std::max(g, std::abs(double((*v[2])[c]) - (*v[3])[c]));
        e = std::max(e, std::abs(double((*v[0])[c]) - (*v[3])[c]) - g);
    }
    return e;
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 4,
                "Usage: panorama_probe_native_spatial FROZEN_NATIVE_RUN NEW_OUTPUT COLOUR_REFERENCE");
        const auto input = fs::canonical(argv[1]), root = fs::weakly_canonical(argv[2]);
        require(!fs::exists(root), "Native spatial output already exists");
        verification::require_evidence_space(root, 2ULL * 1024 * 1024 * 1024);
        const auto native_state = read_text(input / "native/metrics.json");
        require(verification::json_root_flag(native_state, "completed") &&
                    verification::json_root_flag(native_state, "seam_supported") &&
                    !verification::json_root_flag(native_state, "final_panorama_written"),
                "Frozen native baseline is not a supported diagnostic");
        const auto canvas = csv(input / "native/canvas.csv", 10), paths = csv(input / "inputs.csv", 3),
                   poses = csv(input / "native/poses.csv", 10), maps = csv(input / "native/maps.csv", 7),
                   edges = csv(input / "working/photometry/edges.csv", 11);
        require(canvas.size() == 1 && paths.size() >= 5 && paths.size() <= 15 &&
                    poses.size() == paths.size() && maps.size() == paths.size(),
                "Native spatial source arrays differ");
        const auto &v = canvas[0];
        require(std::abs(number(v[2])) <= 1e9 && std::abs(number(v[3])) <= 1e9 &&
                    std::floor(number(v[2])) == number(v[2]) && std::floor(number(v[3])) == number(v[3]),
                "Invalid frozen native chart origin");
        Scene scene{};
        scene.width = integer(v[0]);
        scene.height = integer(v[1]);
        scene.reference = integer(argv[3]);
        scene.x = static_cast<long long>(number(v[2]));
        scene.y = static_cast<long long>(number(v[3]));
        const auto area = checked_area(scene.width, scene.height), frames = paths.size();
        require(area <= 32'000'000 && scene.reference < frames && number(v[9]) == .06 &&
                    std::abs(number(v[2])) <= 1e9 && std::abs(number(v[3])) <= 1e9,
                "Native spatial budget/threshold changed");
        scene.surface.kind = integer(v[5]) ? SeriesSurfaceKind::cylindrical : SeriesSurfaceKind::planar;
        scene.surface.focal = number(v[6]);
        scene.surface.principal = {number(v[7]), number(v[8])};
        for (std::size_t s = 0; s < frames; ++s) {
            require(integer(paths[s][0]) == s && integer(poses[s][0]) == s && integer(maps[s][0]) == s &&
                        verification::file_sha256(paths[s][1]) == paths[s][2],
                    "Frozen native original identity changed");
            scene.originals.push_back(read_rgb8(paths[s][1], 32'000'000));
            Homography h;
            for (std::size_t k = 0; k < 9; ++k)
                h[k] = number(poses[s][k + 1]);
            const auto inv = invert_homography(h);
            require(bool(inv), "Singular frozen native pose");
            scene.backwards.push_back(*inv);
            std::array<double, 6> map;
            for (std::size_t k = 0; k < 6; ++k)
                map[k] = number(maps[s][k + 1]);
            scene.maps.push_back(map);
        }
        for (std::size_t k = 0; k < 256; ++k)
            scene.linear[k] = srgb_to_linear(k / 255.);
        std::vector<std::array<std::size_t, 2>> pairs;
        for (const auto &edge : edges)
            if (integer(edge[4]) && integer(edge[6])) {
                auto a = integer(edge[2]), b = integer(edge[3]);
                if (a > b)
                    std::swap(a, b);
                require(a < b && b < frames, "Invalid protected native colour edge");
                pairs.push_back({a, b});
            }
        require(!pairs.empty(), "No frozen protected colour edges");
        std::vector<std::vector<std::uint8_t>> tap_flags;
        std::size_t original_pixels = 0;
        for (const auto &im : scene.originals) {
            original_pixels += im.width * im.height;
            require(original_pixels <= 256'000'000 && im.width > 1 && im.height > 1,
                    "Native spatial original budget exceeded");
            tap_flags.emplace_back(im.width * im.height);
        }
        std::vector<SpatialColourObservation> observations;
        constexpr std::size_t step = 128, radius = 2;
        std::size_t measured_patches = 0, used_training_taps = 0, used_validation_taps = 0;
        for (std::size_t y = step / 2, gy = 0; y + radius < scene.height; y += step, ++gy)
            for (std::size_t x = step / 2, gx = 0; x + radius < scene.width; x += step, ++gx) {
                const auto p = y * scene.width + x;
                const auto validation = ((gx / 2 + 2 * (gy / 2)) % 4) == 0;
                std::vector<std::optional<Sample>> patches(frames);
                for (std::size_t s = 0; s < frames; ++s) {
                    Sample mean;
                    std::vector<std::size_t> taps;
                    bool complete = true;
                    for (int dy = -int(radius); dy <= int(radius); ++dy)
                        for (int dx = -int(radius); dx <= int(radius); ++dx) {
                            const auto point =
                                scene.sample(s, {double(scene.x) + x + dx, double(scene.y) + y + dy});
                            if (!point) {
                                complete = false;
                                continue;
                            }
                            for (std::size_t c = 0; c < 3; ++c)
                                mean.rgb[c] += point->rgb[c] / 25.;
                            for (std::size_t k = 0; k < 6; ++k)
                                mean.basis[k] += point->basis[k] / 25.;
                            mean.eligible &= point->eligible;
                            taps.insert(taps.end(), point->taps.begin(),
                                        point->taps.begin() + point->tap_count);
                        }
                    if (!complete)
                        continue;
                    patches[s] = mean;
                    ++measured_patches;
                    for (auto tap : taps) {
                        auto &flag = tap_flags[s][tap];
                        const auto this_flag = std::uint8_t(validation ? 2 : 1);
                        require(!(flag & std::uint8_t(validation ? 1 : 2)),
                                "Native spatial TRAIN/VALIDATION original tap leakage; no fit permitted");
                        if (!flag) {
                            used_training_taps += !validation;
                            used_validation_taps += validation;
                        }
                        flag |= this_flag;
                    }
                }
                for (const auto &pair : pairs) {
                    const auto a = pair[0], b = pair[1];
                    if (!patches[a] || !patches[b])
                        continue;
                    SpatialColourObservation o;
                    o.first = a;
                    o.second = b;
                    o.sample = p;
                    o.validation = validation;
                    o.first_basis = patches[a]->basis;
                    o.second_basis = patches[b]->basis;
                    o.first_colour = patches[a]->rgb;
                    o.second_colour = patches[b]->rgb;
                    o.eligible_channels = patches[a]->eligible & patches[b]->eligible;
                    observations.push_back(o);
                }
            }
        std::cout << "native spatial observations " << observations.size() << " patches " << measured_patches
                  << " disjoint taps " << used_training_taps << '/' << used_validation_taps << std::endl;
        const auto fit = fit_spatial_colour(observations, frames, scene.reference);
        std::cout << fit.status << " rank " << fit.rank[0] << '/' << fit.rank[1] << '/' << fit.rank[2]
                  << std::endl;
        fs::create_directories(root);
        std::ofstream binding(root / "binding.csv");
        binding << "input_run,reference,poses_sha,maps_sha,source_sha,coverage_sha,edges_sha,grid_step,patch_"
                   "radius\n"
                << quote(input.string()) << ',' << scene.reference;
        for (const auto &path :
             {input / "native/poses.csv", input / "native/maps.csv", input / "native/source-id.png",
              input / "native/coverage-bits.png", input / "working/photometry/edges.csv"})
            binding << ',' << verification::file_sha256(path);
        binding << ',' << step << ',' << radius << '\n';
        finish(binding);
        std::ofstream data(root / "observations.csv"), checks(root / "checks.csv"),
            fields(root / "fields.csv");
        data << std::setprecision(17)
             << "first,second,sample,validation,eligible,r1,g1,b1,r2,g2,b2,f0,f1,f2,f3,f4,f5,s0,s1,s2,s3,s4,"
                "s5\n";
        for (const auto &o : observations) {
            data << o.first << ',' << o.second << ',' << o.sample << ',' << unsigned(o.validation) << ','
                 << unsigned(o.eligible_channels);
            for (auto v : o.first_colour)
                data << ',' << v;
            for (auto v : o.second_colour)
                data << ',' << v;
            for (auto v : o.first_basis)
                data << ',' << v;
            for (auto v : o.second_basis)
                data << ',' << v;
            data << '\n';
        }
        checks << std::setprecision(17)
               << "first,second,channel,training,validation,mse_before,mse_after,p95_before,p95_after,"
                  "supported\n";
        std::size_t supported_checks = 0;
        for (const auto &c : fit.checks) {
            supported_checks += c.supported;
            checks << c.first << ',' << c.second << ',' << c.channel << ',' << c.training << ','
                   << c.validation << ',' << c.mse_before << ',' << c.mse_after << ',' << c.p95_before << ','
                   << c.p95_after << ',' << unsigned(c.supported) << '\n';
        }
        fields << std::setprecision(17) << "frame,channel,c0,c1,c2,c3,c4,c5,maximum_abs\n";
        for (std::size_t s = 0; s < frames; ++s)
            for (std::size_t c = 0; c < 3; ++c) {
                fields << s << ',' << c;
                for (auto v : fit.fields[s][c])
                    fields << ',' << v;
                fields << ',' << fit.maximum_corrections[s][c] << '\n';
            }
        finish(data);
        finish(checks);
        finish(fields);
        std::size_t seam_edges = 0, conflicts = 0, unknown = 0, reference_pixels = 0, clipped = 0;
        double maximum_excess = 0, squared_before = 0, squared_after = 0;
        if (fit.candidate_available) {
            const auto sources = read_rgb8(input / "native/source-id.png", 32'000'000),
                       coverage = read_rgb8(input / "native/coverage-bits.png", 32'000'000),
                       before = read_rgb8(input / "native/diagnostic-primary.png", 32'000'000);
            require(sources.width == scene.width && sources.height == scene.height &&
                        coverage.width == scene.width && coverage.height == scene.height &&
                        before.width == scene.width && before.height == scene.height,
                    "Frozen native image extents differ");
            auto display = before, field_view = before, problem = before;
            std::vector<FloatColour> floating(area);
            std::vector<std::uint8_t> observed(area), problems(area);
            std::ofstream ledger(root / "seams.csv");
            ledger << std::setprecision(17)
                   << "first,second,first_source,second_source,observed,excess,ap_r,ap_g,ap_b,aq_r,aq_g,aq_b,"
                      "bp_r,bp_g,bp_b,bq_r,bq_g,bq_b\n";
            for (std::size_t p = 0; p < area; ++p) {
                const auto s = sources.pixels[3 * p];
                observed[p] = coverage.pixels[3 * p] || coverage.pixels[3 * p + 1];
                if (!observed[p]) {
                    require(s == 255, "Unobserved spatial pixel has a source");
                    continue;
                }
                require(s < frames, "Invalid spatial selected source");
                const auto original = scene.sample(s, scene.chart(p));
                require(bool(original), "Spatial selected original absent");
                floating[p] = corrected(*original, fit.fields[s]);
                bool outside = false;
                for (std::size_t c = 0; c < 3; ++c) {
                    require(std::abs(int(encode(float(original->rgb[c]))) - int(before.pixels[3 * p + c])) <=
                                1,
                            "Native source sampler does not reproduce frozen baseline");
                    require(std::isfinite(floating[p][c]), "Nonfinite spatial floating output");
                    display.pixels[3 * p + c] = encode(floating[p][c]);
                    field_view.pixels[3 * p + c] =
                        encode(.5 + spatial_colour_value(fit.fields[s][c], original->basis) / .12);
                    outside |= floating[p][c] < 0 || floating[p][c] > 1;
                    if (s == scene.reference)
                        require(display.pixels[3 * p + c] == before.pixels[3 * p + c],
                                "Spatial anchor pixels changed");
                }
                clipped += outside;
                reference_pixels += s == scene.reference;
            }
            for (std::size_t q = 0; q < area; ++q)
                for (auto p : {q % scene.width ? q - 1 : area, q >= scene.width ? q - scene.width : area}) {
                    if (p == area || !observed[p] || !observed[q])
                        continue;
                    const auto a = sources.pixels[3 * p], b = sources.pixels[3 * q];
                    if (a == b)
                        continue;
                    std::array<std::optional<FloatColour>, 4> values{}, old{};
                    unsigned bits = 0;
                    for (std::size_t k = 0; k < 4; ++k) {
                        const auto s = k < 2 ? a : b;
                        const auto pixel = k % 2 ? q : p;
                        const auto sample = scene.sample(s, scene.chart(pixel));
                        if (!sample)
                            continue;
                        bits |= 1U << k;
                        values[k] = corrected(*sample, fit.fields[s]);
                        old[k] = corrected(*sample, {});
                    }
                    require(values[0] == floating[p] && values[3] == floating[q],
                            "Spatial ledger differs from actual primary field");
                    const auto e = excess(values), previous = excess(old);
                    ++seam_edges;
                    unknown += e < 0;
                    conflicts += e > .06;
                    maximum_excess = std::max(maximum_excess, e);
                    squared_before += previous * previous;
                    squared_after += e * e;
                    if (e < 0 || e > .06)
                        problems[p] = problems[q] = 1;
                    ledger << p << ',' << q << ',' << unsigned(a) << ',' << unsigned(b) << ',' << bits << ','
                           << e;
                    for (const auto &rgb : values)
                        for (auto v : rgb.value_or(FloatColour{}))
                            ledger << ',' << v;
                    ledger << '\n';
                }
            finish(ledger);
            write_rgb_pfm(root / "native-linear.pfm", scene.width, scene.height, floating);
            write_rgb_png(root / "diagnostic-candidate.png", display);
            write_rgb_png(root / "correction-field.png", field_view);
            const auto rect = maximum_observed_rectangle(scene.width, scene.height, observed);
            require(bool(rect), "Spatial candidate lost observed crop");
            write_rgb_png(root / "diagnostic-candidate-framed.png", crop_rgb(display, *rect));
            problem.pixels = display.pixels;
            for (std::size_t p = 0; p < area; ++p)
                if (problems[p]) {
                    problem.pixels[3 * p] = 255;
                    problem.pixels[3 * p + 1] = 0;
                    problem.pixels[3 * p + 2] = 0;
                }
            write_rgb_png(root / "seam-problems.png", problem);
            using namespace detail::raster;
            Canvas sheet(1680, 1000);
            sheet.rectangle(0, 0, 1680, 100, ink);
            sheet.text(24, 20, "SPATIAL COLOUR FIELD / ORIGINAL NATIVE RGB", 3, white);
            sheet.text(24, 68, "PROPOSED DIAGNOSTIC - NOT FINAL / ALL FAILURES RETAINED", 2, white);
            sheet.text(24, 122, "BEFORE / FROZEN SAFE PRIMARY", 2);
            sheet.fit(crop_rgb(before, *rect), 24, 155, 1632, 350, true);
            sheet.text(24, 526, "AFTER / ADDITIVE QUADRATIC - NO PIXEL AVERAGING", 2);
            sheet.fit(crop_rgb(display, *rect), 24, 559, 1632, 350, true);
            sheet.text(24, 931,
                       "HELD-OUT CHECKS " + std::to_string(supported_checks) + " / " +
                           std::to_string(fit.checks.size()) + " / SEAM FAILURES " +
                           std::to_string(conflicts) + " / UNKNOWN " + std::to_string(unknown),
                       2);
            sheet.text(24, 970,
                       fit.supported
                           ? "COLOUR CHECKS PASSED - GEOMETRY AND WHOLE NATIVE QUALITY NOT CERTIFIED"
                           : "CANDIDATE REFUSED BY COLOUR CHECKS - NOT ENABLED IN NORMAL PIPELINE",
                       2, muted);
            sheet.save(root / "comparison.png");
        }
        for (std::size_t s = 0; s < frames; ++s)
            require(verification::file_sha256(paths[s][1]) == paths[s][2],
                    "Native spatial probe changed an original file");
        std::ofstream metrics(root / "metrics.json");
        metrics << std::setprecision(17)
                << "{\"candidate_available\":" << (fit.candidate_available ? "true" : "false")
                << ",\"colour_supported\":" << (fit.supported ? "true" : "false")
                << ",\"bounded\":" << (fit.bounded ? "true" : "false") << ",\"status\":\"" << fit.status
                << "\",\"reference\":" << scene.reference << ",\"observations\":" << observations.size()
                << ",\"supported_checks\":" << supported_checks << ",\"checks\":" << fit.checks.size()
                << ",\"train_native_taps\":" << used_training_taps
                << ",\"validation_native_taps\":" << used_validation_taps
                << ",\"train_validation_tap_overlap\":0,\"maximum_correction_budget\":0.06,\"seam_"
                   "threshold\":0.06,\"seam_edges\":"
                << seam_edges << ",\"conflicts\":" << conflicts << ",\"unknown\":" << unknown
                << ",\"maximum_seam_excess\":" << maximum_excess
                << ",\"squared_seam_excess_before\":" << squared_before
                << ",\"squared_seam_excess_after\":" << squared_after
                << ",\"reference_source_pixels_unchanged\":" << reference_pixels
                << ",\"display_clipped_pixels\":" << clipped
                << ",\"geometry_coverage_and_affine_maps_changed\":false,\"spatial_fields_are_additional_"
                   "transforms\":true,\"extrapolated_unique_colour_certified\":false,\"native_geometry_"
                   "validated\":false,\"native_quality_certified\":false,\"final_panorama_written\":false,"
                   "\"training_run\":false}\n";
        finish(metrics);
        std::cout << "held-out checks " << supported_checks << '/' << fit.checks.size() << " seams "
                  << conflicts << " unknown " << unknown << " squared " << squared_before << " -> "
                  << squared_after << std::endl;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
