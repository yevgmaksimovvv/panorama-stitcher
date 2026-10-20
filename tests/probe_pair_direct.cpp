#include "panorama/codecs.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/radiometry_evidence.hpp"
#include "panorama/regional_alignment.hpp"
#include "panorama/regional_composition.hpp"
#include "panorama/response_curve.hpp"
#include "panorama/series_direct_refinement.hpp"
#include "sha256.hpp"
#include "stitch_cli.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace {
using namespace panorama;
namespace fs = std::filesystem;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
void finish(std::ofstream &out) {
    out.flush();
    require(bool(out), "Cannot save direct pair probe evidence");
}
double quantile(std::vector<double> v, std::size_t percent) {
    if (v.empty())
        return -1;
    std::sort(v.begin(), v.end());
    return v[(v.size() - 1) * percent / 100];
}
double correlation(const std::vector<double> &a, const std::vector<double> &b) {
    require(a.size() == b.size(), "Frozen validation vector dimensions differ");
    if (a.size() < 2)
        return -2;
    long double ma = 0, mb = 0, xx = 0, xy = 0, yy = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        ma += a[i] / static_cast<long double>(a.size());
        mb += b[i] / static_cast<long double>(b.size());
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        const auto x = a[i] - ma, y = b[i] - mb;
        xx += x * x;
        xy += x * y;
        yy += y * y;
    }
    return xx > 0 && yy > 0 ? double(std::clamp(xy / std::sqrt(xx * yy), -1.L, 1.L)) : -2;
}
using Key = std::pair<long long, long long>;
using Samples = std::map<Key, radiometry::ColourSample>;
Samples indexed(const PairComposition &p) {
    Samples result;
    for (const auto &s : p.radiometry.observations)
        require(result
                    .emplace(Key{p.origin_x + static_cast<long long>(s.pixel % p.panorama.width),
                                 p.origin_y + static_cast<long long>(s.pixel / p.panorama.width)},
                             s)
                    .second,
                "Duplicate frozen photometric sample centre");
    return result;
}
struct FrozenCheck {
    std::size_t validation = 0, missing = 0, newly_clipped = 0;
    double correlation = -2, median = -1, p95 = -1;
    bool supported = false;
};
void branch_diagnostic(const RgbImage &a, const RgbImage &b, const RegionalMotionMap &motion,
                       const PairComposition &baseline, const fs::path &root) {
    using namespace response;
    using namespace detail::raster;
    const NativeCurveImage native(a);
    ResponseCurve identity;
    identity.knots = 9;
    identity.minimum_slope = 1. / 64;
    identity.maximum_slope = 64;
    identity.measured.fill(true);
    for (std::size_t i = 0; i < 9; ++i)
        identity.values[i] = i / 8.;
    const auto raw = native.prepare_candidates({identity, identity, identity});
    std::array<RgbImage, 2> warped{b, b};
    for (std::size_t y = 0; y < b.height; ++y)
        for (std::size_t x = 0; x < b.width; ++x)
            for (std::size_t k = 0; k < 2; ++k) {
                const auto p = project(motion.inverse[k], {double(x), double(y)});
                const auto value = p ? raw.sample_candidate(*p) : std::nullopt;
                for (std::size_t c = 0; c < 3; ++c)
                    warped[k].pixels[3 * (y * b.width + x) + c] =
                        value ? std::uint8_t(std::lround(255 * linear_to_srgb(value->value[c]))) : 225;
            }
    std::ofstream rows(root / "branch-counterfactuals.csv");
    rows << std::setprecision(17)
         << "x,y,channel,selected_component,validation,range_eligible,selected_mean,target_mean,primary_available,"
            "primary_mean,secondary_available,secondary_mean,primary_error,secondary_error,declared_error,"
            "selected_mean_reproduction_error\n";
    struct Worst {
        double error;
        std::size_t x, y;
    };
    std::vector<Worst> worst;
    std::size_t checked = 0;
    double maximum_mean_difference = 0;
    for (const auto &s : baseline.radiometry.observations) {
        const auto x = baseline.origin_x + static_cast<long long>(s.pixel % baseline.panorama.width),
                   y = baseline.origin_y + static_cast<long long>(s.pixel / baseline.panorama.width);
        const Point2d q{double(x), double(y)};
        const auto selected = map_regional_point(motion, q, true);
        const auto component =
            selected ? regional_domain_component(motion, motion.target_partition ? q : *selected) : std::nullopt;
        for (std::size_t c = 0; c < 3; ++c) {
            const auto p0 = native.window(motion.inverse[0], q, c), p1 = native.window(motion.inverse[1], q, c);
            const auto &fit = baseline.radiometry.channels[c];
            const auto error = [&](double value) {
                return fit.candidate_available ? std::abs(fit.proposed_gain * value + fit.proposed_bias - s.target[c])
                                               : -1.;
            };
            const auto value = component ? (*component == 0 ? p0 : p1) : std::nullopt;
            const auto difference = value ? std::abs(value->raw_mean - s.source[c]) : -1.;
            if (value) {
                maximum_mean_difference = std::max(maximum_mean_difference, difference);
                ++checked;
            }
            rows << x << ',' << y << ',' << c << ',' << (component ? int(*component) : -1) << ',' << s.validation << ','
                 << bool(s.range_channels & (1U << c)) << ',' << s.source[c] << ',' << s.target[c] << ',' << bool(p0)
                 << ',' << (p0 ? p0->raw_mean : -1) << ',' << bool(p1) << ',' << (p1 ? p1->raw_mean : -1) << ','
                 << (p0 ? error(p0->raw_mean) : -1) << ',' << (p1 ? error(p1->raw_mean) : -1) << ','
                 << error(s.source[c]) << ',' << difference << '\n';
            if (c == 1 && s.validation && (s.range_channels & (1U << c)) && x >= 0 && y >= 0 &&
                x < static_cast<long long>(b.width) && y < static_cast<long long>(b.height))
                worst.push_back({error(s.source[c]), std::size_t(x), std::size_t(y)});
        }
    }
    finish(rows);
    require(!worst.empty() && checked > 1000 && maximum_mean_difference < 3e-7,
            "Independent native branch windows did not reproduce declared compositor means");
    std::sort(worst.begin(), worst.end(), [](const auto &x, const auto &y) { return x.error > y.error; });
    auto target_marked = b;
    auto model_marked = warped;
    const auto mark = [&](RgbImage &image, const Worst &point) {
        for (long long dy = -8; dy <= 8; ++dy)
            for (long long dx = -8; dx <= 8; ++dx) {
                const auto x = static_cast<long long>(point.x) + dx, y = static_cast<long long>(point.y) + dy;
                if ((std::abs(dx) < 7 && std::abs(dy) < 7) || x < 0 || y < 0 ||
                    x >= static_cast<long long>(image.width) || y >= static_cast<long long>(image.height))
                    continue;
                const auto i = 3 * (std::size_t(y) * image.width + std::size_t(x));
                image.pixels[i] = 255;
                image.pixels[i + 1] = 30;
                image.pixels[i + 2] = 30;
            }
    };
    std::size_t min_x = b.width, min_y = b.height, max_x = 0, max_y = 0;
    for (std::size_t i = 0; i < std::min<std::size_t>(12, worst.size()); ++i) {
        mark(target_marked, worst[i]);
        for (auto &image : model_marked)
            mark(image, worst[i]);
        min_x = std::min(min_x, worst[i].x);
        max_x = std::max(max_x, worst[i].x);
        min_y = std::min(min_y, worst[i].y);
        max_y = std::max(max_y, worst[i].y);
    }
    min_x = min_x > 32 ? min_x - 32 : 0;
    min_y = min_y > 32 ? min_y - 32 : 0;
    max_x = std::min(b.width - 1, max_x + 32);
    max_y = std::min(b.height - 1, max_y + 32);
    const auto crop = [&](const RgbImage &image) {
        RgbImage result{max_x - min_x + 1, max_y - min_y + 1,
                        std::vector<std::uint8_t>(3 * (max_x - min_x + 1) * (max_y - min_y + 1))};
        for (std::size_t y = 0; y < result.height; ++y)
            std::copy_n(image.pixels.begin() + std::ptrdiff_t(3 * ((min_y + y) * image.width + min_x)),
                        3 * result.width, result.pixels.begin() + std::ptrdiff_t(3 * y * result.width));
        return result;
    };
    Canvas sheet(1680, 1120);
    sheet.rectangle(0, 0, 1680, 120, ink);
    sheet.text(24, 20, "RAW BRANCH OBSERVATIONS / DIAGNOSTIC ONLY", 3, white);
    sheet.text(24, 72, "TWO ESTIMATED MODELS / NO BEST-APPEARANCE BRANCH SELECTION / NO REFERENCE H", 2, white);
    const std::array<std::string_view, 3> labels{"ACTUAL TARGET", "PRIMARY MODEL EVERYWHERE",
                                                 "SECONDARY MODEL EVERYWHERE"};
    const std::array<RgbImage, 3> images{target_marked, model_marked[0], model_marked[1]};
    const std::array<RgbImage, 3> zooms{crop(b), crop(warped[0]), crop(warped[1])};
    for (std::size_t k = 0; k < 3; ++k) {
        sheet.text(24 + 560 * k, 144, labels[k], 2);
        sheet.fit(images[k], 24 + 560 * k, 178, 512, 410, true);
        sheet.fit(zooms[k], 24 + 560 * k, 680, 512, 350, true);
    }
    sheet.text(24, 622, "RED / 12 WORST FROZEN GREEN-CHANNEL VALIDATION CENTRES / NO OBSERVATIONS FILTERED", 2);
    sheet.text(24, 650,
               "COMMON ZOOM X=" + std::to_string(min_x) + " Y=" + std::to_string(min_y) +
                   " W=" + std::to_string(max_x - min_x + 1) + " H=" + std::to_string(max_y - min_y + 1),
               2);
    sheet.text(24, 1060, "COUNTERFACTUAL MODELS OUTSIDE THEIR DECLARED DOMAINS ARE NOT COLOUR INPUT OR PANORAMAS", 2);
    sheet.text(24, 1090, "BOTH RAW MODEL OBSERVATIONS AND ALL ORIGINAL WINDOW VALUES ARE RETAINED IN CSV", 2, muted);
    sheet.save(root / "branch-observations.png");
}
FrozenCheck frozen_channel(const Samples &baseline, const Samples &candidate, std::size_t c,
                           const radiometry::AffineRelation &old_fit, const radiometry::AffineRelation &new_fit) {
    FrozenCheck out;
    std::vector<double> predictions, targets, errors;
    for (const auto &[key, s] : baseline)
        if (s.validation && (s.range_channels & (1U << c))) {
            ++out.validation;
            const auto found = candidate.find(key);
            if (found == candidate.end() || !new_fit.candidate_available || new_fit.proposed_gain <= 0) {
                ++out.missing;
                continue;
            }
            const auto &v = found->second;
            require(v.validation && v.target[c] == s.target[c], "Frozen target validation measurement changed");
            out.newly_clipped += !(v.range_channels & (1U << c));
            // The baseline eligibility is FROZEN. Newly clipped or low-shape
            // candidate channels remain in the errors; they cannot disappear.
            const auto prediction = new_fit.proposed_gain * v.source[c] + new_fit.proposed_bias;
            predictions.push_back(prediction);
            targets.push_back(s.target[c]);
            errors.push_back(std::abs(prediction - s.target[c]));
        }
    out.correlation = correlation(predictions, targets);
    out.median = quantile(errors, 50);
    out.p95 = quantile(errors, 95);
    const auto scale = old_fit.fitted_source_to_target ? 1. : old_fit.gain;
    out.supported = out.validation >= 32 && !out.missing && !out.newly_clipped && old_fit.candidate_available &&
                    out.correlation >= .94 && out.median <= scale * old_fit.validation_median_limit &&
                    out.p95 <= scale * old_fit.validation_p95_limit;
    return out;
}
void self_test() {
    Samples baseline, proposal;
    for (std::size_t i = 0; i < 64; ++i) {
        radiometry::ColourSample s;
        s.validation = true;
        s.source = s.target = {float(.1 + .01 * i), .3F, .4F};
        baseline[{static_cast<long long>(i), 0}] = proposal[{static_cast<long long>(i), 0}] = s;
    }
    radiometry::AffineRelation fit;
    fit.candidate_available = true;
    fit.validation_median_limit = fit.validation_p95_limit = .001;
    require(frozen_channel(baseline, proposal, 0, fit, fit).supported, "Frozen positive validation control failed");
    proposal.erase(proposal.begin());
    require(!frozen_channel(baseline, proposal, 0, fit, fit).supported, "Missing held-out centre was silently dropped");
    proposal = baseline;
    proposal.begin()->second.range_channels = 6;
    require(!frozen_channel(baseline, proposal, 0, fit, fit).supported, "Newly clipped held-out channel was dropped");
    proposal = baseline;
    for (auto &[key, s] : proposal) {
        s.source[0] = 1 - s.source[0];
        s.valid_channels = 6; // An eligibility change must not hide this error.
    }
    const auto contradicted = frozen_channel(baseline, proposal, 0, fit, fit);
    require(!contradicted.supported && contradicted.validation == 64 && !contradicted.missing &&
                !contradicted.newly_clipped && contradicted.correlation < -.99,
            "Candidate eligibility hid contradictory held-out values");
    std::cout << "frozen pair validation positive/missing/clipping/contradiction controls passed\n";
}
void probe(const fs::path &left, const fs::path &right, const fs::path &output, bool branches_only = false) {
    const auto a = read_rgb8(left, 8'000'000), b = read_rgb8(right, 8'000'000);
    const auto hash_a = verification::file_sha256(left), hash_b = verification::file_sha256(right);
    require(!fs::exists(output), "Direct pair probe output already exists");
    require(fs::create_directories(output), "Cannot create direct pair probe output");
    std::ofstream fits(output / "fits.csv"), checks(output / "attempts.csv");
    fits << std::setprecision(17)
         << "radius,component,selected_forward,selected_backward,cost_before,cost_after,improved,g0,g1,g2,g3,g4,g5,g6,"
            "g7,g8\n";
    checks << std::setprecision(17)
           << "radius,mode,geometry_safe,geometry_material,geometry_median,geometry_p95,composition_gate,photo_gate,"
              "channel,frozen_validation,missing,newly_clipped,correlation,median,p95,locked_frozen_gate\n";
    const std::vector<std::string> text{"stitch", left.string(), right.string(), (output / "baseline").string()};
    std::vector<std::string_view> args;
    for (const auto &s : text)
        args.push_back(s);
    std::ostringstream out, err;
    bool observed = false;
    require(run_stitch_pair(
                args, out, err,
                [&](const auto &alignment, const auto &composed) {
                    require(alignment.geometry_supported && composed.composition,
                            "Direct probe requires an image-derived supported baseline and complete RGB union");
                    observed = true;
                    const auto global = alignment.baseline.stages.at(alignment.baseline.final_stage).geometry.candidate;
                    require(bool(global), "Pair baseline lost its image-derived global diagnostic H");
                    RegionalMotionMap motion;
                    if (alignment.selected_candidate)
                        motion = accepted_regional_motion(alignment);
                    else {
                        RegionalGeometrySplit split;
                        split.full_models = {*global, *global};
                        split.partition = 3;
                        const auto same = make_regional_motion(split, a.width, a.height, b.width, b.height);
                        require(bool(same), "Cannot represent the complete global source domain");
                        motion = *same;
                    }
                    if (alignment.selected_candidate)
                        branch_diagnostic(a, b, motion, *composed.composition, output);
                    if (branches_only)
                        return;
                    const auto baseline_samples = indexed(*composed.composition);
                    const std::array<RgbImage, 2> images{a, b};
                    const std::array<SeriesEdge, 1> edges{SeriesEdge{0, 1, true, 0, {}, {}}};
                    const std::array<std::uint8_t, 1> eligible{1};
                    for (const auto radius : {4U, 8U, 12U}) {
                        std::array<Homography, 2> proposed;
                        for (std::size_t k = 0; k < 2; ++k) {
                            SeriesDirectConfig config;
                            config.patches.patch_radius = radius;
                            const std::array<Homography, 2> initial{motion.forward[k], identity_homography};
                            const auto result = refine_series_direct(images, edges, eligible, initial, 1, config);
                            proposed[k] = result.fit.proposed[0];
                            fits << radius << ',' << k << ',' << result.selected_per_direction.at(0) << ','
                                 << result.selected_per_direction.at(1) << ',' << result.fit.initial_cost << ','
                                 << result.fit.final_cost << ',' << result.fit.improved_fit;
                            for (auto value : proposed[k])
                                fits << ',' << value;
                            fits << '\n';
                        }
                        for (unsigned mode : {1U, 2U, 3U}) {
                            if (!alignment.selected_candidate && mode != 3)
                                continue; // One global H stays one global H, not two invented branches.
                            auto candidate = motion;
                            for (std::size_t k = 0; k < 2; ++k)
                                if (mode & (1U << k)) {
                                    candidate.forward[k] = proposed[k];
                                    const auto inverse = invert_homography(proposed[k]);
                                    require(bool(inverse), "Direct proposal produced a singular component");
                                    candidate.inverse[k] = *inverse;
                                }
                            const auto guard = guard_regional_update(a, b, alignment.common, *global, candidate,
                                                                     alignment.baseline_config);
                            const auto rendered = compose_regional_pair(a, b, candidate);
                            require(bool(rendered.composition), "Direct proposal lost complete regional union");
                            const auto &p = *rendered.composition;
                            const auto samples = indexed(p);
                            const auto folder =
                                output / ("radius-" + std::to_string(radius) + "-mode-" + std::to_string(mode));
                            fs::create_directory(folder);
                            write_rgb_png(folder / "diagnostic-composition.png", p.panorama);
                            write_radiometry(folder / "radiometry", p, {});
                            for (std::size_t c = 0; c < 3; ++c) {
                                const auto check = frozen_channel(baseline_samples, samples, c,
                                                                  composed.composition->radiometry.channels[c],
                                                                  p.radiometry.channels[c]);
                                checks << radius << ',' << mode << ',' << guard.safe_update << ','
                                       << guard.material_gain << ',' << guard.median_after << ',' << guard.p95_after
                                       << ',' << rendered.accepted << ',' << p.radiometry.allow_render << ',' << c
                                       << ',' << check.validation << ',' << check.missing << ',' << check.newly_clipped
                                       << ',' << check.correlation << ',' << check.median << ',' << check.p95 << ','
                                       << check.supported << '\n';
                            }
                            finish(checks);
                            std::cout << "radius " << radius << " mode " << mode << " geometry " << guard.safe_update
                                      << " photometry " << p.radiometry.allow_render << std::endl;
                        }
                    }
                }) == 0 &&
                observed && err.str().empty(),
            "Normal image-derived regional baseline failed");
    finish(fits);
    finish(checks);
    require(verification::file_sha256(left) == hash_a && verification::file_sha256(right) == hash_b,
            "Direct pair probe changed original images");
    std::ofstream marker(output / "probe.json");
    marker << "{\"own_cpp_direct_geometry\":true,\"reference_homography_used\":false,\"production_changed\":false,"
              "\"frozen_original_eligible_validation\":true,\"frozen_limits\":true,\"unmasked_fit_prototype\":"
           << (branches_only ? "false" : "true") << ','
           << "\"own_native_branch_counterfactuals\":true,"
              "\"relative_guard_compares_global_not_previous_regional\":true,\"final_panorama_written\":false,"
              "\"source_sha256\":\""
           << hash_a << "\",\"target_sha256\":\"" << hash_b << "\"}\n";
    finish(marker);
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--self-test")
            self_test();
        else if (argc == 5 && std::string_view(argv[1]) == "--branches")
            probe(argv[2], argv[3], argv[4], true);
        else {
            require(argc == 4, "Usage: panorama_probe_pair_direct LEFT.png RIGHT.png NEW_OUTPUT | --self-test");
            probe(argv[1], argv[2], argv[3]);
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
