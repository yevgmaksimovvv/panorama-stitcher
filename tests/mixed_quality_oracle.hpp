#pragma once
#include "panorama/native_image_geometry_io.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace verification::mixed {
using namespace panorama;
struct Capture { int x, y, quality; };
using Captures = std::array<Capture, 5>;
constexpr Captures stressed{{{16, 0, 70}, {0, 0, 0}, {32, 0, 10}, {8, 8, 95}, {24, 8, 40}}};
constexpr auto mild = [] {
    auto crops = stressed;
    constexpr int qualities[]{95, 0, 91, 99, 93};
    for (std::size_t i = 0; i < crops.size(); ++i) crops[i].quality = qualities[i];
    return crops;
}();
inline void require(bool value, const char *why) { if (!value) throw std::runtime_error(why); }
inline double quantile(std::vector<double> values, double fraction) {
    require(!values.empty(), "Empty independent geometry sample");
    std::sort(values.begin(), values.end());
    return values[std::size_t(fraction * (values.size() - 1))];
}
enum class Expect { supported, compression, shift };

// Only the crop offsets determine the true correspondence. Count every eligible
// query in the denominator, even when it yielded no measurable displacement.
inline void check_pairs(std::ostream &out, std::string_view stage, const NativeImageGeometryAudit &audit,
                        const Captures &crops, Expect expected) {
    const auto &c = audit.configuration;
    require(audit.processing_completed && audit.pairs.size() == 10, "Incomplete five-crop geometry audit");
    bool seen[5][5]{};
    for (std::size_t i = 0; i < audit.pairs.size(); ++i) {
        const auto &p = audit.pairs[i];
        require(p.first < p.second && p.second < crops.size() && !seen[p.first][p.second] &&
                    p.required && p.assessable, "Missing or duplicate required crop pair");
        seen[p.first][p.second] = true;
        std::vector<double> predictions, matches, drifts;
        for (const auto &o : audit.observations) {
            if (o.pair != i || !o.eligible) continue;
            const auto &a = crops.at(o.source), &b = crops.at(o.target);
            const auto error = [&](Point2d q) {
                return std::hypot(q.x - o.source_point.x - a.x + b.x, q.y - o.source_point.y - a.y + b.y);
            };
            predictions.push_back(error(o.predicted));
            if (!o.match_valid) continue;
            matches.push_back(error(o.matched));
            drifts.push_back(o.symmetric_drift);
        }
        require(predictions.size() == p.eligible && matches.size() == p.matched &&
                    matches.size() >= c.minimum_matches && quantile(drifts, .95) == p.p95_drift,
                "Pair counts or p95 disagree with local observations");
        const auto fraction = double(matches.size()) / predictions.size();
        const auto predicted = quantile(predictions, .95), measured = quantile(matches, .95);
        out << stage << ',' << p.first << ',' << p.second << ',' << p.supported << ',' << predictions.size()
            << ',' << matches.size() << ',' << fraction << ',' << p.largest_failure_cluster << ',' << p.p95_drift
            << ',' << predicted << ',' << measured << '\n';
        const bool affected = p.first == 2 || p.second == 2;
        if (affected && expected == Expect::shift) {
            require(!p.supported && p.median_drift > c.maximum_median_drift && p.p95_drift > c.maximum_p95_drift &&
                        std::abs(predicted - 3) < 1e-8 && measured <= c.maximum_p95_drift,
                    "Injected displacement was not measured on a required pair");
        } else {
            require(predicted <= c.maximum_p95_drift, "Pair mapping disagrees with known crop translation");
            if (expected != Expect::compression)
                require(p.supported && measured <= c.maximum_p95_drift, "Local matches disagree with crop translation");
            else if (affected)
                require(!p.supported && fraction < c.minimum_match_fraction &&
                            p.largest_failure_cluster > c.maximum_failure_cluster,
                        "Expected measured loss of local support on all four heavily compressed pairs");
        }
    }
    require(audit.image_alignment_supported == (expected == Expect::supported),
            "Unexpected original-image geometry decision");
}

inline void check_geometry(const std::filesystem::path &root, std::span<const RgbImage> images,
                           const Captures &crops, const NativeImageGeometryAudit &selected, Expect expected) {
    std::ofstream out(root / "pair-oracle.csv");
    out << std::setprecision(17)
        << "stage,first,second,supported,eligible,matched,fraction,largest_failure_cluster,native_p95_px,"
           "predicted_vs_crop_p95_px,matched_vs_crop_p95_px\n";
    check_pairs(out, "selected", selected, crops, expected);
    // These controls run after the automatic pipeline. Neither the exact poses
    // nor the deliberately displaced ones are used for fitting or publication.
    std::vector<Homography> poses;
    std::vector<NativeGeometryPair> pairs;
    for (std::size_t i = 0; i < crops.size(); ++i) {
        auto h = identity_homography;
        h[2] = crops[i].x;
        h[5] = crops[i].y;
        poses.push_back(h);
        for (std::size_t j = i + 1; j < crops.size(); ++j) pairs.push_back({i, j, true});
    }
    const auto &config = selected.configuration;
    const auto exact = audit_native_image_geometry(images, poses, pairs, config);
    write_native_image_geometry(root / "exact-geometry", images, poses, exact, config, false);
    check_pairs(out, "exact", exact, crops, expected);
    if (expected == Expect::supported) {
        poses[2][2] += 3;
        const auto shifted = audit_native_image_geometry(images, poses, pairs, config, {}, {}, {},
                                                          exact.sampling_reference_poses);
        write_native_image_geometry(root / "shifted-geometry", images, poses, shifted, config, false);
        check_pairs(out, "shifted", shifted, crops, Expect::shift);
    }
    out.close();
    require(bool(out), "Could not save mixed-quality pair measurements");
}
} // namespace verification::mixed
