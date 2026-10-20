#include "panorama/spatial_geometry.hpp"
#include "reference_geometry.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
namespace {
using namespace panorama;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
    bool rejected = false;
    try {
        f();
    } catch (const std::exception &) {
        rejected = true;
    }
    require(rejected, "Invalid spatial audit input accepted");
}
struct Fixture {
    std::vector<PointPair> points;
    std::vector<std::uint8_t> support;
};
Point2d independent_projection(const Homography &h, Point2d p) {
    const long double w = static_cast<long double>(h[6]) * p.x + static_cast<long double>(h[7]) * p.y + h[8];
    return {double((static_cast<long double>(h[0]) * p.x + static_cast<long double>(h[1]) * p.y + h[2]) / w),
            double((static_cast<long double>(h[3]) * p.x + static_cast<long double>(h[4]) * p.y + h[5]) / w)};
}
Homography independent_inverse(const Homography &h) {
    return {h[4] * h[8] - h[5] * h[7], h[2] * h[7] - h[1] * h[8], h[1] * h[5] - h[2] * h[4],
            h[5] * h[6] - h[3] * h[8], h[0] * h[8] - h[2] * h[6], h[2] * h[3] - h[0] * h[5],
            h[3] * h[7] - h[4] * h[6], h[1] * h[6] - h[0] * h[7], h[0] * h[4] - h[1] * h[3]};
}
Fixture fixture(bool local = false) {
    Fixture f;
    const Homography h =
        local ? Homography{1, 0, 4, 0, 1, 3, 0, 0, 1} : Homography{1.02, .03, 6, -.02, .99, 10, .0001, -.0001, 1};
    for (std::size_t y = 32; y <= 448; y += 32)
        // Dense enough for >=4 held-out points in every intended source AND
        // target cell. Sparse/unevaluable omissions have a separate test.
        for (std::size_t x = 32; x <= 608; x += 32) {
            const Point2d p{double(x), double(y)};
            auto q = independent_projection(h, p);
            if (local && y >= 360)
                q.x += 2.4;
            f.points.push_back({p, q});
            f.support.push_back(1);
        }
    return f;
}
void exact() {
    const auto f = fixture();
    const auto r = audit_spatial_geometry(f.points, f.support, 640, 480, 720, 540);
    require(r.measured && r.full_model && r.folds.size() == 48 && r.measured_fits == 48,
            "Complete exact spatial control lost a planned fold");
    require(r.full_fit_p95 < 1e-7 && r.worst_heldout_drift_p95 < 1e-7, "Exact homography manufactured spatial drift");
    std::size_t extrapolated = 0;
    for (const auto &fold : r.folds) {
        require(fold.measured && fold.training_p95 < 1e-7 && fold.heldout_fit_p95 < 1e-7,
                "Exact omitted group is inaccurate");
        require(fold.heldout_indices.size() == fold.heldout_model_drift.size() &&
                    fold.heldout_indices.size() == fold.outside_training_bbox.size(),
                "Fold evidence dimensions differ");
        extrapolated +=
            std::count(fold.outside_training_bbox.begin(), fold.outside_training_bbox.end(), std::uint8_t(1));
    }
    require(extrapolated > 0, "Omitted edge rows silently became interpolation");
    auto inverse = f;
    for (auto &p : inverse.points)
        std::swap(p.left, p.right);
    const auto back = audit_spatial_geometry(inverse.points, inverse.support, 720, 540, 640, 480);
    require(back.measured_fits == r.measured_fits && back.worst_heldout_drift_p95 < 1e-7,
            "Reverse coordinate system audit failed");
    for (const auto &fold : r.folds) {
        const auto reverse = std::find_if(back.folds.begin(), back.folds.end(), [&](const auto &q) {
            return q.target_partition != fold.target_partition && q.omission == fold.omission &&
                   q.partition == fold.partition;
        });
        require(reverse != back.folds.end() && reverse->heldout_indices == fold.heldout_indices &&
                    reverse->training_indices == fold.training_indices,
                "Row/column omission changed physical samples on reversal");
    }
}
void oracle() {
    auto f = fixture();
    for (std::size_t i = 0; i < f.support.size(); i += 7)
        f.support[i] = 0;
    const auto saved = f.support;
    const auto r = audit_spatial_geometry(f.points, f.support, 640, 480, 720, 540);
    require(r.measured && f.support == saved, "Spatial audit mutated the selected support");
    for (const auto &fold : r.folds) {
        std::vector<reference::PlanarPair> points;
        std::vector<std::uint8_t> used(f.points.size());
        for (auto i : fold.training_indices) {
            require(i < f.points.size() && f.support[i] && !used[i], "Training fold duplicated or invented support");
            ++used[i];
            const auto &p = f.points[i];
            points.push_back({p.left.x, p.left.y, p.right.x, p.right.y});
        }
        for (auto i : fold.heldout_indices) {
            require(i < f.points.size() && f.support[i] && !used[i], "Held-out sample leaked into fitting");
            ++used[i];
        }
        require(used == f.support, "Omission lost original selected samples");
        if (!fold.measured)
            continue;
        const auto expected = reference::qr_homography(points);
        require(bool(expected) && bool(fold.model), "Independent QR rejected an exact omission");
        const auto audit = reference::alignment_audit_oracle(points, fold.model, 640, 480, 720, 540);
        require(std::abs(audit.hull_left - fold.training_hull_source) < 1e-12 &&
                    std::abs(audit.hull_right - fold.training_hull_target) < 1e-12,
                "Training coverage differs from gift-wrapping oracle");
        for (auto i : fold.heldout_indices) {
            const auto p = independent_projection(*expected, f.points[i].left),
                       q = independent_projection(*fold.model, f.points[i].left);
            require(std::hypot(p.x - q.x, p.y - q.y) < 1e-7, "Spatial DLT differs from independent Householder QR");
        }
    }
    for (std::size_t i = 0; i < f.points.size(); ++i)
        if (!f.support[i])
            require(r.point_measurements[i] == 0 && r.point_maximum_drift[i] == -1,
                    "Unused support was painted as a measured zero-drift point");
}
void localized() {
    const auto f = fixture(true);
    const auto r = audit_spatial_geometry(f.points, f.support, 640, 480, 720, 540);
    require(r.measured && r.full_fit_p95 < 2.5, "Two-motion control is not inside the original broad residual bound");
    const auto found = std::find_if(r.folds.begin(), r.folds.end(), [](const auto &v) {
        return !v.target_partition && v.omission == SpatialOmission::row && v.partition == 3;
    });
    require(found != r.folds.end() && found->measured && found->training_p95 < 1e-7,
            "Omitting the changed strip did not recover the exact other motion");
    require(found->heldout_fit_p95 > 2.39 && found->heldout_fit_p95 < 2.41 && found->drift_p95 > 1,
            "Spatial omission hid the coherent local discrepancy");
    require(std::all_of(found->outside_training_bbox.begin(), found->outside_training_bbox.end(),
                        [](auto v) { return v == 1; }),
            "Leave-row-out extrapolation was not reported");
    require(r.status == "relative_spatial_sensitivity_only",
            "Diagnostic sensitivity became an automatic acceptance/class label");
}
void noisy() {
    auto f = fixture();
    for (std::size_t i = 0; i < f.points.size(); ++i) {
        f.points[i].right.x += .1 * std::sin(.7 * i);
        f.points[i].right.y += .1 * std::cos(.3 * i);
    }
    const auto r = audit_spatial_geometry(f.points, f.support, 640, 480, 720, 540);
    require(r.measured && r.measured_fits >= 32 && r.worst_heldout_drift_p95 < .5,
            "Small bounded coordinate perturbations became a large spatial sensitivity");
    const auto full_inverse = independent_inverse(*r.full_model);
    for (const auto &fold : r.folds) {
        if (!fold.measured)
            continue;
        const auto inverse = independent_inverse(*fold.model);
        std::vector<double> expected;
        for (std::size_t j = 0; j < fold.heldout_indices.size(); ++j) {
            const auto &p = f.points[fold.heldout_indices[j]];
            const auto a = independent_projection(*r.full_model, p.left),
                       b = independent_projection(*fold.model, p.left),
                       c = independent_projection(full_inverse, p.right), d = independent_projection(inverse, p.right);
            const double drift = std::max(std::hypot(a.x - b.x, a.y - b.y), std::hypot(c.x - d.x, c.y - d.y));
            const double fit_error =
                std::max(std::hypot(b.x - p.right.x, b.y - p.right.y), std::hypot(d.x - p.left.x, d.y - p.left.y));
            require(std::abs(drift - fold.heldout_model_drift[j]) < 1e-8 &&
                        std::abs(fit_error - fold.heldout_fit_error[j]) < 1e-8,
                    "Spatial drift/residual differs from independent adjugate projections");
            expected.push_back(drift);
        }
        std::sort(expected.begin(), expected.end());
        require(std::abs(expected[std::size_t(.95 * (expected.size() - 1))] - fold.drift_p95) < 1e-8,
                "Spatial p95 is not the documented floor(0.95*(N-1)) observation");
    }
}
void unknown() {
    auto f = fixture();
    std::fill(f.support.begin(), f.support.end(), 0);
    auto r = audit_spatial_geometry(f.points, f.support, 640, 480, 720, 540);
    require(!r.measured && !r.full_model && r.status == "insufficient_support" && r.worst_heldout_drift_p95 == -1,
            "No support became a positive spatial assessment");
    f.points.clear();
    f.support.clear();
    for (std::size_t i = 0; i < 16; ++i) {
        f.points.push_back({{20. + 16 * i, 100}, {24. + 16 * i, 103}});
        f.support.push_back(1);
    }
    r = audit_spatial_geometry(f.points, f.support, 640, 480, 720, 540);
    require(!r.measured && !r.full_model && r.status == "rank_deficient_full_fit",
            "Collinear support acquired a full model");
    f = fixture();
    f.points.resize(8);
    f.support.resize(8);
    for (std::size_t i = 0; i < 8; ++i) {
        const Point2d p{40. + 160 * (i % 4), 60. + 300 * (i / 4)};
        f.points[i] = {p, {p.x + 4, p.y + 3}};
    }
    r = audit_spatial_geometry(f.points, f.support, 640, 480, 720, 540);
    require(!r.measured && r.full_model && r.status == "insufficient_spatial_resampling" &&
                r.worst_heldout_drift_p95 == -1,
            "A full fit without evaluable omissions became independently checked");
    f.points.clear();
    f.support.clear();
    for (std::size_t i = 0; i < 1100; ++i) {
        const Point2d p{20. + 12 * (i % 50), 20. + 16 * (i / 50)};
        f.points.push_back({p, {p.x + 4, p.y + 3}});
        f.support.push_back(1);
    }
    r = audit_spatial_geometry(f.points, f.support, 640, 480, 720, 540);
    require(!r.measured && !r.full_model && r.selected_points == 1100 && r.status == "selected_support_budget_exceeded",
            "DLT support cap was bypassed or oversized input silently pruned");
}
void invalid() {
    const auto f = fixture();
    rejects([&] { (void)audit_spatial_geometry(f.points, std::span(f.support).first(2), 640, 480, 720, 540); });
    auto bad = f;
    bad.support[0] = 2;
    rejects([&] { (void)audit_spatial_geometry(bad.points, bad.support, 640, 480, 720, 540); });
    bad = f;
    bad.points[0].left.x = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { (void)audit_spatial_geometry(bad.points, bad.support, 640, 480, 720, 540); });
    bad = f;
    bad.points[0].right.x = 720;
    rejects([&] { (void)audit_spatial_geometry(bad.points, bad.support, 640, 480, 720, 540); });
    for (auto config : {SpatialGeometryConfig{8, 8}, SpatialGeometryConfig{4, 4, 1}})
        rejects([&] { (void)audit_spatial_geometry(f.points, f.support, 640, 480, 720, 540, config); });
    rejects([&] { (void)audit_spatial_geometry(f.points, f.support, 1, 480, 720, 540); });
    rejects([&] { (void)audit_spatial_geometry(f.points, f.support, 640, 480, 5000, 5000); });
    for (double coefficient : {1. / 320, 1. / 640.1}) {
        Fixture small;
        const Homography h{1, 0, 0, 0, 1, 0, -coefficient, 0, 1};
        for (double y : {32, 64, 96, 128, 160})
            for (double x : {32, 64, 96, 128, 160}) {
                const Point2d p{x, y};
                small.points.push_back({p, independent_projection(h, p)});
                small.support.push_back(1);
            }
        const auto r = audit_spatial_geometry(small.points, small.support, 640, 480, 720, 540);
        require(!r.measured && !r.full_model && r.status == "unsupported_full_footprint",
                "A projective pole or excessive finite footprint became an available audit");
    }
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Expected spatial audit test name");
        const std::string_view name = argv[1];
        if (name == "exact")
            exact();
        else if (name == "oracle")
            oracle();
        else if (name == "localized")
            localized();
        else if (name == "noisy")
            noisy();
        else if (name == "unknown")
            unknown();
        else if (name == "invalid")
            invalid();
        else
            throw std::invalid_argument("Unknown spatial audit test");
        std::cout << "spatial_geometry." << name << " passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
