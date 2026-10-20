#include "panorama/regional_geometry.hpp"
#include "reference_geometry.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
namespace {
using namespace panorama;
void require(bool ok, const char *text) {
    if (!ok)
        throw std::runtime_error(text);
}
template <class F> void rejects(F f) {
    bool yes = false;
    try {
        f();
    } catch (const std::exception &) {
        yes = true;
    }
    require(yes, "Invalid regional comparison input accepted");
}
Point2d projection(const Homography &h, Point2d p) {
    const long double w = static_cast<long double>(h[6]) * p.x + static_cast<long double>(h[7]) * p.y + h[8];
    return {double((static_cast<long double>(h[0]) * p.x + static_cast<long double>(h[1]) * p.y + h[2]) / w),
            double((static_cast<long double>(h[3]) * p.x + static_cast<long double>(h[4]) * p.y + h[5]) / w)};
}
Homography inverse(const Homography &h) {
    return {h[4] * h[8] - h[5] * h[7], h[2] * h[7] - h[1] * h[8], h[1] * h[5] - h[2] * h[4],
            h[5] * h[6] - h[3] * h[8], h[0] * h[8] - h[2] * h[6], h[2] * h[3] - h[0] * h[5],
            h[3] * h[7] - h[4] * h[6], h[1] * h[6] - h[0] * h[7], h[0] * h[4] - h[1] * h[3]};
}
double error(const Homography &h, const PointPair &p) {
    const auto q = projection(h, p.left), b = projection(inverse(h), p.right);
    return std::max(std::hypot(q.x - p.right.x, q.y - p.right.y), std::hypot(b.x - p.left.x, b.y - p.left.y));
}
struct Fixture {
    std::vector<PointPair> points;
    std::vector<std::uint8_t> support;
};
Fixture fixture(bool local = false) {
    Fixture f;
    const Homography h =
        local ? Homography{1, 0, 4, 0, 1, 3, 0, 0, 1} : Homography{1.02, .03, 6, -.02, .99, 10, .0001, -.0001, 1};
    for (double y = 32; y <= 448; y += 32)
        for (double x = 32; x <= 608; x += 32) {
            const Point2d p{x, y};
            auto q = projection(h, p);
            if (local && y >= 360)
                q.x += 2.4;
            f.points.push_back({p, q});
            f.support.push_back(1);
        }
    return f;
}
const RegionalGeometrySplit &bottom(const RegionalGeometryAudit &r, bool target = false) {
    const auto it = std::find_if(r.splits.begin(), r.splits.end(), [&](const auto &s) {
        return s.target_partition == target && s.omission == SpatialOmission::row && s.partition == 3;
    });
    require(it != r.splits.end(), "Predeclared source bottom partition missing");
    return *it;
}
void account(const RegionalGeometryAudit &r, const Fixture &f, bool qr) {
    for (std::size_t round = 0; round < 4; ++round) {
        std::vector<std::uint8_t> used(f.points.size());
        for (auto i : r.global_training[round]) {
            require(f.support[i] && !used[i], "Global fitting duplicated data");
            ++used[i];
        }
        for (auto i : r.global_validation[round]) {
            require(f.support[i] && !used[i], "Global validation leaked into fitting");
            ++used[i];
        }
        require(used == f.support, "Global crossfit lost original support");
    }
    for (const auto &split : r.splits) {
        std::vector<std::uint8_t> members(f.points.size());
        for (const auto &region : split.members)
            for (auto i : region) {
                require(f.support[i] && !members[i], "Region duplicated/introduced support");
                ++members[i];
            }
        require(members == f.support, "Regions pruned support");
        for (std::size_t round = 0; round < 4; ++round) {
            const auto &fold = split.crossfit[round];
            require(fold.target_checkerboard == (round >= 2) && fold.test_phase == round % 2,
                    "Crossfit coordinate system/phase lost");
            std::vector<std::size_t> train, val;
            for (std::size_t region = 0; region < 2; ++region) {
                train.insert(train.end(), fold.training[region].begin(), fold.training[region].end());
                val.insert(val.end(), fold.validation[region].begin(), fold.validation[region].end());
            }
            std::sort(train.begin(), train.end());
            std::sort(val.begin(), val.end());
            require(train == r.global_training[round] && val == r.global_validation[round],
                    "Global/regional comparisons used different samples");
            if (!fold.measured)
                continue;
            for (std::size_t region = 0; region < 2; ++region) {
                require(fold.models[region] && fold.validation[region].size() == fold.global_errors[region].size() &&
                            fold.validation[region].size() == fold.regional_errors[region].size(),
                        "Regional validation dimensions differ");
                std::vector<reference::PlanarPair> data;
                for (auto i : fold.training[region]) {
                    const auto &p = f.points[i];
                    data.push_back({p.left.x, p.left.y, p.right.x, p.right.y});
                }
                const auto oracle = qr ? reference::qr_homography(data) : std::optional<reference::Matrix3>{};
                if (qr)
                    require(bool(oracle), "Independent QR rejected an exact crossfit");
                std::vector<double> errors;
                double cost = 0;
                for (std::size_t j = 0; j < fold.validation[region].size(); ++j) {
                    const auto &p = f.points[fold.validation[region][j]];
                    const double before = error(*r.global_cv_models[round], p), after = error(*fold.models[region], p);
                    require(std::abs(before - fold.global_errors[region][j]) < 1e-8 &&
                                std::abs(after - fold.regional_errors[region][j]) < 1e-8,
                            "Crossfit residual differs from independent adjugate projection");
                    if (qr) {
                        const auto a = projection(*oracle, p.left), b = projection(*fold.models[region], p.left);
                        require(std::hypot(a.x - b.x, a.y - b.y) < 1e-7,
                                "Regional DLT differs from independent Householder QR");
                    }
                    errors.push_back(after);
                    cost += after <= 1.5 ? .5 * after * after : 1.5 * (after - .75);
                }
                std::sort(errors.begin(), errors.end());
                const auto &s = fold.regional_stats[region];
                require(s.samples == errors.size() &&
                            std::abs(s.median - errors[std::size_t(.5 * (errors.size() - 1))]) < 1e-8 &&
                            std::abs(s.p95 - errors[std::size_t(.95 * (errors.size() - 1))]) < 1e-8 &&
                            std::abs(s.mean_huber_cost - cost / errors.size()) < 1e-8,
                        "Regional residual summary is inconsistent");
            }
        }
    }
}
void exact() {
    const auto f = fixture();
    const auto r = audit_regional_geometry(f.points, f.support, 640, 480, 720, 540);
    require(r.measured && r.splits.size() == 48 && r.conditional_gains == 0 && r.fit_attempts <= 485,
            "Exact one-model data invented a useful regional split or exceeded budget");
    const auto &s = bottom(r);
    require(s.measured && !s.conditional_gain, "Exact bottom split was lost or falsely improved");
    account(r, f, true);
}
void two_models() {
    const auto f = fixture(true);
    const auto r = audit_regional_geometry(f.points, f.support, 640, 480, 720, 540);
    const auto &s = bottom(r);
    require(s.measured && s.conditional_gain && s.dominant_region == 0,
            "Coherent second motion was not supported in both checkerboards");
    require(s.full_footprint_supported[0] && s.full_footprint_supported[1],
            "Exact translations acquired invalid full footprints");
    for (const auto &fold : s.crossfit)
        for (const auto &stats : fold.regional_stats)
            require(stats.p95 < 1e-7, "Exact regional model failed excluded points");
    account(r, f, false);
}
void noise() {
    auto f = fixture();
    for (std::size_t i = 0; i < f.points.size(); ++i) {
        f.points[i].right.x += .1 * std::sin(.7 * i);
        f.points[i].right.y += .1 * std::cos(.3 * i);
    }
    const auto r = audit_regional_geometry(f.points, f.support, 640, 480, 720, 540);
    require(r.measured && r.conditional_gains == 0, "Small bounded noise became evidence for two motions");
    account(r, f, false);
    auto c = RegionalGeometryConfig{};
    c.point_policy = RegionalPointPolicy::geometry_and_spatial;
    const auto spatial = audit_regional_geometry(f.points, f.support, 640, 480, 720, 540, c);
    require(spatial.measured && spatial.conditional_gains == 0,
            "Geometry/spatial policy invented a motion from small noise");
}
void local_regression() {
    auto f = fixture(true);
    const auto point = std::find_if(f.points.begin(), f.points.end(),
                                    [](const auto &p) { return p.left.x == 320 && p.left.y == 352; });
    require(point != f.points.end(), "Missing local-regression control observation");
    point->right.x += 1.5;
    const auto r = audit_regional_geometry(f.points, f.support, 640, 480, 720, 540);
    const auto &s = bottom(r);
    require(s.measured && !s.conditional_gain, "An aggregate regional improvement concealed a local point regression");
    require(std::any_of(s.crossfit.begin(), s.crossfit.end(),
                        [](const auto &v) { return v.large_point_regressions[0] > 0 && !v.safe; }),
            "Local-regression guard was not exercised");
}
Fixture perturbed(std::initializer_list<Point2d> locations, double delta) {
    auto f = fixture(true);
    for (auto where : locations) {
        const auto point = std::find_if(f.points.begin(), f.points.end(),
                                        [&](const auto &p) { return p.left.x == where.x && p.left.y == where.y; });
        require(point != f.points.end(), "Missing spatial-policy control point");
        point->right.x += delta;
    }
    return f;
}
RegionalGeometryAudit spatial_policy(const Fixture &f) {
    auto c = RegionalGeometryConfig{};
    c.point_policy = RegionalPointPolicy::geometry_and_spatial;
    return audit_regional_geometry(f.points, f.support, 640, 480, 720, 540, c);
}
void isolated() {
    const auto f = perturbed({{320, 352}}, 1.5);
    const auto r = spatial_policy(f);
    const auto &s = bottom(r);
    require(s.measured && s.conditional_gain,
            "An isolated sub-threshold fluctuation blocked otherwise supported geometry");
    require(std::any_of(s.crossfit.begin(), s.crossfit.end(),
                        [](const auto &v) {
                            return v.large_point_regressions[0] > 0 && v.critical_point_regressions[0] == 0 &&
                                   v.largest_regression_cluster < 3 && v.safe;
                        }),
            "Isolated-noise exception did not exercise point versus cluster distinction");
    require(RegionalGeometryConfig{}.point_policy == RegionalPointPolicy::strict_observation,
            "Experimental policy silently became the default");
}
void critical() {
    const auto f = perturbed({{320, 352}}, 3);
    const auto r = spatial_policy(f);
    const auto &s = bottom(r);
    require(s.measured && !s.conditional_gain, "A new geometric outlier was hidden by average regional gain");
    require(std::any_of(s.crossfit.begin(), s.crossfit.end(),
                        [](const auto &v) { return v.critical_point_regressions[0] > 0 && !v.safe; }),
            "Native 2.5px critical-regression rule was not exercised");
}
void coherent() {
    const auto f = perturbed({{320, 352}, {352, 352}, {320, 320}, {352, 320}}, 1.5);
    const auto r = spatial_policy(f);
    const auto &s = bottom(r);
    require(s.measured && !s.conditional_gain, "A coherent group of sub-threshold regressions was averaged away");
    require(std::any_of(s.crossfit.begin(), s.crossfit.end(),
                        [](const auto &v) { return v.largest_regression_cluster >= 3 && !v.safe; }),
            "Spatial cluster veto was not exercised");
}
void row_boundary() {
    const auto f = perturbed({{608, 224}, {32, 256}, {64, 256}}, 1.5);
    const auto r = spatial_policy(f);
    const auto &s = bottom(r);
    require(s.measured && s.conditional_gain, "Spatial cluster wrapped between opposite ends of adjacent grid rows");
    require(std::any_of(s.crossfit.begin(), s.crossfit.end(),
                        [](const auto &v) {
                            return v.large_point_regressions[0] >= 3 && v.largest_regression_cluster < 3 && v.safe;
                        }),
            "Row-boundary control did not create disconnected regression cells");
}
void oracle() {
    auto f = fixture();
    for (std::size_t i = 0; i < f.support.size(); i += 11)
        f.support[i] = 0;
    const auto saved = f.support;
    const auto r = audit_regional_geometry(f.points, f.support, 640, 480, 720, 540);
    require(r.measured && f.support == saved &&
                r.selected_points == std::size_t(std::count(saved.begin(), saved.end(), std::uint8_t(1))),
            "Conditional comparison changed its original support selection");
    account(r, f, true);
}
void order() {
    auto f = fixture(true);
    const auto original = audit_regional_geometry(f.points, f.support, 640, 480, 720, 540);
    std::rotate(f.points.begin(), f.points.begin() + 73, f.points.end());
    const auto shuffled = audit_regional_geometry(f.points, f.support, 640, 480, 720, 540);
    require(bottom(shuffled).conditional_gain && shuffled.conditional_gains == original.conditional_gains,
            "Input row ordering changed regional evidence");
    for (auto &p : f.points)
        std::swap(p.left, p.right);
    const auto reverse = audit_regional_geometry(f.points, f.support, 720, 540, 640, 480);
    require(bottom(reverse, true).conditional_gain, "Reversing views lost the same exact two-motion evidence");
}
void unknown() {
    auto f = fixture();
    std::fill(f.support.begin(), f.support.end(), 0);
    auto r = audit_regional_geometry(f.points, f.support, 640, 480, 720, 540);
    require(!r.measured && !r.full_model && r.conditional_gains == 0 && r.status == "insufficient_support",
            "No data became positive regional evidence");
    f.points.clear();
    f.support.clear();
    for (double y = 2; y <= 26; y += 4)
        for (double x = 2; x <= 38; x += 6) {
            f.points.push_back({{x, y}, {x, y}});
            f.support.push_back(1);
        }
    r = audit_regional_geometry(f.points, f.support, 320, 240, 320, 240);
    require(!r.measured && r.full_model && r.conditional_gains == 0 && r.status == "global_crossfit_unavailable",
            "One checkerboard phase was mistaken for independent crossfit support");
    f.points.clear();
    f.support.clear();
    for (std::size_t i = 0; i < 1100; ++i) {
        const Point2d p{20. + 12 * (i % 50), 20. + 16 * (i / 50)};
        f.points.push_back({p, {p.x + 4, p.y + 3}});
        f.support.push_back(1);
    }
    r = audit_regional_geometry(f.points, f.support, 640, 480, 720, 540);
    require(!r.measured && !r.full_model && r.fit_attempts == 0 && r.selected_points == 1100 &&
                r.status == "selected_support_budget_exceeded",
            "Conditional audit silently clipped support to the primitive's 1000-point cap");
}
void invalid() {
    const auto f = fixture();
    rejects([&] { (void)audit_regional_geometry(f.points, std::span(f.support).first(3), 640, 480, 720, 540); });
    auto bad = f;
    bad.support[0] = 2;
    rejects([&] { (void)audit_regional_geometry(bad.points, bad.support, 640, 480, 720, 540); });
    bad = f;
    bad.points[0].left.x = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { (void)audit_regional_geometry(bad.points, bad.support, 640, 480, 720, 540); });
    auto c = RegionalGeometryConfig{};
    c.maximum_fits = 484;
    rejects([&] { (void)audit_regional_geometry(f.points, f.support, 640, 480, 720, 540, c); });
    c = {};
    c.count_dominance = 1;
    rejects([&] { (void)audit_regional_geometry(f.points, f.support, 640, 480, 720, 540, c); });
    c = {};
    c.minimum_cost_gain = 0;
    rejects([&] { (void)audit_regional_geometry(f.points, f.support, 640, 480, 720, 540, c); });
    rejects([&] { (void)audit_regional_geometry(f.points, f.support, 1, 480, 720, 540); });
    c = {};
    c.point_policy = static_cast<RegionalPointPolicy>(99);
    rejects([&] { (void)audit_regional_geometry(f.points, f.support, 640, 480, 720, 540, c); });
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Expected regional test group");
        const std::string_view name = argv[1];
        if (name == "exact")
            exact();
        else if (name == "two_models")
            two_models();
        else if (name == "noise")
            noise();
        else if (name == "local_regression")
            local_regression();
        else if (name == "isolated")
            isolated();
        else if (name == "critical")
            critical();
        else if (name == "coherent")
            coherent();
        else if (name == "row_boundary")
            row_boundary();
        else if (name == "oracle")
            oracle();
        else if (name == "order")
            order();
        else if (name == "unknown")
            unknown();
        else if (name == "invalid")
            invalid();
        else
            throw std::invalid_argument("Unknown regional test group");
        std::cout << "regional_geometry." << name << " passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
