#include "native_probe_io.hpp"
#include "reference_camera_projection.hpp"

#include <algorithm>
#include <iomanip>
#include <iostream>

namespace {
using namespace panorama;
using namespace verification::native_io;
using Vector = std::array<long double, 2>;

struct Kernel {
    Vector centre, shift;
};
struct SensorField {
    long double radius = 0;
    std::size_t declared_controls = 0;
    std::vector<Kernel> kernels;
};
struct Value {
    Vector point;
    std::array<long double, 4> jacobian{1, 0, 0, 1};
};
Value evaluate(const SensorField &field, Vector p) {
    Value result{p};
    for (const auto &k : field.kernels) {
        const long double x = p[0] - k.centre[0], y = p[1] - k.centre[1];
        const long double t = std::hypot(x, y) / field.radius;
        if (t >= 1)
            continue;
        const auto remaining = 1 - t;
        const auto cubic = remaining * remaining * remaining;
        const auto value = cubic * remaining * (4*t + 1);
        const auto gradient = -20 * cubic / (field.radius * field.radius);
        for (std::size_t c = 0; c < 2; ++c) {
            result.point[c] += value * k.shift[c];
            result.jacobian[2*c] += gradient * x * k.shift[c];
            result.jacobian[2*c+1] += gradient * y * k.shift[c];
        }
    }
    return result;
}
Vector inverse(const SensorField &field, Vector target) {
    auto p = target;
    for (unsigned i = 0; i < 40; ++i) {
        const auto value = evaluate(field, p);
        const auto dx = value.point[0] - target[0], dy = value.point[1] - target[1];
        const auto error = std::hypot(dx, dy);
        if (error < 1e-13L)
            return p;
        const auto &[a,b,c,d] = value.jacobian;
        const auto det = a*d - b*c;
        require(det > 0, "Oracle found a nonpositive sensor Jacobian");
        const Vector step{(d*dx-b*dy)/det, (a*dy-c*dx)/det};
        bool moved = false;
        for (long double scale = 1; scale >= 1.L/4096; scale /= 2) {
            const Vector candidate{p[0]-scale*step[0], p[1]-scale*step[1]};
            const auto q = evaluate(field, candidate).point;
            if (std::hypot(q[0]-target[0], q[1]-target[1]) < error) {
                p = candidate;
                moved = true;
                break;
            }
        }
        require(moved, "Independent sensor inverse step did not descend");
    }
    throw std::runtime_error("Independent sensor inverse did not converge");
}
bool acquired(Point2d p, const PinholeIntrinsics &k) {
    return p.x >= -.5 && p.y >= -.5 && p.x <= k.width-.5 && p.y <= k.height-.5;
}
Vector to_unit(Point2d p, const PinholeIntrinsics &k) {
    return {(p.x+.5L)/k.width, (p.y+.5L)/k.height};
}
Point2d to_pixels(Vector u, const PinholeIntrinsics &k) {
    return {double(u[0]*k.width-.5L), double(u[1]*k.height-.5L)};
}
std::optional<Point2d> projection(std::span<const RotationCamera> cameras, std::span<const SensorField> fields,
                                  std::size_t from, std::size_t to, Point2d p) {
    const auto &a = cameras[from].intrinsics(), &b = cameras[to].intrinsics();
    const auto start = fields.empty() ? p : to_pixels(evaluate(fields[from], to_unit(p,a)).point, a);
    const auto q = verification::try_reference_camera_projection(cameras[from], cameras[to], start);
    require(acquired(start,a), "Reference source field moved a point outside its physical aperture");
    if (!q || !acquired(*q,b))
        return std::nullopt;
    return fields.empty() ? *q : to_pixels(inverse(fields[to], to_unit(*q,b)), b);
}
double distance(Point2d a, Point2d b) {
    return std::hypot(a.x-b.x, a.y-b.y);
}
double quantile(std::vector<double> &v, unsigned percentile) {
    if (v.empty())
        return -1;
    std::sort(v.begin(), v.end());
    return v[(v.size()-1)*percentile/100];
}
} // namespace

int main(int argc, char **argv) try {
    require(argc == 3, "Supply BASELINE_NATIVE_AUDIT SENSOR_REVIEW");
    const fs::path old(argv[1]), review(argv[2]), updated = review / "native-audit";
    const auto table = camera_csv(old / "source-cameras.csv", 17);
    require(table.rows == camera_csv(updated / "source-cameras.csv", 17).rows, "Rigid cameras changed");
    for (const auto &[file, columns] : {std::pair{"sources.csv", 4}, {"poses.csv", 10},
            {"sampling-poses.csv", 10}, {"config.csv", 15}, {"search-support.csv", 5}})
        require(csv(old/file, columns) == csv(updated/file, columns), "Frozen audit context changed");
    std::vector<RotationCamera> cameras;
    for (const auto &r : table.rows) {
        require(index(r[0]) == cameras.size(), "Camera order changed");
        Homography pose{};
        for (std::size_t i = 0; i < pose.size(); ++i)
            pose[i] = number(r[8+i]);
        cameras.emplace_back(PinholeIntrinsics{index(r[2]), index(r[3]), number(r[4]), number(r[5]),
                                              number(r[6]), number(r[7])}, pose, table.division ? number(r[17]) : 0);
    }
    std::vector<SensorField> fields;
    for (const auto &r : csv(updated / "deformation-frames.csv", 6)) {
        require(index(r[0]) == fields.size(), "Sensor field order changed");
        fields.push_back({number(r[2]), index(r[1]), {}});
    }
    require(fields.size() == cameras.size(), "Sensor fields do not bind every original");
    std::size_t kernels = 0;
    for (const auto &r : csv(updated / "deformation-coefficients.csv", 6)) {
        auto &field = fields.at(index(r[0]));
        const auto u = std::stold(r[2]), v = std::stold(r[3]), radius = field.radius;
        require(index(r[1]) == field.kernels.size() && radius > 0 &&
                    u-radius > 0 && u+radius < 1 && v-radius > 0 && v+radius < 1,
                "Sensor kernel can modify an aperture boundary");
        field.kernels.push_back({{u,v}, {std::stold(r[4]),std::stold(r[5])}});
        ++kernels;
    }
    for (const auto &field : fields)
        require(field.declared_controls == field.kernels.size(), "Sensor field omitted a kernel");
    const auto before = csv(old / "observations.csv", 26, 32'000'000);
    const auto after = csv(updated / "observations.csv", 26, 32'000'000);
    require(!before.empty() && before.size() == after.size(), "Audit lost source query rows");
    const auto pairs = csv(review / "frozen-pairs.csv", 7);
    const auto old_pairs = csv(old/"pairs.csv", 17), new_pairs = csv(updated/"pairs.csv", 17);
    require(old_pairs.size() == pairs.size() && new_pairs.size() == pairs.size(), "Audit changed pair slots");
    for (std::size_t i = 0; i < pairs.size(); ++i)
        require(std::equal(old_pairs[i].begin(),old_pairs[i].begin()+4,new_pairs[i].begin()),
                "Audit changed a required pair");
    std::vector<std::vector<double>> old_errors(pairs.size()), new_errors(pairs.size());
    std::size_t predictions = 0, frozen = 0, lost_frozen_projections = 0, regressed = 0;
    double max_prediction_error = 0, max_statistic_error = 0;
    for (std::size_t i = 0; i < before.size(); ++i) {
        const auto &a = before[i], &b = after[i];
        require(std::equal(a.begin(), a.begin()+7, b.begin()) && a[13] == b[13] && a[14] == b[14],
                "Audit changed source query selection or statistics");
        const auto pair = index(a[0]), from = index(a[3]), to = index(a[4]);
        const Point2d p{number(a[5]),number(a[6])};
        if (index(b[23])) {
            const Point2d measured{number(b[7]),number(b[8])};
            const auto q = projection(cameras,fields,from,to,p);
            require(q.has_value(), "Eligible prediction is outside the independently evaluated aperture");
            max_prediction_error = std::max(max_prediction_error, distance(measured, *q));
            ++predictions;
        }
        if (!index(a[24]))
            continue;
        const Point2d q{number(a[9]),number(a[10])};
        const auto error = [&](std::span<const SensorField> sensor) -> std::optional<double> {
            const auto forward = projection(cameras,sensor,from,to,p), reverse = projection(cameras,sensor,to,from,q);
            if (!forward || !reverse)
                return std::nullopt;
            return std::max(distance(*forward,q), distance(*reverse,p));
        };
        const auto old_error = error({}), new_error = error(fields);
        require(old_error.has_value(), "Baseline matched target has no independent symmetric projection");
        old_errors.at(pair).push_back(*old_error);
        if (new_error)
            new_errors.at(pair).push_back(*new_error);
        else
            ++lost_frozen_projections;
        ++frozen;
    }
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        const auto &row = pairs[i];
        require(index(row[0]) == i && index(row[1]) == old_errors[i].size(), "Frozen ledger lost targets");
        const std::array stats{quantile(old_errors[i],50), quantile(new_errors[i],50),
                               quantile(old_errors[i],95), quantile(new_errors[i],95)};
        for (std::size_t k = 0; k < stats.size(); ++k)
            max_statistic_error = std::max(max_statistic_error, std::abs(stats[k]-number(row[2+k])));
        const auto bad = !old_errors[i].empty() &&
                         (old_errors[i].size() != new_errors[i].size() ||
                          stats[1] > stats[0]+1e-8 || stats[3] > stats[2]+1e-8);
        require(bad == bool(index(row[6])), "Frozen pair regression disagrees with independent projection");
        regressed += bad;
    }
    require(predictions && frozen && kernels && max_prediction_error < 1e-6 && max_statistic_error < 1e-6,
            "Independent original-pixel sensor replay did not reproduce the audit");
    std::cout << std::setprecision(17) << "{\"planned_queries\":" << before.size()
              << ",\"eligible_predictions_checked\":" << predictions << ",\"frozen_targets_checked\":" << frozen
              << ",\"lost_frozen_projections\":" << lost_frozen_projections
              << ",\"regressed_pairs\":" << regressed << ",\"interior_kernels\":" << kernels
              << ",\"maximum_prediction_delta_px\":" << max_prediction_error
              << ",\"maximum_frozen_statistic_delta_px\":" << max_statistic_error << "}\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
