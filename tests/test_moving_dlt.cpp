#include "panorama/moving_dlt.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace panorama;
using Matrix = std::array<long double, 9>;
void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
Point2d truth(const Matrix &h, Point2d p) {
    const auto z = h[6] * p.x + h[7] * p.y + h[8];
    return {double((h[0] * p.x + h[1] * p.y + h[2]) / z), double((h[3] * p.x + h[4] * p.y + h[5]) / z)};
}
// Independent fixed-normalization Gram/eigen oracle. Production uses DIRECT
// one-sided SVD; this oracle uses a maximum-pivot symmetric eigendecomposition.
// Deliberately noisy data keep the reference normal equations well conditioned.
Point2d reference(std::span<const PointPair> data, Point2d query, MovingDltConfig config) {
    if (config.nearest_neighbors) {
        std::vector<long double> distances;
        for (const auto &p : data)
            distances.push_back(std::hypot(static_cast<long double>(query.x) - p.left.x,
                                           static_cast<long double>(query.y) - p.left.y));
        std::sort(distances.begin(), distances.end());
        config.sigma_pixels =
            double(std::max(static_cast<long double>(config.sigma_pixels),
                            distances[std::min(config.nearest_neighbors, distances.size()) - 1]));
    }
    std::array<long double, 3> a{}, b{};
    for (const auto &p : data) {
        a[0] += p.left.x / static_cast<long double>(data.size());
        a[1] += p.left.y / static_cast<long double>(data.size());
        b[0] += p.right.x / static_cast<long double>(data.size());
        b[1] += p.right.y / static_cast<long double>(data.size());
    }
    for (const auto &p : data) {
        a[2] += std::hypot(p.left.x - a[0], p.left.y - a[1]) / data.size();
        b[2] += std::hypot(p.right.x - b[0], p.right.y - b[1]) / data.size();
    }
    a[2] = std::sqrt(2.L) / a[2];
    b[2] = std::sqrt(2.L) / b[2];
    std::array<std::array<long double, 9>, 9> gram{}, vectors{};
    for (unsigned i = 0; i < 9; ++i)
        vectors[i][i] = 1;
    for (const auto &p : data) {
        const auto x = (p.left.x - a[0]) * a[2], y = (p.left.y - a[1]) * a[2];
        const auto u = (p.right.x - b[0]) * b[2], v = (p.right.y - b[1]) * b[2];
        const auto r = std::hypot(static_cast<long double>(query.x) - p.left.x,
                                  static_cast<long double>(query.y) - p.left.y) /
                       config.sigma_pixels;
        const auto weight = std::max(std::exp(-r * r), static_cast<long double>(config.weight_floor));
        const std::array<long double, 9> first{0, 0, 0, -x, -y, -1, v * x, v * y, v},
            second{x, y, 1, 0, 0, 0, -u * x, -u * y, -u};
        for (unsigned i = 0; i < 9; ++i)
            for (unsigned j = 0; j < 9; ++j)
                gram[i][j] += weight * weight * (first[i] * first[j] + second[i] * second[j]);
    }
    for (unsigned iteration = 0; iteration < 10000; ++iteration) {
        unsigned p = 0, q = 1;
        long double largest = 0, diagonal = 0;
        for (unsigned i = 0; i < 9; ++i) {
            diagonal = std::max(diagonal, std::abs(gram[i][i]));
            for (unsigned j = i + 1; j < 9; ++j)
                if (std::abs(gram[i][j]) > largest) {
                    p = i;
                    q = j;
                    largest = std::abs(gram[i][j]);
                }
        }
        if (largest < 32 * std::numeric_limits<long double>::epsilon() * diagonal)
            break;
        const auto angle = .5L * std::atan2(2 * gram[p][q], gram[q][q] - gram[p][p]);
        const auto c = std::cos(angle), s = std::sin(angle), pp = gram[p][p], qq = gram[q][q],
                   pq = gram[p][q];
        gram[p][p] = c * c * pp - 2 * c * s * pq + s * s * qq;
        gram[q][q] = s * s * pp + 2 * c * s * pq + c * c * qq;
        gram[p][q] = gram[q][p] = 0;
        for (unsigned k = 0; k < 9; ++k)
            if (k != p && k != q) {
                const auto x = gram[k][p], y = gram[k][q];
                gram[k][p] = gram[p][k] = c * x - s * y;
                gram[k][q] = gram[q][k] = s * x + c * y;
            }
        for (auto &row : vectors) {
            const auto x = row[p], y = row[q];
            row[p] = c * x - s * y;
            row[q] = s * x + c * y;
        }
    }
    unsigned smallest = 0;
    for (unsigned i = 1; i < 9; ++i)
        if (gram[i][i] < gram[smallest][smallest])
            smallest = i;
    Matrix h{};
    for (unsigned i = 0; i < 9; ++i)
        h[i] = vectors[i][smallest];
    const auto x = (query.x - a[0]) * a[2], y = (query.y - a[1]) * a[2], z = h[6] * x + h[7] * y + h[8];
    return {double((h[0] * x + h[1] * y + h[2]) / z / b[2] + b[0]),
            double((h[3] * x + h[4] * y + h[5]) / z / b[2] + b[1])};
}
void controls() {
    const Matrix h{1.02L, .04L, 13, -.03L, .97L, -7, .00013L, -.00009L, 1};
    std::vector<PointPair> exact;
    for (unsigned y = 0; y < 7; ++y)
        for (unsigned x = 0; x < 9; ++x) {
            const Point2d p{40. + 70 * x, 35. + 60 * y};
            exact.push_back({p, truth(h, p)});
        }
    MovingDlt model(exact);
    double maximum = 0;
    for (auto query : {Point2d{75, 65}, {355, 245}, {605, 365}, {-120, 700}, {4000, -3000}}) {
        const auto estimate = model.estimate(query);
        require(estimate.available, "Exact projective data lost the Moving DLT solution");
        const auto expected = truth(h, query);
        maximum =
            std::max(maximum, std::hypot(estimate.mapped->x - expected.x, estimate.mapped->y - expected.y));
    }
    require(maximum < 1e-6, "Known projective map failed independent unseen-query evaluation");
    const Matrix zero_h33{1, .04L, 13, -.03L, .97L, -7, .001L, .0002L, 0};
    std::vector<PointPair> minimal;
    for (auto p : {Point2d{40, 35}, Point2d{600, 35}, Point2d{40, 395}, Point2d{600, 395}})
        minimal.push_back({p, truth(zero_h33, p)});
    const auto minimal_fit = MovingDlt(minimal).estimate({275, 165});
    const auto minimal_truth = truth(zero_h33, {275, 165});
    require(minimal_fit.available && std::hypot(minimal_fit.mapped->x - minimal_truth.x,
                                                minimal_fit.mapped->y - minimal_truth.y) < 1e-6,
            "The minimal homogeneous solver implicitly fixed h33 or lost the 8x9 nullspace");
    auto noisy = exact;
    for (std::size_t i = 0; i < noisy.size(); ++i) {
        noisy[i].right.x += .8 * std::sin(1.3 * i);
        noisy[i].right.y += .6 * std::cos(.7 * i);
    }
    MovingDlt noisy_model(noisy);
    MovingDltConfig config;
    config.sigma_pixels = 85;
    double oracle_error = 0;
    for (auto query : {Point2d{75, 65}, {355, 245}, {605, 365}}) {
        const auto actual = noisy_model.estimate(query, config);
        const auto expected = reference(noisy, query, config);
        require(actual.available, "Noisy well-conditioned DLT unexpectedly refused");
        oracle_error =
            std::max(oracle_error, std::hypot(actual.mapped->x - expected.x, actual.mapped->y - expected.y));
    }
    require(oracle_error < 1e-5,
            "Direct SVD disagrees with independent row-weighted fixed-normalization oracle");
    auto density_config = config;
    density_config.sigma_pixels = 10;
    density_config.nearest_neighbors = 8;
    const auto density_estimate = noisy_model.estimate({355, 245}, density_config);
    const auto density_reference = reference(noisy, {355, 245}, density_config);
    require(density_estimate.available && density_estimate.bandwidth_pixels > density_config.sigma_pixels &&
                std::hypot(density_estimate.mapped->x - density_reference.x,
                           density_estimate.mapped->y - density_reference.y) < 1e-5,
            "Density adaptation disagrees with the independent nearest-neighbour oracle");
    auto scaled = noisy;
    for (auto &p : scaled) {
        p.left.x *= 2;
        p.left.y *= 2;
        p.right.x *= 2;
        p.right.y *= 2;
    }
    auto scaled_config = config;
    scaled_config.sigma_pixels *= 2;
    const auto a = noisy_model.estimate({355, 245}, config),
               b = MovingDlt(scaled).estimate({710, 490}, scaled_config);
    require(a.available && b.available &&
                std::hypot(a.mapped->x - b.mapped->x / 2, a.mapped->y - b.mapped->y / 2) < 1e-7,
            "Rescaling coordinates and locality changed the physical map");
    config.weight_floor = 1;
    const auto global = noisy_model.estimate({355, 245}, config);
    const auto ordinary = fit_homography(noisy);
    require(global.available && ordinary.has_value(), "Uniform weights did not produce a global homography");
    const auto ordinary_point = project(*ordinary, {355, 245});
    require(ordinary_point &&
                std::hypot(ordinary_point->x - global.mapped->x, ordinary_point->y - global.mapped->y) < 1e-6,
            "Gamma=1 failed to reduce to ordinary global DLT");
    auto contaminated = exact;
    for (std::size_t i = 0; i < contaminated.size(); i += 4) {
        contaminated[i].right.x += 80;
        contaminated[i].right.y += 50;
    }
    const auto qualified = estimate_pair_geometry(contaminated, 800, 640, 800, 640);
    require(qualified.accepted, "The fixed RANSAC qualification failed a known dominant plane");
    std::vector<PointPair> inliers;
    for (std::size_t i = 0; i < contaminated.size(); ++i)
        if (qualified.inliers[i])
            inliers.push_back(contaminated[i]);
    require(inliers.size() == exact.size() - (exact.size() + 3) / 4,
            "Geometrically inconsistent fitting matches contaminated Moving DLT preparation");
    const auto robust_local = MovingDlt(inliers).estimate({355, 245}, density_config);
    const auto known = truth(h, {355, 245});
    require(robust_local.available &&
                std::hypot(robust_local.mapped->x - known.x, robust_local.mapped->y - known.y) < 1e-6,
            "RANSAC plus Moving DLT failed independent unseen coordinates");
    std::vector<PointPair> planes;
    for (unsigned band = 0; band < 2; ++band)
        for (unsigned y = 0; y < 16; ++y)
            for (unsigned x = 0; x < 20; ++x) {
                const Point2d p{20. + 380 * band + 10 * x, 20. + 10 * y};
                planes.push_back({p, {p.x + (band ? -8 : 12), p.y + (band ? -3 : 4)}});
            }
    const MovingDlt local(planes);
    const auto one_h = fit_homography(planes);
    require(bool(one_h), "Two-plane global comparator is unavailable");
    double local_max = 0, global_max = 0;
    for (unsigned band = 0; band < 2; ++band)
        for (auto p : {Point2d{85. + 380 * band, 75}, Point2d{145. + 380 * band, 115},
                       Point2d{185. + 380 * band, 55}}) {
            const Point2d expected{p.x + (band ? -8 : 12), p.y + (band ? -3 : 4)};
            const auto result = local.estimate(p);
            const auto one = project(*one_h, p);
            require(result.available && one.has_value(), "Two-plane proposal is unavailable");
            local_max =
                std::max(local_max, std::hypot(result.mapped->x - expected.x, result.mapped->y - expected.y));
            global_max = std::max(global_max, std::hypot(one->x - expected.x, one->y - expected.y));
        }
    std::cout << "Moving DLT independent errors: exact " << maximum << ", numeric oracle " << oracle_error
              << ", two-plane heldout " << local_max << " vs global " << global_max << " px\n";
    require(global_max > 1 && local_max < .5,
            "Local projective model failed the independent two-plane control");
    auto sparse_planes = planes;
    for (auto &p : sparse_planes) {
        p.left.x *= 10;
        p.left.y *= 10;
        p.right.x *= 10;
        p.right.y *= 10;
    }
    const MovingDlt sparse_model(sparse_planes);
    double sparse_fixed = 0, sparse_adaptive = 0;
    for (unsigned band = 0; band < 2; ++band)
        for (auto p : {Point2d{850. + 3800 * band, 750}, Point2d{1450. + 3800 * band, 1150}}) {
            const Point2d expected{p.x + (band ? -80 : 120), p.y + (band ? -30 : 40)};
            const auto fixed = sparse_model.estimate(p), adaptive = sparse_model.estimate(p, density_config);
            require(fixed.available && adaptive.available, "Sparse-plane numeric solver refused");
            sparse_fixed = std::max(sparse_fixed,
                                    std::hypot(fixed.mapped->x - expected.x, fixed.mapped->y - expected.y));
            sparse_adaptive = std::max(sparse_adaptive, std::hypot(adaptive.mapped->x - expected.x,
                                                                   adaptive.mapped->y - expected.y));
        }
    std::cout << "Sparse two-plane unseen queries: fixed " << sparse_fixed << " adaptive " << sparse_adaptive
              << " px\n";
    require(sparse_fixed > 10 && sparse_adaptive < 2,
            "Density-aware bandwidth failed sparse independent geometry");
    std::vector<PointPair> line;
    for (unsigned i = 0; i < 20; ++i)
        line.push_back({{double(i), 2}, {double(i) + 4, 9}});
    require(!MovingDlt(line).estimate({5, 2}).available,
            "Collinear evidence manufactured a local homography");
    MovingDltConfig exhausted;
    exhausted.maximum_sweeps = 1;
    require(!noisy_model.estimate({355, 245}, exhausted).available,
            "SVD budget exhaustion became a usable map");
    MovingDltConfig no_floor;
    no_floor.weight_floor = 0;
    require(!model.estimate({1e8, 1e8}, no_floor).available,
            "Underflowed locality weights invented extrapolation");
    bool invalid = false;
    try {
        MovingDltConfig bad;
        bad.sigma_pixels = 0;
        (void)model.estimate({1, 2}, bad);
    } catch (const std::invalid_argument &) {
        invalid = true;
    }
    require(invalid, "Invalid locality parameter was accepted");
    invalid = false;
    try {
        (void)MovingDlt(std::vector<PointPair>(4097));
    } catch (const std::invalid_argument &) {
        invalid = true;
    }
    require(invalid, "An oversized DLT cohort escaped its allocation budget");
}
} // namespace
int main() {
    try {
        controls();
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
