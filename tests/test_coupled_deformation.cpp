#include "panorama/coupled_deformation.hpp"
#include "reference_kernel_bound.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace panorama;
using Matrix = std::array<long double, 9>;
using Point = std::array<long double, 2>;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
bool equal(std::span<const Point2d> a, std::span<const Point2d> b) {
    return a.size() == b.size() &&
           std::equal(a.begin(), a.end(), b.begin(), [](auto p, auto q) { return p.x == q.x && p.y == q.y; });
}
Homography product(const Homography &a, const Homography &b) {
    Homography out{};
    for (unsigned i = 0; i < 3; ++i)
        for (unsigned j = 0; j < 3; ++j)
            for (unsigned k = 0; k < 3; ++k)
                out[3 * i + j] += a[3 * i + k] * b[3 * k + j];
    return out;
}
Matrix inverse(const Matrix &h) {
    return {h[4] * h[8] - h[5] * h[7], h[2] * h[7] - h[1] * h[8], h[1] * h[5] - h[2] * h[4],
            h[5] * h[6] - h[3] * h[8], h[0] * h[8] - h[2] * h[6], h[2] * h[3] - h[0] * h[5],
            h[3] * h[7] - h[4] * h[6], h[1] * h[6] - h[0] * h[7], h[0] * h[4] - h[1] * h[3]};
}
Point project(const Matrix &h, Point p) {
    const auto z = h[6] * p[0] + h[7] * p[1] + h[8];
    return {(h[0] * p[0] + h[1] * p[1] + h[2]) / z, (h[3] * p[0] + h[4] * p[1] + h[5]) / z};
}
Matrix matrix(const Homography &h) {
    Matrix m{};
    std::copy(h.begin(), h.end(), m.begin());
    return m;
}
Point displacement(const LocalDeformation *d, Point p) {
    Point out{};
    if (!d)
        return out;
    for (std::size_t i = 0; i < d->centres.size(); ++i) {
        const auto r = std::hypot(p[0] - d->centres[i].x, p[1] - d->centres[i].y) / d->radius;
        if (r >= 1)
            continue;
        const auto w = std::pow(1 - r, 4) * (1 + 4 * r);
        out[0] += w * d->coefficients[i].x;
        out[1] += w * d->coefficients[i].y;
    }
    return out;
}
Point raw(const CoupledDeformationFrame &frame, const LocalDeformation *truth, Point world) {
    const auto mapped = project(inverse(matrix(frame.pose)), world);
    const Point q{(mapped[0] + .5L) / frame.width, (mapped[1] + .5L) / frame.height};
    auto p = q;
    // Independent long-double fixed-point oracle, with no production geometry,
    // kernel evaluator, field inverse, fitting objective or Jacobian calls.
    for (unsigned k = 0; k < 256; ++k) {
        const auto d = displacement(truth, p);
        const Point next{q[0] - d[0], q[1] - d[1]};
        if (std::hypot(next[0] - p[0], next[1] - p[1]) < 64 * std::numeric_limits<long double>::epsilon())
            return {next[0] * frame.width - .5L, next[1] * frame.height - .5L};
        p = next;
    }
    throw std::runtime_error("Independent synthetic inverse did not converge");
}
Point world(const CoupledDeformationFrame &frame, const LocalDeformation *field, Point p) {
    const auto d = displacement(field, {(p[0] + .5L) / frame.width, (p[1] + .5L) / frame.height});
    return project(matrix(frame.pose), {p[0] + d[0] * frame.width, p[1] + d[1] * frame.height});
}
void controls() {
    std::vector<CoupledDeformationFrame> frames{{800, 640, identity_homography, {}},
                                                {1000, 720, identity_homography, {}},
                                                {640, 480, identity_homography, {}},
                                                {1200, 800, identity_homography, {}}};
    frames[1].pose = {.8, .01, 3, -.01, .89, 2, .00002, -.000015, 1};
    frames[2].pose = {1.25, -.02, -4, .01, 1.34, -3, -.00003, .00002, 1};
    LocalDeformation first{.25, 0, {}, {{.35, .4}}, {{.0035, -.002}}},
        second{.25, 0, {}, {{.35, .4}}, {{-.002, .003}}};
    require(certify_local_deformation(first) && certify_local_deformation(second), "Synthetic truth folds");
    auto prior = first;
    prior.coefficients[0] = {.0005, 0};
    require(certify_local_deformation(prior), "Synthetic prior folds");
    frames[1].prior = prior;
    frames[3].prior = second;
    const LocalDeformation *truth[3]{nullptr, &first, &second};
    std::vector<CoupledDeformationObservation> fitting;
    for (unsigned y = 0; y < 7; ++y)
        for (unsigned x = 0; x < 9; ++x) {
            const Point q{250.L + 12 * x, 190.L + 14 * y};
            Point pixels[3]{};
            for (unsigned f = 0; f < 3; ++f)
                pixels[f] = raw(frames[f], truth[f], q);
            for (unsigned f = 0; f < 3; ++f) {
                const auto t = (f + 1) % 3;
                fitting.push_back({f,
                                   t,
                                   {double(pixels[f][0]), double(pixels[f][1])},
                                   {double(pixels[t][0]), double(pixels[t][1])}});
            }
        }
    const auto result = refine_coupled_deformations(frames, fitting, 0);
    long double native_objective = 0;
    for (const auto &o : fitting) {
        for (bool reverse : {false, true}) {
            const auto from = reverse ? o.target : o.source, to = reverse ? o.source : o.target;
            const auto p = reverse ? o.target_point : o.source_point,
                       q = reverse ? o.source_point : o.target_point;
            const auto projected =
                world(frames[from], frames[from].prior ? &*frames[from].prior : nullptr, {p.x, p.y});
            const auto predicted =
                raw(frames[to], frames[to].prior ? &*frames[to].prior : nullptr, projected);
            native_objective +=
                ((predicted[0] - q.x) * (predicted[0] - q.x) + (predicted[1] - q.y) * (predicted[1] - q.y)) /
                (2.L * frames[0].width * frames[0].height);
        }
    }
    require(std::abs(native_objective - result.initial_squared_error) < 1e-12L,
            "Coupled objective disagrees with independent symmetric ORIGINAL-pixel reprojection");
    auto regauged = frames;
    const Matrix gauge{1.2L, .2L, -90, .1L, .85L, 45, .00015L, -.00012L, 1};
    for (auto &frame : regauged) {
        const auto h = matrix(frame.pose);
        Matrix product{};
        for (unsigned i = 0; i < 3; ++i)
            for (unsigned j = 0; j < 3; ++j)
                for (unsigned k = 0; k < 3; ++k)
                    product[3 * i + j] += gauge[3 * i + k] * h[3 * k + j];
        for (unsigned i = 0; i < 9; ++i)
            frame.pose[i] = double(product[i]);
    }
    const auto invariant = refine_coupled_deformations(regauged, fitting, 0);
    require(std::abs(invariant.initial_squared_error - result.initial_squared_error) < 1e-12 &&
                std::abs(invariant.final_squared_error - result.final_squared_error) < 1e-11,
            "Changing only the common projective chart changed the coupled fitting metric");
    require(result.available && result.iterations && result.proposed.size() == frames.size() &&
                !result.proposed[0],
            "Joint fit modified its immutable reference or failed");
    require(equal(result.proposed[3]->coefficients, frames[3].prior->coefficients) &&
                equal(result.proposed[3]->centres, frames[3].prior->centres),
            "Unobserved frame changed in joint fitting");
    require(result.proposed[1]->centres[0].x == prior.centres[0].x &&
                result.proposed[1]->centres[0].y == prior.centres[0].y &&
                result.proposed[1]->radius == prior.radius,
            "Joint fit moved its inherited basis/radius");
    require(result.final_squared_error < result.initial_squared_error * 1e-3 &&
                result.final_objective < result.initial_objective &&
                result.fitting_residuals.size() == fitting.size(),
            "Joint fit failed to improve all original fitting observations");
    auto objective = result.initial_objective;
    require(result.steps.size() == result.iterations, "Joint optimizer omitted its accepted steps");
    for (const auto &step : result.steps) {
        require(step.amount > 0 && step.amount <= 1 && step.objective < objective &&
                    step.maximum_lipschitz_bound < 1,
                "Joint optimizer accepted an uncertified/non-descending step");
        objective = step.objective;
    }
    long double largest = 0, old_largest = 0;
    for (unsigned y = 0; y < 6; ++y)
        for (unsigned x = 0; x < 8; ++x) {
            const Point q{256.L + 12 * x, 197.L + 14 * y};
            for (unsigned f = 1; f < 3; ++f) {
                const auto p = raw(frames[f], truth[f], q);
                const auto after = world(frames[f], &*result.proposed[f], p);
                const auto before = world(frames[f], frames[f].prior ? &*frames[f].prior : nullptr, p);
                largest = std::max(largest, std::hypot(after[0] - q[0], after[1] - q[1]));
                old_largest = std::max(old_largest, std::hypot(before[0] - q[0], before[1] - q[1]));
            }
        }
    std::cout << "joint fit unknowns " << result.unknowns << " iterations " << result.iterations
              << " independent heldout max " << double(largest) << " initial " << double(old_largest)
              << " px\n";
    require(old_largest > 1 && largest < .2,
            "Independent projective/unequal-resolution holdout refuted the joint field");
    const auto repeat = refine_coupled_deformations(frames, fitting, 0);
    require(repeat.final_squared_error == result.final_squared_error, "Joint fit is nondeterministic");
    auto frozen_fields = frames;
    frozen_fields[1].field_fixed = true;
    const auto fixed = refine_coupled_deformations(frozen_fields, fitting, 0);
    require(fixed.proposed.size() == frames.size() && fixed.proposed[1] &&
                equal(fixed.proposed[1]->centres, frames[1].prior->centres) &&
                equal(fixed.proposed[1]->coefficients, frames[1].prior->coefficients) &&
                fixed.fitting_residuals.size() == fitting.size(),
            "A fixed observed field changed or its observations disappeared from the coupled solve");
    for (std::size_t f = 1; f < 3; ++f) {
        require(equal(repeat.proposed[f]->coefficients, result.proposed[f]->coefficients),
                "Joint QR parameters are nondeterministic");
        (void)local_displacement(*result.proposed[f], {.5, .5});
        const auto &d = *result.proposed[f];
        std::vector<Point> centres, coefficients;
        for (auto p : d.centres)
            centres.push_back({p.x, p.y});
        for (auto p : d.coefficients)
            coefficients.push_back({p.x, p.y});
        const auto independent_bound =
            verification::reference_kernel::spatial_bound(d.radius, centres, coefficients, d.lipschitz_bound);
        require(independent_bound < 1 && independent_bound <= d.lipschitz_bound + 1e-13L,
                "Independent cell proof refuted a coupled no-fold certificate");
    }
    std::vector<CoupledDeformationObservation> excessive;
    for (unsigned y = 0; y < 9; ++y)
        for (unsigned x = 0; x < 16; ++x)
            excessive.push_back({0,
                                 1,
                                 {(x + .5) * 800 / 16 - .5, (y + .5) * 640 / 9 - .5},
                                 {(x + .5) * 1000 / 16 - .5, (y + .5) * 720 / 9 - .5}});
    const auto budget = refine_coupled_deformations(frames, excessive, 0);
    require(!budget.proposed.empty() && budget.basis_grids[1][0] < 32 &&
                budget.proposed[1]->centres.size() <= 128 &&
                budget.fitting_residuals.size() == excessive.size(),
            "Geometric dictionary coarsening truncated observations or exceeded the work budget");
    auto full = frames;
    full[1].prior->centres.clear();
    full[1].prior->coefficients.clear();
    for (unsigned i = 0; i < 128; ++i) {
        full[1].prior->centres.push_back({i * .0001, .0001});
        full[1].prior->coefficients.push_back({0, 0});
    }
    require(certify_local_deformation(*full[1].prior), "Zero full dictionary has no certificate");
    const auto exhausted = refine_coupled_deformations(full, excessive, 0);
    require(!exhausted.available && exhausted.proposed.empty() &&
                exhausted.status == "refused_coupled_basis_budget",
            "Full inherited dictionary was silently truncated to make a fit pass");
    const auto rejects = [&](auto observations, std::size_t reference, CoupledDeformationConfig config = {}) {
        bool threw = false;
        try {
            (void)refine_coupled_deformations(frames, observations, reference, config);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        require(threw, "Invalid joint fitting evidence was accepted");
    };
    auto bad = fitting;
    bad[0].source = bad[0].target;
    rejects(bad, 0);
    bad = fitting;
    bad[0].source_point.x = std::numeric_limits<double>::quiet_NaN();
    rejects(bad, 0);
    bad = fitting;
    bad[0].target_point.x = -1;
    rejects(bad, 0);
    rejects(fitting, frames.size());
    CoupledDeformationConfig invalid;
    invalid.regularization = 0;
    rejects(fitting, 0, invalid);
}
void blocked_frame_controls() {
    std::vector<CoupledDeformationFrame> frames(3);
    for (auto &f : frames) {
        f.width = 800;
        f.height = 640;
    }
    LocalDeformation truth{.25, 0, {}, {{.515625, .5208333333333334}}, {{.003, .001}}};
    require(certify_local_deformation(truth), "Independent valid block control folds");
    std::vector<CoupledDeformationObservation> fitting;
    for (unsigned y = 0; y < 6; ++y)
        for (unsigned x = 0; x < 8; ++x) {
            const Point q{320.L + 22 * x, 260.L + 22 * y};
            // ONE F1 point is claimed to match many distinct reference points.
            // No bijection can satisfy that evidence. Its one-kernel unconstrained
            // correction also exceeds its safe range. Keep EVERY contradiction.
            fitting.push_back({0, 1, {double(q[0]), double(q[1])}, {600, 450}});
            const auto p = raw(frames[2], &truth, q);
            fitting.push_back({0, 2, {double(q[0]), double(q[1])}, {double(p[0]), double(p[1])}});
        }
    const auto fit = refine_coupled_deformations(frames, fitting, 0);
    require(fit.available && fit.proposed[2] && fit.fitting_residuals.size() == fitting.size(),
            "A blocked frame erased observations or prevented a legal block proposal");
    long double maximum = 0;
    double contradictory = 0;
    for (std::size_t i = 0; i < fit.fitting_residuals.size(); i += 2)
        contradictory += fit.fitting_residuals[i];
    for (unsigned y = 0; y < 5; ++y)
        for (unsigned x = 0; x < 7; ++x) {
            const Point q{331.L + 22 * x, 271.L + 22 * y};
            const auto p = raw(frames[2], &truth, q), after = world(frames[2], &*fit.proposed[2], p);
            maximum = std::max(maximum, std::hypot(after[0] - q[0], after[1] - q[1]));
        }
    std::cout << "blocked-frame independent valid-region error " << double(maximum)
              << " px; incompatible evidence retained " << contradictory << '\n';
    require(contradictory > .01, "The optimizer manufactured agreement for a contradictory frame");
    require(fit.sweeps <= 8 && fit.linear_solves <= 8 * frames.size() &&
                std::any_of(fit.steps.begin(), fit.steps.end(),
                            [](const auto &s) { return s.frozen_frames != 0; }),
            "Conditional native solve exceeded its work budget or omitted its active constraint trace");
    require(maximum < .2, "A folded full update stalled an unrelated legal frame correction");
}
void prior_representation_controls() {
    const Point2d centre{16.5 / 32, 12.5 / 24};
    const Point2d raw_point{centre.x * 800 - .5, centre.y * 640 - .5};
    std::vector<CoupledDeformationFrame> frames{{800, 640, identity_homography, {}},
                                                {800, 640, identity_homography, {}}};
    LocalDeformation prior{.25, 0, {}, {centre}, {{0, 0}}};
    require(certify_local_deformation(prior), "Representation control prior is invalid");
    frames[1].prior = prior;
    const std::vector<CoupledDeformationObservation> fitting(
        16, {0, 1, {raw_point.x + 8, raw_point.y}, raw_point});
    const auto single = refine_coupled_deformations(frames, fitting, 0);
    frames[1].prior->centres.push_back(centre);
    frames[1].prior->coefficients.push_back({0, 0});
    require(certify_local_deformation(*frames[1].prior), "Duplicating a zero function changed its map");
    const auto doubled = refine_coupled_deformations(frames, fitting, 0);
    require(single.available && doubled.available,
            "Representation controls did not produce geometric proposals");
    const auto a = local_displacement(*single.proposed[1], centre),
               b = local_displacement(*doubled.proposed[1], centre);
    const auto difference = std::hypot(a.x - b.x, a.y - b.y);
    std::cout << "same function with duplicated basis: displacement difference " << difference << '\n';
    require(difference < 1e-10, "The geometric prior depends on duplicating an identical basis function");
}
void camera_controls() {
    std::vector<CoupledDeformationFrame> frames{
        {800, 640, identity_homography, {}},
        {1000, 720, {.8, .01, 3, -.01, .89, 2, .00002, -.000015, 1}, {}},
        {640, 480, {1.25, -.02, -4, .01, 1.34, -3, -.00003, .00002, 1}, {}}};
    auto truth = frames;
    const std::array<Homography, 2> corrections{{{1.002, .001, .007, -.001, .997, -.005, .002, -.0015, 1},
                                                 {.998, -.002, -.006, .002, 1.003, .004, -.001, .002, 1}}};
    for (unsigned f = 1; f < 3; ++f) {
        const double w = frames[f].width, h = frames[f].height;
        const Homography normalized{1 / w, 0, .5 / w, 0, 1 / h, .5 / h, 0, 0, 1},
            pixels{w, 0, -.5, 0, h, -.5, 0, 0, 1};
        truth[f].pose = product(frames[f].pose, product(pixels, product(corrections[f - 1], normalized)));
    }
    std::vector<CoupledDeformationObservation> fitting;
    for (unsigned y = 0; y < 8; ++y)
        for (unsigned x = 0; x < 10; ++x) {
            const Point q{100.L + 55 * x, 100.L + 50 * y};
            Point p[3]{};
            for (unsigned f = 0; f < 3; ++f)
                p[f] = raw(truth[f], nullptr, q);
            for (unsigned f = 0; f < 3; ++f) {
                const auto t = (f + 1) % 3;
                fitting.push_back(
                    {f, t, {double(p[f][0]), double(p[f][1])}, {double(p[t][0]), double(p[t][1])}});
            }
        }
    CoupledDeformationConfig config;
    config.refine_global_poses = true;
    config.refine_local_fields = false;
    const auto fit = refine_coupled_deformations(frames, fitting, 0, config);
    require(fit.available && fit.unknowns == 16 && fit.proposed_poses[0] == frames[0].pose &&
                !fit.proposed[1] && !fit.proposed[2],
            "Camera-only optimization changed its reference or introduced unrequested local fields");
    long double maximum = 0;
    for (unsigned y = 0; y < 7; ++y)
        for (unsigned x = 0; x < 9; ++x) {
            const Point q{127.5L + 55 * x, 125.L + 50 * y};
            for (unsigned f = 1; f < 3; ++f) {
                const auto p = raw(truth[f], nullptr, q);
                auto predicted = frames[f];
                predicted.pose = fit.proposed_poses[f];
                const auto actual = world(predicted, nullptr, p);
                maximum = std::max(maximum, std::hypot(actual[0] - q[0], actual[1] - q[1]));
            }
        }
    std::cout << "eight-parameter native camera refinement independent heldout error " << double(maximum)
              << " px\n";
    require(maximum < .05, "Projective camera Jacobian failed independent unequal-resolution holdout");
    auto regauged = frames;
    const Homography gauge{1.2, .2, -90, .1, .85, 45, .00015, -.00012, 1};
    for (auto &frame : regauged)
        frame.pose = product(gauge, frame.pose);
    const auto invariant = refine_coupled_deformations(regauged, fitting, 0, config);
    require(std::abs(invariant.initial_squared_error - fit.initial_squared_error) < 1e-12 &&
                std::abs(invariant.final_squared_error - fit.final_squared_error) < 1e-11,
            "Global camera correction depends on the chosen common projective chart");
    LocalDeformation first{.25, 0, {}, {{.35, .4}}, {{.0035, -.002}}},
        second{.25, 0, {}, {{.35, .4}}, {{-.002, .003}}};
    require(certify_local_deformation(first) && certify_local_deformation(second),
            "Combined control truth folds");
    const LocalDeformation *local_truth[3]{nullptr, &first, &second};
    for (unsigned f = 1; f < 3; ++f) {
        auto prior = *local_truth[f];
        prior.coefficients[0] = {0, 0};
        require(certify_local_deformation(prior), "Combined zero prior lost its certificate");
        frames[f].prior = prior;
    }
    fitting.clear();
    for (unsigned y = 0; y < 8; ++y)
        for (unsigned x = 0; x < 10; ++x) {
            const Point q{100.L + 55 * x, 100.L + 50 * y};
            Point p[3]{};
            for (unsigned f = 0; f < 3; ++f)
                p[f] = raw(truth[f], local_truth[f], q);
            for (unsigned f = 0; f < 3; ++f) {
                const auto t = (f + 1) % 3;
                fitting.push_back(
                    {f, t, {double(p[f][0]), double(p[f][1])}, {double(p[t][0]), double(p[t][1])}});
            }
        }
    config.refine_local_fields = true;
    const auto combined = refine_coupled_deformations(frames, fitting, 0, config);
    require(combined.available && combined.proposed_poses[0] == frames[0].pose && !combined.proposed[0],
            "Combined camera/field solve changed the immutable reference");
    maximum = 0;
    for (unsigned y = 0; y < 7; ++y)
        for (unsigned x = 0; x < 9; ++x) {
            const Point q{127.5L + 55 * x, 125.L + 50 * y};
            for (unsigned f = 1; f < 3; ++f) {
                const auto p = raw(truth[f], local_truth[f], q);
                auto predicted = frames[f];
                predicted.pose = combined.proposed_poses[f];
                const auto actual =
                    world(predicted, combined.proposed[f] ? &*combined.proposed[f] : nullptr, p);
                maximum = std::max(maximum, std::hypot(actual[0] - q[0], actual[1] - q[1]));
            }
        }
    std::cout << "combined camera/field independent heldout error " << double(maximum) << " px\n";
    require(maximum < .1, "Combined camera and field derivatives failed independent holdout");
    // Rational spatial row weights have an independent construction: repeat
    // a row once for weight .5 and four times for weight 1, then scale the
    // prior by four. Both nonlinear least-squares objectives are identical.
    config.refine_local_fields = false;
    std::vector<double> weights;
    std::vector<CoupledDeformationObservation> expanded;
    for (std::size_t i = 0; i < fitting.size(); ++i) {
        const bool full = i % 3 != 0;
        weights.push_back(full ? 1 : .5);
        for (unsigned k = 0; k < (full ? 4U : 1U); ++k)
            expanded.push_back(fitting[i]);
    }
    const auto weighted = refine_coupled_deformations(frames, fitting, 0, config, weights);
    auto repeated_config = config;
    repeated_config.regularization *= 4;
    const auto repeated = refine_coupled_deformations(frames, expanded, 0, repeated_config);
    require(weighted.available && repeated.available && weighted.fitting_residuals.size() == fitting.size(),
            "Spatial fitting weights erased observations or failed an otherwise valid camera fit");
    long double unweighted_initial = 0, weighted_initial = 0;
    for (std::size_t i = 0; i < fitting.size(); ++i) {
        const auto &o = fitting[i];
        long double sum = 0;
        for (bool reverse : {false, true}) {
            const auto from = reverse ? o.target : o.source, to = reverse ? o.source : o.target;
            const auto p = reverse ? o.target_point : o.source_point,
                       q = reverse ? o.source_point : o.target_point;
            const auto common =
                world(frames[from], frames[from].prior ? &*frames[from].prior : nullptr, {p.x, p.y});
            const auto predicted = raw(frames[to], frames[to].prior ? &*frames[to].prior : nullptr, common);
            sum +=
                ((predicted[0] - q.x) * (predicted[0] - q.x) + (predicted[1] - q.y) * (predicted[1] - q.y)) /
                (2.L * frames[0].width * frames[0].height);
        }
        unweighted_initial += sum;
        weighted_initial += sum * weights[i] * weights[i];
    }
    require(std::abs(unweighted_initial - weighted.initial_unweighted_squared_error) < 1e-12L &&
                std::abs(weighted_initial - weighted.initial_squared_error) < 1e-12L,
            "Weighted native objective disagrees with independent ORIGINAL-pixel evaluation");
    double reported_unweighted = 0, reported_weighted = 0;
    for (std::size_t i = 0; i < fitting.size(); ++i) {
        const auto e = weighted.fitting_residuals[i];
        reported_unweighted += e * e;
        reported_weighted += e * e * weights[i] * weights[i];
    }
    require(std::abs(reported_unweighted - weighted.final_unweighted_squared_error) < 1e-12 &&
                std::abs(reported_weighted - weighted.final_squared_error) < 1e-12,
            "Spatial fitting weights corrupted the unweighted diagnostic residuals");
    long double replication_error = 0;
    for (unsigned f = 1; f < 3; ++f)
        for (Point p : {Point{300, 220}, Point{500, 400}}) {
            auto a = frames[f], b = frames[f];
            a.pose = weighted.proposed_poses[f];
            b.pose = repeated.proposed_poses[f];
            const auto x = world(a, nullptr, p), y = world(b, nullptr, p);
            replication_error = std::max(replication_error, std::hypot(x[0] - y[0], x[1] - y[1]));
        }
    std::cout << "Weighted joint camera solve vs independent row replication: " << double(replication_error)
              << " px\n";
    require(replication_error < 1e-6,
            "Weighted joint Jacobian/RHS disagrees with independent row replication");
    auto bad_weights = weights;
    bad_weights[0] = 0;
    bool refused = false;
    try {
        (void)refine_coupled_deformations(frames, fitting, 0, config, bad_weights);
    } catch (const std::invalid_argument &) {
        refused = true;
    }
    require(refused, "A zero spatial weight silently removed a correspondence");
}
void robust_camera_controls() {
    const std::vector<CoupledDeformationFrame> frames{{800, 640, identity_homography, {}},
                                                      {800, 640, identity_homography, {}}};
    std::vector<CoupledDeformationObservation> points;
    for (unsigned y = 0; y < 6; ++y)
        for (unsigned x = 0; x < 8; ++x) {
            const Point2d p{120. + 65 * x, 120. + 65 * y};
            Point2d q{p.x - 7, p.y + 3};
            if ((y * 8 + x) % 7 == 0) {
                q.x += 26;
                q.y -= 18;
            }
            points.push_back({0, 1, p, q});
        }
    CoupledDeformationConfig config;
    config.refine_local_fields = false;
    config.refine_global_poses = true;
    const auto least = refine_coupled_deformations(frames, points, 0, config);
    config.huber_native_threshold = GeometryConfig{}.inlier_threshold;
    const auto robust = refine_coupled_deformations(frames, points, 0, config);
    require(least.available && robust.available && robust.fitting_residuals.size() == points.size(),
            "Robust native camera solve lost fitting rows or a complete result");
    long double le = 0, re = 0, loss = 0, raw = 0;
    const long double area = 800.L * 640, delta = config.huber_native_threshold / std::sqrt(area);
    const auto h = matrix(robust.proposed_poses[1]), inv = inverse(h);
    for (const auto &o : points) {
        const auto a = project(inv, {o.source_point.x, o.source_point.y}),
                   b = project(h, {o.target_point.x, o.target_point.y});
        const auto s = (std::pow(a[0] - o.target_point.x, 2) + std::pow(a[1] - o.target_point.y, 2) +
                        std::pow(b[0] - o.source_point.x, 2) + std::pow(b[1] - o.source_point.y, 2)) /
                       (2 * area);
        raw += s;
        const auto e = std::sqrt(s);
        loss += e <= delta ? s : 2 * delta * e - delta * delta;
    }
    require(std::abs(loss - robust.final_robust_data_loss) < 1e-12L &&
                std::abs(raw - robust.final_unweighted_squared_error) < 1e-12L,
            "Vector Huber objective or retained unweighted native residuals failed independent oracle");
    for (unsigned y = 0; y < 5; ++y)
        for (unsigned x = 0; x < 7; ++x) {
            const Point p{152.5L + 65 * x, 152.5L + 65 * y};
            const auto a = project(matrix(least.proposed_poses[1]), {p[0] - 7, p[1] + 3}),
                       b = project(h, {p[0] - 7, p[1] + 3});
            le = std::max(le, std::hypot(a[0] - p[0], a[1] - p[1]));
            re = std::max(re, std::hypot(b[0] - p[0], b[1] - p[1]));
        }
    std::cout << "Planted outliers / independent unseen camera error: least squares " << double(le)
              << " vs native Huber " << double(re) << " px; all " << points.size() << " rows retained\n";
    require(re < 2 && re < le / 2, "Robust camera fitting did not resist independently planted false matches "
                                   "within native accuracy gates");
}
void blind_region_identifiability() {
    CoupledDeformationFrame frame{800, 640, identity_homography, {}};
    LocalDeformation alternative{.1, 0, {}, {{.5, .5}}, {{.01, 0}}};
    require(certify_local_deformation(alternative),
            "Hidden-region counterexample must be a legal no-fold map");
    for (long double u : {.1L, .2L, .8L, .9L})
        for (long double v : {.1L, .2L, .8L, .9L}) {
            const Point p{800 * u - .5L, 640 * v - .5L};
            require(world(frame, nullptr, p) == world(frame, &alternative, p),
                    "The hidden-region counterexample changed an available fitting observation");
        }
    const Point centre{399.5L, 319.5L};
    const auto a = world(frame, nullptr, centre), b = world(frame, &alternative, centre);
    const auto difference = std::hypot(a[0] - b[0], a[1] - b[1]);
    require(difference > 4, "The counterexample does not separate the two possible native truths");
    std::cout << "Blind region: identical outside observations, hidden geometric difference "
              << double(difference) << " px - input withholding cannot certify a nonparametric warp\n";
}
} // namespace
int main() {
    try {
        controls();
        blocked_frame_controls();
        prior_representation_controls();
        camera_controls();
        robust_camera_controls();
        blind_region_identifiability();
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
