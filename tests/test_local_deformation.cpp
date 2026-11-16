#include "panorama/local_deformation.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace panorama;
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
template <class F> void rejects(F action) {
    bool rejected = false;
    try {
        action();
    } catch (const std::exception &) {
        rejected = true;
    }
    require(rejected, "Invalid or uncertified local deformation was accepted");
}
Point2d oracle(Point2d p, Point2d centre, Point2d coefficient, double radius) {
    const auto r = std::hypot(p.x - centre.x, p.y - centre.y) / radius;
    const auto w = r >= 1 ? 0 : std::pow(1 - r, 4) * (1 + 4 * r);
    return {p.x + coefficient.x * w, p.y + coefficient.y * w};
}
void analytic() {
    const Point2d centre{.7, .6}, delta{.005, -.003};
    constexpr double radius = .2, regularization = 1e-4;
    const std::array<LocalDisplacement, 1> points{{{centre, delta}}};
    const auto fit = fit_local_deformation(points, radius, regularization);
    require(fit.available && fit.fitting_residuals.size() == 1 && fit.proposed.lipschitz_bound < 1,
            "Smooth known displacement did not receive an analytic no-fold certificate");
    const Point2d coefficient{delta.x / (1 + regularization), delta.y / (1 + regularization)};
    require(std::hypot(fit.proposed.coefficients[0].x - coefficient.x,
                       fit.proposed.coefficients[0].y - coefficient.y) < 1e-15,
            "Single-centre interpolation differs from its independent scalar solution");
    double maximum_inverse = 0;
    for (std::size_t y = 0; y <= 50; ++y)
        for (std::size_t x = 0; x <= 50; ++x) {
            const Point2d p{double(x) / 50, double(y) / 50};
            const auto expected = oracle(p, centre, coefficient, radius);
            const auto actual = deform_local_point(fit.proposed, p);
            require(std::hypot(actual.x - expected.x, actual.y - expected.y) < 2e-15,
                    "Compact field differs from the independent polynomial oracle");
            const auto inverse = invert_local_point(fit.proposed, actual, 1e-12);
            require(bool(inverse), "Certified local map lost a known inverse");
            maximum_inverse = std::max(maximum_inverse, std::hypot(inverse->x - p.x, inverse->y - p.y));
            if (std::hypot(p.x - centre.x, p.y - centre.y) >= radius)
                require(actual.x == p.x && actual.y == p.y,
                        "Local repair moved an originally unchanged distant region");
            constexpr double epsilon = 1e-6;
            const auto a = deform_local_point(fit.proposed, {p.x + epsilon, p.y});
            const auto b = deform_local_point(fit.proposed, {p.x - epsilon, p.y});
            const auto c = deform_local_point(fit.proposed, {p.x, p.y + epsilon});
            const auto d = deform_local_point(fit.proposed, {p.x, p.y - epsilon});
            const auto xx = (a.x - b.x) / (2 * epsilon), yx = (a.y - b.y) / (2 * epsilon);
            const auto xy = (c.x - d.x) / (2 * epsilon), yy = (c.y - d.y) / (2 * epsilon);
            require(xx * yy - xy * yx > 0, "Independent native-grid Jacobian found a folded source map");
        }
    require(maximum_inverse <= 1e-12, "A posteriori inverse bound understated actual position error");
    for (const auto width : {96U, 192U, 800U, 3888U})
        for (std::size_t y = 0; y < 80; ++y) {
            const Point2d p{0, double(y)};
            const auto forward = deform_image_coordinate(&fit.proposed, width, 80, p);
            const auto inverse = undeform_image_coordinate(&fit.proposed, width, 80, p);
            require(forward.x == p.x && forward.y == p.y && inverse && inverse->x == p.x && inverse->y == p.y,
                    "Half-pixel normalization manufactured displacement in an unchanged original border");
        }
    require(!invert_local_point(fit.proposed, {.704, .597}, 1e-15, 1),
            "Inverse exhaustion silently returned an inaccurate last iterate");
    auto false_bound = fit.proposed;
    false_bound.lipschitz_bound = 0;
    rejects([&] { (void)deform_local_point(false_bound, centre); });
    false_bound = fit.proposed;
    false_bound.displacement_bound.x = 0;
    rejects([&] { (void)invert_local_point(false_bound, centre); });
    std::cout << "local field inverse max unit error=" << maximum_inverse << '\n';
}
void multiple() {
    std::vector<LocalDisplacement> points;
    for (std::size_t y = 0; y < 3; ++y)
        for (std::size_t x = 0; x < 3; ++x)
            points.push_back({{.2 + .3 * x, .2 + .3 * y}, {.0004 * (x + 1), -.0002 * (y + 1)}});
    const auto fit = fit_local_deformation(points, .18);
    require(fit.available && fit.fitting_residuals.size() == points.size(),
            "Multi-anchor fitting dropped observations or lost a safe field");
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto value = local_displacement(fit.proposed, points[i].point);
        require(std::abs(std::hypot(value.x - points[i].displacement.x, value.y - points[i].displacement.y) -
                         fit.fitting_residuals[i]) < 1e-15,
                "Reported local fitting residual hides an original observation");
    }
    const std::array<LocalDisplacement, 2> contradictory{{{{.5, .5}, {.01, 0}}, {{.5, .5}, {-.01, 0}}}};
    const auto bad = fit_local_deformation(contradictory, .2);
    // The regularized solution to opposite observations at the SAME location
    // is nearly identity: geometrically injective, but it fits neither claim.
    // An invertibility certificate must not masquerade as image accuracy.
    require(bad.available && bad.fitting_residuals.size() == 2 &&
                std::min(bad.fitting_residuals[0], bad.fitting_residuals[1]) > .0099,
            "Contradictory observations were hidden behind an injectivity certificate");
    require(std::hypot(local_displacement(bad.proposed, {.5, .5}).x,
                       local_displacement(bad.proposed, {.5, .5}).y) < 1e-9,
            "Duplicate opposing controls did not produce the independent symmetric zero solution");
    const std::array<LocalDisplacement, 1> first{{{{.2, .2}, {.001, -.001}}}},
        second{{{{.8, .8}, {-.002, .001}}}};
    const auto a = fit_local_deformation(first, .2).proposed;
    const auto b = fit_local_deformation(second, .2).proposed;
    require(interpolate_local_deformations(a, b, 0).coefficients[0].x == a.coefficients[0].x &&
                interpolate_local_deformations(a, b, 1).centres[0].x == b.centres[0].x,
            "Trust-region endpoint changed the original certified model");
    const auto mixed = interpolate_local_deformations(a, b, .25);
    for (std::size_t y = 0; y <= 20; ++y)
        for (std::size_t x = 0; x <= 20; ++x) {
            const Point2d p{double(x) / 20, double(y) / 20};
            const auto va = local_displacement(a, p), vb = local_displacement(b, p),
                       vm = local_displacement(mixed, p);
            require(std::hypot(vm.x - (.75 * va.x + .25 * vb.x), vm.y - (.75 * va.y + .25 * vb.y)) < 1e-15,
                    "Geometric trust-region interpolation moved controls or differs from independent linear "
                    "combination");
        }
    rejects([&] { (void)interpolate_local_deformations(a, b, -.1); });
}
void smooth_basis() {
    const std::array<Point2d, 2> centres{{{.35, .5}, {.65, .5}}};
    std::vector<LocalDisplacement> points;
    for (std::size_t i = 0; i < 31; ++i) {
        const Point2d p{.2 + .02 * i, .4 + .03 * double(i % 7)};
        points.push_back({p, {.001 * std::sin(i * .7), .002 * std::cos(i * .4)}});
    }
    constexpr double radius = .5, lambda = 1e-4;
    const auto fit = fit_local_deformation_basis(points, centres, radius, lambda);
    require(fit.available && fit.fitting_residuals.size() == points.size(),
            "Smooth QR proposal lost observations or injectivity");
    const auto centre_distance=std::hypot(centres[0].x-centres[1].x,centres[0].y-centres[1].y)/radius;
    const auto cross_prior=centre_distance>=1?0:std::pow(1-centre_distance,4)*(1+4*centre_distance);
    double aa = lambda, bb = lambda, ab = lambda*cross_prior;
    Point2d ya{}, yb{};
    for (auto p : points) {
        const auto weight = [&](Point2d centre) {
            const auto rr = std::hypot(p.point.x - centre.x, p.point.y - centre.y) / radius;
            return rr >= 1 ? 0 : std::pow(1 - rr, 4) * (4 * rr + 1);
        };
        const auto a = weight(centres[0]), b = weight(centres[1]);
        aa += a * a;
        bb += b * b;
        ab += a * b;
        ya.x += a * p.displacement.x;
        ya.y += a * p.displacement.y;
        yb.x += b * p.displacement.x;
        yb.y += b * p.displacement.y;
    }
    const auto determinant = aa * bb - ab * ab;
    const std::array<Point2d, 2> expected{
        {{(bb * ya.x - ab * yb.x) / determinant, (bb * ya.y - ab * yb.y) / determinant},
         {(aa * yb.x - ab * ya.x) / determinant, (aa * yb.y - ab * ya.y) / determinant}}};
    for (std::size_t k = 0; k < 2; ++k)
        require(std::hypot(expected[k].x - fit.proposed.coefficients[k].x,
                           expected[k].y - fit.proposed.coefficients[k].y) < 1e-14,
                "Streaming Givens QR disagrees with independent two-variable scalar normal-equation oracle");
    const auto reversed = [&] {
        auto p = points;
        std::reverse(p.begin(), p.end());
        return fit_local_deformation_basis(p, centres, radius, lambda);
    }();
    for (std::size_t i = 0; i < 2; ++i)
        require(std::hypot(reversed.proposed.coefficients[i].x - fit.proposed.coefficients[i].x,
                           reversed.proposed.coefficients[i].y - fit.proposed.coefficients[i].y) < 1e-14,
                "Dense sample order changed smooth geometric proposal");
    points.back().displacement = {.8, .6};
    const auto altered = fit_local_deformation_basis(points, centres, radius, lambda);
    require(altered.fitting_residuals.size() == 31 && altered.fitting_residuals.back() > .1,
            "Smooth fit silently discarded the inconvenient dense observation");
}
void invalid() {
    const std::array<LocalDisplacement, 1> points{{{{.5, .5}, {.001, 0}}}};
    rejects([&] { (void)fit_local_deformation({}, .1); });
    rejects([&] { (void)fit_local_deformation(points, 0); });
    rejects([&] { (void)fit_local_deformation(points, .2, 0); });
    auto bad = points;
    bad[0].point.x = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { (void)fit_local_deformation(bad, .2); });
    bad = points;
    bad[0].point.x = 1.1;
    rejects([&] { (void)fit_local_deformation(bad, .2); });
    const auto fit = fit_local_deformation(points, .2);
    rejects([&] { (void)invert_local_point(fit.proposed, {.5, .5}, 0); });
    rejects([&] { (void)invert_local_point(fit.proposed, {.5, .5}, 1e-10, 0); });
}
void observed_grid_refinement() {
    LocalDeformation prior;
    prior.radius = .2;
    prior.centres = {{.75, .5}};
    prior.coefficients = {{.004, .002}};
    require(certify_local_deformation(prior), "Observed-grid prior is not certified");
    const auto truth = [](Point2d p) {
        const auto r = std::hypot(p.x - .1, p.y - .9) / .2;
        const auto w = r < 1 ? std::pow(1 - r, 4) * (1 + 4 * r) : 0;
        return Point2d{.008 * w, .004 * w};
    };
    std::vector<LocalDisplacement> fitting;
    for (unsigned y = 0; y < 5; ++y)
        for (unsigned x = 0; x < 5; ++x) {
            const Point2d p{.02 + .04 * x, .81 + .04 * y};
            fitting.push_back({p, truth(p)});
        }
    const auto refined = refine_local_deformation_observed_grid(prior, fitting);
    require(refined.available && refined.added_centres == 25 && refined.proposed.centres.size() == 26 &&
                refined.proposed.centres[0].x == prior.centres[0].x &&
                refined.proposed.centres[0].y == prior.centres[0].y &&
                refined.proposed.radius == prior.radius &&
                refined.final_squared_error < refined.initial_squared_error,
            "Observed-grid increment did not retain the prior and fit the previously uncovered region");
    const Point2d check{.12, .88};
    const auto expected = truth(check), measured = local_displacement(refined.proposed, check);
    require(std::hypot(expected.x - measured.x, expected.y - measured.y) < 2e-4,
            "Observed-grid interpolant failed an independent non-fitting point");
    const auto far = local_displacement(refined.proposed, {.75, .5});
    require(std::hypot(far.x - .004, far.y - .002) < 1e-15,
            "New compact supports changed the disjoint prior region");
    std::reverse(fitting.begin(), fitting.end());
    const auto permuted = refine_local_deformation_observed_grid(prior, fitting);
    require(permuted.available && permuted.proposed.centres.size() == refined.proposed.centres.size(),
            "Observed-grid basis depends on observation order");
    for (std::size_t i = 0; i < refined.proposed.centres.size(); ++i)
        require(permuted.proposed.centres[i].x == refined.proposed.centres[i].x &&
                    permuted.proposed.centres[i].y == refined.proposed.centres[i].y &&
                    std::hypot(permuted.proposed.coefficients[i].x - refined.proposed.coefficients[i].x,
                               permuted.proposed.coefficients[i].y - refined.proposed.coefficients[i].y) <
                        1e-10,
                "Fixed observed cells or QR solution changed under row permutation");
    auto full = prior;
    full.centres.resize(128, {.75, .5});
    full.coefficients.resize(128, {0, 0});
    const auto refused = refine_local_deformation_observed_grid(full, fitting);
    require(!refused.available && refused.status == "refused_observed_basis_budget" &&
                refused.proposed.centres.size() == full.centres.size(),
            "Observed-grid work budget silently truncated its fitting evidence");
    LocalDeformation off_grid;
    off_grid.radius = .05;
    off_grid.centres = {{.5001, .5001}};
    off_grid.coefficients = {{0, 0}};
    require(certify_local_deformation(off_grid), "Zero off-grid prior is invalid");
    const Point2d canonical{16.5 / 32, 12.5 / 24};
    std::vector<LocalDisplacement> nearby;
    for (int y = -2; y <= 2; ++y)
        for (int x = -2; x <= 2; ++x) {
            const Point2d p{canonical.x + .001 * x, canonical.y + .001 * y};
            const auto r = std::hypot(p.x - canonical.x, p.y - canonical.y) / .05;
            const auto w = std::pow(1 - r, 4) * (1 + 4 * r);
            nearby.push_back({p, {.003 * w, 0}});
        }
    const auto expanded = refine_local_deformation_observed_grid(off_grid, nearby);
    require(expanded.available && expanded.added_centres == 1 && expanded.proposed.centres.size() == 2 &&
                expanded.proposed.centres[1].x == canonical.x && expanded.proposed.centres[1].y == canonical.y,
            "A distinct off-grid prior function incorrectly suppressed the canonical grid function");
    const Point2d check_new{canonical.x + .004, canonical.y - .003};
    const auto rr = std::hypot(check_new.x - canonical.x, check_new.y - canonical.y) / .05;
    const auto actual_new = local_displacement(expanded.proposed, check_new);
    require(std::abs(actual_new.x - .003 * std::pow(1 - rr, 4) * (1 + 4 * rr)) < 2e-5,
            "Canonical grid function was not recovered on an independent point");
    const auto repeated = refine_local_deformation_observed_grid(expanded.proposed, nearby);
    require(repeated.available && repeated.added_centres == 0 && repeated.proposed.centres.size() == 2,
            "An identical canonical function was appended twice");
}
void cancelling_supports() {
    LocalDeformation d;
    d.radius = .1;
    d.centres = {{.4, .5}, {.4001, .5}};
    d.coefficients = {{.1, 0}, {-.1, 0}};
    require(2 * .1 * 2.109375 / .1 > 1 && certify_local_deformation(d) && d.lipschitz_bound < .021,
            "Nearby opposing kernels lost their global Hessian cancellation certificate");
    for (double x : {.31, .35, .4, .45, .49}) {
        const Point2d p{x, .5};
        const auto q = deform_local_point(d, p);
        const auto recovered = invert_local_point(d, q);
        require(recovered && std::hypot(recovered->x - p.x, recovered->y - p.y) < 1e-10,
                "Certified cancelling kernels did not have a unique inverse");
    }
    auto changed = d;
    changed.coefficients[1] = {.1, 0};
    require(!certify_local_deformation(changed), "Opposite-sign proof was reused for a same-sign fold");
    changed = d;
    changed.centres[1].x = .55;
    require(!certify_local_deformation(changed), "Cancellation was assumed for distant supports");
    LocalDeformation second_difference;
    second_difference.radius = .1;
    second_difference.centres = {{.499, .5}, {.5, .5}, {.501, .5}};
    second_difference.coefficients = {{.5, 0}, {-1, 0}, {.5, 0}};
    // ||D^3 phi||<=480/R^3 and the integral second-difference identity
    // independently give ||D displacement|| <= .5*.001^2*480/.1^3=.24.
    require(certify_local_deformation(second_difference) && second_difference.lipschitz_bound<1,
            "First-order cell remainder lost an analytically contractive second-difference field");
    const Point2d p{.512,.507};
    const auto q=deform_local_point(second_difference,p);
    const auto recovered=invert_local_point(second_difference,q);
    require(recovered && std::hypot(recovered->x-p.x,recovered->y-p.y)<1e-10,
            "Second-order certified field failed its inverse control");
}
void fixed_basis_refinement() {
    LocalDeformation baseline;
    baseline.radius = .3;
    baseline.centres = {{.3, .5}, {1.05, .5}};
    baseline.coefficients = {{.003, -.001}, {-.0015, .0005}};
    require(certify_local_deformation(baseline), "Boundary-basis prior must be certified");
    const auto saved = baseline;
    const std::array<Point2d, 2> truth{{{.005, .0005}, {-.0025, .0015}}};
    const auto displacement = [&](Point2d p) {
        Point2d result{};
        for (std::size_t i = 0; i < 2; ++i) {
            const auto q = oracle(p, baseline.centres[i], truth[i], baseline.radius);
            result.x += q.x - p.x;
            result.y += q.y - p.y;
        }
        return result;
    };
    std::vector<LocalDisplacement> observations;
    for (unsigned y = 0; y <= 5; ++y)
        for (unsigned x = 0; x <= 20; ++x) {
            const Point2d p{.05 + .045 * x, .1 + .16 * y};
            observations.push_back({p, displacement(p)});
        }
    const auto refined = refine_local_deformation_basis(baseline, observations);
    require(refined.available && refined.amount == 1 &&
                refined.fitting_residuals.size() == observations.size() &&
                refined.final_squared_error < refined.initial_squared_error,
            "Fixed boundary basis did not improve every-observation coefficient objective");
    for (std::size_t i = 0; i < 2; ++i) {
        require(refined.proposed.centres[i].x == saved.centres[i].x &&
                    refined.proposed.centres[i].y == saved.centres[i].y &&
                    baseline.coefficients[i].x == saved.coefficients[i].x &&
                    baseline.coefficients[i].y == saved.coefficients[i].y,
                "Refinement moved a frozen centre or mutated the previous model");
    }
    const Point2d heldout{.98, .57};
    const auto expected = displacement(heldout), actual = local_displacement(refined.proposed, heldout);
    require(std::hypot(expected.x - actual.x, expected.y - actual.y) < 2e-6,
            "Refined field disagrees with independent untrained boundary-point polynomial");
    auto reversed = observations;
    std::reverse(reversed.begin(), reversed.end());
    const auto permuted = refine_local_deformation_basis(baseline, reversed);
    for (std::size_t i = 0; i < 2; ++i)
        require(std::hypot(permuted.proposed.coefficients[i].x - refined.proposed.coefficients[i].x,
                           permuted.proposed.coefficients[i].y - refined.proposed.coefficients[i].y) < 1e-13,
                "Fitting input order changed a fixed-basis refinement");
    LocalDeformation near;
    near.radius = .2;
    near.centres = {{.5, .5}};
    near.coefficients = {{.09, 0}};
    require(certify_local_deformation(near), "Trust-region prior must be injective");
    std::vector<LocalDisplacement> steep;
    for (unsigned x = 0; x < 15; ++x) {
        const Point2d p{.36 + .02 * x, .5};
        const auto q = oracle(p, {.5, .5}, {.11, 0}, .2);
        steep.push_back({p, {q.x - p.x, q.y - p.y}});
    }
    const auto bounded = refine_local_deformation_basis(near, steep);
    require(bounded.available && bounded.amount > 0 && bounded.amount < 1 &&
                bounded.proposed.lipschitz_bound < 1,
            "An uncertified full increment escaped the geometry-only trust region");
    auto wrong = observations;
    wrong[0].point.x = 1.1;
    rejects([&] { (void)refine_local_deformation_basis(baseline, wrong); });
    rejects([&] { (void)refine_local_deformation_basis(baseline, observations, 0); });
    std::cout << "fixed-basis refinement heldout_error="
              << std::hypot(expected.x - actual.x, expected.y - actual.y)
              << " certified_step=" << bounded.amount << '\n';
}
void separated_supports() {
    // Known counterexample to summing maxima from disjoint supports. Each map
    // has exact derivative bound 0.6328125; their sum 1.265625 is unattainable.
    for (Point2d coefficient : {Point2d{.03, 0}, Point2d{0, .03}, Point2d{.018, .024}, Point2d{-.024, .018}})
        for (double scale : {.5, 1., 2.}) {
            LocalDeformation field;
            field.radius = .1 * scale;
            field.centres = {{.2 * scale, .5 * scale}, {.8 * scale, .5 * scale}};
            field.coefficients.assign(2, {coefficient.x * scale, coefficient.y * scale});
            require(certify_local_deformation(field), "Disjoint known-safe maps were rejected");
            const double exact = .03 * 2.109375 / .1;
            require(field.lipschitz_bound >= exact && field.lipschitz_bound - exact < 1e-13,
                    "Component bound differs from analytic disjoint-support oracle");
            for (int y = -4; y <= 24; ++y)
                for (int x = -4; x <= 24; ++x) {
                    const Point2d p{x * scale / 20, y * scale / 20};
                    auto expected = p;
                    for (std::size_t i = 0; i < 2; ++i) {
                        const auto q = oracle(p, field.centres[i], field.coefficients[i], field.radius);
                        expected.x += q.x - p.x;
                        expected.y += q.y - p.y;
                    }
                    const auto q = deform_local_point(field, p);
                    require(std::hypot(q.x - expected.x, q.y - expected.y) < 1e-14,
                            "Certification changed the geometric field");
                    const auto inverse = invert_local_point(field, q, 1e-11);
                    require(inverse && std::hypot(inverse->x - p.x, inverse->y - p.y) < 1e-11,
                            "Certified disjoint inverse missed the independent known source");
                }
            auto forged = field;
            forged.lipschitz_bound = .1;
            rejects([&] { (void)local_displacement(forged, {.2, .5}); });
            auto resized = field;
            resized.radius *= .1;
            rejects([&] { (void)local_displacement(resized, {.2, .5}); });
            auto changed = field;
            changed.coefficients[0] = {.2 * scale, 0};
            rejects([&] { (void)local_displacement(changed, {.2, .5}); });
            // Same object/size, changed contents: cached support components must
            // not turn two coincident controls into the old disjoint certificate.
            field.centres[1] = field.centres[0];
            rejects([&] { (void)local_displacement(field, {.2, .5}); });
            require(!certify_local_deformation(field), "Unsafe overlap was certified");
        }
    const std::array<LocalDisplacement, 2> points{{{{.2, .5}, {.03, 0}}, {{.8, .5}, {.03, 0}}}};
    const auto fit = fit_local_deformation(points, .1);
    require(fit.available && fit.fitting_residuals.size() == 2,
            "General fitter did not use the support-component certificate");
    LocalDeformation chain;
    chain.radius = .1;
    chain.centres = {{0, .5}, {.15, .5}, {.3, .5}};
    chain.coefficients.assign(3, {.02, 0});
    require(certify_local_deformation(chain) && chain.lipschitz_bound < 1,
            "Cell-wise Hessian proof did not certify a safe transitive support chain");
    for (unsigned y = 0; y <= 50; ++y)
        for (unsigned x = 0; x <= 100; ++x) {
            const Point2d p{-.1 + .005 * x, .4 + .004 * y};
            double a = 0, b = 0;
            for (double centre : {0., .15, .3}) {
                const auto u = p.x - centre, v = p.y - .5, r = std::hypot(u, v) / .1;
                if (r < 1) {
                    const auto g = -.02 * 20 * std::pow(1 - r, 3) / .01;
                    a += g * u;
                    b += g * v;
                }
            }
            require(std::hypot(a, b) <= chain.lipschitz_bound + 1e-12,
                    "Spatial no-fold bound understated an independent analytic Jacobian");
        }
    LocalDeformation narrow;
    narrow.radius = .0002;
    narrow.centres = {{0, 0}, {.123456, .654321}};
    narrow.coefficients = {{0, 0}, {.00011, 0}};
    require(!certify_local_deformation(narrow),
            "A fold narrower than the global sampling grid escaped the Hessian remainder");
    // A zero coefficient is the zero function, not a geometric bridge.
    chain.coefficients = {{.03, 0}, {0, 0}, {.03, 0}};
    require(certify_local_deformation(chain), "Zero function created a false support bridge");
    auto invalid = chain;
    invalid.coefficients.pop_back();
    rejects([&] { (void)certify_local_deformation(invalid); });
}
void interpolation_basis_consistency() {
    const std::array<LocalDisplacement,4> points{{{{.35,.4},{.002,-.001}},{{.5,.4},{-.001,.003}},
                                                {{.35,.55},{.003,.002}},{{.5,.55},{-.002,-.001}}}};
    std::vector<Point2d> centres;for(auto p:points)centres.push_back(p.point);
    const auto interpolation=fit_local_deformation(points,.4),basis=fit_local_deformation_basis(points,centres,.4);
    require(interpolation.available && basis.available,"Kernel-prior equivalence controls were not certified");
    double maximum=0;
    for(unsigned y=0;y<=20;++y)for(unsigned x=0;x<=20;++x) {
        const Point2d p{.2+.025*x,.2+.025*y};
        const auto a=local_displacement(interpolation.proposed,p),b=local_displacement(basis.proposed,p);
        maximum=std::max(maximum,std::hypot(a.x-b.x,a.y-b.y));
    }
    std::cout<<"same centres: interpolation/basis map difference "<<maximum<<'\n';
    require(maximum<1e-10,"Interpolation and fixed-basis fitting use incompatible geometric priors");
}
} // namespace
int main() {
    try {
        analytic();
        multiple();
        smooth_basis();
        invalid();
        separated_supports();
        fixed_basis_refinement();
        observed_grid_refinement();
        cancelling_supports();
        interpolation_basis_consistency();
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
