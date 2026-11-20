#include "panorama/spherical_coverage.hpp"

#include "panorama/detail/rounded_interval.hpp"
#include <array>
#include <bit>
#include <stdexcept>

namespace panorama {
namespace {
using detail::Interval;
using detail::absolute;
using detail::down;
using detail::interval;
using detail::square;
using detail::square_root;
using detail::up;

struct FaceBox {
    double x0, y0, x1, y1;
};
enum class Membership { outside, inside, unproved };
enum Evidence : unsigned { observed = 1, missing = 2, unresolved = 4 };

bool disjoint(Interval a, Interval b) { return a.hi < b.lo || b.hi < a.lo; }

struct Aperture {
    const RotationCamera &camera;
    std::array<Interval, 2> low, high, ideal_limits;
    bool monotone = false;

    explicit Aperture(const RotationCamera &c) : camera(c) {
        const auto &k = c.intrinsics();
        low = {interval(-.5) - interval(k.cx), interval(-.5) - interval(k.cy)};
        high = {interval(k.width - .5) - interval(k.cx), interval(k.height - .5) - interval(k.cy)};
        const Interval x{low[0].lo, high[0].hi}, y{low[1].lo, high[1].hi};
        const auto rho = (square(x) + square(y)) / interval(c.aperture_radius_squared());
        const auto beta = interval(c.division_coefficient());
        const auto safe = interval(1) - absolute(beta) * Interval{0, rho.hi};
        monotone = safe.lo > 0;
        if (c.division_coefficient() == 0) {
            ideal_limits = {x, y};
        } else if (monotone) {
            const auto divisor = interval(1) + beta * Interval{0, rho.hi};
            ideal_limits = {x / divisor, y / divisor};
        }
    }

    Membership classify(const std::array<Interval, 3> &direction) const {
        const auto &r = camera.camera_to_world();
        const auto &k = camera.intrinsics();
        std::array<Interval, 3> native{};
        for (std::size_t c = 0; c < 3; ++c) {
            native[c] = interval(r[c]) * direction[0] + interval(r[3+c]) * direction[1] +
                        interval(r[6+c]) * direction[2];
        }
        const auto z = native[2];
        if (z.hi <= 0)
            return Membership::outside;
        if (!monotone)
            return Membership::unproved;
        const auto x = native[0] * interval(k.fx);
        const auto y = native[1] * interval(k.fy);
        // A homogeneous necessary condition also works for a box crossing the
        // back/front horizon. Only the positive-depth part could be visible.
        const Interval positive_z{std::max(z.lo, 0.), z.hi};
        if (disjoint(x, ideal_limits[0] * positive_z) || disjoint(y, ideal_limits[1] * positive_z))
            return Membership::outside;
        if (z.lo <= 0)
            return Membership::unproved;

        if (camera.division_coefficient() == 0) {
            // No interval quotient needed for a plain rectangular pinhole.
            if ((x - low[0]*z).lo >= 0 && (high[0]*z - x).lo >= 0 &&
                (y - low[1]*z).lo >= 0 && (high[1]*z - y).lo >= 0)
                return Membership::inside;
            return Membership::unproved;
        }
        const auto u = x / z, v = y / z;
        const auto discriminant = interval(1) -
            interval(4) * interval(camera.division_coefficient()) *
            (square(u) + square(v)) / interval(camera.aperture_radius_squared());
        if (discriminant.hi < 0)
            return Membership::outside;
        if (discriminant.lo <= 0)
            return Membership::unproved;
        const auto gain = interval(2) / (interval(1) + square_root(discriminant));
        const auto px = u * gain, py = v * gain;
        if (disjoint(px, {low[0].lo, high[0].hi}) || disjoint(py, {low[1].lo, high[1].hi}))
            return Membership::outside;
        if (px.lo >= low[0].hi && px.hi <= high[0].lo && py.lo >= low[1].hi && py.hi <= high[1].lo)
            return Membership::inside;
        return Membership::unproved;
    }
};

std::array<Interval, 3> cube_direction(std::size_t face, FaceBox b) {
    std::array<Interval, 3> d{};
    d[face/2] = interval(face%2 ? -1 : 1);
    const std::array<Interval, 2> free{{{b.x0,b.x1},{b.y0,b.y1}}};
    std::size_t j = 0;
    for (std::size_t i = 0; i < d.size(); ++i)
        if (i != face/2)
            d[i] = free[j++];
    return d;
}

Membership covering_union(const std::vector<Aperture> &apertures, const std::array<Interval, 3> &direction) {
    bool outside = true;
    for (const auto &aperture : apertures) {
        const auto membership = aperture.classify(direction);
        if (membership == Membership::inside)
            return Membership::inside;
        outside &= membership == Membership::outside;
    }
    return outside ? Membership::outside : Membership::unproved;
}

double lower_solid_angle(FaceBox b) {
    // Jacobian of the radial map of the cube to the unit sphere.
    const auto squared = interval(1) + square({b.x0,b.x1}) + square({b.y0,b.y1});
    const auto dx = interval(b.x1-b.x0), dy = interval(b.y1-b.y0);
    const auto area = dx * dy;
    const auto straightforward = area / (squared * square_root(squared));

    // For density f = rho^(-3/2), the Hessian is
    // -3*rho^(-5/2)*I + 15*rho^(-7/2)*(u,v)*(u,v)^T.
    // The second term is positive semidefinite. Use a lower Hessian
    // bound, then integrate the Taylor inequality around the midpoint.
    // The linear term vanishes on the symmetric rectangle.
    const auto u = interval((b.x0+b.x1)/2), v = interval((b.y0+b.y1)/2);
    const auto centre_squared = interval(1) + square(u) + square(v);
    const auto centre = interval(1) / (centre_squared * square_root(centre_squared));
    const auto lower_radius = interval(squared.lo);
    const auto curvature = interval(1) / (square(lower_radius) * square_root(lower_radius));
    const auto mean = centre - curvature * (square(dx) + square(dy)) / interval(8);
    return std::max(straightforward.lo, (area * mean).lo);
}

struct Walk {
    const std::vector<Aperture> &apertures;
    const ContinuousCoverageConfig &config;
    ContinuousSphericalCoverage result;
    double observed_angle_lower = 0, missing_angle_lower = 0;

    unsigned visit(std::size_t face, FaceBox b, std::size_t depth) {
        if (result.visited_cells >= config.maximum_cells) {
            result.budget_exhausted = true;
            ++result.unproved_leaves;
            return unresolved;
        }
        ++result.visited_cells;
        const auto membership = covering_union(apertures, cube_direction(face, b));
        if (membership == Membership::inside) {
            ++result.covered_leaves;
            observed_angle_lower = down(observed_angle_lower + lower_solid_angle(b));
            return observed;
        }
        if (membership == Membership::outside) {
            ++result.empty_leaves;
            missing_angle_lower = down(missing_angle_lower + lower_solid_angle(b));
            return missing;
        }
        if (depth == config.maximum_depth) {
            ++result.unproved_leaves;
            return unresolved;
        }
        const auto x = (b.x0+b.x1)/2, y = (b.y0+b.y1)/2;
        unsigned evidence = 0;
        for (auto child : {FaceBox{b.x0,b.y0,x,y}, FaceBox{x,b.y0,b.x1,y},
                           FaceBox{b.x0,y,x,b.y1}, FaceBox{x,y,b.x1,b.y1}})
            evidence |= visit(face, child, depth+1);
        return evidence;
    }
};
} // namespace

ContinuousSphericalCoverage certify_spherical_coverage(std::span<const RotationCamera> cameras,
                                                         const ContinuousCoverageConfig &config) {
    const auto side = config.face_side;
    if (cameras.empty() || cameras.size() > 15 || !std::has_single_bit(side) || side<2 || side>128 ||
        config.maximum_depth>8 || !config.maximum_cells || config.maximum_cells>2000000)
        throw std::invalid_argument("Invalid continuous spherical coverage budget");
    std::vector<Aperture> apertures;
    for (const auto &camera : cameras)
        apertures.emplace_back(camera);
    Walk walk{apertures, config, {}};
    walk.result.face_side = side;
    walk.result.cells.reserve(6 * side * side);
    const auto edge = [side](std::size_t i) { return 2. * i / side - 1; };
    for (std::size_t face=0; face<6; ++face)
        for (std::size_t y=0; y<side; ++y)
            for (std::size_t x=0; x<side; ++x) {
                const auto flags = walk.visit(face, {edge(x),edge(y),edge(x+1),edge(y+1)}, 0);
                const auto state = flags==observed ? CubeCoverageCell::covered :
                    flags==missing ? CubeCoverageCell::empty :
                    (flags&(observed|missing))==(observed|missing) ? CubeCoverageCell::mixed :
                    CubeCoverageCell::unproved;
                walk.result.cells.push_back(state);
            }
    // 4*pi is strictly below this binary64 constant.
    constexpr double sphere_angle_upper = 0x1.921fb54442d19p+3;
    auto &out = walk.result;
    out.covered_fraction_lower = std::max(0., down(walk.observed_angle_lower / sphere_angle_upper));
    out.covered_fraction_upper = std::min(1., up(1 - down(walk.missing_angle_lower / sphere_angle_upper)));
    if (out.full())
        out.covered_fraction_lower = out.covered_fraction_upper = 1;
    else if (!out.covered_leaves && !out.unproved_leaves)
        out.covered_fraction_lower = out.covered_fraction_upper = 0;
    return std::move(out);
}

ContinuousHorizonCoverage certify_rotation_horizon(std::span<const RotationCamera> cameras,
                                                    std::size_t reference) {
    if (cameras.empty() || cameras.size()>15 || reference>=cameras.size())
        throw std::invalid_argument("Invalid continuous horizon camera rig");
    std::vector<Aperture> apertures;
    for (const auto &camera : cameras)
        apertures.emplace_back(camera);
    const auto &orientation = cameras[reference].camera_to_world();
    ContinuousHorizonCoverage result;
    constexpr std::size_t initial_segments=32, depth_limit=8, cell_budget=32768;
    const auto visit = [&](auto &&self, std::size_t side, double lo, double hi, std::size_t depth)->void {
        if (result.visited>=cell_budget) {
            ++result.unproved;
            return;
        }
        ++result.visited;
        const auto fixed=interval(side%2 ? -1 : 1);
        const Interval variable{lo,hi};
        const Interval x=side<2?fixed:variable, z=side<2?variable:fixed;
        std::array<Interval,3> world{};
        for (std::size_t k=0;k<3;++k)
            world[k]=interval(orientation[3*k])*x + interval(orientation[3*k+2])*z;
        const auto membership=covering_union(apertures,world);
        if (membership==Membership::inside) {
            ++result.covered;
        } else if (membership==Membership::outside) {
            ++result.empty;
        } else if (depth==depth_limit) {
            ++result.unproved;
        } else {
            const auto middle=(lo+hi)/2;
            self(self,side,lo,middle,depth+1);
            self(self,side,middle,hi,depth+1);
        }
    };
    for (std::size_t side=0;side<4;++side)
        for (std::size_t i=0;i<initial_segments;++i)
            visit(visit,side,2.*i/initial_segments-1,2.*(i+1)/initial_segments-1,0);
    return result;
}
} // namespace panorama
