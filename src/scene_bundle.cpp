#include "panorama/scene_bundle.hpp"
#include "panorama/detail/normal_rank.hpp"
#include "panorama/detail/scene_bundle_projection.hpp"
#include "panorama/division_lens.hpp"
#include "panorama/rotation_camera_bundle.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace panorama {
namespace {
using V = std::array<double,3>;
using M = std::array<double,9>;
V components(Direction3d p) { return {p.x,p.y,p.z}; }
double dot(V a, V b) {
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}
V difference(Direction3d a, Direction3d b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
double length(V a) { return std::hypot(a[0],a[1],a[2]); }
Direction3d moved(Direction3d p, V d, double step) {
    return {p.x+step*d[0],p.y+step*d[1],p.z+step*d[2]};
}
constexpr auto absent = std::numeric_limits<std::size_t>::max();
constexpr auto infinite = std::numeric_limits<double>::infinity();
} // namespace

std::optional<detail::SceneBundleProjection> detail::scene_bundle_projection(
    const RotationCamera &camera, Direction3d centre, Direction3d point) {
    const auto v = difference(point,centre);
    const auto &r = camera.camera_to_world();
    const V x = {dot({r[0],r[3],r[6]},v),dot({r[1],r[4],r[7]},v),dot({r[2],r[5],r[8]},v)};
    if (!std::isfinite(x[2]) || x[2] <= 0)
        return {};
    const auto &k = camera.intrinsics();
    const Point2d ideal{k.fx*(x[0]/x[2]),k.fy*(x[1]/x[2])};
    if (!std::isfinite(ideal.x) || !std::isfinite(ideal.y))
        return {};
    const auto native = division_native_offset(ideal,camera.aperture_radius_squared(),camera.division_coefficient());
    if (!native)
        return {};
    const Point2d pixel{k.cx+native->offset.x,k.cy+native->offset.y};
    if (pixel.x < -.5 || pixel.y < -.5 || pixel.x > k.width-.5 || pixel.y > k.height-.5)
        return {};
    SceneBundleProjection result{};
    result.pixel = pixel;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        const auto a = (k.fx*r[3*axis]-ideal.x*r[3*axis+2])/x[2];
        const auto b = (k.fy*r[3*axis+1]-ideal.y*r[3*axis+2])/x[2];
        for (std::size_t row = 0; row < 2; ++row) {
            auto &d = result.point_jacobian[row][axis];
            d = native->jacobian[row][0]*a+native->jacobian[row][1]*b;
            if (!std::isfinite(d))
                return {};
        }
    }
    // For a left/world rotation R' = exp(delta) R, the change in the
    // world vector before projection is v cross delta.
    for (std::size_t row = 0; row < 2; ++row) {
        const auto &j = result.point_jacobian[row];
        result.rotation_jacobian[row] = {j[1]*v[2]-j[2]*v[1],j[2]*v[0]-j[0]*v[2],j[0]*v[1]-j[1]*v[0]};
        if (!std::isfinite(length(result.rotation_jacobian[row])))
            return {};
    }
    return result;
}

namespace {
struct Layout {
    std::vector<std::array<std::size_t,6>> camera;
    std::size_t parameters = 0;
};
struct PointCross {
    std::size_t camera;
    V normal{};
};
struct PointNormal {
    std::size_t track;
    M matrix{};
    V gradient{};
    std::vector<PointCross> cross;
};
struct Normal {
    std::vector<double> matrix,gradient;
    std::vector<PointNormal> points;
};

bool cholesky(std::span<double> a, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j <= i; ++j) {
            double v = a[i*n+j];
            for (std::size_t k = 0; k < j; ++k)
                v -= a[i*n+k]*a[j*n+k];
            if (i == j) {
                if (!(v > 0) || !std::isfinite(v))
                    return false;
                a[i*n+j] = std::sqrt(v);
            } else {
                a[i*n+j] = v/a[j*n+j];
            }
        }
    return true;
}
void solve_factor(std::span<const double> lower, std::span<double> values) {
    const auto n = values.size();
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < i; ++j)
            values[i] -= lower[i*n+j]*values[j];
        values[i] /= lower[i*n+i];
    }
    for (std::size_t i = n; i-- > 0;) {
        for (std::size_t j = i+1; j < n; ++j)
            values[i] -= lower[j*n+i]*values[j];
        values[i] /= lower[i*n+i];
    }
}

double evaluate(std::span<const RotationCamera> cameras, std::span<const Direction3d> centres,
                std::span<const std::optional<Direction3d>> points, std::span<const SceneTrack> tracks,
                const Layout &layout, double huber, Normal *normal = nullptr) {
    double total = 0;
    const auto n = layout.parameters;
    if (normal) {
        normal->matrix.assign(n*n,0);
        normal->gradient.assign(n,0);
        normal->points.clear();
    }
    for (std::size_t i = 0; i < points.size(); ++i) {
        if (!points[i])
            continue;
        PointNormal point{i,{},{},{}};
        for (const auto &o : tracks[i].observations) {
            const auto p = detail::scene_bundle_projection(cameras[o.frame],centres[o.frame],*points[i]);
            if (!p)
                return infinite;
            const std::array residual{p->pixel.x-o.pixel.x,p->pixel.y-o.pixel.y};
            const double error = std::hypot(residual[0],residual[1])/o.pixel_sigma;
            total += o.weight * (error <= huber ? .5*error*error : huber*(error-.5*huber));
            if (!normal)
                continue;
            const double weight = (o.weight/(o.pixel_sigma*o.pixel_sigma)) * (error <= huber ? 1 : huber/error);
            const auto &indices = layout.camera[o.frame];
            std::array<std::array<double,6>,2> camera_derivatives{};
            for (std::size_t row = 0; row < 2; ++row) {
                const auto &j = p->point_jacobian[row];
                for (std::size_t k = 0; k < 3; ++k) {
                    camera_derivatives[row][k] = p->rotation_jacobian[row][k];
                    camera_derivatives[row][3+k] = -j[k];
                    point.gradient[k] += weight*j[k]*residual[row];
                    for (std::size_t l = 0; l < 3; ++l)
                        point.matrix[3*k+l] += weight*j[k]*j[l];
                }
            }
            for (std::size_t a = 0; a < 6; ++a) {
                if (indices[a] == absent)
                    continue;
                PointCross cross{indices[a],{}};
                for (std::size_t row = 0; row < 2; ++row) {
                    const double ja = weight*camera_derivatives[row][a];
                    normal->gradient[indices[a]] += ja*residual[row];
                    for (std::size_t b = 0; b < 6; ++b)
                        if (indices[b] != absent)
                            normal->matrix[indices[a]*n+indices[b]] += ja*camera_derivatives[row][b];
                    for (std::size_t k = 0; k < 3; ++k)
                        cross.normal[k] += ja*p->point_jacobian[row][k];
                }
                point.cross.push_back(cross);
            }
        }
        if (normal)
            normal->points.push_back(std::move(point));
    }
    return total;
}

struct ReducedNormal {
    bool valid = false;
    std::vector<double> matrix, gradient;
    std::vector<M> point_factors;
};
ReducedNormal reduce(const Normal &full, std::span<const double> scale, double damping) {
    const auto n = scale.size();
    ReducedNormal out{false,full.matrix,full.gradient,{}};
    out.point_factors.reserve(full.points.size());
    for (const auto &p : full.points) {
        auto factor = p.matrix;
        for (std::size_t i = 0; i < 3; ++i)
            factor[4*i] *= 1+damping;
        if (!cholesky(factor,3))
            return out;
        out.point_factors.push_back(factor);
        auto p_gradient = p.gradient;
        solve_factor(factor,p_gradient);
        for (const auto &a : p.cross) {
            out.gradient[a.camera] -= dot(a.normal,p_gradient);
            auto cross = a.normal;
            solve_factor(factor,cross);
            for (const auto &b : p.cross)
                out.matrix[b.camera*n+a.camera] -= dot(b.normal,cross);
        }
    }
    for (std::size_t a = 0; a < n; ++a) {
        out.gradient[a] /= scale[a];
        out.matrix[a*n+a] = out.matrix[a*n+a]/(scale[a]*scale[a])+damping;
        for (std::size_t b = 0; b < a; ++b) {
            const auto symmetric = .5*(out.matrix[a*n+b]+out.matrix[b*n+a])/(scale[a]*scale[b]);
            out.matrix[a*n+b] = out.matrix[b*n+a] = symmetric;
        }
    }
    out.valid = true;
    return out;
}
V camera_delta(std::span<const double> delta, std::span<const std::size_t,3> ids) {
    V out{};
    for (std::size_t axis = 0; axis < 3; ++axis)
        if (ids[axis] != absent)
            out[axis] = delta[ids[axis]];
    return out;
}
std::vector<double> diagonal_scaling(const Normal &normal, std::size_t n) {
    std::vector<double> scale(n);
    for (std::size_t i = 0; i < n; ++i)
        scale[i] = std::sqrt(std::max(normal.matrix[i*n+i],1e-30));
    return scale;
}
struct CentreAnchor { std::size_t frame, axis, parameter; };
std::optional<CentreAnchor> select_centre_anchor(
    const Layout &layout, std::span<const double> scaled_normal) {
    const auto n = layout.parameters;
    std::optional<CentreAnchor> best;
    double best_pivot = 0;
    for (std::size_t frame = 0; frame < layout.camera.size(); ++frame)
        for (std::size_t axis = 0; axis < 3; ++axis) {
            const auto parameter = layout.camera[frame][3+axis];
            if (parameter == absent)
                continue;
            std::vector<double> minor;
            minor.reserve((n-1)*(n-1));
            for (std::size_t i = 0; i < n; ++i)
                if (i != parameter)
                    for (std::size_t j = 0; j < n; ++j)
                        if (j != parameter)
                            minor.push_back(scaled_normal[i*n+j]);
            const auto [rank,pivot] = detail::normal_rank(std::move(minor),n-1);
            if (rank == n-1 && pivot > best_pivot) {
                best_pivot = pivot;
                best = CentreAnchor{frame,axis,parameter};
            }
        }
    return best;
}
} // namespace

SceneBundle refine_scene_bundle(std::span<const RotationCamera> cameras, std::span<const SceneTrack> tracks,
                                const ScenePositionSeed &seed, std::size_t reference,
                                const SceneBundleConfig &config) {
    if (cameras.size() < 2 || cameras.size() > 15 || reference >= cameras.size() || tracks.size() > 4096 ||
        !config.maximum_iterations || config.maximum_iterations > 100 || !config.maximum_damping_trials ||
        config.maximum_damping_trials > 16 || !std::isfinite(config.huber_pixels) || config.huber_pixels <= 0 ||
        !std::isfinite(config.initial_damping) || config.initial_damping <= 0)
        throw std::invalid_argument("Invalid joint scene bundle budget or loss");
    SceneBundle result;
    result.input_tracks = tracks.size();
    result.camera_parameters = 6*(cameras.size()-1)-1;
    result.unconstrained_parameters = result.camera_parameters;
    result.status = "refused_no_initial_scene";
    if (seed.centres.empty())
        return result;
    if (seed.centres.size() != cameras.size() || seed.points.size() != tracks.size())
        throw std::invalid_argument("Scene bundle initialization is not aligned to its cameras and tracks");

    double gauge = 0;
    for (std::size_t f = 0; f < cameras.size(); ++f) {
        const auto d = difference(seed.centres[f],seed.centres[reference]);
        if (!std::isfinite(length(d)))
            throw std::invalid_argument("Scene bundle has a nonfinite centre");
        for (std::size_t axis = 0; axis < 3; ++axis)
            if (std::abs(d[axis]) > gauge) {
                gauge = std::abs(d[axis]);
                result.gauge_frame = f;
                result.gauge_axis = axis;
            }
    }
    if (!(gauge > 1e-12))
        return result;
    for (std::size_t id = 0; id < tracks.size(); ++id) {
        if (!seed.points[id])
            continue;
        const auto &t = tracks[id];
        if (t.status != SceneTrackStatus::usable || t.observations.size() < 2 ||
            !std::isfinite(length(components(*seed.points[id]))))
            throw std::invalid_argument("Invalid initialized scene landmark");
        for (std::size_t i = 0; i < t.observations.size(); ++i) {
            const auto &o = t.observations[i];
            if (o.frame >= cameras.size() || (i && t.observations[i-1].frame >= o.frame) ||
                !std::isfinite(o.weight) || o.weight <= 0 || o.weight > 1 ||
                !std::isfinite(o.pixel_sigma) || o.pixel_sigma < 1 || !std::isfinite(o.pixel_sigma*o.pixel_sigma) ||
                !cameras[o.frame].original_direction(o.pixel))
                throw std::invalid_argument("Invalid acquired scene bundle observation");
        }
        ++result.active_tracks;
        result.active_observations += t.observations.size();
    }
    result.status = "refused_insufficient_initialized_observations";
    if (2*result.active_observations < 3*result.active_tracks+result.camera_parameters)
        return result;
    Layout layout;
    layout.camera.resize(cameras.size());
    for (std::size_t f = 0; f < cameras.size(); ++f)
        for (std::size_t k = 0; k < 6; ++k)
            layout.camera[f][k] = f == reference || (f == result.gauge_frame && k == 3+result.gauge_axis)
                ? absent : layout.parameters++;
    result.cameras.assign(cameras.begin(),cameras.end());
    result.centres = seed.centres;
    result.points = seed.points;
    Normal normal;
    const auto first = evaluate(result.cameras,result.centres,result.points,tracks,layout,config.huber_pixels,&normal);
    if (!std::isfinite(first)) {
        result.status = "refused_initial_nonpositive_projection";
        return result;
    }
    result.initial_loss = result.final_loss = first;
    if (config.anchor_one_unobservable_centre) {
        const auto unconstrained = reduce(normal,diagonal_scaling(normal,layout.parameters),0);
        if (unconstrained.valid) {
            const auto [rank,pivot] = detail::normal_rank(unconstrained.matrix,layout.parameters);
            result.initial_unconstrained_rank = rank;
            if (rank+1 == layout.parameters) {
                const auto anchor = select_centre_anchor(layout,unconstrained.matrix);
                if (anchor) {
                    result.anchored_centre_frame = anchor->frame;
                    result.anchored_centre_axis = anchor->axis;
                    for (auto &camera : layout.camera)
                        for (auto &k : camera) {
                            if (k == anchor->parameter)
                                k = absent;
                            else if (k != absent && k > anchor->parameter)
                                --k;
                        }
                    result.camera_parameters = --layout.parameters;
                    evaluate(result.cameras,result.centres,result.points,tracks,layout,config.huber_pixels,&normal);
                }
            }
        }
    }
    const auto n = layout.parameters;
    result.status = "iteration_budget";
    double damping = config.initial_damping;
    for (std::size_t iteration = 0; iteration < config.maximum_iterations; ++iteration) {
        const auto scaling = diagonal_scaling(normal,n);
        const auto undamped = reduce(normal,scaling,0);
        if (!undamped.valid) {
            result.status = "refused_unobservable_landmark";
            break;
        }
        const auto [rank,pivot] = detail::normal_rank(undamped.matrix,n);
        result.numerical_rank = rank;
        result.minimum_scaled_pivot = pivot;
        if (rank != n) {
            result.status = "refused_unobservable_cameras";
            break;
        }
        if (std::ranges::all_of(undamped.gradient,[](double x) { return std::abs(x) <= 1e-10; })) {
            result.status = "stationary";
            break;
        }
        bool accepted = false, small_gain = false;
        for (std::size_t trial = 0; trial < config.maximum_damping_trials; ++trial) {
            auto reduced = reduce(normal,scaling,damping);
            if (!reduced.valid || !cholesky(reduced.matrix,n)) {
                damping *= 10;
                continue;
            }
            for (auto &v : reduced.gradient)
                v = -v;
            solve_factor(reduced.matrix,reduced.gradient);
            for (std::size_t i = 0; i < n; ++i)
                reduced.gradient[i] /= scaling[i];
            if (!std::ranges::all_of(reduced.gradient,[](double v){ return std::isfinite(v); })) {
                damping *= 10;
                continue;
            }
            double step = 1;
            for (const auto &camera : layout.camera) {
                const auto rotation = length(camera_delta(reduced.gradient,std::span(camera).first<3>()));
                const auto translation = length(camera_delta(reduced.gradient,std::span(camera).last<3>()));
                if (rotation > .1)
                    step = std::min(step,.1/rotation);
                if (translation > .25*gauge)
                    step = std::min(step,.25*gauge/translation);
            }
            auto candidate_cameras = result.cameras;
            auto candidate_centres = result.centres;
            auto candidate_points = result.points;
            for (std::size_t f = 0; f < cameras.size(); ++f)
                if (f != reference) {
                    const auto rot = camera_delta(reduced.gradient,std::span(layout.camera[f]).first<3>());
                    candidate_cameras[f] = increment_rotation_camera(candidate_cameras[f],moved({0,0,0},rot,step),0);
                    const auto shift = camera_delta(reduced.gradient,std::span(layout.camera[f]).last<3>());
                    candidate_centres[f] = moved(candidate_centres[f],shift,step);
                }
            for (std::size_t i = 0; i < normal.points.size(); ++i) {
                const auto &p = normal.points[i];
                V delta{};
                for (std::size_t k = 0; k < 3; ++k)
                    delta[k] = -p.gradient[k];
                for (const auto &row : p.cross)
                    for (std::size_t k = 0; k < 3; ++k)
                        delta[k] -= row.normal[k]*reduced.gradient[row.camera];
                solve_factor(reduced.point_factors[i],delta);
                candidate_points[p.track] = moved(*candidate_points[p.track],delta,step);
            }
            Normal candidate_normal;
            const auto cost = evaluate(candidate_cameras,candidate_centres,candidate_points,tracks,layout,
                                       config.huber_pixels,&candidate_normal);
            if (!(cost < result.final_loss)) {
                damping *= 10;
                continue;
            }
            const auto candidate_scaling = diagonal_scaling(candidate_normal,n);
            const auto candidate_reduced = reduce(candidate_normal,candidate_scaling,0);
            const auto [candidate_rank,candidate_pivot] = candidate_reduced.valid
                ? detail::normal_rank(candidate_reduced.matrix,n) : std::pair<std::size_t,double>{0,-1};
            if (candidate_rank != n) {
                // An improving loss can hide a collapsed scale or camera
                // direction. Reject before updating the accepted scene.
                ++result.rank_rejected_trials;
                damping *= 10;
                continue;
            }
            small_gain = result.final_loss-cost <= 1e-12*std::max(1.,result.final_loss);
            normal = std::move(candidate_normal);
            result.cameras = std::move(candidate_cameras);
            result.centres = std::move(candidate_centres);
            result.points = std::move(candidate_points);
            result.final_loss = cost;
            result.numerical_rank = candidate_rank;
            result.minimum_scaled_pivot = candidate_pivot;
            ++result.accepted_steps;
            damping = std::max(1e-14,damping/3);
            accepted = true;
            break;
        }
        if (!accepted || small_gain) {
            result.status = small_gain ? "stationary" : "no_decreasing_acquired_step";
            break;
        }
    }
    result.improved = result.accepted_steps > 0;
    return result;
}
} // namespace panorama
