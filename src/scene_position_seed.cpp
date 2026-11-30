#include "panorama/scene_position_seed.hpp"
#include "panorama/detail/jacobi9.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>

namespace panorama {
namespace {
constexpr std::size_t maximum_centre_parameters = 42;
constexpr auto maximum_cameras = 1 + maximum_centre_parameters / 3;
using CameraLinks = std::array<std::array<bool, maximum_cameras>, maximum_cameras>;
using Vector = std::array<double,3>;
using Equation = std::array<double,3+maximum_centre_parameters>;
using Normal = std::array<std::array<double,maximum_centre_parameters>,maximum_centre_parameters>;
struct PointBackSubstitution {
    std::size_t track;
    std::array<Equation,3> upper;
};
Vector vec(Direction3d d) { return {d.x,d.y,d.z}; }
Direction3d dir(Vector v) { return {v[0],v[1],v[2]}; }
Vector cross(Vector a, Vector b) {
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}
double norm(Vector a) { return std::hypot(a[0],a[1],a[2]); }
double dot(Vector a, Vector b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
Vector scale(Vector v, double multiplier) {
    for (auto &x : v)
        x *= multiplier;
    return v;
}
Vector minus(Vector a, Vector b) { return {a[0]-b[0],a[1]-b[1],a[2]-b[2]}; }
std::size_t centre_offset(std::size_t frame, std::size_t reference) {
    return 3*(frame-(frame>reference));
}
std::optional<Direction3d> acquired_ray(const RotationCamera &camera,Point2d p) {
    return camera.original_direction(p);
}
std::optional<Direction3d> acquired_ray(const CalibratedRayCamera &camera,Point2d p) {
    const auto ray = camera.direction(p);
    if (!ray)
        return {};
    const auto length = norm(vec(*ray));
    return length > 0 && std::isfinite(length) ? std::optional(dir(scale(vec(*ray),1/length))) : std::nullopt;
}
double observed_depth(const RotationCamera &camera,Point2d,Vector relative) {
    return dot(relative,vec(camera.optical_axis()));
}
double observed_depth(const CalibratedRayCamera &camera,Point2d pixel,Vector relative) {
    return dot(relative,vec(acquired_ray(camera,pixel).value()));
}
std::optional<Point2d> acquired_coordinate(const RotationCamera &camera,Direction3d ray) {
    return camera.original_coordinate(ray);
}
std::optional<Point2d> acquired_coordinate(const CalibratedRayCamera &camera,Direction3d ray) {
    return camera.coordinate(ray);
}

struct CameraSupport {
    std::size_t components = 0, scale_blocks = 0;
};
CameraSupport camera_support(const CameraLinks &links, std::size_t frames) {
    CameraSupport result;
    std::array<std::size_t, maximum_cameras> visited{}, low{};
    std::size_t visit = 0;
    const auto walk = [&](auto &&self, std::size_t from, std::size_t parent) -> void {
        visited[from] = low[from] = ++visit;
        for (std::size_t to = 0; to < frames; ++to) {
            if (!links[from][to] || to == parent)
                continue;
            if (visited[to]) {
                low[from] = std::min(low[from], visited[to]);
                continue;
            }
            self(self, to, from);
            low[from] = std::min(low[from], low[to]);
            // A bridge is its own block. A shared articulation camera fixes
            // a centre for both blocks but supplies no common scale.
            result.scale_blocks += low[to] >= visited[from];
        }
    };
    for (std::size_t frame = 0; frame < frames; ++frame)
        if (!visited[frame]) {
            ++result.components;
            walk(walk, frame, frames);
        }
    return result;
}

template<class Camera> ScenePositionSeed seed_positions(std::span<const Camera> cameras,
                                                        std::span<const SceneTrack> tracks,std::size_t reference) {
    if (cameras.size() < 2 || cameras.size() > 15 || reference >= cameras.size() || tracks.size() > 4096)
        throw std::invalid_argument("Invalid global scene-position work budget");
    const auto dimension = 3*(cameras.size()-1);
    ScenePositionSeed result;
    result.required_rank = dimension-1;
    Normal normal{};
    CameraLinks links{};
    std::vector<PointBackSubstitution> points;
    std::map<std::pair<std::size_t,std::size_t>,std::size_t> two_view;
    std::size_t rank_bound = 0;
    for (std::size_t id = 0; id < tracks.size(); ++id) {
        const auto &track = tracks[id];
        if (track.status != SceneTrackStatus::usable)
            continue;
        const auto views = track.observations.size();
        if (views < 2 || views > cameras.size())
            throw std::invalid_argument("Scene position track must have at least two uniquely acquired observations");
        std::array<Equation,30> rows{};
        for (std::size_t i = 0; i < views; ++i) {
            const auto &o = track.observations[i];
            if (o.frame >= cameras.size() || (i && track.observations[i-1].frame >= o.frame) ||
                !std::isfinite(o.weight) || o.weight <= 0 || o.weight > 1 ||
                !std::isfinite(o.pixel_sigma) || o.pixel_sigma < 1 || !std::isfinite(o.pixel_sigma*o.pixel_sigma))
                throw std::invalid_argument("Invalid scene-position track slot or weight");
            const auto d = acquired_ray(cameras[o.frame],o.pixel);
            if (!d)
                throw std::invalid_argument("Scene-position observation is outside its acquired sensor");
            const auto ray = vec(*d);
            const Vector axis = std::abs(ray[0]) < .8 ? Vector{1,0,0} : Vector{0,1,0};
            auto tangent = cross(ray,axis);
            tangent = scale(tangent,1/norm(tangent));
            const std::array tangents{tangent,cross(ray,tangent)};
            for (std::size_t side = 0; side < 2; ++side) {
                auto &r = rows[2*i+side];
                for (std::size_t k = 0; k < 3; ++k) {
                    r[k] = tangents[side][k]*(std::sqrt(o.weight)/o.pixel_sigma);
                    if (o.frame != reference)
                        r[3+centre_offset(o.frame,reference)+k] = -r[k];
                }
            }
        }
        // Each tangent says dot(tangent, point - centre) == 0. Eliminate
        // only the three point columns using orthogonal row rotations.
        bool full_rank = true;
        for (std::size_t col = 0; col < 3; ++col) {
            for (std::size_t r = col+1; r < 2*views; ++r) {
                if (rows[r][col] == 0)
                    continue;
                const auto length = std::hypot(rows[col][col],rows[r][col]);
                const auto c = rows[col][col]/length, s = rows[r][col]/length;
                for (std::size_t k = col; k < 3+dimension; ++k) {
                    const auto a = rows[col][k], b = rows[r][k];
                    rows[col][k] = c*a+s*b;
                    rows[r][k] = -s*a+c*b;
                }
                rows[r][col] = 0;
            }
            full_rank &= std::abs(rows[col][col]) > 1e-10;
        }
        if (!full_rank) {
            ++result.parallel_tracks;
            continue;
        }
        ++result.finite_tracks;
        // A single finite landmark ties every camera observing it into one
        // block, so retain its whole co-observation clique.
        for (std::size_t a = 0; a < views; ++a)
            for (std::size_t b = a + 1; b < views; ++b) {
                const auto i = track.observations[a].frame, j = track.observations[b].frame;
                links[i][j] = links[j][i] = true;
            }
        if (views == 2)
            ++two_view[{track.observations[0].frame,track.observations[1].frame}];
        else
            rank_bound += 2*views-3;
        points.push_back({id,{rows[0],rows[1],rows[2]}});
        for (std::size_t k = 3; k < 2*views; ++k)
            for (std::size_t i = 0; i < dimension; ++i)
                for (std::size_t j = i; j < dimension; ++j)
                    normal[i][j] += rows[k][i+3]*rows[k][j+3];
    }
    for (const auto &[edge, count] : two_view)
        rank_bound += std::min(count,std::size_t{2});
    const auto support = camera_support(links, cameras.size());
    const auto independent_gauges = 3 * (support.components - 1) + support.scale_blocks;
    result.structural_rank_bound = std::min({rank_bound, dimension - independent_gauges, result.required_rank});
    if (result.structural_rank_bound < result.required_rank) {
        if (rank_bound < result.required_rank)
            result.status = "refused_insufficient_finite_track_constraints";
        else if (support.components > 1)
            result.status = "refused_disconnected_camera_centres";
        else
            result.status = "refused_independent_baseline_scales";
        return result;
    }
    for (std::size_t i = 0; i < dimension; ++i)
        for (std::size_t j = i+1; j < dimension; ++j)
            normal[j][i] = normal[i][j];
    double total = 0;
    for (std::size_t k = 0; k < dimension; ++k)
        total += normal[k][k];
    if (!(total > 0)) {
        result.status = "refused_no_centre_information";
        return result;
    }
    for (std::size_t i = 0; i < dimension; ++i)
        for (std::size_t j = 0; j < dimension; ++j)
            normal[i][j] /= total;
    const auto eigen = detail::jacobi_symmetric(normal,dimension);
    std::vector<std::size_t> order(dimension);
    std::iota(order.begin(),order.end(),0);
    std::ranges::sort(order,{},[&](auto i) { return eigen.values[i]; });
    result.minimum_eigenvalue = eigen.values[order[0]];
    result.next_eigenvalue = eigen.values[order[1]];
    result.maximum_eigenvalue = eigen.values[order.back()];
    const auto tolerance = result.maximum_eigenvalue*1e-10;
    result.numerical_rank = std::ranges::count_if(order,[&](auto i) { return eigen.values[i] > tolerance; });
    if (result.numerical_rank < result.required_rank ||
        result.next_eigenvalue-result.minimum_eigenvalue <= tolerance) {
        result.status = "refused_nonunique_centre_directions";
        return result;
    }
    std::vector<double> x(dimension);
    for (std::size_t i = 0; i < dimension; ++i)
        x[i] = eigen.vectors[i][order.front()];
    double scale_gauge = 0;
    for (std::size_t i = 0; i < dimension; i += 3)
        scale_gauge = std::max(scale_gauge,std::hypot(x[i],x[i+1],x[i+2]));
    for (auto &v : x)
        v /= scale_gauge;
    std::vector<Vector> centres(cameras.size());
    for (std::size_t i = 0; i < cameras.size(); ++i)
        if (i != reference)
            std::copy_n(x.data()+centre_offset(i,reference),3,centres[i].begin());
    std::vector<Vector> positions;
    std::array<std::size_t,2> sign_support{};
    for (const auto &p : points) {
        Vector point{};
        for (std::size_t i = 3; i-- > 0;) {
            auto &v = point[i];
            const auto &r = p.upper[i];
            for (std::size_t j = 0; j < dimension; ++j)
                v -= r[j+3]*x[j];
            for (std::size_t j = i+1; j < 3; ++j)
                v -= r[j]*point[j];
            v /= r[i];
        }
        positions.push_back(point);
        std::array<bool,2> positive{true,true};
        for (const auto &o : tracks[p.track].observations) {
            const auto z = observed_depth(cameras[o.frame],o.pixel,minus(point,centres[o.frame]));
            positive[0] &= z > 0;
            positive[1] &= z < 0;
        }
        for (std::size_t i = 0; i < 2; ++i)
            sign_support[i] += positive[i];
    }
    if (sign_support[0] == sign_support[1]) {
        result.status = "refused_ambiguous_positive_depth";
        return result;
    }
    const auto sign = sign_support[0] > sign_support[1] ? 1. : -1.;
    result.positive_tracks = std::max(sign_support[0],sign_support[1]);
    for (const auto &centre : centres)
        result.centres.push_back(dir(scale(centre,sign)));
    result.points.resize(tracks.size());
    std::vector<double> errors;
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto id = points[i].track;
        const auto point = scale(positions[i],sign);
        bool complete = true;
        for (const auto &o : tracks[id].observations) {
            const auto ray = minus(point,vec(result.centres[o.frame]));
            const auto projected = observed_depth(cameras[o.frame],o.pixel,ray) > 0
                ? acquired_coordinate(cameras[o.frame],dir(ray)) : std::nullopt;
            complete &= projected.has_value();
            if (projected)
                errors.push_back(std::hypot(projected->x-o.pixel.x,projected->y-o.pixel.y));
        }
        result.fully_projected_tracks += complete;
        if (complete)
            result.points[id] = dir(point);
    }
    result.projected_observations = errors.size();
    std::ranges::sort(errors);
    if (!errors.empty()) {
        result.projected_median_px = errors[(errors.size()-1)/2];
        result.projected_p95_px = errors[(errors.size()-1)*95/100];
    }
    result.status = result.fully_projected_tracks == result.finite_tracks
        ? "finite_position_seed" : "refused_incomplete_positive_projection";
    return result;
}
} // namespace

ScenePositionSeed seed_scene_positions(std::span<const RotationCamera> cameras,
                                       std::span<const SceneTrack> tracks,std::size_t reference) {
    return seed_positions(cameras,tracks,reference);
}
ScenePositionSeed seed_scene_positions(std::span<const CalibratedRayCamera> cameras,
                                       std::span<const SceneTrack> tracks,std::size_t reference) {
    if (std::ranges::any_of(cameras,[](const auto &camera) {return !camera.direction || !camera.coordinate;}))
        throw std::invalid_argument("Calibrated scene-position camera has incomplete projection");
    return seed_positions(cameras,tracks,reference);
}
} // namespace panorama
