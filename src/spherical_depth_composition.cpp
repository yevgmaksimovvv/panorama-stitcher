#include "panorama/spherical_depth_composition.hpp"
#include "panorama/native_blend.hpp"
#include "panorama/native_border_reconstruction.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace panorama {
namespace {
using Vector = std::array<double,3>;
constexpr double colour_limit = NativeBlendConfig{}.maximum_colour_difference;
constexpr double depth_epsilon = 1e-8;
Vector xyz(Direction3d p) { return {p.x,p.y,p.z}; }
Vector difference(Vector a, Vector b) { return {a[0]-b[0],a[1]-b[1],a[2]-b[2]}; }
double dot(Vector a, Vector b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
double norm(Vector a) { return std::hypot(a[0],a[1],a[2]); }
Vector cross(Vector a, Vector b) {
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}
Direction3d displaced(Direction3d p, Direction3d d, double t) {
    return {p.x+t*d.x,p.y+t*d.y,p.z+t*d.z};
}
Direction3d relative(Direction3d p,Direction3d c) { return {p.x-c.x,p.y-c.y,p.z-c.z}; }
struct Bound {
    Vector low, high;
};
Bound bounds(const SceneDepthTriangle &t) {
    auto a = xyz(t[0]), b = a;
    for (const auto v : t)
        for (std::size_t i = 0; i < a.size(); ++i) {
            a[i] = std::min(a[i],xyz(v)[i]);
            b[i] = std::max(b[i],xyz(v)[i]);
        }
    return {a,b};
}
Bound merge(Bound a, const Bound &b) {
    for (std::size_t i = 0; i < a.low.size(); ++i) {
        a.low[i] = std::min(a.low[i],b.low[i]);
        a.high[i] = std::max(a.high[i],b.high[i]);
    }
    return a;
}
bool intersects(const Bound &b,Vector origin,Vector ray,double nearest) {
    double low = 0, high = nearest;
    for (std::size_t i = 0; i < origin.size(); ++i) {
        if (ray[i] == 0) {
            if (origin[i] < b.low[i] || origin[i] > b.high[i])
                return false;
            continue;
        }
        auto near = (b.low[i]-origin[i])/ray[i], far = (b.high[i]-origin[i])/ray[i];
        if (near > far)
            std::swap(near,far);
        low = std::max(low,near);
        high = std::min(high,far);
        if (low > high)
            return false;
    }
    return high > 0;
}

struct TriangleRay {
    Vector start, u, v;
    double normal_size;
    Bound bound;
};
std::optional<double> intersection(const TriangleRay &tri, Vector o, Vector r) {
    const auto p = cross(r,tri.v);
    const double det = dot(tri.u,p);
    if (std::abs(det) <= 1e-12*tri.normal_size)
        return {};
    const auto s = difference(o,tri.start);
    const double u = dot(s,p)/det;
    if (u < -1e-10 || u > 1+1e-10)
        return {};
    const auto q = cross(s,tri.u);
    const double v = dot(r,q)/det;
    if (v < -1e-10 || u+v > 1+1e-10)
        return {};
    const auto t = dot(tri.v,q)/det;
    return t > 0 && std::isfinite(t) ? std::optional(t) : std::nullopt;
}
class RaySurface {
    struct Node {
        Bound bound;
        std::size_t begin, end, left = 0, right = 0;
    };
    std::vector<TriangleRay> triangles_;
    std::vector<std::size_t> order_;
    std::vector<Node> nodes_;
    void add(std::span<const SceneDepthTriangle> facets) {
        for (const auto &f : facets) {
            const auto p = xyz(f[0]), u = difference(xyz(f[1]),p), v = difference(xyz(f[2]),p);
            triangles_.push_back({p,u,v,norm(cross(u,v)),bounds(f)});
        }
    }
    std::size_t build(std::size_t begin, std::size_t end) {
        auto bound = triangles_[order_[begin]].bound;
        for (std::size_t i = begin+1; i < end; ++i)
            bound = merge(bound,triangles_[order_[i]].bound);
        const auto node = nodes_.size();
        nodes_.push_back({bound,begin,end});
        if (end-begin > 8) {
            const auto size = difference(bound.high,bound.low);
            const auto axis = std::size_t(std::ranges::max_element(size)-size.begin());
            const auto centre = [&](std::size_t i) {
                const auto &b = triangles_[i].bound;
                return std::pair{b.low[axis]+b.high[axis],i};
            };
            const auto middle = begin+(end-begin)/2;
            std::nth_element(order_.begin()+begin,order_.begin()+middle,order_.begin()+end,
                [&](auto a, auto b){ return centre(a)<centre(b); });
            nodes_[node].left = build(begin,middle);
            nodes_[node].right = build(middle,end);
        }
        return node;
    }
  public:
    RaySurface(const SceneDepthSurface &base, const SceneDepthSurface *extension) {
        add(base.triangles());
        if (extension)
            add(extension->triangles());
        order_.resize(triangles_.size());
        std::iota(order_.begin(),order_.end(),0);
        if (!order_.empty())
            build(0,order_.size());
    }
    std::optional<double> nearest(Direction3d centre, Direction3d direction) const {
        if (nodes_.empty())
            return {};
        const auto o = xyz(centre), ray = xyz(direction);
        std::array<std::size_t,64> stack{};
        std::size_t size = 1;
        auto closest = std::numeric_limits<double>::infinity();
        while (size) {
            const auto &n = nodes_[stack[--size]];
            if (!intersects(n.bound,o,ray,closest))
                continue;
            if (n.left) {
                stack[size++] = n.left;
                stack[size++] = n.right;
            } else {
                for (std::size_t i = n.begin; i < n.end; ++i)
                    if (const auto t = intersection(triangles_[order_[i]],o,ray); t && *t < closest)
                        closest = *t;
            }
        }
        return std::isfinite(closest) ? std::optional(closest) : std::nullopt;
    }
};
} // namespace

SphericalDepthCanvas::SphericalDepthCanvas(std::size_t width, Direction3d origin) : width_(width),origin_(origin) {
    if (width < 32 || width > 2048 || width%2 || !std::isfinite(norm(xyz(origin))))
        throw std::invalid_argument("Invalid bounded spherical depth canvas");
    pixels_.resize(width*(width/2));
}
void SphericalDepthCanvas::append(const SceneDepthSurface &surface, const SceneDepthSurface *extension,
                                 const RgbImage &first, const RgbImage &second, std::array<std::uint8_t,2> slots,
                                 std::span<const SceneDepthWitness> witnesses) {
    const std::array photos{&first,&second};
    if (slots[0] >= 15 || slots[1] >= 15 || slots[0] == slots[1] || witnesses.size() > 4096)
        throw std::invalid_argument("Invalid spherical depth pair slots");
    for (std::size_t i = 0; i < photos.size(); ++i) {
        const auto &p = *photos[i];
        const auto &k = surface.camera(i).intrinsics();
        if (p.width != k.width || p.height != k.height || p.pixels.size() != 3*checked_area(p.width,p.height))
            throw std::invalid_argument("Depth surface is not bound to acquired input dimensions");
    }
    std::array<std::vector<bool>,2> certified{
        std::vector<bool>(surface.facet_count()),std::vector<bool>(extension ? extension->facet_count() : 0)};
    for (const auto &w : witnesses) {
        const auto first_hit = surface.transfer(w.view,w.source,extension);
        if (!first_hit.pixel)
            continue;
        const auto hit = w.view ? surface.transfer(0,*first_hit.pixel,extension) : first_hit;
        if (hit.world) {
            certified[hit.extended].at(hit.source_facet) = true;
            ++accepted_witnesses_;
        }
    }
    std::array<double,256> linear{};
    for (std::size_t i = 0; i < linear.size(); ++i)
        linear[i] = srgb_to_linear(i/255.);
    const RaySurface triangles(surface,extension);
    const auto &first_camera = surface.camera(0), &second_camera = surface.camera(1);
    const auto a = surface.centre(0), b = surface.centre(1);
    const auto source_pair = std::uint16_t((1u<<slots[0]) | (1u<<slots[1]));
    for (std::size_t i = 0; i < pixels_.size(); ++i) {
        const auto ray = equirectangular_direction({double(i%width_),double(i/width_)},width_,width_/2);
        const auto t = triangles.nearest(origin_,ray);
        if (!t)
            continue;
        auto &current = pixels_[i];
        const double tolerance = depth_epsilon*std::max(*t,current.distance);
        if (current.distance && *t > current.distance+tolerance)
            continue;
        if (!current.distance || *t < current.distance-tolerance) {
            current = {};
            current.distance = *t;
            current.status = SphericalDepthPixel::reciprocal_not_proved;
        }
        const auto world = displaced(origin_,ray,*t);
        const auto u = relative(world,a), v = relative(world,b);
        if (norm(xyz(u)) <= 1e-12 || norm(xyz(v)) <= 1e-12)
            continue;
        const auto p = first_camera.original_coordinate(u), q = second_camera.original_coordinate(v);
        if (!p || !q ||
            !inside_pixel_support(first.width,first.height,p->x,p->y,PixelSupport::sample_centres) ||
            !inside_pixel_support(second.width,second.height,q->x,q->y,PixelSupport::sample_centres))
            continue;
        const auto hit = surface.transfer(0,*p,extension);
        if (!hit.world || norm(xyz(relative(*hit.world,world))) >
            depth_epsilon*std::max({*t,norm(xyz(u)),norm(xyz(v))}))
            continue;
        if (!certified[hit.extended].at(hit.source_facet)) {
            if (current.status == SphericalDepthPixel::reciprocal_not_proved)
                current.status = SphericalDepthPixel::no_rgb_witness;
            continue;
        }
        if (current.status == SphericalDepthPixel::colour_disagreement)
            continue;
        const std::array colour{
            reconstruct_native_border(first,p->x,p->y,linear,NativeBorderReconstruction::constant_edge).linear_rgb,
            reconstruct_native_border(second,q->x,q->y,linear,NativeBorderReconstruction::constant_edge).linear_rgb};
        const bool already = current.status == SphericalDepthPixel::corroborated;
        bool compatible = true;
        for (std::size_t c = 0; c < 3; ++c) {
            const auto low = std::min(colour[0][c],colour[1][c]), high = std::max(colour[0][c],colour[1][c]);
            current.low[c] = already ? std::min(current.low[c],low) : low;
            current.high[c] = already ? std::max(current.high[c],high) : high;
            compatible &= current.high[c]-current.low[c] <= colour_limit;
        }
        if (!compatible) {
            current.status = SphericalDepthPixel::colour_disagreement;
            current.sources = 0;
            current.owner = 255;
            current.rgb = {};
            continue;
        }
        current.status = SphericalDepthPixel::corroborated;
        current.sources |= source_pair;
        const std::array pitch{norm(xyz(u))/std::min(first_camera.intrinsics().fx,first_camera.intrinsics().fy),
                               norm(xyz(v))/std::min(second_camera.intrinsics().fx,second_camera.intrinsics().fy)};
        const std::size_t side = std::pair{pitch[1],slots[1]} < std::pair{pitch[0],slots[0]};
        if (!already || std::pair{pitch[side],slots[side]} < std::pair{current.pitch,current.owner}) {
            current.owner = slots[side];
            current.peer = slots[1-side];
            current.original_pixel = side ? *q : *p;
            current.peer_pixel = side ? *p : *q;
            current.pitch = pitch[side];
            for (std::size_t c = 0; c < 3; ++c)
                current.rgb[c] = std::uint8_t(std::lround(255*linear_to_srgb(std::clamp(colour[side][c],0.,1.))));
        }
    }
}
SphericalDepthResult SphericalDepthCanvas::finish() const {
    SphericalDepthResult result{{width_,width_/2,std::vector<std::uint8_t>(3*pixels_.size())},{},{},{},{},accepted_witnesses_};
    result.status.reserve(pixels_.size());
    result.owner.reserve(pixels_.size());
    result.corroborating_sources.reserve(pixels_.size());
    for (std::size_t i = 0; i < pixels_.size(); ++i) {
        const auto &p = pixels_[i];
        result.status.push_back(p.status);
        result.owner.push_back(p.owner);
        result.corroborating_sources.push_back(p.sources);
        if (p.status == SphericalDepthPixel::corroborated)
            result.samples.push_back({i,p.original_pixel,p.peer_pixel,p.peer});
        std::copy(p.rgb.begin(),p.rgb.end(),result.rgb.pixels.begin()+3*i);
    }
    return result;
}
} // namespace panorama
