#include "panorama/scene_depth_surface.hpp"
#include "panorama/division_lens.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>

namespace panorama {
namespace {
Direction3d minus(Direction3d a, Direction3d b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
Direction3d moved(Direction3d p, Direction3d d, double t) { return {p.x+t*d.x,p.y+t*d.y,p.z+t*d.z}; }
double dot(Direction3d a, Direction3d b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
double norm(Direction3d a) { return std::hypot(a.x,a.y,a.z); }
Direction3d cross(Direction3d a, Direction3d b) {
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
double area(Point2d a, Point2d b, Point2d c) {
    return (b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
}
std::optional<Point2d> ideal_pixel(const RotationCamera &camera, Point2d native) {
    const auto &k = camera.intrinsics();
    const auto p = division_ideal_offset({native.x-k.cx,native.y-k.cy},camera.aperture_radius_squared(),
                                         camera.division_coefficient());
    if (!p)
        return {};
    return Point2d{k.cx+p->x,k.cy+p->y};
}

using Triangle = std::array<std::size_t,3>;
bool in_circumcircle(Point2d a, Point2d b, Point2d c, Point2d q) {
    const long double ax = a.x-q.x, ay = a.y-q.y, bx = b.x-q.x, by = b.y-q.y, cx = c.x-q.x, cy = c.y-q.y;
    return (ax*ax+ay*ay)*(bx*cy-by*cx) - (bx*bx+by*by)*(ax*cy-ay*cx) +
           (cx*cx+cy*cy)*(ax*by-ay*bx) > 0;
}
std::vector<Triangle> triangulate(std::vector<Point2d> points) {
    if (points.size() < 3)
        return {};
    const auto count = points.size();
    const auto [xmin,xmax] = std::ranges::minmax_element(points,{},&Point2d::x);
    const auto [ymin,ymax] = std::ranges::minmax_element(points,{},&Point2d::y);
    const double span = std::max(xmax->x-xmin->x,ymax->y-ymin->y);
    if (!(span > 0) || !std::isfinite(span))
        return {};
    const Point2d origin{xmin->x,ymin->y};
    for (auto &p : points)
        p = {(p.x-origin.x)/span,(p.y-origin.y)/span};
    points.insert(points.end(),{{-16,-8},{16,-8},{0,16}});
    std::vector<Triangle> triangles{{count,count+1,count+2}};
    for (std::size_t i = 0; i < count; ++i) {
        std::map<std::pair<std::size_t,std::size_t>,std::size_t> boundary;
        std::erase_if(triangles,[&](const Triangle &t) {
            if (!in_circumcircle(points[t[0]],points[t[1]],points[t[2]],points[i]))
                return false;
            for (std::size_t e = 0; e < 3; ++e) {
                const auto [a,b] = std::minmax(t[e],t[(e+1)%3]);
                ++boundary[{a,b}];
            }
            return true;
        });
        for (const auto &[e,uses] : boundary)
            if (uses == 1) {
                const auto a = area(points[e.first],points[e.second],points[i]);
                if (std::abs(a) > 1e-14)
                    triangles.push_back(a > 0 ? Triangle{e.first,e.second,i} : Triangle{e.second,e.first,i});
            }
    }
    std::erase_if(triangles,[&](const Triangle &t) {
        return std::ranges::any_of(t,[count](auto i) { return i >= count; });
    });
    return triangles;
}
std::size_t tile_coordinate(double x, double a, double b, std::size_t size) {
    if (!(b > a))
        return 0;
    return std::size_t(std::clamp((x-a)/(b-a)*size,0.,double(size-1)));
}
} // namespace

SceneDepthSurface::SceneDepthSurface(const RotationCamera &first, const RotationCamera &second,
                                     Direction3d first_centre, Direction3d second_centre,
                                     std::span<const Direction3d> shared, std::size_t columns, std::size_t rows)
    : cameras_{first,second}, centres_{first_centre,second_centre} {
    if (!columns || !rows || columns > 32 || rows > 32 || shared.size() > 4096 ||
        !std::isfinite(norm(first_centre)) || !std::isfinite(norm(second_centre)))
        throw std::invalid_argument("Invalid shared scene depth surface");
    struct Vertex {
        Direction3d world;
        std::array<Point2d,2> pixels, ideal;
    };
    std::vector<Vertex> vertices;
    for (const auto &point : shared) {
        if (!std::isfinite(norm(point)))
            throw std::invalid_argument("Nonfinite shared scene landmark");
        Vertex vertex{point,{},{}};
        bool valid = true;
        for (std::size_t view = 0; view < 2; ++view) {
            const auto ray = minus(point,centres_[view]);
            if (norm(ray) <= 1e-12) {
                valid = false;
                break;
            }
            const auto p = cameras_[view].original_coordinate(ray);
            const auto q = p ? ideal_pixel(cameras_[view],*p) : std::nullopt;
            if (!q || !std::isfinite(q->x) || !std::isfinite(q->y)) {
                valid = false;
                break;
            }
            vertex.pixels[view] = *p;
            vertex.ideal[view] = *q;
        }
        if (valid)
            vertices.push_back(vertex);
    }
    const auto key = [](const Vertex &v) { return std::tie(v.ideal[0].x,v.ideal[0].y); };
    std::ranges::sort(vertices,[&](const auto &a, const auto &b) { return key(a)<key(b); });
    std::vector<Vertex> unique;
    for (std::size_t prev = 0; prev < vertices.size();) {
        auto next = prev+1;
        while (next < vertices.size() && key(vertices[prev]) == key(vertices[next]))
            ++next;
        // A projected vertex with competing depths has no unique support.
        if (next == prev+1)
            unique.push_back(vertices[prev]);
        prev = next;
    }
    available_landmarks_ = unique.size();
    std::vector<Point2d> locations;
    for (const auto &v : unique)
        locations.push_back(v.ideal[0]);
    for (const auto &triangle : triangulate(std::move(locations))) {
        Facet f{unique[triangle[0]].world,{},{}};
        bool valid = true;
        for (std::size_t view = 0; view < 2; ++view) {
            const auto &k = cameras_[view].intrinsics();
            for (std::size_t i = 0; i < 3; ++i) {
                const auto &a = unique[triangle[i]], &b = unique[triangle[(i+1)%3]];
                f.ideal[view][i] = a.ideal[view];
                valid &= std::abs(a.pixels[view].x-b.pixels[view].x)*columns <= 2.*k.width &&
                         std::abs(a.pixels[view].y-b.pixels[view].y)*rows <= 2.*k.height;
            }
            const auto &a = f.ideal[view];
            valid &= area(a[0],a[1],a[2]) > 1e-8;
        }
        const auto n = cross(minus(unique[triangle[1]].world,f.point),minus(unique[triangle[2]].world,f.point));
        const auto magnitude = norm(n);
        if (!valid || !(magnitude > 0) || !std::isfinite(magnitude)) {
            ++rejected_facets_;
            continue;
        }
        f.normal = {n.x/magnitude,n.y/magnitude,n.z/magnitude};
        facets_.push_back(f);
        triangles_.push_back({unique[triangle[0]].world,unique[triangle[1]].world,unique[triangle[2]].world});
    }
    if (facets_.empty())
        return;
    for (std::size_t view = 0; view < 2; ++view) {
        auto &index = indexes_[view];
        index.low = index.high = facets_.front().ideal[view][0];
        for (const auto &f : facets_)
            for (const auto p : f.ideal[view]) {
                index.low = {std::min(index.low.x,p.x),std::min(index.low.y,p.y)};
                index.high = {std::max(index.high.x,p.x),std::max(index.high.y,p.y)};
            }
        for (std::size_t i = 0; i < facets_.size(); ++i) {
            const auto &p = facets_[i].ideal[view];
            const auto [xmin,xmax] = std::ranges::minmax_element(p,{},&Point2d::x);
            const auto [ymin,ymax] = std::ranges::minmax_element(p,{},&Point2d::y);
            const auto x0 = tile_coordinate(xmin->x,index.low.x,index.high.x,tiles);
            const auto x1 = tile_coordinate(xmax->x,index.low.x,index.high.x,tiles);
            const auto y0 = tile_coordinate(ymin->y,index.low.y,index.high.y,tiles);
            const auto y1 = tile_coordinate(ymax->y,index.low.y,index.high.y,tiles);
            for (auto y = y0; y <= y1; ++y)
                for (auto x = x0; x <= x1; ++x)
                    index.bins[y*tiles+x].push_back(i);
        }
    }
}

std::optional<SceneDepthSurface::Hit> SceneDepthSurface::trace(std::size_t view, Point2d native) const {
    if (facets_.empty())
        return {};
    const auto ray = cameras_[view].original_direction(native);
    const auto point = ray ? ideal_pixel(cameras_[view],native) : std::nullopt;
    const auto &index = indexes_[view];
    if (!point || point->x < index.low.x || point->y < index.low.y ||
                  point->x > index.high.x || point->y > index.high.y)
        return {};
    const auto x = tile_coordinate(point->x,index.low.x,index.high.x,tiles);
    const auto y = tile_coordinate(point->y,index.low.y,index.high.y,tiles);
    std::optional<Hit> best;
    for (const auto i : index.bins[y*tiles+x]) {
        const auto &f = facets_[i];
        const auto &p = f.ideal[view];
        // Closing both halves of a shared edge avoids round-off cracks
        // inside a patch. The tolerance is relative to signed double area.
        const auto tolerance = 1e-12*area(p[0],p[1],p[2]);
        if (area(p[0],p[1],*point) < -tolerance || area(p[1],p[2],*point) < -tolerance ||
            area(p[2],p[0],*point) < -tolerance)
            continue;
        const double denominator = dot(*ray,f.normal);
        if (std::abs(denominator) <= 1e-12)
            continue;
        const double t = dot(minus(f.point,centres_[view]),f.normal)/denominator;
        if (t > 0 && std::isfinite(t) && (!best || t < best->distance))
            best = Hit{moved(centres_[view],*ray,t),t,i};
    }
    return best;
}

SceneDepthTransfer SceneDepthSurface::transfer(std::size_t from, Point2d original,
                                               const SceneDepthSurface *extension) const {
    if (from > 1)
        throw std::invalid_argument("Invalid depth transfer source slot");
    if (extension && (cameras_ != extension->cameras_ ||
        norm(minus(centres_[0],extension->centres_[0])) != 0 ||
        norm(minus(centres_[1],extension->centres_[1])) != 0))
        throw std::invalid_argument("Depth extension does not share the calibrated views");
    const auto acquired = [&](std::size_t view, Point2d p) {
        const auto base = trace(view,p);
        if (base || !extension)
            return base;
        auto extra = extension->trace(view,p);
        if (extra)
            extra->extended = true;
        return extra;
    };
    const auto start = acquired(from,original);
    if (!start)
        return {};
    const auto to = 1-from;
    const auto ray = minus(start->world,centres_[to]);
    const auto pixel = norm(ray) > 1e-12 ? cameras_[to].original_coordinate(ray) : std::nullopt;
    if (!pixel)
        return {{}, "surface_outside_target_acquisition",{},0,false};
    const auto actual = acquired(to,*pixel);
    if (!actual)
        return {{}, "no_target_surface",{},0,false};
    if (norm(minus(actual->world,start->world)) > 1e-8*std::max(actual->distance,start->distance))
        return {{}, "target_surface_occlusion",{},0,false};
    return {pixel,"surface_transfer",start->world,start->facet,start->extended};
}

CalibratedTrackMesh::CalibratedTrackMesh(CalibratedRayCamera a,CalibratedRayCamera b,
                                        std::array<SeriesFrame,2> sizes,std::span<const PointPair> landmarks,
                                        std::size_t columns,std::size_t rows)
    : cameras_{std::move(a),std::move(b)} {
    if (!columns || !rows || columns>32 || rows>32 || landmarks.size()>4096 ||
        std::ranges::any_of(cameras_,[](const auto &c) {return !c.direction || !c.coordinate;}) ||
        std::ranges::any_of(sizes,[](auto s) {return s.width<2 || s.height<2;}))
        throw std::invalid_argument("Invalid calibrated track mesh");
    struct Vertex {
        std::array<Point2d,2> pixel;
        std::array<Direction3d,2> ray;
    };
    using PixelKey = std::pair<double,double>;
    const auto key = [](Point2d p) {return PixelKey{p.x,p.y};};
    std::array<std::map<PixelKey,std::size_t>,2> seen;
    std::vector<Vertex> acquired;
    for (const auto &m : landmarks) {
        const std::array pixels{m.left,m.right};
        Vertex v{pixels,{}};
        bool valid = true;
        for (std::size_t view=0;view<2;++view) {
            const auto &p = pixels[view];
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || p.x<0 || p.y<0 ||
                p.x>sizes[view].width-1 || p.y>sizes[view].height-1) {
                valid = false;
                break;
            }
            const auto d = cameras_[view].direction(p);
            const auto n = d ? norm(*d) : 0.;
            if (!(n>0) || !std::isfinite(n)) {
                valid = false;
                break;
            }
            v.ray[view] = {d->x/n,d->y/n,d->z/n};
        }
        if (valid) {
            ++seen[0][key(pixels[0])];
            ++seen[1][key(pixels[1])];
            acquired.push_back(v);
        }
    }
    std::vector<Vertex> unique;
    std::vector<Point2d> locations;
    for (const auto &v : acquired)
        if (seen[0][key(v.pixel[0])]==1 && seen[1][key(v.pixel[1])]==1) {
            unique.push_back(v);
            locations.push_back(v.pixel[0]);
        }
    for (const auto &t : triangulate(std::move(locations))) {
        std::array<Face,2> faces{};
        bool valid = true;
        for (std::size_t f=0;f<2;++f) {
            auto &face = faces[f];
            std::array<Point2d,3> pixel{};
            for (std::size_t i=0;i<3;++i) {
                const auto &x = unique[t[i]],&y = unique[t[(i+1)%3]];
                pixel[i] = x.pixel[f];
                face.rays[i] = x.ray[f];
                valid &= std::abs(x.pixel[f].x-y.pixel[f].x)*columns <= 2.*sizes[f].width &&
                         std::abs(x.pixel[f].y-y.pixel[f].y)*rows <= 2.*sizes[f].height;
            }
            for (std::size_t i=0;i<3;++i)
                face.cofactors[i] = cross(face.rays[(i+1)%3],face.rays[(i+2)%3]);
            face.determinant = dot(face.rays[0],face.cofactors[0]);
            valid &= area(pixel[0],pixel[1],pixel[2])>1e-8 && std::abs(face.determinant)>1e-12;
        }
        if (valid && (faces[0].determinant>0)==(faces[1].determinant>0))
            facets_.push_back(faces);
    }
}

std::optional<Point2d> CalibratedTrackMesh::project(std::size_t from,Point2d p) const {
    const auto d = cameras_[from].direction(p);
    if (!d)
        return {};
    const auto to = 1-from;
    std::optional<Point2d> result;
    for (const auto &pair : facets_) {
        const auto &face = pair[from];
        const auto &target = pair[to];
        std::array<double,3> w{};
        for (std::size_t i=0;i<3;++i)
            w[i] = dot(*d,face.cofactors[i])/face.determinant;
        const auto sum = w[0]+w[1]+w[2];
        if (!(sum>0) || !std::isfinite(sum) || *std::min_element(w.begin(),w.end()) < -1e-10*sum)
            continue;
        Direction3d ray{0,0,0};
        for (std::size_t i=0;i<3;++i)
            ray = moved(ray,target.rays[i],w[i]/sum);
        const auto q = cameras_[to].coordinate(ray);
        if (!q || !std::isfinite(q->x) || !std::isfinite(q->y))
            return {};
        if (result && std::hypot(result->x-q->x,result->y-q->y)>1e-6)
            return {};
        result = q;
    }
    return result;
}

std::optional<Point2d> CalibratedTrackMesh::transfer(std::size_t from,Point2d p) const {
    if (from>1)
        throw std::invalid_argument("Invalid calibrated track mesh source slot");
    const auto q = project(from,p);
    const auto again = q ? project(1-from,*q) : std::nullopt;
    return again && std::hypot(p.x-again->x,p.y-again->y)<=1e-6 ? q : std::nullopt;
}
} // namespace panorama
