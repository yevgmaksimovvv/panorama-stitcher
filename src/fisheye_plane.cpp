#include "panorama/spherical_capacity.hpp"
#include "panorama/fisheye_plane.hpp"
#include "panorama/fisheye_aperture.hpp"
#include "panorama/detail/jacobi9.hpp"
#include "panorama/detail/normal_rank.hpp"
#include "panorama/image.hpp"
#include "panorama/native_blend.hpp"
#include "panorama/planar_motion_discovery.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <random>
#include <stdexcept>
#include <tuple>

namespace panorama {
namespace {
using V = Direction3d;
constexpr GeometryConfig gates{};
constexpr double no_error = std::numeric_limits<double>::infinity();
double dot(V a,V b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
V cross(V a,V b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
V add(V a,V b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
std::optional<V> normalized(V p) {
    const auto n = std::hypot(p.x,p.y,p.z);
    return std::isfinite(n) && n > 1e-12 ? std::optional(V{p.x/n,p.y/n,p.z/n}) : std::nullopt;
}
V map_ray(const Homography &m,V v) {
    return {m[0]*v.x+m[1]*v.y+m[2]*v.z,m[3]*v.x+m[4]*v.y+m[5]*v.z,m[6]*v.x+m[7]*v.y+m[8]*v.z};
}
Homography transpose(const Homography &m) { return {m[0],m[3],m[6],m[1],m[4],m[7],m[2],m[5],m[8]}; }
std::optional<Homography> chart(V z) {
    const auto axis = normalized(z);
    if (!axis)
        return {};
    const auto x = normalized(cross(std::abs(axis->y) > .8 ? V{1,0,0} : V{0,1,0},*axis));
    const auto y = cross(*axis,*x);
    return Homography{x->x,x->y,x->z,y.x,y.y,y.z,axis->x,axis->y,axis->z};
}
std::optional<Point2d> gnomonic(const Homography &m,V v) {
    const auto r = map_ray(m,v);
    if (r.z <= 1e-10)
        return {};
    return Point2d{r.x/r.z,r.y/r.z};
}
std::optional<V> mapped(V in,V from,V to,const Homography &m) {
    if (!(dot(from,in) > 0))
        return {};
    const auto out = normalized(map_ray(m,in));
    return out && dot(to,*out) > 0 ? out : std::nullopt;
}
struct Prepared {
    std::size_t index,reference;
    V local,world;
    PointPair chart_points;
};
FisheyeSensor attached_sensor(SeriesFrame frame,const FisheyeOriginalRig &rig,std::optional<Point2d> shift) {
    if (!shift)
        return rig.sensor(frame);
    auto attached=rig;
    attached.centre_shift_per_short_side=*shift;
    return attached.sensor(frame);
}
} // namespace

std::optional<Direction3d> FisheyePlaneMap::direction(Direction3d p) const {
    return mapped(p,source_axis,world_axis,source_to_world);
}
std::optional<Direction3d> FisheyePlaneMap::source(Direction3d p) const {
    return mapped(p,world_axis,source_axis,world_to_source);
}

std::optional<FisheyeFloorCell> project_fisheye_floor_cell(const FisheyePlaneMap &plane,
    const FisheyeOriginalRig &rig,FisheyeImageGrid grid,const FisheyeAcquiredAperture &aperture,
    std::size_t pixel,std::size_t width,std::size_t height) {
    if (height<2 || width!=2*height || pixel>=checked_area(width,height) ||
        grid.working.width<2 || grid.working.height<2 ||
        aperture.width!=grid.original.width || aperture.height!=grid.original.height)
        return {};
    const auto direction=equirectangular_direction({double(pixel%width),double(pixel/width)},width,height);
    const double colatitude=(double(pixel/width)+.5)*std::numbers::pi/height;
    const double extent=.5*std::numbers::pi/height*(1+std::sin(colatitude));
    const auto length=[](Direction3d p) {return std::hypot(p.x,p.y,p.z);};
    if (!(dot(direction,plane.world_axis)>extent*length(plane.world_axis)))
        return {};
    double norm=0;
    for (double v:plane.world_to_source)
        norm=std::hypot(norm,v);
    const auto centre=map_ray(plane.world_to_source,direction);
    const double offset=norm*extent,magnitude=length(centre);
    if (!(offset<magnitude && dot(centre,plane.source_axis)>offset*length(plane.source_axis)))
        return {};
    // A ball around the unnormalized ray subtends this angle after normalization.
    const double angle=std::atan2(std::hypot(centre.x,centre.y),centre.z);
    const double radius=std::asin(offset/magnitude);
    const auto working=rig.sensor(grid.working).coordinate(centre);
    if (!working)
        return {};
    const double sx=double(grid.original.width)/grid.working.width;
    const double sy=double(grid.original.height)/grid.working.height;
    const Point2d native{(working->x+.5)*sx-.5,(working->y+.5)*sy-.5};
    const double scale=std::min(grid.working.width,grid.working.height)*std::max(sx,sy);
    double focal=rig.focal*scale,bend=rig.radial_bend,outer=rig.outer_radial_bend;
    if (rig.lens==FisheyeProjection::rectilinear) {
        const auto bound=rectilinear_derivative_scale(angle+radius);
        if (!bound)
            return {};
        focal*=*bound;
    }
    if (rig.radial_profile) {
        const auto &profile=*rig.radial_profile;
        if (angle+radius>profile.angle_limit)
            return {};
        focal=scale*profile.derivative_upper_bound();
        bend=outer=0;
    }
    if (!aperture.covers_cell(native,focal,bend,angle,radius,outer))
        return {};
    const double theta=angle+radius;
    return FisheyeFloorCell{native,focal*(1+3*std::abs(bend)+5*std::abs(outer))*
                                  theta/std::sin(theta)*radius+1e-6};
}

std::optional<FisheyeFloorGap> locate_fisheye_floor_gap(const RgbImage &source_map,
                                                       const Homography &chart_to_world) {
    const auto w=source_map.width,h=source_map.height,area=checked_area(w,h);
    if (h<2 || w!=2*h || area>8'000'000 || source_map.pixels.size()!=3*area)
        throw std::invalid_argument("Invalid spherical source map for floor gap planning");
    const auto missing=[&](std::size_t p) {return !source_map.pixels[3*p+1];};
    const auto world_to_chart=transpose(chart_to_world);
    std::size_t seed=area;
    double closest=0;
    for (std::size_t p=0;p<area;++p) {
        if (!missing(p))
            continue;
        const auto local=map_ray(world_to_chart,equirectangular_direction({double(p%w),double(p/w)},w,h));
        if (local.z>closest && std::max(std::abs(local.x),std::abs(local.y))<=local.z) {
            closest=local.z;
            seed=p;
        }
    }
    if (seed==area)
        return {};
    FisheyeFloorGap out{seed,{seed},{}};
    std::vector<std::uint8_t> visited(area);
    visited[seed]=1;
    const auto visit=[&](std::size_t p) {
        if (visited[p])
            return;
        visited[p]=1;
        if (missing(p))
            out.cells.push_back(p);
        else
            out.observed_boundary.push_back(p);
    };
    for (std::size_t i=0;i<out.cells.size();++i) {
        const auto p=out.cells[i],x=p%w,row=p-x;
        visit(row+(x+w-1)%w);
        visit(row+(x+1)%w);
        if (p>=w)
            visit(p-w);
        if (p+w<area)
            visit(p+w);
    }
    return out;
}

namespace {
FisheyePlaneFit fit_plane(SeriesFrame attached,std::span<const SeriesFrame> frames,
                          const FisheyeOriginalRig &rig,std::span<const FisheyePlaneClaim> claims,
                          std::optional<Point2d> attached_shift,FisheyePlaneGrouping *grouping,SeriesFrame original_attachment={}) {
    if (frames.size() != rig.poses.size() || frames.empty() || frames.size() > maximum_spherical_sources || claims.size() > 4096)
        throw std::invalid_argument("Invalid fisheye plane fitting context");
    FisheyePlaneFit out;
    out.errors.resize(claims.size(),-1);
    const auto make_sensor = [&](SeriesFrame f) {
        return rig.sensor(f);
    };
    const auto source_lens = attached_sensor(attached,rig,attached_shift);
    std::vector<FisheyeSensor> lenses;
    std::vector<Homography> inverse;
    for (std::size_t i = 0; i < frames.size(); ++i) {
        lenses.push_back(make_sensor(frames[i]));
        inverse.push_back(rig.poses[i] ? transpose(*rig.poses[i]) : identity_homography);
    }
    std::vector<Prepared> rays;
    V source_centre{0,0,0},world_centre{0,0,0};
    for (std::size_t i = 0; i < claims.size(); ++i) {
        const auto &row = claims[i];
        const auto j = row.reference;
        if (j >= frames.size() || !rig.poses[j])
            throw std::invalid_argument("Plane claim has no located reference view");
        out.training += !row.held_out;
        out.held_out += row.held_out;
        const auto a = source_lens.direction(row.attached),d = lenses[j].direction(row.reference_pixel);
        if (!a || !d)
            continue;
        const auto b = map_ray(*rig.poses[j],*d);
        if (!row.held_out) {
            source_centre = add(source_centre,*a);
            world_centre = add(world_centre,b);
        }
        rays.push_back({i,j,*a,b,{}});
    }
    const auto left = chart(source_centre),right = chart(world_centre);
    if (!left || !right)
        return out;
    std::vector<Prepared> training;
    for (auto &r : rays) {
        const auto a = gnomonic(*left,r.local),b = gnomonic(*right,r.world);
        if (!claims[r.index].held_out && a && b) {
            r.chart_points = {*a,*b};
            training.push_back(r);
        }
    }
    if (training.size() < 4)
        return out;
    const V s{(*left)[6],(*left)[7],(*left)[8]},t{(*right)[6],(*right)[7],(*right)[8]};
    const auto error = [&](const FisheyePlaneMap &h,const Prepared &r) {
        const auto u = h.source(r.world),v = h.direction(r.local);
        const auto a = u ? source_lens.coordinate(*u) : std::nullopt;
        const auto b = v ? lenses[r.reference].coordinate(map_ray(inverse[r.reference],*v)) : std::nullopt;
        if (!a || !b)
            return no_error;
        const auto &c = claims[r.index];
        return std::max(std::hypot(a->x-c.attached.x,a->y-c.attached.y),
                        std::hypot(b->x-c.reference_pixel.x,b->y-c.reference_pixel.y));
    };
    const auto ray_map = [&](const Homography &h,V witness) -> std::optional<FisheyePlaneMap> {
        const auto middle = multiply_homographies(h,*left);
        auto m = middle ? multiply_homographies(transpose(*right),*middle) : std::nullopt;
        if (!m)
            return {};
        if (dot(map_ray(*m,witness),t) < 0)
            for (auto &v : *m)
                v = -v;
        auto inv = invert_homography(*m);
        if (!inv)
            return {};
        // Homogeneous inverses are sign-ambiguous too. Keep the same hemisphere.
        if (dot(map_ray(*inv,map_ray(*m,witness)),s) < 0)
            for (auto &v : *inv)
                v = -v;
        return FisheyePlaneMap{*m,*inv,s,t};
    };

    if (grouping) {
        constexpr PlanarMotionDiscoveryConfig config;
        grouping->eligible=training.size();
        grouping->budget_limited=training.size()>config.maximum_points;
        if (grouping->budget_limited)
            return out;
        const auto n=training.size();
        constexpr auto crop_diameter=2*fisheye_original_crop_radius+1;
        const double sx=double(original_attachment.width)/attached.width,sy=double(original_attachment.height)/attached.height;
        const auto point=[&](std::size_t i) {return claims[training[i].index].attached;};
        const auto disjoint=[&](std::size_t a,std::size_t b) {
            const auto p=point(a),q=point(b);
            return std::max(sx*std::abs(p.x-q.x),sy*std::abs(p.y-q.y))>crop_diameter;
        };
        // A deterministic packing gives a conservative count of distinct raw
        // windows. Repeated scales, orientations and views do not add votes.
        std::vector<std::size_t> packed;
        const auto enough_windows=[&](std::span<const std::size_t> members) {
            packed.clear();
            for (const auto i:members) {
                if (std::ranges::all_of(packed,[&](auto j){return disjoint(i,j);}))
                    packed.push_back(i);
                if (packed.size()==gates.minimum_inliers)
                    return true;
            }
            return false;
        };
        const auto neighbours=std::min(n,std::max(gates.minimum_inliers,std::size_t(std::sqrt(n))));
        std::vector<std::vector<std::size_t>> nearby(n);
        const auto proximity=[&](std::size_t i,std::size_t j) {
            // Sum of squared chord distances on the two calibrated unit spheres.
            return 2-dot(training[i].local,training[j].local)-dot(training[i].world,training[j].world);
        };
        std::vector<std::size_t> indices(n);
        std::iota(indices.begin(),indices.end(),0);
        // Use a fixed spatial order for the window count across all hypotheses.
        std::ranges::sort(indices,{},[&](auto i){const auto p=point(i);return std::tuple{p.x,p.y,i};});
        if (!enough_windows(indices))
            return out;
        auto sorted=indices;
        for (std::size_t i=0;i<n;++i) {
            std::ranges::sort(sorted,{},[&](auto j){return std::pair{proximity(i,j),j};});
            auto &local=nearby[i];
            for (const auto j:sorted) {
                if (disjoint(j,i) && std::ranges::all_of(local,[&](auto k){return disjoint(j,k);}))
                    local.push_back(j);
                if (local.size()==neighbours)
                    break;
            }
        }
        std::mt19937_64 random(config.seed);
        std::vector<FisheyePlaneMap> hypotheses;
        std::vector<std::vector<std::uint64_t>> preferences(n,
            std::vector<std::uint64_t>((config.hypotheses+63)/64));
        std::vector<std::size_t> supported,pool;
        for (std::size_t k=0;k<config.hypotheses;++k) {
            const auto first=random()%n;
            pool=k%2 ? nearby[first] : indices;
            std::array<PointPair,4> sample{};
            std::size_t count=0,selected=first;
            while (true) {
                sample[count++]=training[selected].chart_points;
                if (count==sample.size())
                    break;
                std::erase_if(pool,[&](auto i){return !disjoint(selected,i);});
                if (pool.empty())
                    break;
                selected=pool[random()%pool.size()];
            }
            if (count<sample.size())
                continue;
            const auto h=fit_homography(sample);
            const auto map=h ? ray_map(*h,training[first].local) : std::nullopt;
            if (!map)
                continue;
            supported.clear();
            for (const auto i:indices)
                if (error(*map,training[i])<=gates.inlier_threshold)
                    supported.push_back(i);
            if (!enough_windows(supported))
                continue;
            const auto id=hypotheses.size();
            for (const auto i:supported)
                preferences[i][id/64]|=std::uint64_t(1)<<(id%64);
            hypotheses.push_back(*map);
        }
        grouping->hypotheses=hypotheses.size();
        const auto clustered=cluster_model_preferences(preferences,config.maximum_heap_entries);
        grouping->budget_limited=clustered.budget_limited;
        if (!clustered.completed)
            return out;
        for (std::size_t i=0;i<clustered.clusters.size();++i) {
            auto members=clustered.clusters[i];
            std::ranges::sort(members,{},[&](auto j){const auto p=point(j);return std::tuple{p.x,p.y,j};});
            if (!enough_windows(members))
                continue;
            std::optional<FisheyePlaneMap> best;
            double best_loss=no_error;
            const auto try_plane=[&](const FisheyePlaneMap &map) {
                double loss=0;
                for (const auto j:members) {
                    const double residual=error(map,training[j]);
                    if (residual>gates.inlier_threshold)
                        return;
                    loss+=residual*residual;
                }
                if (loss<best_loss) {
                    best=map;
                    best_loss=loss;
                }
            };
            for (std::size_t j=0;j<hypotheses.size();++j)
                if (clustered.cluster_preferences[i][j/64] & (std::uint64_t(1)<<(j%64)))
                    try_plane(hypotheses[j]);
            std::vector<PointPair> points;
            for (const auto j:members)
                points.push_back(training[j].chart_points);
            if (const auto h=fit_homography(points))
                if (const auto map=ray_map(*h,training[members.front()].local))
                    try_plane(*map);
            if (!best)
                continue;
            FisheyePlaneGroup group{*best,{}};
            for (const auto j:members)
                group.members.push_back(training[j].index);
            grouping->groups.push_back(std::move(group));
        }
        return out;
    }
    double cost = no_error;
    const auto propose = [&](const Homography &h,V witness) {
        const auto proposal=ray_map(h,witness);
        if (!proposal)
            return;
        std::size_t n = 0;
        double c = 0;
        for (const auto &r : training) {
            const auto d = error(*proposal,r);
            n += d <= gates.inlier_threshold;
            c += std::min(d,gates.inlier_threshold);
        }
        if (n >= 4 && (n > out.training_inliers || (n == out.training_inliers && c < cost))) {
            out.plane = *proposal;
            out.training_inliers = n;
            cost = c;
        }
    };
    std::mt19937_64 random(gates.seed);
    std::array<PointPair,4> sample{};
    for (std::size_t k = 0; k < gates.maximum_iterations; ++k) {
        std::array<std::size_t,4> indices{};
        for (std::size_t i = 0; i < indices.size(); ++i) {
            const auto end = indices.begin()+i;
            do indices[i] = random()%training.size();
            while (std::find(indices.begin(),end,indices[i]) != end);
            sample[i] = training[indices[i]].chart_points;
        }
        if (const auto h = fit_homography(sample))
            propose(*h,training[indices[0]].local);
    }
    if (!out.plane)
        return out;
    for (int attempt = 0; attempt < 3; ++attempt) {
        std::vector<PointPair> support;
        V witness{0,0,0};
        for (const auto &r : training)
            if (error(*out.plane,r) <= gates.inlier_threshold) {
                support.push_back(r.chart_points);
                witness = add(witness,r.local);
            }
        if (const auto h = fit_homography(support))
            propose(*h,witness);
    }
    std::array<bool,maximum_spherical_sources> teaching{},testing{};
    for (const auto &r : rays) {
        const auto d = error(*out.plane,r);
        if (!std::isfinite(d))
            continue;
        out.errors[r.index] = d;
        if (d > gates.inlier_threshold)
            continue;
        if (claims[r.index].held_out) {
            testing[r.reference] = true;
            ++out.heldout_inliers;
        } else {
            teaching[r.reference] = true;
        }
    }
    out.training_views = std::ranges::count(teaching,true);
    out.heldout_views = std::ranges::count(testing,true);
    return out;
}
} // namespace

FisheyePlaneFit fit_fisheye_plane(SeriesFrame attached,std::span<const SeriesFrame> frames,
                                 const FisheyeOriginalRig &rig,std::span<const FisheyePlaneClaim> claims,
                                 std::optional<Point2d> attached_shift) {
    return fit_plane(attached,frames,rig,claims,attached_shift,nullptr);
}

FisheyePlaneGrouping discover_fisheye_plane_groups(FisheyeImageGrid attached,std::span<const SeriesFrame> frames,
        const FisheyeOriginalRig &rig,std::span<const FisheyePlaneClaim> claims) {
    if (!attached.original.width || !attached.original.height)
        throw std::invalid_argument("Invalid original grid for fisheye plane discovery");
    FisheyePlaneGrouping out;
    fit_plane(attached.working,frames,rig,claims,{},&out,attached.original);
    return out;
}

FisheyeSensor FisheyeAttachmentOptics::sensor(SeriesFrame frame,const FisheyeOriginalRig &shared) const {
    auto model=shared;
    model.centre_shift_per_short_side=centre_shift_per_short_side;
    model.focal*=radial_scale;
    if (model.radial_profile)
        for (auto &coefficient:model.radial_profile->coefficients)
            coefficient*=radial_scale;
    return model.sensor(frame);
}

namespace {
std::optional<FisheyePlaneRefit> refine_plane(FisheyeImageGrid attached,
                                             std::span<const FisheyeImageGrid> frames,
                                             const FisheyeOriginalRig &rig,const FisheyePlaneMap &seed,
                                             std::span<const FisheyePlaneClaim> originals,
                                             std::optional<Point2d> attached_shift,
                                             std::optional<Direction3d> floor_normal,
                                             FisheyeAttachmentFit policy=FisheyeAttachmentFit::fixed) {
    if (frames.size() != rig.poses.size() || frames.empty() || frames.size() > maximum_spherical_sources || originals.size() > 4096)
        throw std::invalid_argument("Invalid original plane fitting context");
    const auto sensor = [&](FisheyeImageGrid f) {
        return rig.sensor(f.working);
    };
    const auto a = attached_sensor(attached.working,rig,attached_shift);
    const auto resize = [](Point2d p,SeriesFrame from,SeriesFrame to) {
        return Point2d{(p.x+.5)*to.width/from.width-.5,(p.y+.5)*to.height/from.height-.5};
    };
    std::vector<FisheyeSensor> references;
    std::vector<Homography> inverse;
    for (std::size_t i = 0; i < frames.size(); ++i) {
        references.push_back(sensor(frames[i]));
        inverse.push_back(rig.poses[i] ? transpose(*rig.poses[i]) : identity_homography);
    }
    const auto left = chart(seed.source_axis),right = chart(seed.world_axis);
    if (!left || !right)
        throw std::invalid_argument("Original plane lost its oriented charts");
    std::vector<Prepared> rays;
    for (std::size_t i = 0; i < originals.size(); ++i) {
        const auto &r = originals[i];
        const auto j = r.reference;
        if (j >= frames.size() || !rig.poses[j])
            throw std::invalid_argument("Original plane measurement has an unlocated reference");
        const auto sa = a.direction(resize(r.attached,attached.original,attached.working));
        const auto sb = references[j].direction(resize(r.reference_pixel,frames[j].original,frames[j].working));
        if (!sa || !sb)
            continue;
        const auto ray = map_ray(*rig.poses[j],*sb);
        const auto p = gnomonic(*left,*sa),q = gnomonic(*right,ray);
        if (p && q)
            rays.push_back({i,j,*sa,ray,{*p,*q}});
    }
    using Residual = std::array<double,4>;
    struct Trial {
        FisheyePlaneMap map;
        std::optional<FisheyeSensor> lens;
        std::optional<FisheyeAttachmentOptics> optics;
    };
    Trial current{seed,{},{}};
    const auto residual = [&](const Trial &model,const Prepared &p) -> std::optional<Residual> {
        const auto &m=model.map;
        const auto &lens=model.lens ? *model.lens : a;
        const auto &o=originals[p.index];
        const auto local=model.lens ? lens.direction(resize(o.attached,attached.original,attached.working))
                                    : std::optional(p.local);
        const auto u=m.source(p.world),v=local ? m.direction(*local) : std::nullopt;
        const auto q=u ? lens.coordinate(*u) : std::nullopt;
        const auto r = v ? references[p.reference].coordinate(map_ray(inverse[p.reference],*v)) : std::nullopt;
        if (!q || !r)
            return {};
        const auto p0 = resize(*q,attached.working,attached.original);
        const auto &ref = frames[p.reference];
        const auto p1 = resize(*r,ref.working,ref.original);
        return Residual{p0.x-o.attached.x,p0.y-o.attached.y,p1.x-o.reference_pixel.x,p1.y-o.reference_pixel.y};
    };
    const auto archive = [&](const Trial &m) {
        std::vector<double> result(originals.size(),-1);
        for (const auto &p : rays) {
            if (const auto e = residual(m,p))
                result[p.index] = std::max(std::hypot((*e)[0],(*e)[1]),std::hypot((*e)[2],(*e)[3]));
        }
        return result;
    };
    FisheyePlaneRefit out{seed,0,0,-1,-1,archive(current),{},{}};
    std::vector<Prepared> training;
    V witness{0,0,0};
    for (const auto &r : rays)
        if (!originals[r.index].held_out && out.before[r.index] >= 0) {
            training.push_back(r);
            witness = add(witness,r.local);
        }
    out.training = training.size();
    if (out.training < gates.minimum_inliers) {
        out.after = out.before;
        return (floor_normal || policy!=FisheyeAttachmentFit::fixed) ? std::nullopt : std::optional(out);
    }
    constexpr double huber = SeriesRefinementConfig{}.huber_pixels;
    const auto length = [](const Residual &e){return std::hypot(std::hypot(e[0],e[1]),std::hypot(e[2],e[3]));};
    const auto objective = [&](const Trial &m) {
        double result = 0;
        for (const auto &p : training) {
            const auto e = residual(m,p);
            if (!e)
                return no_error;
            const auto d = length(*e);
            result += d <= huber ? .5*d*d : huber*(d-.5*huber);
        }
        return result;
    };
    const auto map_for = [&](Homography h) -> std::optional<FisheyePlaneMap> {
        auto inv = invert_homography(h);
        if (!inv)
            return {};
        if (dot(map_ray(*inv,map_ray(h,witness)),seed.source_axis) < 0)
            for (auto &v : *inv)
                v = -v;
        return FisheyePlaneMap{h,*inv,seed.source_axis,seed.world_axis};
    };
    constexpr double delta = 1e-6;
    bool optics_observable=false;
    const auto optimize = [&]<std::size_t n>(std::array<double,n> gauged,const auto &trial_map) {
        double damping = 1e-3;
        for (int i = 0; i < 24; ++i) {
            std::array<std::pair<Trial,Trial>,n> stencil;
            bool differential_available = true;
            for (std::size_t j = 0; j < n; ++j) {
                auto lo = gauged, hi = gauged;
                lo[j] -= delta;
                hi[j] += delta;
                const auto a0 = trial_map(lo), a1 = trial_map(hi);
                if (!a0 || !a1) {
                    differential_available = false;
                    break;
                }
                stencil[j] = {*a0,*a1};
            }
            std::array<std::array<double,n>,n> normal{};
            std::array<double,n> gradient{},scale{};
            for (const auto &p : training) {
                if (!differential_available)
                    break;
                const auto e = *residual(current,p);
                std::array<Residual,n> derivatives{};
                for (std::size_t j = 0; j < n; ++j) {
                    const auto lo = residual(stencil[j].first,p),hi = residual(stencil[j].second,p);
                    if (!lo || !hi) {
                        differential_available = false;
                        break;
                    }
                    for (std::size_t c = 0; c < e.size(); ++c)
                        derivatives[j][c] = ((*hi)[c]-(*lo)[c])/(2*delta);
                }
                const auto w = huber/std::max(huber,length(e));
                for (std::size_t j = 0; j < n; ++j)
                    for (std::size_t c = 0; c < e.size(); ++c) {
                        gradient[j] += w*e[c]*derivatives[j][c];
                        for (std::size_t k = 0; k <= j; ++k)
                            normal[j][k] += w*derivatives[j][c]*derivatives[k][c];
                    }
            }
            if (!differential_available)
                break;
            for (std::size_t j = 0; j < n; ++j)
                scale[j] = std::sqrt(std::max(1e-30,normal[j][j]));
            for (std::size_t j = 0; j < n; ++j) {
                gradient[j] /= scale[j];
                for (std::size_t k = 0; k <= j; ++k)
                    normal[j][k] = normal[k][j] = normal[j][k]/(scale[j]*scale[k]);
            }
            if constexpr (n>8) {
                std::vector<double> packed;
                packed.reserve(n*n);
                for (const auto &row:normal)
                    packed.insert(packed.end(),row.begin(),row.end());
                if (detail::normal_rank(std::move(packed),n).first<n) {
                    optics_observable=false;
                    break;
                }
                optics_observable=true;
            }
            bool adopted = false;
            for (int trial = 0; trial < 8; ++trial) {
                auto damped = normal;
                for (std::size_t j = 0; j < n; ++j)
                    damped[j][j] += damping;
                const auto e = detail::jacobi_symmetric(damped);
                auto proposal = gauged;
                for (std::size_t j = 0; j < n; ++j) {
                    double q = 0;
                    for (std::size_t k = 0; k < n; ++k)
                        q += gradient[k]*e.vectors[k][j];
                    for (std::size_t k = 0; k < n; ++k)
                        proposal[k] -= q*e.vectors[k][j]/(e.values[j]*scale[k]);
                }
                const auto m = trial_map(proposal);
                const auto cost = m ? objective(*m) : no_error;
                if (cost < out.final_loss-1e-10*std::max(1.,out.final_loss)) {
                    current = *m;
                    out.map = m->map;
                    out.final_loss = cost;
                    gauged = proposal;
                    damping = std::max(1e-8,damping*.3);
                    ++out.steps;
                    adopted = true;
                    break;
                }
                damping *= 10;
            }
            if (!adopted)
                break;
        }
    };
    if (!floor_normal) {
        const auto &initial = seed.source_to_world;
        const auto anchor = std::size_t(std::ranges::max_element(initial,{},[](double x){return std::abs(x);})
                                        -initial.begin());
        auto fixed = initial;
        for (auto &v : fixed)
            v /= std::abs(initial[anchor]);
        const auto column = [&](std::size_t i){return i+(i >= anchor);};
        const auto homography=[&](const auto &p) {
            auto m=fixed;
            for (std::size_t i=0;i<8;++i)
                m[column(i)]=p[i];
            return map_for(m);
        };
        out.initial_loss=out.final_loss=objective(current);
        if (policy!=FisheyeAttachmentFit::fixed) {
            const auto shift=rig.centre_shift_per_short_side;
            const auto fit=[&]<std::size_t n> {
                std::array<double,n> parameters{};
                for (std::size_t i=0;i<8;++i)
                    parameters[i]=fixed[column(i)];
                parameters[8]=shift.x;
                parameters[9]=shift.y;
                optimize(parameters,[&](const auto &p) -> std::optional<Trial> {
                    const Point2d centre{p[8],p[9]};
                    if (!(std::abs(centre.x)<=maximum_fisheye_centre_shift &&
                          std::abs(centre.y)<=maximum_fisheye_centre_shift))
                        return {};
                    double scale=1.;
                    if constexpr (n==11) {
                        scale=std::exp(p[10]);
                        const auto focal=rig.focal*scale;
                        if (!(focal>=minimum_fisheye_focal && focal<=maximum_fisheye_focal))
                            return {};
                    }
                    const auto m=homography(p);
                    if (!m)
                        return {};
                    const FisheyeAttachmentOptics optics{centre,scale};
                    return Trial{*m,optics.sensor(attached.working,rig),optics};
                });
            };
            if (policy==FisheyeAttachmentFit::centre_and_scale)
                fit.template operator()<11>();
            else
                fit.template operator()<10>();
            if (!optics_observable)
                return {};
            out.attachment_optics=current.optics.value_or(FisheyeAttachmentOptics{shift});
        } else {
            std::array<double,8> parameters;
            for (std::size_t i=0;i<parameters.size();++i)
                parameters[i]=fixed[column(i)];
            optimize(parameters,[&](const auto &p) -> std::optional<Trial> {
                const auto m=homography(p);
                return m ? std::optional(Trial{*m,{},{}}) : std::nullopt;
            });
        }
    } else {
        const auto basis=chart(*floor_normal);
        const auto in_floor_basis=basis ? multiply_homographies(seed.world_to_source,transpose(*basis))
                                        : std::nullopt;
        if (!in_floor_basis)
            return {};
        const auto &h=*in_floor_basis;
        const V tangent_x{h[0],h[3],h[6]},tangent_y{h[1],h[4],h[7]},offset{h[2],h[5],h[8]};
        const auto x=normalized(tangent_x);
        const auto tangent_plane=normalized(cross(tangent_x,tangent_y));
        const double scale=.5*(std::hypot(tangent_x.x,tangent_x.y,tangent_x.z)+
                               std::hypot(tangent_y.x,tangent_y.y,tangent_y.z));
        if (!x || !tangent_plane || scale<=1e-12)
            return {};
        const auto y=cross(*tangent_plane,*x);
        const Homography start{x->x,y.x,tangent_plane->x,x->y,y.y,tangent_plane->y,x->z,y.z,tangent_plane->z};
        const std::array<double,6> parameters{0,0,0,offset.x/scale,offset.y/scale,offset.z/scale};
        const auto trial_map=[&](const auto &p) -> std::optional<Trial> {
            auto h=start;
            // H = R + t*n^T in calibrated rays. In the floor basis its
            // tangent columns are orthonormal; only the normal column is free.
            for (std::size_t axis=0;axis<3;++axis) {
                const auto i=(axis+1)%3,j=(axis+2)%3;
                const double s=std::sin(p[axis]),c=std::cos(p[axis]);
                for (std::size_t k=0;k<3;++k) {
                    const auto a=h[i*3+k],b=h[j*3+k];
                    h[i*3+k]=c*a-s*b;
                    h[j*3+k]=s*a+c*b;
                }
            }
            // The optical centres must lie on the same side of the floor.
            if (!(h[2]*p[3]+h[5]*p[4]+h[8]*p[5]>0))
                return {};
            h[2]=p[3];
            h[5]=p[4];
            h[8]=p[5];
            const auto inverse=multiply_homographies(h,*basis);
            auto forward=inverse ? invert_homography(*inverse) : std::nullopt;
            if (!forward)
                return {};
            if (dot(map_ray(*forward,witness),seed.world_axis)<0)
                for (auto &v:*forward)
                    v=-v;
            const auto map=map_for(*forward);
            return map ? std::optional(Trial{*map,{},{}}) : std::nullopt;
        };
        const auto initial=trial_map(parameters);
        if (!initial)
            return {};
        out.initial_loss=out.final_loss=objective(*initial);
        if (!std::isfinite(out.initial_loss))
            return {};
        current=*initial;
        out.map=initial->map;
        optimize(parameters,trial_map);
    }
    out.after = archive(current);
    return out;
}
} // namespace

FisheyePlaneRefit refine_fisheye_original_plane(FisheyeImageGrid attached,
                                              std::span<const FisheyeImageGrid> frames,
                                              const FisheyeOriginalRig &rig,const FisheyePlaneMap &seed,
                                              std::span<const FisheyePlaneClaim> originals,
                                              std::optional<Point2d> attached_shift) {
    return *refine_plane(attached,frames,rig,seed,originals,attached_shift,{});
}

std::optional<FisheyePlaneRefit> refine_fisheye_horizontal_plane(FisheyeImageGrid attached,
        std::span<const FisheyeImageGrid> frames,const FisheyeOriginalRig &rig,const FisheyePlaneMap &seed,
        std::span<const FisheyePlaneClaim> originals,Direction3d downward) {
    return refine_plane(attached,frames,rig,seed,originals,{},downward);
}

std::optional<FisheyePlaneRefit> refine_fisheye_attachment_optics(FisheyeImageGrid attached,
        std::span<const FisheyeImageGrid> frames,const FisheyeOriginalRig &rig,const FisheyePlaneMap &seed,
        std::span<const FisheyePlaneClaim> originals,FisheyeAttachmentFit policy) {
    return refine_plane(attached,frames,rig,seed,originals,{},{},policy);
}

FisheyePlaneOrientationReview review_fisheye_plane_orientation(FisheyeImageGrid attached,
                                                               std::span<const FisheyeImageGrid> frames,
                                                               const FisheyeOriginalRig &rig,
                                                               std::span<const FisheyePlaneClaim> working,
                                                               std::span<const FisheyePlaneClaim> originals) {
    FisheyePlaneOrientationReview result;
    const auto expected = std::size_t(std::ranges::count_if(originals,[](const auto &m){return !m.held_out;}));
    if (expected < gates.minimum_inliers)
        return result;
    std::vector<SeriesFrame> dims;
    for (const auto &g : frames)
        dims.push_back(g.working);
    std::vector<FisheyePlaneClaim> training;
    for (const auto &m : working)
        if (!m.held_out)
            training.push_back(m);
    auto shift = rig.centre_shift_per_short_side;
    double best = no_error;
    for (std::size_t i = 0; i < result.trials.size(); ++i) {
        auto &trial = result.trials[i];
        trial.shift_per_short_side = shift;
        const auto seed = fit_fisheye_plane(attached.working,dims,rig,training,shift);
        trial.working_inliers = seed.training_inliers;
        if (seed.plane) {
            trial.original = refine_fisheye_original_plane(attached,frames,rig,*seed.plane,originals,shift);
            const auto &refit = *trial.original;
            if (refit.training == expected && refit.final_loss >= 0 && refit.final_loss < best) {
                best = refit.final_loss;
                result.selected = i;
            }
        }
        shift = {-shift.y,shift.x};
    }
    return result;
}

FisheyeFloorPatch select_fisheye_floor_patch(std::size_t width,std::size_t height,
        std::span<const std::optional<FloorRgb>> fixed,std::span<const std::optional<FloorRgb>> moved,
        std::span<const std::uint8_t> inside_support,std::size_t seed) {
    const auto area = checked_area(width,height);
    if (height < 2 || width != 2*height || area > 8'000'000 ||
        fixed.size() != area || moved.size() != area || inside_support.size() != area || seed >= area)
        throw std::invalid_argument("Invalid spherical floor patch raster");
    constexpr double limit = NativeBlendConfig{}.maximum_colour_difference;
    FisheyeFloorPatch result{std::vector<std::uint8_t>(area)};
    std::vector<std::uint8_t> observed(area);
    const auto finite = [](const std::optional<FloorRgb> &v) {
        return v && std::ranges::all_of(*v,[](double x){return std::isfinite(x);});
    };
    for (std::size_t p = 0; p < area; ++p)
        observed[p] = finite(fixed[p]) && finite(moved[p]);
    const auto neighbours = [&](std::size_t p,const auto &visit) {
        const auto row = p/width*width,x = p%width;
        visit(row+(x+width-1)%width);
        visit(row+(x+1)%width);
        if (p >= width)
            visit(p-width);
        if (p+width < area)
            visit(p+width);
    };
    if (!fixed[seed]) {
        std::vector<std::size_t> pending{seed};
        result.mask[seed]=1;
        bool supported=true;
        for (std::size_t i=0;i<pending.size();++i) {
            const auto p=pending[i];
            if (!inside_support[p] || !finite(moved[p])) {
                supported=false;
                break;
            }
            neighbours(p,[&](std::size_t q) {
                if (!fixed[q] && !result.mask[q]) {
                    result.mask[q]=1;
                    pending.push_back(q);
                }
            });
        }
        const auto filled=pending.size();
        const auto seam=[&](std::size_t p,std::size_t q)->std::optional<double> {
            if (!finite(fixed[q]) || !finite(moved[q]))
                return {};
            double excess=0;
            for (std::size_t c=0;c<3;++c) {
                const auto a=(*moved[p])[c],b=(*fixed[q])[c],v=(*moved[q])[c];
                if (std::abs(v-b)>limit)
                    return {};
                excess=std::max(excess,std::abs(a-b)-std::abs(a-v));
            }
            return excess<=limit ? std::optional(excess) : std::nullopt;
        };
        // If an edge cannot join the moved photo to the fixed one, the
        // neighbour must move too. This closes the least possible overlap.
        for (std::size_t i=0;i<pending.size() && supported;++i) {
            const auto p=pending[i];
            neighbours(p,[&](std::size_t q) {
                if (result.mask[q] || seam(p,q))
                    return;
                if (!inside_support[q] || !finite(fixed[q]) || !finite(moved[q])) {
                    supported=false;
                    return;
                }
                for (std::size_t c=0;c<3;++c)
                    if (((*fixed[q])[c]<1 && (*moved[q])[c]>=1) || (*fixed[q])[c]-(*moved[q])[c]>limit) {
                        // Preserve recorded detail against a dark obstruction in the moved view.
                        supported=false;
                        return;
                    }
                result.mask[q]=1;
                pending.push_back(q);
            });
        }
        if (supported)
            for (const auto p:pending)
                neighbours(p,[&](std::size_t q) {
                    if (!result.mask[q]) {
                        const auto excess=seam(p,q);
                        if (!excess)
                            throw std::logic_error("Floor hole escaped its directed seam constraint");
                        ++result.seam_edges;
                        result.maximum_seam_excess=std::max(result.maximum_seam_excess,*excess);
                    }
                });
        if (!supported || !result.seam_edges) {
            result=FisheyeFloorPatch{std::vector<std::uint8_t>(area)};
            result.status="floor_hole_not_supported";
            return result;
        }
        result.foreground_centres=result.filled_centres=filled;
        result.replaced_centres=pending.size();
        result.status=pending.size()==filled ? "floor_hole_seam_closed" : "floor_hole_seam_closed_with_overlap";
        return result;
    }
    const auto excess = [&](std::size_t p,std::size_t q) {
        if (!observed[p] || !observed[q])
            return no_error;
        double value = 0;
        for (std::size_t c = 0; c < 3; ++c) {
            const auto a = (*fixed[p])[c],b = (*fixed[q])[c],u = (*moved[p])[c],v = (*moved[q])[c];
            value = std::max(value,std::abs(u-b)-std::max(std::abs(a-b),std::abs(u-v)));
        }
        return value;
    };
    const auto positive_difference = [&](std::size_t p) {
        if (!observed[p])
            return false;
        double darker = 0,brighter = 0;
        for (std::size_t c = 0; c < 3; ++c) {
            const auto d = (*moved[p])[c]-(*fixed[p])[c];
            darker = std::max(darker,d);
            brighter = std::max(brighter,-d);
        }
        return darker > limit && brighter <= limit;
    };

    std::vector<std::uint8_t> blocked(area);
    std::vector<std::size_t> queue;
    for (std::size_t p = 0; p < area; ++p) {
        bool usable = inside_support[p] && observed[p];
        if (usable)
            for (std::size_t c = 0; c < 3; ++c)
                usable &= (*fixed[p])[c] >= 1 || (*moved[p])[c] < 1;
        if (!usable) {
            blocked[p] = 1;
            queue.push_back(p);
        }
    }
    // If changing p would force an unacceptable edge to an immutable q,
    // p also has to stay fixed. This is reverse reachability, not a local
    // truncation of the foreground at the support boundary.
    for (std::size_t i = 0; i < queue.size(); ++i) {
        const auto q = queue[i];
        neighbours(q,[&](std::size_t p) {
            if (!blocked[p] && excess(p,q) > limit) {
                blocked[p] = 1;
                queue.push_back(p);
            }
        });
    }
    if (blocked[seed] || !positive_difference(seed))
        return result;

    auto &mask = result.mask;
    queue.assign(1,seed);
    mask[seed] = 1;
    for (std::size_t i = 0; i < queue.size(); ++i)
        neighbours(queue[i],[&](std::size_t q) {
            if (!blocked[q] && !mask[q] && positive_difference(q)) {
                mask[q] = 1;
                queue.push_back(q);
            }
        });
    result.foreground_centres = queue.size();
    for (std::size_t i = 0; i < queue.size(); ++i) {
        const auto p = queue[i];
        neighbours(p,[&](std::size_t q) {
            if (!mask[q] && excess(p,q) > limit) {
                if (blocked[q])
                    throw std::logic_error("Floor patch escaped its directed seam constraint");
                mask[q] = 1;
                queue.push_back(q);
            }
        });
    }

    // A bright reflection from the old obstruction can remain inside the
    // discrepancy component. Fill only holes surrounded by that component
    // and without any protected source pixel.
    std::vector<std::uint8_t> exterior(area);
    queue.clear();
    for (std::size_t p = 0; p < area; ++p)
        if (!mask[p] && (blocked[p] || p < width || p >= area-width)) {
            exterior[p] = 1;
            queue.push_back(p);
        }
    for (std::size_t i = 0; i < queue.size(); ++i)
        neighbours(queue[i],[&](std::size_t q) {
            if (!mask[q] && !exterior[q]) {
                exterior[q] = 1;
                queue.push_back(q);
            }
        });
    for (std::size_t p = 0; p < area; ++p)
        mask[p] |= !exterior[p];

    for (std::size_t p = 0; p < area; ++p)
        if (mask[p]) {
            if (blocked[p])
                throw std::logic_error("Floor patch selected an unsupported original sample");
            ++result.replaced_centres;
            neighbours(p,[&](std::size_t q) {
                if (!mask[q]) {
                    ++result.seam_edges;
                    result.maximum_seam_excess = std::max(result.maximum_seam_excess,excess(p,q));
                }
            });
        }
    if (result.maximum_seam_excess > limit)
        throw std::logic_error("Floor patch did not yield a closed measured seam");
    if (result.seam_edges == 0) {
        std::ranges::fill(mask,0);
        result.replaced_centres = 0;
        result.status = "floor_patch_has_no_measured_seam";
        return result;
    }
    result.status = "floor_patch_seam_closed";
    return result;
}

std::vector<std::uint8_t> select_fisheye_floor_donors(const RgbImage &source_map,
        std::span<const std::optional<FloorRgb>> fixed,std::span<const std::optional<FloorRgb>> moved,
        std::span<const std::uint8_t> inside_support,std::span<const std::uint8_t> replaced) {
    const auto w=source_map.width,h=source_map.height,area=checked_area(w,h);
    if (h<2 || w!=2*h || area>8'000'000 || source_map.pixels.size()!=3*area ||
        fixed.size()!=area || moved.size()!=area || inside_support.size()!=area || replaced.size()!=area)
        throw std::invalid_argument("Invalid spherical floor donor raster");
    constexpr double limit=NativeBlendConfig{}.maximum_colour_difference;
    const auto owner=[&](std::size_t p){return source_map.pixels[3*p+1];};
    std::vector<std::uint8_t> eligible(area),donors(area);
    for (std::size_t p=0;p<area;++p) {
        if (!owner(p) || !inside_support[p] || replaced[p] || !fixed[p] || !moved[p])
            continue;
        const auto &a=*fixed[p],&b=*moved[p];
        eligible[p]=std::abs(a[0]-b[0])<=limit && std::abs(a[1]-b[1])<=limit &&
                    std::abs(a[2]-b[2])<=limit;
    }
    for (std::size_t y=1;y+1<h;++y)
        for (std::size_t x=0;x<w;++x) {
            const auto p=y*w+x;
            if (!eligible[p])
                continue;
            bool complete=true;
            for (const auto row:{y-1,y,y+1})
                for (const auto col:{(x+w-1)%w,x,(x+1)%w}) {
                    const auto q=row*w+col;
                    complete &= eligible[q] && owner(q)==owner(p);
                }
            donors[p]=complete ? 255 : 0;
        }
    return donors;
}
} // namespace panorama
