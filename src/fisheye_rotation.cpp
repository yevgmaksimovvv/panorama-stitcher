#include "panorama/spherical_capacity.hpp"
#include "panorama/fisheye_rotation.hpp"
#include "panorama/detail/fisheye_pair_fit.hpp"
#include "panorama/detail/jacobi9.hpp"
#include "panorama/detail/match_groups.hpp"
#include "panorama/image.hpp"
#include "panorama/rotation_camera_bundle.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numbers>
#include <random>
#include <stdexcept>
#include <tuple>

namespace panorama {
namespace {
constexpr double pi = std::numbers::pi;
constexpr GeometryConfig acceptance{};
constexpr double no_error = std::numeric_limits<double>::infinity();

using Vec = Direction3d;
Vec add(Vec a, Vec b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
Vec subtract(Vec a, Vec b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
Vec scale(Vec a,double s) { return {s*a.x,s*a.y,s*a.z}; }
Vec cross(Vec a,Vec b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
std::optional<Vec> unit(Vec a) {
    const double n = std::hypot(a.x,a.y,a.z);
    return std::isfinite(n) && n > 1e-9 ? std::optional(scale(a,1/n)) : std::nullopt;
}
Vec rotate(const Homography &m,Vec v) {
    return {m[0]*v.x+m[1]*v.y+m[2]*v.z,m[3]*v.x+m[4]*v.y+m[5]*v.z,m[6]*v.x+m[7]*v.y+m[8]*v.z};
}
Homography transpose(const Homography &m) { return {m[0],m[3],m[6],m[1],m[4],m[7],m[2],m[5],m[8]}; }
Homography product(const Homography &a,const Homography &b) {
    Homography out{};
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            for (std::size_t k = 0; k < 3; ++k)
                out[3*i+j] += a[3*i+k]*b[3*k+j];
    return out;
}
Point2d centre(SeriesFrame frame) { return {(.5*frame.width-.5),(.5*frame.height-.5)}; }
bool acquired(SeriesFrame frame,Point2d p) {
    return inside_pixel_support(frame.width,frame.height,p.x,p.y,PixelSupport::complete_pixels);
}
double profile_radius(const FisheyeRadialProfile &p,double u) {
    const auto &a=p.coefficients;
    return u*(((a[3]*u+a[2])*u+a[1])*u+a[0]);
}
bool monotone_profile(const FisheyeRadialProfile &p) {
    if (!(p.angle_limit>0 && p.angle_limit<pi) ||
        !std::ranges::all_of(p.coefficients,[](double a){return std::isfinite(a);}))
        return false;
    double scale=0;
    for (double a:p.coefficients)
        scale=std::max(scale,std::abs(a));
    const auto endpoint=profile_radius(p,1);
    if (!(scale>0 && endpoint>0) || !std::isfinite(endpoint))
        return false;
    const double a=p.coefficients[0]/scale,b=p.coefficients[1]/scale,
                 c=p.coefficients[2]/scale,d=p.coefficients[3]/scale;
    const auto positive=[&](double u) {
        return u<0 || u>1 || ((4*d*u+3*c)*u+2*b)*u+a>0;
    };
    if (!positive(0) || !positive(1))
        return false;
    // The derivative's only possible interior minima are roots of this
    // quadratic. Checking it rules out hidden folds between sampled radii.
    const double q2=12*d,q1=6*c,q0=2*b;
    if (q2==0)
        return q1==0 || positive(-q0/q1);
    const double discriminant=q1*q1-4*q2*q0;
    if (discriminant<0)
        return true;
    const double q=-.5*(q1+std::copysign(std::sqrt(discriminant),q1));
    return q==0 || (positive(q/q2) && positive(q0/q));
}
} // namespace

bool valid_fisheye_radial_shape(double radial_bend,double outer_bend) {
    return std::isfinite(radial_bend) && std::isfinite(outer_bend) &&
           std::abs(radial_bend)+(5./3.)*std::abs(outer_bend) <= maximum_fisheye_radial_bend;
}
std::optional<double> rectilinear_derivative_scale(double maximum_angle) {
    if (!(maximum_angle >= 0 && maximum_angle < pi/2))
        return {};
    const auto cosine=std::cos(maximum_angle);
    return 1/(cosine*cosine);
}
double FisheyeRadialProfile::derivative_upper_bound() const {
    const auto &c=coefficients;
    return (std::abs(c[0])+2*std::abs(c[1])+3*std::abs(c[2])+4*std::abs(c[3]))/angle_limit;
}

FisheyeSensor::FisheyeSensor(SeriesFrame frame,double focal,FisheyeProjection projection,double radial_bend,
                             Point2d shift,double outer_bend)
    : frame_(frame), centre_{centre(frame).x+shift.x,centre(frame).y+shift.y},
      focal_(focal), radial_bend_(radial_bend), outer_bend_(outer_bend), projection_(projection) {
    if (frame.width < 2 || frame.height < 2 || !std::isfinite(focal) || focal <= 0 ||
        !valid_fisheye_radial_shape(radial_bend,outer_bend) ||
        !acquired(frame,centre_) ||
        (projection != FisheyeProjection::equidistant && projection != FisheyeProjection::equisolid &&
         projection != FisheyeProjection::rectilinear) ||
        (projection == FisheyeProjection::rectilinear && (radial_bend != 0 || outer_bend != 0)))
        throw std::invalid_argument("Invalid fisheye sensor parameters");
}
FisheyeSensor FisheyeSensor::calibrated_equidistant(SeriesFrame frame,double focal,Point2d shift,double k1,double k2) {
    FisheyeSensor camera(frame,focal,FisheyeProjection::equidistant,0.,shift);
    const double b=k1*pi*pi,e=k2*pi*pi*pi*pi;
    const auto slope=[&](double z){return 1.+3.*b*z+5.*e*z*z;};
    const double vertex=e!=0.?-3.*b/(10.*e):0.;
    if(!std::isfinite(b)||!std::isfinite(e)||!std::isfinite(slope(1.))||slope(1.)<=0.||
       (vertex>0.&&vertex<1.&&slope(vertex)<=0.))
        throw std::invalid_argument("Non-monotone calibrated fisheye");
    camera.radial_bend_=b;camera.outer_bend_=e;
    return camera;
}
FisheyeSensor::FisheyeSensor(SeriesFrame frame,FisheyeRadialProfile profile,Point2d shift)
    : FisheyeSensor(frame,1.,FisheyeProjection::equidistant,0.,shift) {
    if (!monotone_profile(profile))
        throw std::invalid_argument("Fisheye radial profile is not monotone on its calibrated domain");
    profile_=profile;
}
std::optional<Direction3d> FisheyeSensor::direction(Point2d p) const {
    if (!acquired(frame_,p))
        return {};
    const auto c = centre_;
    const double x = (p.x-c.x)/focal_,y = (p.y-c.y)/focal_,r = std::hypot(x,y);
    if (projection_ == FisheyeProjection::rectilinear)
        return unit({x,y,1});
    if (profile_) {
        if (!std::isfinite(r) || r>profile_radius(*profile_,1))
            return {};
        if (r==0)
            return Vec{0,0,1};
        double lo=0,hi=1;
        for (int i=0;i<48;++i) {
            const auto mid=(lo+hi)*.5;
            if (profile_radius(*profile_,mid)<r)
                lo=mid;
            else
                hi=mid;
        }
        const auto theta=(lo+hi)*.5*profile_->angle_limit;
        const double s=std::sin(theta)/r;
        return Vec{x*s,y*s,std::cos(theta)};
    }
    const double limit = projection_ == FisheyeProjection::equidistant ? pi : 2.;
    if (!std::isfinite(r) || r >= limit*(1+radial_bend_+outer_bend_))
        return {};
    if (r == 0)
        return Vec{0,0,1};
    double base = r;
    if (radial_bend_ != 0 || outer_bend_ != 0) {
        const auto y = r/limit;
        double lo = 0,hi = 1;
        for (int i = 0; i < 48; ++i) {
            const auto mid = (lo+hi)*.5;
            if (mid*(1+radial_bend_*mid*mid+outer_bend_*mid*mid*mid*mid) < y)
                lo = mid;
            else
                hi = mid;
        }
        base = limit*(lo+hi)*.5;
    }
    const double theta = projection_ == FisheyeProjection::equidistant ? base : 2*std::asin(base/2);
    const double s = std::sin(theta)/r;
    return Vec{x*s,y*s,std::cos(theta)};
}
std::optional<Point2d> FisheyeSensor::coordinate(Direction3d ray) const {
    const auto p = model_coordinate(ray);
    return p && acquired(frame_,*p) ? p : std::nullopt;
}
std::optional<Point2d> FisheyeSensor::model_coordinate(Direction3d ray) const {
    const double side = std::hypot(ray.x,ray.y);
    if (!std::isfinite(side) || !std::isfinite(ray.z))
        return {};
    const auto c = centre_;
    if (projection_ == FisheyeProjection::rectilinear) {
        if (ray.z <= 0)
            return {};
        const Point2d p{c.x+focal_*(ray.x/ray.z),c.y+focal_*(ray.y/ray.z)};
        return std::isfinite(p.x) && std::isfinite(p.y) ? std::optional(p) : std::nullopt;
    }
    if (side == 0)
        return ray.z > 0 ? std::optional(c) : std::nullopt;
    const double theta = std::atan2(side,ray.z);
    if (theta >= pi)
        return {};
    if (profile_) {
        if (theta>profile_->angle_limit)
            return {};
        const auto radius=profile_radius(*profile_,theta/profile_->angle_limit);
        return Point2d{c.x+radius*(ray.x/side),c.y+radius*(ray.y/side)};
    }
    const double base = projection_ == FisheyeProjection::equidistant ? theta : 2*std::sin(theta/2);
    const double fraction = base/(projection_ == FisheyeProjection::equidistant ? pi : 2.);
    // The derivative of the normalized polynomial is at least .25.
    const double radial = focal_*base*(1+radial_bend_*fraction*fraction+
                                        outer_bend_*fraction*fraction*fraction*fraction);
    const Point2d p{c.x+radial*(ray.x/side),c.y+radial*(ray.y/side)};
    return std::isfinite(p.x) && std::isfinite(p.y) ? std::optional(p) : std::nullopt;
}

namespace {
struct Claim {
    PointPair points;
    Vec from,to;
};
using Pair = detail::FisheyePairIndices;
using Fit = detail::FisheyePairFit;

std::optional<Homography> bisector_basis(Vec first,Vec second) {
    const auto x = unit(add(first,second)), y = unit(subtract(first,second));
    if (!x || !y)
        return {};
    const auto z = cross(*x,*y);
    return Homography{x->x,y->x,z.x,x->y,y->y,z.y,x->z,y->z,z.z};
}
double pixel_error(const Homography &m,const Homography &inverse,const Claim &p,
                   const FisheyeSensor &a,const FisheyeSensor &b) {
    const auto right = b.coordinate(rotate(m,p.from)), left = a.coordinate(rotate(inverse,p.to));
    if (!left || !right)
        return no_error;
    return std::max(std::hypot(right->x-p.points.right.x,right->y-p.points.right.y),
                    std::hypot(left->x-p.points.left.x,left->y-p.points.left.y));
}
std::optional<Claim> rays(PointPair pixels,const FisheyeSensor &a,const FisheyeSensor &b) {
    const auto u = a.direction(pixels.left), v = b.direction(pixels.right);
    return u && v ? std::optional(Claim{pixels,*u,*v}) : std::nullopt;
}
Homography refine_fit(std::span<const Claim> inliers) {
    std::array<std::array<double,4>,4> ata{};
    for (const auto &r : inliers) {
        // Unit-quaternion alignment: q * (0,from) = (0,to) * q.
        const auto d = subtract(r.from,r.to), s = add(r.from,r.to);
        const std::array<std::array<double,4>,4> a{{
            {0,-d.x,-d.y,-d.z},{d.x,0,s.z,-s.y},{d.y,-s.z,0,s.x},{d.z,s.y,-s.x,0}}};
        for (const auto &row : a)
            for (std::size_t i = 0; i < row.size(); ++i)
                for (std::size_t j = 0; j < row.size(); ++j)
                    ata[i][j] += row[i]*row[j];
    }
    const auto eigen = detail::jacobi_symmetric(ata);
    const auto c = std::size_t(std::ranges::min_element(eigen.values)-eigen.values.begin());
    const double w = eigen.vectors[0][c], x = eigen.vectors[1][c],
                 y = eigen.vectors[2][c], z = eigen.vectors[3][c];
    return {1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
            2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
            2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)};
}
double hull_area(std::vector<Point2d> points) {
    const auto key = [](Point2d p) { return std::pair{p.x,p.y}; };
    std::ranges::sort(points,{},key);
    points.erase(std::ranges::unique(points,{},key).begin(),points.end());
    if (points.size() < 3)
        return 0;
    std::vector<Point2d> hull;
    const auto turn = [](Point2d a,Point2d b,Point2d c) {
        return (b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
    };
    const auto append = [&](Point2d p,std::size_t side_start) {
        while (hull.size() > side_start+1 && turn(hull[hull.size()-2],hull.back(),p) <= 0)
            hull.pop_back();
        hull.push_back(p);
    };
    for (const auto p : points)
        append(p,0);
    const auto end = hull.size()-1;
    for (std::size_t i = points.size()-1; i > 0; --i)
        append(points[i-1],end);
    double twice = 0;
    for (std::size_t i = 1; i < hull.size(); ++i)
        twice += hull[i-1].x*hull[i].y-hull[i-1].y*hull[i].x;
    return std::abs(twice)*.5;
}
FisheyePairSupport measure_support(std::span<const PointPair> inliers,std::size_t total,SeriesFrame a,SeriesFrame b) {
    FisheyePairSupport result;
    result.inliers=inliers.size();
    if (inliers.size()<acceptance.minimum_inliers) {
        result.status="insufficient_inliers";
        return result;
    }
    if (inliers.size()<acceptance.minimum_inlier_ratio*total) {
        result.status="insufficient_inlier_fraction";
        return result;
    }
    std::vector<Point2d> left,right;
    for (const auto &p : inliers) {
        left.push_back(p.left);
        right.push_back(p.right);
    }
    const auto first=hull_area(std::move(left)),second=hull_area(std::move(right));
    result.first_hull_fraction=first/(double(a.width)*a.height);
    result.second_hull_fraction=second/(double(b.width)*b.height);
    result.status=first>=acceptance.minimum_hull_fraction*a.width*a.height &&
                  second>=acceptance.minimum_hull_fraction*b.width*b.height
        ? "supported" : "insufficient_spatial_extent";
    return result;
}
Fit fit_pair(const Pair &pair,std::span<const SeriesFrame> frames,std::span<const SeriesFitMatch> claims,
             std::span<const FisheyeSensor> sensors) {
    const auto &a = sensors[pair.from], &b = sensors[pair.to];
    std::vector<Claim> rows;
    for (const auto i : pair.training)
        if (const auto r = rays(claims[i].points,a,b))
            rows.push_back(*r);
    Fit best;
    if (rows.size() < 2)
        return best;
    const auto consider = [&](const Homography &q) {
        const auto inverse = transpose(q);
        std::size_t n = 0;
        double cost = acceptance.inlier_threshold*(pair.training.size()-rows.size());
        for (const auto &r : rows) {
            const double error = pixel_error(q,inverse,r,a,b);
            n += error <= acceptance.inlier_threshold;
            cost += std::min(error,acceptance.inlier_threshold);
        }
        if (n >= 2 && (n > best.count || (n == best.count && cost < best.cost)))
            best = {q,n,cost,{}};
    };
    const auto start = [&](std::size_t i,std::size_t j) {
        const auto &u = rows[i], &v = rows[j];
        const auto x = bisector_basis(u.from,v.from), y = bisector_basis(u.to,v.to);
        if (x && y)
            consider(product(*y,transpose(*x)));
    };
    constexpr std::size_t trials = 512;
    if (rows.size()*(rows.size()-1)/2 <= trials) {
        for (std::size_t i = 0; i < rows.size(); ++i)
            for (std::size_t j = i+1; j < rows.size(); ++j)
                start(i,j);
    } else {
        std::mt19937_64 random(acceptance.seed);
        for (std::size_t i = 0; i < trials; ++i) {
            const auto first = random()%rows.size(), second = random()%(rows.size()-1);
            start(first,second+(second>=first));
        }
    }
    if (!best.rotation)
        return best;
    const auto support = [&] {
        std::vector<Claim> inliers;
        const auto inverse = transpose(*best.rotation);
        for (const auto &r : rows)
            if (pixel_error(*best.rotation,inverse,r,a,b) <= acceptance.inlier_threshold)
                inliers.push_back(r);
        return inliers;
    };
    for (int i = 0; i < 3; ++i)
        consider(refine_fit(support()));
    std::vector<PointPair> inliers;
    for (const auto &r : support())
        inliers.push_back(r.points);
    best.support = measure_support(inliers,pair.training.size(),frames[pair.from],frames[pair.to]);
    return best;
}
std::vector<FisheyeSensor> make_sensors(std::span<const SeriesFrame> frames,double focal,FisheyeProjection kind) {
    std::vector<FisheyeSensor> sensors;
    for (const auto frame : frames)
        sensors.emplace_back(frame,focal*std::min(frame.width,frame.height),kind);
    return sensors;
}
struct Profile {
    FisheyeProjection kind = FisheyeProjection::equidistant;
    double focal = 0;
    std::vector<Fit> fits;
    std::vector<std::size_t> tree;
    std::size_t reference = 0;
    std::size_t edges = 0,inliers = 0;
    double cost = 0;
    auto score() const { return std::tuple{tree.size(),edges,inliers,-cost}; }
};
Profile profile(std::span<const SeriesFrame> frames,std::span<const SeriesFitMatch> claims,
                std::span<const Pair> pairs,FisheyeProjection kind,double focal) {
    Profile p;
    p.kind = kind;
    p.focal = focal;
    const auto sensors = make_sensors(frames,focal,kind);
    std::vector<std::size_t> order;
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        const auto f = fit_pair(pairs[i],frames,claims,sensors);
        p.fits.push_back(f);
        p.inliers+=f.count;
        p.cost+=f.rotation ? f.cost : acceptance.inlier_threshold*pairs[i].training.size();
        if (f.support.accepted())
            order.push_back(i);
    }
    p.edges=order.size();
    std::stable_sort(order.begin(),order.end(),[&](std::size_t a,std::size_t b) {
        return std::pair{p.fits[a].count,-p.fits[a].cost} > std::pair{p.fits[b].count,-p.fits[b].cost};
    });
    detail::DisjointSets components(frames.size());
    for (const auto i : order)
        if (components.join(pairs[i].from,pairs[i].to))
            p.tree.push_back(i);
    std::vector<std::size_t> number(frames.size());
    for (std::size_t i=0;i<frames.size();++i)
        ++number[components.root(i)];
    for (std::size_t i=1;i<frames.size();++i)
        if (number[components.root(i)]>number[components.root(p.reference)])
            p.reference=i;
    return p;
}
bool held_out(std::size_t group) {
    // Fixed splitmix finalizer of the spatial component's stable identifier.
    auto h = std::uint64_t(group)+0x9e3779b97f4a7c15ULL;
    h = (h^(h>>30))*0xbf58476d1ce4e5b9ULL;
    h = (h^(h>>27))*0x94d049bb133111ebULL;
    return ((h^(h>>31))%3) == 0;
}
void refine_world_rotations(std::span<std::optional<Homography>> poses,std::size_t reference,std::span<const Pair> pairs,
                            std::span<const SeriesFitMatch> claims,std::span<const FisheyeSensor> sensors,
                            std::span<const Fit> fits) {
    struct Link {
        std::size_t peer;
        Vec ray,peer_ray;
    };
    std::vector<std::vector<Link>> links(poses.size());
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        const auto &p = pairs[i];
        if (!fits[i].support.accepted() || !poses[p.from] || !poses[p.to])
            continue;
        const auto &a = sensors[p.from], &b = sensors[p.to];
        const auto &rotation = *fits[i].rotation;
        const auto inverse = transpose(rotation);
        for (const auto j : p.training) {
            const auto r = rays(claims[j].points,a,b);
            if (r && pixel_error(rotation,inverse,*r,a,b) <= acceptance.inlier_threshold) {
                links[p.from].push_back({p.to,r->from,r->to});
                links[p.to].push_back({p.from,r->to,r->from});
            }
        }
    }
    // Each block sees only the frozen training links. The gauge stays fixed.
    constexpr std::size_t sweeps = 32;
    for (std::size_t pass = 0; pass < sweeps; ++pass)
        for (std::size_t f = 0; f < links.size(); ++f) {
            if (f==reference || links[f].empty())
                continue;
            std::vector<Claim> observed;
            observed.reserve(links[f].size());
            for (const auto &link : links[f])
                observed.push_back({{},link.ray,rotate(*poses[link.peer],link.peer_ray)});
            poses[f] = refine_fit(observed);
        }
}
struct BundleHoldout {
    std::size_t count = 0, inliers = 0;
    double capped_error = 0;
};

BundleHoldout score_bundle_holdout(std::span<const RotationCamera> cameras,std::span<const Pair> pairs,
                                  std::span<const SeriesFitMatch> claims) {
    BundleHoldout score;
    for (const auto &pair : pairs)
        for (const auto i : pair.validation) {
            const auto observation=rotation_camera_residual(cameras[pair.from],cameras[pair.to],claims[i].points);
            double error=no_error;
            if (observation.valid) {
                const auto &r=observation.residual;
                error=std::max(std::hypot(r[0],r[1]),std::hypot(r[2],r[3]));
            }
            ++score.count;
            score.inliers+=error<=acceptance.inlier_threshold;
            score.capped_error+=std::min(error,acceptance.inlier_threshold);
        }
    return score;
}

void propose_rotation_bundle(FisheyeRotationReview &out,std::span<const SeriesFrame> frames,
                             std::span<const Pair> pairs,std::span<const SeriesFitMatch> claims,
                             std::span<const FisheyeSensor> sensors,std::span<const Fit> fits) {
    auto &evidence=out.bundle.emplace();
    evidence.focal_before=out.focal_per_short_side;
    if (!out.training_graph_connected) {
        evidence.status="disconnected_initial_graph";
        return;
    }
    const auto aspect=[](SeriesFrame frame) {
        return double(std::min(frame.width,frame.height))/std::max(frame.width,frame.height);
    };
    const auto base_aspect=aspect(frames.front());
    if (std::ranges::any_of(frames,[&](SeriesFrame frame) {
            return std::abs(aspect(frame)-base_aspect)>128*std::numeric_limits<double>::epsilon();
        })) {
        evidence.status="mixed_sensor_aspects";
        return;
    }
    std::vector<RotationCamera> cameras;
    cameras.reserve(frames.size());
    for (std::size_t i=0;i<frames.size();++i) {
        const auto frame=frames[i];
        const auto f=out.focal_per_short_side*std::min(frame.width,frame.height);
        const auto c=centre(frame);
        cameras.emplace_back(PinholeIntrinsics{frame.width,frame.height,f,f,c.x,c.y},*out.optical_to_reference[i]);
    }
    std::vector<SeriesFitMatch> training;
    training.reserve(claims.size());
    for (std::size_t j=0;j<pairs.size();++j) {
        if (!fits[j].support.accepted())
            continue;
        const auto &p=pairs[j];
        const auto &a=sensors[p.from],&b=sensors[p.to];
        const auto &forward=*fits[j].rotation;
        const auto inverse=transpose(forward);
        for (const auto i:p.training)
            if (const auto r=rays(claims[i].points,a,b);
                r && pixel_error(forward,inverse,*r,a,b)<=acceptance.inlier_threshold)
                training.push_back(claims[i]);
    }
    evidence.training=training.size();
    RotationCameraBundleConfig config;
    config.shared_normalized_focal=true;
    const auto bundle=refine_rotation_cameras(cameras,training,out.reference_sensor,config);
    evidence.status=bundle.status;
    if (!bundle.improved_fit || !bundle.converged)
        return;

    const auto before=score_bundle_holdout(cameras,pairs,claims);
    const auto after=score_bundle_holdout(bundle.proposed,pairs,claims);
    evidence.held_out=before.count;
    evidence.inliers_before=before.inliers;
    evidence.inliers_after=after.inliers;
    evidence.capped_error_before=before.capped_error;
    evidence.capped_error_after=after.capped_error;
    evidence.focal_after=bundle.proposed.front().intrinsics().fx/std::min(frames.front().width,frames.front().height);
    if (!after.inliers || after.inliers<before.inliers || after.capped_error>=before.capped_error) {
        evidence.status="heldout_nonregression_failed";
        return;
    }
    for (std::size_t i=0;i<frames.size();++i)
        out.optical_to_reference[i]=bundle.proposed[i].camera_to_world();
    out.focal_per_short_side=evidence.focal_after;
    evidence.adopted=true;
}

FisheyeRotationReview fit_rotation_component(std::span<const SeriesFrame> frames,
                                             std::span<const SeriesFitMatch> claims,
                                             bool rectilinear,bool try_rotation_bundle) {
    if (frames.size() < 2 || claims.size() > 4096)
        throw std::invalid_argument("Fisheye review input exceeds its frame or claim budget");
    for (const auto &c : claims)
        if (c.source >= c.target || c.target >= frames.size() || !acquired(frames[c.source],c.points.left) ||
            !acquired(frames[c.target],c.points.right))
            throw std::invalid_argument("Fisheye correspondence differs from its acquired source grid");
    const auto groups = detail::group_match_endpoints(claims,3,100'000);
    if (!groups.completed)
        throw std::invalid_argument("Fisheye track-grouping budget exceeded");
    FisheyeRotationReview out;
    out.claims.resize(claims.size());
    std::vector<Pair> pairs;
    std::map<std::pair<std::size_t,std::size_t>,std::size_t> slots;
    if (frames.size()<=default_fisheye_source_limit)
        for (std::size_t a=0;a<frames.size();++a)
            for (std::size_t b=a+1;b<frames.size();++b)
                slots.emplace(std::pair{a,b},0);
    else
        for (const auto &claim:claims)
            slots.try_emplace(std::pair{claim.source,claim.target},0);
    for (auto &[edge,slot]:slots) {
        slot=pairs.size();
        pairs.push_back({edge.first,edge.second,{},{}});
    }
    for (std::size_t i = 0; i < claims.size(); ++i) {
        const auto &c = claims[i];
        auto &p = pairs[slots.at({c.source,c.target})];
        const bool test = held_out(groups.endpoint_groups[groups.match_endpoints[i][0]]);
        out.claims[i].held_out = test;
        (test ? p.validation : p.training).push_back(i);
    }
    Profile best;
    // Search log focal length on training only. The pinhole range supports
    // narrow fields through the bundle solver's maximum focal ratio of 20.
    constexpr std::array fisheye_families{FisheyeProjection::equidistant,FisheyeProjection::equisolid};
    constexpr std::array rectilinear_family{FisheyeProjection::rectilinear};
    const auto families=rectilinear ? std::span<const FisheyeProjection>(rectilinear_family)
                                    : std::span<const FisheyeProjection>(fisheye_families);
    const double low = std::log(.24), high = std::log(rectilinear ? 20. : 1.2);
    for (const auto kind : families) {
        Profile family;
        const auto examine = [&](double t) {
            auto p = profile(frames,claims,pairs,kind,std::exp(t));
            if (family.fits.empty() || p.score() > family.score())
                family = std::move(p);
        };
        double step = (high-low)/24;
        for (int i = 0; i <= 24; ++i)
            examine(std::min(high,low+i*step));
        for (int level = 0; level < 5; ++level) {
            const auto middle = std::log(family.focal);
            step /= 4;
            for (int i = -4; i <= 4; ++i)
                if (i && middle+i*step > low && middle+i*step < high)
                    examine(middle+i*step);
        }
        if (best.fits.empty() || family.score() > best.score())
            best = std::move(family);
    }
    out.projection = best.kind;
    out.focal_per_short_side = best.focal;
    out.reference_sensor=best.reference;
    out.optical_to_reference.resize(frames.size());
    out.optical_to_reference[best.reference]=identity_homography;
    const auto tree_sensors = make_sensors(frames,best.focal,best.kind);
    for (std::size_t pass = 1; pass < frames.size(); ++pass)
        for (const auto i : best.tree) {
            const auto &p = pairs[i];
            const auto &q = *best.fits[i].rotation;
            auto &a = out.optical_to_reference[p.from], &b = out.optical_to_reference[p.to];
            if (a && !b) b = product(*a,transpose(q));
            if (b && !a) a = product(*b,q);
        }
    out.training_graph_connected = std::ranges::all_of(out.optical_to_reference,[](const auto &m){ return m.has_value(); });
    const auto tree_poses = out.optical_to_reference;
    refine_world_rotations(out.optical_to_reference,out.reference_sensor,pairs,claims,tree_sensors,best.fits);
    std::vector<FisheyeSensor> refined_sensors;
    if (try_rotation_bundle && rectilinear) {
        propose_rotation_bundle(out,frames,pairs,claims,tree_sensors,best.fits);
        if (out.bundle->adopted) {
            refined_sensors=make_sensors(frames,out.focal_per_short_side,best.kind);
            for (std::size_t j=0;j<pairs.size();++j)
                best.fits[j]=fit_pair(pairs[j],frames,claims,refined_sensors);
        }
    }
    const auto &sensors=refined_sensors.empty() ? tree_sensors : refined_sensors;
    detail::DisjointSets validation(frames.size());
    for (std::size_t j = 0; j < pairs.size(); ++j) {
        const auto &p = pairs[j];
        const auto &a = out.optical_to_reference[p.from], &b = out.optical_to_reference[p.to];
        const auto global = a && b ? std::optional(product(transpose(*b),*a)) : std::nullopt;
        const auto tree = a && b ? std::optional(product(transpose(*tree_poses[p.to]),*tree_poses[p.from])) : std::nullopt;
        const auto &local = best.fits[j];
        const auto &first = sensors[p.from], &second = sensors[p.to];
        FisheyePairEvidence row;
        row.first = p.from;
        row.second = p.to;
        row.training = p.training.size();
        row.training_inliers = local.count;
        row.held_out = p.validation.size();
        row.used_for_initialization = std::ranges::find(best.tree,j) != best.tree.end();
        row.training_support=local.support;
        if (local.support.accepted() && a && b) {
            const auto inverse = transpose(*local.rotation);
            for (const auto i : p.training)
                if (const auto r = rays(claims[i].points,first,second))
                    out.claims[i].training_inlier =
                        pixel_error(*local.rotation,inverse,*r,first,second) <= acceptance.inlier_threshold;
        }
        std::vector<PointPair> support,local_support;
        std::vector<double> errors;
        for (const auto i : p.validation) {
            const auto c = rays(claims[i].points,first,second);
            if (!c)
                continue;
            const auto error = [&](const std::optional<Homography> &m) {
                const auto e = m ? pixel_error(*m,transpose(*m),*c,first,second) : no_error;
                return std::isfinite(e) ? e : -1.;
            };
            auto &r = out.claims[i];
            r.pair_error = error(local.rotation);
            r.global_error = error(global);
            double tree_error = error(tree);
            if (tree && !refined_sensors.empty()) {
                const auto &tree_first=tree_sensors[p.from],&tree_second=tree_sensors[p.to];
                const auto tree_claim=rays(claims[i].points,tree_first,tree_second);
                tree_error=tree_claim ? pixel_error(*tree,transpose(*tree),*tree_claim,tree_first,tree_second) : -1.;
            }
            row.tree_holdout_inliers += tree_error >= 0 && tree_error <= acceptance.inlier_threshold;
            if (r.pair_error>=0 && r.pair_error<=acceptance.inlier_threshold)
                local_support.push_back(c->points);
            if (r.global_error >= 0 && r.global_error <= acceptance.inlier_threshold) {
                support.push_back(c->points);
                errors.push_back(r.global_error);
            }
        }
        std::ranges::sort(errors);
        row.global_holdout_inliers = support.size();
        if (!errors.empty())
            row.global_holdout_inlier_p95 = errors[(errors.size()-1)*95/100];
        row.pair_holdout_inliers=local_support.size();
        if (local.rotation)
            row.local_holdout_support=measure_support(local_support,p.validation.size(),frames[p.from],frames[p.to]);
        row.global_holdout_supported=measure_support(support,p.validation.size(),frames[p.from],frames[p.to]).accepted();
        if (row.global_holdout_supported)
            validation.join(p.from,p.to);
        out.pairs.push_back(row);
    }
    out.heldout_graph_connected = true;
    for (std::size_t i = 0; i < frames.size(); ++i)
        out.heldout_graph_connected &= validation.root(i)==validation.root(out.reference_sensor);
    return out;
}
} // namespace

detail::FisheyePairFit detail::fit_fisheye_pair_rotation(const FisheyePairIndices &pair,
        std::span<const SeriesFrame> frames, std::span<const SeriesFitMatch> observations,
        std::span<const FisheyeSensor> sensors) {
    return fit_pair(pair,frames,observations,sensors);
}

FisheyePairSupport detail::measure_fisheye_pair_support(std::span<const PointPair> inliers,
        std::size_t total,SeriesFrame source,SeriesFrame target) {
    return measure_support(inliers,total,source,target);
}

double detail::symmetric_fisheye_pair_error(const Homography &source_to_target,
        const Homography &target_to_source,PointPair pixels,
        const FisheyeSensor &source,const FisheyeSensor &target) {
    const auto claim=rays(pixels,source,target);
    return claim ? pixel_error(source_to_target,target_to_source,*claim,source,target) : no_error;
}

bool detail::fisheye_holdout_group(std::size_t group) {
    return held_out(group);
}

FisheyeRotationReview review_fisheye_rotations(std::span<const SeriesFrame> frames,
                                              std::span<const SeriesFitMatch> claims) {
    return review_fisheye_rotations(frames,claims,false);
}

FisheyeRotationReview review_fisheye_rotations(std::span<const SeriesFrame> frames,
                                              std::span<const SeriesFitMatch> claims,
                                              bool rectilinear,bool try_rotation_bundle) {
    auto result=fit_rotation_component(frames,claims,rectilinear,try_rotation_bundle);
    if (result.training_graph_connected)
        return result;

    // A view outside the reference component may have false matches into
    // several cameras. Those matches must not carry votes into lens selection
    // or join groups that govern the split of the final reference evidence.
    const auto missing=frames.size();
    std::vector<std::size_t> slots(frames.size(),missing),original;
    std::vector<SeriesFrame> reference;
    for (std::size_t i=0;i<frames.size();++i)
        if (result.optical_to_reference[i]) {
            slots[i]=reference.size();
            original.push_back(i);
            reference.push_back(frames[i]);
        }
    if (reference.size()<2)
        return result;

    std::vector<std::size_t> claim_ids;
    std::vector<SeriesFitMatch> restricted;
    for (std::size_t i=0;i<claims.size();++i) {
        auto match=claims[i];
        if (slots[match.source]==missing || slots[match.target]==missing)
            continue;
        match.source=slots[match.source];
        match.target=slots[match.target];
        restricted.push_back(match);
        claim_ids.push_back(i);
    }
    if (restricted.size()==claims.size())
        return result;
    // The reference set strictly decreases on each recursive refit.
    const auto refit=review_fisheye_rotations(reference,restricted,rectilinear,try_rotation_bundle);
    result.projection=refit.projection;
    result.focal_per_short_side=refit.focal_per_short_side;
    result.reference_sensor=original[refit.reference_sensor];
    result.reference_component_refit=true;
    result.bundle=refit.bundle;
    for (std::size_t i=0;i<original.size();++i)
        result.optical_to_reference[original[i]]=refit.optical_to_reference[i];
    for (auto &row:result.claims)
        row=FisheyeClaimEvidence{row.held_out};
    for (std::size_t i=0;i<claim_ids.size();++i)
        result.claims[claim_ids[i]]=refit.claims[i];
    std::map<std::pair<std::size_t,std::size_t>,const FisheyePairEvidence *> refit_pairs;
    for (const auto &row:refit.pairs)
        refit_pairs.emplace(std::pair{row.first,row.second},&row);
    for (auto &row:result.pairs) {
        const auto a=row.first,b=row.second;
        const auto found=refit_pairs.find({slots[a],slots[b]});
        if (found!=refit_pairs.end()) {
            row=*found->second;
            row.first=a;
            row.second=b;
        } else {
            const auto training=row.training,held_out=row.held_out;
            const auto train_support=row.training_support,test_support=row.local_holdout_support;
            row=FisheyePairEvidence{};
            row.first=a;
            row.second=b;
            row.training=training;
            row.held_out=held_out;
            row.training_support=train_support;
            row.local_holdout_support=test_support;
            row.support_before_reference_refit=true;
        }
    }
    return result;
}
} // namespace panorama
