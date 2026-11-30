#include "panorama/spherical_capacity.hpp"
#include "panorama/fisheye_refinement.hpp"
#include "panorama/detail/normal_rank.hpp"
#include "panorama/detail/jacobi9.hpp"
#include "panorama/native_image_geometry.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <set>
#include <stdexcept>

namespace panorama {
namespace {
constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr std::size_t maximum_parameters = 48;
constexpr double huber = SeriesRefinementConfig{}.huber_pixels;
using Error = std::array<double,4>;

Direction3d apply(const Homography &m,Direction3d p,bool inverse = false) {
    const std::array v{p.x,p.y,p.z};
    std::array<double,3> q{};
    for (std::size_t i = 0; i < q.size(); ++i)
        for (std::size_t j = 0; j < v.size(); ++j)
            q[i] += (inverse ? m[j*3+i] : m[i*3+j])*v[j];
    return {q[0],q[1],q[2]};
}
Point2d lift(Point2d p,SeriesFrame from,SeriesFrame to) {
    return {(p.x+.5)*to.width/from.width-.5,(p.y+.5)*to.height/from.height-.5};
}
struct Projector {
    std::vector<FisheyeSensor> sensors;
    std::span<const FisheyeImageGrid> images;
    std::span<const std::optional<Homography>> poses;

    Projector(std::span<const FisheyeImageGrid> grids,const FisheyeOriginalRig &rig)
        : images(grids),poses(rig.poses) {
        for (std::size_t i=0;i<grids.size();++i)
            sensors.push_back(rig.sensor(grids[i].working,i));
    }
    Projector(std::span<const FisheyeImageGrid> grids,const FisheyeOriginalRig &rig,
              const FisheyeRadialProfile &profile)
        : images(grids),poses(rig.poses) {
        auto proposal=rig;
        proposal.radial_profile=profile;
        for (std::size_t i=0;i<grids.size();++i)
            sensors.push_back(proposal.sensor(grids[i].working,i));
    }
    std::optional<Point2d> transfer(std::size_t a,std::size_t b,Point2d p,bool fit) const {
        if (!poses[a] || !poses[b] ||
            !inside_pixel_support(images[a].original.width,images[a].original.height,p.x,p.y,
                                  PixelSupport::sample_centres))
            return {};
        const auto v = sensors[a].direction(lift(p,images[a].original,images[a].working));
        if (!v)
            return {};
        const auto ray = apply(*poses[b],apply(*poses[a],*v),true);
        const auto q = fit ? sensors[b].model_coordinate(ray) : sensors[b].coordinate(ray);
        return q ? std::optional(lift(*q,images[b].working,images[b].original)) : std::nullopt;
    }
    std::optional<Error> error(const SeriesFitMatch &m,bool fit = false) const {
        const auto q = transfer(m.source,m.target,m.points.left,fit),p = transfer(m.target,m.source,m.points.right,fit);
        if (!q || !p)
            return {};
        return Error{q->x-m.points.right.x,q->y-m.points.right.y,p->x-m.points.left.x,p->y-m.points.left.y};
    }
};
using Residuals = std::vector<Error>;
std::optional<Residuals> residuals(std::span<const FisheyeImageGrid> grids,const FisheyeOriginalRig &rig,
                                   std::span<const SeriesFitMatch> matches,bool bearings) try {
    Residuals result;
    result.reserve(matches.size());
    const auto projection = Projector(grids,rig);
    for (const auto &m : matches) {
        if (bearings) {
            const auto &a=grids[m.source],&b=grids[m.target];
            const auto left=projection.sensors[m.source].direction(lift(m.points.left,a.original,a.working));
            const auto right=projection.sensors[m.target].direction(lift(m.points.right,b.original,b.working));
            if (!left || !right || !rig.poses[m.source] || !rig.poses[m.target])
                return {};
            const auto p=apply(*rig.poses[m.source],*left),q=apply(*rig.poses[m.target],*right);
            const auto scale=rig.focal*std::min(a.original.width,a.original.height);
            result.push_back(Error{scale*(p.x-q.x),scale*(p.y-q.y),scale*(p.z-q.z),0.});
            continue;
        }
        const auto r = projection.error(m,true);
        if (!r)
            return {};
        result.push_back(*r);
    }
    return result;
} catch (const std::invalid_argument &) {
    if (rig.radial_profile)
        return {};
    throw;
}
double magnitude(const Error &e) { return std::hypot(std::hypot(e[0],e[1]),std::hypot(e[2],e[3])); }
double loss(std::span<const Error> residual) {
    double result = 0;
    for (const auto &e : residual) {
        const auto d = magnitude(e);
        result += d <= huber ? .5*d*d : huber*(d-.5*huber);
    }
    return result;
}
void perturb(FisheyeOriginalRig &rig,std::span<const std::size_t> adjustable,
             std::size_t optics,std::size_t radial_parameters,std::size_t k,double amount) {
    if (rig.radial_profile && k < radial_parameters) {
        rig.radial_profile->coefficients[radial_parameters==2 ? 2*k : k] += amount;
    } else if (k == 0) {
        rig.focal *= std::exp(amount);
    } else if (k == 1) {
        rig.radial_bend += amount;
    } else if (k < radial_parameters) {
        rig.outer_radial_bend += amount;
    } else if (k < optics) {
        const auto index=k-radial_parameters;
        auto &centre=rig.view_centres ? (*rig.view_centres)[index/2] : rig.centre_shift_per_short_side;
        (index%2==0 ? centre.x : centre.y) += amount;
    } else {
        // Left-multiply one elementary rotation in the fixed world axes.
        const auto axis = (k-optics)%3,row1 = (axis+1)%3,row2 = (axis+2)%3;
        auto &m = *rig.poses[adjustable[(k-optics)/3]];
        const auto s = std::sin(amount),c = std::cos(amount);
        for (std::size_t j = 0; j < 3; ++j) {
            const auto a = m[row1*3+j],b = m[row2*3+j];
            m[row1*3+j] = c*a-s*b;
            m[row2*3+j] = s*a+c*b;
        }
    }
}
struct Normal {
    std::array<std::array<double,maximum_parameters>,maximum_parameters> m{};
    std::array<double,maximum_parameters> g{},scale{};
    std::size_t rank = 0;
};
Normal assemble_normal(std::span<const Residuals> derivative,std::span<const Error> base) {
    const auto n=derivative.size();
    Normal out;
    for (std::size_t row=0;row<base.size();++row) {
        const auto weight=huber/std::max(huber,magnitude(base[row]));
        for (std::size_t c=0;c<base[row].size();++c)
            for (std::size_t i=0;i<n;++i) {
                const auto ji=derivative[i][row][c];
                out.g[i]+=weight*ji*base[row][c];
                for (std::size_t j=0;j<=i;++j)
                    out.m[i][j]+=weight*ji*derivative[j][row][c];
            }
    }
    for (std::size_t i=0;i<n;++i)
        out.scale[i]=std::sqrt(std::max(1e-30,out.m[i][i]));
    std::vector<double> packed(n*n);
    for (std::size_t i=0;i<n;++i) {
        out.g[i]/=out.scale[i];
        for (std::size_t j=0;j<=i;++j) {
            out.m[i][j]=out.m[j][i]=out.m[i][j]/(out.scale[i]*out.scale[j]);
            packed[i*n+j]=packed[j*n+i]=out.m[i][j];
        }
    }
    out.rank=detail::normal_rank(std::move(packed),n).first;
    return out;
}
std::optional<Normal> normal_system(std::span<const FisheyeImageGrid> grids,const FisheyeOriginalRig &rig,
                                    std::span<const SeriesFitMatch> matches,std::span<const std::size_t> adjustable,
                                    std::span<const Error> base,std::size_t optics,std::size_t radial_parameters,bool bearings) {
    constexpr double delta = 1e-6;
    const auto n = optics+3*adjustable.size();
    std::vector<Residuals> derivative(n,Residuals(matches.size()));
    for (std::size_t i = 0; i < n; ++i) {
        auto left = rig,right = rig;
        perturb(left,adjustable,optics,radial_parameters,i,-delta);
        perturb(right,adjustable,optics,radial_parameters,i,delta);
        // Leave room for a central derivative at the chosen numerical bound.
        if (!valid_fisheye_radial_shape(left.radial_bend,left.outer_radial_bend) ||
            !valid_fisheye_radial_shape(right.radial_bend,right.outer_radial_bend))
            return {};
        const auto a = residuals(grids,left,matches,bearings),b = residuals(grids,right,matches,bearings);
        if (!a || !b)
            return {};
        for (std::size_t row = 0; row < matches.size(); ++row)
            for (std::size_t c = 0; c < base[row].size(); ++c)
                derivative[i][row][c] = ((*b)[row][c]-(*a)[row][c])/(2*delta);
    }
    return assemble_normal(derivative,base);
}
} // namespace

FisheyeSensor FisheyeOriginalRig::sensor(SeriesFrame frame,std::size_t index) const {
    const auto side = std::min(frame.width,frame.height);
    const auto centre=view_centres ? view_centres->at(index) : centre_shift_per_short_side;
    const Point2d shift{centre.x*side,centre.y*side};
    if (radial_profile) {
        auto profile=*radial_profile;
        for (auto &v:profile.coefficients)
            v*=side;
        return FisheyeSensor(frame,profile,shift);
    }
    return FisheyeSensor(frame,focal*side,lens,radial_bend,shift,outer_radial_bend);
}
FisheyeOriginalFit refine_fisheye_originals(std::span<const FisheyeImageGrid> images,
                                           const FisheyeOriginalRig &initial,
                                           std::span<const SeriesFitMatch> training,FisheyeCentrePolicy centre,
                                           FisheyeRadialPolicy radial) {
    if (images.size() != initial.poses.size() || images.size() < 2 || images.size() > maximum_spherical_sources ||
        training.size() > 4096)
        throw std::invalid_argument("Invalid original fisheye fitting context");
    const auto reference=std::ranges::find_if(initial.poses,[](const auto &p){return p.has_value();});
    if (reference==initial.poses.end())
        throw std::invalid_argument("Original fisheye fit has no located reference");
    for (const auto &m : training)
        if (m.source >= m.target || m.target >= images.size())
            throw std::invalid_argument("Original fisheye measurement uses an unknown sensor");
    FisheyeOriginalFit out;
    out.rig = initial;
    if (centre==FisheyeCentrePolicy::two_views) {
        if (images.size()!=2 || !initial.poses[0] || !initial.poses[1] ||
            initial.lens==FisheyeProjection::rectilinear || initial.radial_profile)
            throw std::invalid_argument("Separate optical centres require two located radial fisheye views");
        if (!out.rig.view_centres)
            out.rig.view_centres=std::array{initial.centre_shift_per_short_side,initial.centre_shift_per_short_side};
    } else if (centre==FisheyeCentrePolicy::shared && initial.view_centres) {
        throw std::invalid_argument("Shared centre refinement requires a shared seed");
    }
    std::vector<std::size_t> adjustable;
    for (std::size_t i=std::size_t(reference-initial.poses.begin())+1;i<initial.poses.size();++i)
        if (initial.poses[i])
            adjustable.push_back(i);
    const bool bearings=radial==FisheyeRadialPolicy::bearing_cubic;
    if (bearings && (!initial.radial_profile || initial.radial_profile->coefficients[1]!=0. ||
                     initial.radial_profile->coefficients[3]!=0.))
        throw std::invalid_argument("Bearing refit requires a bounded odd cubic seed");
    const std::size_t radial_parameters = bearings ? 2 : initial.radial_profile ? initial.radial_profile->coefficients.size() :
        radial == FisheyeRadialPolicy::quintic ? 3 : 2;
    const std::size_t centre_parameters=centre==FisheyeCentrePolicy::two_views ? 4
                                       : centre==FisheyeCentrePolicy::shared ? 2 : 0;
    const std::size_t optics=radial_parameters+centre_parameters;
    const auto n = out.parameters = optics+3*adjustable.size();
    if (training.size() < n) {
        out.status = "insufficient_original_measurements";
        return out;
    }
    auto before = residuals(images,initial,training,bearings);
    if (!before) {
        out.status = "original_seed_projection_unavailable";
        return out;
    }
    out.initial_loss = out.final_loss = loss(*before);
    double damping = 1e-3;
    for (int iter = 0; iter < 30; ++iter) {
        const auto normal = normal_system(images,out.rig,training,adjustable,*before,optics,radial_parameters,bearings);
        if (!normal || normal->rank < n) {
            out.rank = normal ? normal->rank : 0;
            break;
        }
        out.rank = n;
        bool adopted = false;
        for (int retry = 0; retry < 8; ++retry) {
            auto m = normal->m;
            for (std::size_t i = 0; i < n; ++i)
                m[i][i] += damping;
            const auto eig = detail::jacobi_symmetric(m,n);
            auto candidate = out.rig;
            std::array<double,maximum_parameters> step{};
            for (std::size_t j = 0; j < n; ++j) {
                double projection = 0;
                for (std::size_t i = 0; i < n; ++i)
                    projection += eig.vectors[i][j]*normal->g[i];
                for (std::size_t i = 0; i < n; ++i)
                    step[i] -= projection*eig.vectors[i][j]/(eig.values[j]*normal->scale[i]);
            }
            double largest = 0;
            for (std::size_t i = 0; i < n; ++i) {
                largest = std::max(largest,std::abs(step[i]));
                perturb(candidate,adjustable,optics,radial_parameters,i,step[i]);
            }
            const auto valid_centre=[](Point2d shift) {
                return std::max(std::abs(shift.x),std::abs(shift.y)) < maximum_fisheye_centre_shift-1e-6;
            };
            const bool centres_fit=candidate.view_centres
                ? std::ranges::all_of(*candidate.view_centres,valid_centre)
                : valid_centre(candidate.centre_shift_per_short_side);
            if (largest <= .1 && std::isfinite(candidate.focal) && candidate.focal >= minimum_fisheye_focal && candidate.focal <= maximum_fisheye_focal &&
                std::abs(candidate.radial_bend)+(5./3.)*std::abs(candidate.outer_radial_bend)
                    < maximum_fisheye_radial_bend-1e-6 && centres_fit) {
                auto after = residuals(images,candidate,training,bearings);
                const auto cost = after ? loss(*after) : infinity;
                if (cost < out.final_loss-1e-10*std::max(1.,out.final_loss)) {
                    out.rig = std::move(candidate);
                    out.final_loss = cost;
                    before = std::move(after);
                    ++out.steps;
                    damping = std::max(1e-8,damping*.3);
                    adopted = true;
                    break;
                }
            }
            damping *= 10;
        }
        if (!adopted)
            break;
    }
    if (out.rank < n) {
        out.rig = initial;
        out.final_loss = out.initial_loss;
        out.steps = 0;
        out.status = "unobservable_original_refit";
    } else {
        out.status = out.steps ? "original_training_loss_reduced" : "original_training_loss_unchanged";
    }
    return out;
}
double fisheye_original_error(std::span<const FisheyeImageGrid> images,
                              const FisheyeOriginalRig &rig,const SeriesFitMatch &anchor) {
    if (images.size() != rig.poses.size() || anchor.source >= anchor.target || anchor.target >= images.size())
        throw std::invalid_argument("Invalid original fisheye evidence context");
    const auto e = Projector(images,rig).error(anchor);
    return e ? std::max(std::hypot((*e)[0],(*e)[1]),std::hypot((*e)[2],(*e)[3])) : infinity;
}

FisheyeProfileFit refine_fisheye_profile(std::span<const FisheyeImageGrid> images,
                                        const FisheyeOriginalRig &rig,double limit,
                                        std::span<const SeriesFitMatch> training) {
    if (images.size()!=rig.poses.size() || images.size()<2 || images.size()>maximum_spherical_sources ||
        training.size()>4096 || !(limit>0 && limit<std::numbers::pi))
        throw std::invalid_argument("Invalid bounded fisheye profile fit");
    for (const auto &p:training)
        if (p.source>=p.target || p.target>=images.size() || !rig.poses[p.source] || !rig.poses[p.target])
            throw std::invalid_argument("Fisheye profile training requires located camera pairs");
    FisheyeProfileFit out;
    if (training.size()<GeometryConfig{}.minimum_inliers)
        return out;
    constexpr std::size_t n=4;
    FisheyeRadialProfile profile{limit,{}};
    const auto reference=std::ranges::find_if(rig.poses,[](const auto &p){return p.has_value();});
    const auto frame=images[reference-rig.poses.begin()].working;
    const auto seed=rig.sensor(frame);
    const double side=std::min(frame.width,frame.height);
    const double centre=seed.model_coordinate({0,0,1})->x;
    std::array<double,n> divided{};
    for (std::size_t i=0;i<n;++i) {
        const double u=(i+1)*.25;
        const auto p=seed.model_coordinate({std::sin(u*limit),0,std::cos(u*limit)});
        if (!p)
            return out;
        divided[i]=(p->x-centre)/(side*u);
    }
    for (std::size_t step=1;step<n;++step)
        for (std::size_t i=n;i-- > step;)
            divided[i]=(divided[i]-divided[i-1])/(.25*step);
    for (std::size_t i=n;i-- > 0;) {
        for (std::size_t j=n-1;j>0;--j)
            profile.coefficients[j]=profile.coefficients[j-1]-.25*(i+1)*profile.coefficients[j];
        profile.coefficients[0]=divided[i]-.25*(i+1)*profile.coefficients[0];
    }
    const auto evaluate=[&](const FisheyeRadialProfile &p)->std::optional<Residuals> {
        try {
            const Projector projection(images,rig,p);
            Residuals out;
            out.reserve(training.size());
            for (const auto &row:training) {
                const auto e=projection.error(row,true);
                if (!e)
                    return {};
                out.push_back(*e);
            }
            return out;
        } catch (const std::invalid_argument &) {
            return {};
        }
    };
    auto errors=evaluate(profile);
    if (!errors)
        return out;
    out.seed_profile=profile;
    out.initial_loss=out.final_loss=loss(*errors);
    std::size_t scale=1;
    for (std::size_t i=0;i<images.size();++i)
        if (rig.poses[i])
            scale=std::max(scale,std::min(images[i].original.width,images[i].original.height));
    const double delta=1./scale;
    constexpr SeriesRefinementConfig solver{};
    double damping=solver.initial_damping;
    for (std::size_t step=0;step<solver.maximum_iterations;++step) {
        std::array<Residuals,n> derivative;
        for (std::size_t j=0;j<n;++j) {
            auto a=profile,b=profile;
            a.coefficients[j]-=delta;
            b.coefficients[j]+=delta;
            const auto lo=evaluate(a),hi=evaluate(b);
            if (!lo || !hi)
                break;
            derivative[j]=*hi;
            for (std::size_t row=0;row<training.size();++row)
                for (std::size_t c=0;c<n;++c)
                    derivative[j][row][c]=(derivative[j][row][c]-(*lo)[row][c])/(2*delta);
        }
        if (derivative.back().empty())
            break;
        const auto system=assemble_normal(derivative,*errors);
        out.rank=system.rank;
        if (system.rank<n)
            break;
        std::array<std::array<double,n>,n> block{};
        for (std::size_t i=0;i<n;++i)
            std::copy_n(system.m[i].begin(),n,block[i].begin());
        const auto basis=detail::jacobi_symmetric(block);
        bool improved=false;
        for (std::size_t trial=0;trial<solver.maximum_damping_trials;++trial) {
            auto proposal=profile;
            for (std::size_t j=0;j<n;++j) {
                double projection=0;
                for (std::size_t i=0;i<n;++i)
                    projection+=basis.vectors[i][j]*system.g[i];
                for (std::size_t i=0;i<n;++i)
                    proposal.coefficients[i]-=projection*basis.vectors[i][j]/
                        ((basis.values[j]+damping)*system.scale[i]);
            }
            auto actual=evaluate(proposal);
            const auto cost=actual?loss(*actual):infinity;
            if (cost<out.final_loss-1e-10*std::max(1.,out.final_loss)) {
                errors=std::move(actual);
                profile=proposal;
                out.final_loss=cost;
                ++out.steps;
                damping=std::max(1e-8,damping*.3);
                improved=true;
                break;
            }
            damping*=10;
        }
        if (!improved)
            break;
    }
    if (out.rank==n && out.steps)
        out.profile=profile;
    return out;
}

double fisheye_original_error(std::span<const FisheyeImageGrid> images,
                              const FisheyeOriginalRig &rig,const FisheyeRadialProfile &profile,
                              const SeriesFitMatch &anchor) {
    if (images.size()!=rig.poses.size() || anchor.source>=anchor.target || anchor.target>=images.size())
        throw std::invalid_argument("Invalid bounded profile evidence context");
    const auto e=Projector(images,rig,profile).error(anchor);
    return e ? std::max(std::hypot((*e)[0],(*e)[1]),std::hypot((*e)[2],(*e)[3])) : infinity;
}

FisheyeConsistencyReview audit_fisheye_view_consistency(std::span<const FisheyeImageGrid> images,
                                                       const FisheyeOriginalRig &rig,
                                                       std::span<const SeriesFitMatch> training,
                                                       std::span<const SeriesFitMatch> heldout) {
    const auto n = images.size();
    if (n != rig.poses.size() || n < 2 || n > maximum_spherical_sources || training.size() > 4096 || heldout.size() > 4096)
        throw std::invalid_argument("Invalid original view-consistency context");
    const auto median = [](std::span<double> errors) {
        const auto middle = errors.begin()+(errors.size()-1)/2;
        std::nth_element(errors.begin(),middle,errors.end());
        return *middle;
    };
    FisheyeConsistencyReview out;
    out.views.resize(n);
    const Projector projector(images,rig);
    std::vector<bool> training_links(n*n);
    const auto rank = [&](std::span<const SeriesFitMatch> rows,bool validation) -> std::optional<std::size_t> {
        std::vector<std::vector<double>> edges(n*n),views(n);
        std::vector<std::size_t> counts(n);
        for (const auto &m : rows) {
            if (m.source >= m.target || m.target >= n || !rig.poses[m.source] || !rig.poses[m.target])
                throw std::invalid_argument("View-consistency observation has no located camera pair");
            const auto residual = projector.error(m);
            const auto value = residual ? std::max(std::hypot((*residual)[0],(*residual)[1]),
                                                   std::hypot((*residual)[2],(*residual)[3])) : infinity;
            edges[m.source*n+m.target].push_back(value);
        }
        for (std::size_t a = 0; a < n; ++a)
            for (std::size_t b = a+1; b < n; ++b) {
                const auto pair = a*n+b;
                auto &edge = edges[pair];
                if (!validation)
                    training_links[pair] = edge.size() >= GeometryConfig{}.minimum_inliers;
                // Validation evaluates the same peers established during
                // training. It fits no pair parameters of its own.
                if (!training_links[pair] || edge.size() < 2)
                    continue;
                const auto score = median(edge);
                views[a].push_back(score);
                views[b].push_back(score);
                counts[a] += edge.size();
                counts[b] += edge.size();
            }
        std::vector<std::pair<double,std::size_t>> scores;
        for (std::size_t f = 0; f < n; ++f) {
            auto &e = out.views[f];
            (validation ? e.heldout_links : e.training_links) = views[f].size();
            (validation ? e.heldout_observations : e.training_observations) = counts[f];
            if (views[f].size() < 2 || counts[f] < GeometryConfig{}.minimum_inliers)
                continue;
            const auto score = median(views[f]);
            if (!std::isfinite(score))
                continue;
            (validation ? e.heldout_median_px : e.training_median_px) = score;
            scores.emplace_back(score,f);
        }
        std::ranges::sort(scores,std::greater{});
        constexpr auto margin = NativeImageGeometryConfig{}.maximum_p95_drift;
        if (scores.size() < 4 || scores[0].first-scores[1].first < margin)
            return {};
        return scores.front().second;
    };
    out.training_outlier = rank(training,false);
    const auto validation = rank(heldout,true);
    if (out.training_outlier == validation)
        out.confirmed_outlier = validation;
    return out;
}
FisheyeCentreModelComparison compare_fisheye_centre_models(
        std::span<const FisheyePairEvidence> shared,
        std::span<const FisheyePairEvidence> individual) {
    const auto supported = [](std::span<const FisheyePairEvidence> pairs) {
        std::set<std::pair<std::size_t,std::size_t>> links;
        for (const auto &pair:pairs)
            if (pair.global_holdout_supported && pair.first != pair.second)
                links.emplace(std::min(pair.first,pair.second),std::max(pair.first,pair.second));
        return links;
    };
    const auto base = supported(shared);
    const auto candidate = supported(individual);
    FisheyeCentreModelComparison comparison;
    for (const auto &link:base)
        comparison.retained += candidate.contains(link);
    comparison.added = candidate.size()-comparison.retained;
    comparison.lost = base.size()-comparison.retained;
    return comparison;
}
} // namespace panorama
