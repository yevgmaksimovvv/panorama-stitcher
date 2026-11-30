#include "panorama/spherical_capacity.hpp"
#include "panorama/spherical_radial_colour.hpp"
#include "panorama/detail/dense_normal.hpp"
#include "panorama/radiometry.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace panorama {
namespace {
struct Row {
    std::size_t a,b,channel;
    double u,v,ra,rb,log_ratio;
};
struct Group {
    std::vector<Row> training,validation;
};
double percentile(std::vector<double> &v,std::size_t p) {
    const auto i = (v.size()-1)*p/100;
    std::nth_element(v.begin(),v.begin()+i,v.end());
    return v[i];
}
bool monotonic(double quadratic,double quartic,double edge) {
    return quadratic >= 0 && quadratic+2*quartic*edge >= -1e-12;
}
bool monotonic_solve(const std::vector<double> &normal,std::span<const double> rhs,double edge,
                     RadialProfilePolicy policy,std::vector<double> &x) {
    if (!detail::solve_positive_normal(normal,rhs,x))
        return false;
    const auto n = rhs.size(),radial = n-2;
    if (policy == RadialProfilePolicy::free_diagnostic || monotonic(x[radial],x[radial+1],edge))
        return true;

    // The two slope inequalities define a cone in the two radial terms.
    // Solve each active boundary and their vertex with exposure still free.
    // No coefficient is clipped after fitting.
    double best = std::numeric_limits<double>::infinity();
    const std::array<std::array<double,2>,3> directions{{{0,1},{-2*edge,1},{0,0}}};
    for (const auto t : directions) {
        const bool has_term = t[0] != 0 || t[1] != 0;
        const auto k = radial+has_term;
        std::vector<double> reduced(k*k),g(k),values;
        for (std::size_t i = 0; i < radial; ++i) {
            g[i] = rhs[i];
            for (std::size_t j = 0; j < radial; ++j)
                reduced[i*k+j] = normal[i*n+j];
        }
        if (has_term) {
            for (std::size_t u = 0; u < t.size(); ++u) {
                g[radial] += t[u]*rhs[radial+u];
                for (std::size_t i = 0; i < radial; ++i) {
                    reduced[i*k+radial] += t[u]*normal[i*n+radial+u];
                    reduced[radial*k+i] += t[u]*normal[(radial+u)*n+i];
                }
                for (std::size_t v = 0; v < t.size(); ++v)
                    reduced[radial*k+radial] += t[u]*t[v]*normal[(radial+u)*n+radial+v];
            }
        }
        if (!detail::solve_positive_normal(std::move(reduced),g,values))
            continue;
        const auto z = has_term ? values[radial] : 0.;
        values.resize(n);
        values[radial] = t[0]*z;
        values[radial+1] = t[1]*z;
        if (!monotonic(values[radial],values[radial+1],edge))
            continue;
        double cost = 0;
        for (std::size_t i = 0; i < n; ++i) {
            cost += values[i]*rhs[i];
            for (std::size_t j = 0; j < n; ++j)
                cost += .5*values[i]*normal[i*n+j]*values[j];
        }
        if (cost < best) {
            best = cost;
            x = std::move(values);
        }
    }
    return std::isfinite(best);
}
} // namespace
std::array<double,3> SphericalRadialColour::gain(std::size_t frame,double radius_squared) const {
    const auto radial = std::exp(radius_squared*(quadratic+quartic*radius_squared));
    auto result = centre_gains.at(frame);
    for (auto &c : result)
        c *= radial;
    return result;
}
SphericalRadialColour fit_spherical_radial_colour(std::size_t n,const SphericalSourceSampler &sample,
                                                 RadialProfilePolicy profile,double output_radius_squared,
                                                 std::span<const RadialNativeColour> original_training) {
    if (n < 2 || n > maximum_spherical_sources || !sample || output_radius_squared < 0 || !std::isfinite(output_radius_squared))
        throw std::invalid_argument("Invalid spherical radial-colour inputs");
    constexpr std::size_t width = 256;
    constexpr double quality_limit = .06;
    const radiometry::FitConfig policy;
    // RGB exactly at either code-value limit is excluded. A roundoff guard
    // gives the same decision under equivalent bilinear summation orders.
    const auto shadow = srgb_to_linear(8/255.)+1e-12,white = srgb_to_linear(247/255.)-1e-12;
    SphericalRadialColour result;
    result.centre_gains.resize(n,{1,1,1});
    result.largest_radius_squared = output_radius_squared;
    std::vector<Group> groups(3*n*n);
    for (std::size_t y = 0; y < width/2; ++y)
        for (std::size_t x = 0; x < width; ++x) {
            std::array<std::optional<SphericalSourceSample>,maximum_spherical_sources> colours;
            for (std::size_t f = 0; f < n; ++f) {
                const auto rgb = sample(f,y*width+x,width);
                if (rgb && rgb->optical_radius_squared >= 0 && std::isfinite(rgb->optical_radius_squared)) {
                    colours[f] = rgb;
                    result.largest_radius_squared = std::max(result.largest_radius_squared,rgb->optical_radius_squared);
                }
            }
            const auto validation = (x/4+y/4)%2 == 1;
            for (std::size_t a = 0; a < n; ++a)
                for (std::size_t b = a+1; b < n; ++b) {
                    if (!colours[a] || !colours[b])
                        continue;
                    for (std::size_t c = 0; c < 3; ++c) {
                        const auto u = colours[a]->linear_rgb[c],v = colours[b]->linear_rgb[c];
                        if (!(std::min(u,v) > shadow && std::max(u,v) < white))
                            continue;
                        const auto &sa = *colours[a],&sb = *colours[b];
                        auto &g = groups[3*(a*n+b)+c];
                        (validation ? g.validation : g.training).push_back(
                            {a,b,c,u,v,sa.optical_radius_squared,sb.optical_radius_squared,std::log(v/u)});
                    }
                }
        }
    const auto usable = [&](const Group &g) {
        return g.training.size() >= policy.minimum_training && g.validation.size() >= policy.minimum_validation;
    };
    std::vector<Group> native_groups(original_training.empty() ? 0 : groups.size());
    for (const auto &row : original_training) {
        if (row.first >= row.second || row.second >= n || row.first_radius_squared < 0 ||
            row.second_radius_squared < 0 || !std::isfinite(row.first_radius_squared) ||
            !std::isfinite(row.second_radius_squared))
            throw std::invalid_argument("Invalid original photometric training correspondence");
        result.largest_radius_squared = std::max({result.largest_radius_squared,row.first_radius_squared,row.second_radius_squared});
        for (std::size_t c = 0; c < 3; ++c) {
            const auto u = row.a[c],v = row.b[c];
            if (std::min(u,v) > shadow && std::max(u,v) < white)
                native_groups[3*(row.first*n+row.second)+c].training.push_back(
                    {row.first,row.second,c,u,v,row.first_radius_squared,row.second_radius_squared,std::log(v/u)});
        }
    }
    const auto &training_groups = original_training.empty() ? groups : native_groups;
    const auto trains = [&](const Group &g) {
        return original_training.empty() ? usable(g) : !g.training.empty();
    };
    const auto terms = 3*(n-1),dim = terms+2;
    std::vector<double> theta(dim);
    const auto each = [&](const Row &r,auto f) {
        if (r.a)
            f(3*(r.a-1)+r.channel,1.);
        if (r.b)
            f(3*(r.b-1)+r.channel,-1.);
        f(terms,r.ra-r.rb);
        f(terms+1,r.ra*r.ra-r.rb*r.rb);
    };
    const auto prediction = [&](const Row &r) {
        double value = 0;
        each(r,[&](std::size_t i,double c){value += c*theta[i];});
        return value;
    };
    std::vector<double> residuals;
    for (std::size_t iteration = 0; iteration < policy.iterations; ++iteration) {
        double cutoff = 1;
        if (iteration) {
            residuals.clear();
            for (const auto &group : training_groups)
                if (trains(group))
                    for (const auto &r : group.training)
                        residuals.push_back(std::abs(r.log_ratio-prediction(r)));
            if (residuals.empty())
                return result;
            cutoff = std::max(1e-6,1.345*1.4826*percentile(residuals,50));
        }
        std::vector<double> normal(dim*dim),rhs(dim),step;
        for (const auto &group : training_groups) {
            if (!trains(group))
                continue;
            for (const auto &r : group.training) {
                const auto error = std::abs(r.log_ratio-prediction(r));
                const auto weight = (iteration ? cutoff/std::max(cutoff,error) : 1.)/group.training.size();
                each(r,[&](std::size_t i,double c) {
                    rhs[i] -= weight*c*r.log_ratio;
                    each(r,[&](std::size_t j,double d){normal[i*dim+j] += weight*c*d;});
                });
            }
        }
        if (!monotonic_solve(normal,rhs,result.largest_radius_squared,profile,step))
            return result;
        theta = std::move(step);
    }
    for (std::size_t f = 1; f < n; ++f)
        for (std::size_t c = 0; c < 3; ++c)
            result.centre_gains[f][c] = std::exp(theta[3*(f-1)+c]);
    result.quadratic = theta[terms];
    result.quartic = theta[terms+1];
    result.candidate_available = true;
    result.monotonic = monotonic(result.quadratic,result.quartic,result.largest_radius_squared);
    bool bounded = true;
    for (std::size_t f = 0; f < n; ++f)
        for (const auto r : {0.,result.largest_radius_squared})
            for (const auto g : result.gain(f,r))
                bounded &= std::isfinite(g) && g >= 1/policy.maximum_gain && g <= policy.maximum_gain;
    bool nonregression = true;
    for (std::size_t a = 0; a < n; ++a)
        for (std::size_t b = a+1; b < n; ++b)
            for (std::size_t c = 0; c < 3; ++c) {
                const auto &g = groups[3*(a*n+b)+c];
                if (!usable(g))
                    continue;
                std::vector<double> unchanged,corrected;
                for (const auto &r : g.validation) {
                    unchanged.push_back(std::abs(r.u-r.v));
                    corrected.push_back(std::abs(r.u*result.gain(a,r.ra)[c]-r.v*result.gain(b,r.rb)[c]));
                }
                const auto a0 = percentile(unchanged,95),a1 = percentile(corrected,95);
                result.checks.push_back({a,b,c,g.training.size(),g.validation.size(),a0,a1});
                nonregression &= std::isfinite(a1) && a1 <= quality_limit && a1 <= a0;
            }
    result.heldout_supported = result.monotonic && bounded && nonregression && !result.checks.empty();
    return result;
}
} // namespace panorama
