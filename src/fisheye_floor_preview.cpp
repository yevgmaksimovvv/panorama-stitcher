#include "panorama/fisheye_floor_preview.hpp"
#include "panorama/image.hpp"
#include "panorama/native_blend.hpp"
#include "panorama/native_image_geometry.hpp"
#include "panorama/seam.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <optional>
#include <queue>
#include <stdexcept>
#include <tuple>

namespace panorama {
namespace {
using Colour = std::array<double,3>;
constexpr std::size_t maximum_cells = 256;
constexpr std::size_t maximum_guided_cells = 131072;
constexpr int guided_control_radius = 2;
constexpr std::size_t maximum_guided_controls = 12;
constexpr double guided_transition_cells = 2*(2*guided_control_radius+1);
constexpr double rgb_limit = NativeBlendConfig{}.maximum_colour_difference;

constexpr std::size_t reference_preview_width = 1024;

// Express the existing angular decay length in meridian steps without
// shrinking the filter below its original sampling support.
double guided_decay_steps(std::size_t width) {
    return guided_transition_cells * std::max(1.,double(width)/reference_preview_width);
}

double dot(Direction3d a,Direction3d b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
Direction3d cross(Direction3d a,Direction3d b) {
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
Direction3d unit(Direction3d r) {
    const auto l=std::hypot(r.x,r.y,r.z);
    if (!(l>0 && std::isfinite(l)))
        throw std::invalid_argument("Invalid floor preview direction");
    return {r.x/l,r.y/l,r.z/l};
}

struct Sphere {
    std::size_t w,h;
    std::span<const std::uint8_t> rgba;
    Direction3d x,y,down;

    int wrap(int col) const {
        const auto width=int(w);
        return ((col%width)+width)%width;
    }
    template<class F>
    void neighbours(std::size_t at,F visit) const {
        const auto col=at%w,row=at/w;
        const double step=std::numbers::pi/h;
        // Discrete spherical Dirichlet energy. Neighbours in the same
        // row are closer in angle as the latitude approaches a pole.
        const double horizontal=1/std::sin(step*(row+.5));
        visit(row*w+(col+w-1)%w,horizontal);
        visit(row*w+(col+1)%w,horizontal);
        if (row)
            visit(at-w,std::sin(step*row));
        if (row+1<h)
            visit(at+w,std::sin(step*(row+1)));
    }
    bool in_floor(std::size_t at) const {
        const auto r=equirectangular_direction({double(at%w),double(at/w)},w,h);
        return std::max(std::abs(dot(x,r)),std::abs(dot(y,r)))<=dot(down,r);
    }
    std::uint8_t alpha(std::size_t at) const { return rgba[4*at+3]; }
    Colour rgb(std::size_t at) const {
        return {srgb_to_linear(rgba[4*at]/255.),srgb_to_linear(rgba[4*at+1]/255.),
                srgb_to_linear(rgba[4*at+2]/255.)};
    }
};

// Solve a bounded graph Laplacian with known neighbours as Dirichlet
// data. The sorted mask is the entire unknown set for this solve.
std::optional<std::vector<Colour>> harmonic(const Sphere &sphere,std::span<const std::size_t> mask) {
    const auto count=mask.size();
    std::vector<double> matrix(count*count);
    std::vector<Colour> rhs(count);
    for (std::size_t i=0;i<count;++i) {
        bool supported=true;
        sphere.neighbours(mask[i],[&](std::size_t q,double weight) {
            matrix[i*count+i]+=weight;
            const auto j=std::ranges::lower_bound(mask,q);
            if (j!=mask.end() && *j==q) {
                matrix[i*count+(j-mask.begin())]-=weight;
            } else if (sphere.alpha(q)==255) {
                const auto rgb=sphere.rgb(q);
                for (std::size_t c=0;c<3;++c)
                    rhs[i][c]+=weight*rgb[c];
            } else {
                supported=false;
            }
        });
        if (!supported)
            return {};
    }
    // In-place Cholesky, followed by three shared triangular solves.
    for (std::size_t i=0;i<count;++i)
        for (std::size_t j=0;j<=i;++j) {
            auto &v=matrix[i*count+j];
            for (std::size_t k=0;k<j;++k)
                v-=matrix[i*count+k]*matrix[j*count+k];
            if (i==j) {
                if (!(v>0 && std::isfinite(v)))
                    return {};
                v=std::sqrt(v);
            } else {
                v/=matrix[j*count+j];
            }
        }
    for (std::size_t i=0;i<count;++i)
        for (std::size_t c=0;c<3;++c) {
            for (std::size_t j=0;j<i;++j)
                rhs[i][c]-=matrix[i*count+j]*rhs[j][c];
            rhs[i][c]/=matrix[i*count+i];
        }
    for (std::size_t i=count;i-->0;)
        for (std::size_t c=0;c<3;++c) {
            for (std::size_t j=i+1;j<count;++j)
                rhs[i][c]-=matrix[j*count+i]*rhs[j][c];
            rhs[i][c]/=matrix[i*count+i];
        }
    return rhs;
}

struct Controls {
    std::size_t tested=0;
    double error=0;
};
Controls check_translations(const Sphere &sphere,std::span<const std::size_t> mask) {
    const auto anchor=int(mask.front()%sphere.w);
    int left=0,right=0,top=int(sphere.h),bottom=0;
    for (const auto p:mask) {
        const auto dx=sphere.wrap(int(p%sphere.w)-anchor+int(sphere.w)/2)-int(sphere.w)/2;
        left=std::min(left,dx);
        right=std::max(right,dx);
        top=std::min(top,int(p/sphere.w));
        bottom=std::max(bottom,int(p/sphere.w));
    }
    const int sx=right-left+3,sy=bottom-top+3;
    std::vector<std::size_t> sample;
    sample.reserve(mask.size());
    std::vector<std::size_t> reserved;
    Controls controls;
    for (int ring:{1,2})
        for (int dy:{-ring,0,ring})
            for (int dx:{-ring,0,ring}) {
                if ((!dx && !dy) || top+dy*sy<0 || bottom+dy*sy>=int(sphere.h))
                    continue;
                sample.clear();
                for (const auto p:mask) {
                    const auto col=sphere.wrap(int(p%sphere.w)+dx*sx);
                    const auto row=int(p/sphere.w)+dy*sy;
                    const auto q=std::size_t(row)*sphere.w+col;
                    if (sphere.alpha(q)!=255 || !sphere.in_floor(q) ||
                        std::ranges::binary_search(reserved,q))
                        break;
                    sample.push_back(q);
                }
                if (sample.size()!=mask.size())
                    continue;
                std::ranges::sort(sample);
                const auto model=harmonic(sphere,sample);
                if (!model)
                    continue;
                reserved.insert(reserved.end(),sample.begin(),sample.end());
                std::ranges::sort(reserved);
                ++controls.tested;
                for (std::size_t i=0;i<sample.size();++i) {
                    const auto actual=sphere.rgb(sample[i]);
                    for (std::size_t c=0;c<3;++c)
                        controls.error=std::max(controls.error,std::abs(actual[c]-(*model)[i][c]));
                }
            }
    return controls;
}
// Solve for a smooth RGB correction to the donor, with observed boundary
// differences as Dirichlet data. The donor then supplies the interior gradients.
struct GuidedSolution {
    std::vector<Colour> colours;
    double seam_excess=0;
};
std::vector<double> horizontal_angular_steps(const Sphere &sphere) {
    const auto step=std::numbers::pi/sphere.h;
    const auto half_longitude=std::sin(std::numbers::pi/sphere.w);
    std::vector<double> horizontal(sphere.h);
    for (std::size_t row=0;row<sphere.h;++row)
        horizontal[row]=2*std::asin(std::sin(step*(row+.5))*half_longitude)/step;
    return horizontal;
}
enum class GradientGuidance { donor, tapered, supported, crossing, crossing_only };
using EdgeSupport=std::array<double,2>;

EdgeSupport boundary_edge_support(const Sphere &observed,const Sphere &donor,
                                  std::span<const std::size_t> mask,std::size_t boundary) {
    const auto measured=[&](std::size_t p) {
        return observed.alpha(p)==255 && donor.alpha(p)==255 && !std::ranges::binary_search(mask,p);
    };
    std::array<double,2> correlation{},energy{};
    std::array<std::size_t,2> counts{};
    const auto bx=int(boundary%observed.w),by=int(boundary/observed.w);
    for (int y=std::max(0,by-guided_control_radius);y<=std::min(by+guided_control_radius,int(observed.h)-1);++y)
        for (int x=bx-guided_control_radius;x<=bx+guided_control_radius;++x) {
            const auto p=std::size_t(y)*observed.w+observed.wrap(x);
            if (!measured(p))
                continue;
            const auto a=observed.rgb(p),b=donor.rgb(p);
            const auto accumulate=[&](std::size_t q,std::size_t axis) {
                if (!measured(q))
                    return;
                const auto c=observed.rgb(q),d=donor.rgb(q);
                for (std::size_t i=0;i<a.size();++i) {
                    const auto fixed=a[i]-c[i],guide=b[i]-d[i];
                    correlation[axis]+=fixed*guide;
                    energy[axis]+=fixed*fixed+guide*guide;
                    ++counts[axis];
                }
            };
            accumulate(std::size_t(y)*observed.w+observed.wrap(x+1),0);
            if (y+1<int(observed.h))
                accumulate(p+observed.w,1);
        }
    EdgeSupport result{};
    constexpr auto noise=NativeImageGeometryConfig{}.minimum_stddev;
    for (std::size_t axis=0;axis<result.size();++axis)
        if (counts[axis]>=3*Colour{}.size()) {
            const auto agreement=std::clamp(2*correlation[axis]/(energy[axis]+2*counts[axis]*noise*noise),0.,1.);
            result[axis]=agreement*agreement;
        }
    return result;
}

std::vector<double> distance_to_guided_boundary(const Sphere &sphere,std::span<const std::size_t> mask,
                                                const Sphere &donor,std::span<EdgeSupport> support) {
    const auto horizontal=horizontal_angular_steps(sphere);
    const auto angular_step=[&](std::size_t p,std::size_t q) {
        const auto row=p/sphere.w;
        return row==q/sphere.w ? horizontal[row] : 1.;
    };
    const auto transition=guided_decay_steps(sphere.w);
    std::vector<double> distance(mask.size(),transition);
    using Entry=std::pair<double,std::size_t>;
    std::priority_queue<Entry,std::vector<Entry>,std::greater<Entry>> pending;
    for (std::size_t i=0;i<mask.size();++i) {
        const auto p=mask[i];
        sphere.neighbours(p,[&](auto q,double) {
            if (!std::ranges::binary_search(mask,q))
                distance[i]=std::min(distance[i],.5*angular_step(p,q));
        });
        if (distance[i]<transition) {
            if (!support.empty())
                support[i]=boundary_edge_support(sphere,donor,mask,p);
            pending.emplace(distance[i],i);
        }
    }
    while (!pending.empty()) {
        const auto [previous,i]=pending.top();
        pending.pop();
        if (previous!=distance[i])
            continue;
        const auto p=mask[i];
        sphere.neighbours(p,[&](auto q,double) {
            const auto j=std::ranges::lower_bound(mask,q);
            if (j==mask.end() || *j!=q)
                return;
            const auto index=std::size_t(j-mask.begin());
            const auto next=previous+angular_step(p,q);
            if (next<distance[index]) {
                distance[index]=next;
                if (!support.empty())
                    support[index]=support[i];
                pending.emplace(next,index);
            }
        });
    }
    return distance;
}
std::optional<GuidedSolution> guided(const Sphere &observed,const Sphere &donor,
                                     std::span<const std::size_t> mask,
                                     GradientGuidance guidance=GradientGuidance::donor,
                                     std::span<const Colour> brightness_floor={}) {
    struct Row {
        std::array<int,4> neighbours{-1,-1,-1,-1};
        std::array<double,4> weights{};
        Colour rhs{};
        double diagonal=0;
    };
    std::vector<Row> rows(mask.size());
    const auto transition=guided_decay_steps(observed.w);
    const bool boundary_only=guidance==GradientGuidance::crossing_only;
    const bool restore_crossing=boundary_only || guidance==GradientGuidance::crossing;
    const bool use_support=restore_crossing || guidance==GradientGuidance::supported;
    std::vector<EdgeSupport> support(use_support ? mask.size() : 0);
    const auto distance=guidance==GradientGuidance::donor ? std::vector<double>{}
                                                        : distance_to_guided_boundary(observed,mask,donor,support);
    std::size_t boundary_edges=0;
    for (std::size_t i=0;i<mask.size();++i) {
        const auto p=mask[i];
        if (donor.alpha(p)!=255)
            return {};
        auto &row=rows[i];
        bool valid=true;
        std::size_t k=0;
        observed.neighbours(p,[&](std::size_t q,double weight) {
            row.diagonal+=weight;
            const auto j=std::ranges::lower_bound(mask,q);
            const bool inside=j!=mask.end() && *j==q;
            if (!distance.empty() && (!inside || !boundary_only) && donor.alpha(q)==255) {
                // Suppress donor gradients at the edge, then recover them over one transition length.
                const auto phase=.5*(distance[i]+(inside ? distance[j-mask.begin()] : 0.))
                                 /transition;
                auto removed=1-phase*phase*(3-2*phase);
                if (use_support && (inside || restore_crossing)) {
                    const auto axis=p/observed.w==q/observed.w ? 0 : 1;
                    const auto agreement=inside ? .5*(support[i][axis]+support[j-mask.begin()][axis])
                                                : support[i][axis];
                    removed*=1-agreement;
                }
                const auto first=donor.rgb(p),second=donor.rgb(q);
                for (std::size_t c=0;c<first.size();++c)
                    row.rhs[c]-=weight*removed*(first[c]-second[c]);
            }
            if (inside) {
                row.neighbours[k]=int(j-mask.begin());
                row.weights[k++]=weight;
            } else if (observed.alpha(q)==255 && donor.alpha(q)==255) {
                ++boundary_edges;
                const auto fixed=observed.rgb(q),reference=donor.rgb(q);
                for (std::size_t channel=0;channel<3;++channel)
                    row.rhs[channel]+=weight*(fixed[channel]-reference[channel]);
            } else {
                valid=false;
            }
        });
        if (!valid)
            return {};
        // The screened term uses spherical cell area. It lets the boundary
        // correction decay into the donor instead of tinting the whole hole.
        const auto colatitude=std::numbers::pi*(p/observed.w+.5)/observed.h;
        row.diagonal+=std::sin(colatitude)/(transition*transition);
    }
    if (!boundary_edges)
        return {};
    GuidedSolution out;
    out.colours.reserve(mask.size());
    for (const auto p:mask)
        out.colours.push_back(donor.rgb(p));
    std::vector<double> direction(mask.size()),residual(mask.size()),product(mask.size());
    const auto apply=[&](std::size_t i,std::span<const double> v) {
        const auto &row=rows[i];
        double value=row.diagonal*v[i];
        for (std::size_t n=0;n<row.neighbours.size() && row.neighbours[n]>=0;++n)
            value-=row.weights[n]*v[std::size_t(row.neighbours[n])];
        return value;
    };
    for (std::size_t channel=0;channel<3;++channel) {
        double energy=0;
        for (std::size_t i=0;i<rows.size();++i) {
            residual[i]=rows[i].rhs[channel];
            direction[i]=residual[i]/rows[i].diagonal;
            energy+=residual[i]*direction[i];
        }
        const double wanted=std::max(1e-22,energy*1e-16);
        for (int iteration=0;energy>wanted && iteration<4096;++iteration) {
            double curvature=0;
            for (std::size_t i=0;i<rows.size();++i) {
                product[i]=apply(i,direction);
                curvature+=direction[i]*product[i];
            }
            if (!(curvature>0 && std::isfinite(curvature)))
                return {};
            const auto step=energy/curvature;
            double next=0;
            for (std::size_t i=0;i<rows.size();++i) {
                out.colours[i][channel]+=step*direction[i];
                residual[i]-=step*product[i];
                next+=residual[i]*residual[i]/rows[i].diagonal;
            }
            if (!std::isfinite(next))
                return {};
            for (std::size_t i=0;i<rows.size();++i)
                direction[i]=residual[i]/rows[i].diagonal+(next/energy)*direction[i];
            energy=next;
        }
        if (energy>wanted)
            return {};
    }
    for (std::size_t i=0;i<out.colours.size();++i) {
        auto &colour=out.colours[i];
        for (std::size_t c=0;c<colour.size();++c) {
            // The optical-rim preview already replaced underlit samples.
            // A gradient adjustment must preserve that brightness recovery.
            const auto minimum=brightness_floor.empty() ? 0. : brightness_floor[i][c];
            colour[c]=std::clamp(colour[c],minimum,1.);
        }
    }
    for (std::size_t i=0;i<mask.size();++i) {
        const auto p=mask[i];
        const auto reference=donor.rgb(p);
        observed.neighbours(p,[&](std::size_t q,double) {
            if (std::ranges::binary_search(mask,q))
                return;
            const auto fixed=observed.rgb(q),near=donor.rgb(q);
            for (std::size_t channel=0;channel<3;++channel)
                out.seam_excess=std::max(out.seam_excess,
                    std::abs(out.colours[i][channel]-fixed[channel])-std::abs(reference[channel]-near[channel]));
        });
    }
    return out;
}

struct GuidedControls {
    std::size_t tested=0,passed=0;
    double max_error=0;
    std::array<std::size_t,maximum_guided_controls> centres{};
    double squared_gradient_error=0,squared_crossing_error=0;
    std::size_t gradients=0,crossings=0;
};
GuidedControls check_guided_windows(const Sphere &observed,const Sphere &donor,
                                   std::span<const std::size_t> mask,
                                   GradientGuidance guidance=GradientGuidance::donor) {
    std::vector<std::size_t> boundary;
    for (const auto p:mask)
        observed.neighbours(p,[&](std::size_t q,double) {
            if (observed.alpha(q)==255)
                boundary.push_back(q);
        });
    std::ranges::sort(boundary);
    boundary.erase(std::unique(boundary.begin(),boundary.end()),boundary.end());
    if (boundary.empty())
        return {};
    // Take nonoverlapping controls around the actual gap. Their withheld
    // pixels are separated from the observed outline used by the fill.
    constexpr int radius=guided_control_radius;
    const std::array offsets{5,8,12};
    std::vector<std::size_t> reserved;
    GuidedControls result;
    for (std::size_t slot=0;slot<maximum_guided_controls;++slot) {
        bool done=false;
        const auto begin=slot*boundary.size()/maximum_guided_controls;
        const auto end=(slot+1)*boundary.size()/maximum_guided_controls;
        for (std::size_t i=begin;i<end && !done;++i)
            for (const auto offset:offsets) {
                for (const auto [dx,dy]:{std::pair{offset,0},std::pair{-offset,0},
                                        std::pair{0,offset},std::pair{0,-offset}}) {
                    const int x=int(boundary[i]%observed.w)+dx,y=int(boundary[i]/observed.w)+dy;
                    if (y<radius+1 || y+radius+1>=int(observed.h))
                        continue;
                    std::vector<std::size_t> control;
                    bool valid=true;
                    for (int j=-radius;j<=radius && valid;++j)
                        for (int k=-radius;k<=radius;++k) {
                            const auto p=std::size_t(y+j)*observed.w+observed.wrap(x+k);
                            if (observed.alpha(p)!=255 || donor.alpha(p)!=255 ||
                                !observed.in_floor(p) || std::ranges::binary_search(boundary,p) ||
                                std::ranges::binary_search(reserved,p)) {
                                valid=false;
                                break;
                            }
                            control.push_back(p);
                        }
                    if (!valid)
                        continue;
                    std::ranges::sort(control);
                    std::optional<GuidedSolution> baseline;
                    if (guidance==GradientGuidance::crossing_only) {
                        baseline=guided(observed,donor,control);
                        if (!baseline)
                            continue;
                    }
                    const auto brightness_floor=baseline ? std::span<const Colour>(baseline->colours)
                                                          : std::span<const Colour>{};
                    const auto solution=guided(observed,donor,control,guidance,brightness_floor);
                    if (!solution)
                        continue;
                    double error=0;
                    for (std::size_t j=0;j<control.size();++j) {
                        const auto truth=observed.rgb(control[j]);
                        for (std::size_t channel=0;channel<3;++channel)
                            error=std::max(error,std::abs(truth[channel]-solution->colours[j][channel]));
                        observed.neighbours(control[j],[&](auto q,double) {
                            const auto adjacent=std::ranges::lower_bound(control,q);
                            const bool inside=adjacent!=control.end() && *adjacent==q;
                            if (inside && q<=control[j])
                                return;
                            const auto fixed=observed.rgb(q);
                            const auto corrected=inside ? solution->colours[adjacent-control.begin()] : fixed;
                            auto &error_sum=inside ? result.squared_gradient_error : result.squared_crossing_error;
                            auto &count=inside ? result.gradients : result.crossings;
                            for (std::size_t c=0;c<truth.size();++c) {
                                const auto delta=corrected[c]-solution->colours[j][c]-(fixed[c]-truth[c]);
                                error_sum+=delta*delta;
                                ++count;
                            }
                        });
                    }
                    result.centres[result.tested++]=std::size_t(y)*observed.w+observed.wrap(x);
                    result.passed+=error<=rgb_limit;
                    result.max_error=std::max(result.max_error,error);
                    reserved.insert(reserved.end(),control.begin(),control.end());
                    std::ranges::sort(reserved);
                    done=true;
                    break;
                }
                if (done)
                    break;
            }
    }
    return result;
}

// Move the visual seam within the bounded search band. The original
// wins whenever the cut has no witnessed overlap or would darken recorded RGB.
std::optional<std::vector<std::size_t>> move_guided_boundary(
        const Sphere &observed,const Sphere &donor,std::span<const std::size_t> hole,
        std::span<const std::uint8_t> reserved,bool allow_unverified_overlap,
        std::span<const std::uint8_t> permitted) {
    constexpr int search_radius=2*int(guided_transition_cells);
    std::vector<int> index(observed.w*observed.h,-1);
    std::vector<std::size_t> region(hole.begin(),hole.end());
    for (std::size_t i=0;i<hole.size();++i) {
        if (reserved[hole[i]])
            return {};
        index[hole[i]]=int(i);
    }
    // Keep the same angular search width at every latitude. One longitude
    // step can be much shorter than one meridian step near a pole.
    const auto horizontal=horizontal_angular_steps(observed);
    std::vector<double> distances(index.size(),std::numeric_limits<double>::infinity());
    using QueueEntry=std::pair<double,std::size_t>;
    std::priority_queue<QueueEntry,std::vector<QueueEntry>,std::greater<QueueEntry>> queue;
    const auto follow=[&](std::size_t p,double distance) {
        const auto row=p/observed.w;
        observed.neighbours(p,[&](std::size_t q,double) {
            if (index[q]>=0 || reserved[q] || observed.alpha(q)!=255 || donor.alpha(q)!=255 ||
                (!permitted.empty() && !permitted[q]))
                return;
            const auto next=distance+(q/observed.w==row ? horizontal[row] : 1.);
            if (next>search_radius || next>=distances[q] || !observed.in_floor(q))
                return;
            distances[q]=next;
            queue.emplace(next,q);
        });
    };
    for (const auto p:hole)
        follow(p,0.);
    while (!queue.empty() && region.size()<maximum_guided_cells) {
        const auto [distance,p]=queue.top();
        queue.pop();
        if (distance!=distances[p] || index[p]>=0)
            continue;
        index[p]=int(region.size());
        region.push_back(p);
        follow(p,distance);
    }
    if (region.size()==hole.size())
        return {};
    const auto difference=[&](std::size_t p) {
        auto colour=donor.rgb(p);
        const auto fixed=observed.rgb(p);
        for(std::size_t c=0;c<colour.size();++c)
            colour[c]-=fixed[c];
        return colour;
    };
    const auto eligible=[&](std::size_t p) {
        if (observed.alpha(p)!=255 || donor.alpha(p)!=255)
            return false;
        const auto delta=difference(p);
        return *std::ranges::min_element(delta)>=-rgb_limit;
    };
    const auto transition=[&](std::size_t p) {
        if (observed.alpha(p)!=255 || donor.alpha(p)!=255)
            return std::optional<double>{};
        double gap=0;
        for (const auto d:difference(p))
            gap=std::max(gap,std::abs(d));
        return gap<=rgb_limit || allow_unverified_overlap ? std::optional(gap) : std::nullopt;
    };
    std::vector<double> keep(region.size()),replace(region.size());
    std::vector<std::uint8_t> allowed(region.size(),1);
    std::vector<DirectedSeamEdge> edges;
    edges.reserve(2*region.size());
    bool has_dark_fringe=false;
    for (std::size_t i=0;i<region.size();++i) {
        const auto p=region[i];
        if (i<hole.size()) {
            if (donor.alpha(p)!=255)
                return {};
            allowed[i]=2;
        } else if (eligible(p)) {
            allowed[i]=3;
            replace[i]=allow_unverified_overlap ? rgb_limit : 1.;
            const auto delta=difference(p);
            const auto dark=*std::ranges::max_element(delta);
            if (dark>rgb_limit) {
                has_dark_fringe=true;
                if (allow_unverified_overlap)
                    keep[i]=dark;
            }
        }
    }
    if (!has_dark_fringe)
        return {};
    for (std::size_t i=0;i<region.size();++i) {
        const auto p=region[i];
        observed.neighbours(p,[&](std::size_t q,double) {
            const auto adjacent=index[q];
            const auto after=transition(q);
            if (adjacent<0) {
                if (!after)
                    allowed[i]&=1;
                else
                    replace[i]+=*after;
            } else if (i<std::size_t(adjacent)) {
                const auto before=transition(p);
                edges.push_back({i,std::size_t(adjacent),before.value_or(0.),after.value_or(0.),
                                 before.has_value(),after.has_value()});
            }
        });
        if (!allowed[i])
            return {};
    }
    const std::vector<std::uint32_t> groups(region.size());
    const auto selected=grouped_directed_binary_cut(keep,replace,edges,groups,allowed);
    if (!selected.constraints_satisfied)
        return {};
    // Keep only selected pixels connected to the missing component. A dark
    // object elsewhere in the search band cannot enter the preview.
    std::vector<std::size_t> expanded(hole.begin(),hole.end());
    std::vector<bool> connected(region.size());
    std::fill_n(connected.begin(),hole.size(),true);
    bool replaced_dark=false;
    for (std::size_t i=0;i<expanded.size();++i)
        observed.neighbours(expanded[i],[&](auto q,double) {
            const auto j=index[q];
            if (j<0 || selected.labels[std::size_t(j)]!=2 || connected[std::size_t(j)])
                return;
            connected[std::size_t(j)]=true;
            expanded.push_back(q);
            const auto delta=difference(q);
            replaced_dark|=*std::ranges::max_element(delta)>rgb_limit;
        });
    if (!replaced_dark)
        return {};
    std::ranges::sort(expanded);
    return expanded;
}

constexpr NativeImageGeometryConfig registration_config;
constexpr int registration_radius=3;
constexpr int registration_side=2*registration_radius+1;
constexpr int registration_search=2;

std::optional<Point2d> tangent_coordinate(const Sphere &sphere,Direction3d ray) {
    const auto z=dot(sphere.down,ray);
    if (!(z>0))
        return {};
    const auto scale=sphere.h/(std::numbers::pi*z);
    return Point2d{scale*dot(sphere.x,ray),scale*dot(sphere.y,ray)};
}
std::optional<Colour> tangent_colour(const Sphere &sphere,Point2d point,std::span<const std::uint8_t> excluded={}) {
    const auto step=std::numbers::pi/sphere.h;
    const auto u=point.x*step,v=point.y*step;
    const Direction3d ray{sphere.down.x+u*sphere.x.x+v*sphere.y.x,
                          sphere.down.y+u*sphere.x.y+v*sphere.y.y,
                          sphere.down.z+u*sphere.x.z+v*sphere.y.z};
    const auto q=equirectangular_coordinate(ray,sphere.w,sphere.h);
    const int left=int(std::floor(q.x)),top=int(std::floor(q.y));
    const auto dx=q.x-left,dy=q.y-top;
    Colour out{};
    for (int y=0;y<=1;++y)
        for (int x=0;x<=1;++x) {
            const auto weight=(x ? dx:1-dx)*(y ? dy:1-dy);
            if (weight==0)
                continue;
            if (top+y<0 || top+y>=int(sphere.h))
                return {};
            const auto p=std::size_t(top+y)*sphere.w+sphere.wrap(left+x);
            if (sphere.alpha(p)!=255 || (!excluded.empty() && excluded[p]))
                return {};
            const auto rgb=sphere.rgb(p);
            for (std::size_t c=0;c<rgb.size();++c)
                out[c]+=weight*rgb[c];
        }
    return out;
}

Point2d registration_shift(const FloorGuideRegistration &model,Point2d p) {
    if (model.axis==FloorGuideAxis::none)
        return model.shift;
    const double coordinate=model.axis==FloorGuideAxis::x ? p.x : p.y;
    const auto fraction=std::clamp((coordinate-model.axis_begin)/(model.axis_end-model.axis_begin),0.,1.)-.5;
    return {model.shift.x+fraction*model.span_delta.x,model.shift.y+fraction*model.span_delta.y};
}

using RegistrationPatch=std::array<double,registration_side*registration_side>;
std::optional<RegistrationPatch> registration_patch(const Sphere &sphere,Point2d centre,
                                                     std::span<const std::uint8_t> excluded={},
                                                     const FloorGuideRegistration *model=nullptr) {
    RegistrationPatch out;
    std::size_t i=0;
    double sum=0;
    for (int y=-registration_radius;y<=registration_radius;++y)
        for (int x=-registration_radius;x<=registration_radius;++x) {
            const Point2d p{centre.x+x,centre.y+y};
            const auto shift=model ? registration_shift(*model,p) : Point2d{};
            const auto rgb=tangent_colour(sphere,{p.x+shift.x,p.y+shift.y},excluded);
            if (!rgb)
                return {};
            const auto light=.2126*(*rgb)[0]+.7152*(*rgb)[1]+.0722*(*rgb)[2];
            out[i++]=light;
            sum+=light;
        }
    double xx=0,xy=0,yy=0;
    for (int y=1;y+1<registration_side;++y)
        for (int x=1;x+1<registration_side;++x) {
            const auto p=y*registration_side+x;
            const double u=out[p+1]-out[p-1],v=out[p+registration_side]-out[p-registration_side];
            xx+=u*u;
            xy+=u*v;
            yy+=v*v;
        }
    if (xx+yy<=0 || .5*(xx+yy-std::hypot(xx-yy,2*xy))<
                        registration_config.minimum_corner_fraction*(xx+yy))
        return {};
    double norm=0;
    for (auto &value:out) {
        value-=sum/out.size();
        norm+=value*value;
    }
    if (norm<out.size()*registration_config.minimum_stddev*registration_config.minimum_stddev)
        return {};
    for (auto &value:out)
        value/=std::sqrt(norm);
    return out;
}


FloorGuideRegistration register_guide(const Sphere &observed,const Sphere &donor,
                                     std::span<const std::size_t> region) {
    struct Window { Point2d centre; RegistrationPatch patch; double baseline; };
    FloorGuideRegistration result;
    constexpr auto no_match=4.;
    const auto compare=[&](const Window &window,const FloorGuideRegistration &model) {
        const auto target=registration_patch(donor,window.centre,{},&model);
        if (!target)
            return no_match;
        double squared=0;
        for (std::size_t i=0;i<target->size();++i) {
            const auto d=(*target)[i]-window.patch[i];
            squared+=d*d;
        }
        return std::sqrt(squared);
    };
    std::vector<std::uint8_t> covered(observed.w*observed.h);
    double l=INFINITY,r=-INFINITY,t=INFINITY,b=-INFINITY;
    for (const auto p:region) {
        covered[p]=1;
        const auto q=tangent_coordinate(observed,equirectangular_direction(
            {double(p%observed.w),double(p/observed.w)},observed.w,observed.h));
        if (!q)
            return result;
        l=std::min(l,q->x);r=std::max(r,q->x);
        t=std::min(t,q->y);b=std::max(b,q->y);
    }
    const auto step=std::max(2.*(registration_radius+registration_search)+3,
                             std::ceil(std::max(r-l,b-t)/12.));
    std::array<std::vector<Window>,2> folds;
    // Separate windows by the sampled support plus the complete search range.
    // Include the first ring outside the mask on both independent folds.
    for (int y=0;y<16;++y) {
        const auto v=std::floor(t)-step+y*step;
        if (v>b+step)
            break;
        for (int x=0;x<16;++x) {
            const auto u=std::floor(l)-step+x*step;
            if (u>r+step)
                break;
            if (u>l+step && u<r-step && v>t+step && v<b-step)
                continue;
            const auto patch=registration_patch(observed,{u,v},covered);
            if (!patch)
                continue;
            Window item{{u,v},*patch,0.};
            item.baseline=compare(item,{});
            if (item.baseline<no_match)
                folds[(x+y)%2].push_back(item);
        }
    }
    result.training=folds[0].size();
    result.held_out=folds[1].size();
    if (result.training<3 || result.held_out<3)
        return result;
    const double limit=registration_config.maximum_patch_distance;
    const auto cost=[&](std::span<const Window> rows,const FloorGuideRegistration &model) {
        double total=0;
        for (const auto &row:rows) {
            const auto d=std::min(compare(row,model),limit);
            total+=d*d;
        }
        return total;
    };
    constexpr int subdivisions=4;
    const auto search=[&](auto evaluate) {
        for (int y=-subdivisions*registration_search;y<=subdivisions*registration_search;++y)
            for (int x=-subdivisions*registration_search;x<=subdivisions*registration_search;++x)
                evaluate(Point2d{double(x)/subdivisions,double(y)/subdivisions});
    };
    double best=cost(folds[0],result);
    search([&](Point2d shift) {
        auto trial=result;
        trial.shift=shift;
        const auto value=cost(folds[0],trial);
        if (value<best) {
            best=value;
            result.shift=shift;
        }
    });
    const auto uniform=result;
    // Only the training windows select the model. A bounded difference
    // between two ends supplies smooth variation without a free mesh.
    for (const auto [axis,begin,end]:{std::tuple{FloorGuideAxis::x,l,r},std::tuple{FloorGuideAxis::y,t,b}}) {
        const auto middle=.5*(begin+end);
        const auto lower=std::ranges::count_if(folds[0],[&](const Window &row) {
            return (axis==FloorGuideAxis::x ? row.centre.x : row.centre.y)<middle;
        });
        if (end-begin<2*registration_search+registration_side || lower<3 || folds[0].size()-lower<3)
            continue;
        auto trial=uniform;
        trial.axis=axis;
        trial.axis_begin=begin;
        trial.axis_end=end;
        const auto regularized=[&](const FloorGuideRegistration &model) {
            return cost(folds[0],model)+folds[0].size()*registration_config.minimum_stddev*
                   std::hypot(model.span_delta.x,model.span_delta.y);
        };
        double axis_best=regularized(trial);
        std::array<Point2d,2> ends{uniform.shift,uniform.shift};
        for (int pass=0;pass<2;++pass)
            for (std::size_t end_id=0;end_id<ends.size();++end_id)
                search([&](Point2d shift) {
                    auto candidate=ends;
                    candidate[end_id]=shift;
                    auto model=trial;
                    model.shift={.5*(candidate[0].x+candidate[1].x),.5*(candidate[0].y+candidate[1].y)};
                    model.span_delta={candidate[1].x-candidate[0].x,candidate[1].y-candidate[0].y};
                    const auto value=regularized(model);
                    if (value<axis_best) {
                        axis_best=value;
                        ends=candidate;
                        trial=model;
                    }
                });
        if (axis_best<best) {
            best=axis_best;
            result=trial;
        }
    }
    for (const auto &row:folds[1]) {
        const auto after=compare(row,result);
        result.before+=row.baseline<=limit;
        result.after+=after<=limit;
        result.lost+=row.baseline<=limit && after>limit;
        result.improved+=after<=limit && after+registration_config.minimum_stddev<row.baseline;
    }
    result.supported=result.improved>=3 && !result.lost &&
                     std::max(std::abs(result.shift.x)+.5*std::abs(result.span_delta.x),
                              std::abs(result.shift.y)+.5*std::abs(result.span_delta.y))<registration_search &&
                     cost(folds[1],result)<cost(folds[1],{});
    return result;
}

std::vector<std::uint8_t> shifted_guide(const Sphere &donor,const FloorGuideRegistration &model) {
    std::vector<std::uint8_t> rgba(donor.rgba.size());
    for (std::size_t p=0;p<donor.w*donor.h;++p) {
        if (donor.alpha(p)!=255)
            continue;
        const auto q=tangent_coordinate(donor,equirectangular_direction(
            {double(p%donor.w),double(p/donor.w)},donor.w,donor.h));
        if (!q)
            continue;
        const auto shift=registration_shift(model,*q);
        const auto colour=tangent_colour(donor,{q->x+shift.x,q->y+shift.y});
        if (!colour)
            continue;
        for (std::size_t c=0;c<colour->size();++c)
            rgba[4*p+c]=std::uint8_t(std::lround(255*linear_to_srgb(std::clamp((*colour)[c],0.,1.))));
        rgba[4*p+3]=255;
    }
    return rgba;
}

bool raw_seam_agreement(const Sphere &observed,const Sphere &donor,std::span<const std::size_t> region) {
    bool valid=true;
    for (const auto p:region)
        observed.neighbours(p,[&](auto q,double) {
            if (std::ranges::binary_search(region,q))
                return;
            if (observed.alpha(q)!=255 || donor.alpha(q)!=255) {
                valid=false;
                return;
            }
            const auto a=observed.rgb(q),b=donor.rgb(q);
            for (std::size_t c=0;c<a.size();++c)
                valid&=std::abs(a[c]-b[c])<=rgb_limit;
        });
    return valid;
}

bool preserves_observed_colour(const Sphere &observed,std::span<const std::size_t> region,
                               const GuidedSolution &previous,const GuidedSolution &choice) {
    for (std::size_t i=0;i<region.size();++i) {
        const auto p=region[i];
        if (observed.alpha(p)!=255)
            continue;
        const auto original=observed.rgb(p);
        for (std::size_t c=0;c<original.size();++c) {
            const auto before=previous.colours[i][c],after=choice.colours[i][c];
            if (original[c]-after>std::max(rgb_limit,original[c]-before) ||
                (before>0 && after==0) || (before<1 && after==1))
                return false;
        }
    }
    return true;
}

std::optional<std::pair<GuidedControls,GuidedSolution>> guided_crossing(
        const Sphere &observed,const Sphere &donor,std::span<const std::size_t> region,
        const GuidedControls &structured,const GuidedSolution &previous,double gradient_limit,double seam_limit,
        GradientGuidance guidance) {
    // Compare the same withheld pixels and count crossing edges independently of their interior.
    auto controls=check_guided_windows(observed,donor,region,guidance);
    if (controls.tested!=structured.tested || controls.centres!=structured.centres ||
        controls.passed!=controls.tested || !controls.crossings || controls.crossings!=structured.crossings ||
        controls.squared_crossing_error>=structured.squared_crossing_error ||
        controls.gradients!=structured.gradients || controls.squared_gradient_error>gradient_limit)
        return {};
    const auto brightness_floor=guidance==GradientGuidance::crossing_only
        ? std::span<const Colour>(previous.colours) : std::span<const Colour>{};
    auto result=guided(observed,donor,region,guidance,brightness_floor);
    if (!result || result->seam_excess>seam_limit || !preserves_observed_colour(observed,region,previous,*result))
        return {};
    return std::pair{controls,std::move(*result)};
}

FloorPreviewPixel inferred_pixel(const Sphere &sphere,std::size_t p,Colour estimate,bool replace_observed=false) {
    const auto a=replace_observed ? std::uint8_t{0} : sphere.alpha(p);
    const auto original=sphere.rgb(p);
    FloorPreviewPixel value{p,{},std::uint8_t(255-a)};
    for (std::size_t c=0;c<3;++c) {
        const auto colour=std::lerp(estimate[c],original[c],a/255.);
        value.rgb[c]=std::uint8_t(std::lround(255*linear_to_srgb(std::clamp(colour,0.,1.))));
    }
    return value;
}
template<class CanVisit>
std::vector<std::size_t> floor_band(const Sphere &sphere,std::span<const std::size_t> seeds,
                                   double radius,CanVisit allowed,std::vector<double>* tracing=nullptr) {
    const auto steps=horizontal_angular_steps(sphere);
    std::vector<double> distance(sphere.w*sphere.h,std::numeric_limits<double>::infinity());
    using Entry=std::pair<double,std::size_t>;
    std::priority_queue<Entry,std::vector<Entry>,std::greater<Entry>> pending;
    for (const auto p:seeds) {
        distance[p]=0.;
        pending.emplace(0.,p);
    }
    std::vector<std::size_t> reached;
    while (!pending.empty()) {
        const auto [d,p]=pending.top();
        pending.pop();
        if (d!=distance[p])
            continue;
        if (reached.size()==(tracing ? 2 : 1)*maximum_guided_cells+seeds.size())
            return {};
        reached.push_back(p);
        const auto row=p/sphere.w;
        sphere.neighbours(p,[&](auto q,double) {
            const auto next=d+(row==q/sphere.w ? steps[row] : 1.);
            if (next<=radius && next<distance[q] && allowed(q)) {
                distance[q]=next;
                pending.emplace(next,q);
            }
        });
    }
    if (tracing) *tracing=std::move(distance);
    return reached;
}

std::vector<std::size_t> floor_occlusion_fringe(const Sphere &sphere,const Sphere &donor,
        std::span<const std::size_t> rim,const std::vector<bool> &selected,
        std::span<const std::uint8_t> alternate) {
    if (alternate.empty())
        return {};
    const auto valid=[&](auto p) {
        return !selected[p] && sphere.alpha(p)==255 && donor.alpha(p)==255 && sphere.in_floor(p);
    };
    const auto vicinity=floor_band(sphere,rim,2*guided_decay_steps(sphere.w),valid);
    constexpr auto control_side=2*guided_control_radius+1;
    if (vicinity.size()<rim.size()+3*control_side*control_side)
        return {};

    const auto luminance=[](const Colour &colour) {
        return .2126*colour[0]+.7152*colour[1]+.0722*colour[2];
    };
    const auto epsilon=srgb_to_linear(1./255);
    std::vector<double> ratios;
    ratios.reserve(vicinity.size()-rim.size());
    const auto area=sphere.w*sphere.h;
    std::vector<double> ratio(area);
    std::vector<bool> nearby(area),darker(area);
    for (const auto p:vicinity) {
        if (selected[p])
            continue;
        const auto base=luminance(sphere.rgb(p)),guide=luminance(donor.rgb(p));
        ratio[p]=std::log((base+epsilon)/(guide+epsilon));
        ratios.push_back(ratio[p]);
        nearby[p]=true;
        darker[p]=!alternate[p] && guide-base>rgb_limit;
    }
    const auto middle=ratios.begin()+ratios.size()/4;
    const auto upper=ratios.begin()+3*ratios.size()/4;
    std::nth_element(ratios.begin(),upper,ratios.end());
    const auto q3=*upper;
    std::nth_element(ratios.begin(),middle,upper);
    const auto q1=*middle;
    // The lower Tukey fence removes the local exposure difference from the
    // occlusion decision. Follow only outliers connected to the measured rim.
    const auto limit=q1-1.5*(q3-q1);
    std::vector<std::size_t> fringe;
    const auto follow=[&](auto p) {
        sphere.neighbours(p,[&](auto q,double) {
            if (darker[q] && ratio[q]<limit) {
                darker[q]=false;
                fringe.push_back(q);
            }
        });
    };
    for (const auto p:rim)
        follow(p);
    for (std::size_t i=0;i<fringe.size();++i)
        follow(fringe[i]);
    if (fringe.empty())
        return {};

    // Place the seam one control radius outside the outlier to include mixed
    // edge pixels. The entire expansion remains in the tested floor overlap.
    const auto margin=guided_control_radius*std::max(1.,double(sphere.w)/reference_preview_width);
    return floor_band(sphere,fringe,margin,[&](auto p) {return nearby[p] && !alternate[p];});
}
FloorRimPreview tone_on_verified_preview(const Sphere &sphere,const Sphere &donor,
        std::span<const std::size_t> rim,std::span<const std::uint8_t> alternate,FloorRimPreview preview) {
    if (alternate.empty())
        return preview;
    const auto area=sphere.w*sphere.h;
    auto corrected=std::vector<std::uint8_t>(sphere.rgba.begin(),sphere.rgba.end());
    std::vector<bool> inferred(area);
    for (const auto &pixel:preview.pixels) {
        std::copy(pixel.rgb.begin(),pixel.rgb.end(),corrected.begin()+4*pixel.index);
        corrected[4*pixel.index+3]=255;
        inferred[pixel.index]=true;
    }
    const Sphere rendered{sphere.w,sphere.h,corrected,sphere.x,sphere.y,sphere.down};
    std::vector<double> distances;
    const auto width=2*guided_decay_steps(sphere.w);
    const auto band=floor_band(sphere,rim,width,[&](auto p) {
        return rendered.alpha(p)==255 && donor.alpha(p)==255 && sphere.in_floor(p);
    },&distances);
    std::array<std::vector<double>,3> ratios;
    std::vector<std::pair<Colour,Colour>> holdout;
    Point2d minimum{INFINITY,INFINITY},maximum{-INFINITY,-INFINITY};
    const auto xy=[&](std::size_t p) {
        return tangent_coordinate(sphere,equirectangular_direction({double(p%sphere.w),double(p/sphere.w)},sphere.w,sphere.h));
    };
    for (const auto p:band) {
        if (const auto q=xy(p)) {
            minimum.x=std::min(minimum.x,q->x); minimum.y=std::min(minimum.y,q->y);
            maximum.x=std::max(maximum.x,q->x); maximum.y=std::max(maximum.y,q->y);
        }
        if (inferred[p] || sphere.alpha(p)!=255 || distances[p]<width/2)
            continue;
        const auto a=sphere.rgb(p),b=donor.rgb(p);
        const auto low=srgb_to_linear(8./255),high=srgb_to_linear(247./255);
        const auto usable=[&](const Colour &value) {
            return std::ranges::all_of(value,[&](double v) {return v>low && v<high;});
        };
        if (!usable(a) || !usable(b))
            continue;
        if ((p%sphere.w/8+p/sphere.w/8)%2)
            holdout.emplace_back(a,b);
        else
            for (std::size_t c=0;c<3;++c)
                ratios[c].push_back(a[c]/b[c]);
    }
    if (holdout.size()<32 || ratios[0].size()<128) return preview;
    Colour match;
    for (std::size_t c=0;c<3;++c) {
        auto &r=ratios[c];auto good=r.begin()+r.size()/2;
        std::nth_element(r.begin(),good,r.end());
        match[c]=*good;
    }
    double prior=0,normalized=0;
    std::size_t gains=0,losses=0;
    for (const auto &[a,b]:holdout) {
        double old_error=0,new_error=0;
        for (std::size_t c=0;c<3;++c) {
            old_error=std::max(old_error,std::abs(a[c]-b[c]));
            new_error=std::max(new_error,std::abs(a[c]-b[c]*match[c]));
        }
        prior+=old_error;
        normalized+=new_error;
        gains+=old_error>rgb_limit && new_error<=rgb_limit;
        losses+=old_error<=rgb_limit && new_error>rgb_limit;
    }
    if (normalized>=prior || gains<=losses)
        return preview;
    const int radius=int(std::ceil(guided_control_radius*std::max(1.,double(sphere.w)/reference_preview_width)));
    const int offset_x=int(std::floor(minimum.x))-radius,offset_y=int(std::floor(minimum.y))-radius;
    const int grid_w=int(std::ceil(maximum.x))-offset_x+radius+1,grid_h=int(std::ceil(maximum.y))-offset_y+radius+1;
    if (grid_w<=0 || grid_h<=0 || std::size_t(grid_w)*grid_h>maximum_guided_cells) return preview;
    const auto stride=std::size_t(grid_w)+1;
    std::vector<std::array<double,4>> integral(stride*(grid_h+1));
    const auto quant=srgb_to_linear(1./255.);
    for (int y=0;y<grid_h;++y) {
        std::array<double,4> row{};
        for (int x=0;x<grid_w;++x) {
            const Point2d q{double(x+offset_x),double(y+offset_y)};
            const auto a=tangent_colour(rendered,q),b=tangent_colour(donor,q);
            if (a && b) {
                for (std::size_t c=0;c<3;++c)
                    row[c]+=std::log(((*b)[c]*match[c]+quant)/((*a)[c]+quant));
                row[3]+=1.;
            }
            for (std::size_t c=0;c<row.size();++c)
                integral[(y+1)*stride+x+1][c]=integral[y*stride+x+1][c]+row[c];
        }
    }
    const auto blurred=[&](int x,int y) {
        const auto left=std::max(0,x-radius),right=std::min(grid_w,x+radius+1);
        const auto top=std::max(0,y-radius),bottom=std::min(grid_h,y+radius+1);
        std::array<double,4> result;
        for (std::size_t c=0;c<result.size();++c)
            result[c]=integral[bottom*stride+right][c]-integral[top*stride+right][c]-
                      integral[bottom*stride+left][c]+integral[top*stride+left][c];
        return result;
    };
    auto adjusted=corrected;
    std::vector<bool> changed(area);
    std::queue<std::size_t> pending;
    for (const auto p:band) {
        if (rendered.alpha(p)!=255 || donor.alpha(p)!=255) continue;
        const auto q=xy(p);
        if (!q) continue;
        const auto x=int(std::floor(q->x))-offset_x,y=int(std::floor(q->y))-offset_y;
        const auto frac_x=q->x-std::floor(q->x),frac_y=q->y-std::floor(q->y);
        auto field=blurred(x,y),ne=blurred(x+1,y),sw=blurred(x,y+1),se=blurred(x+1,y+1);
        for (std::size_t c=0;c<field.size();++c)
            field[c]=std::lerp(std::lerp(field[c],ne[c],frac_x),std::lerp(sw[c],se[c],frac_x),frac_y);
        if (field[3]<(radius+1.)*(radius+1.)) continue;
        const double full_overlap=width/4;
        const auto t=1.-std::clamp((distances[p]-full_overlap)/(width-full_overlap),0.,1.);
        const auto weight=t*t*(3.-2.*t);
        auto value=rendered.rgb(p);
        for (std::size_t c=0;c<3;++c)
            value[c]=alternate[p] ? value[c]*std::exp(weight*std::max(0.,field[c]/field[3])) :
                                     std::lerp(value[c],donor.rgb(p)[c]*match[c],weight);
        auto out=inferred_pixel(rendered,p,value,true);
        if (std::ranges::any_of(out.rgb,[](auto v){return v==255;})) continue;
        if (std::equal(out.rgb.begin(),out.rgb.end(),corrected.begin()+4*p)) continue;
        std::copy(out.rgb.begin(),out.rgb.end(),adjusted.begin()+4*p);
        changed[p]=true;
        pending.push(p);
    }
    std::array<double,256> linear;
    for (std::size_t i=0;i<linear.size();++i)
        linear[i]=srgb_to_linear(i/255.);
    // Project each conflicting code towards its original value. The old
    // raster satisfies every interval, so every update makes finite progress.
    while (!pending.empty()) {
        const auto p=pending.front();
        pending.pop();
        if (!changed[p])
            continue;
        rendered.neighbours(p,[&](auto q,double) {
            const auto before=rendered.rgb(p),neighbour=rendered.rgb(q);
            const auto reference=donor.rgb(p),witness=donor.rgb(q);
            auto a=adjusted.begin()+4*p,b=adjusted.begin()+4*q;
            const auto old_a=corrected.begin()+4*p,old_b=corrected.begin()+4*q;
            bool updated_a=false,updated_b=false;
            if (rendered.alpha(q)!=255) {
                updated_a=!std::equal(a,a+3,old_a);
                std::copy_n(old_a,3,a);
            } else
                for (std::size_t c=0;c<3;++c) {
                    const auto previous=std::abs(before[c]-neighbour[c]);
                    const auto expected=donor.alpha(q)==255 ? match[c]*std::abs(reference[c]-witness[c]) : 0.;
                    const auto allowed=std::max(previous,expected)+rgb_limit;
                    const bool first=a[c]>=b[c];
                    auto &upper=first ? a[c] : b[c],&lower=first ? b[c] : a[c];
                    const auto old_upper=first ? old_a[c]:old_b[c],old_lower=first ? old_b[c]:old_a[c];
                    while (linear[upper]-linear[lower]>allowed) {
                        if (upper>old_upper) {
                            --upper;
                            (first ? updated_a:updated_b)=true;
                        } else if (lower<old_lower) {
                            ++lower;
                            (first ? updated_b:updated_a)=true;
                        } else
                            throw std::logic_error("Observed floor tone violated its original edge bound");
                    }
                }
            const auto recheck=[&](std::size_t point,auto current,auto previous) {
                changed[point]=!std::equal(current,current+3,previous);
                if (changed[point])
                    pending.push(point);
                rendered.neighbours(point,[&](auto next,double) {
                    if (changed[next])
                        pending.push(next);
                });
            };
            if (updated_a) recheck(p,a,old_a);
            if (updated_b) recheck(q,b,old_b);
        });
    }
    for (const auto p:band)
        if (changed[p]) {
            auto &pixels=alternate[p] && !inferred[p] ? preview.observed_tone : preview.pixels;
            const auto begin=adjusted.begin()+4*p;
            pixels.push_back({p,{begin[0],begin[1],begin[2]},std::uint8_t(alternate[p] && !inferred[p] ? 0:255)});
        }
    preview.tone_controls=holdout.size();
    preview.tone_reference_error_before=prior/holdout.size();
    preview.tone_reference_error_after=normalized/holdout.size();
    return preview;
}
} // namespace

static FloorPreview infer_floor_preview_impl(std::size_t width,std::size_t height,
                                std::span<const std::uint8_t> rgba,Direction3d down,
                                const FloorPreviewGuide *guide,std::span<const std::uint8_t> permitted) {
    const auto area=checked_area(width,height);
    if (height<2 || width!=2*height || area>8'000'000 || rgba.size()!=4*area)
        throw std::invalid_argument("Invalid RGBA sphere for floor preview");
    if (guide && (guide->width!=width || guide->height!=height || guide->rgba.size()!=4*area))
        throw std::invalid_argument("Floor preview guide does not match the sphere");
    down=unit(down);
    const auto x=unit(cross(down,std::abs(down.z)<.9 ? Direction3d{0,0,1}:Direction3d{1,0,0}));
    const Sphere sphere{width,height,rgba,x,cross(down,x),down};
    const Sphere donor{width,height,guide ? std::span(guide->rgba) : std::span<const std::uint8_t>{},x,cross(down,x),down};
    std::vector<bool> seen(area);
    std::vector<std::uint8_t> seam_reserved(guide ? area:0);
    std::vector<std::size_t> component;
    FloorPreview out;
    for (std::size_t seed=0;seed<area;++seed) {
        if (seen[seed] || sphere.alpha(seed)==255)
            continue;
        component.assign(1,seed);
        seen[seed]=true;
        for (std::size_t i=0;i<component.size();++i)
            sphere.neighbours(component[i],[&](std::size_t q,double) {
                if (!seen[q] && sphere.alpha(q)!=255) {
                    component.push_back(q);
                    seen[q]=true;
                }
            });
        if (!std::ranges::all_of(component,[&](auto q){return sphere.in_floor(q);}))
            continue;
        ++out.floor_components;
        if (component.size()>maximum_cells) {
            if (!guide || component.size()>maximum_guided_cells) {
                ++out.oversized_components;
                continue;
            }
            std::ranges::sort(component);
            const auto model=guided(sphere,donor,component);
            if (!model) {
                ++out.unsupported_components;
                continue;
            }
            const auto controls=check_guided_windows(sphere,donor,component);
            ++out.guided_components;
            out.guided_control_masks+=controls.tested;
            out.guided_control_passes+=controls.passed;
            out.maximum_guided_control_error=std::max(out.maximum_guided_control_error,controls.max_error);
            out.maximum_guided_seam_excess=std::max(out.maximum_guided_seam_excess,model->seam_excess);
            const bool passed=controls.tested>=3 && controls.passed==controls.tested && model->seam_excess<=rgb_limit;
            auto &output=passed ? out.pixels : out.candidate_pixels;
            out.accepted_components+=passed;
            if (passed)
                out.maximum_accepted_control_rgb_error=std::max(out.maximum_accepted_control_rgb_error,controls.max_error);
            out.unsupported_components+=!passed && controls.tested<3;
            out.failed_control_components+=!passed && controls.tested>=3;
            for (std::size_t i=0;i<component.size();++i)
                output.push_back(inferred_pixel(sphere,component[i],model->colours[i]));
            ++out.seam_cut_attempts;
            auto moved=move_guided_boundary(sphere,donor,component,seam_reserved,false,permitted);
            bool original_agreement=moved.has_value();
            if (!moved && passed)
                moved=move_guided_boundary(sphere,donor,component,seam_reserved,true,permitted);
            if (moved) {
                auto check=check_guided_windows(sphere,donor,*moved);
                auto preview=guided(sphere,donor,*moved);
                auto registration=register_guide(sphere,donor,*moved);
                if (preview && registration.supported) {
                    const auto rgba=shifted_guide(donor,registration);
                    const Sphere aligned{width,height,rgba,x,cross(down,x),down};
                    const auto brighter_observed=std::ranges::any_of(*moved,[&](auto p) {
                        if (sphere.alpha(p)!=255 || aligned.alpha(p)!=255)
                            return false;
                        const auto fixed=sphere.rgb(p),source=aligned.rgb(p);
                        for (std::size_t c=0;c<fixed.size();++c)
                            if (fixed[c]-source[c]>rgb_limit)
                                return true;
                        return false;
                    });
                    const auto aligned_agreement=raw_seam_agreement(sphere,aligned,*moved);
                    if (!brighter_observed && (!original_agreement || aligned_agreement)) {
                        const auto verified=check_guided_windows(sphere,aligned,*moved);
                        auto replacement=guided(sphere,aligned,*moved);
                        if (replacement && verified.tested>=check.tested && verified.passed>=check.passed &&
                            verified.max_error<=check.max_error && replacement->seam_excess<=rgb_limit) {
                            check=verified;
                            preview=std::move(replacement);
                            original_agreement=aligned_agreement;
                            registration.applied=true;
                        }
                    }
                }
                std::vector<Colour> untapered;
                if (preview && !registration.applied && check.tested>=3 && check.passed<check.tested) {
                    auto trial=check_guided_windows(sphere,donor,*moved,GradientGuidance::tapered);
                    if (trial.tested==check.tested && trial.centres==check.centres && trial.passed==trial.tested) {
                        auto replacement=guided(sphere,donor,*moved,GradientGuidance::tapered);
                        if (replacement && replacement->seam_excess<=std::min(rgb_limit,preview->seam_excess) &&
                            preserves_observed_colour(sphere,*moved,*preview,*replacement)) {
                            const auto detail=check_guided_windows(sphere,donor,*moved,GradientGuidance::supported);
                            if (detail.tested==trial.tested && detail.centres==trial.centres &&
                                detail.passed==detail.tested && detail.gradients>0 &&
                                detail.gradients==trial.gradients &&
                                detail.squared_gradient_error<trial.squared_gradient_error) {
                                auto structured=guided(sphere,donor,*moved,GradientGuidance::supported);
                                if (structured && structured->seam_excess<=std::min(rgb_limit,preview->seam_excess) &&
                                    preserves_observed_colour(sphere,*moved,*preview,*structured) &&
                                    preserves_observed_colour(sphere,*moved,*replacement,*structured)) {
                                    ++out.seam_detail_components;
                                    out.maximum_detail_gradient_rmse_before=std::max(out.maximum_detail_gradient_rmse_before,
                                        std::sqrt(trial.squared_gradient_error/trial.gradients));
                                    const auto seam_limit=std::min(rgb_limit,preview->seam_excess);
                                    auto joined=guided_crossing(sphere,donor,*moved,detail,*structured,
                                        trial.squared_gradient_error,seam_limit,GradientGuidance::crossing);
                                    trial=detail;
                                    if (joined) {
                                        trial=joined->first;
                                        ++out.seam_crossing_components;
                                        out.maximum_crossing_rmse_before=std::max(out.maximum_crossing_rmse_before,
                                            std::sqrt(detail.squared_crossing_error/detail.crossings));
                                        out.maximum_crossing_rmse_after=std::max(out.maximum_crossing_rmse_after,
                                            std::sqrt(trial.squared_crossing_error/trial.crossings));
                                        structured=std::move(joined->second);
                                    }
                                    out.maximum_detail_gradient_rmse_after=std::max(out.maximum_detail_gradient_rmse_after,
                                        std::sqrt(trial.squared_gradient_error/trial.gradients));
                                    replacement=std::move(structured);
                                }
                            }
                            untapered=std::move(preview->colours);
                            preview=std::move(replacement);
                            check=trial;
                            ++out.seam_tapered_components;
                        }
                    }
                }
                if (preview && !registration.applied && untapered.empty() &&
                    check.tested>=3 && check.passed==check.tested) {
                    auto joined=guided_crossing(sphere,donor,*moved,check,*preview,
                        check.squared_gradient_error,std::min(rgb_limit,preview->seam_excess),
                        GradientGuidance::crossing_only);
                    if (joined) {
                        ++out.seam_crossing_components;
                        out.maximum_crossing_rmse_before=std::max(out.maximum_crossing_rmse_before,
                            std::sqrt(check.squared_crossing_error/check.crossings));
                        check=joined->first;
                        out.maximum_crossing_rmse_after=std::max(out.maximum_crossing_rmse_after,
                            std::sqrt(check.squared_crossing_error/check.crossings));
                        untapered=std::move(preview->colours);
                        preview=std::move(joined->second);
                    }
                }
                out.seam_guide_registration.push_back(registration);
                out.seam_control_masks+=check.tested;
                out.seam_control_passes+=check.passed;
                out.maximum_shifted_control_error=std::max(out.maximum_shifted_control_error,check.max_error);
                if (preview) {
                    out.maximum_shifted_seam_excess=std::max(out.maximum_shifted_seam_excess,preview->seam_excess);
                    const bool accepted=original_agreement && check.tested>=3 && check.passed==check.tested &&
                                        preview->seam_excess<=rgb_limit;
                    auto &comparison=accepted ? out.seam_pixels : out.seam_candidate_pixels;
                    auto &replacements=accepted ? out.seam_replaced_observed : out.seam_candidate_replaced_observed;
                    auto &partials=accepted ? out.seam_replaced_partial : out.seam_candidate_replaced_partial;
                    out.seam_shifted_components+=accepted;
                    for (std::size_t i=0;i<moved->size();++i) {
                        const auto p=(*moved)[i];
                        const auto a=sphere.alpha(p);
                        const auto colour=preview->colours[i];
                        bool replace_partial=false;
                        if (a>0 && a<255) {
                            const auto old=sphere.rgb(p);
                            const auto &mask_colour=untapered.empty() ? colour : untapered[i];
                            Colour delta{};
                            for (std::size_t c=0;c<delta.size();++c)
                                delta[c]=mask_colour[c]-old[c];
                            replace_partial=*std::ranges::max_element(delta)>rgb_limit &&
                                            *std::ranges::min_element(delta)>=-rgb_limit;
                        }
                        replacements+=a==255;
                        partials+=replace_partial;
                        comparison.push_back(inferred_pixel(sphere,p,colour,a==255 || replace_partial));
                        seam_reserved[p]=1;
                        sphere.neighbours(p,[&](auto q,double){seam_reserved[q]=1;});
                    }
                }
            }
            continue;
        }
        std::ranges::sort(component);
        const auto controls=check_translations(sphere,component);
        out.control_masks+=controls.tested;
        if (controls.tested<3) {
            ++out.unsupported_components;
            continue;
        }
        if (controls.error>rgb_limit) {
            ++out.failed_control_components;
            continue;
        }
        const auto model=harmonic(sphere,component);
        if (!model) {
            ++out.unsupported_components;
            continue;
        }
        out.maximum_accepted_control_rgb_error=std::max(out.maximum_accepted_control_rgb_error,controls.error);
        ++out.accepted_components;
        for (std::size_t i=0;i<component.size();++i)
            out.pixels.push_back(inferred_pixel(sphere,component[i],(*model)[i]));
    }
    std::ranges::sort(out.pixels,{},&FloorPreviewPixel::index);
    std::ranges::sort(out.candidate_pixels,{},&FloorPreviewPixel::index);
    std::ranges::sort(out.seam_pixels,{},&FloorPreviewPixel::index);
    std::ranges::sort(out.seam_candidate_pixels,{},&FloorPreviewPixel::index);
    return out;
}

FloorPreview infer_floor_preview(std::size_t width,std::size_t height,
                                std::span<const std::uint8_t> rgba,Direction3d down,
                                const FloorPreviewGuide *guide) {
    return infer_floor_preview_impl(width,height,rgba,down,guide,{});
}

std::optional<FloorRimPreview> infer_floor_rim_preview(std::span<const std::uint8_t> rgba,Direction3d down,
        const FloorPreviewGuide &guide,const FloorPreview &baseline,std::span<const std::uint8_t> dim,
        std::span<const std::uint8_t> alternate) {
    if (dim.empty() || baseline.pixels.empty())
        return {};
    const auto area=checked_area(guide.width,guide.height);
    if (area>8'000'000 || guide.height<2 || guide.width!=2*guide.height ||
        dim.size()!=area || (!alternate.empty() && alternate.size()!=area) || rgba.size()!=4*area || guide.rgba.size()!=4*area)
        throw std::invalid_argument("The optical rim does not match the floor preview");
    down=unit(down);
    const auto x=unit(cross(down,std::abs(down.z)<.9 ? Direction3d{0,0,1}:Direction3d{1,0,0}));
    const Sphere sphere{guide.width,guide.height,rgba,x,cross(down,x),down};
    auto incomplete=std::vector<std::uint8_t>(rgba.begin(),rgba.end());
    std::vector<std::uint8_t> permitted(area);
    std::vector<bool> selected(area);
    std::vector<std::size_t> queue;
    const auto permit=[&](const auto &pixels) {
        for (const auto &pixel:pixels)
            permitted.at(pixel.index)=1;
    };
    permit(baseline.pixels);
    permit(baseline.seam_pixels.empty() ? baseline.seam_candidate_pixels : baseline.seam_pixels);
    for (std::size_t p=0;p<area;++p)
        if (sphere.alpha(p)<255 && guide.rgba[4*p+3]==255 && sphere.in_floor(p)) {
            queue.push_back(p);
            selected[p]=true;
        }
    std::size_t removed=0;
    for (std::size_t i=0;i<queue.size();++i)
        sphere.neighbours(queue[i],[&](std::size_t q,double) {
            if (!selected[q] && dim[q] && sphere.alpha(q)==255 && guide.rgba[4*q+3]==255 && sphere.in_floor(q)) {
                selected[q]=true;
                permitted[q]=1;
                incomplete[4*q+3]=0;
                queue.push_back(q);
                ++removed;
            }
        });
    if (!removed)
        return {};
    const auto reconstruct=[&](std::size_t extension) -> std::optional<FloorRimPreview> {
        auto proposed=infer_floor_preview_impl(guide.width,guide.height,incomplete,down,&guide,permitted);
        const auto &seam=proposed.seam_pixels.empty() ? proposed.seam_candidate_pixels : proposed.seam_pixels;
        if (!proposed.candidate_pixels.empty() || proposed.guided_control_masks<3 ||
            proposed.guided_control_passes!=proposed.guided_control_masks ||
            (!seam.empty() && (proposed.seam_control_masks<3 || proposed.seam_control_passes!=proposed.seam_control_masks ||
                               proposed.maximum_shifted_seam_excess>rgb_limit)))
            return {};
        proposed.pixels.insert(proposed.pixels.end(),seam.begin(),seam.end());
        std::vector<bool> restored(area);
        for (const auto &pixel:proposed.pixels) {
            if (!permitted[pixel.index])
                return {};
            restored[pixel.index]=true;
        }
        for (std::size_t p=0;p<area;++p)
            if (incomplete[4*p+3]<255 && !restored[p])
                return {};
        return FloorRimPreview{std::move(proposed.pixels),removed,proposed.guided_control_masks,proposed.seam_control_masks,
            proposed.maximum_guided_control_error,proposed.maximum_shifted_control_error,proposed.maximum_shifted_seam_excess,
            proposed.seam_crossing_components,proposed.maximum_crossing_rmse_before,proposed.maximum_crossing_rmse_after,
            extension,{},0,0,0};
    };
    const auto rim=std::span(queue).last(removed);
    const Sphere donor{guide.width,guide.height,guide.rgba,x,cross(down,x),down};
    const auto fringe=floor_occlusion_fringe(sphere,donor,rim,selected,alternate);
    std::vector<std::uint8_t> previous;
    previous.reserve(fringe.size());
    for (const auto p:fringe) {
        previous.push_back(permitted[p]);
        permitted[p]=1;
        incomplete[4*p+3]=0;
    }
    if (!fringe.empty()) {
        if (auto expanded=reconstruct(fringe.size()))
            return tone_on_verified_preview(sphere,donor,rim,alternate,std::move(*expanded));
        for (std::size_t i=0;i<fringe.size();++i) {
            permitted[fringe[i]]=previous[i];
            incomplete[4*fringe[i]+3]=255;
        }
    }
    auto verified_rim=reconstruct(0);
    if (verified_rim)
        return tone_on_verified_preview(sphere,donor,rim,alternate,std::move(*verified_rim));
    return {};
}
} // namespace panorama
