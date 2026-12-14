#include "panorama/fisheye_aperture.hpp"
#include "panorama/detail/fisheye_native_matching.hpp"
#include "panorama/native_blend.hpp"
#include "panorama/native_image_geometry.hpp"
#include "panorama/resampling.hpp"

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
constexpr std::size_t rays = 360;
constexpr double minimum_independent_ratio = NativeImageGeometryConfig{}.minimum_match_fraction;
constexpr int dark_code_limit = fisheye_rim_black_level_limit;
bool heldout_ray(std::size_t angle) { return (angle/5)%3 == 1; }
Point2d ray_direction(std::size_t angle) {
    const double theta = 2*std::numbers::pi*angle/rays;
    return {std::cos(theta),std::sin(theta)};
}
double sensor_edge(Point2d centre,Point2d dir) {
    return std::min(centre.x/std::abs(dir.x),centre.y/std::abs(dir.y));
}
Point2d ray_pixel(const RgbImage &image,Point2d centre,Point2d dir,double radius) {
    return {std::clamp(std::round(centre.x+dir.x*radius),0.,double(image.width-1)),
            std::clamp(std::round(centre.y+dir.y*radius),0.,double(image.height-1))};
}
std::uint8_t max_code(const RgbImage &image,Point2d p) {
    const auto off = 3*(std::size_t(p.y)*image.width+std::size_t(p.x));
    return std::max({image.pixels[off],image.pixels[off+1],image.pixels[off+2]});
}
std::uint8_t border_black_level(const RgbImage &image,double step) {
    const Point2d centre{(image.width-1)*.5,(image.height-1)*.5};
    std::vector<std::uint8_t> border;
    border.reserve(3*rays);
    for (std::size_t a = 0; a < rays; ++a) {
        if (heldout_ray(a))
            continue;
        const auto dir = ray_direction(a);
        const auto edge = sensor_edge(centre,dir);
        if (!(edge >= 8*step))
            continue;
        for (int i = 0; i < 3; ++i)
            border.push_back(max_code(image,ray_pixel(image,centre,dir,edge-i*step)));
    }
    if (border.empty())
        return 0;
    const auto median = border.begin()+border.size()/2;
    std::nth_element(border.begin(),median,border.end());
    return *median;
}
struct Circle {
    Point2d centre;
    double r;
};
struct RimCandidate {
    Point2d p;
    double radius;
    int contrast;
};
std::optional<Circle> through_three(Point2d p,Point2d q,Point2d r) {
    const auto u = Point2d{q.x-p.x,q.y-p.y},v = Point2d{r.x-p.x,r.y-p.y};
    const auto denom = 2*(u.x*v.y-u.y*v.x);
    if (std::abs(denom) <= 1e-8)
        return {};
    const auto a = u.x*u.x+u.y*u.y,b = v.x*v.x+v.y*v.y;
    const auto x = (a*v.y-b*u.y)/denom,y = (u.x*b-v.x*a)/denom;
    return Circle{{p.x+x,p.y+y},std::hypot(x,y)};
}
std::optional<Circle> fit_circle(std::span<const Point2d> points,Point2d origin,double scale) {
    std::array<std::array<double,4>,3> a{};
    for (const auto &p : points) {
        const auto x = (p.x-origin.x)/scale,y = (p.y-origin.y)/scale;
        const std::array row{2*x,2*y,1.};
        for (std::size_t i = 0; i < row.size(); ++i) {
            for (std::size_t j = 0; j < row.size(); ++j)
                a[i][j] += row[i]*row[j];
            a[i][3] += row[i]*(x*x+y*y);
        }
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        auto pivot = i;
        for (std::size_t j = i+1; j < a.size(); ++j)
            if (std::abs(a[j][i]) > std::abs(a[pivot][i]))
                pivot = j;
        std::swap(a[i],a[pivot]);
        if (std::abs(a[i][i]) < 1e-10)
            return {};
        const auto d = a[i][i];
        for (auto &x : a[i])
            x /= d;
        for (std::size_t j = 0; j < a.size(); ++j) {
            if (j == i)
                continue;
            const auto m = a[j][i];
            for (std::size_t k = i; k < a[j].size(); ++k)
                a[j][k] -= m*a[i][k];
        }
    }
    const auto x = a[0][3],y = a[1][3],r2 = x*x+y*y+a[2][3];
    if (!(r2 > 0))
        return {};
    return Circle{{origin.x+x*scale,origin.y+y*scale},std::sqrt(r2)*scale};
}
double distance(Point2d a,Point2d b) { return std::hypot(a.x-b.x,a.y-b.y); }
double error(const Circle &c,Point2d p) { return std::abs(distance(c.centre,p)-c.r); }

std::optional<std::array<std::size_t,4>> rectangular_support(const RgbImage &image,
                                                            const FisheyeApertureReview &ring) {
    if (image.width <= 4*ring.step || image.height <= 4*ring.step)
        return {};
    std::array<std::array<std::size_t,2>,4> total{},lit{};
    std::array<bool,rays/5> illuminated_blocks{};
    for (const auto &r : ring.observations) {
        ++total[r.angle/90][r.held_out];
        if (r.state == FisheyeRimState::lit_sensor_edge) {
            ++lit[r.angle/90][r.held_out];
            illuminated_blocks[r.angle/5] = true;
        }
    }
    if (!std::ranges::all_of(illuminated_blocks,[](bool v){return v;}))
        return {};
    for (std::size_t q = 0; q < total.size(); ++q)
        for (std::size_t role = 0; role < 2; ++role)
            if (lit[q][role] < minimum_independent_ratio*total[q][role])
                return {};
    std::array<std::size_t,4> corners{};
    int dimmest = 255,brightest = 0;
    for (std::size_t c = 0; c < corners.size(); ++c) {
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < 3; ++i) {
                const double x = std::round(i*ring.step),y = std::round(j*ring.step);
                const int code = max_code(image,{c%2 ? image.width-1-x : x,c/2 ? image.height-1-y : y});
                corners[c] += code > dark_code_limit;
                dimmest = std::min(dimmest,code);
                brightest = std::max(brightest,code);
            }
        if (corners[c] < minimum_independent_ratio*9)
            return {};
    }
    if (brightest == dimmest)
        return {};
    return corners;
}
} // namespace

bool CircularFisheyeAperture::contains_interpolation_taps(Point2d p) const {
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !(usable_radius > 0))
        return false;
    // The most distant x and y independently choose the outermost bilinear
    // tap. An integral coordinate has only one non-zero tap on that axis.
    const auto dx = std::max(std::abs(std::floor(p.x)-centre.x),std::abs(std::ceil(p.x)-centre.x));
    const auto dy = std::max(std::abs(std::floor(p.y)-centre.y),std::abs(std::ceil(p.y)-centre.y));
    return dx*dx+dy*dy <= usable_radius*usable_radius;
}
bool CircularFisheyeAperture::observed_rim_contains_taps(const RgbImage &image,Point2d p,
                                                        double displacement,std::uint8_t black_level) const {
    if (!image.width || !image.height || image.width > maximum_resampling_source_pixels/image.height ||
        image.pixels.size() != 3*image.width*image.height || !std::isfinite(displacement) || displacement < 0 ||
        !(usable_radius >= 1 && measured_radius >= usable_radius && std::isfinite(measured_radius)) ||
        !inside_pixel_support(image.width,image.height,centre.x,centre.y,PixelSupport::sample_centres))
        return false;
    const auto left = std::floor(p.x-displacement),right = std::ceil(p.x+displacement);
    const auto top = std::floor(p.y-displacement),bottom = std::ceil(p.y+displacement);
    if (!inside_pixel_support(image.width,image.height,left,top,PixelSupport::sample_centres) ||
        !inside_pixel_support(image.width,image.height,right,bottom,PixelSupport::sample_centres))
        return false;
    const auto far_x = std::max(std::abs(left-centre.x),std::abs(right-centre.x));
    const auto far_y = std::max(std::abs(top-centre.y),std::abs(bottom-centre.y));
    if (far_x*far_x+far_y*far_y > measured_radius*measured_radius)
        return false;
    const auto safe_squared = usable_radius*usable_radius;
    if (far_x*far_x+far_y*far_y <= safe_squared)
        return true;

    const int dark_limit = black_level+dark_code_limit;
    for (auto y = std::size_t(top); y <= std::size_t(bottom); ++y)
        for (auto x = std::size_t(left); x <= std::size_t(right); ++x) {
            auto column = x,row = y;
            for (;;) {
                const auto dx = double(column)-centre.x,dy = double(row)-centre.y;
                if (dx*dx+dy*dy <= safe_squared)
                    break;
                const auto offset = 3*(row*image.width+column);
                if (std::min({image.pixels[offset],image.pixels[offset+1],image.pixels[offset+2]}) <= dark_limit)
                    return false;
                // The larger offset is greater than half a pixel here. An
                // inward step strictly decreases distance and stays on sensor.
                if (std::abs(dx) > std::abs(dy))
                    column = dx > 0 ? column-1 : column+1;
                else
                    row = dy > 0 ? row-1 : row+1;
            }
        }
    return true;
}
bool FisheyeApertureRegion::contains(Point2d p,double margin) const {
    return p.x-margin>=first_x && p.y-margin>=first_y && p.x+margin<=last_x && p.y+margin<=last_y;
}
namespace {
// Called after checking finite coordinates and the sensor rectangle.
bool rows_cover(std::span<const FisheyeApertureRow> rows,Point2d p,double margin) {
    if (rows.empty()) return true;
    const auto left=std::size_t(std::floor(p.x-margin)),right=std::size_t(std::ceil(p.x+margin));
    const auto top=std::size_t(std::floor(p.y-margin)),bottom=std::size_t(std::ceil(p.y+margin));
    if (bottom>=rows.size()) return false;
    for (auto y=top;y<=bottom;++y)
        if (rows[y].first>left || rows[y].last<right) return false;
    return true;
}
}

bool FisheyeAcquiredAperture::contains_interpolation_taps(Point2d p) const {
    const auto inset=rectangular_inset;
    return inside_pixel_support(width,height,p.x,p.y,PixelSupport::sample_centres) &&
           p.x>=inset && p.y>=inset && p.x<=double(width-1)-inset && p.y<=double(height-1)-inset &&
           (!circle || circle->contains_interpolation_taps(p)) && rows_cover(native_rows,p,0.) &&
           (regions.empty() || std::ranges::any_of(regions,[&](const auto &region){return region.contains(p);}));
}
bool illuminated_fisheye_taps(const RgbImage &image,Point2d p) {
    return illuminated_fisheye_footprint(image,p,0);
}
bool illuminated_fisheye_footprint(const RgbImage &image,Point2d p,double radius) {
    if (!image.width || !image.height || image.width > maximum_resampling_source_pixels/image.height ||
        image.pixels.size() != 3*image.width*image.height ||
        !std::isfinite(radius) || radius<0 ||
        !inside_pixel_support(image.width,image.height,p.x-radius,p.y-radius,PixelSupport::sample_centres) ||
        !inside_pixel_support(image.width,image.height,p.x+radius,p.y+radius,PixelSupport::sample_centres))
        return false;
    const auto left=std::size_t(std::floor(p.x-radius)),right=std::size_t(std::ceil(p.x+radius));
    const auto top=std::size_t(std::floor(p.y-radius)),bottom=std::size_t(std::ceil(p.y+radius));
    for (auto y=top;y<=bottom;++y)
        for (auto x=left;x<=right;++x) {
            const auto i = 3*(y*image.width+x);
            if (*std::min_element(image.pixels.begin()+i,image.pixels.begin()+i+3) <= dark_code_limit)
                return false;
        }
    return true;
}
bool FisheyeAcquiredAperture::covers_cell(Point2d p,double focal,double bend,double angle,double extent,double outer) const {
    if (!width || !height || !(focal > 0) || !std::isfinite(bend) || !std::isfinite(outer) || angle < 0 || !(extent > 0))
        return false;
    const auto theta = angle+extent;
    if (!(theta > 0 && theta < std::numbers::pi-1e-6))
        return false;
    // For both supported lens families s(theta) <= theta and s'(theta) <= 1.
    // The radial derivative of the cubic/quintic law is at most 1+3|k3|+5|k5|.
    // The tangential derivative is bounded by the same factor * theta/sin(theta).
    const double movement = focal*(1+3*std::abs(bend)+5*std::abs(outer))*theta/std::sin(theta)*extent+1e-6;
    const double border = std::min({p.x,p.y,double(width-1)-p.x,double(height-1)-p.y});
    return movement < border-double(rectangular_inset) && rows_cover(native_rows,p,movement) &&
        (!circle || distance(circle->centre,p)+movement+std::numbers::sqrt2 < circle->usable_radius) &&
        (regions.empty() || std::ranges::any_of(regions,[&](const auto &region){return region.contains(p,movement);}));
}
bool fisheye_aperture_covers_cell(const CircularFisheyeAperture &a,std::size_t width,std::size_t height,
                                 Point2d p,double focal,double bend,double angle,double extent) {
    return FisheyeAcquiredAperture{width,height,a}.covers_cell(p,focal,bend,angle,extent);
}
namespace {
enum class RelativeRimTest { narrow,symmetric,sensor_border,contained };
struct RelativeDiskEvidence {
    std::size_t sectors = 0, positive = 0, trials = 0;
    bool supported() const {
        return sectors>=3 && positive>=minimum_independent_ratio*trials;
    }
};
RelativeDiskEvidence relative_disk_evidence(const RgbImage &image,const CircularFisheyeAperture &circle,
                                           double step,bool use_heldout) {
    const auto outside=circle.measured_radius+relative_rim_exterior_steps*step;
    std::array<std::size_t,4> transitions{};
    RelativeDiskEvidence result;
    for (std::size_t angle=0;angle<rays;++angle) {
        if (heldout_ray(angle)!=use_heldout)
            continue;
        const auto dir=ray_direction(angle);
        const auto acquired=[&](double radius) {
            return inside_pixel_support(image.width,image.height,circle.centre.x+dir.x*radius,
                                        circle.centre.y+dir.y*radius,PixelSupport::sample_centres);
        };
        if (!acquired(circle.usable_radius) || !acquired(outside))
            continue;
        const int near=max_code(image,ray_pixel(image,circle.centre,dir,circle.usable_radius));
        const int far=max_code(image,ray_pixel(image,circle.centre,dir,outside));
        if (std::max(near,far)<=dark_code_limit)
            continue;
        ++result.trials;
        transitions[angle/90]+=near>2*far+dark_code_limit;
    }
    result.positive=std::accumulate(transitions.begin(),transitions.end(),std::size_t{0});
    result.sectors=std::ranges::count_if(transitions,[](auto n){return n>=2;});
    return result;
}
double room_at_sensor_centre(const RgbImage &image,Point2d centre) {
    return std::min({centre.x,centre.y,double(image.width-1)-centre.x,double(image.height-1)-centre.y});
}
RelativeDiskEvidence border_disk_evidence(const RgbImage &image,const CircularFisheyeAperture &circle,
                                         double step,bool use_heldout) {
    std::array<std::size_t,4> transitions{};
    RelativeDiskEvidence result;
    const auto centre=circle.centre;
    const auto near=circle.measured_radius-border_fisheye_margin_steps*step;
    for (std::size_t angle=0;angle<rays;++angle) {
        if (heldout_ray(angle)!=use_heldout)
            continue;
        const auto dir=ray_direction(angle);
        const auto x=dir.x<0 ? centre.x : image.width-1-centre.x;
        const auto y=dir.y<0 ? centre.y : image.height-1-centre.y;
        const auto edge=std::min(x/std::abs(dir.x),y/std::abs(dir.y));
        if (edge-circle.measured_radius<border_fisheye_margin_steps*step)
            continue;
        const auto code=[&](double radius) {return max_code(image,ray_pixel(image,centre,dir,radius));};
        // The halo can still be luminous just outside the fitted circle.
        // Use spaced samples farther out at the real edge of the sensor.
        const int far=std::max({code(edge-step),code(edge-5*step),code(edge-9*step)});
        const std::array<int,3> inside{code(near),code(near-4*step),code(near-8*step)};
        if (std::max(far,std::ranges::max(inside))<=dark_code_limit)
            continue;
        ++result.trials;
        transitions[angle/90]+=std::ranges::count_if(inside,[&](int v){return v>2*far+dark_code_limit;})>=2;
    }
    result.positive=std::accumulate(transitions.begin(),transitions.end(),std::size_t{0});
    result.sectors=std::ranges::count_if(transitions,[](auto n){return n>=2;});
    return result;
}
}
bool supports_relative_fisheye_disk(const RgbImage &image,const CircularFisheyeAperture &circle,double step) {
    // Use a wider radial interval than the hard-rim scan, so JPEG bleed
    // and lens flare by a clipped corner do not masquerade as image area.
    const auto short_side=double(std::min(image.width,image.height));
    if (!(step>=1 && circle.usable_radius>0 && circle.usable_radius<circle.measured_radius))
        return false;
    const bool contained=circle.usable_radius<=short_side*.5;
    if (contained && (circle.measured_radius<short_side*.25 ||
                      circle.measured_radius>room_at_sensor_centre(image,circle.centre)))
        return false;
    // At least three angular sectors in each fold rule out a single local
    // edge. Only the inner disk is used even when outer pixels are bright.
    const auto training=relative_disk_evidence(image,circle,step,false);
    const auto held_out=relative_disk_evidence(image,circle,step,true);
    return training.supported() && held_out.supported() &&
        (!contained || (training.sectors==4 && held_out.sectors==4));
}

bool supports_sensor_border_fisheye_disk(const RgbImage &image,const CircularFisheyeAperture &circle,double step) {
    if (!inside_pixel_support(image.width,image.height,circle.centre.x,circle.centre.y,PixelSupport::sample_centres))
        return false;
    const auto inward=circle.measured_radius-border_fisheye_margin_steps*step;
    if (!(step>=1 && inward>std::min(image.width,image.height)*.5 && inward>8*step &&
          circle.usable_radius>0 && circle.usable_radius<=inward &&
          circle.usable_radius<=room_at_sensor_centre(image,circle.centre)-2*step))
        return false;
    return border_disk_evidence(image,circle,step,false).supported() &&
           border_disk_evidence(image,circle,step,true).supported();
}

static void search_relative_disk(const RgbImage &image,FisheyeApertureReview &report,RelativeRimTest test) {
    const auto step=report.step;
    const bool sensor_border=test==RelativeRimTest::sensor_border;
    const bool contained=test==RelativeRimTest::contained;
    const auto inner_steps=sensor_border ? border_fisheye_margin_steps :
        test==RelativeRimTest::symmetric ? relative_rim_exterior_steps : 8.;
    const auto short_side=double(std::min(image.width,image.height));
    const Point2d centre{(image.width-1)*.5,(image.height-1)*.5};
    const auto minimum=contained?short_side*.25:short_side*.5+(inner_steps+1)*step;
    const auto limit=std::hypot(centre.x,centre.y)-relative_rim_exterior_steps*step;
    const auto radius_step=std::max(2*step,(limit-minimum)/512);
    // This fallback searches a clipped circular aperture near the physical
    // sensor center. No held-out ray participates in choosing a proposal.
    using Score = std::tuple<std::size_t,std::size_t,double>;
    Score best_score{};
    std::optional<CircularFisheyeAperture> best;
    for (int dy=-4;dy<=4;++dy)
        for (int dx=-4;dx<=4;++dx) {
            const Point2d origin{centre.x+4*step*dx,centre.y+4*step*dy};
            if (!inside_pixel_support(image.width,image.height,origin.x,origin.y,PixelSupport::sample_centres))
                continue;
            const auto origin_limit=contained?room_at_sensor_centre(image,origin):limit;
            for (double radius=minimum;radius<=origin_limit && radius<limit;radius+=radius_step) {
                const CircularFisheyeAperture proposal{origin,radius,radius-inner_steps*step};
                const auto evidence=sensor_border ? border_disk_evidence(image,proposal,step,false)
                                                  : relative_disk_evidence(image,proposal,step,false);
                if (!evidence.supported() || (contained && evidence.sectors!=4))
                    continue;
                const auto score=Score{evidence.positive,evidence.sectors,double(evidence.positive)/evidence.trials};
                if (score>best_score) {
                    best_score=score;
                    best=proposal;
                }
            }
        }
    if (!best)
        return;

    // Hard-rim points may pull the usable radius inward. They do not change
    // the proposed circle, and the complete conservative disk must remeasure.
    const Circle circle{best->centre,best->measured_radius};
    double inward=circle.r;
    std::size_t training=0,heldout=0,contradictions=0;
    for (const auto &observation:report.observations) {
        if (observation.state==FisheyeRimState::unresolved)
            continue;
        const auto radius=distance(circle.centre,observation.pixel);
        if (observation.state==FisheyeRimState::rim && std::abs(radius-circle.r)<=3*step) {
            inward=std::min(inward,radius);
            (observation.held_out ? heldout : training)++;
        } else if (observation.state==FisheyeRimState::lit_sensor_edge && radius>circle.r+3*step)
            ++contradictions;
    }
    best->usable_radius=inward-inner_steps*step;
    if (sensor_border)
        best->usable_radius=std::min(best->usable_radius,room_at_sensor_centre(image,best->centre)-2*step);
    const auto supported=sensor_border ? supports_sensor_border_fisheye_disk(image,*best,step)
                                       : supports_relative_fisheye_disk(image,*best,step);
    if (!supported)
        return;
    report.aperture=best;
    report.used_relative_profile=true;
    report.used_symmetric_relative_profile=test==RelativeRimTest::symmetric;
    report.used_sensor_border_profile=sensor_border;
    report.training_inliers=training;
    report.heldout_inliers=heldout;
    report.contradictions=contradictions;
    for (auto &observation:report.observations)
        if (observation.state!=FisheyeRimState::unresolved)
            observation.fit_error=error(circle,observation.pixel);
}

static FisheyeApertureReview scan_fisheye_aperture(const RgbImage &image,bool inner,std::uint8_t black_level = 0,
                                                 bool relative_disk=false) {
    const auto area = checked_area(image.width,image.height);
    if (area > maximum_resampling_source_pixels || image.pixels.size() != 3*area)
        throw std::invalid_argument("Invalid RGB source for fisheye rim measurement");
    const auto short_side = double(std::min(image.width,image.height));
    const Point2d centre{(image.width-1)*.5,(image.height-1)*.5};
    FisheyeApertureReview out;
    out.used_inner_rim = inner;
    out.border_black_level = black_level;
    out.step = std::max(1.,short_side/1024.);
    const auto tolerance = 3*out.step;
    const auto dark_limit = dark_code_limit+black_level;
    std::vector<Point2d> training;
    std::vector<std::vector<RimCandidate>> alternatives(inner ? rays : 0);
    out.observations.reserve(rays);
    for (std::size_t i = 0; i < rays; ++i) {
        const auto dir = ray_direction(i);
        const auto last = sensor_edge(centre,dir);
        const auto position = [&](double r) { return ray_pixel(image,centre,dir,r); };
        const auto intensity = [&](double r) { return max_code(image,position(r)); };
        const auto dark = [&](double r) { return intensity(r) <= dark_limit; };
        FisheyeRimObservation obs;
        obs.angle = i;
        obs.held_out = heldout_ray(i);
        obs.pixel = position(last);
        if (last >= 8*out.step) {
            const auto a = dark(last),b = dark(last-out.step),c = dark(last-2*out.step);
            if (inner) {
                std::vector<std::uint8_t> samples;
                for (std::size_t j = 0;last-j*out.step >= short_side*.25;++j)
                    samples.push_back(intensity(last-j*out.step));
                int strongest = 0;
                for (std::size_t j = 3; j+8 <= samples.size(); ++j) {
                    if (std::max({samples[j-3],samples[j-2],samples[j-1]}) > dark_limit ||
                        *std::min_element(samples.begin()+j,samples.begin()+j+4) <= dark_limit)
                        continue;
                    const auto bright = std::accumulate(samples.begin()+j,samples.begin()+j+8,0);
                    const auto exterior = samples[j-3]+samples[j-2]+samples[j-1];
                    const auto contrast = 3*bright-8*exterior;
                    const auto radius = last-j*out.step;
                    alternatives[i].push_back({position(radius),radius,contrast});
                    if (contrast > strongest) {
                        strongest = contrast;
                        obs.state = FisheyeRimState::rim;
                        obs.inner_transition_radius = radius;
                        obs.pixel = position(obs.inner_transition_radius);
                    }
                }
                bool dark_band = false;
                for (std::size_t j = 2; j < samples.size(); ++j)
                    dark_band |= std::max({samples[j-2],samples[j-1],samples[j]}) <= dark_limit;
                if (!strongest && !a && !b && !c && !dark_band)
                    obs.state = FisheyeRimState::lit_sensor_edge;
            } else if (a && b && c) {
                int lit = 0;
                for (double r = last-3*out.step; r >= short_side*.25; r -= out.step) {
                    lit = dark(r) ? 0 : lit+1;
                    if (lit == 4) {
                        obs.state = FisheyeRimState::rim;
                        obs.pixel = position(r+3*out.step);
                        break;
                    }
                }
            } else if (!a && !b && !c) {
                obs.state = FisheyeRimState::lit_sensor_edge;
            }
        }
        if (obs.state == FisheyeRimState::rim) {
            if (obs.held_out)
                ++out.heldout_rims;
            else
                training.push_back(obs.pixel);
        }
        out.observations.push_back(obs);
    }
    out.training_rims = training.size();
    if (training.size() < 8 || out.heldout_rims < 8)
        return out;

    std::optional<Circle> best;
    double best_cost = std::numeric_limits<double>::infinity();
    const auto closest = [&](const Circle &circle,std::size_t ray) {
        const auto &obs = out.observations[ray];
        if (!inner || alternatives[ray].empty())
            return RimCandidate{obs.pixel,obs.inner_transition_radius,0};
        const auto &list = alternatives[ray];
        return *std::ranges::min_element(list,[&](const auto &a,const auto &b) {
            return std::pair{error(circle,a.p),-a.contrast} < std::pair{error(circle,b.p),-b.contrast};
        });
    };
    const auto evaluate = [&](const std::optional<Circle> &m) {
        if (!m || !inside_pixel_support(image.width,image.height,m->centre.x,m->centre.y,PixelSupport::sample_centres) ||
            m->r <= distance(m->centre,centre))
            return;
        std::size_t inliers = 0;
        double cost = 0;
        for (const auto &obs : out.observations) {
            if (obs.held_out || obs.state != FisheyeRimState::rim)
                continue;
            const auto e = error(*m,closest(*m,obs.angle).p);
            inliers += e <= tolerance;
            cost += std::min(e,tolerance);
        }
        if (inliers > out.training_inliers || (inliers == out.training_inliers && cost < best_cost)) {
            best = m;
            best_cost = cost;
            out.training_inliers = inliers;
        }
    };
    std::vector<Point2d> proposals;
    if (inner) {
        for (const auto &obs : out.observations)
            if (!obs.held_out)
                for (const auto &c : alternatives[obs.angle])
                    proposals.push_back(c.p);
    } else {
        proposals = training;
    }
    std::mt19937_64 random(GeometryConfig{}.seed);
    for (std::size_t i = 0; i < 1024; ++i) {
        const auto a = random()%proposals.size(),b = random()%proposals.size(),c = random()%proposals.size();
        if (a != b && b != c && a != c)
            evaluate(through_three(proposals[a],proposals[b],proposals[c]));
    }
    if (!best)
        return out;
    for (int i = 0; i < 3; ++i) {
        std::vector<Point2d> inliers;
        for (const auto &obs : out.observations)
            if (!obs.held_out && obs.state == FisheyeRimState::rim) {
                const auto p = closest(*best,obs.angle).p;
                if (error(*best,p) <= tolerance)
                    inliers.push_back(p);
            }
        evaluate(fit_circle(inliers,centre,short_side));
    }

    std::array<std::size_t,4> training_quadrants{}, heldout_quadrants{};
    double inward = best->r;
    for (auto &obs : out.observations) {
        if (obs.state == FisheyeRimState::unresolved)
            continue;
        if (inner && obs.state == FisheyeRimState::rim) {
            const auto p = closest(*best,obs.angle);
            obs.pixel = p.p;
            obs.inner_transition_radius = p.radius;
        }
        const auto d = distance(best->centre,obs.pixel);
        obs.fit_error = std::abs(d-best->r);
        if (obs.state == FisheyeRimState::rim && obs.fit_error <= tolerance) {
            auto &quadrants = obs.held_out ? heldout_quadrants : training_quadrants;
            ++quadrants[obs.angle/90];
            out.heldout_inliers += obs.held_out;
            inward = std::min(inward,d);
        } else if (obs.state == FisheyeRimState::lit_sensor_edge && d > best->r+tolerance) {
            ++out.contradictions;
        }
    }
    const auto covered = [](const auto &quadrants) {
        return std::ranges::all_of(quadrants,[](std::size_t n){return n >= 2;});
    };
    if (out.training_inliers >= minimum_independent_ratio*out.training_rims &&
        out.heldout_inliers >= minimum_independent_ratio*out.heldout_rims &&
        out.contradictions == 0 && covered(training_quadrants) && covered(heldout_quadrants) &&
        inward > 2*out.step)
        out.aperture = CircularFisheyeAperture{best->centre,best->r,inward-2*out.step};
    if (!out.aperture && relative_disk) {
        const CircularFisheyeAperture disk{best->centre,best->r,inward-8*out.step};
        if (disk.usable_radius>short_side*.5 && supports_relative_fisheye_disk(image,disk,out.step)) {
            out.aperture=disk;
            out.used_relative_profile=true;
        }
    }
    return out;
}
FisheyeApertureReview measure_fisheye_aperture(const RgbImage &image,bool allow_relative_profile,
                                              bool search_relative_profile) {
    auto primary = scan_fisheye_aperture(image,false);
    if (primary.aperture)
        return primary;
    auto inner = scan_fisheye_aperture(image,true);
    if (inner.aperture)
        return inner;
    // Estimate the JPEG floor on training rays only. A bright border cannot
    // serve as evidence of optical black on an otherwise illuminated sensor.
    const auto black = border_black_level(image,primary.step);
    if (black && black <= dark_code_limit) {
        auto normalized = scan_fisheye_aperture(image,true,black);
        if (normalized.aperture)
            return normalized;
    }
    primary.rectangular_corners = rectangular_support(image,primary);
    if (allow_relative_profile && !primary.rectangular_corners) {
        auto disk=scan_fisheye_aperture(image,false,0,true);
        if (disk.used_relative_profile)
            return disk;
        if (search_relative_profile) {
            search_relative_disk(image,primary,RelativeRimTest::narrow);
            // Keep an accepted aperture. If the inner sample fell in the
            // falloff band, compare equally spaced samples on both sides.
            if (!primary.aperture)
                search_relative_disk(image,primary,RelativeRimTest::symmetric);
            if (!primary.aperture)
                search_relative_disk(image,primary,RelativeRimTest::sensor_border);
            // On dual-lens JPEG halves the circular image can be fully
            // inside its sensor. Require evidence in every angular sector.
            if (!primary.aperture)
                search_relative_disk(image,primary,RelativeRimTest::contained);
        }
    }
    return primary;
}

std::optional<std::size_t> measure_rectangular_aperture_inset(const RgbImage &original) {
    const auto area=checked_area(original.width,original.height);
    if (area>maximum_resampling_source_pixels || original.pixels.size()!=3*area)
        throw std::invalid_argument("Invalid RGB source for rectangular aperture measurement");
    // Search from the edge towards the centre. An inset removes a bounded
    // fringe while leaving its retained raster in the original coordinates.
    const auto maximum=std::min(original.width,original.height)/16;
    RgbImage interior;
    for (std::size_t inset=1;inset<=maximum;inset*=2) {
        interior.width=original.width-2*inset;
        interior.height=original.height-2*inset;
        const auto stride=3*interior.width;
        interior.pixels.resize(stride*interior.height);
        for (std::size_t y=0;y<interior.height;++y)
            std::copy_n(original.pixels.data()+3*((y+inset)*original.width+inset),stride,
                        interior.pixels.data()+stride*y);
        if (measure_fisheye_aperture(interior).rectangular_corners)
            return inset;
    }
    return {};
}

std::vector<FisheyeApertureRegion> measure_rectangular_aperture_regions(const RgbImage &original) {
    const auto area=checked_area(original.width,original.height);
    if (area>maximum_resampling_source_pixels || original.pixels.size()!=3*area)
        throw std::invalid_argument("Invalid RGB source for local aperture measurement");
    std::vector<FisheyeApertureRegion> supported;
    // Half-overlapping rectangles avoid discarding reliable pixels near a
    // grid boundary. The original whole-rectangle test is used unmodified.
    for (const std::size_t divisions : {2,4}) {
        const auto width=original.width/divisions,height=original.height/divisions;
        if (width<16 || height<16)
            continue;
        const auto intervals=2*(divisions-1);
        RgbImage tile{width,height,std::vector<std::uint8_t>(3*width*height)};
        for (std::size_t row=0;row<=intervals;++row)
            for (std::size_t column=0;column<=intervals;++column) {
                const auto x=column*(original.width-width)/intervals;
                const auto y=row*(original.height-height)/intervals;
                const FisheyeApertureRegion region{x,y,x+width-1,y+height-1};
                if (std::ranges::any_of(supported,[&](const auto &prior) {
                    return prior.first_x<=region.first_x && prior.first_y<=region.first_y &&
                           prior.last_x>=region.last_x && prior.last_y>=region.last_y;
                }))
                    continue;
                for (std::size_t r=0;r<height;++r)
                    std::copy_n(original.pixels.data()+3*((y+r)*original.width+x),3*width,
                                tile.pixels.data()+3*r*width);
                if (measure_fisheye_aperture(tile).rectangular_corners)
                    supported.push_back(region);
            }
    }
    return supported;
}

double measured_fisheye_falloff(const RgbImage &image,const CircularFisheyeAperture &circle,
                                double step,std::uint8_t black_level) {
    using namespace detail::native_fisheye;
    constexpr auto limit=NativeBlendConfig{}.maximum_colour_difference;
    constexpr std::size_t inner=48,deeper=64;
    const auto area=checked_area(image.width,image.height);
    if (area>maximum_resampling_source_pixels || image.pixels.size()!=3*area)
        throw std::invalid_argument("Invalid RGB source for optical falloff measurement");
    if (!(step>=1 && circle.usable_radius>deeper*step))
        return 0.;
    const auto table=linear_table();
    const auto pedestal=table[black_level];
    const auto light=[&](Point2d direction,double depth) {
        const auto radius=circle.usable_radius-depth*step;
        const Point2d p{circle.centre.x+radius*direction.x,circle.centre.y+radius*direction.y};
        if (!sample_centre(image,p))
            return -1.;
        const auto rgb=native_rgb(image,p,table);
        return .2126*rgb[0]+.7152*rgb[1]+.0722*rgb[2];
    };
    std::array<double,rays> reference{};
    for (std::size_t i=0;i<rays;++i) {
        const auto dir=ray_direction(i);
        const auto a=light(dir,inner),b=light(dir,deeper);
        const auto level=.5*(a+b)-pedestal;
        if (a>=0 && b>=0 && level>=limit && std::abs(a-b)<=limit)
            reference[i]=level;
    }
    double last=0.;
    for (std::size_t depth=0;depth<=inner;++depth) {
        std::array<std::vector<double>,2> ratios;
        for (std::size_t i=0;i<rays;++i) {
            if (reference[i]==0)
                continue;
            const auto measured=light(ray_direction(i),depth);
            if (measured>=0)
                ratios[heldout_ray(i)].push_back(std::max(0.,measured-pedestal)/reference[i]);
        }
        if (ratios[0].size()<40 || ratios[1].size()<20)
            return 0.;
        // At least 90% of each independent sector set must lose one stop.
        const auto attenuated=[](auto &values) {
            const auto quantile=values.begin()+9*(values.size()-1)/10;
            std::nth_element(values.begin(),quantile,values.end());
            return *quantile<=.5;
        };
        if (!attenuated(ratios[0]) || !attenuated(ratios[1]))
            return last;
        last=depth*step;
    }
    return 0.;
}
} // namespace panorama
