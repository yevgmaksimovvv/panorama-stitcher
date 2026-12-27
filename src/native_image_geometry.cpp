#include "panorama/native_window_mean_supplement.hpp"
#include "panorama/scene_depth_sweep.hpp"
#include "panorama/detail/native_local_minima.hpp"
#include "panorama/detail/native_descriptor_filter.hpp"
#include "panorama/detail/native_search_domain.hpp"
#include "panorama/detail/native_harris_queries.hpp"
#include "panorama/native_footprint.hpp"
#include "panorama/harris.hpp"
#include "panorama/rotation_sensor_map.hpp"
#include "panorama/resampling.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <ranges>
#include <stdexcept>

namespace panorama {
namespace {
constexpr auto infinity = std::numeric_limits<double>::infinity();
const auto &linear_rgb_table() {
    static const auto table = [] {
        std::array<double, 256> values{};
        for (std::size_t k = 0; k < values.size(); ++k)
            values[k] = srgb_to_linear(k / 255.);
        return values;
    }();
    return table;
}
float audit_intensity(const std::uint8_t *rgb, std::optional<std::size_t> channel,
                      const std::array<double, 256> &linear) {
    if (channel)
        return float(linear[rgb[*channel]]);
    return float(.2126 * linear[rgb[0]] + .7152 * linear[rgb[1]] + .0722 * linear[rgb[2]]);
}
FloatImage audit_intensity_region(const RgbImage &image, std::optional<std::size_t> channel,
                                  std::size_t left, std::size_t top, std::size_t width, std::size_t height) {
    FloatImage out(width, height);
    const auto &linear = linear_rgb_table();
    auto dst = out.pixels().begin();
    for (std::size_t y = top; y < top + height; ++y) {
        const auto *rgb = image.pixels.data() + 3 * (y * image.width + left);
        for (std::size_t x = 0; x < width; ++x, rgb += 3)
            *dst++ = audit_intensity(rgb, channel, linear);
    }
    return out;
}
struct Patch {
    std::vector<double> values;
    double deviation = 0, corner = 0;
    std::size_t filter_radius = 0;
    NativePatchDescriptor descriptor = NativePatchDescriptor::pixel_values;
};
std::size_t descriptor_border(const NativeImageGeometryConfig &c) {
    return c.descriptor == NativePatchDescriptor::gaussian_grid ? detail::native_descriptor_filter_radius
           : c.descriptor == NativePatchDescriptor::colour_window_means ? c.colour_window_radius : 0;
}
void project_descriptor(const Patch &patch, std::span<const double> input, std::size_t side,
                        std::span<double> horizontal, std::span<double> output) {
    if (patch.descriptor == NativePatchDescriptor::colour_window_means)
        detail::mean_native_descriptor_grid(input, side, patch.filter_radius, horizontal, output);
    else detail::filter_native_descriptor_grid(input, side, horizontal, output);
}
struct Search {
    bool available = false, unique = false, boundary = false, acquisition_boundary = false;
    Point2d shift{};
    double predicted = infinity, best = infinity, second = infinity;
    NativeTranslationDomain domain;
};
FloatImage native_intensity(const RgbImage &image, std::optional<std::size_t> channel) {
    if (!channel)
        return to_grayscale(image);
    FloatImage out(image.width, image.height);
    std::array<float, 256> lut{};
    for (std::size_t i = 0; i < lut.size(); ++i)
        lut[i] = float(srgb_to_linear(i / 255.));
    for (std::size_t p = 0; p < out.pixels().size(); ++p)
        out.pixels()[p] = lut[image.pixels[3 * p + *channel]];
    return out;
}
struct InterpolationAxis {
    std::size_t first, second;
    double fraction;
};
InterpolationAxis interpolation_axis(double position, std::size_t extent, std::size_t stride) {
    const auto index = std::size_t(position);
    return {index * stride, std::min(index + 1, extent - 1) * stride, position - index};
}
double interpolate(std::span<const float> pixels, InterpolationAxis x, InterpolationAxis y) {
    const auto u = x.fraction, v = y.fraction;
    return (1 - u) * (1 - v) * pixels[y.first + x.first] + u * (1 - v) * pixels[y.first + x.second] +
           (1 - u) * v * pixels[y.second + x.first] + u * v * pixels[y.second + x.second];
}
double interpolate(const FloatImage &im, Point2d p) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || p.x < 0 || p.y < 0 || p.x > im.width() - 1 ||
        p.y > im.height() - 1)
        return std::numeric_limits<double>::quiet_NaN();
    return interpolate(im.pixels(), interpolation_axis(p.x, im.width(), 1),
                       interpolation_axis(p.y, im.height(), im.width()));
}
std::optional<Point2d> normalized_patch_step(const Patch &patch, const FloatImage &target,
                                             std::span<const Point2d> points, Point2d shift) {
    std::vector<std::array<double, 3>> samples;
    std::array<double, 3> mean{};
    const auto pixels = target.pixels();
    for (auto p : points) {
        p.x += shift.x;
        p.y += shift.y;
        if (p.x < 0 || p.y < 0 || p.x >= target.width() - 1 || p.y >= target.height() - 1)
            return {};
        const auto x = std::size_t(p.x), y = std::size_t(p.y);
        const auto u = p.x - x, v = p.y - y;
        const double a = pixels[y * target.width() + x], b = pixels[y * target.width() + x + 1],
                     c = pixels[(y + 1) * target.width() + x], d = pixels[(y + 1) * target.width() + x + 1];
        const std::array<double, 3> sample{(1 - u) * (1 - v) * a + u * (1 - v) * b + (1 - u) * v * c +
                                               u * v * d,
                                           (1 - v) * (b - a) + v * (d - c), (1 - u) * (c - a) + u * (d - b)};
        samples.push_back(sample);
        for (std::size_t k = 0; k < 3; ++k)
            mean[k] += sample[k] / points.size();
    }
    if (patch.filter_radius) {
        const auto output_side = std::size_t(std::sqrt(patch.values.size()));
        const auto input_side = output_side + 2 * patch.filter_radius;
        std::vector<std::array<double, 3>> projected(patch.values.size());
        std::vector<double> input(samples.size()), horizontal(input_side * output_side), output(projected.size());
        mean = {};
        for (std::size_t channel = 0; channel < 3; ++channel) {
            for (std::size_t i = 0; i < samples.size(); ++i) input[i] = samples[i][channel];
            project_descriptor(patch, input, input_side, horizontal, output);
            for (std::size_t i = 0; i < output.size(); ++i) {
                projected[i][channel] = output[i];
                mean[channel] += output[i] / output.size();
            }
        }
        samples = std::move(projected);
    }
    double squared = 0, sx = 0, sy = 0;
    for (const auto &s : samples) {
        const auto v = s[0] - mean[0];
        squared += v * v;
        sx += v * (s[1] - mean[1]);
        sy += v * (s[2] - mean[2]);
    }
    if (squared <= 1e-20)
        return {};
    const auto norm = std::sqrt(squared);
    double xx = 0, xy = 0, yy = 0, rx = 0, ry = 0;
    for (std::size_t i = 0; i < samples.size(); ++i) {
        const auto v = samples[i][0] - mean[0], residual = v / norm - patch.values[i],
                   gx = ((samples[i][1] - mean[1]) - v * sx / squared) / norm,
                   gy = ((samples[i][2] - mean[2]) - v * sy / squared) / norm;
        xx += gx * gx;
        xy += gx * gy;
        yy += gy * gy;
        rx += residual * gx;
        ry += residual * gy;
    }
    const auto determinant = xx * yy - xy * xy, trace = xx + yy;
    if (determinant <= 1e-8 * trace * trace || trace <= 1e-20)
        return {};
    Point2d step{(-yy * rx + xy * ry) / determinant, (xy * rx - xx * ry) / determinant};
    const auto scale = std::max({1., std::abs(step.x), std::abs(step.y)});
    step.x /= scale;
    step.y /= scale;
    return step;
}
using Offset = std::array<int, 2>;
template <class Sampler>
std::optional<Patch> source_patch_samples(Point2d centre, std::span<const Offset> offsets, const Sampler &sample) {
    if (offsets.empty())
        return {};
    Patch patch;
    patch.values.reserve(offsets.size());
    double mean = 0, gxx = 0, gxy = 0, gyy = 0;
    for (auto offset : offsets) {
        const Point2d p{centre.x + offset[0], centre.y + offset[1]};
        const auto value = sample(p), left = sample({p.x - 1, p.y}),
                   right = sample({p.x + 1, p.y}), up = sample({p.x, p.y - 1}),
                   down = sample({p.x, p.y + 1});
        if (!std::isfinite(value) || !std::isfinite(left) || !std::isfinite(right) || !std::isfinite(up) ||
            !std::isfinite(down))
            return {};
        patch.values.push_back(value);
        mean += value;
        const auto gx = .5 * (right - left), gy = .5 * (down - up);
        gxx += gx * gx;
        gxy += gx * gy;
        gyy += gy * gy;
    }
    mean /= patch.values.size();
    double squared = 0;
    for (auto value : patch.values)
        squared += (value - mean) * (value - mean);
    patch.deviation = std::sqrt(squared / patch.values.size());
    const auto trace = gxx + gyy;
    patch.corner = trace > 0 ? std::max(0., .5 * (trace - std::hypot(gxx - gyy, 2 * gxy)) / trace) : 0;
    if (squared > 0)
        for (auto &value : patch.values)
            value = (value - mean) / std::sqrt(squared);
    return patch;
}
std::optional<Patch> source_patch_offsets(const FloatImage &im, Point2d centre,
                                          std::span<const Offset> offsets) {
    return source_patch_samples(centre, offsets, [&](Point2d p) { return interpolate(im, p); });
}
std::optional<Patch> source_patch(const FloatImage &im, Point2d centre, const NativeImageGeometryConfig &c) {
    std::array<Offset, 625> offsets;
    std::size_t count = 0;
    const auto r = int(c.patch_radius);
    for (int dy = -r; dy <= r; ++dy)
        for (int dx = -r; dx <= r; ++dx)
            offsets[count++] = {dx, dy};
    return source_patch_offsets(im, centre, std::span(offsets).first(count));
}
std::optional<Point2d> map_audited_mesh(const ForwardSourceMesh &source, const ForwardSourceMesh &target,
                                       Point2d p, std::size_t iterations, bool &unproved, bool &outside) {
    const auto reference = source.original_to_reference(p);
    if (!reference) {
        unproved = true;
        return {};
    }
    const auto query = target.query_reference(*reference, iterations);
    unproved |= query.inside && !query.point;
    outside |= !query.inside;
    return query.point;
}

NativeFootprintPair footprint_at(const Homography &h,Point2d p) {
    const auto q=project(h,p);const auto z=h[6]*p.x+h[7]*p.y+h[8];
    if(!q || z==0){NativeFootprintPair out;out.status="sampling_reference_pole";return out;}
    return make_native_footprints({(h[0]-q->x*h[6])/z,(h[1]-q->x*h[7])/z,
                                  (h[3]-q->y*h[6])/z,(h[4]-q->y*h[7])/z});
}
std::optional<Patch> footprint_source_patch(const FloatImage &im,Point2d centre,const NativeFootprintPair &f,
                                             const NativeImageGeometryConfig &c,bool &unproved) {
    if(!f.available){unproved=true;return {};}
    const auto border = descriptor_border(c);
    const auto r=c.patch_radius+1+border;const auto&s=f.source_basis;
    std::vector<Point2d> coordinates;coordinates.reserve((2*r+1)*(2*r+1));
    Point2d minimum{infinity,infinity},maximum{-infinity,-infinity};
    for(std::size_t y=0;y<2*r+1;++y)for(std::size_t x=0;x<2*r+1;++x) {
        const auto dx=double(x)-r,dy=double(y)-r;
        const Point2d p{centre.x+s[0]*dx+s[1]*dy,centre.y+s[2]*dx+s[3]*dy};
        coordinates.push_back(p);minimum.x=std::min(minimum.x,p.x);minimum.y=std::min(minimum.y,p.y);
        maximum.x=std::max(maximum.x,p.x);maximum.y=std::max(maximum.y,p.y);
    }
    auto filtered=filter_native_region(im,f.source,minimum,maximum,c.maximum_sampling_work);
    unproved|=filtered.work_unproved;if(!filtered.region)return {};
    FloatImage patch(2*r+1,2*r+1);
    std::vector<double> raw_descriptor;
    if (border) raw_descriptor.resize(patch.pixels().size());
    for(std::size_t y=0;y<patch.height();++y)for(std::size_t x=0;x<patch.width();++x) {
        const auto original=coordinates[y*patch.width()+x];
        const Point2d p{original.x-filtered.region->origin.x,original.y-filtered.region->origin.y};
        const auto value=interpolate(filtered.region->image,p);if(!std::isfinite(value))return {};
        if (border) raw_descriptor[y * patch.width() + x] = value;
        else patch.at(x,y)=float(value);
    }
    if (!border) return source_patch(patch,{double(r),double(r)},c);
    const auto side = patch.width(), output_side = side - 2 * border;
    std::vector<double> horizontal(side * output_side), values(output_side * output_side);
    Patch policy;
    policy.descriptor = c.descriptor;
    policy.filter_radius = border;
    project_descriptor(policy, raw_descriptor, side, horizontal, values);
    std::array<Offset, 625> offsets;
    std::size_t count = 0;
    for (int dy = -int(c.patch_radius); dy <= int(c.patch_radius); ++dy)
        for (int dx = -int(c.patch_radius); dx <= int(c.patch_radius); ++dx) offsets[count++] = {dx, dy};
    auto result = source_patch_samples({double(r - border), double(r - border)}, std::span(offsets).first(count),
        [&](Point2d p) { return values[std::size_t(p.y) * output_side + std::size_t(p.x)]; });
    if (result) { result->filter_radius = border; result->descriptor = c.descriptor; }
    return result;
}
std::optional<NativeFilteredRegion> footprint_target(const FloatImage &image,const NativeFootprintPair &f,
                                                     std::vector<Point2d> &points,const NativeImageGeometryConfig&c,
                                                     bool &unproved,NativeTranslationDomain *domain=nullptr,
                                                     bool allow_shifted_support=false) {
    Point2d low=points.front(),high=low;
    for(auto p:points){low.x=std::min(low.x,p.x);low.y=std::min(low.y,p.y);high.x=std::max(high.x,p.x);high.y=std::max(high.y,p.y);}
    const auto margin=double(c.search_radius);
    // Preserve the complete-window path's forward derivative halo. At a
    // physical acquisition limit the clipped path uses only existing centres.
    Point2d minimum{low.x-margin,low.y-margin},maximum{std::floor(high.x+margin)+1,std::floor(high.y+margin)+1};
    if(domain)*domain={-margin,margin,-margin,margin,0};
    if(c.search_support==NativeSearchSupport::acquired_translations) {
        const Point2d acquired_minimum{-double(f.target.min_x),-double(f.target.min_y)},
            acquired_maximum{double(image.width()-1)-f.target.max_x,double(image.height()-1)-f.target.max_y};
        // The forward audit requires its nominal filtered descriptor. The reverse
        // check may use a one-sided interval with complete acquired taps.
        const bool zero_acquired = low.x >= acquired_minimum.x && low.y >= acquired_minimum.y &&
            high.x <= acquired_maximum.x && high.y <= acquired_maximum.y;
        if (!zero_acquired) {
            if (!allow_shifted_support || !domain)
                return {};
            // The nominal halo may be outside but a complete shifted halo
            // can be acquired. Intersect the translation box analytically.
            const auto l = acquired_minimum.x - low.x, r = acquired_maximum.x - high.x;
            const auto t = acquired_minimum.y - low.y, b = acquired_maximum.y - high.y;
            *domain = {std::max(-margin, l),std::min(margin, r),std::max(-margin, t),std::min(margin, b),
                std::uint8_t((l >= -margin ? 1 : 0) | (r <= margin ? 2 : 0) |
                             (t >= -margin ? 4 : 0) | (b <= margin ? 8 : 0))};
            if (domain->left > domain->right || domain->top > domain->bottom)
                return {};
            minimum = {low.x + domain->left,low.y + domain->top};
            maximum = {std::floor(high.x + domain->right) + 1,std::floor(high.y + domain->bottom) + 1};
        } else if(domain) {
            std::vector<Point2d> acquired;acquired.reserve(points.size());
            for(auto p:points)acquired.push_back({p.x-acquired_minimum.x,p.y-acquired_minimum.y});
            *domain=detail::native_acquired_translation_domain(acquired,
                std::size_t(acquired_maximum.x-acquired_minimum.x+1),
                std::size_t(acquired_maximum.y-acquired_minimum.y+1),c.search_radius);
        }
        minimum={std::max(minimum.x,acquired_minimum.x),std::max(minimum.y,acquired_minimum.y)};
        maximum={std::min(maximum.x,acquired_maximum.x),std::min(maximum.y,acquired_maximum.y)};
    }
    auto filtered=filter_native_region(image,f.target,minimum,maximum,c.maximum_sampling_work);
    unproved|=filtered.work_unproved;if(!filtered.region)return {};
    for(auto&p:points){p.x-=filtered.region->origin.x;p.y-=filtered.region->origin.y;}
    return std::move(filtered.region);
}
bool inside_centres(const FloatImage &im, Point2d p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && p.x >= 0 && p.y >= 0 && p.x <= im.width() - 1 &&
           p.y <= im.height() - 1;
}
struct BorderSupport {
    std::vector<Offset> offsets;
    std::vector<Point2d> warped;
    bool mapping_unproved = false;
};
BorderSupport border_support(const FloatImage &source, const FloatImage &target, Point2d centre,
                             const Homography &h, std::size_t radius, std::size_t search_radius) {
    BorderSupport out;
    if (!inside_centres(source, centre) || source.width() < 3 || source.height() < 3)
        return out;
    const auto left = std::max(1., centre.x - radius),
               right = std::min(double(source.width() - 2), centre.x + radius),
               top = std::max(1., centre.y - radius),
               bottom = std::min(double(source.height() - 2), centre.y + radius);
    double previous = 0;
    for (const auto p : {Point2d{left, top}, {right, top}, {right, bottom}, {left, bottom}}) {
        const auto d = h[6] * p.x + h[7] * p.y + h[8];
        if (!std::isfinite(d) || !d || (previous && d * previous <= 0))
            return out;
        previous = d;
    }
    const auto r = int(radius);
    const double margin = search_radius;
    for (int dy = -r; dy <= r; ++dy)
        for (int dx = -r; dx <= r; ++dx) {
            const Point2d p{centre.x + dx, centre.y + dy};
            if (p.x < 1 || p.y < 1 || p.x > source.width() - 2 || p.y > source.height() - 2)
                continue;
            const auto q = project(h, p);
            if (!q || q->x < margin || q->y < margin || q->x > target.width() - 1 - margin ||
                q->y > target.height() - 1 - margin)
                continue;
            out.offsets.push_back({dx, dy});
            out.warped.push_back(*q);
        }
    return out;
}
template <class Mapper>
BorderSupport deformed_border_support(const FloatImage &source, const FloatImage &target, Point2d centre,
                                      const Homography &h, const LocalDeformation *source_field,
                                      const Mapper &map, std::size_t radius, std::size_t search_radius) {
    BorderSupport out;
    if (!inside_centres(source, centre) || source.width() < 3 || source.height() < 3)
        return out;
    const auto expand = [](const LocalDeformation *field, bool vertical, std::size_t extent) {
        double bound = 0;
        if (field)
            for (const auto c : field->coefficients) {
                const auto term = std::abs(vertical ? c.y : c.x);
                if (term)
                    bound = std::nextafter(bound + term, std::numeric_limits<double>::infinity());
            }
        return bound ? std::nextafter(bound * extent, std::numeric_limits<double>::infinity()) : 0.;
    };
    const auto ex = expand(source_field, false, source.width());
    const auto ey = expand(source_field, true, source.height());
    const auto left = std::nextafter(std::max(1., centre.x - radius) - ex, -infinity);
    const auto right = std::nextafter(std::min(double(source.width() - 2), centre.x + radius) + ex, infinity);
    const auto top = std::nextafter(std::max(1., centre.y - radius) - ey, -infinity);
    const auto bottom =
        std::nextafter(std::min(double(source.height() - 2), centre.y + radius) + ey, infinity);
    long double low = std::numeric_limits<long double>::infinity(), high = -low;
    for (const auto p :
         {Point2d{left, top}, Point2d{right, top}, Point2d{right, bottom}, Point2d{left, bottom}}) {
        const auto a = static_cast<long double>(h[6]) * p.x, b = static_cast<long double>(h[7]) * p.y;
        const auto z = a + b + h[8],
                   error = 8 * std::numeric_limits<long double>::epsilon() *
                           (std::abs(a) + std::abs(b) + std::abs(static_cast<long double>(h[8])));
        if (!std::isfinite(z)) {
            out.mapping_unproved = true;
            return out;
        }
        low = std::min(low, std::nextafter(z - error, -std::numeric_limits<long double>::infinity()));
        high = std::max(high, std::nextafter(z + error, std::numeric_limits<long double>::infinity()));
    }
    if (!(low > 0 || high < 0)) {
        out.mapping_unproved = true;
        return out;
    }
    const auto r = int(radius);
    const auto margin = double(search_radius);
    for (int dy = -r; dy <= r; ++dy)
        for (int dx = -r; dx <= r; ++dx) {
            const Point2d p{centre.x + dx, centre.y + dy};
            if (p.x < 1 || p.y < 1 || p.x > source.width() - 2 || p.y > source.height() - 2)
                continue;
            const auto q = map(p);
            if (!q) {
                out.offsets.clear();
                out.warped.clear();
                out.mapping_unproved = true;
                return out;
            }
            if (q->x < margin || q->y < margin || q->x > target.width() - 1 - margin ||
                q->y > target.height() - 1 - margin)
                continue;
            out.offsets.push_back({dx, dy});
            out.warped.push_back(*q);
        }
    return out;
}
template <class Mapper>
std::optional<std::vector<Point2d>> mapped_patch_points(Point2d centre, const Mapper &map,
                                                        const NativeImageGeometryConfig &c,
                                                        const FloatImage &target,double spacing=1,
                                                        const std::array<double,4>*basis=nullptr) {
    std::vector<Point2d> points;
    const auto r = int(c.patch_radius);
    const auto margin = c.search_support==NativeSearchSupport::acquired_translations?0.:double(c.search_radius);
    for (int dy = -r; dy <= r; ++dy)
        for (int dx = -r; dx <= r; ++dx) {
            const auto ox=basis?(*basis)[0]*dx+(*basis)[1]*dy:dx*spacing,
                       oy=basis?(*basis)[2]*dx+(*basis)[3]*dy:dy*spacing;
            const auto p = map(Point2d{centre.x + ox, centre.y + oy});
            if (!p || p->x < margin || p->y < margin || p->x > target.width() - 1 - margin ||
                p->y > target.height() - 1 - margin)
                return {};
            points.push_back(*p);
        }
    return points;
}
std::optional<std::vector<Point2d>> warped_points(Point2d centre, const Homography &h,
                                                  const NativeImageGeometryConfig &c,
                                                  const FloatImage &target) {
    return mapped_patch_points(centre, [&](Point2d p) { return project(h, p); }, c, target);
}
Search search(const Patch &patch, const FloatImage &target, std::span<const Point2d> points,
              const NativeImageGeometryConfig &c, std::size_t maximum_radius = 8,
              const NativeTranslationDomain *domain=nullptr) {
    Search out;
    const auto radius=int(c.search_radius);const auto r=double(radius);
    out.domain={-r,r,-r,r,0};
    if(c.search_support==NativeSearchSupport::acquired_translations) {
        if(!domain)throw std::logic_error("Acquired native search has no geometry-only domain");
        out.domain=*domain;
    }
    const auto observed=[&](Point2d p){return p.x>=out.domain.left&&p.x<=out.domain.right&&
        p.y>=out.domain.top&&p.y<=out.domain.bottom;};
    std::vector<double> values(patch.values.size()), raw(points.size()), horizontal;
    const auto output_side = std::size_t(std::sqrt(patch.values.size()));
    const auto input_side = output_side + 2 * patch.filter_radius;
    if ((!patch.filter_radius && points.size() != patch.values.size()) ||
        (patch.filter_radius && (points.size() != input_side * input_side || patch.values.size() != output_side * output_side)))
        throw std::logic_error("Native descriptor source/target lattice differs");
    if (patch.filter_radius) horizontal.resize(input_side * output_side);
    const auto cost = [&](Point2d shift, std::span<const InterpolationAxis> xs = {},
                          std::span<const InterpolationAxis> ys = {}) {
        if (!observed(shift)) return infinity;
        for (std::size_t i = 0; i < points.size(); ++i) {
            const auto value = xs.empty() ? interpolate(target, {points[i].x + shift.x, points[i].y + shift.y})
                                          : interpolate(target.pixels(), xs[i], ys[i]);
            if (!std::isfinite(value))
                return infinity;
            raw[i] = value;
        }
        double mean = 0;
        if (patch.filter_radius) project_descriptor(patch, raw, input_side, horizontal, values);
        else std::copy(raw.begin(), raw.end(), values.begin());
        for (auto value : values) mean += value;
        mean /= values.size();
        double squared = 0;
        for (auto v : values)
            squared += (v - mean) * (v - mean);
        if (squared < c.minimum_stddev * c.minimum_stddev * values.size())
            return infinity;
        const auto norm = std::sqrt(squared);
        double error = 0;
        for (std::size_t i = 0; i < values.size(); ++i) {
            const auto d = (values[i] - mean) / norm - patch.values[i];
            error += d * d;
        }
        return error;
    };
    out.predicted = out.best = cost({0, 0});
    std::vector<std::pair<Point2d, double>> coarse;
    // Native bilinear sampling can form a subpixel basin which is NOT a
    // local minimum on the integer lattice. Search the entire bounded window
    // at quarter-pixel spacing before choosing any basin for refinement.
    constexpr std::size_t subdivisions = 4;
    std::size_t grid_columns=0,grid_rows=0;
    if(out.domain.acquisition_sides) {
        const auto xs=detail::native_translation_axis(out.domain.left,out.domain.right,c.search_radius,
                out.domain.acquisition_sides&1,out.domain.acquisition_sides&2),
            ys=detail::native_translation_axis(out.domain.top,out.domain.bottom,c.search_radius,
                out.domain.acquisition_sides&4,out.domain.acquisition_sides&8);
        grid_columns=xs.size();grid_rows=ys.size();
        for(auto y:ys)for(auto x:xs){const Point2d shift{x,y};const auto value=(x||y)?cost(shift):out.predicted;
            coarse.push_back({shift,value});if(value<out.best){out.best=value;out.shift=shift;}}
    } else {
        // Each point can have a different projected position. Reuse its exact
        // shifted coordinates across the opposite axis, even on a warped grid.
        // Keep only the current row of y weights. Refinement and clipped
        // acquisition intervals continue to sample arbitrary shifts directly.
        const auto limit = radius * int(subdivisions);
        const bool inside = std::ranges::all_of(points, [&](Point2d p) {
            return p.x - r >= 0 && p.x + r <= target.width() - 1 &&
                   p.y - r >= 0 && p.y + r <= target.height() - 1;
        });
        std::vector<InterpolationAxis> xs, ys;
        if (inside) {
            xs.reserve((2 * limit + 1) * points.size());
            ys.resize(points.size());
            for (int dx = -limit; dx <= limit; ++dx)
                for (auto p : points)
                    xs.push_back(interpolation_axis(p.x + double(dx) / subdivisions, target.width(), 1));
        }
        for (int dy = -limit; dy <= limit; ++dy) {
            for (std::size_t i = 0; i < ys.size(); ++i) {
                const auto y = points[i].y + double(dy) / subdivisions;
                ys[i] = interpolation_axis(y, target.height(), target.width());
            }
            for (int dx = -limit; dx <= limit; ++dx) {
                const Point2d shift{double(dx) / subdivisions, double(dy) / subdivisions};
                const auto column = std::span(xs).subspan((dx + limit) * ys.size(), ys.size());
                const auto value = (dx || dy) ? cost(shift, column, ys) : out.predicted;
                coarse.push_back({shift, value});
                if (value < out.best) {
                    out.best = value;
                    out.shift = shift;
                }
            }
        }
    }
    if (!std::isfinite(out.best))
        return out;
    std::vector<double> coarse_costs;
    coarse_costs.reserve(coarse.size());
    for (const auto &candidate : coarse)
        coarse_costs.push_back(candidate.second);
    std::vector<std::pair<Point2d, double>> refined;
    // Refine EVERY discrete basin. The best integer sample need not lead to
    // the best subpixel minimum (notably on native aliased photograph edges).
    const auto minima_indices=out.domain.acquisition_sides?
        detail::native_rectangular_minimum_indices(coarse_costs,grid_columns,grid_rows):
        detail::native_coarse_minimum_indices_bounded(coarse_costs,c.search_radius,subdivisions,maximum_radius);
    for (auto index : minima_indices) {
        auto candidate = coarse[index];
        for (auto step : {.5, .25, .125})
            for (std::size_t pass = 0; pass < 8; ++pass) {
                auto chosen = candidate.first;
                auto best = candidate.second;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (!dx && !dy)
                            continue;
                        const Point2d p{candidate.first.x + dx * step, candidate.first.y + dy * step};
                        if (!observed(p))
                            continue;
                        const auto value = cost(p);
                        if (value < best) {
                            best = value;
                            chosen = p;
                        }
                    }
                if (best >= candidate.second - 1e-15)
                    break;
                candidate = {chosen, best};
            }
        // Analytic bilinear Jacobian INCLUDING mean and norm derivatives.
        // A discrete 8-neighbour descent can stick in an oblique narrow valley
        // even on exact copied photo pixels; do not count that as scene drift.
        for (std::size_t iteration = 0; iteration < 32 && candidate.second > 1e-24; ++iteration) {
            const auto step = normalized_patch_step(patch, target, points, candidate.first);
            if (!step)
                break;
            bool improved = false;
            for (double scale = 1; scale >= 1. / 1024; scale *= .5) {
                const Point2d p{candidate.first.x + scale * step->x, candidate.first.y + scale * step->y};
                if (!observed(p))
                    continue;
                const auto score = cost(p);
                if (score < candidate.second) {
                    candidate = {p, score};
                    improved = true;
                    break;
                }
            }
            if (!improved)
                break;
        }
        refined.push_back(candidate);
        if (candidate.second < out.best) {
            out.best = candidate.second;
            out.shift = candidate.first;
        }
    }
    const auto minima = detail::native_refined_minima_bounded(refined, c.search_radius, out.shift, out.best,
                                                              c.uniqueness_ratio, maximum_radius);
    out.second = minima.second;
    out.available = true;
    out.boundary = std::abs(out.shift.x) >= radius - .01 || std::abs(out.shift.y) >= radius - .01;
    out.acquisition_boundary=((out.domain.acquisition_sides&1)&&out.shift.x<=out.domain.left+.01)||
        ((out.domain.acquisition_sides&2)&&out.shift.x>=out.domain.right-.01)||
        ((out.domain.acquisition_sides&4)&&out.shift.y<=out.domain.top+.01)||
        ((out.domain.acquisition_sides&8)&&out.shift.y>=out.domain.bottom-.01);
    out.boundary|=out.acquisition_boundary;
    out.unique = minima.unique;
    return out;
}
double quantile(std::vector<double> values, double q) {
    if (values.empty())
        return -1;
    std::sort(values.begin(), values.end());
    return values[std::size_t(q * (values.size() - 1))];
}
double hull_fraction(std::vector<Point2d> points, std::size_t width, std::size_t height) {
    if (points.size() < 3)
        return 0;
    std::sort(points.begin(), points.end(),
              [](auto a, auto b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
    const auto cross = [](auto a, auto b, auto c) {
        return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    };
    std::vector<Point2d> hull;
    for (auto p : points) {
        while (hull.size() >= 2 && cross(hull[hull.size() - 2], hull.back(), p) <= 0)
            hull.pop_back();
        hull.push_back(p);
    }
    const auto lower = hull.size();
    for (std::size_t i = points.size() - 1; i-- > 0;) {
        const auto p = points[i];
        while (hull.size() > lower && cross(hull[hull.size() - 2], hull.back(), p) <= 0)
            hull.pop_back();
        hull.push_back(p);
    }
    if (hull.size() < 4)
        return 0;
    double area = 0;
    for (std::size_t i = 0; i + 1 < hull.size(); ++i)
        area += hull[i].x * hull[i + 1].y - hull[i].y * hull[i + 1].x;
    return std::abs(area) / (2 * double(width - 1) * (height - 1));
}
std::size_t cluster(std::span<const std::uint8_t> bad, std::size_t width, std::size_t height) {
    std::vector<std::uint8_t> visited(bad.size());
    std::size_t largest = 0;
    std::vector<std::size_t> queue;
    for (std::size_t p = 0; p < bad.size(); ++p)
        if (bad[p] && !visited[p]) {
            queue.clear();
            queue.push_back(p);
            visited[p] = 1;
            for (std::size_t i = 0; i < queue.size(); ++i) {
                const auto q = queue[i];
                for (auto next :
                     {q % width ? q - 1 : bad.size(), q % width + 1 < width ? q + 1 : bad.size(),
                      q >= width ? q - width : bad.size(), q / width + 1 < height ? q + width : bad.size()})
                    if (next < bad.size() && bad[next] && !visited[next]) {
                        visited[next] = 1;
                        queue.push_back(next);
                    }
            }
            largest = std::max(largest, queue.size());
        }
    return largest;
}
void finalize_pair_audit(NativeGeometryPairAudit &audit, const std::vector<double> &drifts,
                         const NativeImageGeometryConfig &c) {
    audit.assessable = audit.eligible >= c.minimum_matches;
    audit.match_fraction = audit.eligible ? double(audit.matched) / audit.eligible : 0;
    audit.median_drift = quantile(drifts, .5);
    audit.p95_drift = quantile(drifts, .95);

    if (audit.matched < c.minimum_matches ||
        std::min(audit.matched_direction[0], audit.matched_direction[1]) < c.minimum_matches / 4)
        audit.reasons.push_back("insufficient_native_two_way_matches");
    if (audit.match_fraction < c.minimum_match_fraction)
        audit.reasons.push_back("unexplained_native_texture");
    if (audit.median_drift < 0 || audit.median_drift > c.maximum_median_drift)
        audit.reasons.push_back("native_median_drift");
    if (audit.p95_drift < 0 || audit.p95_drift > c.maximum_p95_drift)
        audit.reasons.push_back("native_tail_drift");
    if (std::min(audit.hull_fraction[0], audit.hull_fraction[1]) < c.minimum_hull_fraction)
        audit.reasons.push_back("native_support_not_spread");
    if (audit.largest_failure_cluster > c.maximum_failure_cluster)
        audit.reasons.push_back("native_failure_cluster");
    if (audit.unproved_mappings)
        audit.reasons.push_back("native_nonlinear_mapping_unproved");
    if(audit.unproved_sampling)audit.reasons.push_back("native_sampling_unproved");
    audit.supported = audit.reasons.empty();
}
void validate_config(const NativeImageGeometryConfig &c) {
    if ((c.query_placement != NativeQueryPlacement::grid_centres &&
         !uses_source_harris_queries(c.query_placement)) ||
        (uses_source_harris_queries(c.query_placement) &&
         c.sampling != NativePatchSampling::common_footprint))
        throw std::invalid_argument("Native source-Harris queries require the fixed common-footprint audit");
    if ((c.descriptor != NativePatchDescriptor::pixel_values &&
         c.descriptor != NativePatchDescriptor::gaussian_grid &&
         c.descriptor != NativePatchDescriptor::colour_window_means) ||
        (c.descriptor != NativePatchDescriptor::pixel_values &&
         c.sampling != NativePatchSampling::common_footprint) ||
        !c.colour_window_radius || c.colour_window_radius > 15)
        throw std::invalid_argument("Invalid native descriptor/common-footprint measurement support");
    if((c.sampling!=NativePatchSampling::point && c.sampling!=NativePatchSampling::common_footprint) ||
       !c.maximum_sampling_work || c.maximum_sampling_work>8'000'000)
        throw std::invalid_argument("Invalid native sampling policy/work budget");
    if((c.search_support!=NativeSearchSupport::full_window&&c.search_support!=NativeSearchSupport::acquired_translations)||
        (c.search_support==NativeSearchSupport::acquired_translations&&c.sampling!=NativePatchSampling::common_footprint))
        throw std::invalid_argument("Acquired translation support requires the declared common-footprint operator");
    if (!c.maximum_inverse_iterations || c.maximum_inverse_iterations > 256)
        throw std::invalid_argument("Invalid native nonlinear inverse work budget");
    if (c.channel && *c.channel >= 3)
        throw std::invalid_argument("Invalid native image-geometry RGB channel");
    if (c.columns < 4 || c.columns > 32 || c.rows < 4 || c.rows > 32 || c.patch_radius < 3 ||
        c.patch_radius > 12 || c.search_radius < 2 || c.search_radius > 8 || c.minimum_matches < 16 ||
        c.minimum_matches > 2 * c.columns * c.rows || !c.maximum_failure_cluster ||
        c.maximum_failure_cluster > 16 || !std::isfinite(c.minimum_stddev) || c.minimum_stddev <= 0 ||
        c.minimum_stddev > .1 || !std::isfinite(c.minimum_corner_fraction) ||
        c.minimum_corner_fraction <= 0 || c.minimum_corner_fraction > .25 ||
        !std::isfinite(c.maximum_patch_distance) || c.maximum_patch_distance <= 0 ||
        c.maximum_patch_distance > .5 || !std::isfinite(c.uniqueness_ratio) || c.uniqueness_ratio <= 0 ||
        c.uniqueness_ratio >= 1 || !std::isfinite(c.maximum_roundtrip) || c.maximum_roundtrip <= 0 ||
        c.maximum_roundtrip > .5 || !std::isfinite(c.maximum_median_drift) || c.maximum_median_drift <= 0 ||
        c.maximum_median_drift > 1 || !std::isfinite(c.maximum_p95_drift) ||
        c.maximum_p95_drift < c.maximum_median_drift || c.maximum_p95_drift > 2 ||
        !std::isfinite(c.minimum_match_fraction) || c.minimum_match_fraction < .8 ||
        c.minimum_match_fraction > 1 || !std::isfinite(c.minimum_hull_fraction) ||
        c.minimum_hull_fraction < .01 || c.minimum_hull_fraction > .5)
        throw std::invalid_argument("Invalid native image-geometry audit configuration");
}
} // namespace
namespace {
template<class Visit>
float visit_native_harris_maxima(const RgbImage &image,const NativeImageGeometryConfig &config,
                               std::size_t maximum_pixels,const Visit &visit) {
    validate_config(config);
    const auto area = checked_area(image.width, image.height);
    if (!uses_source_harris_queries(config.query_placement) || area > maximum_pixels ||
        image.pixels.size() != 3 * area)
        throw std::invalid_argument("Invalid original RGB for tiled Harris queries");

    constexpr std::size_t tile = 512;
    const HarrisConfig detector;
    auto suppression = NmsConfig{};
    suppression.relative_threshold = 0;
    const auto border = suppression.border = std::max(suppression.border, harris_support_border(detector));
    const auto halo = border + suppression.radius;
    float peak = -std::numeric_limits<float>::infinity();
    if (image.width <= 2 * border || image.height <= 2 * border)
        return peak;
    const auto end_x = image.width - border, end_y = image.height - border;
    for (std::size_t y = border; y < end_y; y += tile)
        for (std::size_t x = border; x < end_x; x += tile) {
            const auto right = std::min(end_x, x + tile), bottom = std::min(end_y, y + tile);
            const auto left = x > halo ? x - halo : 0, top = y > halo ? y - halo : 0;
            const auto width = std::min(image.width, right + halo) - left;
            const auto height = std::min(image.height, bottom + halo) - top;
            const auto gray = audit_intensity_region(image, config.channel, left, top, width, height);
            const auto maps = harris_response(gray, detector);
            const auto maxima = suppress_nonmaxima(maps.response, suppression);
            for (std::size_t yy = y; yy < bottom; ++yy)
                for (std::size_t xx = x; xx < right; ++xx) {
                    const auto offset = (yy - top) * width + xx - left;
                    if (maxima.local_maxima.pixels()[offset] <= 0)
                        continue;
                    const auto value = maps.response.pixels()[offset];
                    peak = std::max(peak, value);
                    visit(Point2d{double(xx),double(yy)},value);
                }
        }
    return peak;
}
bool stronger_native_corner(Point2d p,float value,const std::optional<Point2d> &old,float strength) {
    return value>strength || (value==strength && old && (p.y<old->y || (p.y==old->y && p.x<old->x)));
}
std::size_t native_harris_cell(const RgbImage &image,const NativeImageGeometryConfig &config,Point2d p) {
    return std::size_t(p.y)*config.rows/image.height*config.columns+
           std::size_t(p.x)*config.columns/image.width;
}
void apply_native_harris_floor(const NativeImageGeometryConfig &config,float peak,std::span<const float> strength,
                               std::span<std::optional<Point2d>> selected) {
    const double relative = config.query_placement == NativeQueryPlacement::source_harris_positive
                                ? 0 : NmsConfig{}.relative_threshold;
    // A weaker candidate never suppresses a stronger one. The global positive
    // peak survives local NMS, so apply the historical relative cutoff once.
    if (relative > 0 && peak > 0)
        for (std::size_t i = 0; i < selected.size(); ++i)
            if (strength[i] < relative * peak)
                selected[i].reset();
}
template<class Group>
std::vector<std::optional<Point2d>> native_harris_grouped(
    const RgbImage &image,const NativeImageGeometryConfig &config,std::size_t groups,
    const Group &group,const std::function<bool(Point2d)> &eligible) {
    std::vector<std::optional<Point2d>> selected(groups);
    std::vector<float> strength(groups,-std::numeric_limits<float>::infinity());
    const auto peak = visit_native_harris_maxima(image,config,maximum_original_image_pixels,[&](Point2d p,float value) {
        const auto cell = group(p);
        if (!cell)
            return;
        if (*cell>=groups)
            throw std::invalid_argument("Native fitted witness group is out of bounds");
        if (stronger_native_corner(p,value,selected[*cell],strength[*cell]) && (!eligible || eligible(p))) {
            strength[*cell] = value;
            selected[*cell] = p;
        }
    });
    apply_native_harris_floor(config,peak,strength,selected);
    return selected;
}
} // namespace
std::vector<std::optional<Point2d>> detail::native_harris_queries(
    const RgbImage &image, const NativeImageGeometryConfig &config,
    const std::function<bool(Point2d)> &eligible) {
    return native_harris_grouped(image,config,config.columns*config.rows,[&](Point2d p) {
        return std::optional(native_harris_cell(image,config,p));
    },eligible);
}
std::vector<std::optional<Point2d>> detail::native_grouped_harris_queries(
    const RgbImage &image,const NativeImageGeometryConfig &config,std::size_t groups,
    const std::function<std::optional<std::size_t>(Point2d)> &group) {
    if (groups > 16384 || !group)
        throw std::invalid_argument("Invalid bounded native witness plan");
    if (!groups)
        return {};
    return native_harris_grouped(image,config,groups,group,{});
}
std::vector<std::vector<std::optional<Point2d>>> detail::native_overlap_harris_queries(
    const RgbImage &image,const NativeImageGeometryConfig &config,
    std::span<const std::function<bool(Point2d)>> eligible) {
    validate_config(config);
    if (eligible.empty() || eligible.size()>15)
        throw std::invalid_argument("Invalid native Harris overlap count");
    const auto cells = config.columns*config.rows;
    std::vector<std::vector<std::optional<Point2d>>> selected(eligible.size());
    std::vector<std::vector<float>> strength(eligible.size());
    for (std::size_t target=0;target<eligible.size();++target)
        if (eligible[target]) {
            selected[target].resize(cells);
            strength[target].resize(cells,-std::numeric_limits<float>::infinity());
        }
    const auto peak = visit_native_harris_maxima(image,config,maximum_resampling_source_pixels,[&](Point2d p,float value) {
        const auto cell = native_harris_cell(image,config,p);
        for (std::size_t target=0;target<eligible.size();++target)
            if (eligible[target] && stronger_native_corner(p,value,selected[target][cell],strength[target][cell]) &&
                eligible[target](p)) {
                selected[target][cell] = p;
                strength[target][cell] = value;
            }
    });
    for (std::size_t target=0;target<eligible.size();++target)
        apply_native_harris_floor(config,peak,strength[target],selected[target]);
    return selected;
}
void validate_native_image_geometry_config(const NativeImageGeometryConfig &config) { validate_config(config); }
std::vector<NativeGeometryObservation> measure_native_pair_points(const RgbImage &source,
                                                                  const RgbImage &target, const Homography &h,
                                                                  std::span<const Point2d> locations,
                                                                  const NativeImageGeometryConfig &c) {
    return measure_native_pair_points(source, target, h, locations, c, nullptr, nullptr);
}
std::vector<NativeGeometryObservation>
measure_native_pair_points(const RgbImage &source, const RgbImage &target, const Homography &h,
                           std::span<const Point2d> locations, const NativeImageGeometryConfig &c,
                           const LocalDeformation *source_field, const LocalDeformation *target_field,
                           std::optional<std::size_t> channel) {
    validate_config(c);
    if (channel && c.channel && channel != c.channel)
        throw std::invalid_argument("Conflicting native correspondence channel policies");
    if (!channel)
        channel = c.channel;
    if (channel && *channel >= 3)
        throw std::invalid_argument("Invalid native correspondence colour channel");
    if (locations.empty() || locations.size() > 4096)
        throw std::invalid_argument("Native point-query work budget exceeded");
    for (const auto *image : {&source, &target}) {
        const auto area = checked_area(image->width, image->height);
        if (image->width < 2 || image->height < 2 || area > 32'000'000 || image->pixels.size() != 3 * area)
            throw std::invalid_argument("Native point-query RGB input is invalid");
    }
    const auto inverse = invert_homography(h);
    if (!inverse)
        throw std::invalid_argument("Singular native point-query geometry");
    for (const auto *field : {source_field, target_field})
        if (field)
            (void)local_displacement(*field, {.5, .5});
    const auto forward = [&](Point2d p) {
        if (!source_field && !target_field)
            return project(h, p);
        return map_deformed_pair(h, {source.width, source.height, source_field},
                                {target.width, target.height, target_field, c.maximum_inverse_iterations}, p);
    };
    const auto backward = [&](Point2d p) {
        if (!source_field && !target_field)
            return project(*inverse, p);
        return map_deformed_pair(*inverse, {target.width, target.height, target_field},
                                {source.width, source.height, source_field, c.maximum_inverse_iterations}, p);
    };
    return measure_native_mapped_points(source,target,locations,forward,backward,c,channel,
        c.sampling == NativePatchSampling::common_footprint ? std::optional<Homography>(h) : std::nullopt);
}
namespace {
struct NativeMappedQueryRef {
    Point2d source;
    const NativeCoordinateMap &forward, &backward;
};
template<class Query>
std::vector<NativeGeometryObservation> measure_native_mapped_impl(
    const RgbImage &source,const RgbImage &target,std::size_t count,const Query &query,
    const NativeImageGeometryConfig &c,std::optional<std::size_t> channel,
    std::optional<Homography> frozen_reference) {
    validate_config(c);
    const bool common = c.sampling == NativePatchSampling::common_footprint;
    if (common != frozen_reference.has_value() || c.query_placement != NativeQueryPlacement::grid_centres)
        throw std::invalid_argument("Explicit mapped queries require an explicit frozen reference in footprint mode and no automatic query selection");
    const auto inverse_reference = frozen_reference ? invert_homography(*frozen_reference) : std::nullopt;
    if (common && !inverse_reference) throw std::invalid_argument("Singular mapped-query sampling reference");
    auto descriptor_domain = c;
    descriptor_domain.patch_radius += descriptor_border(c);
    if(!count || count>4096 ||
       (channel && c.channel && channel!=c.channel))
        throw std::invalid_argument("Invalid mapped native operator/maps/queries");
    if(!channel) channel=c.channel;
    if(channel && *channel>=3) throw std::invalid_argument("Invalid mapped native RGB channel");
    for(const auto*image:{&source,&target}) {
        const auto area=checked_area(image->width,image->height);
        if(image->width<2 || image->height<2 || area>32'000'000 || image->pixels.size()!=3*area)
            throw std::invalid_argument("Invalid mapped native original RGB input");
    }
    const auto a = native_intensity(source, channel), b = native_intensity(target, channel);
    std::vector<NativeGeometryObservation> result;
    result.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto [location,forward,backward] = query(i);
        if (!forward || !backward)
            throw std::invalid_argument("Missing per-query native transfer");
        NativeGeometryObservation o;
        o.cell = i;
        o.target = 1;
        o.source_point = location;
        if (!std::isfinite(o.source_point.x) || !std::isfinite(o.source_point.y) ||
            std::abs(o.source_point.x) > 1e9 || std::abs(o.source_point.y) > 1e9)
            throw std::invalid_argument("Nonfinite or unbounded native source query");
        bool unproved_sampling = false;
        const auto measure = [&]() {
            const auto predicted = forward(o.source_point);
            const auto footprint = common ? footprint_at(*frozen_reference, o.source_point) : NativeFootprintPair{};
            const auto patch = common ? footprint_source_patch(a, o.source_point, footprint, c, unproved_sampling)
                                      : source_patch(a, o.source_point, c);
            if (!patch) {
                o.status = "source_patch_outside";
                return;
            }
            o.source_stddev = patch->deviation;
            if (o.source_stddev < c.minimum_stddev) {
                o.status = "source_low_texture";
                return;
            }
            o.corner_fraction = patch->corner;
            if (o.corner_fraction < c.minimum_corner_fraction) {
                o.status = "source_aperture";
                return;
            }
            if (!predicted) {
                o.status = "model_pole";
                return;
            }
            o.predicted = *predicted;
            auto points = common ? mapped_patch_points(o.source_point, forward, descriptor_domain, b, 1, &footprint.source_basis)
                                 : mapped_patch_points(o.source_point, forward, c, b);
            std::optional<NativeFilteredRegion> target_region;
            NativeTranslationDomain forward_domain;
            if (common && points) {
                target_region = footprint_target(b, footprint, *points, c, unproved_sampling,&forward_domain);
                if (!target_region) points.reset();
            }
            if (!points) {
                o.status = "target_search_footprint_outside";
                return;
            }
            o.eligible = true;
            const auto found = search(*patch, common ? target_region->image : b, *points, c,8,common?&forward_domain:nullptr);
            if(c.search_support==NativeSearchSupport::acquired_translations)o.forward_search_domain=found.domain;
            if (std::isfinite(found.predicted))
                o.predicted_distance = std::sqrt(found.predicted);
            if (found.available) {
                o.best_distance = std::sqrt(found.best);
                if (std::isfinite(found.second))
                    o.second_distance = std::sqrt(found.second);
                o.matched = {o.predicted.x + found.shift.x, o.predicted.y + found.shift.y};
                o.forward_drift = std::hypot(found.shift.x, found.shift.y);
            }
            if (!found.available || o.best_distance > c.maximum_patch_distance) {
                o.status = "patch_mismatch_or_low_target_texture";
                return;
            }
            if (!found.unique) {
                o.status = "ambiguous_local_match";
                return;
            }
            if (found.boundary) {
                o.status = found.acquisition_boundary?"native_acquired_search_boundary":"native_search_exhausted";
                return;
            }
            const auto reverse_footprint = common ? footprint_at(*inverse_reference, o.matched) : NativeFootprintPair{};
            const auto target_patch = common ? footprint_source_patch(b, o.matched, reverse_footprint, c, unproved_sampling)
                                            : source_patch(b, o.matched, c);
            const auto returned_prediction = backward(o.matched);
            auto reverse_points = common ? mapped_patch_points(o.matched, backward, descriptor_domain, a, 1, &reverse_footprint.source_basis)
                                         : mapped_patch_points(o.matched, backward, c, a);
            std::optional<NativeFilteredRegion> reverse_region;
            NativeTranslationDomain backward_domain;
            if (common && target_patch && reverse_points) {
                reverse_region = footprint_target(a, reverse_footprint, *reverse_points, c, unproved_sampling,&backward_domain,true);
                if (!reverse_region) reverse_points.reset();
            }
            if (!target_patch || target_patch->deviation < c.minimum_stddev ||
                target_patch->corner < c.minimum_corner_fraction || !returned_prediction || !reverse_points) {
                o.status = "reverse_patch_unobservable";
                return;
            }
            const auto reverse = search(*target_patch, common ? reverse_region->image : a, *reverse_points, c,8,common?&backward_domain:nullptr);
            if(c.search_support==NativeSearchSupport::acquired_translations)o.backward_search_domain=reverse.domain;
            if (reverse.available) {
                o.backward_distance = std::sqrt(reverse.best);
                o.returned = {returned_prediction->x + reverse.shift.x,
                              returned_prediction->y + reverse.shift.y};
                o.roundtrip = std::hypot(o.returned.x - o.source_point.x, o.returned.y - o.source_point.y);
                o.backward_drift = std::hypot(reverse.shift.x, reverse.shift.y);
                o.symmetric_drift = std::max(o.forward_drift, o.backward_drift);
            }
            if (!reverse.available || o.backward_distance > c.maximum_patch_distance || !reverse.unique ||
                reverse.boundary) {
                o.status = reverse.available&&o.backward_distance<=c.maximum_patch_distance&&reverse.unique&&reverse.acquisition_boundary?
                    "reverse_acquired_search_boundary":"reverse_match_failed_or_ambiguous";
                return;
            }
            if (o.roundtrip > c.maximum_roundtrip) {
                o.status = "native_roundtrip_failed";
                return;
            }
            o.match_valid = true;
            o.status =
                o.symmetric_drift > c.maximum_p95_drift ? "native_drift_exceeded" : "native_match_measured";
        };
        measure();
        if (unproved_sampling) {
            o.match_valid = false;
            o.status = "native_sampling_work_or_metric_unproved";
        }
        result.push_back(o);
    }
    return result;
}
} // namespace

std::vector<NativeGeometryObservation>
measure_native_mapped_points(const RgbImage &source,const RgbImage &target,
                              std::span<const Point2d> locations,
                              const NativeCoordinateMap &forward,const NativeCoordinateMap &backward,
                              const NativeImageGeometryConfig &config,std::optional<std::size_t> channel,
                              std::optional<Homography> frozen_reference) {
    return measure_native_mapped_impl(source,target,locations.size(),[&](std::size_t i) {
        return NativeMappedQueryRef{locations[i],forward,backward};
    },config,channel,frozen_reference);
}
std::vector<NativeGeometryObservation> measure_native_mapped_queries(
    const RgbImage &source,const RgbImage &target,std::span<const NativeMappedPointQuery> queries,
    const NativeImageGeometryConfig &config,std::optional<std::size_t> channel,
    std::optional<Homography> frozen_reference) {
    return measure_native_mapped_impl(source,target,queries.size(),[&](std::size_t i) {
        return NativeMappedQueryRef{queries[i].source,queries[i].forward,queries[i].backward};
    },config,channel,frozen_reference);
}
namespace {
double sweep_dot(Direction3d a, Direction3d b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
struct SweepMinimum {
    Point2d target{};
    Direction3d base{};
    double inverse = 0, score = infinity;
    std::string_view status = "unobserved_depth";
};
SweepMinimum inverse_depth_minimum(const FloatImage &source, const FloatImage &target,
                                   const RotationCamera &a, const RotationCamera &b,
                                   Direction3d centre_delta, Point2d query, InverseDepthRange range,
                                   const Homography &chart, const NativeImageGeometryConfig &config) {
    SweepMinimum result;
    const auto footprint = footprint_at(chart,query);
    bool unresolved = false;
    const auto patch = footprint_source_patch(source,query,footprint,config,unresolved);
    if (!patch || patch->deviation < config.minimum_stddev || patch->corner < config.minimum_corner_fraction) {
        result.status = unresolved ? "sweep_sampling_unproved" : "sweep_source_unusable";
        return result;
    }
    const auto axis = a.optical_axis();
    const auto ray = [&](Point2d p) -> std::optional<Direction3d> {
        const auto d = a.original_direction(p);
        if (!d)
            return {};
        const auto z = sweep_dot(axis,*d);
        if (!(z > 0))
            return {};
        return Direction3d{d->x/z,d->y/z,d->z/z};
    };
    const auto base = ray(query);
    if (!base)
        return result;
    result.base = *base;
    const auto project_ray = [&](Direction3d direction, double rho) {
        const Direction3d p{direction.x+rho*centre_delta.x,direction.y+rho*centre_delta.y,
                            direction.z+rho*centre_delta.z};
        return std::hypot(p.x,p.y,p.z)>1e-12 ? b.original_coordinate(p) : std::nullopt;
    };

    const auto border = descriptor_border(config);
    const int radius = int(config.patch_radius+border);
    const auto side = std::size_t(2*radius+1), output_side = 2*config.patch_radius+1;
    std::vector<Direction3d> rays;
    rays.reserve(side*side);
    const auto &s = footprint.source_basis;
    for (int y = -radius; y <= radius; ++y)
        for (int x = -radius; x <= radius; ++x) {
            const auto d = ray({query.x+s[0]*x+s[1]*y,query.y+s[2]*x+s[3]*y});
            if (!d)
                return result;
            rays.push_back(*d);
        }
    std::vector<double> raw(rays.size()), horizontal(side*output_side), values(patch->values.size());
    const auto evaluate = [&](double rho) {
        SweepMinimum candidate;
        candidate.inverse = rho;
        const auto p = project_ray(*base,rho);
        if (!p)
            return candidate;
        candidate.target = *p;
        for (std::size_t i = 0; i < rays.size(); ++i) {
            const auto q = project_ray(rays[i],rho);
            if (!q)
                return candidate;
            raw[i] = interpolate(target,*q);
            if (!std::isfinite(raw[i]))
                return candidate;
        }
        // This sweep proposes depth on the frozen Gaussian sample lattice.
        // The separate native audit later integrates the target footprint.
        project_descriptor(*patch,raw,side,horizontal,values);
        const auto mean = std::accumulate(values.begin(),values.end(),0.)/values.size();
        double variance = 0;
        for (const auto value : values)
            variance += (value-mean)*(value-mean);
        if (variance < config.minimum_stddev*config.minimum_stddev*values.size())
            return candidate;
        const auto scale = 1/std::sqrt(variance);
        candidate.score = 0;
        for (std::size_t i = 0; i < values.size(); ++i) {
            const auto residual = (values[i]-mean)*scale-patch->values[i];
            candidate.score += residual*residual;
        }
        return candidate;
    };
    constexpr std::size_t intervals = 64;
    const auto step = (range.near-range.far)/intervals;
    std::array<SweepMinimum,intervals+1> grid;
    for (std::size_t i = 0; i <= intervals; ++i)
        grid[i] = evaluate(i == intervals ? range.near : range.far+i*step);
    const auto first = std::ranges::find_if(grid,[](const auto &v){ return std::isfinite(v.score); });
    if (first == grid.end())
        return result;
    const auto last = std::ranges::find_if(grid | std::views::reverse,
        [](const auto &v){ return std::isfinite(v.score); });
    if (std::hypot(first->target.x-last->target.x,first->target.y-last->target.y) < config.maximum_p95_drift) {
        result.status = "depth_parallax_unobservable";
        return result;
    }

    struct Basin { SweepMinimum v; bool boundary; double coarse_gap; };
    std::vector<Basin> basins;
    for (std::size_t i = 0; i <= intervals; ++i) {
        const auto &v = grid[i];
        if (!std::isfinite(v.score) || (i && grid[i-1].score < v.score) ||
            (i < intervals && grid[i+1].score < v.score))
            continue;
        const bool boundary = i == 0 || i == intervals || !std::isfinite(grid[i-1].score) ||
                              !std::isfinite(grid[i+1].score);
        Basin basin{v,boundary,infinity};
        if (!boundary) {
            const auto [low,high] = std::pair{grid[i-1].inverse,grid[i+1].inverse};
            basin.coarse_gap = std::max(std::hypot(grid[i-1].target.x-v.target.x,grid[i-1].target.y-v.target.y),
                                       std::hypot(grid[i+1].target.x-v.target.x,grid[i+1].target.y-v.target.y));
            double delta = .5*step;
            for (unsigned round = 0; round < 10; ++round, delta *= .5) {
                const auto a = evaluate(std::max(low,basin.v.inverse-delta));
                const auto b = evaluate(std::min(high,basin.v.inverse+delta));
                if (a.score < basin.v.score)
                    basin.v = a;
                if (b.score < basin.v.score)
                    basin.v = b;
            }
        }
        basins.push_back(basin);
    }
    const auto best = std::ranges::min_element(basins,{},[](const auto &x){ return x.v.score; });
    if (best == basins.end())
        return result;
    result = best->v;
    result.base = *base;
    if (best->boundary) {
        result.status = "depth_search_boundary";
        return result;
    }
    if (best->coarse_gap > config.maximum_p95_drift) {
        result.status = "depth_search_resolution_unproved";
        return result;
    }
    if (result.score > config.maximum_patch_distance*config.maximum_patch_distance) {
        result.status = "depth_rgb_mismatch";
        return result;
    }
    for (const auto &other : basins)
        if (std::hypot(other.v.target.x-result.target.x,other.v.target.y-result.target.y) >= 1.5 &&
            (other.v.score <= result.score+1e-8 ||
             result.score > config.uniqueness_ratio*config.uniqueness_ratio*other.v.score)) {
            result.status = "depth_ambiguous";
            return result;
        }
    result.status = "depth_minimum";
    return result;
}
} // namespace

std::vector<SceneDepthSweepObservation> sweep_scene_depth(
    const RgbImage &source, const RgbImage &target,
    const RotationCamera &a, const RotationCamera &b,
    Direction3d ca, Direction3d cb, InverseDepthRange source_range, InverseDepthRange target_range,
    const Homography &chart, std::span<const Point2d> locations, const NativeImageGeometryConfig &config) {
    validate_native_image_geometry_config(config);
    const auto inverse = invert_homography(chart);
    const auto valid_range = [](InverseDepthRange r) {
        return r.far > 0 && r.near > r.far && std::isfinite(r.near) &&
               std::isfinite(1/r.far);
    };
    if (config.sampling != NativePatchSampling::common_footprint ||
        config.descriptor != NativePatchDescriptor::gaussian_grid || !inverse ||
        !valid_range(source_range) || !valid_range(target_range) || locations.size() > 2048 ||
        source.width != a.intrinsics().width || source.height != a.intrinsics().height ||
        target.width != b.intrinsics().width || target.height != b.intrinsics().height ||
        !std::isfinite(std::hypot(ca.x-cb.x,ca.y-cb.y,ca.z-cb.z)))
        throw std::invalid_argument("Invalid finite-bound scene depth sweep");
    std::vector<SceneDepthSweepObservation> out;
    if (locations.empty())
        return out;
    const auto first = native_intensity(source,config.channel), second = native_intensity(target,config.channel);
    for (const auto p : locations) {
        SceneDepthSweepObservation row;
        row.source = p;
        const auto forward = inverse_depth_minimum(first,second,a,b,{ca.x-cb.x,ca.y-cb.y,ca.z-cb.z},
                                                    p,source_range,chart,config);
        row.status = forward.status;
        if (std::isfinite(forward.score)) {
            row.target = forward.target;
            row.inverse_depth = forward.inverse;
            row.forward_distance = std::sqrt(forward.score);
        }
        if (forward.status == "depth_minimum") {
            const auto reverse = inverse_depth_minimum(second,first,b,a,{cb.x-ca.x,cb.y-ca.y,cb.z-ca.z},
                                                        row.target,target_range,*inverse,config);
            if (std::isfinite(reverse.score))
                row.reverse_distance = std::sqrt(reverse.score);
            row.status = "depth_reciprocal_unconfirmed";
            if (reverse.status == "depth_minimum") {
                row.roundtrip = std::hypot(reverse.target.x-p.x,reverse.target.y-p.y);
                if (row.roundtrip <= config.maximum_roundtrip) {
                    const Direction3d world{ca.x+forward.base.x/forward.inverse,ca.y+forward.base.y/forward.inverse,
                                            ca.z+forward.base.z/forward.inverse};
                    if (std::isfinite(std::hypot(world.x,world.y,world.z))) {
                        row.landmark = world;
                        row.status = "depth_reciprocal_confirmed";
                    }
                }
            }
        }
        out.push_back(std::move(row));
    }
    return out;
}

std::vector<NativeBorderObservation>
measure_native_border_points(const RgbImage &source, const RgbImage &target, const Homography &h,
                             std::span<const Point2d> locations, const NativeImageGeometryConfig &c,
                             std::size_t window_radius, const NativeBorderSearch &search_options) {
    return measure_native_border_points(source, target, h, locations, c, window_radius, search_options,
                                        nullptr, nullptr);
}
std::vector<NativeBorderObservation>
measure_native_border_points(const RgbImage &source, const RgbImage &target, const Homography &h,
                             std::span<const Point2d> locations, const NativeImageGeometryConfig &c,
                             std::size_t window_radius, const NativeBorderSearch &search_options,
                             const LocalDeformation *source_field, const LocalDeformation *target_field) {
    validate_config(c);
    if(c.sampling!=NativePatchSampling::point)
        throw std::invalid_argument("Border fitting has no frozen common-footprint reference; use fixed audit");
    auto fitting = c;
    fitting.search_radius = search_options.radius ? search_options.radius : c.search_radius;
    if (fitting.search_radius < 2 || fitting.search_radius > 24)
        throw std::invalid_argument("Invalid extended native fitting search budget");
    const auto margin = search_options.complete_window_support ? fitting.search_radius : 0;
    if (locations.empty() || locations.size() > 1024 || window_radius < c.patch_radius || window_radius > 12)
        throw std::invalid_argument("Invalid native border-query work budget");
    for (const auto *image : {&source, &target}) {
        const auto area = checked_area(image->width, image->height);
        if (image->width < 2 || image->height < 2 || area > 32'000'000 || image->pixels.size() != 3 * area)
            throw std::invalid_argument("Invalid native border-query RGB input");
    }
    const auto inverse = invert_homography(h);
    if (!inverse)
        throw std::invalid_argument("Singular native border-query geometry");
    for (const auto *field : {source_field, target_field})
        if (field)
            (void)local_displacement(*field, {.5, .5});
    const bool deformed = source_field || target_field;
    const auto forward = [&](Point2d p) {
        return deformed ? map_deformed_pair(h, {source.width, source.height, source_field},
                                            {target.width, target.height, target_field, c.maximum_inverse_iterations}, p)
                        : project(h, p);
    };
    const auto backward = [&](Point2d p) {
        return deformed ? map_deformed_pair(*inverse, {target.width, target.height, target_field},
                                            {source.width, source.height, source_field, c.maximum_inverse_iterations}, p)
                        : project(*inverse, p);
    };
    const auto a = native_intensity(source, c.channel), b = native_intensity(target, c.channel);
    const auto minimum_samples = (2 * c.patch_radius + 1) * (2 * c.patch_radius + 1);
    std::vector<NativeBorderObservation> result;
    result.reserve(locations.size());
    for (std::size_t i = 0; i < locations.size(); ++i) {
        NativeBorderObservation row;
        row.window_radius = window_radius;
        row.fitting_search_radius = fitting.search_radius;
        row.complete_search_support = search_options.complete_window_support;
        auto &o = row.point;
        o.cell = i;
        o.target = 1;
        o.source_point = locations[i];
        if (!std::isfinite(o.source_point.x) || !std::isfinite(o.source_point.y) ||
            std::abs(o.source_point.x) > 1e9 || std::abs(o.source_point.y) > 1e9)
            throw std::invalid_argument("Nonfinite native border source query");
        const auto measure = [&] {
            if (!inside_centres(a, o.source_point)) {
                o.status = "source_centre_unobserved";
                return;
            }
            const auto predicted = forward(o.source_point);
            if (!predicted) {
                o.status = deformed ? "deformed_border_mapping_unproved" : "model_pole";
                return;
            }
            o.predicted = *predicted;
            auto support = deformed ? deformed_border_support(a, b, o.source_point, h, source_field, forward,
                                                              window_radius, margin)
                                    : border_support(a, b, o.source_point, h, window_radius, margin);
            row.forward_offsets = support.offsets;
            if (support.mapping_unproved) {
                o.status = "deformed_border_mapping_unproved";
                return;
            }
            if (support.offsets.size() < minimum_samples) {
                o.status = "insufficient_common_border_support";
                return;
            }
            const auto patch = source_patch_offsets(a, o.source_point, support.offsets);
            if (!patch)
                throw std::logic_error("Frozen source border support contains missing pixels");
            o.source_stddev = patch->deviation;
            o.corner_fraction = patch->corner;
            if (o.source_stddev < c.minimum_stddev) {
                o.status = "source_low_texture";
                return;
            }
            if (o.corner_fraction < c.minimum_corner_fraction) {
                o.status = "source_aperture";
                return;
            }
            o.eligible = true;
            const auto found = search(*patch, b, support.warped, fitting, 24);
            if (std::isfinite(found.predicted))
                o.predicted_distance = std::sqrt(found.predicted);
            if (found.available) {
                o.best_distance = std::sqrt(found.best);
                if (std::isfinite(found.second))
                    o.second_distance = std::sqrt(found.second);
                o.matched = {o.predicted.x + found.shift.x, o.predicted.y + found.shift.y};
                o.forward_drift = std::hypot(found.shift.x, found.shift.y);
            }
            if (!found.available || o.best_distance > c.maximum_patch_distance) {
                o.status = "patch_mismatch_or_low_target_texture";
                return;
            }
            if (!found.unique) {
                o.status = "ambiguous_local_match";
                return;
            }
            if (found.boundary) {
                o.status = "native_search_exhausted";
                return;
            }
            if (!inside_centres(b, o.matched)) {
                o.status = "matched_centre_unobserved";
                return;
            }
            auto backwards = deformed ? deformed_border_support(b, a, o.matched, *inverse, target_field,
                                                                backward, window_radius, margin)
                                      : border_support(b, a, o.matched, *inverse, window_radius, margin);
            row.reverse_offsets = backwards.offsets;
            if (backwards.mapping_unproved) {
                o.status = "deformed_border_mapping_unproved";
                return;
            }
            const auto returned_prediction = backward(o.matched);
            if (!returned_prediction || backwards.offsets.size() < minimum_samples) {
                o.status = "insufficient_reverse_border_support";
                return;
            }
            const auto target_patch = source_patch_offsets(b, o.matched, backwards.offsets);
            if (!target_patch || target_patch->deviation < c.minimum_stddev ||
                target_patch->corner < c.minimum_corner_fraction) {
                o.status = "reverse_patch_unobservable";
                return;
            }
            const auto reverse = search(*target_patch, a, backwards.warped, fitting, 24);
            if (reverse.available) {
                o.backward_distance = std::sqrt(reverse.best);
                o.returned = {returned_prediction->x + reverse.shift.x,
                              returned_prediction->y + reverse.shift.y};
                o.roundtrip = std::hypot(o.returned.x - o.source_point.x, o.returned.y - o.source_point.y);
                o.backward_drift = std::hypot(reverse.shift.x, reverse.shift.y);
                o.symmetric_drift = std::max(o.forward_drift, o.backward_drift);
            }
            if (!reverse.available || o.backward_distance > c.maximum_patch_distance || !reverse.unique ||
                reverse.boundary) {
                o.status = "reverse_match_failed_or_ambiguous";
                return;
            }
            if (!inside_centres(a, o.returned)) {
                o.status = "returned_centre_unobserved";
                return;
            }
            if (o.roundtrip > c.maximum_roundtrip) {
                o.status = "native_roundtrip_failed";
                return;
            }
            o.match_valid = true;
            o.status = o.symmetric_drift > c.maximum_p95_drift ? "native_drift_exceeded"
                                                               : "native_border_match_measured";
        };
        measure();
        result.push_back(std::move(row));
    }
    return result;
}
NativeImageGeometryAudit audit_native_image_geometry(
    std::span<const RgbImage> images, std::span<const Homography> poses,
    std::span<const NativeGeometryPair> input_pairs, const NativeImageGeometryConfig &input_config,
    const std::function<void(std::size_t, std::size_t)> &progress,
    std::span<const std::optional<LocalDeformation>> deformations, std::span<const ForwardSourceMesh> meshes,
    std::span<const Homography> sampling_reference, std::span<const RotationCamera> cameras,
    std::span<const ProjectiveLensSource> projective_lenses) {
    const auto c = input_config;
    validate_config(c);
    auto descriptor_domain = c;
    if (c.descriptor == NativePatchDescriptor::gaussian_grid)
        descriptor_domain.patch_radius += detail::native_descriptor_filter_radius;
    else if (c.descriptor == NativePatchDescriptor::colour_window_means)
        descriptor_domain.patch_radius += c.colour_window_radius;
    if (images.size() < 2 || images.size() > 15 || poses.size() != images.size() || input_pairs.empty() ||
        input_pairs.size() > images.size() * (images.size() - 1) / 2 ||
        input_pairs.size() * 2 * c.columns * c.rows > 200'000)
        throw std::invalid_argument("Invalid native image-geometry input budget");
    const std::vector<NativeGeometryPair> pairs(input_pairs.begin(),input_pairs.end());
    if (!deformations.empty() && deformations.size() != images.size())
        throw std::invalid_argument("Native image-geometry deformation slots differ");
    if(!meshes.empty()) {
        if(meshes.size()!=images.size() || std::any_of(deformations.begin(),deformations.end(),[](const auto&d){return d.has_value();}))
            throw std::invalid_argument("Native mesh audit requires one unambiguous map per original image");
        for(std::size_t f=0;f<images.size();++f)
            if(!meshes[f].certificate().injective || meshes[f].width()!=images[f].width || meshes[f].height()!=images[f].height)
                throw std::invalid_argument("Native mesh audit source dimensions/certificate differ");
    }
    if (!cameras.empty()) {
        if (!meshes.empty() ||
            std::any_of(deformations.begin(), deformations.end(),
                        [](const auto &d) { return d && !certify_rotation_sensor_field(*d); }) ||
            !rotation_camera_pose_context_matches(cameras, poses))
            throw std::invalid_argument(
                "Camera native audit needs one consistent physical source map per original");
        for (std::size_t f = 0; f < images.size(); ++f) {
            const auto &k = cameras[f].intrinsics();
            if (k.width != images[f].width || k.height != images[f].height)
                throw std::invalid_argument("Camera audit sensor and original RGB dimensions differ");
        }
    }
    if (!projective_lenses.empty()) {
        if (projective_lenses.size()!=images.size() || !cameras.empty() || !meshes.empty() || !deformations.empty())
            throw std::invalid_argument("Projective lens audit needs one unambiguous source map");
        for (std::size_t f=0;f<images.size();++f)
            if(projective_lenses[f].width()!=images[f].width || projective_lenses[f].height()!=images[f].height ||
               projective_lenses[f].homography()!=poses[f] || !projective_lenses[f].certificate().injective)
                throw std::invalid_argument("Projective lens native source/context is unproved");
    }
    NativeImageGeometryAudit out;
    out.columns = c.columns;
    out.rows = c.rows;
    out.configuration = c;
    out.original_poses.assign(poses.begin(), poses.end());
    if(c.sampling==NativePatchSampling::common_footprint) {
        if(!sampling_reference.empty() && sampling_reference.size()!=poses.size())
            throw std::invalid_argument("Native sampling reference slots differ");
        const auto reference=sampling_reference.empty()?poses:sampling_reference;
        out.sampling_reference_poses.assign(reference.begin(),reference.end());
        for(const auto&h:out.sampling_reference_poses)if(!invert_homography(h))
            throw std::invalid_argument("Singular frozen native sampling reference");
    } else if(!sampling_reference.empty())throw std::invalid_argument("Point audit has no footprint sampling reference");
    out.source_meshes.assign(meshes.begin(), meshes.end());
    out.source_cameras.assign(cameras.begin(), cameras.end());
    for (const auto &camera : cameras)
        out.source_camera_fingerprints.push_back(rotation_camera_fingerprint(camera));
    out.source_projective_lenses.assign(projective_lenses.begin(),projective_lenses.end());
    for(const auto &source:projective_lenses)out.source_projective_lens_fingerprints.push_back(projective_lens_fingerprint(source));
    for (const auto &field : deformations)
        if (field)
            (void)local_displacement(*field, {.5, .5});
    if (std::any_of(deformations.begin(), deformations.end(), [](const auto &f) { return f.has_value(); }))
        out.source_deformations.assign(deformations.begin(), deformations.end());
    std::vector<Homography> snapshot(poses.begin(), poses.end()), inverse;
    for (const auto &h : snapshot) {
        const auto inv = invert_homography(h);
        if (!inv)
            throw std::invalid_argument("Invalid native image-geometry pose");
        inverse.push_back(*inv);
    }
    std::vector<std::vector<std::optional<Point2d>>> queries;
    for (const auto &image : images) {
        const auto area = checked_area(image.width, image.height);
        if (image.width < 2 || image.height < 2 || area > maximum_original_image_pixels ||
            image.pixels.size() != 3 * area || area > maximum_original_series_pixels - out.original_pixels)
            throw std::invalid_argument("Native image-geometry RGB memory budget exceeded");
        out.original_pixels += area;
        out.original_sizes.push_back({image.width, image.height});
        out.original_fingerprints.push_back(rgb8_fingerprint(image));
        if (uses_source_harris_queries(c.query_placement))
            queries.push_back(detail::native_harris_queries(image, c));
    }
    std::vector<std::uint8_t> seen(images.size() * images.size());
    out.image_alignment_supported = true;
    std::vector<std::size_t> parent(images.size());
    std::iota(parent.begin(), parent.end(), 0);
    const auto root = [&](std::size_t p) {
        while (parent[p] != p)
            p = parent[p];
        return p;
    };
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        const auto pair = pairs[i];
        if (pair.first >= pair.second || pair.second >= images.size() ||
            seen[pair.first * images.size() + pair.second]++)
            throw std::invalid_argument("Invalid/duplicate native geometry pair");
        if (pair.required)
            parent[root(pair.first)] = root(pair.second);
        NativeGeometryPairAudit audit;
        audit.first = pair.first;
        audit.second = pair.second;
        audit.required = pair.required;
        const auto first_model = multiply_homographies(inverse[pair.second], snapshot[pair.first]);
        const auto second_model = first_model ? invert_homography(*first_model) : std::nullopt;
        if (!first_model || !second_model)
            throw std::invalid_argument("Native relative image pose is singular");
        std::array<Homography,2> sampling_models{*first_model,*second_model};
        const bool common=c.sampling==NativePatchSampling::common_footprint;
        if(common) {
            const auto inverse=invert_homography(out.sampling_reference_poses[pair.second]);
            const auto h=inverse?multiply_homographies(*inverse,out.sampling_reference_poses[pair.first]):std::nullopt;
            const auto back=h?invert_homography(*h):std::nullopt;
            if(!h || !back)throw std::invalid_argument("Invalid frozen pair sampling reference");
            sampling_models={*h,*back};
        }
        std::vector<double> drifts;
        std::optional<ProjectiveLensPair> lens_pair;
        if(!out.source_projective_lenses.empty())
            lens_pair.emplace(out.source_projective_lenses[pair.first],out.source_projective_lenses[pair.second]);
        // The audit retains only the two grayscale planes used by this pair.
        const auto &first_image = images[pair.first];
        const auto &second_image = images[pair.second];
        const std::array gray{
            audit_intensity_region(first_image, c.channel, 0, 0, first_image.width, first_image.height),
            audit_intensity_region(second_image, c.channel, 0, 0, second_image.width, second_image.height)};
        std::array<std::vector<Point2d>, 2> hulls;
        for (std::size_t direction = 0; direction < 2; ++direction) {
            const auto from = direction ? pair.second : pair.first, to = direction ? pair.first : pair.second;
            const auto &h = direction ? *second_model : *first_model;
            const auto &back = direction ? *first_model : *second_model;
            const auto *source_field = out.source_deformations.empty() || !out.source_deformations[from]
                                           ? nullptr
                                           : &*out.source_deformations[from];
            const auto *target_field = out.source_deformations.empty() || !out.source_deformations[to]
                                           ? nullptr
                                           : &*out.source_deformations[to];
            const bool nonlinear = source_field || target_field || !out.source_meshes.empty() ||
                                   !out.source_cameras.empty() || lens_pair.has_value();
            std::vector<std::uint8_t> bad(c.columns * c.rows);
            for (std::size_t y = 0; y < c.rows; ++y)
                for (std::size_t x = 0; x < c.columns; ++x) {
                    NativeGeometryObservation o;
                    o.pair = i;
                    o.cell = y * c.columns + x;
                    o.source = from;
                    o.target = to;
                    o.reverse = direction != 0;
                    o.source_point = {double(x + 1) * (images[from].width - 1) / (c.columns + 1),
                                      double(y + 1) * (images[from].height - 1) / (c.rows + 1)};
                    if (!queries.empty()) {
                        if (!queries[from][o.cell]) {
                            o.status = "source_no_harris_corner";
                            ++audit.planned;
                            out.observations.push_back(o);
                            continue;
                        }
                        o.source_point = *queries[from][o.cell];
                    }
                    bool unproved_mapping = false;
                    bool unproved_sampling = false;
                    bool outside_mesh_target = false;
                    bool outside_camera_target = false;
                    bool outside_projective_target = false;
                    const auto map = [&](const Homography &model, std::size_t a, std::size_t b,
                                         const LocalDeformation *fa, const LocalDeformation *fb, Point2d p) {
                        if (lens_pair) {
                            try {
                                const auto q=a==pair.first?lens_pair->forward(p):lens_pair->backward(p);
                                outside_projective_target|=!q.has_value();return q;
                            } catch(const std::runtime_error &) {
                                unproved_mapping=true;return std::optional<Point2d>{};
                            }
                        }
                        if (!out.source_cameras.empty()) {
                            if (fa || fb) {
                                bool inverse_unproved = false;
                                const auto q = map_rotation_sensor_pair(out.source_cameras[a], out.source_cameras[b],
                                                                         fa, fb, p, c.maximum_inverse_iterations,
                                                                         &inverse_unproved);
                                unproved_mapping |= inverse_unproved;
                                outside_camera_target |= !q && !inverse_unproved;
                                return q;
                            }
                            const auto ray = out.source_cameras[a].original_direction(p);
                            const auto q =
                                ray ? out.source_cameras[b].original_coordinate(*ray) : std::nullopt;
                            outside_camera_target |= !q.has_value();
                            return q;
                        }
                        if (!out.source_meshes.empty())
                            return map_audited_mesh(out.source_meshes[a], out.source_meshes[b], p,
                                c.maximum_inverse_iterations, unproved_mapping, outside_mesh_target);
                        const auto q = map_deformed_pair(model, {images[a].width, images[a].height, fa},
                                                         {images[b].width, images[b].height, fb, c.maximum_inverse_iterations}, p);
                        unproved_mapping |= !q.has_value();
                        return q;
                    };
                    const auto forward = [&](Point2d p) {
                        return map(h, from, to, source_field, target_field, p);
                    };
                    const auto backward = [&](Point2d p) {
                        return map(back, to, from, target_field, source_field, p);
                    };
                    const auto predicted = nonlinear ? forward(o.source_point) : project(h, o.source_point);
                    const auto footprint=common?footprint_at(sampling_models[direction],o.source_point):NativeFootprintPair{};
                    const auto patch = common?footprint_source_patch(gray[direction],o.source_point,footprint,c,unproved_sampling):source_patch(gray[direction], o.source_point, c);
                    if (!patch)
                        o.status = "source_patch_outside";
                    else if ((o.source_stddev = patch->deviation) < c.minimum_stddev)
                        o.status = "source_low_texture";
                    else if ((o.corner_fraction = patch->corner) < c.minimum_corner_fraction)
                        o.status = "source_aperture";
                    else if (!predicted)
                        o.status = outside_camera_target ? "outside_camera_target_support"
                                   : outside_mesh_target ? "outside_mesh_target_support"
                                                         : "model_pole";
                    else {
                        o.predicted = *predicted;
                        auto points = common?mapped_patch_points(o.source_point,forward,descriptor_domain,gray[1 - direction],1,&footprint.source_basis):nonlinear
                                                ? mapped_patch_points(o.source_point, forward, c, gray[1 - direction])
                                                : warped_points(o.source_point, h, c, gray[1 - direction]);
                        std::optional<NativeFilteredRegion> target_region;
                        NativeTranslationDomain forward_domain;
                        if(common && points) {
                            target_region=footprint_target(gray[1 - direction],footprint,*points,c,unproved_sampling,&forward_domain);
                            if(!target_region)points.reset();
                        }
                        if (!points)
                            o.status = "target_search_footprint_outside";
                        else {
                            o.eligible = true;
                            ++audit.eligible;
                            ++audit.eligible_direction[direction];
                            const auto found = search(*patch, common?target_region->image:gray[1 - direction], *points, c,8,common?&forward_domain:nullptr);
                            if(c.search_support==NativeSearchSupport::acquired_translations)o.forward_search_domain=found.domain;
                            if (std::isfinite(found.predicted))
                                o.predicted_distance = std::sqrt(found.predicted);
                            if (found.available) {
                                o.best_distance = std::sqrt(found.best);
                                if (std::isfinite(found.second))
                                    o.second_distance = std::sqrt(found.second);
                                o.matched = {o.predicted.x + found.shift.x, o.predicted.y + found.shift.y};
                                o.forward_drift = std::hypot(found.shift.x, found.shift.y);
                            }
                            if (!found.available || o.best_distance > c.maximum_patch_distance)
                                o.status = "patch_mismatch_or_low_target_texture";
                            else if (!found.unique)
                                o.status = "ambiguous_local_match";
                            else if (found.boundary)
                                o.status = found.acquisition_boundary?"native_acquired_search_boundary":"native_search_exhausted";
                            else {
                                const auto reverse_footprint=common?footprint_at(sampling_models[1-direction],o.matched):NativeFootprintPair{};
                                const auto target_patch = common?footprint_source_patch(gray[1 - direction],o.matched,reverse_footprint,c,unproved_sampling):source_patch(gray[1 - direction], o.matched, c);
                                const auto returned_prediction =
                                    nonlinear ? backward(o.matched) : project(back, o.matched);
                                auto reverse_points = common?mapped_patch_points(o.matched,backward,descriptor_domain,gray[direction],1,&reverse_footprint.source_basis):
                                    nonlinear ? mapped_patch_points(o.matched, backward, c, gray[direction])
                                              : warped_points(o.matched, back, c, gray[direction]);
                                std::optional<NativeFilteredRegion> reverse_region;
                                NativeTranslationDomain backward_domain;
                                if(common && target_patch && reverse_points) {
                                    reverse_region=footprint_target(gray[direction],reverse_footprint,*reverse_points,c,unproved_sampling,&backward_domain,true);
                                    if(!reverse_region)reverse_points.reset();
                                }
                                if (!target_patch || target_patch->deviation < c.minimum_stddev ||
                                    target_patch->corner < c.minimum_corner_fraction ||
                                    !returned_prediction || !reverse_points)
                                    o.status = "reverse_patch_unobservable";
                                else {
                                    const auto reverse =
                                        search(*target_patch, common?reverse_region->image:gray[direction], *reverse_points, c,8,common?&backward_domain:nullptr);
                                    if(c.search_support==NativeSearchSupport::acquired_translations)o.backward_search_domain=reverse.domain;
                                    if (reverse.available) {
                                        o.backward_distance = std::sqrt(reverse.best);
                                        o.returned = {returned_prediction->x + reverse.shift.x,
                                                      returned_prediction->y + reverse.shift.y};
                                        o.roundtrip = std::hypot(o.returned.x - o.source_point.x,
                                                                 o.returned.y - o.source_point.y);
                                        o.backward_drift = std::hypot(reverse.shift.x, reverse.shift.y);
                                        o.symmetric_drift = std::max(o.forward_drift, o.backward_drift);
                                    }
                                    if (!reverse.available ||
                                        o.backward_distance > c.maximum_patch_distance || !reverse.unique ||
                                        reverse.boundary)
                                        o.status = reverse.available&&o.backward_distance<=c.maximum_patch_distance&&reverse.unique&&reverse.acquisition_boundary?
                                            "reverse_acquired_search_boundary":"reverse_match_failed_or_ambiguous";
                                    else if (o.roundtrip > c.maximum_roundtrip)
                                        o.status = "native_roundtrip_failed";
                                    else {
                                        o.match_valid = true;
                                        ++audit.matched;
                                        ++audit.matched_direction[direction];
                                        drifts.push_back(o.symmetric_drift);
                                        hulls[direction].push_back(o.source_point);
                                        o.status = o.symmetric_drift > c.maximum_p95_drift
                                                       ? "native_drift_exceeded"
                                                       : "native_match_measured";
                                        audit.drift_exceeded += o.symmetric_drift > c.maximum_p95_drift;
                                    }
                                }
                            }
                            bad[o.cell] = !o.match_valid || o.symmetric_drift > c.maximum_p95_drift;
                        }
                    }
                    // No physical centre ray means no comparison exists. A
                    // reference-chart pole at that absent direction is not an
                    // unresolved sampler. Source-only statistics above stay frozen.
                    if (!out.source_cameras.empty() && !predicted) {
                        unproved_sampling = false;
                        o.status = "outside_camera_target_support";
                    }
                    // A certified mesh miss is outside the target acquisition.
                    // The frozen sampling chart may be singular there, but
                    // no target footprint is needed for an absent observation.
                    if (!predicted && outside_mesh_target && !unproved_mapping) {
                        unproved_sampling = false;
                        o.status = "outside_mesh_target_support";
                    }
                    if(lens_pair && !predicted && outside_projective_target && !unproved_mapping) {
                        unproved_sampling=false;o.status="outside_projective_lens_target_support";
                    }
                    if (unproved_mapping) {
                        ++audit.unproved_mappings;
                        o.status = "native_nonlinear_mapping_unproved";
                    }
                    ++audit.planned;
                    if(unproved_sampling) {
                        ++audit.unproved_sampling;
                        o.status="native_sampling_work_or_metric_unproved";
                    }
                    out.observations.push_back(o);
                }
            audit.largest_failure_cluster =
                std::max(audit.largest_failure_cluster, cluster(bad, c.columns, c.rows));
        }
        for (std::size_t d = 0; d < 2; ++d) {
            const auto s = d ? pair.second : pair.first;
            audit.hull_fraction[d] = hull_fraction(hulls[d], images[s].width, images[s].height);
        }
        finalize_pair_audit(audit, drifts, c);
        if ((pair.required || audit.assessable) && !audit.supported)
            out.image_alignment_supported = false;
        out.pairs.push_back(std::move(audit));
        if (progress)
            progress(i + 1, pairs.size());
    }
    out.required_graph_connected = true;
    for (std::size_t i = 1; i < images.size(); ++i)
        out.required_graph_connected &= root(i) == root(0);
    if (!out.required_graph_connected)
        out.reasons.push_back("missing_required_connected_graph");
    if (!out.image_alignment_supported)
        out.reasons.push_back("required_or_assessable_native_pair_failed");
    out.image_alignment_supported &= out.required_graph_connected;
    for (std::size_t i = 0; i < images.size(); ++i)
        if (rgb8_fingerprint(images[i]) != out.original_fingerprints[i])
            throw std::runtime_error("Original RGB changed during native geometry audit");
    if (!std::equal(poses.begin(), poses.end(), snapshot.begin()))
        throw std::runtime_error("Native poses changed during image audit");
    if(input_config!=c || !std::equal(input_pairs.begin(),input_pairs.end(),pairs.begin()))
        throw std::runtime_error("Native geometry audit configuration/required pairs changed during measurement");
    for(std::size_t f=0;f<meshes.size();++f)
        if(!same_source_mesh(out.source_meshes[f],meshes[f]))
            throw std::runtime_error("Native source meshes changed during image audit");
    if (!sampling_reference.empty() && !std::equal(sampling_reference.begin(), sampling_reference.end(),
                                                   out.sampling_reference_poses.begin()))
        throw std::runtime_error("Frozen native sampling reference changed during audit");
    if (!std::equal(cameras.begin(), cameras.end(), out.source_cameras.begin()))
        throw std::runtime_error("Native physical cameras changed during image audit");
    for(std::size_t f=0;f<projective_lenses.size();++f)
        if(projective_lens_fingerprint(projective_lenses[f])!=out.source_projective_lens_fingerprints[f])
            throw std::runtime_error("Native projective lens maps changed during image audit");
    for (std::size_t i = 0; i < deformations.size(); ++i) {
        const auto &before =
            out.source_deformations.empty() ? std::optional<LocalDeformation>{} : out.source_deformations[i];
        const auto &after = deformations[i];
        const auto same_points = [](const auto &a, const auto &b) {
            return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](auto p, auto q) {
                       return p.x == q.x && p.y == q.y;
                   });
        };
        if (before.has_value() != after.has_value() ||
            (before &&
             (before->radius != after->radius || before->lipschitz_bound != after->lipschitz_bound ||
              before->displacement_bound.x != after->displacement_bound.x ||
              before->displacement_bound.y != after->displacement_bound.y ||
              !same_points(before->centres, after->centres) ||
              !same_points(before->coefficients, after->coefficients))))
            throw std::runtime_error("Native nonlinear fields changed during image audit");
    }
    out.processing_completed = true;
    return out;
}
NativeWindowMeanSupplement audit_native_window_mean_supplement(std::span<const RgbImage> images,
                                                             const NativeImageGeometryAudit &primary) {
    auto config = primary.configuration;
    validate_config(config);
    const auto cells = config.columns * config.rows;
    const auto frames = images.size();
    const bool meshes = !primary.source_meshes.empty();
    if (frames < 2 || frames > 15 || primary.pairs.empty() ||
        !primary.processing_completed || !native_projective_lens_snapshot_matches(primary) ||
        !primary.source_cameras.empty() || !primary.source_deformations.empty() ||
        (meshes ? primary.source_meshes.size() != frames || !primary.source_projective_lenses.empty()
                : primary.source_projective_lenses.size() != frames) ||
        frames != primary.original_fingerprints.size() || frames != primary.sampling_reference_poses.size() ||
        config.sampling != NativePatchSampling::common_footprint ||
        config.descriptor != NativePatchDescriptor::gaussian_grid ||
        !uses_source_harris_queries(config.query_placement) ||
        primary.columns != config.columns || primary.rows != config.rows ||
        primary.pairs.size() * 2 * cells != primary.observations.size())
        throw std::invalid_argument("Window mean supplement requires a complete fitted Gaussian audit");
    for (std::size_t f = 0; f < frames; ++f) {
        if (rgb8_fingerprint(images[f]) != primary.original_fingerprints[f])
            throw std::invalid_argument("Window mean supplement original images changed");
        if (meshes && (!primary.source_meshes[f].certificate().injective ||
                       primary.source_meshes[f].width() != images[f].width ||
                       primary.source_meshes[f].height() != images[f].height))
            throw std::invalid_argument("Window mean supplement mesh source context differs");
    }
    config.descriptor = NativePatchDescriptor::colour_window_means;
    config.query_placement = NativeQueryPlacement::grid_centres;
    NativeWindowMeanSupplement result;
    for (std::size_t i = 0; i < primary.pairs.size(); ++i) {
        auto pair = primary.pairs[i];
        const auto a = pair.first, b = pair.second;
        if (a >= b || b >= frames)
            throw std::invalid_argument("Window mean supplement pair identity changed");
        const auto &frozen = primary.sampling_reference_poses;
        const auto inverse = invert_homography(frozen[b]);
        const auto forward = inverse ? multiply_homographies(*inverse, frozen[a]) : std::nullopt;
        const auto reverse = forward ? invert_homography(*forward) : std::nullopt;
        if (!forward || !reverse)
            throw std::invalid_argument("Window mean supplement sampling chart is singular");
        std::optional<ProjectiveLensPair> geometry;
        if (!meshes)
            geometry.emplace(primary.source_projective_lenses[a], primary.source_projective_lenses[b]);
        pair.matched = pair.drift_exceeded = pair.largest_failure_cluster = 0;
        pair.matched_direction = {};
        pair.reasons.clear();
        std::vector<double> drifts;
        for (std::size_t direction = 0; direction < 2; ++direction) {
            const auto from = direction ? b : a, to = direction ? a : b;
            const auto start = (2 * i + direction) * cells;
            const auto rows = std::span(primary.observations).subspan(start, cells);
            std::vector<Point2d> queries;
            std::vector<std::size_t> offsets;
            for (std::size_t k = 0; k < rows.size(); ++k) {
                const auto &row = rows[k];
                if (row.pair != i || row.cell != k || row.source != from || row.target != to ||
                    row.reverse != bool(direction) || (row.match_valid && !row.eligible))
                    throw std::invalid_argument("Window mean supplement query identity changed");
                if (row.eligible && !row.match_valid &&
                    row.status != "native_sampling_work_or_metric_unproved" &&
                    row.status != "native_nonlinear_mapping_unproved") {
                    queries.push_back(row.source_point);
                    offsets.push_back(k);
                }
            }
            std::vector<NativeGeometryObservation> measured;
            const auto chart = direction ? reverse : forward;
            if (!queries.empty() && geometry) {
                const auto map = [&](Point2d p) { return direction ? geometry->backward(p) : geometry->forward(p); };
                const auto back = [&](Point2d p) { return direction ? geometry->forward(p) : geometry->backward(p); };
                measured = measure_native_mapped_points(images[from], images[to], queries, map, back, config, {}, chart);
            } else if (!queries.empty()) {
                const auto &mesh_from = primary.source_meshes[from];
                const auto &mesh_to = primary.source_meshes[to];
                std::vector<std::uint8_t> unproved(queries.size());
                const auto map = [&](std::size_t k, const ForwardSourceMesh &a, const ForwardSourceMesh &b, Point2d p) {
                    bool unknown = false, outside = false;
                    const auto q = map_audited_mesh(a, b, p, config.maximum_inverse_iterations, unknown, outside);
                    unproved[k] |= unknown;
                    return q;
                };
                std::vector<NativeMappedPointQuery> batch;
                batch.reserve(queries.size());
                for (std::size_t k = 0; k < queries.size(); ++k)
                    batch.push_back({queries[k],
                        [&, k](Point2d p) { return map(k, mesh_from, mesh_to, p); },
                        [&, k](Point2d p) { return map(k, mesh_to, mesh_from, p); }});
                measured = measure_native_mapped_queries(images[from], images[to], batch, config, {}, chart);
                for (std::size_t k = 0; k < measured.size(); ++k)
                    if (unproved[k]) {
                        measured[k].match_valid = false;
                        measured[k].status = "native_nonlinear_mapping_unproved";
                    }
            }
            std::vector<std::uint8_t> bad(cells);
            std::vector<Point2d> hull;
            std::size_t next = 0;
            for (std::size_t k = 0; k < rows.size(); ++k) {
                auto evidence = &rows[k];
                if (next < offsets.size() && offsets[next] == k) {
                    auto &other = measured.at(next++);
                    other.pair = i;
                    other.cell = k;
                    other.source = from;
                    other.target = to;
                    other.reverse = direction != 0;
                    result.attempts.push_back({start + k, other});
                    if (other.match_valid)
                        evidence = &other;
                }
                bad[k] = rows[k].eligible && (!evidence->match_valid ||
                                               evidence->symmetric_drift > config.maximum_p95_drift);
                if (evidence->match_valid) {
                    drifts.push_back(evidence->symmetric_drift);
                    hull.push_back(rows[k].source_point);
                    ++pair.matched;
                    ++pair.matched_direction[direction];
                    pair.drift_exceeded += evidence->symmetric_drift > config.maximum_p95_drift;
                }
            }
            pair.largest_failure_cluster = std::max(pair.largest_failure_cluster, cluster(bad, config.columns, config.rows));
            pair.hull_fraction[direction] = hull_fraction(hull, images[from].width, images[from].height);
        }
        finalize_pair_audit(pair, drifts, config);
        result.combined_pairs.push_back(std::move(pair));
    }
    result.image_alignment_supported = primary.required_graph_connected &&
        std::ranges::all_of(result.combined_pairs, [](const auto &pair) {
            return pair.supported || (!pair.required && !pair.assessable);
        });
    return result;
}

bool native_camera_snapshot_matches(const NativeImageGeometryAudit &audit) {
    if (audit.source_cameras.size() != audit.source_camera_fingerprints.size())
        return false;
    for (std::size_t f = 0; f < audit.source_cameras.size(); ++f)
        if (rotation_camera_fingerprint(audit.source_cameras[f]) != audit.source_camera_fingerprints[f])
            return false;
    return true;
}
bool native_projective_lens_snapshot_matches(const NativeImageGeometryAudit &audit) {
    if(audit.source_projective_lenses.size()!=audit.source_projective_lens_fingerprints.size())return false;
    for(std::size_t f=0;f<audit.source_projective_lenses.size();++f)
        if(projective_lens_fingerprint(audit.source_projective_lenses[f])!=audit.source_projective_lens_fingerprints[f])return false;
    return true;
}
} // namespace panorama
