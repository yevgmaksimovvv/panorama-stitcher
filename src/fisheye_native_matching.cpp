#include "panorama/detail/fisheye_native_matching.hpp"
#include "panorama/native_blend.hpp"
#include "panorama/native_border_reconstruction.hpp"
#include "panorama/resampling.hpp"

#include <algorithm>
#include <cmath>

namespace panorama::detail::native_fisheye {
namespace {
struct Crop {
    RgbImage image;
    Point2d origin;
    Point2d local(Point2d p) const { return {p.x-origin.x,p.y-origin.y}; }
    Point2d acquired(Point2d p) const { return {p.x+origin.x,p.y+origin.y}; }
};
Crop native_crop(const RgbImage &image,Point2d p) {
    constexpr int radius = original_crop_radius;
    const auto x = int(p.x),y = int(p.y);
    const auto left = std::max(0,x-radius), top = std::max(0,y-radius);
    const auto width = std::size_t(std::min(int(image.width),x+radius+1)-left);
    const auto height = std::size_t(std::min(int(image.height),y+radius+1)-top);
    Crop crop{{width,height,std::vector<std::uint8_t>(3*width*height)},{double(left),double(top)}};
    for (std::size_t j = 0; j < height; ++j)
        std::copy_n(image.pixels.data()+3*((top+j)*image.width+left),3*width,
                    crop.image.pixels.data()+3*j*width);
    return crop;
}
} // namespace
bool sample_centre(const RgbImage &image,Point2d p) {
    return inside_pixel_support(image.width,image.height,p.x,p.y,PixelSupport::sample_centres);
}
std::array<double,256> linear_table() {
    std::array<double,256> table{};
    for (std::size_t i = 0; i < table.size(); ++i)
        table[i] = srgb_to_linear(i/255.);
    return table;
}
std::array<double,3> native_rgb(const RgbImage &image,Point2d p,const std::array<double,256> &table) {
    return reconstruct_native_border(image,p.x,p.y,table,NativeBorderReconstruction::constant_edge).linear_rgb;
}
NativeImageGeometryConfig patch_config() {
    NativeImageGeometryConfig c;
    c.sampling = NativePatchSampling::common_footprint;
    c.descriptor = NativePatchDescriptor::gaussian_grid;
    return c;
}
NativeTrial audit_patch(const RgbImage &a,const RgbImage &b,Point2d p,
                        const NativeCoordinateMap &forward,const NativeCoordinateMap &backward,
                        const std::array<double,256> &table,const NativeImageGeometryConfig &c,
                        const NativeCoordinateMap *sampling_reference) {
    const auto q = forward(p);
    if (!q || !sample_centre(a,p) || !sample_centre(b,*q))
        return {};
    NativeTrial trial;
    const auto rgb_a = native_rgb(a,p,table),rgb_b = native_rgb(b,*q,table);
    trial.colour_gap = 0;
    for (std::size_t c = 0; c < rgb_a.size(); ++c)
        trial.colour_gap = std::max(trial.colour_gap,std::abs(rgb_a[c]-rgb_b[c]));
    const auto &sampling=sampling_reference ? *sampling_reference : forward;
    const auto xplus = sampling({p.x+1,p.y}),xminus = sampling({p.x-1,p.y}),
               yplus = sampling({p.x,p.y+1}),yminus = sampling({p.x,p.y-1});
    if (!xplus || !xminus || !yplus || !yminus)
        return trial;
    const auto left = native_crop(a,p), right = native_crop(b,*q);
    const auto u = left.local(p),v = right.local(*q);
    const double m00 = .5*(xplus->x-xminus->x),m10 = .5*(xplus->y-xminus->y),
                 m01 = .5*(yplus->x-yminus->x),m11 = .5*(yplus->y-yminus->y);
    const Homography chart{m00,m01,v.x-m00*u.x-m01*u.y,m10,m11,v.y-m10*u.x-m11*u.y,0,0,1};
    if (!invert_homography(chart))
        return trial;
    const auto map = [](const Crop &s,const Crop &t,const NativeCoordinateMap &f,Point2d l) {
        const auto o = f(s.acquired(l));
        return o ? std::optional(t.local(*o)) : std::nullopt;
    };
    const auto rows = measure_native_mapped_points(left.image,right.image,std::span(&u,1),
        [&](Point2d p){return map(left,right,forward,p);},[&](Point2d p){return map(right,left,backward,p);},
        c,{},chart);
    const auto &row = rows.front();
    trial.status = row.status;
    trial.drift = row.symmetric_drift;
    trial.descriptor_distance = row.best_distance;
    if (row.match_valid)
        trial.matched = right.acquired(row.matched);
    trial.pass = row.match_valid && row.symmetric_drift <= c.maximum_p95_drift &&
                 trial.colour_gap <= NativeBlendConfig{}.maximum_colour_difference;
    return trial;
}
NativeTrial remeasure_anchor(const RgbImage &a,const RgbImage &b,PointPair p,
                             const NativeCoordinateMap &forward,const NativeCoordinateMap &backward,
                             const std::array<double,256> &table) {
    const auto baseline = forward(p.left);
    if (!baseline)
        return {};
    const Point2d shift{p.right.x-baseline->x,p.right.y-baseline->y};
    const NativeCoordinateMap shifted = [&](Point2d q) -> std::optional<Point2d> {
        const auto projected = forward(q);
        return projected ? std::optional(Point2d{projected->x+shift.x,projected->y+shift.y}) : std::nullopt;
    };
    auto fit = patch_config();
    fit.patch_radius = 12;
    fit.search_radius = 8;
    return audit_patch(a,b,p.left,shifted,
        [&](Point2d q){return backward({q.x-shift.x,q.y-shift.y});},table,fit);
}
} // namespace panorama::detail::native_fisheye
