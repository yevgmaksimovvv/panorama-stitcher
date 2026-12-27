#pragma once

#include "fisheye_verification.hpp"
#include "panorama/fisheye_aperture.hpp"
#include "panorama/fisheye_rotation.hpp"
#include "panorama/native_blend.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <span>

namespace verification::render_detail {
using panorama::FisheyeApertureRegion;
using panorama::FisheyeProjection;
using panorama::FisheyeRadialProfile;
using panorama::NativeBlendConfig;
using panorama::Point2d;
using panorama::RgbImage;

using Vector = std::array<double,3>;
using Color = std::array<std::uint8_t,3>;
using Axes = std::array<Vector,3>;
constexpr double pi = std::numbers::pi;

struct Lens {
    FisheyeProjection projection;
    double focal,bend;
    Point2d shift{};
    bool fitted_shift = false;
    double outer_bend = 0;
    bool fitted_shape = false;
    std::optional<FisheyeRadialProfile> profile=std::nullopt;
    bool training_guard=false;
    bool joint_profile=false;
    bool bearing_profile=false;
    std::optional<std::array<Point2d,2>> view_centres=std::nullopt;
    Point2d centre(std::size_t view) const { return view_centres ? view_centres->at(view) : shift; }
    bool equisolid() const { return projection==FisheyeProjection::equisolid; }
    bool rectilinear() const { return projection==FisheyeProjection::rectilinear; }
    double bound() const { return equisolid() ? 2. : pi; }
};

struct Grid {
    double width,height,work_w,work_h;
    std::size_t view=0;
};
struct SensorAperture {
    Point2d centre;
    double measured,safe,step;
    std::size_t black_level = 0;
    double width = 0,height = 0;
    bool rectangle = false;
    double inset = 0;
    std::span<const FisheyeApertureRegion> regions{};
};

constexpr double local_rgb_limit=NativeBlendConfig{}.maximum_colour_difference;

enum class LocalColourModel : std::size_t {offset,affine,plane};
constexpr unsigned all_rgb_channels=7;

struct ColourPatchSample {
    std::size_t pixel;
    double u,v,weight;
};

template<class Visit>
void each_angular_colour_sample(std::size_t w,std::size_t h,std::size_t centre,std::ptrdiff_t radius,Visit visit) {
    const auto angular_step=std::numbers::pi/double(h);
    const auto longitude_step=2*std::numbers::pi/double(w);
    const auto limit=angular_step*radius;
    const auto x0=std::ptrdiff_t(centre%w),y0=std::ptrdiff_t(centre/w);
    const auto centre_colatitude=(y0+.5)*angular_step;
    const auto sin_centre=std::sin(centre_colatitude),cos_centre=std::cos(centre_colatitude);
    const auto cos_limit=std::cos(limit);
    const auto half_width=std::ptrdiff_t(w/2);
    for (auto y=std::max<std::ptrdiff_t>(0,y0-radius);y<=std::min(y0+radius,std::ptrdiff_t(h)-1);++y) {
        const auto colatitude=(y+.5)*angular_step;
        const auto sin_row=std::sin(colatitude),cos_row=std::cos(colatitude);
        const auto longitude_bound=(cos_limit-cos_centre*cos_row)/(sin_centre*sin_row);
        const auto columns=std::min(half_width,std::ptrdiff_t(std::ceil(
            std::acos(std::clamp(longitude_bound,-1.,1.))/longitude_step)));
        // At most one copy of the opposite meridian.
        const auto last=std::min(columns,std::ptrdiff_t((w-1)/2));
        for (auto dx=-columns;dx<=last;++dx) {
            const auto x=std::size_t((x0+dx+std::ptrdiff_t(w))%std::ptrdiff_t(w));
            const auto p=std::size_t(y)*w+x;
            if (p==centre) {
                visit(ColourPatchSample{p,0.,0.,1.});
                continue;
            }
            const auto delta=dx*longitude_step;
            const auto cosine=std::cos(delta);
            const auto east=sin_row*std::sin(delta);
            const auto south=cos_centre*sin_row*cosine-sin_centre*cos_row;
            const auto sine_distance=std::hypot(east,south);
            const auto dot=cos_centre*cos_row+sin_centre*sin_row*cosine;
            const auto distance=std::atan2(sine_distance,dot);
            if (distance>limit || sine_distance==0.)
                continue;
            const auto scale=distance/(sine_distance*limit);
            visit(ColourPatchSample{p,east*scale,south*scale,1-distance/limit});
        }
    }
}

struct LocalColourObservation {
    Vector from,to;
    std::array<std::array<std::pair<std::size_t,std::size_t>,4>,2> taps;
    double weight,u,v;
    unsigned sector;
};

struct LocalColourCorrection {
    Vector gain{1,1,1},offset{},horizontal{},vertical{};
    Vector apply(Vector rgb,double weight,double u,double v) const {
        for (std::size_t c=0;c<rgb.size();++c)
            rgb[c]+=weight*((gain[c]-1)*rgb[c]+offset[c]+horizontal[c]*u+vertical[c]*v);
        return rgb;
    }
    Vector apply_inverse(Vector rgb,double weight,double u,double v) const {
        for (std::size_t c=0;c<rgb.size();++c) {
            const auto bias=offset[c]+horizontal[c]*u+vertical[c]*v;
            rgb[c]+=weight*((rgb[c]-bias)/gain[c]-rgb[c]);
        }
        return rgb;
    }
};

template<class Test>
std::optional<double> minimum_colour_strength(Test fixes_seed) {
    if (!fixes_seed(1.))
        return {};
    if (fixes_seed(0.))
        return 0.;
    double rejected=0.,accepted=1.;
    for (int bit=0;bit<std::numeric_limits<double>::digits;++bit) {
        const auto middle=std::midpoint(rejected,accepted);
        if (fixes_seed(middle))
            accepted=middle;
        else
            rejected=middle;
    }
    return accepted;
}

bool exposed_rim_sample(const RgbImage &image,const SensorAperture &a,Point2d p);
bool optical_cell(const SensorAperture &a,Point2d p,Grid g,const Lens &lens,Vector ray,double angle_extent);
std::optional<Point2d> project_ray(Vector r,const Grid &g,const Lens &lens);
std::optional<Vector> unproject(Point2d p,const Grid &g,const Lens &lens);
Vector rim_direction(double x,double y,std::size_t width,std::size_t height);
double split_seam_excess(const Vector &display_a,const Vector &display_b,
                         const Vector &source_a,const Vector &source_b,
                         const Vector &split_a,const Vector &split_b);
bool witnessed_seam_segment(const RgbImage &image,const SensorAperture &a,const Axes &pose,Grid g,const Lens &lens,
                            double x,double y,bool along_longitude,std::size_t width,std::size_t height,
                            double centre=0,double radius=.5);
std::optional<std::pair<double,double>> reference_edge_agreement(
        const Vector &a,const Vector &b,const Vector &reference_a,const Vector &reference_b);
void protect_floor_donor_windows(std::size_t width,std::size_t height,
        std::span<const std::uint8_t> donors,std::span<std::uint8_t> pinned);
Color encode(Vector rgb);
double rim_solid_angle_fraction(std::uint16_t mask,std::size_t y,std::size_t height);
std::vector<bool> colour_locks(std::size_t width,std::size_t height,const std::optional<std::filesystem::path> &local,
                               std::span<const panorama::fisheye_cli::RimCell> rim,
                               std::span<const panorama::fisheye_cli::SubpixelSeamWitness> measured={});
double resolved_colour_excess(const std::array<double,256> &linear,Color a,Color b,double excess);
unsigned measured_rgb_channels(const Vector &rgb);
bool colour_training_sector(unsigned sector);
LocalColourCorrection scale_unbalanced_colour(const LocalColourCorrection &model,double strength);
std::optional<LocalColourCorrection> fit_local_colour(
        LocalColourModel mode,std::span<const LocalColourObservation> observations,
        std::span<const std::uint8_t> disjoint_validation,unsigned channels=all_rgb_channels);

#ifdef PANORAMA_HAVE_OPENCV_BLENDING
short full_band_input(std::uint8_t code);
int full_band_output(short value);
#endif
} // namespace verification::render_detail
