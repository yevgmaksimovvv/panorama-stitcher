#include "fisheye_commands.hpp"
#include "fisheye_mixed_calibration.hpp"
#include "panorama/quality.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/match_groups.hpp"
#include "panorama/detail/native_harris_queries.hpp"
#include "panorama/detail/fisheye_native_matching.hpp"
#include "panorama/detail/projected_sample_grid.hpp"
#include "panorama/fisheye_rotation.hpp"
#include "panorama/fisheye_refinement.hpp"
#include "panorama/fisheye_plane.hpp"
#include "panorama/fisheye_aperture.hpp"
#include "panorama/spherical_capacity.hpp"
#include "panorama/fisheye_device_aperture.hpp"
#include "panorama/spherical_composition.hpp"
#include "panorama/spherical_radial_colour.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/match_visualization.hpp"
#include "panorama/native_blend.hpp"
#include "panorama/native_border_reconstruction.hpp"
#include "panorama/native_image_geometry.hpp"
#include "panorama/resampling.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace {
using namespace panorama;
using namespace panorama::detail::native_fisheye;
namespace fs = std::filesystem;
struct BoundPhoto {
    fs::path path;
    SeriesFrame original, work;
    Homography to_work, to_original;
    std::uint64_t fingerprint;
};
RgbImage read_bound(const BoundPhoto &source) {
    auto image = read_rgb8(source.path,maximum_resampling_source_pixels);
    if (image.width != source.original.width || image.height != source.original.height ||
        rgb8_fingerprint(image,maximum_resampling_source_pixels) != source.fingerprint)
        throw std::runtime_error("Original changed after fisheye match preparation");
    return image;
}
// Only add proposals; the ordinary rotation fitter still determines the lens, poses and held-out support.
std::vector<SeriesFitMatch> add_spatial_sift_claims(std::span<const BoundPhoto> input,
                                                   std::span<const SeriesFitMatch> baseline) {
    constexpr std::size_t maximum_observations=4096;
    if (baseline.size()>=maximum_observations)
        return {};
    std::vector<RgbImage> detailed;
    std::vector<Homography> to_original;
    detailed.reserve(input.size());
    to_original.reserve(input.size());
    for (const auto &source:input) {
        auto prepared=prepare_working_rgb(read_bound(source),4'000'000);
        to_original.push_back(*invert_homography(prepared.original_to_working));
        detailed.push_back(std::move(prepared.image));
    }
    auto proposed=panorama::fisheye_cli::match_opencv_sift_spatial(detailed);
    std::vector<SeriesFitMatch> combined(baseline.begin(),baseline.end());
    const auto near=[](Point2d a,Point2d b) {return std::hypot(a.x-b.x,a.y-b.y)<=3.;};
    for (auto &candidate:proposed) {
        const auto map=[&](std::size_t sensor,Point2d point) {
            const auto native=project(to_original[sensor],point);
            return native?project(input[sensor].to_work,*native):std::nullopt;
        };
        const auto a=map(candidate.source,candidate.points.left),b=map(candidate.target,candidate.points.right);
        if (!a || !b || std::ranges::any_of(combined,[&](const auto &other) {
                return candidate.source==other.source && candidate.target==other.target &&
                    near(*a,other.points.left) && near(*b,other.points.right);
            })) continue;
        if (combined.size()==maximum_observations)
            return {};
        candidate.points={*a,*b};
        combined.push_back(candidate);
    }
    return combined;
}
bool recover_spatial_sift_graph(std::span<const BoundPhoto> input,std::span<const SeriesFrame> frames,
                               std::span<const SeriesFitMatch> claims,std::vector<SeriesFitMatch> &augmented,
                               FisheyeRotationReview &fit) {
    augmented=add_spatial_sift_claims(input,claims);
    if (augmented.size()<=claims.size())
        return false;
    auto candidate=review_fisheye_rotations(frames,augmented);
    const auto keeps_verified_edges=std::ranges::all_of(fit.pairs,[&](const auto &pair) {
        return !pair.global_holdout_supported || std::ranges::any_of(candidate.pairs,[&](const auto &after) {
            return pair.first==after.first && pair.second==after.second && after.global_holdout_supported;
        });
    });
    const bool accepted=candidate.heldout_graph_connected && keeps_verified_edges;
    std::cout << "Spatial SIFT recovery: " << (accepted?"candidate verified by held-out descriptors":"rejected")
              << ", " << claims.size() << " -> " << augmented.size() << " proposals" << std::endl;
    if (accepted)
        fit=std::move(candidate);
    return accepted;
}
Direction3d rotate(const Homography &m,Direction3d p) {
    return {m[0]*p.x+m[1]*p.y+m[2]*p.z,m[3]*p.x+m[4]*p.y+m[5]*p.z,m[6]*p.x+m[7]*p.y+m[8]*p.z};
}
Homography transpose(const Homography &m) {
    return {m[0],m[3],m[6],m[1],m[4],m[7],m[2],m[5],m[8]};
}
std::optional<Point2d> map_native(Point2d p,const BoundPhoto &from,const BoundPhoto &to,
                                  const FisheyeSensor &a,const FisheyeSensor &b,
                                  const Homography &source_pose,const Homography &target_inverse) {
    const auto work = project(from.to_work,p);
    const auto d = work ? a.direction(*work) : std::nullopt;
    const auto q = d ? b.coordinate(rotate(target_inverse,rotate(source_pose,*d))) : std::nullopt;
    return q ? project(to.to_original,*q) : std::nullopt;
}
struct SphereApertures {
    std::span<const std::optional<FisheyeAcquiredAperture>> sources;
    double focal,bend,outer_bend;
    std::optional<FisheyeRadialProfile> profile;
    FisheyeProjection projection;
};
const char *projection_name(FisheyeProjection projection) {
    switch (projection) {
        case FisheyeProjection::equidistant: return "equidistant";
        case FisheyeProjection::equisolid: return "equisolid";
        case FisheyeProjection::rectilinear: return "rectilinear";
    }
    throw std::invalid_argument("Unknown lens projection");
}
struct FisheyeSpherePreview {
    RgbImage rgb,mask;
    std::vector<std::uint8_t> owner,covered_cell;
    std::size_t visible() const {
        return std::ranges::count_if(owner,[](auto owner){return owner != 0;});
    }
};
FisheyeSpherePreview render_sphere(std::span<const BoundPhoto> input,
                                std::span<const FisheyeSensor> sensors,
                                std::span<const std::optional<Homography>> poses,
                                const std::array<double,256> &table,
                                std::optional<SphereApertures> aperture = {},
                                std::size_t w=panorama::fisheye_cli::default_sphere_width) {
    const auto h=w/2,count=w*h;
    FisheyeSpherePreview output{{w,h,std::vector<std::uint8_t>(3*count)},
                               {w,h,std::vector<std::uint8_t>(3*count)},
                               std::vector<std::uint8_t>(count),std::vector<std::uint8_t>(count)};
    std::vector<double> strength(count,-2);
    std::vector<Direction3d> rays;
    rays.reserve(count);
    for (std::size_t i = 0; i < count; ++i)
        rays.push_back(equirectangular_direction({double(i%w),double(i/w)},w,h));
    for (std::size_t f = 0; f < input.size(); ++f) {
        if (!poses[f] || (aperture && !aperture->sources[f]))
            continue;
        const auto original = read_bound(input[f]);
        const auto inverse = transpose(*poses[f]);
        for (std::size_t i = 0; i < count; ++i) {
            const auto ray = rotate(inverse,rays[i]);
            if (!aperture && ray.z <= strength[i])
                continue;
            const auto p = sensors[f].coordinate(ray);
            const auto q = p ? project(input[f].to_original,*p) : std::nullopt;
            if (!q || !sample_centre(original,*q))
                continue;
            if (aperture) {
                const auto &support = *aperture->sources[f];
                if (!support.contains_interpolation_taps(*q))
                    continue;
                if (!output.covered_cell[i]) {
                    const auto &profile=aperture->profile;
                    const double native_focal = (profile ? profile->derivative_upper_bound() : aperture->focal)*
                        std::min(input[f].work.width,input[f].work.height)*
                        std::max(input[f].to_original[0],input[f].to_original[4]);
                    const auto angle = std::atan2(std::hypot(ray.x,ray.y),ray.z);
                    // Half a longitude step plus half a latitude step
                    // bounds the geodesic distance to any point in the cell.
                    const double extent=std::numbers::pi/h;
                    const auto scale=aperture->projection==FisheyeProjection::rectilinear
                        ? rectilinear_derivative_scale(angle+extent) : std::optional(1.);
                    if (scale && (!profile || angle+extent<=profile->angle_limit))
                        output.covered_cell[i] = support.covers_cell(*q,*scale*native_focal,profile?0:aperture->bend,
                            angle,extent,profile?0:aperture->outer_bend);
                }
                if (ray.z <= strength[i])
                    continue;
            }
            const auto rgb = native_rgb(original,*q,table);
            strength[i] = ray.z;
            output.owner[i] = std::uint8_t(f+1);
            std::fill_n(output.mask.pixels.begin()+3*i,3,255);
            for (std::size_t c = 0; c < rgb.size(); ++c)
                output.rgb.pixels[3*i+c] = std::uint8_t(std::lround(255*linear_to_srgb(std::clamp(rgb[c],0.,1.))));
        }
    }
    return output;
}
std::size_t render_nominal_sphere(const fs::path &out,std::span<const BoundPhoto> input,
                                std::span<const FisheyeSensor> sensors,
                                std::span<const std::optional<Homography>> poses,
                                const std::array<double,256> &table) {
    const auto output = render_sphere(input,sensors,poses,table);
    write_coverage_png(out/"nominal-spherical-rgb.png",output.rgb,output.mask);
    return output.visible();
}
std::vector<FisheyeSensor> original_sensors(std::span<const BoundPhoto> input,const FisheyeOriginalRig &rig) {
    std::vector<FisheyeSensor> result;
    for (std::size_t i=0;i<input.size();++i)
        result.push_back(rig.sensor(input[i].work,i));
    return result;
}
std::array<NativeCoordinateMap,2> original_maps(std::span<const BoundPhoto> input,
                                               std::span<const FisheyeSensor> sensors,
                                               const FisheyeOriginalRig &rig,std::size_t a,std::size_t b) {
    const auto ra = *rig.poses[a],rb = *rig.poses[b],ia = transpose(ra),ib = transpose(rb);
    return {
        [=](Point2d p){return map_native(p,input[a],input[b],sensors[a],sensors[b],ra,ib);},
        [=](Point2d p){return map_native(p,input[b],input[a],sensors[b],sensors[a],rb,ia);}
    };
}
void write_poses(std::ostream &out,std::span<const std::optional<Homography>> poses) {
    out << std::setprecision(17) << "sensor,r00,r01,r02,r10,r11,r12,r20,r21,r22\n";
    for (std::size_t i = 0; i < poses.size(); ++i)
        if (poses[i]) {
            out << i;
            for (double v : *poses[i])
                out << ',' << v;
            out << '\n';
        }
}
void write_trial(std::ostream &out,std::size_t a,std::size_t b,std::size_t i,Point2d p,const NativeTrial &r) {
    out << a << ',' << b << ',' << i << ',' << p.x << ',' << p.y << ',' << r.drift << ','
        << r.colour_gap << ',' << r.pass << ',' << r.status << '\n';
}
constexpr std::string_view trial_header =
    "sensor_a,sensor_b,claim,x,y,original_drift_px,linear_rgb_difference,joint_pass,status\n";
void finish(std::ofstream &out) {
    out.close();
    if (!out)
        throw std::runtime_error("Could not finalize the fisheye evidence");
}
void draw_aperture_preview(const fs::path &out,const RgbImage &work,const BoundPhoto &photo,
                           const FisheyeApertureReview &review) {
    using namespace panorama::detail::raster;
    Canvas sheet(624,786);
    sheet.text(20,20,"MEASURED FISHEYE APERTURE",2);
    const auto fit = std::min(584./work.width,686./work.height);
    const auto image_w = std::size_t(work.width*fit),image_h = std::size_t(work.height*fit);
    const auto left = 20+(584-image_w)/2,top = 52+(686-image_h)/2;
    sheet.fit(work,20,52,584,686);
    const auto dot = [&](Point2d native,Colour colour) {
        const auto p = project(photo.to_work,native);
        if (!p || p->x < 0 || p->y < 0 || p->x >= work.width || p->y >= work.height)
            return;
        const auto x = left+std::size_t(p->x*image_w/work.width);
        const auto y = top+std::size_t(p->y*image_h/work.height);
        sheet.rectangle(x,y,2,2,colour);
    };
    for (const auto &r : review.observations)
        if (r.state == FisheyeRimState::rim && r.held_out)
            dot(r.pixel,{255,163,61});
    const auto &a = *review.aperture;
    for (std::size_t i = 0; i < 2160; ++i) {
        const double t = 2*std::numbers::pi*i/2160;
        dot({a.centre.x+a.usable_radius*std::cos(t),a.centre.y+a.usable_radius*std::sin(t)},{100,243,130});
    }
    sheet.text(20,755,"GREEN SAFE CROP / ORANGE HELD-OUT RIM MEASUREMENTS",1);
    sheet.save(out/"optical-rim.png");
}
void review_radial_colour(const fs::path &out,std::span<const std::size_t> slots,
                         const SphericalSourceSampler &sample,const SphericalComposition &primary,
                         const RgbImage &mask,double output_radius_squared,
                         std::span<const RadialNativeColour> original_training = {}) {
    fs::create_directories(out);
    const auto fit = fit_spherical_radial_colour(slots.size(),sample,RadialProfilePolicy::monotonic,
                                                  output_radius_squared,original_training);
    std::ofstream report(out/"metrics.json");
    report << std::setprecision(17) << std::boolalpha
           << "{\"candidate_available\":" << fit.candidate_available << ",\"monotonic\":" << fit.monotonic
           << ",\"heldout_supported\":" << fit.heldout_supported << ",\"quadratic\":" << fit.quadratic
           << ",\"quartic\":" << fit.quartic << ",\"largest_radius_squared\":" << fit.largest_radius_squared
           << ",\"matched_original_training_points\":" << original_training.size();
    if (!fit.candidate_available) {
        report << ",\"adopted\":false,\"panorama_permitted\":false}\n";
        finish(report);
        return;
    }
    std::ofstream gains(out/"centre-gains.csv"),checks(out/"colour-checks.csv");
    gains << std::setprecision(17) << "frame,r,g,b\n";
    for (std::size_t c = 0; c < slots.size(); ++c) {
        const auto &g = fit.centre_gains[c];
        gains << slots[c] << ',' << g[0] << ',' << g[1] << ',' << g[2] << '\n';
    }
    checks << std::setprecision(17) << "first,second,channel,training,validation,raw_p95,radial_p95\n";
    std::size_t raw_fail = 0,radial_fail = 0;
    double raw_worst = 0,corrected_worst = 0;
    bool retains_scalar_gate = true;
    for (const auto &c : fit.checks) {
        checks << slots[c.first] << ',' << slots[c.second] << ',' << c.channel << ','
               << c.training << ',' << c.validation << ',' << c.raw_p95 << ',' << c.corrected_p95 << '\n';
        raw_fail += c.raw_p95 > .06;
        radial_fail += c.corrected_p95 > .06;
        raw_worst = std::max(raw_worst,c.raw_p95);
        corrected_worst = std::max(corrected_worst,c.corrected_p95);
        if (primary.colour_supported) {
            const auto old = std::ranges::find_if(primary.colour_checks,[&](const auto &prior) {
                return prior.first == c.first && prior.second == c.second && prior.channel == c.channel && prior.used;
            });
            retains_scalar_gate &= old == primary.colour_checks.end() || c.corrected_p95 <= old->validation_p95;
        }
    }
    finish(gains);
    finish(checks);
    const auto proposed = [&](std::size_t f,std::size_t p,std::size_t w) -> std::optional<SphericalSourceSample> {
        auto raw = sample(f,p,w);
        if (!raw)
            return {};
        const auto g = fit.gain(f,raw->optical_radius_squared);
        for (std::size_t c = 0; c < g.size(); ++c) {
            if (!std::isfinite(g[c]) || g[c] <= 0)
                throw std::runtime_error("Radial exposure proposal has a nonfinite source gain");
            raw->linear_rgb[c] *= g[c];
        }
        return raw;
    };
    const auto audit = audit_spherical_colour_update(primary,sample,proposed);
    const bool accepted = fit.heldout_supported && retains_scalar_gate && !audit.new_clipped_centres && !audit.worse_edges;
    auto candidate = primary.rgb;
    for (std::size_t p = 0; p < primary.owner.size(); ++p) {
        const auto f = primary.owner[p];
        if (f == 255)
            continue;
        const auto v = proposed(f,p,primary.rgb.width)->linear_rgb;
        for (std::size_t c = 0; c < 3; ++c)
            candidate.pixels[3*p+c] = std::uint8_t(std::lround(255*linear_to_srgb(std::clamp(v[c],0.,1.))));
    }
    if (accepted)
        write_coverage_png(out/"corrected-rgb.png",candidate,mask);
    panorama::detail::raster::Canvas comparison(1072,344);
    comparison.text(20,20,"FROZEN BASELINE",2);
    comparison.text(548,20,accepted ? "VERIFIED RADIAL CORRECTION" : "RADIAL CANDIDATE / REFUSED",2);
    comparison.fit(primary.rgb,20,53,504,252);
    comparison.fit(candidate,548,53,504,252);
    comparison.text(20,322,"SAME OPTICAL FOOTPRINT AND ORIGINAL SOURCE AT EVERY CENTRE",1);
    comparison.save(out/"radial-colour-comparison.png");
    report << ",\"heldout_channel_checks\":" << fit.checks.size() << ",\"raw_failures\":" << raw_fail
           << ",\"radial_failures\":" << radial_fail << ",\"worst_raw_p95\":" << raw_worst
           << ",\"worst_radial_p95\":" << corrected_worst << ",\"new_clip_centres\":" << audit.new_clipped_centres
           << ",\"worse_seam_edges\":" << audit.worse_edges << ",\"candidate_conflicting_edges\":" << audit.conflicting_edges
           << ",\"adopted\":" << accepted << ",\"panorama_permitted\":false}\n";
    finish(report);
    std::cout << "Radial original colour " << raw_fail << " -> " << radial_fail << " failed groups, "
              << audit.new_clipped_centres << " new clips, " << (accepted ? "accepted" : "refused") << std::endl;
}
void write_measured_rim_cells(const fs::path &out,std::span<const BoundPhoto> input,
                              const FisheyeOriginalRig &rig,std::span<const FisheyeSensor> sensors,
                              std::span<const std::optional<FisheyeAcquiredAperture>> apertures,
                              std::span<const std::uint8_t> black_levels,
                              const FisheyeSpherePreview &reference,const SphericalComposition &cut,
                              std::span<const std::uint8_t> nominal_owners,
                              std::span<const std::size_t> slots,const std::array<double,256> &table,
                              const SphericalSourceSampler &base_sample) {
    fs::create_directories(out);
    const auto w = reference.rgb.width,h = reference.rgb.height,area = w*h;
    constexpr std::uint8_t no_source = 255;
    std::vector<std::size_t> frontier;
    for (std::size_t i = 0; i < area; ++i) {
        const auto x = i%w,y = i/w;
        const std::array neighbours{y*w+(x+w-1)%w,y*w+(x+1)%w,y ? i-w : i,y+1 < h ? i+w : i};
        if (!reference.owner[i] || std::ranges::any_of(neighbours,[&](auto other) {return !reference.owner[other];}))
            frontier.push_back(i);
    }
    using RimSample = std::pair<std::size_t,SphericalSourceSample>;
    std::vector<std::vector<RimSample>> rim_samples(slots.size());
    std::vector<std::uint8_t> proposed(area,no_source);
    std::vector<bool> witnessed_centres(area);
    std::vector<double> best_axis(area,-2);
    for (std::size_t c = 0; c < slots.size() && !frontier.empty(); ++c) {
        const auto f = slots[c];
        if (!apertures[f]->circle)
            continue;
        const auto &circle = *apertures[f]->circle;
        const auto original = read_bound(input[f]);
        const auto inverse = transpose(*rig.poses[f]);
        const auto &profile=rig.radial_profile;
        const auto focal = (profile ? profile->derivative_upper_bound() : rig.focal)*
            std::min(input[f].work.width,input[f].work.height)*
            std::max(input[f].to_original[0],input[f].to_original[4]);
        const auto derivative = focal*(profile ? 1. : (1+3*std::abs(rig.radial_bend)+5*std::abs(rig.outer_radial_bend)));
        const auto direction = [&](Point2d p) {return rotate(inverse,equirectangular_direction(p,w,h));};
        const auto coordinate = [&](Direction3d ray) -> std::optional<Point2d> {
            const auto work = sensors[f].coordinate(ray);
            return work ? project(input[f].to_original,*work) : std::nullopt;
        };
        const auto covers = [&](const auto &self,Point2d centre,double half,int remaining_depth) -> bool {
            const auto ray = direction(centre);
            if (const auto p = coordinate(ray)) {
                // Travel first along this latitude, then along a meridian.
                const auto colatitude = (centre.y+.5)*std::numbers::pi/h;
                const auto extent = half*std::numbers::pi/h*(1+std::sin(colatitude));
                const auto theta = std::atan2(std::hypot(ray.x,ray.y),ray.z)+extent;
                // The radial derivative and theta/sin(theta) bound both
                // singular values of the native projection within the cell.
                const auto scale=rig.lens==FisheyeProjection::rectilinear
                    ? rectilinear_derivative_scale(theta) : std::optional(1.);
                if (scale && theta < std::numbers::pi-1e-6 && (!profile || theta<=profile->angle_limit) &&
                    circle.observed_rim_contains_taps(original,*p,
                        *scale*derivative*(theta/std::sin(theta))*extent+1e-6,black_levels[f]))
                    return true;
            }
            if (!remaining_depth)
                return false;
            const auto quarter = half*.5;
            for (const auto y : {-quarter,quarter})
                for (const auto x : {-quarter,quarter})
                    if (!self(self,{centre.x+x,centre.y+y},quarter,remaining_depth-1))
                        return false;
            return true;
        };
        for (const auto i : frontier) {
            if (base_sample(c,i,w))
                continue;
            const Point2d centre{double(i%w),double(i/w)};
            const auto ray = direction(centre);
            const auto p = coordinate(ray);
            if (!p || !circle.observed_rim_contains_taps(original,*p,0,black_levels[f]))
                continue;
            // A supported centre can witness a seam gradient even if it
            // cannot provide the whole angular cell for a new owner.
            rim_samples[c].emplace_back(i,SphericalSourceSample{native_rgb(original,*p,table),1-ray.z});
            if (reference.owner[i] || ray.z <= best_axis[i])
                continue;
            witnessed_centres[i] = true;
            // Subdivision tightens the analytic bound. Exhaustion leaves the
            // cell unconfirmed even when its centre has an original sample.
            constexpr int maximum_subdivision_depth = 6;
            if (!covers(covers,centre,.5,maximum_subdivision_depth))
                continue;
            best_axis[i] = ray.z;
            proposed[i] = std::uint8_t(c);
        }
    }
    const SphericalSourceSampler observed = [&](std::size_t source,std::size_t i,std::size_t width)
        -> std::optional<SphericalSourceSample> {
        if (const auto base = base_sample(source,i,width))
            return base;
        const auto &rim = rim_samples[source];
        const auto found = std::ranges::lower_bound(rim,i,{},&RimSample::first);
        return found != rim.end() && found->first == i ? std::optional(found->second) : std::nullopt;
    };
    const auto checked = guard_spherical_coverage_extension(cut,proposed,observed);
    RgbImage rgb = cut.rgb,mask = reference.mask;
    using panorama::detail::raster::Colour;
    constexpr Colour already_covered{26,43,55},no_projection{94,104,119},no_taps{250,185,78},
        centre_only{53,160,243},excess{239,85,94},unmeasured{191,130,235},
        saturated{244,222,100},restored{55,224,167};
    RgbImage reasons{w,h,std::vector<std::uint8_t>(3*area)};
    const auto paint = [&](std::size_t i,Colour c) {
        std::copy(c.begin(),c.end(),reasons.pixels.begin()+3*i);
    };
    std::size_t outside_sensor = 0,missing_taps = 0,centres_only = 0;
    std::size_t proven = 0,adopted = 0,edge_excess = 0,unmeasured_edges = 0,clip_refusals = 0;
    std::ofstream cells(out/"cells.csv");
    cells << "x,y,frame,status\n";
    using Status = SphericalExtensionStatus;
    for (std::size_t i = 0; i < area; ++i) {
        if (reference.owner[i]) {
            paint(i,already_covered);
            continue;
        }
        const auto source = proposed[i];
        if (source == no_source) {
            if (!nominal_owners[i]) {
                ++outside_sensor;
                paint(i,no_projection);
            } else if (!witnessed_centres[i]) {
                ++missing_taps;
                paint(i,no_taps);
            } else {
                ++centres_only;
                paint(i,centre_only);
            }
            continue;
        }
        ++proven;
        cells << i%w << ',' << i/w << ',' << slots[source] << ',';
        switch (checked.status[i]) {
        case Status::excess:
            ++edge_excess;
            paint(i,excess);
            cells << "excessive_source_transition\n";
            break;
        case Status::unmeasured:
            ++unmeasured_edges;
            paint(i,unmeasured);
            cells << "unmeasured_source_transition\n";
            break;
        case Status::saturated:
            ++clip_refusals;
            paint(i,saturated);
            cells << "newly_saturated_channel\n";
            break;
        case Status::adopted: {
            ++adopted;
            paint(i,restored);
            cells << "adopted\n";
            const auto linear = observed(source,i,w)->linear_rgb;
            for (std::size_t c = 0; c < linear.size(); ++c) {
                const auto value = linear[c]*cut.applied_gains[source][c];
                rgb.pixels[3*i+c] = std::uint8_t(std::lround(255*linear_to_srgb(std::clamp(value,0.,1.))));
            }
            std::fill_n(mask.pixels.begin()+3*i,3,255);
            break;
        }
        case Status::none:
            throw std::logic_error("Measured rim was omitted from the seam audit");
        }
    }
    finish(cells);
    const auto originally_uncovered = outside_sensor+missing_taps+centres_only+proven;
    if (originally_uncovered != area-reference.visible())
        throw std::logic_error("Optical diagnostics did not account for every original hole");
    if (originally_uncovered) {
        write_rgb_png(out/"blockers.png",reasons);
        panorama::detail::raster::Canvas sheet(w+40,h+164);
        sheet.text(20,19,"WHAT BLOCKS THE SPHERICAL COVERAGE",2);
        sheet.fit(reasons,20,52,w,h,true);
        const auto item = [&](std::size_t x,std::size_t y,Colour colour,std::string title,std::size_t count) {
            sheet.rectangle(x,y,12,10,colour);
            sheet.text(x+20,y+1,title+" / "+std::to_string(count),1);
        };
        item(20,h+72,no_projection,"NO PROJECTION IN LOCATED CAMERAS",outside_sensor);
        item(20,h+94,no_taps,"NO VERIFIED ORIGINAL TAPS",missing_taps);
        item(20,h+116,centre_only,"CENTRE ONLY, FULL CELL UNPROVEN",centres_only);
        item(436,h+72,excess,"COLOUR JUMP ABOVE LIMIT",edge_excess);
        item(436,h+94,unmeasured,"NO COMMON ORIGINAL AT SEAM",unmeasured_edges);
        item(436,h+116,saturated,"NEW SATURATED CHANNEL",clip_refusals);
        item(784,h+72,restored,"BACKED BY ORIGINAL RGB",adopted);
        sheet.save(out/"coverage-blockers.png");
    }
    if (adopted)
        write_coverage_png(out/"spherical-rim.png",rgb,mask);
    std::ofstream metrics(out/"metrics.json");
    metrics << std::setprecision(17) << "{\"new_proven_cells\":" << proven << ",\"adopted_cells\":" << adopted
            << ",\"new_source_transition_refusals\":" << edge_excess+unmeasured_edges
            << ",\"excessive_transition_refusals\":" << edge_excess
            << ",\"unmeasured_transition_refusals\":" << unmeasured_edges << ",\"new_clip_refusals\":" << clip_refusals
            << ",\"added_measured_source_edges\":" << checked.added_source_edges
            << ",\"maximum_added_seam_excess\":" << checked.maximum_excess
            << ",\"no_located_frame_projection\":" << outside_sensor
            << ",\"no_measured_native_taps\":" << missing_taps
            << ",\"centre_taps_only\":" << centres_only
            << ",\"uncovered_centres_after\":" << originally_uncovered-adopted
            << ",\"panorama_permitted\":false}\n";
    finish(metrics);
}

void write_fisheye_seams(const fs::path &out,std::span<const BoundPhoto> input,
                         const FisheyeOriginalRig &rig,std::span<const FisheyeSensor> sensors,
                         std::span<const std::optional<FisheyeAcquiredAperture>> apertures,
                         const FisheyeSpherePreview &reference,const std::array<double,256> &table,bool radial_colour,
                         std::span<const SeriesFitMatch> matched_originals,std::span<const std::uint8_t> rim_black_levels,
                         std::span<const std::uint8_t> nominal_owners) {
    fs::create_directories(out);
    std::vector<std::size_t> slots;
    for (std::size_t f = 0; f < input.size(); ++f)
        if (rig.poses[f] && apertures[f])
            slots.push_back(f);
    std::ofstream metrics(out/"metrics.json");
    if (slots.size() < 2) {
        metrics << "{\"status\":\"insufficient_aperture_sources\",\"panorama_permitted\":false}\n";
        finish(metrics);
        return;
    }
    SphericalCompositionConfig config;
    config.width = reference.rgb.width;
    config.protect_nearest_seams = true;
    const auto widths = spherical_sample_widths(config);
    std::vector<panorama::detail::ProjectedSampleGrid<SphericalSourceSample>> grids;
    double largest_radius_squared = 0;
    std::vector<std::array<std::optional<SphericalSourceSample>,2>> observed(
        radial_colour ? matched_originals.size() : 0);
    for (const auto width : widths)
        grids.emplace_back(slots.size()*width*(width/2),SphericalSourceSample{{0,0,0},-1});
    for (std::size_t c = 0; c < slots.size(); ++c) {
        const auto f = slots[c];
        const auto original = read_bound(input[f]);
        const auto inverse = transpose(*rig.poses[f]);
        const auto radius = [&](Point2d work) {
            const double side = std::min(input[f].work.width,input[f].work.height);
            const auto x = (work.x-.5*(input[f].work.width-1))/side-rig.centre_shift_per_short_side.x;
            const auto y = (work.y-.5*(input[f].work.height-1))/side-rig.centre_shift_per_short_side.y;
            return x*x+y*y;
        };
        for (std::size_t i = 0; i < observed.size(); ++i) {
            const auto &m = matched_originals[i];
            if (m.source != f && m.target != f)
                continue;
            const bool second = m.target == f;
            const auto p = second ? m.points.right : m.points.left;
            const auto work = project(input[f].to_work,p);
            if (work && apertures[f]->contains_interpolation_taps(p))
                observed[i][second] = SphericalSourceSample{native_rgb(original,p,table),0,radius(*work)};
        }
        for (std::size_t k = 0; k < widths.size(); ++k) {
            const auto width = widths[k],area = width*(width/2);
            auto &samples=grids[k];
            for (std::size_t p = 0; p < area; ++p) {
                const auto ray = rotate(inverse,equirectangular_direction({double(p%width),double(p/width)},
                                                                          width,width/2));
                const auto work = sensors[f].coordinate(ray);
                const auto q = work ? project(input[f].to_original,*work) : std::nullopt;
                if (q && apertures[f]->contains_interpolation_taps(*q)) {
                    const auto r2 = radius(*work);
                    samples.set(c*area+p,{native_rgb(original,*q,table),1-ray.z,r2});
                    largest_radius_squared = std::max(largest_radius_squared,r2);
                }
            }
        }
    }
    const SphericalSourceSampler sample = [&](std::size_t f,std::size_t p,std::size_t width)
        -> std::optional<SphericalSourceSample> {
        const auto found = std::ranges::find(widths,width);
        if (found == widths.end())
            throw std::logic_error("Seam solver requested an unavailable spherical sample grid");
        const auto &value = grids[std::size_t(found-widths.begin())][f*width*(width/2)+p];
        return value.priority >= 0 ? std::optional(value) : std::nullopt;
    };
    const auto cut = compose_spherical_samples(slots.size(),sample,config);
    const auto original_label = [&](std::uint8_t x) { return x == 255 ? 0 : std::uint8_t(slots.at(x)+1); };
    RgbImage source_map = reference.mask;
    RgbImage prior_image = reference.rgb;
    RgbImage prior_bad = reference.mask,cut_bad = reference.mask;
    std::size_t changed = 0;
    for (std::size_t i = 0; i < cut.owner.size(); ++i) {
        const auto old = original_label(cut.nearest_owner[i]),next = original_label(cut.owner[i]);
        if (old != reference.owner[i] || bool(old) != bool(next))
            throw std::logic_error("Seam calculation changed the measured fisheye coverage");
        changed += old != next;
        source_map.pixels[3*i] = old;
        source_map.pixels[3*i+1] = next;
        source_map.pixels[3*i+2] = cut.seam_risk[i];
        if (old && cut.colour_supported) {
            const auto a = cut.nearest_owner[i];
            const auto src = sample(a,i,config.width)->linear_rgb;
            for (std::size_t channel = 0; channel < 3; ++channel)
                prior_image.pixels[3*i+channel] = std::uint8_t(std::lround(255*linear_to_srgb(
                    std::clamp(src[channel]*cut.applied_gains[a][channel],0.,1.))));
        }
        using panorama::detail::raster::Colour;
        const auto shade = [&](std::uint8_t risk) {
            return !old ? Colour{0,0,0} : risk == 2 ? Colour{240,78,71}
                : risk == 3 ? Colour{246,182,61} : risk == 1 ? Colour{133,206,241} : Colour{25,44,56};
        };
        const auto a = shade(cut.nearest_seam_risk[i]),b = shade(cut.seam_risk[i]);
        std::copy(a.begin(),a.end(),prior_bad.pixels.begin()+3*i);
        std::copy(b.begin(),b.end(),cut_bad.pixels.begin()+3*i);
    }
    write_coverage_png(out/"spherical-seam.png",cut.rgb,reference.mask);
    write_rgb_png(out/"seam-source-map.png",source_map);
    panorama::detail::raster::Canvas sheet(1080,648);
    sheet.text(20,18,"OPTICAL AXIS PICK / "+std::to_string(cut.nearest_conflicting_seams)+" CONFLICTS",2);
    sheet.text(548,18,"PERIODIC CUT / "+std::to_string(cut.conflicting_seams)+" CONFLICTS",2);
    sheet.fit(prior_image,20,44,512,256);
    sheet.fit(cut.rgb,548,44,512,256);
    sheet.fit(prior_bad,20,324,512,256,true);
    sheet.fit(cut_bad,548,324,512,256,true);
    sheet.text(20,610,"RED EXCESS / AMBER UNMEASURED / BLUE MEASURED TRANSITION / DARK NO TRANSITION",1);
    sheet.save(out/"seam-comparison.png");
    std::ofstream gains(out/"gains.csv"),checks(out/"colour-checks.csv");
    gains << std::setprecision(17) << "frame,r,g,b\n";
    for (std::size_t i = 0; i < slots.size(); ++i)
        gains << slots[i] << ',' << cut.applied_gains[i][0] << ',' << cut.applied_gains[i][1]
              << ',' << cut.applied_gains[i][2] << '\n';
    checks << std::setprecision(17) << "first,second,channel,training,validation,p95,used\n";
    for (const auto &c : cut.colour_checks)
        checks << slots[c.first] << ',' << slots[c.second] << ',' << c.channel << ',' << c.training << ','
               << c.validation << ',' << c.validation_p95 << ',' << c.used << '\n';
    finish(gains);
    finish(checks);
    metrics << std::setprecision(17) << std::boolalpha
            << "{\"status\":\"conditional_native_rgb_seam_review\",\"frames\":" << slots.size()
            << ",\"same_optical_coverage\":true,\"covered_centres\":" << cut.covered
            << ",\"changed_source_centres\":" << changed << ",\"colour_supported\":" << cut.colour_supported
            << ",\"introduced_clipped\":" << cut.introduced_clipped_pixels
            << ",\"cut_converged\":" << cut.cut_converged << ",\"cut_wrap_edges\":" << cut.cut_wrap_edges
            << ",\"wrap_neighbour_edges\":" << cut.wrap_neighbour_edges << ",\"wrap_seam_edges\":" << cut.wrap_seam_edges
            << ",\"nearest_seam_edges\":" << cut.nearest_seam_edges
            << ",\"nearest_conflicting_seams\":" << cut.nearest_conflicting_seams
            << ",\"nearest_unmeasured_seams\":" << cut.nearest_unmeasured_seams
            << ",\"cut_initial_conflicting_seams\":" << cut.initial_conflicting_seams
            << ",\"cut_initial_unmeasured_seams\":" << cut.initial_unmeasured_seams
            << ",\"seam_edges\":" << cut.seam_edges << ",\"conflicting_seams\":" << cut.conflicting_seams
            << ",\"unmeasured_seams\":" << cut.unmeasured_seams
            << ",\"worse_relative_to_nearest_edges\":" << cut.nearest_worse_edges
            << ",\"coarse_proposal_refused\":" << cut.coarse_proposal_refused
            << ",\"coarse_proposal_worse_edges\":" << cut.proposed_worse_edges
            << ",\"coarse_proposal_new_clips\":" << cut.proposed_new_clips
            << ",\"local_repairs_adopted\":" << cut.repair_adopted_cuts
            << ",\"local_repair_nodes\":" << cut.repair_work_nodes
            << ",\"common_source_repairs\":" << cut.common_source_repairs
            << ",\"local_repair_budget_refusals\":" << cut.repair_budget_refusals
            << ",\"maximum_seam_excess\":" << cut.maximum_seam_excess
            << ",\"seams_supported\":" << cut.seams_supported()
            << ",\"panorama_permitted\":false}\n";
    finish(metrics);
    std::cout << "Fisheye original RGB seams " << cut.nearest_conflicting_seams << " -> "
              << cut.conflicting_seams << " conflicts, " << cut.nearest_worse_edges
              << " new or worsened edges" << std::endl;
    if (!rim_black_levels.empty())
        write_measured_rim_cells(out/"measured-rim",input,rig,sensors,apertures,rim_black_levels,reference,cut,
                                 nominal_owners,slots,table,sample);
    if (radial_colour) {
        review_radial_colour(out/"radial-colour",slots,sample,cut,reference.mask,largest_radius_squared);
        std::vector<RadialNativeColour> originals;
        for (std::size_t i = 0; i < observed.size(); ++i) {
            const auto &p = observed[i];
            if (!p[0] || !p[1])
                continue;
            const auto &m = matched_originals[i];
            const auto a = std::size_t(std::ranges::find(slots,m.source)-slots.begin());
            const auto b = std::size_t(std::ranges::find(slots,m.target)-slots.begin());
            originals.push_back({a,b,p[0]->linear_rgb,p[1]->linear_rgb,p[0]->optical_radius_squared,
                                 p[1]->optical_radius_squared});
        }
        if (!originals.empty())
            review_radial_colour(out/"radial-colour-native",slots,sample,cut,reference.mask,largest_radius_squared,originals);
    }
}
struct OpticalCoverageSnapshot {
    std::vector<std::optional<FisheyeAcquiredAperture>> apertures;
    std::vector<std::uint8_t> owners;
    std::size_t width;
};
OpticalCoverageSnapshot review_lens_apertures(const fs::path &out,std::span<const BoundPhoto> input,std::span<const RgbImage> work,
                           const FisheyeOriginalRig &rig,const std::array<double,256> &table,bool compose_seams,
                           bool radial_colour,std::span<const SeriesFitMatch> matched_originals,bool rim_cells,
                           std::size_t width=panorama::fisheye_cli::default_sphere_width,bool relative_aperture=false,
                           bool search_relative_rim=false,const DeviceApertureCalibration *calibration=nullptr,
                           bool rectangular_insets=false,
                           std::span<const BracketAperturePair> aperture_pairs={},bool rectangular_regions=false,
                           bool keep_bearing_nominal=false) {
    fs::create_directories(out);
    std::ofstream masks(out/"circles.csv"),rays(out/"rim-evidence.csv");
    std::ofstream inner(out/"inner-rim-witness.csv");
    std::ofstream black_levels(out/"border-black-level.csv");
    std::ofstream rectangles(out/"rectangular-apertures.csv");
    std::ofstream relative_profiles,symmetric_profiles,border_profiles,device_profiles,inset_profiles,bracket_profiles,region_profiles;
    masks << std::setprecision(17)
          << "frame,located,certified,cx,cy,radius,safe_radius,step,training,training_inliers,held_out,"
             "heldout_inliers,contradictions\n";
    rays << std::setprecision(17) << "frame,angle,held_out,state,x,y,fit_error_px\n";
    inner << std::setprecision(17) << "frame,angle,transition_radius\n";
    black_levels << "frame,black_level\n";
    rectangles << "frame,lit_top_left,lit_top_right,lit_bottom_left,lit_bottom_right\n";
    std::vector<std::optional<FisheyeAcquiredAperture>> apertures;
    std::vector<std::uint8_t> rim_black_levels;
    std::size_t located_circles = 0,located_rectangles = 0,device_sources = 0;
    bool illustrated = false;
    for (std::size_t i = 0; i < input.size(); ++i) {
        const auto photo = read_bound(input[i]);
        const auto report = measure_fisheye_aperture(photo,relative_aperture,search_relative_rim);
        if (rim_cells)
            rim_black_levels.push_back(report.border_black_level);
        const auto pair=std::ranges::find(aperture_pairs,input[i].path,&BracketAperturePair::primary);
        const auto bracket=rig.poses[i] && pair!=aperture_pairs.end() ?
            bracket_aperture_for(input[i].path,photo,pair->witness) : std::nullopt;
        if (bracket) {
            if (!bracket_profiles.is_open())
                bracket_profiles.open(out/"bracket-apertures.txt");
            write_bracket_aperture(bracket_profiles,i,bracket->witness);
        }
        auto supported_disk=bracket ? bracket->aperture.circle : report.aperture;
        if (!bracket && calibration && !supported_disk && !report.rectangular_corners) {
            supported_disk=device_aperture_for(*calibration,input[i].path,photo);
            if (supported_disk) {
                if (!device_profiles.is_open()) {
                    write_device_aperture_references(out/"device-aperture-reference.txt",*calibration);
                    device_profiles.open(out/"device-apertures.csv");
                    device_profiles<<"frame\n";
                }
                device_profiles<<i<<'\n';
                ++device_sources;
            }
        }
        const auto c=supported_disk.value_or(CircularFisheyeAperture{{-1,-1},-1,-1});
        if (!bracket && report.used_relative_profile) {
            auto &ledger=report.used_sensor_border_profile ? border_profiles :
                report.used_symmetric_relative_profile ? symmetric_profiles : relative_profiles;
            if (!ledger.is_open()) {
                const auto name=report.used_sensor_border_profile ? "sensor-border-rim.csv" :
                    report.used_symmetric_relative_profile ? "symmetric-relative-rim.csv" : "relative-rim-profile.csv";
                ledger.open(out/name);
                ledger<<"frame\n";
            }
            ledger<<i<<'\n';
            supported_disk->measured_radius=supported_disk->usable_radius;
        }
        const auto inset=!bracket && rectangular_insets && rig.poses[i] &&
            !supported_disk && !report.rectangular_corners ? measure_rectangular_aperture_inset(photo) : std::nullopt;
        if (inset) {
            if (!inset_profiles.is_open()) {
                inset_profiles.open(out/"rectangular-insets.csv");
                inset_profiles<<"frame,inset_pixels\n";
            }
            inset_profiles<<i<<','<<*inset<<'\n';
        }
        auto regions=rectangular_regions && rig.poses[i] && !bracket && !supported_disk &&
                     !report.rectangular_corners && !inset ? measure_rectangular_aperture_regions(photo)
                                                          : std::vector<FisheyeApertureRegion>{};
        if (!regions.empty()) {
            if (!region_profiles.is_open()) {
                region_profiles.open(out/"rectangular-regions.csv");
                region_profiles<<"frame,first_x,first_y,last_x,last_y\n";
            }
            for (const auto &region : regions)
                region_profiles<<i<<','<<region.first_x<<','<<region.first_y<<','<<region.last_x<<','<<region.last_y<<'\n';
        }
        if (bracket)
            apertures.emplace_back(bracket->aperture);
        else if (supported_disk || report.rectangular_corners || inset || !regions.empty())
            apertures.emplace_back(FisheyeAcquiredAperture{photo.width,photo.height,supported_disk,inset.value_or(0),
                                                          std::move(regions)});
        else
            apertures.emplace_back();
        if (!bracket && report.rectangular_corners) {
            rectangles << i;
            for (const auto count : *report.rectangular_corners)
                rectangles << ',' << count;
            rectangles << '\n';
        }
        if (!bracket && report.border_black_level)
            black_levels << i << ',' << unsigned(report.border_black_level) << '\n';
        masks << i << ',' << rig.poses[i].has_value() << ',' << supported_disk.has_value() << ','
              << c.centre.x << ',' << c.centre.y << ',' << c.measured_radius << ',' << c.usable_radius
              << ',' << report.step << ',' << report.training_rims << ',' << report.training_inliers << ','
              << report.heldout_rims << ',' << report.heldout_inliers << ',' << report.contradictions << '\n';
        for (const auto &r : report.observations) {
            rays << i << ',' << r.angle << ',' << r.held_out << ',' << int(r.state) << ','
                 << r.pixel.x << ',' << r.pixel.y << ',' << r.fit_error << '\n';
            if (!bracket && report.used_inner_rim && r.state == FisheyeRimState::rim)
                inner << i << ',' << r.angle << ',' << r.inner_transition_radius << '\n';
        }
        located_circles += rig.poses[i] && supported_disk;
        located_rectangles += rig.poses[i] && (bracket ? !supported_disk : (report.rectangular_corners || inset));
        if (!illustrated && rig.poses[i] && report.aperture) {
            draw_aperture_preview(out,work[i],input[i],report);
            illustrated = true;
        }
    }
    finish(masks);
    finish(rays);
    finish(inner);
    finish(black_levels);
    finish(rectangles);
    if (relative_profiles.is_open())
        finish(relative_profiles);
    if (symmetric_profiles.is_open())
        finish(symmetric_profiles);
    if (border_profiles.is_open())
        finish(border_profiles);
    if (device_profiles.is_open())
        finish(device_profiles);
    if (inset_profiles.is_open())
        finish(inset_profiles);
    if (bracket_profiles.is_open())
        finish(bracket_profiles);
    if (region_profiles.is_open())
        finish(region_profiles);
    const auto sensors = original_sensors(input,rig);
    const auto prior=render_sphere(input,sensors,rig.poses,table,{},width);
    if (width!=panorama::fisheye_cli::default_sphere_width || keep_bearing_nominal)
        write_coverage_png(out/"nominal-spherical-rgb.png",prior.rgb,prior.mask);
    auto clipped=render_sphere(input,sensors,rig.poses,table,
                               SphereApertures{apertures,rig.focal,rig.radial_bend,rig.outer_radial_bend,
                                               rig.radial_profile,rig.lens},width);
    write_coverage_png(out/"aperture-spherical-rgb.png",clipped.rgb,clipped.mask);
    RgbImage source_map = clipped.mask,diagram = clipped.mask;
    std::size_t lost = 0,switched = 0,cells = 0;
    for (std::size_t i = 0; i < clipped.owner.size(); ++i) {
        const bool lost_here = prior.owner[i] && !clipped.owner[i];
        const bool changed = clipped.owner[i] && clipped.owner[i] != prior.owner[i];
        lost += lost_here;
        switched += changed;
        cells += clipped.covered_cell[i];
        const panorama::detail::raster::Colour colour = lost_here ? panorama::detail::raster::Colour{239,83,80}
            : changed ? panorama::detail::raster::Colour{110,190,255}
            : !clipped.covered_cell[i] ? panorama::detail::raster::Colour{246,184,80}
            : panorama::detail::raster::Colour{20,46,62};
        std::copy(colour.begin(),colour.end(),diagram.pixels.begin()+3*i);
        source_map.pixels[3*i] = prior.owner[i];
        source_map.pixels[3*i+1] = clipped.owner[i];
        source_map.pixels[3*i+2] = clipped.covered_cell[i] ? 255 : 0;
    }
    write_rgb_png(out/"source-map.png",source_map);
    panorama::detail::raster::Canvas sheet(1064,620);
    sheet.text(20,22,"SPHERICAL COVERAGE WITH MEASURED OPTICAL APERTURES",2);
    sheet.fit(diagram,20,52,1024,512,true);
    sheet.text(20,580,"RED LOST / BLUE DIFFERENT SOURCE / AMBER CELL UNPROVEN / DARK SAME SOURCE AND COVERED",1);
    sheet.save(out/"aperture-coverage.png");
    std::ofstream report(out/"metrics.json");
    report << "{\"located_circles_confirmed\":" << located_circles
           << ",\"located_rectangles_confirmed\":" << located_rectangles << ",\"nominal_centres\":" << prior.visible()
           << ",\"aperture_centres\":" << clipped.visible() << ",\"spherical_centres\":" << clipped.owner.size()
           << ",\"lost_centres\":" << lost << ",\"changed_source_centres\":" << switched
           << ",\"fully_contained_equirectangular_cells\":" << cells
           << ",\"aperture_cell_coverage_full\":" << std::boolalpha << (cells == clipped.owner.size());
    if (device_sources)
        report<<",\"device_aperture_sources\":"<<device_sources;
    report<<",\"geometry_or_seam_certified\":false,\"panorama_permitted\":false}\n";
    finish(report);
    std::cout << "Aperture support " << clipped.visible() << '/' << prior.visible() << ' '
              << cells << " full cells, " << switched << " source repairs" << std::endl;
    if (compose_seams)
        write_fisheye_seams(out/"seams",input,rig,sensors,apertures,clipped,table,radial_colour,matched_originals,
                             rim_black_levels,prior.owner);
    for (std::size_t f = 0; f < apertures.size(); ++f)
        if (!rig.poses[f])
            apertures[f].reset();
    return {std::move(apertures),std::move(clipped.owner),width};
}
bool conflicts_at(Point2d p,std::span<const Point2d> centres) {
    return std::ranges::any_of(centres,[&](Point2d q) {
        return std::max(std::abs(p.x-q.x),std::abs(p.y-q.y)) <= disjoint_crop_centres;
    });
}
using OriginalWindows = std::vector<std::vector<Point2d>>;
struct OriginalCalibrationReview {
    FisheyeOriginalRig rig;
    std::vector<NativeTrial> trials;
    bool nonregression = false;
    fs::path ledger;
};
bool shorten_dual_optical_step(const FisheyeOriginalRig &prior,FisheyeOriginalRig &candidate) {
    if (!candidate.view_centres || prior.view_centres || prior.lens!=candidate.lens ||
        prior.radial_profile || candidate.radial_profile || prior.outer_radial_bend || candidate.outer_radial_bend ||
        prior.poses.size()!=2 || candidate.poses.size()!=2 || !prior.poses[0] ||
        prior.poses[0]!=candidate.poses[0] || !prior.poses[1] || !candidate.poses[1])
        return false;

    const auto compose=[](const Homography &a,const Homography &b) {
        Homography product{};
        for (std::size_t c=0;c<3;++c) {
            const auto column=rotate(a,{b[c],b[3+c],b[6+c]});
            product[c]=column.x;
            product[3+c]=column.y;
            product[6+c]=column.z;
        }
        return product;
    };
    const auto delta=compose(*candidate.poses[1],transpose(*prior.poses[1]));
    const double cosine_square=.25*(1.+delta[0]+delta[4]+delta[8]);
    if (!(cosine_square>1e-6))
        return false;
    const double cosine=std::sqrt(cosine_square);
    Homography half=identity_homography;
    // Rodrigues at half the angle, using the symmetric and skew parts of
    // the full relative rotation. The trace guard excludes the unstable pi case.
    for (std::size_t row=0;row<3;++row)
        for (std::size_t col=0;col<3;++col) {
            const auto i=3*row+col,j=3*col+row;
            half[i]+=(delta[i]-delta[j])/(4.*cosine)
                   +(.5*(delta[i]+delta[j])-identity_homography[i])/(2.*(1.+cosine));
        }

    constexpr double fraction=.5;
    candidate.focal=std::lerp(prior.focal,candidate.focal,fraction);
    candidate.radial_bend=std::lerp(prior.radial_bend,candidate.radial_bend,fraction);
    for (auto &centre:*candidate.view_centres) {
        const auto from=prior.centre_shift_per_short_side;
        centre={std::lerp(from.x,centre.x,fraction),std::lerp(from.y,centre.y,fraction)};
    }
    candidate.poses[1]=compose(half,*prior.poses[1]);
    return true;
}
OriginalCalibrationReview review_original_refit(const fs::path &out,std::span<const BoundPhoto> input,
                           const FisheyeOriginalRig &baseline,
                           const FisheyeRotationReview &working,std::span<const SeriesFitMatch> claims,
                           std::span<const std::optional<SeriesFitMatch>> anchors,
                           std::span<const NativeTrial> original_trials,const std::array<double,256> &table,
                           std::span<const SeriesFitMatch> supplemental = {},
                           const OriginalWindows &supplemental_windows = {},
                           FisheyeCentrePolicy centre_policy = FisheyeCentrePolicy::fixed,
                           FisheyeRadialPolicy radial_policy = FisheyeRadialPolicy::cubic,
                           const FisheyeOriginalRig *fit_seed = nullptr,bool half_step = false) {
    std::vector<FisheyeImageGrid> grids;
    for (const auto &f : input)
        grids.push_back({f.work,f.original});
    std::vector<SeriesFitMatch> training;
    for (std::size_t i = 0; i < anchors.size(); ++i)
        if (anchors[i] && working.claims[i].training_inlier)
            training.push_back(*anchors[i]);
    training.insert(training.end(),supplemental.begin(),supplemental.end());
    auto optimal = refine_fisheye_originals(grids,fit_seed ? *fit_seed : baseline,training,centre_policy,radial_policy);
    if (half_step && optimal.steps && !shorten_dual_optical_step(baseline,optimal.rig)) {
        optimal.steps=0;
        optimal.status="shortened_step_unavailable";
    }
    const auto &rig = optimal.rig;
    std::ofstream fit_report(out/"original-refit.json");
    fit_report << std::setprecision(17) << "{\"status\":\"" << optimal.status
               << "\",\"training_anchors\":" << training.size() << ",\"rank\":" << optimal.rank
               << ",\"parameters\":" << optimal.parameters << ",\"steps\":" << optimal.steps
               << ",\"initial_training_loss\":" << optimal.initial_loss
               << ",\"final_training_loss\":" << optimal.final_loss;
    if (half_step && optimal.steps)
        fit_report << ",\"candidate_step_fraction\":0.5,\"training_loss_refers_to_full_fit\":true";
    fit_report << ",\"panorama_permitted\":false}\n";
    finish(fit_report);
    if (!optimal.steps)
        return {baseline,{original_trials.begin(),original_trials.end()},false,out};

    const auto path = out/"refit";
    fs::create_directories(path);
    std::ofstream evidence(path/"fixed-original-anchors.csv"), poses(path/"poses.csv"), rgb(path/"original-rgb.csv");
    evidence << std::setprecision(17) << "claim,source,target,before_px,after_px\n";
    rgb << std::setprecision(17) << trial_header;
    write_poses(poses,rig.poses);
    const auto valid = [](double error) { return std::isfinite(error) && error >= 0; };
    const double drift_limit = NativeImageGeometryConfig{}.maximum_p95_drift;
    std::size_t heldout = 0, before_ok = 0, after_ok = 0,lost_anchors = 0;
    std::vector<double> old_error,new_error;
    for (std::size_t i = 0; i < anchors.size(); ++i) {
        if (!anchors[i] || !working.claims[i].held_out)
            continue;
        const auto &m = *anchors[i];
        const auto a = fisheye_original_error(grids,baseline,m),b = fisheye_original_error(grids,rig,m);
        evidence << i << ',' << m.source << ',' << m.target << ',' << (valid(a) ? a : -1) << ','
                 << (valid(b) ? b : -1) << '\n';
        ++heldout;
        before_ok += a <= drift_limit;
        after_ok += b <= drift_limit;
        lost_anchors += a <= drift_limit && b > drift_limit;
        if (valid(a) && valid(b)) {
            old_error.push_back(a);
            new_error.push_back(b);
        }
    }
    const auto p95 = [](std::vector<double> v) {
        std::ranges::sort(v);
        return v.empty() ? -1. : v[(v.size()-1)*95/100];
    };
    const auto sensors = original_sensors(input,rig);
    std::size_t tested = 0,passed = 0,gained = 0,lost = 0, prior_passed = 0, overlaps = 0;
    std::vector<NativeTrial> new_trials(claims.size());
    for (const auto &row : working.pairs) {
        const auto a = row.first,b = row.second;
        if (!row.held_out || !rig.poses[a] || !rig.poses[b])
            continue;
        const auto source = read_bound(input[a]),target = read_bound(input[b]);
        const auto maps = original_maps(input,sensors,rig,a,b);
        for (std::size_t i = 0; i < claims.size(); ++i) {
            const auto &claim = claims[i];
            if (claim.source != a || claim.target != b || !working.claims[i].held_out)
                continue;
            const auto q = *project(input[a].to_original,claim.points.left);
            if (!supplemental_windows.empty()) {
                const auto next = maps[0](q);
                overlaps += conflicts_at(q,supplemental_windows[a]) ||
                            (next && conflicts_at(*next,supplemental_windows[b]));
            }
            const auto r = audit_patch(source,target,q,maps[0],maps[1],table,patch_config());
            new_trials[i] = r;
            write_trial(rgb,a,b,i,q,r);
            ++tested;
            passed += r.pass;
            gained += r.pass && !original_trials[i].pass;
            lost += !r.pass && original_trials[i].pass;
            prior_passed += original_trials[i].pass;
        }
    }
    const auto nominal = render_nominal_sphere(path,input,sensors,rig.poses,table);
    fs::copy_file(out/"sources.csv",path/"sources.csv");
    fs::copy_file(out/"claims.csv",path/"claims.csv");
    std::ofstream stats(path/"metrics.json");
    const auto before_p95 = p95(old_error),after_p95 = p95(new_error);
    const bool nonregression = overlaps == 0 && lost == 0 && lost_anchors == 0 && old_error.size() == heldout &&
                               before_p95 >= 0 && after_p95 <= before_p95 &&
                               (gained > 0 || after_p95 < before_p95);
    stats << std::setprecision(17) << "{\"projection\":\""
          << projection_name(rig.lens)
          << "\",\"focal_per_short_side\":" << rig.focal << ",\"radial_bend\":" << rig.radial_bend
          << ",\"heldout_anchors\":" << heldout << ",\"common_finite_anchors\":" << old_error.size()
          << ",\"anchors_within_2px_before\":" << before_ok << ",\"anchors_within_2px_after\":" << after_ok
          << ",\"lost_qualified_anchors\":" << lost_anchors
          << ",\"common_anchor_p95_before\":" << before_p95 << ",\"common_anchor_p95_after\":" << after_p95
          << ",\"native_trials\":" << tested << ",\"native_rgb_pass\":" << passed
          << ",\"native_rgb_gained\":" << gained << ",\"native_rgb_lost\":" << lost
          << ",\"nominal_spherical_centres\":" << nominal;
    if (!supplemental.empty())
        stats << ",\"supplemental_training_anchors\":" << supplemental.size()
              << ",\"supplemental_window_overlaps_on_candidate\":" << overlaps;
    if (centre_policy == FisheyeCentrePolicy::shared || radial_policy == FisheyeRadialPolicy::quintic)
        stats << ",\"optical_shift_x_per_short_side\":" << rig.centre_shift_per_short_side.x
              << ",\"optical_shift_y_per_short_side\":" << rig.centre_shift_per_short_side.y;
    if (rig.view_centres) {
        const auto &[a,b]=*rig.view_centres;
        stats << ",\"optical_centres_per_short_side\":[[" << a.x << ',' << a.y << "],[" << b.x << ',' << b.y << "]]";
    }
    if (radial_policy == FisheyeRadialPolicy::quintic || rig.outer_radial_bend != 0)
        stats << ",\"outer_radial_bend\":" << rig.outer_radial_bend;
    if (!supplemental.empty() || centre_policy == FisheyeCentrePolicy::shared ||
        radial_policy == FisheyeRadialPolicy::quintic || rig.view_centres)
        stats << ",\"prior_native_rgb_pass\":" << prior_passed
              << ",\"verified_candidate_nonregression\":" << std::boolalpha << nonregression;
    stats
          << ",\"spherical_grid_centres\":524288,\"panorama_permitted\":false}\n";
    finish(stats);
    finish(rgb);
    finish(poses);
    finish(evidence);
    return {rig,std::move(new_trials),nonregression,path};
}
void copy_native_reference(const fs::path &root,const fs::path &out,const fs::path &calibration = {}) {
    const auto reference = calibration.empty() ? root/"refit" : calibration;
    for (const auto *name : {"claims.csv","sources.csv","poses.csv","metrics.json","original-rgb.csv"})
        fs::copy_file(reference/name,out/name);
    fs::copy_file(root/"original-anchors.csv",out/"original-anchors.csv");
}
OriginalCalibrationReview review_optical_centre(const fs::path &root,std::span<const BoundPhoto> input,
                                                 const FisheyeRotationReview &working,
                                                 std::span<const SeriesFitMatch> claims,
                                                 std::span<const std::optional<SeriesFitMatch>> measured,
                                                 const OriginalCalibrationReview &prior,
                                                 const std::array<double,256> &table) {
    if (!fs::exists(root/"refit/metrics.json"))
        return prior;
    const auto out = root/"optical-centre";
    fs::create_directories(out);
    copy_native_reference(root,out);
    auto trial = review_original_refit(out,input,prior.rig,working,claims,measured,prior.trials,table,
                                       {},{},FisheyeCentrePolicy::shared);
    std::ofstream selection(out/"selection.json");
    selection << "{\"selected_for_aperture_and_plane_diagnostics\":" << std::boolalpha << trial.nonregression
              << ",\"panorama_permitted\":false}\n";
    finish(selection);
    std::cout << "Shared optical centre "
              << (trial.nonregression ? "passed frozen original guards" : "refused by frozen original guards")
              << std::endl;
    return trial.nonregression ? std::move(trial) : prior;
}
std::optional<OriginalCalibrationReview> review_dual_optical_centres(
        const fs::path &root,std::span<const BoundPhoto> input,const FisheyeRotationReview &working,
        std::span<const SeriesFitMatch> claims,std::span<const std::optional<SeriesFitMatch>> measured,
        const FisheyeOriginalRig &seed,const OriginalCalibrationReview &prior,const std::array<double,256> &table,
        bool half_step) {
    const auto out=root/"dual-optical-centres";
    fs::create_directories(out);
    std::size_t heldout=0;
    for (std::size_t i=0;i<measured.size();++i)
        heldout+=measured[i].has_value() && working.claims[i].held_out;
    const bool supported=input.size()==2 && working.training_graph_connected && working.heldout_graph_connected &&
                         seed.poses[0] && seed.poses[1] && heldout>=GeometryConfig{}.minimum_inliers;
    std::optional<OriginalCalibrationReview> trial;
    if (supported) {
        copy_native_reference(root,out,prior.ledger);
        trial=review_original_refit(out,input,prior.rig,working,claims,measured,prior.trials,table,
                                    {},{},FisheyeCentrePolicy::two_views,FisheyeRadialPolicy::cubic,&seed,half_step);
    }
    const bool selected=trial && trial->nonregression;
    std::ofstream decision(out/"selection.json");
    decision<<"{\"selected_for_aperture_and_plane_diagnostics\":"<<std::boolalpha<<selected
            <<",\"heldout_native_anchors\":"<<heldout
            <<",\"status\":\""<<(selected ? "selected" : !supported ? "insufficient_independent_original_pair"
                : trial->rig.view_centres ? "frozen_original_guard_refused" : "fit_unavailable")
            <<"\",\"panorama_permitted\":false}\n";
    finish(decision);
    return selected ? std::move(trial) : std::nullopt;
}
OriginalCalibrationReview review_radial_shape(const fs::path &root,std::span<const BoundPhoto> input,
                                               const FisheyeRotationReview &working,
                                               std::span<const SeriesFitMatch> claims,
                                               std::span<const std::optional<SeriesFitMatch>> measured,
                                               const OriginalCalibrationReview &prior,
                                               const std::array<double,256> &table) {
    if (!fs::exists(prior.ledger/"fixed-original-anchors.csv"))
        return prior;
    const auto out = root/"radial-shape";
    fs::create_directories(out);
    copy_native_reference(root,out,prior.ledger);
    auto trial = review_original_refit(out,input,prior.rig,working,claims,measured,prior.trials,table,
                                       {},{},FisheyeCentrePolicy::fixed,FisheyeRadialPolicy::quintic);
    std::ofstream selection(out/"selection.json");
    selection << "{\"selected_for_aperture_and_plane_diagnostics\":" << std::boolalpha << trial.nonregression
              << ",\"panorama_permitted\":false}\n";
    finish(selection);
    std::cout << "Higher-order radial shape "
              << (trial.nonregression ? "passed frozen original guards" : "refused by frozen original guards")
              << std::endl;
    return trial.nonregression ? std::move(trial) : prior;
}
std::optional<FisheyeRadialProfile> guard_training_profile(const fs::path &ledger,
        std::span<const BoundPhoto> input,std::span<const FisheyeImageGrid> grids,
        const FisheyeOriginalRig &baseline,const FisheyeProfileFit &fit,
        std::span<const SeriesFitMatch> training,const std::array<double,256> &table) {
    struct Trial {
        FisheyeOriginalRig rig;
        std::vector<FisheyeSensor> sensors;
        double fraction,geometric_sum=0;
        std::size_t lost_geometry=0,lost_rgb=0;
    };
    std::vector<Trial> trials;
    // Bounded backtracking along a segment between two monotone curves.
    for (int exponent=0;exponent<8;++exponent) {
        const double fraction=std::ldexp(1.,-exponent);
        auto rig=baseline;
        rig.radial_profile=fit.seed_profile;
        auto &coefficients=rig.radial_profile->coefficients;
        for (std::size_t i=0;i<coefficients.size();++i)
            coefficients[i]=std::lerp(coefficients[i],fit.profile->coefficients[i],fraction);
        trials.push_back({rig,original_sensors(input,rig),fraction});
    }
    const auto sensors=original_sensors(input,baseline);
    const auto drift_limit=patch_config().maximum_p95_drift;
    const auto rgb_limit=NativeBlendConfig{}.maximum_colour_difference;
    double baseline_sum=0;
    std::size_t protected_rgb=0;
    while (!training.empty()) {
        const auto a=training.front().source,b=training.front().target;
        const auto end=std::ranges::find_if(training,[&](const auto &row){return row.source!=a || row.target!=b;});
        const auto pair=training.first(std::distance(training.begin(),end));
        training=training.subspan(pair.size());
        const auto source=read_bound(input[a]),target=read_bound(input[b]);
        const auto old_maps=original_maps(input,sensors,baseline,a,b);
        std::vector<NativeCoordinateMap> forwards;
        for (const auto &trial:trials)
            forwards.push_back(original_maps(input,trial.sensors,trial.rig,a,b)[0]);
        for (const auto &row:pair) {
            const auto p=row.points.left,measured=row.points.right;
            const double old_error=fisheye_original_error(grids,baseline,row);
            baseline_sum+=old_error;
            const auto reference=native_rgb(source,p,table);
            const auto colour=[&](const NativeCoordinateMap &map) {
                const auto q=map(p);
                // These taps must stay inside the already reserved training crop.
                if (!q || !sample_centre(target,*q) ||
                    std::max(std::abs(q->x-measured.x),std::abs(q->y-measured.y))>original_crop_radius-1)
                    return std::numeric_limits<double>::infinity();
                const auto rgb=native_rgb(target,*q,table);
                return std::max({std::abs(rgb[0]-reference[0]),std::abs(rgb[1]-reference[1]),
                                 std::abs(rgb[2]-reference[2])});
            };
            const bool protected_sample=old_error<=drift_limit && colour(old_maps[0])<=rgb_limit;
            protected_rgb+=protected_sample;
            for (std::size_t i=0;i<trials.size();++i) {
                auto &trial=trials[i];
                const auto error=fisheye_original_error(grids,trial.rig,row);
                trial.geometric_sum+=error;
                trial.lost_geometry+=old_error<=drift_limit && error>drift_limit;
                trial.lost_rgb+=protected_sample && colour(forwards[i])>rgb_limit;
            }
        }
    }
    std::ofstream report(ledger/"profile-training-guard.csv");
    report<<std::setprecision(17)<<"fraction,protected_rgb,lost_rgb,lost_geometry,baseline_sum_px,candidate_sum_px,chosen\n";
    std::optional<FisheyeRadialProfile> chosen;
    for (const auto &trial:trials) {
        const bool take=!chosen && protected_rgb && !trial.lost_rgb && !trial.lost_geometry &&
                        std::isfinite(baseline_sum) && trial.geometric_sum<baseline_sum;
        if (take)
            chosen=trial.rig.radial_profile;
        report<<trial.fraction<<','<<protected_rgb<<','<<trial.lost_rgb<<','<<trial.lost_geometry<<','
              <<(std::isfinite(baseline_sum)?baseline_sum:-1.)<<','
              <<(std::isfinite(trial.geometric_sum)?trial.geometric_sum:-1.)<<','<<take<<'\n';
    }
    finish(report);
    return chosen;
}

std::optional<OriginalCalibrationReview> review_radial_profile(const fs::path &root,std::span<const BoundPhoto> input,
        const FisheyeRotationReview &working,std::span<const SeriesFitMatch> claims,
        const OriginalCalibrationReview &prior,const std::array<double,256> &table) {
    const auto out=root/"radial-profile";
    fs::create_directories(out);
    copy_native_reference(root,out,prior.ledger);
    const auto &baseline=prior.rig;
    const auto sensors=original_sensors(input,baseline);
    std::vector<FisheyeImageGrid> grids;
    std::vector<std::optional<FisheyeAcquiredAperture>> apertures(input.size());
    double limit=0;
    for (std::size_t i=0;i<input.size();++i) {
        const auto &photo=input[i];
        grids.push_back({photo.work,photo.original});
        if (!baseline.poses[i])
            continue;
        const auto original=read_bound(photo);
        const auto measured=measure_fisheye_aperture(original);
        if (measured.aperture || measured.rectangular_corners)
            apertures[i]=FisheyeAcquiredAperture{original.width,original.height,measured.aperture};
        if (!apertures[i])
            continue;
        const auto center=*sensors[i].model_coordinate({0,0,1});
        double radius=0;
        for (double x:{-.5,double(photo.work.width)-.5})
            for (double y:{-.5,double(photo.work.height)-.5})
                radius=std::max(radius,std::hypot(x-center.x,y-center.y));
        if (measured.aperture) {
            const auto &ring=*measured.aperture;
            const Point2d c=*project(photo.to_work,ring.centre);
            const auto enclosing_radius=ring.measured_radius*std::max(photo.to_work[0],photo.to_work[4])+
                                        std::hypot(c.x-center.x,c.y-center.y);
            radius=std::min(radius,enclosing_radius);
        }
        // The measured circle can extend past both horizontal edges in a
        // portrait photo. Invert its radius using the unclipped lens model.
        double lo=0,hi=std::numbers::pi-1e-6;
        for (int step=0;step<48;++step) {
            const double angle=(lo+hi)*.5;
            const auto p=sensors[i].model_coordinate({std::sin(angle),0,std::cos(angle)});
            if (p && p->x-center.x<radius)
                lo=angle;
            else
                hi=angle;
        }
        limit=std::max(limit,hi);
    }
    if (limit>0)
        limit=std::min(limit+std::numbers::pi/512,std::numbers::pi-1e-6);
    std::vector<SeriesFitMatch> training,heldout;
    std::vector<std::pair<SeriesFitMatch,Point2d>> measured_training;
    std::vector<std::size_t> heldout_ids;
    std::ofstream anchors(out/"original-anchors.csv");
    anchors<<std::setprecision(17)<<"claim,source,target,held_out,ax,ay,bx,by,measured_bx,measured_by,valid,status\n";
    OriginalWindows reserved(input.size());
    for (const auto &row:working.pairs) {
        const auto a=row.first,b=row.second;
        if (!apertures[a] || !apertures[b])
            continue;
        const auto source=read_bound(input[a]),target=read_bound(input[b]);
        const auto maps=original_maps(input,sensors,baseline,a,b);
        const auto acquired=[&](std::size_t i,Point2d q){return apertures[i]->contains_interpolation_taps(q);};
        const NativeCoordinateMap forward=[&](Point2d p)->std::optional<Point2d>{
            const auto q=acquired(a,p)?maps[0](p):std::nullopt;
            return q && acquired(b,*q) ? q : std::nullopt;
        };
        const NativeCoordinateMap reverse=[&](Point2d p)->std::optional<Point2d>{
            const auto q=acquired(b,p)?maps[1](p):std::nullopt;
            return q && acquired(a,*q) ? q : std::nullopt;
        };
        for (std::size_t i=0;i<claims.size();++i) {
            const auto &claim=claims[i];
            if (claim.source!=a || claim.target!=b)
                continue;
            const auto p=*project(input[a].to_original,claim.points.left);
            const auto q=*project(input[b].to_original,claim.points.right);
            const auto bound=forward(p);
            if (working.claims[i].held_out) {
                reserved[a].push_back(p);
                if (const auto other=maps[0](p))
                    reserved[b].push_back(*other);
            }
            // This is a proposal search, not the native acceptance threshold.
            if (!bound || !acquired(b,q) || std::hypot(q.x-bound->x,q.y-bound->y)>30)
                continue;
            const auto measured=remeasure_anchor(source,target,{p,q},forward,reverse,table);
            if (!measured.matched || !reverse(*measured.matched))
                continue;
            const auto measured_row=SeriesFitMatch{a,b,{p,*measured.matched},1};
            if (working.claims[i].held_out) {
                heldout.push_back(measured_row);
                heldout_ids.push_back(i);
                reserved[b].push_back(*measured.matched);
                reserved[b].push_back(q);
            } else {
                measured_training.emplace_back(measured_row,q);
            }
            anchors<<i<<','<<a<<','<<b<<','<<working.claims[i].held_out<<','<<p.x<<','<<p.y<<','
                   <<q.x<<','<<q.y<<','<<measured.matched->x<<','<<measured.matched->y<<",1,"<<measured.status<<'\n';
        }
    }
    finish(anchors);
    OriginalWindows train_windows(input.size());
    std::ofstream fitted_points(out/"profile-training.csv");
    fitted_points<<std::setprecision(17)<<"source,target,ax,ay,bx,by,seed_x,seed_y\n";
    for (const auto &[m,seed]:measured_training) {
        if (conflicts_at(m.points.left,reserved[m.source]) ||
            conflicts_at(m.points.right,reserved[m.target]) || conflicts_at(seed,reserved[m.target]))
            continue;
        training.push_back(m);
        train_windows[m.source].push_back(m.points.left);
        train_windows[m.target].push_back(m.points.right);
        train_windows[m.target].push_back(seed);
        fitted_points<<m.source<<','<<m.target<<','<<m.points.left.x<<','<<m.points.left.y<<','
                     <<m.points.right.x<<','<<m.points.right.y<<','<<seed.x<<','<<seed.y<<'\n';
    }
    finish(fitted_points);
    const auto fit=limit>0 ? refine_fisheye_profile(grids,baseline,limit,training):FisheyeProfileFit{};
    const auto open_summary=[&](const fs::path &ledger,std::size_t rank,std::size_t steps) {
        std::ofstream summary(ledger/"selection.json");
        summary<<std::setprecision(17)<<"{\"training\":"<<training.size()<<",\"heldout\":"<<heldout.size()
               <<",\"rank\":"<<rank<<",\"steps\":"<<steps<<",\"angle_limit_rad\":"<<limit;
        return summary;
    };
    const auto evaluate=[&](const fs::path &ledger,FisheyeOriginalRig candidate,
                            const OriginalCalibrationReview &protected_rig,std::ofstream &selection,bool joint) {
        const auto candidate_sensors=original_sensors(input,candidate);
        const auto path=ledger/"refit";
        fs::create_directories(path);
        std::ofstream evidence(path/"fixed-original-anchors.csv"),rgb(path/"original-rgb.csv");
        evidence<<std::setprecision(17)<<"claim,source,target,before_px,after_px\n";
        rgb<<std::setprecision(17)<<trial_header;
        const auto threshold=patch_config().maximum_p95_drift;
        std::vector<double> before,after;
        std::size_t lost=0,gained=0,rgb_lost=0,rgb_pass=0,trials=0,overlaps_count=0;
        bool all_finite=true;
        for (std::size_t i=0;i<heldout.size();++i) {
            const auto &m=heldout[i];
            const auto a=fisheye_original_error(grids,protected_rig.rig,m),b=fisheye_original_error(grids,candidate,m);
            all_finite &= std::isfinite(a) && std::isfinite(b);
            lost+=(a<=threshold && b>threshold);
            gained+=(a>threshold && b<=threshold);
            before.push_back(a);after.push_back(b);
            evidence<<heldout_ids[i]<<','<<m.source<<','<<m.target<<','<<(std::isfinite(a)?a:-1.)<<','
                    <<(std::isfinite(b)?b:-1.)<<'\n';
        }
        std::ofstream colour_losses(ledger/"profile-rgb-losses.csv");
        colour_losses<<std::setprecision(17)<<"claim,before_rgb,projected_rgb,measured_rgb,projected_drift_px\n";
        std::vector<NativeTrial> results(claims.size());
        for (const auto &row:working.pairs) {
            const auto a=row.first,b=row.second;
            if (!row.held_out || !candidate.poses[a] || !candidate.poses[b])
                continue;
            const auto source=read_bound(input[a]),target=read_bound(input[b]);
            const auto maps=original_maps(input,candidate_sensors,candidate,a,b);
            for (std::size_t i=0;i<claims.size();++i) {
                const auto &claim=claims[i];
                if (claim.source!=a || claim.target!=b || !working.claims[i].held_out)
                    continue;
                const auto q=*project(input[a].to_original,claim.points.left);
                const auto other=maps[0](q);
                overlaps_count+=conflicts_at(q,train_windows[a]) ||
                    (other && conflicts_at(*other,train_windows[b]));
                const auto trial=audit_patch(source,target,q,maps[0],maps[1],table,patch_config());
                results[i]=trial;
                ++trials;
                rgb_pass+=trial.pass;
                rgb_lost+=protected_rig.trials[i].pass && !trial.pass;
                if (protected_rig.trials[i].pass && !trial.pass) {
                    double matched_gap=-1;
                    if (trial.matched) {
                        const auto u=native_rgb(source,q,table),v=native_rgb(target,*trial.matched,table);
                        matched_gap=0;
                        for (std::size_t k=0;k<3;++k)
                            matched_gap=std::max(matched_gap,std::abs(u[k]-v[k]));
                    }
                    colour_losses<<i<<','<<protected_rig.trials[i].colour_gap<<','<<trial.colour_gap<<','
                                 <<matched_gap<<','<<trial.drift<<'\n';
                }
                write_trial(rgb,a,b,i,q,trial);
            }
        }
        finish(evidence);
        finish(rgb);
        finish(colour_losses);
        const auto p95=[](std::vector<double> values) {
            std::ranges::sort(values);
            return values.empty() ? -1. : values[(values.size()-1)*95/100];
        };
        const auto old=p95(before),updated=p95(after);
        const bool selected=heldout.size()>=GeometryConfig{}.minimum_inliers && all_finite &&
            !lost && !rgb_lost && !overlaps_count && updated<=old && (gained || updated<old);
        selection<<",\"prior_p95\":"<<(std::isfinite(old)?old:-1.)
                 <<",\"candidate_p95\":"<<(std::isfinite(updated)?updated:-1.)
                 <<",\"lost_geometric_passes\":"<<lost<<",\"gained_geometric_passes\":"<<gained
                 <<",\"lost_rgb_passes\":"<<rgb_lost<<",\"overlapping_rgb_windows\":"<<overlaps_count
                 <<",\"selected_for_aperture_and_plane_diagnostics\":"<<std::boolalpha<<selected
                 <<",\"panorama_permitted\":false}\n";
        fs::copy_file(protected_rig.ledger/"sources.csv",path/"sources.csv");
        fs::copy_file(protected_rig.ledger/"claims.csv",path/"claims.csv");
        std::ofstream poses(path/"poses.csv"),metrics(path/"metrics.json");
        write_poses(poses,candidate.poses);
        finish(poses);
        const auto nominal=render_nominal_sphere(path,input,candidate_sensors,candidate.poses,table);
        metrics<<std::setprecision(17)<<"{\"projection\":\""
               <<projection_name(candidate.lens)
               <<"\",\"focal_per_short_side\":"<<candidate.focal<<",\"radial_bend\":"<<candidate.radial_bend
               <<",\"outer_radial_bend\":"<<candidate.outer_radial_bend
               <<",\"optical_shift_x_per_short_side\":"<<candidate.centre_shift_per_short_side.x
               <<",\"optical_shift_y_per_short_side\":"<<candidate.centre_shift_per_short_side.y
               <<(joint ? ",\"joint_radial_profile\":true" : ",\"profile_training_guard\":true")
               <<",\"radial_profile\":["<<candidate.radial_profile->angle_limit;
        for (const auto v:candidate.radial_profile->coefficients)
            metrics<<','<<v;
        metrics<<"],\"native_trials\":"<<trials<<",\"native_rgb_pass\":"<<rgb_pass
               <<",\"nominal_spherical_centres\":"<<nominal
               <<",\"spherical_grid_centres\":524288,\"panorama_permitted\":false}\n";
        finish(metrics);
        finish(selection);
        return OriginalCalibrationReview{std::move(candidate),std::move(results),selected,path};
    };
    std::optional<OriginalCalibrationReview> sequential;
    auto selection=open_summary(out,fit.rank,fit.steps);
    auto seed=baseline;
    if (fit.profile)
        seed.radial_profile=guard_training_profile(out,input,grids,baseline,fit,training,table);
    if (seed.radial_profile) {
        sequential=evaluate(out,seed,prior,selection,false);
    } else {
        selection<<",\"status\":\""<<(fit.profile ? "profile_training_guard_refused" : "profile_not_observable")
                 <<"\",\"selected_for_aperture_and_plane_diagnostics\":false,\"panorama_permitted\":false}\n";
        finish(selection);
        seed.radial_profile=fit.seed_profile;
    }
    if (!seed.radial_profile)
        return sequential;
    const auto joint=refine_fisheye_originals(grids,seed,training,FisheyeCentrePolicy::shared);
    if (!joint.steps)
        return sequential;
    const auto &protected_rig=sequential && sequential->nonregression ? *sequential : prior;
    const auto ledger=root/"radial-profile-joint";
    fs::create_directories(ledger);
    copy_native_reference(root,ledger,protected_rig.ledger);
    fs::copy_file(out/"original-anchors.csv",ledger/"original-anchors.csv",fs::copy_options::overwrite_existing);
    fs::copy_file(out/"profile-training.csv",ledger/"profile-training.csv");
    auto joint_report=open_summary(ledger,joint.rank,joint.steps);
    auto evaluated=evaluate(ledger,joint.rig,protected_rig,joint_report,true);
    std::cout<<"Joint original optics and poses "
             <<(evaluated.nonregression ? "passed frozen original guards" : "refused by frozen original guards")
             <<std::endl;
    if (evaluated.nonregression)
        return evaluated;
    return sequential;
}

#include "fisheye_bearing_profile.inc"

FisheyeSensor plane_camera(const BoundPhoto &f,const FisheyeOriginalRig &rig,std::optional<Point2d> shift) {
    if (!shift)
        return rig.sensor(f.work);
    auto shifted=rig;
    shifted.centre_shift_per_short_side=*shift;
    return shifted.sensor(f.work);
}
using FloorTransfer = std::function<std::array<NativeCoordinateMap,2>(std::size_t reference)>;
void review_floor_gap(const fs::path &out,std::span<const BoundPhoto> photos,std::span<const RgbImage> work,
                      std::size_t f,const RgbImage &original,const FisheyeSensor &camera,const FisheyePlaneMap &plane,
                      const OpticalCoverageSnapshot &coverage,const FloorTransfer &maps,
                      const std::array<double,256> &table) {
    const auto width=coverage.width,height=width/2;
    if (coverage.owners.size() != width*height)
        throw std::logic_error("Floor gap review received a different spherical grid");
    fs::create_directories(out);
    std::vector<Point2d> gaps;
    for (std::size_t i = 0; i < coverage.owners.size(); ++i) {
        if (coverage.owners[i])
            continue;
        const auto local = plane.source(equirectangular_direction({double(i%width),double(i/width)},width,height));
        const auto q = local ? camera.coordinate(*local) : std::nullopt;
        const auto p = q ? project(photos[f].to_original,*q) : std::nullopt;
        if (p && sample_centre(original,*p))
            gaps.push_back(*p);
    }
    if (gaps.empty())
        return;
    Point2d lo = gaps.front(),hi = gaps.front();
    for (const auto &p : gaps) {
        lo.x = std::min(lo.x,p.x);
        lo.y = std::min(lo.y,p.y);
        hi.x = std::max(hi.x,p.x);
        hi.y = std::max(hi.y,p.y);
    }
    const auto lower_x = std::max(0.,lo.x-2*original_crop_radius),
               lower_y = std::max(0.,lo.y-2*original_crop_radius),
               upper_x = std::min(double(original.width-1),hi.x+2*original_crop_radius),
               upper_y = std::min(double(original.height-1),hi.y+2*original_crop_radius);
    const auto patch = patch_config();
    const auto stride = std::max(4.*patch.patch_radius,std::ceil(std::sqrt((upper_x-lower_x)*(upper_y-lower_y)/500.)));
    struct Query {
        Point2d point;
        std::size_t band = 0,tested = 0,passed = 0;
    };
    std::vector<Query> queries;
    for (double y = std::ceil(lower_y/stride)*stride; y <= upper_y; y += stride)
        for (double x = std::ceil(lower_x/stride)*stride; x <= upper_x; x += stride)
            queries.push_back({{x,y}});
    const auto local_count = queries.size();
    std::array<std::size_t,4> band_trials{},band_passes{};
    for (std::size_t band = 1; band < band_trials.size(); ++band) {
        const auto factor = double(1U<<band);
        const auto outer = 2*original_crop_radius*factor,inner = outer/2;
        const auto step = stride*factor;
        const auto left = std::max(0.,lo.x-outer),right = std::min(double(original.width-1),hi.x+outer),
                   top = std::max(0.,lo.y-outer),bottom = std::min(double(original.height-1),hi.y+outer);
        for (double y = std::ceil(top/step)*step; y <= bottom; y += step)
            for (double x = std::ceil(left/step)*step; x <= right; x += step)
                if (x < lo.x-inner || x > hi.x+inner || y < lo.y-inner || y > hi.y+inner)
                    queries.push_back({{x,y},band});
    }
    std::ofstream ledger(out/"gap-neighbourhood-audit.csv");
    std::ofstream wide(out/"gap-outer-audit.csv");
    ledger << std::setprecision(17) << "query,reference,source_x,source_y,drift_px,colour_gap,passed,status\n";
    wide << std::setprecision(17) << "query,reference,source_x,source_y,drift_px,colour_gap,passed,status,band\n";
    std::size_t attempted = 0,passed = 0;
    for (std::size_t r = 0; r < photos.size(); ++r) {
        if (r == f || !coverage.apertures[r])
            continue;
        const auto target = read_bound(photos[r]);
        const auto base = maps(r);
        const auto &aperture = *coverage.apertures[r];
        const NativeCoordinateMap forward = [&](Point2d p) -> std::optional<Point2d> {
            const auto q = base[0](p);
            return q && sample_centre(target,*q) && aperture.contains_interpolation_taps(*q) ? q : std::nullopt;
        };
        const NativeCoordinateMap backward = [&](Point2d p) -> std::optional<Point2d> {
            return sample_centre(target,p) && aperture.contains_interpolation_taps(p) ? base[1](p) : std::nullopt;
        };
        for (std::size_t i = 0; i < queries.size(); ++i) {
            auto &query = queries[i];
            const auto p = query.point;
            if (!forward(p))
                continue;
            const auto trial = audit_patch(original,target,p,forward,backward,table,patch);
            attempted += query.band == 0;
            ++band_trials[query.band];
            ++query.tested;
            passed += query.band == 0 && trial.pass;
            band_passes[query.band] += trial.pass;
            query.passed += trial.pass;
            auto &file = query.band == 0 ? ledger : wide;
            file << i << ',' << r << ',' << p.x << ',' << p.y << ',' << trial.drift << ','
                 << trial.colour_gap << ',' << trial.pass << ',' << trial.status;
            if (query.band)
                file << ',' << query.band;
            file << '\n';
        }
    }
    finish(ledger);
    finish(wide);
    std::size_t distinct = 0, corroborated = 0;
    double closest = std::numeric_limits<double>::infinity();
    double closest_any = std::numeric_limits<double>::infinity();
    for (const auto &q : queries) {
        distinct += q.band == 0 && q.passed != 0;
        corroborated += q.band == 0 && q.passed >= 2;
        if (q.passed)
            for (const auto &p : gaps) {
                const auto distance = std::hypot(p.x-q.point.x,p.y-q.point.y);
                closest_any = std::min(closest_any,distance);
                if (q.band == 0)
                    closest = std::min(closest,distance);
            }
    }
    std::ofstream report(out/"gap-metrics.json");
    report << std::setprecision(17) << "{\"projectable_gap_centres\":" << gaps.size()
           << ",\"native_roi\":[" << lo.x << ',' << lo.y << ',' << hi.x << ',' << hi.y
           << "],\"frozen_local_lattice\":" << local_count << ",\"original_pair_trials\":" << attempted
           << ",\"original_pair_passes\":" << passed << ",\"distinct_supported_points\":" << distinct
           << ",\"points_with_two_reference_views\":" << corroborated
           << ",\"closest_supported_point_px\":" << (std::isfinite(closest) ? closest : -1.)
           << ",\"wider_lattices_trials\":[" << band_trials[1] << ',' << band_trials[2] << ',' << band_trials[3]
           << "],\"wider_lattices_passes\":[" << band_passes[1] << ',' << band_passes[2] << ',' << band_passes[3]
           << "],\"nearest_supported_point_across_lattices_px\":" << (std::isfinite(closest_any) ? closest_any : -1.)
           << ",\"ground_pixels_composited\":0,\"panorama_permitted\":false}\n";
    finish(report);
    using namespace panorama::detail::raster;
    Canvas picture(830,626);
    picture.text(20,20,"FLOOR PHOTO / LOCAL ORIGINAL RGB AUDIT",2);
    const auto &image = work[f];
    picture.fit(image,20,52,790,527);
    const auto factor = std::min(790./image.width,527./image.height);
    const auto left = 20+(790-std::size_t(image.width*factor))/2,
               top = 52+(527-std::size_t(image.height*factor))/2;
    const auto mark = [&](Point2d p,Colour c) {
        const auto q = *project(photos[f].to_work,p);
        if (q.x < 0 || q.y < 0 || q.x >= image.width || q.y >= image.height)
            return;
        picture.rectangle(left+std::size_t(q.x*factor),top+std::size_t(q.y*factor),3,3,c);
    };
    for (const auto &q : queries)
        if (q.tested && (!q.band || q.passed))
            mark(q.point,q.passed ? Colour{143,251,101} : Colour{255,152,77});
    for (const auto &p : gaps)
        mark(p,{61,225,252});
    picture.text(20,595,"CYAN PROJECTED GAP / GREEN ORIGINAL RGB PASS / ORANGE FAILED NATIVE CHECK",1);
    picture.save(out/"gap-local-evidence.png");
    std::cout << "Ground gap F" << f << ' ' << gaps.size() << " candidate centres, " << passed
              << '/' << attempted << " local original RGB, " << band_passes[1]+band_passes[2]+band_passes[3]
              << " wider confirmations" << std::endl;
}
void review_plane_attachments(const fs::path &root,std::span<const BoundPhoto> photos,std::span<const RgbImage> work,
                              const FisheyeOriginalRig &rig,const FisheyeRotationReview &working,
                              std::span<const SeriesFitMatch> claims,const std::array<double,256> &table,
                              const OpticalCoverageSnapshot *coverage = nullptr) {
    const auto sensors = original_sensors(photos,rig);
    std::vector<SeriesFrame> frames;
    std::vector<FisheyeImageGrid> grids;
    for (const auto &p : photos) {
        frames.push_back(p.work);
        grids.push_back({p.work,p.original});
    }
    for (std::size_t f = 0; f < photos.size(); ++f) {
        if (rig.poses[f])
            continue;
        const auto out = root/("plane-F"+std::to_string(f));
        fs::create_directories(out);
        std::vector<FisheyePlaneClaim> matches;
        std::vector<std::size_t> ids;
        for (std::size_t i = 0; i < claims.size(); ++i) {
            const auto &m = claims[i];
            if (m.source == f && rig.poses[m.target]) {
                matches.push_back({m.target,m.points.left,m.points.right,working.claims[i].held_out});
                ids.push_back(i);
            } else if (m.target == f && rig.poses[m.source]) {
                matches.push_back({m.source,m.points.right,m.points.left,working.claims[i].held_out});
                ids.push_back(i);
            }
        }
        const auto fit = fit_fisheye_plane(frames[f],frames,rig,matches);
        std::size_t raw_trials = 0, raw_pass = 0, training_anchors = 0, heldout_anchors = 0;
        if (fit.plane) {
            const auto p = *fit.plane;
            const auto write_map = [&](const fs::path &path,const FisheyePlaneMap &model) {
                std::ofstream matrix(path);
                matrix << std::setprecision(17) << "kind,v0,v1,v2,v3,v4,v5,v6,v7,v8\n";
                const auto write_matrix = [&](std::string_view key, const Homography &h) {
                    matrix << key;
                    for (const auto v : h)
                        matrix << ',' << v;
                    matrix << '\n';
                };
                write_matrix("source_to_world",model.source_to_world);
                write_matrix("world_to_source",model.world_to_source);
                write_matrix("hemisphere_axes",{model.source_axis.x,model.source_axis.y,model.source_axis.z,
                                               model.world_axis.x,model.world_axis.y,model.world_axis.z,0,0,0});
                finish(matrix);
            };
            write_map(out/"plane-map.csv",p);
            std::ofstream ledger(out/"observations.csv");
            ledger << std::setprecision(17)
                   << "claim,reference,held_out,working_error_px,original_attached_x,original_attached_y,"
                      "original_seed_x,original_seed_y,measured_target_x,measured_target_y,anchor_valid,anchor_status,"
                      "audit_valid,audit_drift_px,audit_rgb_difference,audit_status\n";
            const auto source = read_bound(photos[f]);
            std::vector<std::vector<CorrespondenceLine>> lines(photos.size());
            std::vector<std::size_t> working_hits(photos.size());
            std::vector<FisheyePlaneClaim> original_anchors;
            std::vector<std::size_t> anchor_ids;
            std::vector<bool> prior_pass(matches.size());
            const auto maps = [&](FisheyePlaneMap model,std::size_t j,std::optional<Point2d> shift = {}) {
                const auto r = *rig.poses[j],ri = transpose(r);
                const auto camera = plane_camera(photos[f],rig,shift);
                return std::array<NativeCoordinateMap,2>{
                    [&,model,j,ri,camera](Point2d q) -> std::optional<Point2d> {
                        const auto a = project(photos[f].to_work,q);
                        const auto d = a ? camera.direction(*a) : std::nullopt;
                        const auto w = d ? model.direction(*d) : std::nullopt;
                        const auto b = w ? sensors[j].coordinate(rotate(ri,*w)) : std::nullopt;
                        return b ? project(photos[j].to_original,*b) : std::nullopt;
                    },
                    [&,model,j,r,camera](Point2d q) -> std::optional<Point2d> {
                        const auto b = project(photos[j].to_work,q);
                        const auto d = b ? sensors[j].direction(*b) : std::nullopt;
                        const auto w = d ? model.source(rotate(r,*d)) : std::nullopt;
                        const auto a = w ? camera.coordinate(*w) : std::nullopt;
                        return a ? project(photos[f].to_original,*a) : std::nullopt;
                    }
                };
            };
            for (std::size_t j = 0; j < photos.size(); ++j) {
                if (!rig.poses[j] || !std::ranges::any_of(matches,[&](const auto &m){return m.reference == j;}))
                    continue;
                const auto target = read_bound(photos[j]);
                const auto transfer = maps(p,j);
                for (std::size_t i = 0; i < matches.size(); ++i) {
                    const auto &m = matches[i];
                    if (m.reference != j)
                        continue;
                    const bool near = fit.errors[i] >= 0 && fit.errors[i] <= GeometryConfig{}.inlier_threshold;
                    const auto a = *project(photos[f].to_original,m.attached);
                    const auto b = *project(photos[j].to_original,m.reference_pixel);
                    const auto m_anchor = near ? remeasure_anchor(source,target,{a,b},transfer[0],transfer[1],table) : NativeTrial{};
                    const auto q = m_anchor.matched.value_or(Point2d{-1,-1});
                    if (m_anchor.matched) {
                        training_anchors += !m.held_out;
                        heldout_anchors += m.held_out;
                        original_anchors.push_back({j,a,q,m.held_out});
                        anchor_ids.push_back(ids[i]);
                    }
                    const auto strict = m.held_out
                        ? audit_patch(source,target,a,transfer[0],transfer[1],table,patch_config()) : NativeTrial{};
                    if (m.held_out) {
                        ++raw_trials;
                        raw_pass += strict.pass;
                        prior_pass[i] = strict.pass;
                        working_hits[j] += near;
                        lines[j].push_back({
                            std::size_t(m.attached.x),std::size_t(m.attached.y),
                            std::size_t(m.reference_pixel.x),std::size_t(m.reference_pixel.y),
                            strict.pass ? LineAssessment::Consistent :
                            near ? LineAssessment::Borderline : LineAssessment::Inconsistent
                        });
                    }
                    ledger << ids[i] << ',' << j << ',' << m.held_out << ',' << fit.errors[i] << ','
                           << a.x << ',' << a.y << ',' << b.x << ',' << b.y << ',' << q.x << ',' << q.y << ','
                           << m_anchor.matched.has_value() << ',' << (near ? m_anchor.status : "not_remeasured") << ','
                           << strict.pass << ',' << strict.drift << ',' << strict.colour_gap << ','
                           << (m.held_out ? strict.status : "not_held_out") << '\n';
                }
            }
            finish(ledger);
            const auto selected = std::size_t(std::ranges::max_element(working_hits)-working_hits.begin());
            if (!lines[selected].empty())
                write_rgb_png(out/"held-out-matches.png",correspondence_image(work[f],work[selected],lines[selected]));

            const auto refit = refine_fisheye_original_plane(grids[f],grids,rig,p,original_anchors);
            std::ofstream candidate(out/"native-refit.json");
            candidate << std::setprecision(17) << "{\"training\":" << refit.training << ",\"steps\":" << refit.steps
                      << ",\"loss_before\":" << refit.initial_loss << ",\"loss_after\":" << refit.final_loss;
            if (refit.steps) {
                write_map(out/"native-refit-map.csv",refit.map);
                std::ofstream fixed(out/"fixed-original-anchors.csv"),rgb(out/"refit-original-rgb.csv");
                fixed << std::setprecision(17) << "claim,reference,before_px,after_px\n";
                rgb << std::setprecision(17) << trial_header;
                std::vector<double> before,after;
                std::size_t within_old = 0,within_new = 0,lost_fixed = 0;
                const auto limit = NativeImageGeometryConfig{}.maximum_p95_drift;
                for (std::size_t i = 0; i < original_anchors.size(); ++i) {
                    const auto &q = original_anchors[i];
                    if (!q.held_out)
                        continue;
                    const auto e0 = refit.before[i],e1 = refit.after[i];
                    fixed << anchor_ids[i] << ',' << q.reference << ',' << e0 << ',' << e1 << '\n';
                    within_old += e0 >= 0 && e0 <= limit;
                    within_new += e1 >= 0 && e1 <= limit;
                    lost_fixed += e0 >= 0 && e0 <= limit && (e1 < 0 || e1 > limit);
                    if (e0 >= 0 && e1 >= 0) {
                        before.push_back(e0);
                        after.push_back(e1);
                    }
                }
                const auto p95 = [](std::vector<double> values) {
                    std::ranges::sort(values);
                    return values.empty() ? -1. : values[(values.size()-1)*95/100];
                };
                std::size_t passed = 0,gained = 0,lost = 0,attempts = 0;
                for (std::size_t j = 0; j < photos.size(); ++j) {
                    if (!rig.poses[j] ||
                        !std::ranges::any_of(matches,[&](const auto &m){return m.reference == j && m.held_out;}))
                        continue;
                    const auto target = read_bound(photos[j]);
                    const auto transfer = maps(refit.map,j);
                    for (std::size_t i = 0; i < matches.size(); ++i) {
                        const auto &m = matches[i];
                        if (m.reference != j || !m.held_out)
                            continue;
                        const auto a = *project(photos[f].to_original,m.attached);
                        const auto r = audit_patch(source,target,a,transfer[0],transfer[1],table,patch_config());
                        write_trial(rgb,f,j,ids[i],a,r);
                        ++attempts;
                        passed += r.pass;
                        gained += r.pass && !prior_pass[i];
                        lost += !r.pass && prior_pass[i];
                    }
                }
                candidate << ",\"fixed_anchors\":" << heldout_anchors << ",\"common_finite\":" << before.size()
                          << ",\"within_2px_before\":" << within_old << ",\"within_2px_after\":" << within_new
                          << ",\"lost_fixed_anchors\":" << lost_fixed
                          << ",\"p95_before\":" << p95(before) << ",\"p95_after\":" << p95(after)
                          << ",\"rgb_trials\":" << attempts << ",\"rgb_pass\":" << passed
                          << ",\"rgb_gained\":" << gained << ",\"rgb_lost\":" << lost;
                finish(fixed);
                finish(rgb);
                std::cout << "Plane original refit F" << f << ' ' << within_new << '/' << heldout_anchors
                          << " fixed, " << passed << '/' << attempts << " original RGB" << std::endl;
            }
            candidate << ",\"panorama_permitted\":false}\n";
            finish(candidate);
            if (coverage) {
                const auto oriented = review_fisheye_plane_orientation(grids[f],grids,rig,matches,original_anchors);
                const auto dir = out/"orientation";
                fs::create_directories(dir);
                std::ofstream trials(dir/"training-orientations.csv");
                trials << std::setprecision(17) << "quarter_turn,shift_x,shift_y,working_inliers,"
                                                   "original_training,original_loss,selected\n";
                for (std::size_t i = 0; i < oriented.trials.size(); ++i) {
                    const auto &trial = oriented.trials[i];
                    trials << i << ',' << trial.shift_per_short_side.x << ',' << trial.shift_per_short_side.y << ','
                           << trial.working_inliers << ',' << (trial.original ? trial.original->training : 0) << ','
                           << (trial.original ? trial.original->final_loss : -1.) << ',' << (oriented.selected == i) << '\n';
                }
                finish(trials);
                if (oriented.selected) {
                    const auto &chosen = oriented.trials[*oriented.selected];
                    const auto &q = *chosen.original;
                    const auto shift = chosen.shift_per_short_side;
                    write_map(dir/"plane-map.csv",q.map);
                    std::ofstream heldout(dir/"fixed-original-anchors.csv"),rgb(dir/"original-rgb.csv");
                    heldout << std::setprecision(17) << "claim,reference,before_px,after_px\n";
                    rgb << std::setprecision(17) << trial_header;
                    std::vector<double> before,after;
                    std::size_t old_good = 0,new_good = 0,lost_good = 0;
                    const auto limit = NativeImageGeometryConfig{}.maximum_p95_drift;
                    for (std::size_t i = 0; i < original_anchors.size(); ++i) {
                        if (!original_anchors[i].held_out)
                            continue;
                        const auto a = refit.before[i],b = q.after[i];
                        heldout << anchor_ids[i] << ',' << original_anchors[i].reference << ',' << a << ',' << b << '\n';
                        old_good += a >= 0 && a <= limit;
                        new_good += b >= 0 && b <= limit;
                        lost_good += a >= 0 && a <= limit && (b < 0 || b > limit);
                        if (a >= 0 && b >= 0) {
                            before.push_back(a);
                            after.push_back(b);
                        }
                    }
                    const auto p95 = [](std::vector<double> v) {
                        std::ranges::sort(v);
                        return v.empty() ? -1. : v[(v.size()-1)*95/100];
                    };
                    std::size_t tested = 0,supported = 0,gained = 0,lost = 0;
                    for (std::size_t j = 0; j < photos.size(); ++j) {
                        if (!rig.poses[j] ||
                            !std::ranges::any_of(matches,[&](const auto &m){return m.reference == j && m.held_out;}))
                            continue;
                        const auto target = read_bound(photos[j]);
                        const auto transfer = maps(q.map,j,shift);
                        for (std::size_t i = 0; i < matches.size(); ++i) {
                            const auto &m = matches[i];
                            if (m.reference != j || !m.held_out)
                                continue;
                            const auto a = *project(photos[f].to_original,m.attached);
                            const auto measured = audit_patch(source,target,a,transfer[0],transfer[1],table,patch_config());
                            write_trial(rgb,f,j,ids[i],a,measured);
                            ++tested;
                            supported += measured.pass;
                            gained += measured.pass && !prior_pass[i];
                            lost += !measured.pass && prior_pass[i];
                        }
                    }
                    finish(rgb);
                    finish(heldout);
                    const auto a = p95(before),b = p95(after);
                    const bool nonregression = before.size() == heldout_anchors && a >= 0 && b <= a && !lost_good && !lost &&
                                               (gained || b < a);
                    std::ofstream status(dir/"metrics.json");
                    status << std::setprecision(17) << "{\"raster_quarter_turn\":" << *oriented.selected
                           << ",\"shift_x_per_short_side\":" << shift.x << ",\"shift_y_per_short_side\":" << shift.y
                           << ",\"native_training\":" << q.training << ",\"native_training_loss\":" << q.final_loss
                           << ",\"fixed_anchors\":" << heldout_anchors << ",\"common_finite\":" << before.size()
                           << ",\"fixed_before_within_2px\":" << old_good << ",\"fixed_after_within_2px\":" << new_good
                           << ",\"lost_fixed\":" << lost_good << ",\"p95_before\":" << a << ",\"p95_after\":" << b
                           << ",\"native_tested\":" << tested << ",\"native_rgb_before\":" << raw_pass
                           << ",\"native_rgb_after\":" << supported
                           << ",\"native_rgb_gained\":" << gained << ",\"native_rgb_lost\":" << lost
                           << ",\"plane_nonregression\":" << std::boolalpha << nonregression
                           << ",\"panorama_permitted\":false}\n";
                    finish(status);
                    const auto floor_camera = plane_camera(photos[f],rig,shift);
                    review_floor_gap(dir/"local",photos,work,f,source,floor_camera,q.map,*coverage,
                                     [&](std::size_t j){return maps(q.map,j,shift);},table);
                }
            }
        }
        std::ofstream summary(out/"metrics.json");
        summary << std::boolalpha << "{\"attached_frame\":" << f << ",\"projective_plane_available\":" << fit.plane.has_value()
                << ",\"training\":" << fit.training << ",\"training_inliers\":" << fit.training_inliers
                << ",\"training_views\":" << fit.training_views << ",\"held_out\":" << fit.held_out
                << ",\"heldout_inliers\":" << fit.heldout_inliers << ",\"heldout_views\":" << fit.heldout_views
                << ",\"original_rgb_trials\":" << raw_trials << ",\"original_rgb_pass\":" << raw_pass
                << ",\"training_native_anchors\":" << training_anchors << ",\"heldout_native_anchors\":" << heldout_anchors
                << ",\"camera_pose_recovered\":false,\"panorama_permitted\":false}\n";
        finish(summary);
        std::cout << "Plane F" << f << ' ' << fit.heldout_inliers << '/' << fit.held_out << " held out, "
                  << raw_pass << '/' << raw_trials << " native RGB, " << training_anchors << '/'
                  << heldout_anchors << " original fitting/check anchors" << std::endl;
    }
}

std::vector<SeriesFitMatch> read_extra_seeds(const fs::path &path,std::span<const RgbImage> work) {
    if (fs::file_size(path) > 2'000'000)
        throw std::invalid_argument("Fisheye proposal file exceeds its byte budget");
    std::ifstream file(path);
    std::string header;
    std::size_t frames = 0,count = 0;
    if (!(file >> header >> frames >> count) || header != "PANO_FISHEYE_ANCHOR_SEEDS_V1" ||
        frames != work.size() || count > 4096)
        throw std::invalid_argument("Invalid extra fisheye proposal header");
    for (const auto &image : work) {
        std::size_t w = 0,h = 0;
        std::uint64_t hash = 0;
        if (!(file >> w >> h >> hash) || w != image.width || h != image.height || hash != rgb8_fingerprint(image))
            throw std::invalid_argument("Extra fisheye proposals were generated from different prepared pixels");
    }
    std::vector<SeriesFitMatch> result;
    result.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        SeriesFitMatch m;
        auto &a = m.points.left;
        auto &b = m.points.right;
        if (!(file >> m.source >> m.target >> a.x >> a.y >> b.x >> b.y) ||
            m.source >= m.target || m.target >= work.size() || !sample_centre(work[m.source],a) ||
            !sample_centre(work[m.target],b))
            throw std::invalid_argument("Extra fisheye proposal is outside its bound grid");
        result.push_back(m);
    }
    if ((file >> std::ws).peek() != std::char_traits<char>::eof())
        throw std::invalid_argument("Unexpected trailing fisheye proposal data");
    return result;
}
void review_supplemental_anchors(const fs::path &root,std::span<const BoundPhoto> input,
                                 const FisheyeRotationReview &working,std::span<const SeriesFitMatch> claims,
                                 std::span<const std::optional<SeriesFitMatch>> measured,
                                 const OriginalCalibrationReview &prior,std::span<const SeriesFitMatch> seeds,
                                 const std::array<double,256> &table) {
    if (seeds.empty() || !fs::exists(root/"refit/metrics.json"))
        return;
    const auto out = root/"supplemental";
    fs::create_directories(out);
    const auto sensors = original_sensors(input,prior.rig);
    OriginalWindows reserved(input.size()),extra_windows(input.size());
    for (std::size_t i = 0; i < claims.size(); ++i) {
        if (!working.claims[i].held_out)
            continue;
        const auto &m = claims[i];
        const auto p = *project(input[m.source].to_original,m.points.left);
        reserved[m.source].push_back(p);
        reserved[m.target].push_back(*project(input[m.target].to_original,m.points.right));
        if (measured[i])
            reserved[m.target].push_back(measured[i]->points.right);
        if (prior.rig.poses[m.source] && prior.rig.poses[m.target]) {
            const auto maps = original_maps(input,sensors,prior.rig,m.source,m.target);
            if (const auto q = maps[0](p))
                reserved[m.target].push_back(*q);
        }
    }
    std::vector<SeriesFitMatch> combined(claims.begin(),claims.end());
    combined.insert(combined.end(),seeds.begin(),seeds.end());
    const auto groups = detail::group_match_endpoints(combined,3,250'000);
    if (!groups.completed)
        throw std::invalid_argument("Extra fisheye feature grouping exceeded its work budget");
    const auto group = [&](std::size_t i) { return groups.endpoint_groups[groups.match_endpoints[i][0]]; };
    std::vector<bool> heldout(groups.count),used(groups.count);
    for (std::size_t i = 0; i < claims.size(); ++i) {
        if (working.claims[i].held_out)
            heldout[group(i)] = true;
        if (measured[i] && working.claims[i].training_inlier)
            used[group(i)] = true;
    }
    struct Attempt {
        PointPair native;
        std::optional<Point2d> measured;
        std::string_view decision = "unlocated_pair";
    };
    std::vector<Attempt> attempts(seeds.size());
    std::vector<SeriesFitMatch> extra;
    std::vector<std::size_t> extra_ids;
    for (const auto &pair : working.pairs) {
        const auto a = pair.first,b = pair.second;
        if (!prior.rig.poses[a] || !prior.rig.poses[b])
            continue;
        const auto maps = original_maps(input,sensors,prior.rig,a,b);
        std::optional<std::array<RgbImage,2>> images;
        for (std::size_t i = 0; i < seeds.size(); ++i) {
            const auto &seed = seeds[i];
            if (seed.source != a || seed.target != b)
                continue;
            auto &r = attempts[i];
            const auto g = group(claims.size()+i);
            const auto p = *project(input[a].to_original,seed.points.left);
            const auto q = *project(input[b].to_original,seed.points.right);
            r.native = {p,q};
            if (heldout[g] || conflicts_at(p,reserved[a]) || conflicts_at(q,reserved[b])) {
                r.decision = "reserved_original_validation";
                continue;
            }
            if (used[g]) {
                r.decision = "already_represented_alias_group";
                continue;
            }
            const auto forward = maps[0](p),backward = maps[1](q);
            const auto fp = forward ? project(input[b].to_work,*forward) : std::nullopt;
            const auto bp = backward ? project(input[a].to_work,*backward) : std::nullopt;
            if (!fp || !bp || std::max(std::hypot(fp->x-seed.points.right.x,fp->y-seed.points.right.y),
                                       std::hypot(bp->x-seed.points.left.x,bp->y-seed.points.left.y)) >
                            GeometryConfig{}.inlier_threshold) {
                r.decision = "outside_frozen_working_geometry";
                continue;
            }
            if (!images)
                images.emplace(std::array{read_bound(input[a]),read_bound(input[b])});
            const auto m = remeasure_anchor((*images)[0],(*images)[1],r.native,maps[0],maps[1],table);
            r.measured = m.matched;
            if (!m.matched || conflicts_at(*m.matched,reserved[b])) {
                r.decision = m.matched ? "measured_in_reserved_validation" : m.status;
                continue;
            }
            extra.push_back({a,b,{p,*m.matched},1});
            extra_ids.push_back(i);
            r.decision = "training_anchor";
            used[g] = true;
        }
    }
    std::vector<FisheyeImageGrid> grids;
    for (const auto &f : input)
        grids.push_back({f.work,f.original});
    std::vector<SeriesFitMatch> primary_training;
    for (std::size_t i = 0; i < measured.size(); ++i)
        if (measured[i] && working.claims[i].training_inlier)
            primary_training.push_back(*measured[i]);
    // A refined map can move the target crop. Remove any newly overlapping
    // training windows using geometry only, before measuring validation RGB.
    std::size_t pruned = 0;
    while (!extra.empty()) {
        auto training = primary_training;
        training.insert(training.end(),extra.begin(),extra.end());
        const auto fit = refine_fisheye_originals(grids,prior.rig,training);
        const auto model_sensors = original_sensors(input,fit.rig);
        OriginalWindows candidate_targets(input.size());
        for (const auto &pair : working.pairs) {
            const auto a = pair.first,b = pair.second;
            if (!pair.held_out || !fit.rig.poses[a] || !fit.rig.poses[b])
                continue;
            const auto maps = original_maps(input,model_sensors,fit.rig,a,b);
            for (std::size_t i = 0; i < claims.size(); ++i) {
                const auto &c = claims[i];
                if (!working.claims[i].held_out || c.source != a || c.target != b)
                    continue;
                const auto p = *project(input[a].to_original,c.points.left);
                if (const auto q = maps[0](p))
                    candidate_targets[b].push_back(*q);
            }
        }
        std::vector<SeriesFitMatch> surviving;
        std::vector<std::size_t> surviving_ids;
        for (std::size_t i = 0; i < extra.size(); ++i) {
            const auto &m = extra[i];
            auto &attempt = attempts[extra_ids[i]];
            if (conflicts_at(m.points.left,candidate_targets[m.source]) ||
                conflicts_at(attempt.native.right,candidate_targets[m.target]) ||
                conflicts_at(m.points.right,candidate_targets[m.target])) {
                attempt.decision = "candidate_validation_crop_overlap";
                ++pruned;
            } else {
                surviving.push_back(m);
                surviving_ids.push_back(extra_ids[i]);
            }
        }
        if (surviving.size() == extra.size())
            break;
        extra = std::move(surviving);
        extra_ids = std::move(surviving_ids);
    }
    for (std::size_t i = 0; i < extra.size(); ++i) {
        const auto &m = extra[i];
        extra_windows[m.source].push_back(m.points.left);
        extra_windows[m.target].push_back(attempts[extra_ids[i]].native.right);
        extra_windows[m.target].push_back(m.points.right);
    }
    std::ofstream ledger(out/"supplemental-anchors.csv");
    ledger << std::setprecision(17) << "proposal,source,target,source_x,source_y,seed_x,seed_y,"
                                      "measured_x,measured_y,decision\n";
    for (std::size_t i = 0; i < seeds.size(); ++i) {
        const auto &r = attempts[i];
        const auto q = r.measured.value_or(Point2d{-1,-1});
        ledger << i << ',' << seeds[i].source << ',' << seeds[i].target << ',' << r.native.left.x << ','
               << r.native.left.y << ',' << r.native.right.x << ',' << r.native.right.y << ','
               << q.x << ',' << q.y << ',' << r.decision << '\n';
    }
    finish(ledger);
    std::cout << "Supplemental native training anchors " << extra.size() << " / " << seeds.size()
              << " (" << pruned << " removed after candidate crop projection)" << std::endl;
    if (extra.empty())
        return;
    copy_native_reference(root,out);
    review_original_refit(out,input,prior.rig,working,claims,measured,prior.trials,table,extra,extra_windows);
}

enum class DualCentreReview { none, full_step, half_step };

struct FisheyeReviewOptions {
    bool remeasure = false, attach_planes = false, measure_apertures = false, compose_seams = false;
    bool refine_centre = false, floor_gap = false, radial_colour = false, isolate_view = false;
    bool refine_shape = false, rim_cells = false, refine_profile = false;
    std::size_t sphere_width=panorama::fisheye_cli::default_sphere_width;
    bool relative_aperture=false;
    bool rectilinear=false;
    bool search_relative_rim=false;
    std::optional<DeviceApertureCalibration> device_aperture;
    bool rectangular_insets=false;
    std::span<const BracketAperturePair> aperture_pairs;
    bool rotation_bundle=false;
    bool rectangular_regions=false;
    bool bearing_profile=false;
    bool full_bearing_review=false;
    DualCentreReview dual_optical_centres=DualCentreReview::none;
    bool recover_spatial_sift=false;
};
void run_fisheye_review(const fs::path &out,std::span<const BoundPhoto> input,std::span<const RgbImage> work,
                        std::span<const SeriesFitMatch> claims,std::span<const SeriesFitMatch> extra,
                        FisheyeReviewOptions options,const FisheyeRotationReview *frozen_fit=nullptr);

std::vector<std::size_t> capture_render_sources(const fs::path &out,std::span<const BoundPhoto> input,
        const FisheyeRotationReview &fit,const FisheyeReviewOptions &options) {
    std::vector<std::size_t> located;
    for (std::size_t f=0;f<input.size();++f)
        if (fit.optical_to_reference[f])
            located.push_back(f);
    if (located.size()<=preferred_spherical_sources)
        return located;

    const FisheyeOriginalRig rig{fit.projection,fit.focal_per_short_side,0.,fit.optical_to_reference};
    const auto w=options.sphere_width,h=w/2,area=w*h,words=(area+63)/64;
    std::vector<Direction3d> directions;
    directions.reserve(area);
    for (std::size_t p=0;p<area;++p)
        directions.push_back(equirectangular_direction({double(p%w),double(p/w)},w,h));
    std::vector<std::vector<std::uint64_t>> footprints(located.size());
    std::vector<std::uint64_t> remaining(words);
    std::ofstream measured(out/"capture-apertures.csv");
    measured<<"original,measured_centres\n";
    for (std::size_t i=0;i<located.size();++i) {
        const auto f=located[i];
        const auto image=read_bound(input[f]);
        const auto optical=measure_fisheye_aperture(image,options.relative_aperture,options.search_relative_rim);
        const auto borrowed=!optical.aperture && !optical.rectangular_corners && options.device_aperture
            ? device_aperture_for(*options.device_aperture,input[f].path,image) : std::nullopt;
        const auto inset=options.rectangular_insets &&
            !optical.aperture && !optical.rectangular_corners && !borrowed
            ? measure_rectangular_aperture_inset(image) : std::nullopt;
        const bool has_aperture=optical.aperture || optical.rectangular_corners || borrowed || inset;
        auto regions=options.rectangular_regions && !has_aperture ? measure_rectangular_aperture_regions(image)
                                                                   : std::vector<FisheyeApertureRegion>{};
        if (!has_aperture && regions.empty()) {
            measured<<f<<",0\n";
            continue;
        }
        const FisheyeAcquiredAperture aperture{image.width,image.height,
            optical.aperture ? optical.aperture : borrowed,inset.value_or(0),std::move(regions)};
        const auto sensor=rig.sensor(input[f].work);
        const auto to_local=transpose(*fit.optical_to_reference[f]);
        auto &bits=footprints[i];
        bits.resize(words);
        std::size_t observed_centres=0;
        for (std::size_t p=0;p<directions.size();++p) {
            const auto q=sensor.coordinate(rotate(to_local,directions[p]));
            const auto original=q ? project(input[f].to_original,*q) : std::nullopt;
            if (original && aperture.contains_interpolation_taps(*original) && sample_centre(image,*original)) {
                const auto bit=std::uint64_t{1}<<(p%64);
                bits[p/64]|=bit;
                remaining[p/64]|=bit;
                ++observed_centres;
            }
        }
        measured<<f<<','<<observed_centres<<'\n';
    }
    finish(measured);
    const auto observed=remaining;
    std::vector<std::size_t> chosen;
    const auto select=[&](std::size_t slot) {
        chosen.push_back(located[slot]);
        for (std::size_t word=0;word<words;++word)
            remaining[word]&=~footprints[slot][word];
    };
    const auto fill=[&](std::size_t limit) {
        while (chosen.size()<limit) {
            std::size_t best=0,slot=0;
            for (std::size_t i=0;i<footprints.size();++i) {
                const auto &bits=footprints[i];
                std::size_t score=0;
                for (std::size_t word=0;word<bits.size();++word)
                    score+=std::popcount(bits[word]&remaining[word]);
                if (score>best) {
                    best=score;
                    slot=i;
                }
            }
            if (!best)
                break;
            select(slot);
        }
    };
    const auto missing=[&] {
        std::size_t count=0;
        for (const auto word:remaining)
            count+=std::popcount(word);
        return count;
    };
    fill(preferred_spherical_sources);
    const auto greedy_uncovered=missing();
    std::size_t mandatory=0;
    if (greedy_uncovered) {
        std::vector<std::uint64_t> seen(words),repeated(words);
        for (const auto &bits:footprints)
            for (std::size_t word=0;word<bits.size();++word) {
                repeated[word]|=seen[word]&bits[word];
                seen[word]|=bits[word];
            }
        std::vector<std::size_t> required;
        for (std::size_t slot=0;slot<footprints.size();++slot) {
            const auto &bits=footprints[slot];
            for (std::size_t word=0;word<bits.size();++word)
                if (bits[word]&~repeated[word]) {
                    required.push_back(slot);
                    break;
                }
        }
        mandatory=required.size();
        if (mandatory<=maximum_spherical_sources) {
            auto first_choice=chosen;
            auto first_remaining=remaining;
            chosen.clear();
            remaining=observed;
            // A pixel appearing in exactly one original cannot be recovered
            // by swapping any other source into the render working set.
            for (const auto slot:required)
                select(slot);
            // The short working set is a preference. Widen it when needed
            // to cover every measured centre, within the owner-map encoding.
            fill(maximum_spherical_sources);
            if (missing()>=greedy_uncovered) {
                chosen=std::move(first_choice);
                remaining=std::move(first_remaining);
            }
        }
    }
    const auto uncovered=missing();
    std::ofstream audit(out/"capture-working-set.json");
    audit<<"{\"located_sources\":"<<located.size()<<",\"render_sources\":"<<chosen.size()
         <<",\"observed_pixels_outside_working_set\":"<<uncovered;
    if (greedy_uncovered)
        audit<<",\"greedy_uncovered_centres\":"<<greedy_uncovered<<",\"required_sources\":"<<mandatory;
    audit<<"}\n";
    finish(audit);
    if (uncovered && mandatory>maximum_spherical_sources)
        throw std::runtime_error("The owner map cannot encode all "+std::to_string(mandatory)+
            " independently required sources. Inspect capture-working-set.json.");
    if (uncovered)
        throw std::runtime_error("Spherical render working set did not preserve "+std::to_string(uncovered)+
            " observed pixel centres. Inspect capture-working-set.json.");
    if (chosen.size()==1) {
        for (auto f:located)
            if (chosen.front()!=f) {
                chosen.push_back(f);
                break;
            }
    }
    std::ranges::sort(chosen);
    return chosen;
}

void render_capture_working_set(const fs::path &out,std::span<const BoundPhoto> input,
        std::span<const RgbImage> work,std::span<const SeriesFitMatch> claims,const FisheyeRotationReview &fit,
        FisheyeReviewOptions options) {
    fs::create_directories(out);
    const auto sources=capture_render_sources(out,input,fit,options);
    std::ofstream ledger(out/"capture-selection.csv"),poses(out/"capture-poses.csv");
    ledger<<"original,render,located\n";
    write_poses(poses,fit.optical_to_reference);
    std::vector<std::size_t> render(input.size(),input.size());
    std::vector<BoundPhoto> selected;
    std::vector<RgbImage> selected_work;
    FisheyeRotationReview compact=fit;
    compact.pairs.clear();
    compact.claims.clear();
    compact.optical_to_reference.clear();
    for (auto source:sources) {
        render[source]=selected.size();
        selected.push_back(input[source]);
        selected_work.push_back(work[source]);
        compact.optical_to_reference.push_back(fit.optical_to_reference[source]);
    }
    for (std::size_t i=0;i<input.size();++i)
        ledger<<i<<','<<(render[i]!=input.size() ? std::to_string(render[i]) : "-1")<<','
              <<fit.optical_to_reference[i].has_value()<<'\n';
    finish(ledger);
    finish(poses);
    if (selected.size()<2)
        throw std::runtime_error("No independently supported camera pair after analysing the full capture");
    compact.reference_sensor=render[fit.reference_sensor]==input.size() ? 0 : render[fit.reference_sensor];
    const auto included=[&](auto a,auto b){return render[a]!=input.size() && render[b]!=input.size();};
    for (const auto &pair:fit.pairs)
        if (included(pair.first,pair.second)) {
            auto row=pair;
            row.first=render[pair.first];
            row.second=render[pair.second];
            compact.pairs.push_back(row);
        }
    std::vector<SeriesFitMatch> selected_claims;
    for (std::size_t i=0;i<claims.size();++i) {
        auto claim=claims[i];
        if (!included(claim.source,claim.target))
            continue;
        claim.source=render[claim.source];
        claim.target=render[claim.target];
        selected_claims.push_back(claim);
        compact.claims.push_back(fit.claims[i]);
    }
    options.refine_centre=options.refine_shape=options.refine_profile=options.isolate_view=false;
    run_fisheye_review(out,selected,selected_work,selected_claims,{},options,&compact);
}

std::optional<std::size_t> review_view_consistency(const fs::path &out,
        std::span<const BoundPhoto> input,const FisheyeOriginalRig &rig,const FisheyeRotationReview &working,
        std::span<const std::optional<SeriesFitMatch>> observed) {
    std::vector<FisheyeImageGrid> grids;
    for (const auto &frame : input)
        grids.push_back({frame.work,frame.original});
    std::vector<SeriesFitMatch> training,heldout;
    for (std::size_t i = 0; i < observed.size(); ++i) {
        if (!observed[i])
            continue;
        if (working.claims[i].held_out)
            heldout.push_back(*observed[i]);
        else if (working.claims[i].training_inlier)
            training.push_back(*observed[i]);
    }
    const auto result = audit_fisheye_view_consistency(grids,rig,training,heldout);
    fs::create_directories(out);
    std::ofstream evidence(out/"views.csv"),verdict(out/"metrics.json");
    evidence << std::setprecision(17)
             << "sensor,rgb_fingerprint,training_links,training_anchors,training_median_px,"
                "heldout_links,heldout_anchors,heldout_median_px\n";
    for (std::size_t f = 0; f < result.views.size(); ++f) {
        const auto &row = result.views[f];
        evidence << f << ',' << input[f].fingerprint << ',' << row.training_links << ',' << row.training_observations
                 << ',' << row.training_median_px << ',' << row.heldout_links << ',' << row.heldout_observations
                 << ',' << row.heldout_median_px << '\n';
    }
    const auto index_or_missing = [](std::optional<std::size_t> frame) { return frame ? int(*frame) : -1; };
    verdict << "{\"training_outlier\":" << index_or_missing(result.training_outlier)
            << ",\"confirmed_outlier\":" << index_or_missing(result.confirmed_outlier)
            << ",\"panorama_permitted\":false}\n";
    finish(evidence);
    finish(verdict);
    return result.confirmed_outlier;
}
} // namespace

int panorama::fisheye_cli::review(int argc,char **argv,bool require_distinct_originals,
                                   FisheyeMatchProvider match_provider,
                                   std::span<const BracketAperturePair> aperture_pairs) try {
    bool remeasure = false, attach_planes = false, measure_apertures = false, compose_seams = false;
    bool refine_centre = false;
    bool floor_gap = false;
    bool radial_colour = false;
    bool isolate_view = false;
    bool refine_shape = false;
    bool rim_cells = false;
    bool refine_profile = false;
    bool bearing_profile = false,full_bearing_review=false;
    DualCentreReview dual_optical_centres=DualCentreReview::none;
    std::size_t sphere_width=default_sphere_width;
    bool report_input_quality=false,relative_aperture=false,rectilinear=false,search_relative_rim=false;
    bool rotation_bundle=false,recover_spatial_sift=false;
    bool rectangular_insets=false,rectangular_regions=false;
    std::optional<fs::path> extra_file,device_reference;
    int first_image = 2;
    for (; first_image < argc; ++first_image) {
        const std::string_view option(argv[first_image]);
        if (option=="--sphere-width" && first_image+1<argc)
            sphere_width=parse_sphere_width(argv[++first_image]);
        else if (option == "--refine-original")
            remeasure = true;
        else if (option == "--refine-optical-centre") {
            remeasure = true;
            refine_centre = true;
        } else if (option == "--refine-radial-shape") {
            remeasure = true;
            refine_centre = true;
            refine_shape = true;
        } else if (option == "--refine-radial-profile") {
            remeasure = true;
            refine_centre = true;
            refine_profile = true;
        } else if (option == "--refine-dual-optical-centres" || option == "--refine-separate-jpeg-centres") {
            remeasure=true;
            dual_optical_centres=option == "--refine-dual-optical-centres"
                ? DualCentreReview::full_step : DualCentreReview::half_step;
        } else if (option == "--bearing-profile") {
            bearing_profile=true;
        } else if (option=="--full-bearing-review") {
            bearing_profile=true;
            full_bearing_review=true;
        }
        else if (option == "--attach-planes")
            attach_planes = true;
        else if (option == "--audit-floor-gap") {
            remeasure = true;
            refine_centre = true;
            attach_planes = true;
            measure_apertures = true;
            floor_gap = true;
        }
        else if (option == "--lens-aperture")
            measure_apertures = true;
        else if (option == "--aperture-seams") {
            measure_apertures = true;
            compose_seams = true;
        } else if (option == "--audit-rim-cells") {
            measure_apertures = true;
            compose_seams = true;
            rim_cells = true;
        } else if (option == "--aperture-vignetting") {
            measure_apertures = true;
            compose_seams = true;
            radial_colour = true;
        } else if (option == "--isolate-inconsistent-view") {
            remeasure = true;
            isolate_view = true;
        }
        else if (option=="--input-quality")
            report_input_quality=true;
        else if (option=="--relative-aperture")
            relative_aperture=true;
        else if (option=="--search-relative-rim") {
            relative_aperture=true;
            search_relative_rim=true;
        }
        else if (option=="--device-aperture" && first_image+1<argc)
            device_reference=argv[++first_image];
        else if (option=="--rectilinear") {
            rectilinear=true;
            remeasure=true;
        }
        else if (option=="--rotation-bundle")
            rotation_bundle=true;
        else if (option=="--recover-spatial-sift")
            recover_spatial_sift=true;
        else if (option=="--rectangular-insets")
            rectangular_insets=true;
        else if (option=="--rectangular-regions")
            rectangular_regions=true;
        else if (option == "--extra-anchors" && first_image+1 < argc)
            extra_file = argv[++first_image];
        else
            break;
    }
    if (argc-first_image < 2)
        throw std::invalid_argument("Fisheye review requires at least two original JPEG or PNG files");
    if (std::size_t(argc-first_image)>default_fisheye_source_limit && !match_provider)
        throw std::invalid_argument("Large capture matching is available through panorama_fisheye");
    if (sphere_width!=default_sphere_width && !measure_apertures)
        throw std::invalid_argument("A different sphere width requires an aperture review");
    if (extra_file && !remeasure)
        throw std::invalid_argument("Extra fisheye anchors require --refine-original");
    if (dual_optical_centres!=DualCentreReview::none && (argc-first_image!=2 || rectilinear || attach_planes || bearing_profile))
        throw std::invalid_argument("Separate optical centres require two fisheye views without plane or bearing refinement");
    if (rotation_bundle && !rectilinear)
        throw std::invalid_argument("Rotation bundle requires the rectilinear camera");
    if (rectilinear && (refine_centre || refine_shape || refine_profile || isolate_view || extra_file))
        throw std::invalid_argument("Rectilinear calibration does not use fisheye radial refinement or isolation");
    if (device_reference && (!measure_apertures || rectilinear))
        throw std::invalid_argument("The device aperture reference requires a fisheye aperture review");
    if (rectangular_insets && !measure_apertures)
        throw std::invalid_argument("Inset apertures require an aperture review");
    if (rectangular_regions && (!measure_apertures || !rectilinear))
        throw std::invalid_argument("Local aperture regions require a rectilinear aperture review");
    auto device_aperture=device_reference ? std::optional(measure_device_aperture(*device_reference)) : std::nullopt;
    const fs::path out(argv[1]);
    if (fs::exists(out) && (!fs::is_directory(out) || !fs::is_empty(out)))
        throw std::invalid_argument("Fisheye output must be new or empty");
    std::vector<RgbImage> work;
    std::vector<BoundPhoto> input;
    constexpr std::size_t prepared_budget=1024ULL*1024*1024;
    std::size_t prepared_bytes=0;
    for (int i = first_image; i < argc; ++i) {
        const auto path = fs::canonical(argv[i]);
        if (std::ranges::any_of(input,[&](const auto &p){return p.path == path;}))
            throw std::invalid_argument("Duplicate fisheye input");
        const auto source = read_rgb8(path,maximum_resampling_source_pixels);
        const auto fingerprint=rgb8_fingerprint(source,maximum_resampling_source_pixels);
        if (require_distinct_originals && std::ranges::any_of(input,[&](const auto &p) {
                return p.original.width==source.width && p.original.height==source.height && p.fingerprint==fingerprint;
            }))
            throw std::invalid_argument("Duplicate decoded original");
        auto reduced = prepare_working_rgb(source);
        const auto bytes=reduced.image.pixels.size()+sizeof(RgbImage)+sizeof(BoundPhoto);
        if (bytes>prepared_budget-prepared_bytes)
            throw std::runtime_error("Prepared RGB buffers would require "+std::to_string(prepared_bytes+bytes)+
                " bytes by "+path.filename().string()+", exceeding "+std::to_string(prepared_budget));
        prepared_bytes+=bytes;
        input.push_back({path,{source.width,source.height},{reduced.image.width,reduced.image.height},
            reduced.original_to_working,*invert_homography(reduced.original_to_working),
            fingerprint});
        work.push_back(std::move(reduced.image));
    }
    if (report_input_quality) {
        fs::create_directories(out);
        std::ofstream report(out/"input-quality.csv");
        report << "source,original_width,original_height,review_width,review_height,mean_linear_luminance,"
                  "mean_shadow_fraction,mean_white_fraction,focus_support_fraction,mean_focus_on_support\n"
               << std::setprecision(12);
        const auto mean=[](const FloatImage &image) {
            return std::accumulate(image.pixels().begin(),image.pixels().end(),0.)/image.pixels().size();
        };
        for (std::size_t i=0;i<work.size();++i) {
            const auto quality=analyze_quality(work[i]);
            double focus=0;
            std::size_t supported=0;
            for (std::size_t p=0;p<quality.focus_valid.pixels().size();++p)
                if (quality.focus_valid.pixels()[p]>0) {
                    focus+=quality.focus_response.pixels()[p];
                    ++supported;
                }
            report<<i<<','<<input[i].original.width<<','<<input[i].original.height<<','
                  <<work[i].width<<','<<work[i].height<<','<<mean(quality.mean_luminance)<<','
                  <<mean(quality.shadow_fraction)<<','<<mean(quality.white_fraction)<<','
                  <<double(supported)/quality.focus_valid.pixels().size()<<',';
            if (supported)
                report<<focus/supported;
            report<<'\n';
        }
        finish(report);
    }
    const auto extra = extra_file ? read_extra_seeds(*extra_file,work) : std::vector<SeriesFitMatch>{};
    std::vector<SeriesFitMatch> claims;
    if (match_provider) {
        claims=match_provider(work);
        std::cout<<"OpenCV SIFT on prepared fisheye images: "<<claims.size()<<" proposals"<<std::endl;
    } else {
        const auto config=default_series_pair_config();
        const auto total=work.size()*(work.size()-1)/2;
        std::size_t done=0;
        for (std::size_t a=0;a<work.size();++a)
            for (std::size_t b=a+1;b<work.size();++b) {
                const auto pair=align_pair_adaptive(work[a],work[b],config);
                for (const auto &p:pair.audit_points)
                    claims.push_back({a,b,p.points,1});
                std::cout<<"Descriptor pairs "<<++done<<'/'<<total<<std::endl;
            }
    }
    run_fisheye_review(out,input,work,claims,extra,
                       {remeasure,attach_planes,measure_apertures,compose_seams,
                        refine_centre,floor_gap,radial_colour,isolate_view,refine_shape,rim_cells,refine_profile,
                        sphere_width,relative_aperture,rectilinear,search_relative_rim,std::move(device_aperture),
                        rectangular_insets,aperture_pairs,rotation_bundle,rectangular_regions,bearing_profile,full_bearing_review,
                        dual_optical_centres,recover_spatial_sift});
    return 0;
} catch (const std::exception &e) {
    std::cerr << "panorama_fisheye_review: " << e.what() << '\n';
    return 2;
}

namespace {
void write_insufficient_overlap(const fs::path &out,const FisheyeRotationReview &fit) {
    fs::create_directories(out);
    std::ofstream ledger(out/"rotation-support.csv");
    const auto write=[&](const char *role,std::size_t total,const FisheyePairEvidence &pair,
                         const FisheyePairSupport &support) {
        ledger<<pair.first<<','<<pair.second<<','<<role<<','<<total<<','<<support.inliers<<','
              <<support.first_hull_fraction<<','<<support.second_hull_fraction<<','
              <<support.status<<','<<pair.support_before_reference_refit<<'\n';
    };
    ledger<<std::setprecision(17)
          <<"source,target,split,correspondences,inliers,source_hull_fraction,target_hull_fraction,"
            "local_rotation_result,before_reference_refit\n";
    for (const auto &pair:fit.pairs) {
        write("training",pair.training,pair,pair.training_support);
        write("held_out",pair.held_out,pair,pair.local_holdout_support);
    }
    finish(ledger);
}
void run_fisheye_review(const fs::path &out,std::span<const BoundPhoto> input,std::span<const RgbImage> work,
                        std::span<const SeriesFitMatch> claims,std::span<const SeriesFitMatch> extra,
                        FisheyeReviewOptions options,const FisheyeRotationReview *frozen_fit) {
    const auto &[remeasure,attach_planes,measure_apertures,compose_seams,
                refine_centre,floor_gap,radial_colour,isolate_view,refine_shape,rim_cells,refine_profile,
                sphere_width,relative_aperture,rectilinear,search_relative_rim,device_aperture,rectangular_insets,
                aperture_pairs,rotation_bundle,rectangular_regions,bearing_profile,full_bearing_review,dual_optical_centres,
                recover_spatial_sift] = options;
    std::vector<SeriesFrame> frames;
    for (const auto &frame : input)
        frames.push_back(frame.work);
    auto fit = frozen_fit ? *frozen_fit : review_fisheye_rotations(frames,claims,rectilinear,rotation_bundle);
    std::vector<SeriesFitMatch> recovered_claims;
    const bool recovered=recover_spatial_sift && !frozen_fit && !rectilinear && !fit.training_graph_connected &&
        input.size()<=default_fisheye_source_limit && recover_spatial_sift_graph(input,frames,claims,recovered_claims,fit);
    if (recovered)
        claims=recovered_claims;
    if (!frozen_fit && (!fit.training_graph_connected || !fit.heldout_graph_connected))
        write_insufficient_overlap(out,fit);
    if (!frozen_fit && input.size()>preferred_spherical_sources) {
        render_capture_working_set(out,input,work,claims,fit,options);
        return;
    }
    const FisheyeOriginalRig baseline{fit.projection,fit.focal_per_short_side,0,fit.optical_to_reference};
    const auto sensors = original_sensors(input,baseline);
    fs::create_directories(out);
    std::ofstream pairs(out/"pairs.csv"),rgb(out/"original-rgb.csv"), poses(out/"poses.csv"),summary(out/"metrics.json");
    std::ofstream sources(out/"sources.csv"),measurements(out/"claims.csv");
    pairs << std::setprecision(17)
          << "source,target,training,training_inliers,held_out,pair_heldout_inliers,tree_heldout_inliers,"
             "joint_heldout_inliers,joint_inlier_p95_px,used_in_tree,heldout_supported,native_trials,native_rgb_pass\n";
    rgb << std::setprecision(17) << trial_header;
    write_poses(poses,fit.optical_to_reference);
    sources << "sensor,width,height,working_width,working_height,rgb_fingerprint\n";
    for (std::size_t i = 0; i < input.size(); ++i) {
        const auto &p = input[i];
        sources << i << ',' << p.original.width << ',' << p.original.height << ','
                << p.work.width << ',' << p.work.height << ',' << p.fingerprint << '\n';
    }
    measurements << std::setprecision(17)
                 << "claim,source,target,ax,ay,bx,by,held_out,pair_error_px,joint_error_px\n";
    for (std::size_t i = 0; i < claims.size(); ++i) {
        const auto &p = claims[i];
        const auto &e = fit.claims[i];
        measurements << i << ',' << p.source << ',' << p.target << ',' << p.points.left.x << ','
                     << p.points.left.y << ',' << p.points.right.x << ',' << p.points.right.y << ','
                     << e.held_out << ',' << e.pair_error << ',' << e.global_error << '\n';
    }
    const auto table = linear_table();
    std::ofstream anchors;
    std::vector<std::optional<SeriesFitMatch>> observed(claims.size());
    std::vector<NativeTrial> original_trials(claims.size());
    std::size_t training_anchors = 0, heldout_anchors = 0;
    if (remeasure) {
        anchors.open(out/"original-anchors.csv");
        anchors << std::setprecision(17)
                << "claim,source,target,held_out,ax,ay,bx,by,measured_bx,measured_by,valid,status\n";
    }
    std::size_t tested = 0,passed = 0,links = 0;
    for (const auto &p : fit.pairs) {
        const auto a = p.first,b = p.second;
        std::size_t attempts = 0,qualified = 0;
        if (p.held_out && fit.optical_to_reference[a] && fit.optical_to_reference[b]) {
            const auto source = read_bound(input[a]), target = read_bound(input[b]);
            const auto maps = original_maps(input,sensors,baseline,a,b);
            for (std::size_t i = 0; i < claims.size(); ++i) {
                const auto &c = claims[i];
                const auto &e = fit.claims[i];
                if (c.source != a || c.target != b)
                    continue;
                const auto q = *project(input[a].to_original,c.points.left);
                if (remeasure && (e.training_inlier || (e.held_out && e.pair_error >= 0 &&
                                                       e.pair_error <= GeometryConfig{}.inlier_threshold))) {
                    const auto seed = *project(input[b].to_original,c.points.right);
                    const auto m = remeasure_anchor(source,target,{q,seed},maps[0],maps[1],table);
                    if (m.matched) {
                        training_anchors += !e.held_out;
                        heldout_anchors += e.held_out;
                        observed[i] = SeriesFitMatch{a,b,{q,*m.matched},1};
                    }
                    const auto observed_target = m.matched.value_or(Point2d{-1,-1});
                    anchors << i << ',' << a << ',' << b << ',' << e.held_out << ',' << q.x << ',' << q.y << ','
                            << seed.x << ',' << seed.y << ',' << observed_target.x << ',' << observed_target.y << ','
                            << m.matched.has_value() << ',' << m.status << '\n';
                }
                if (!e.held_out)
                    continue;
                const auto result = audit_patch(source,target,q,maps[0],maps[1],table,patch_config());
                original_trials[i] = result;
                write_trial(rgb,a,b,i,q,result);
                ++attempts;
                qualified += result.pass;
            }
        }
        tested += attempts;
        passed += qualified;
        links += p.global_holdout_supported;
        pairs << a << ',' << b << ',' << p.training << ',' << p.training_inliers << ',' << p.held_out << ','
              << p.pair_holdout_inliers << ',' << p.tree_holdout_inliers << ',' << p.global_holdout_inliers << ','
              << p.global_holdout_inlier_p95 << ',' << p.used_for_initialization << ',' << p.global_holdout_supported
              << ',' << attempts << ',' << qualified << '\n';
    }
    if (remeasure) {
        finish(anchors);
        std::cout << "Original anchors " << training_anchors << " training / "
                  << heldout_anchors << " held out" << std::endl;
    }
    // This is a nearest-owner diagnostic over acquired rectangles. It has
    // no seam, photometric, real lens-occlusion or continuity certification.
    const auto nominal = render_nominal_sphere(out,input,sensors,fit.optical_to_reference,table);
    summary << std::setprecision(17) << std::boolalpha
            << "{\"projection\":\"" << projection_name(fit.projection)
            << "\",\"focal_per_short_side\":" << fit.focal_per_short_side
            << ",\"input_frames\":" << input.size() << ",\"frames_located\":"
            << std::ranges::count_if(fit.optical_to_reference,[](const auto &p){return p.has_value();})
            << ",\"reference_sensor\":" << fit.reference_sensor
            << ",\"training_graph_connected\":" << fit.training_graph_connected
            << ",\"heldout_graph_connected\":" << fit.heldout_graph_connected
            << ",\"reference_component_refit\":" << fit.reference_component_refit
            << ",\"descriptor_links_supported\":" << links
            << ",\"native_trials\":" << tested << ",\"native_rgb_pass\":" << passed
            << ",\"nominal_spherical_centres\":" << nominal
            << ",\"spherical_grid_centres\":524288,\"panorama_permitted\":false";
    if (recovered)
        summary<<",\"spatial_sift_recovery\":true";
    if (const auto &bundle=fit.bundle)
        summary << ",\"rotation_bundle\":{\"status\":\"" << bundle->status
                << "\",\"adopted\":" << bundle->adopted << ",\"training\":" << bundle->training
                << ",\"held_out\":" << bundle->held_out
                << ",\"inliers_before\":" << bundle->inliers_before << ",\"inliers_after\":" << bundle->inliers_after
                << ",\"focal_before\":" << bundle->focal_before << ",\"focal_after\":" << bundle->focal_after
                << ",\"capped_error_before\":" << bundle->capped_error_before
                << ",\"capped_error_after\":" << bundle->capped_error_after << '}';
    summary << "}\n";
    for (auto *file : {&pairs,&rgb,&poses,&summary,&sources,&measurements})
        finish(*file);
    const auto final = remeasure && !rectilinear && !frozen_fit
        ? review_original_refit(out,input,baseline,fit,claims,observed,original_trials,table)
        : OriginalCalibrationReview{baseline,std::move(original_trials),false,out};
    const auto centred = refine_centre ? review_optical_centre(out,input,fit,claims,observed,final,table) : final;
    const auto shaped = refine_shape ? review_radial_shape(out,input,fit,claims,observed,centred,table) : centred;
    const auto profile = refine_profile ? review_radial_profile(out,input,fit,claims,shaped,table) : std::nullopt;
    const auto &usual=profile && profile->nonregression ? *profile : shaped;
    std::optional<FisheyeOriginalRig> full_bearing;
    const auto bearing=bearing_profile ? review_bearing_profile(out,input,fit,claims,observed,usual,table,sphere_width,
                                                                 full_bearing_review ? &full_bearing : nullptr)
                                       : std::nullopt;
    const auto separate=dual_optical_centres!=DualCentreReview::none
        ? review_dual_optical_centres(out,input,fit,claims,observed,baseline,usual,table,
                                      dual_optical_centres==DualCentreReview::half_step) : std::nullopt;
    const auto &chosen=separate ? *separate : bearing ? *bearing : usual;
    std::optional<OpticalCoverageSnapshot> coverage;
    std::vector<SeriesFitMatch> photometric_training;
    if (radial_colour)
        for (std::size_t i = 0; i < observed.size(); ++i)
            if (observed[i] && fit.claims[i].training_inlier)
                photometric_training.push_back(*observed[i]);
    if (measure_apertures)
        coverage = review_lens_apertures(out/"aperture",input,work,chosen.rig,table,compose_seams,radial_colour,
                                         photometric_training,rim_cells,sphere_width,relative_aperture,search_relative_rim,
                                         device_aperture ? &*device_aperture : nullptr,rectangular_insets,aperture_pairs,
                                         rectangular_regions,bearing.has_value());
    if (measure_apertures && full_bearing) {
        const auto proposal=out/"bearing-profile"/"full-proposal";
        if (!fs::create_directory(proposal))
            throw std::runtime_error("Cannot stage a full bearing proposal");
        const auto &rig=*full_bearing;
        if (!rig.radial_profile || std::ranges::any_of(rig.poses,[](const auto &pose){return !pose;}))
            throw std::runtime_error("The full bearing proposal lacks an acquired camera model");
        std::ofstream metrics(proposal/"metrics.json"),poses(proposal/"poses.csv"), rays(proposal/"rig-rays.txt");
        fs::copy_file(out/"sources.csv",proposal/"sources.csv");
        metrics<<std::setprecision(17)<<"{\"projection\":\"equidistant\",\"focal_per_short_side\":"<<rig.focal
               <<",\"optical_shift_x_per_short_side\":"<<rig.centre_shift_per_short_side.x
               <<",\"optical_shift_y_per_short_side\":"<<rig.centre_shift_per_short_side.y
               <<",\"radial_profile\":["<<rig.radial_profile->angle_limit;
        rays<<std::setprecision(17)<<rig.poses.size()<<' '<<rig.focal<<' '<<rig.centre_shift_per_short_side.x<<' '
            <<rig.centre_shift_per_short_side.y<<' '<<rig.radial_profile->angle_limit;
        for (const auto c:rig.radial_profile->coefficients) {metrics<<','<<c;rays<<' '<<c;}
        metrics<<"],\"geometry_source\":\"unselected_full_bearing_fit\",\"panorama_permitted\":false}\n";
        rays<<'\n';
        for (const auto &pose:rig.poses) {
            for (auto value:*pose) rays<<value<<' ';
            rays<<'\n';
        }
        write_poses(poses,rig.poses);
        for (auto *f:{&metrics,&poses,&rays}) finish(*f);
        (void)review_lens_apertures(proposal/"aperture",input,work,rig,table,compose_seams,radial_colour,
                                   photometric_training,rim_cells,sphere_width,relative_aperture,search_relative_rim,
                                   device_aperture ? &*device_aperture : nullptr,rectangular_insets,aperture_pairs,
                                   rectangular_regions);
    }
    if (measure_apertures && profile && !profile->nonregression)
        (void)review_lens_apertures(out/"radial-profile/aperture",input,work,profile->rig,table,
                                   compose_seams,radial_colour,photometric_training,rim_cells);
    if (attach_planes)
        review_plane_attachments(out,input,work,chosen.rig,fit,claims,table,floor_gap ? &*coverage : nullptr);
    if (!extra.empty())
        review_supplemental_anchors(out,input,fit,claims,observed,final,extra,table);
    std::cout << "Fisheye diagnostics in " << out << std::endl;
    if (!isolate_view)
        return;
    // Use the training-only rig. A centre adjustment may have been chosen
    // using held-out criteria, so it cannot be used to identify an outlier.
    const auto removed = review_view_consistency(out/"view-consistency",input,final.rig,fit,observed);
    if (!removed)
        return;
    std::cout << "Recomputing a separate candidate without inconsistent sensor F" << *removed << std::endl;
    std::vector<BoundPhoto> retained_input;
    std::vector<RgbImage> retained_work;
    std::ofstream membership(out/"view-consistency/retained-frames.csv");
    membership << "retained_sensor,original_sensor\n";
    for (std::size_t i = 0; i < input.size(); ++i)
        if (i != *removed) {
            membership << retained_input.size() << ',' << i << '\n';
            retained_input.push_back(input[i]);
            retained_work.push_back(work[i]);
        }
    finish(membership);
    const auto retain = [&](std::span<const SeriesFitMatch> matches) {
        std::vector<SeriesFitMatch> subset;
        for (auto m : matches)
            if (m.source != *removed && m.target != *removed) {
                m.source -= m.source > *removed;
                m.target -= m.target > *removed;
                subset.push_back(m);
            }
        return subset;
    };
    options.isolate_view = false;
    options.full_bearing_review = false;
    options.recover_spatial_sift = false;
    run_fisheye_review(out/"retained",retained_input,retained_work,retain(claims),retain(extra),options);
}
} // namespace
