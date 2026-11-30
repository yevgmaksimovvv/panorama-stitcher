#include "panorama/spherical_composition.hpp"
#include "panorama/spherical_radial_colour.hpp"
#include "panorama/rotation_camera_validation.hpp"
#include "native_probe_io.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numbers>

namespace {
using namespace panorama;
using verification::native_io::require;
namespace fs = std::filesystem;

constexpr double pi = std::numbers::pi;
constexpr std::size_t sensor_width = 241, sensor_height = 161;
constexpr double focal = 140;

Homography yaw_matrix(double yaw) {
    const auto c = std::cos(yaw), s = std::sin(yaw);
    return {c, 0, s, 0, 1, 0, -s, 0, c};
}

std::array<double, 3> analytic_colour(Direction3d ray) {
    return {.28+.09*ray.x+.04*std::sin(14*ray.z+13*ray.y),
            .32+.07*ray.y+.05*std::cos(9*ray.x-21*ray.z),
            .36+.13*ray.z+.04*std::cos(23*ray.x+8*ray.y)};
}

std::uint8_t encode(double value) {
    const auto srgb = value < .0031308 ? 12.92*value : 1.055*std::pow(value, 1/2.4)-.055;
    return std::uint8_t(std::lround(255 * srgb));
}

struct Ring {
    std::vector<RgbImage> images;
    std::vector<RotationCamera> cameras;
    std::vector<double> exposures;
};

Ring ring() {
    Ring out;
    for (std::size_t f = 0; f < 8; ++f) {
        const auto heading = pi * f / 4;
        const auto r = yaw_matrix(heading);
        const auto exposure = 1 + .07 * std::sin(2 * heading) + .16 * std::sin(heading);
        out.cameras.emplace_back(PinholeIntrinsics{sensor_width,sensor_height,focal,focal,120,80},r);
        out.exposures.push_back(exposure);
        RgbImage image{sensor_width,sensor_height,std::vector<std::uint8_t>(3*sensor_width*sensor_height)};
        for (std::size_t y=0;y<sensor_height;++y)
            for (std::size_t x=0;x<sensor_width;++x) {
                const auto u=(double(x)-120)/focal, v=(double(y)-80)/focal;
                const auto norm=std::sqrt(1+u*u+v*v);
                const auto colour=analytic_colour({(r[0]*u+r[2])/norm,v/norm,(r[6]*u+r[8])/norm});
                for (std::size_t c=0;c<3;++c)
                    image.pixels[3*(y*sensor_width+x)+c]=encode(colour[c]*exposure);
            }
        out.images.push_back(std::move(image));
    }
    return out;
}

std::uint16_t expected_mask(Direction3d ray) {
    std::uint16_t mask = 0;
    for (std::size_t f=0;f<8;++f) {
        const auto r=yaw_matrix(pi*f/4);
        const auto native_x=r[0]*ray.x+r[6]*ray.z;
        const auto depth=r[2]*ray.x+r[8]*ray.z;
        if (depth>0 && 2*focal*std::abs(native_x)<=depth*sensor_width &&
            2*focal*std::abs(ray.y)<=depth*sensor_height)
            mask|=std::uint16_t(1U<<f);
    }
    return mask;
}

void periodic(const fs::path &output = {}) {
    const auto fixture=ring();
    const SphericalCompositionConfig config{256, 131072, pi/8};
    const auto result=compose_spherical(fixture.images,fixture.cameras,config);
    std::cout<<"Colour "<<result.colour_supported<<" / seam excess "<<result.maximum_seam_excess
             <<" / wrap neighbours "<<result.wrap_neighbour_edges<<" / wrap seams "<<result.wrap_seam_edges<<'\n';
    require(result.colour_supported && result.seams_supported() && !result.introduced_clipped_pixels,
            "Compatible analytic ring failed colour or seam validation");
    require(result.cut_wrap_edges==result.wrap_neighbour_edges && result.cut_wrap_edges>0 &&
                result.wrap_seam_edges>0 && result.energy<=result.initial_energy,
            "Periodic test did not optimize and measure a cut crossing");
    for (std::size_t f=0;f<fixture.cameras.size();++f)
        for (auto gain:result.applied_gains[f])
            require(std::abs(gain*fixture.exposures[f]-1)<.004,
                    "Estimated global exposure gain differs from the known exposure");
    std::size_t covered=0;
    int maximum_colour_error=0;
    for (std::size_t p=0;p<result.coverage.size();++p) {
        const auto longitude=((p%config.width+.5)/config.width-.5)*2*pi+config.longitude_offset;
        const auto latitude=(.5-(p/config.width+.5)/(config.width/2))*pi;
        const Direction3d ray{std::cos(latitude)*std::sin(longitude),-std::sin(latitude),
                              std::cos(latitude)*std::cos(longitude)};
        const auto mask=expected_mask(ray);
        require(mask==result.coverage[p],"Output coverage differs from independent pinhole projection");
        if (mask) {
            ++covered;
            require(result.owner[p]<8 && (mask&(1U<<result.owner[p])),"Selected RGB comes from an absent ray");
            const auto rgb=analytic_colour(ray);
            for (std::size_t c=0;c<3;++c)
                maximum_colour_error=std::max(maximum_colour_error,
                    std::abs(int(result.rgb.pixels[3*p+c])-int(encode(rgb[c]))));
        } else
            require(result.owner[p]==255 && !result.rgb.pixels[3*p] && !result.rgb.pixels[3*p+1] &&
                        !result.rgb.pixels[3*p+2],"Missing rays synthesized output colour");
    }
    std::cout<<"All coverage checked, acquired "<<covered<<" / "<<result.coverage.size()
             <<" / maximum RGB8 error "<<maximum_colour_error<<'\n';
    require(covered==result.covered && covered<result.coverage.size() && maximum_colour_error<=2,
            "Acquired detail or transparent polar gaps changed");
    auto bounded=config;
    bounded.maximum_seam_nodes=300;
    const auto coarse=compose_spherical(fixture.images,fixture.cameras,bounded);
    require(coarse.seam_nodes<=300 && coarse.seam_width<config.width && coarse.coverage==result.coverage &&
                coarse.coverage_fallback_pixels && coarse.covered==covered,
            "Coarsening the cut removed output support or exceeded budget");
    if (!output.empty()) {
        std::vector<NativeGeometryPair> pairs{{0,7,true}};
        for (std::size_t f=0;f<7;++f)
            pairs.push_back({f,f+1,true});
        const auto poses=rotation_camera_pose_matrices(fixture.cameras,0);
        const auto review=review_rotation_camera_images(fixture.images,poses,pairs,0);
        write_spherical_loop_review(output,fixture.images,&review,config);
    }
}

void unobserved_cut() {
    const std::vector<RotationCamera> cameras{
        {{200,120,100,100,99.5,59.5},yaw_matrix(3*pi/4)},
        {{200,120,100,100,99.5,59.5},yaw_matrix(-3*pi/4)}};
    const std::vector<RgbImage> images{{200,120,std::vector<std::uint8_t>(3*200*120,30)},
                                       {200,120,std::vector<std::uint8_t>(3*200*120,200)}};
    const auto result=compose_spherical(images,cameras,{64,131072,0});
    require(result.cut_wrap_edges && result.cut_wrap_edges==result.wrap_seam_edges &&
                result.wrap_seam_edges==result.unmeasured_seams &&
                !result.colour_supported && !result.seams_supported(),
            "A cross-cut transition without a common source was accepted");
}

void conflicting_cut() {
    const std::vector<RotationCamera> cameras{
        {{200,120,80,100,99.5,59.5},yaw_matrix(3*pi/4)},
        {{200,120,80,100,99.5,59.5},yaw_matrix(-3*pi/4)}};
    const std::vector<RgbImage> images{{200,120,std::vector<std::uint8_t>(3*200*120,30)},
                                       {200,120,std::vector<std::uint8_t>(3*200*120,253)}};
    const auto result=compose_spherical(images,cameras,{64,131072,0});
    require(result.cut_wrap_edges && result.conflicting_seams && result.maximum_seam_excess>.5 &&
                !result.colour_supported && !result.seams_supported(),
            "Forced cross-source radiance jump was counted as a safe seam");
}

void periodic_repair() {
    const std::array<double, 2> headings{pi-.62,-pi+.62};
    std::vector<RotationCamera> cameras;
    std::vector<RgbImage> images;
    constexpr std::size_t width=321,height=241;
    constexpr double f=160;
    for (std::size_t slot=0;slot<headings.size();++slot) {
        const auto r=yaw_matrix(headings[slot]);
        cameras.emplace_back(PinholeIntrinsics{width,height,f,f,160,120},r);
        RgbImage image{width,height,std::vector<std::uint8_t>(3*width*height,90)};
        if (slot==1) {
            for (std::size_t x=0;x<width;++x) {
                const auto u=(double(x)-160)/f;
                const auto longitude=std::atan2(r[0]*u+r[2],r[6]*u+r[8]);
                if (std::abs(std::remainder(longitude-pi,2*pi))<.06)
                    for (std::size_t y=100;y<=140;++y)
                        std::fill_n(image.pixels.data()+3*(y*width+x),3,253);
            }
        }
        images.push_back(std::move(image));
    }
    const SphericalCompositionConfig coarse_config{256,512,0,false};
    const auto coarse=compose_spherical(images,cameras,coarse_config);
    auto config=coarse_config;
    config.refine_seams=true;
    const auto repaired=compose_spherical(images,cameras,config);
    std::cout<<"Periodic repair: failures "<<coarse.conflicting_seams<<" -> "<<repaired.conflicting_seams
             <<" / wrapped edges in local solve "<<repaired.repair_wrap_edges
             <<" / changed pixels "<<repaired.repaired_source_pixels<<'\n';
    require(coarse.wrap_seam_edges && coarse.conflicting_seams && repaired.repair_adopted_cuts &&
                repaired.repair_wrap_edges && repaired.repaired_source_pixels &&
                repaired.conflicting_seams<coarse.conflicting_seams,
            "Full-resolution repair did not remove a real conflict across the longitude cut");
    require(coarse.coverage==repaired.coverage && coarse.applied_gains==repaired.applied_gains &&
                repaired.unmeasured_seams<=coarse.unmeasured_seams &&
                repaired.introduced_clipped_pixels<=coarse.introduced_clipped_pixels &&
                repaired.repair_work_nodes<=4*config.maximum_repair_nodes,
            "Periodic seam repair changed coverage, colour, observation or work limits");
    for (std::size_t i=0;i<coarse.seam_risk.size();++i)
        require(repaired.seam_risk[i]<=1 || repaired.seam_risk[i]<=coarse.seam_risk[i],
                "An originally safe pixel gained a failed transition");
    config.maximum_repair_nodes=32;
    const auto bounded=compose_spherical(images,cameras,config);
    require(bounded.repair_budget_refusals && !bounded.repair_adopted_cuts && bounded.owner==coarse.owner &&
                bounded.coverage==coarse.coverage && bounded.conflicting_seams==coarse.conflicting_seams,
            "Budget refusal silently modified the seam");
}
void wide_repair() {
    constexpr std::size_t canvas_width = 256;
    const SphericalSourceSampler sample = [](std::size_t source,std::size_t pixel,std::size_t width)
        -> std::optional<SphericalSourceSample> {
        const auto x = (2*(pixel%width)+1)*canvas_width/(2*width);
        const auto y = (2*(pixel/width)+1)*(canvas_width/2)/width;
        if (x == 64 && y == 6)
            return {};
        const auto glare = source == 1 && x >= 106 && x <= 150;
        const auto light = glare ? 1. : .18;
        const auto preferred = std::size_t(x >= canvas_width/2);
        return SphericalSourceSample{{light,light,light},source == preferred ? 0. : 20.};
    };
    SphericalCompositionConfig config;
    config.width = canvas_width;
    config.protect_nearest_seams = true;
    config.maximum_repair_nodes = 2048;
    const auto bounded = compose_spherical_samples(2,sample,config);
    config.maximum_repair_nodes = 32768;
    const auto expanded = compose_spherical_samples(2,sample,config);
    require(bounded.conflicting_seams > 0 && expanded.conflicting_seams == 0 &&
                expanded.repair_adopted_cuts > 0 && !expanded.nearest_worse_edges,
            "A wider cut failed to route around a highlight wider than the initial neighbourhood");
    require(expanded.coverage == bounded.coverage && expanded.owner[6*canvas_width+64] == 255 &&
                expanded.applied_gains == bounded.applied_gains && !expanded.introduced_clipped_pixels &&
                expanded.repair_work_nodes <= 4*config.maximum_repair_nodes,
            "Wider seam repair changed camera support, gains or the shared cut budget");
    for (std::size_t p = 0; p < bounded.owner.size(); ++p)
        if (bounded.owner[p] != expanded.owner[p]) {
            const auto old = sample(bounded.owner[p],p,canvas_width);
            const auto replacement = sample(expanded.owner[p],p,canvas_width);
            require(old && replacement && (old->linear_rgb[0] == 1 || replacement->linear_rgb[0] < 1),
                    "Wider seam repair discarded a previously unsaturated source channel");
        }
}
void common_source_repair() {
    constexpr std::size_t w = 32;
    const auto sample = [](bool clipped,std::size_t offset = 0,
                           std::array<std::size_t,3> labels = {0,1,2}) {
        return [=](std::size_t f,std::size_t p,std::size_t width) -> std::optional<SphericalSourceSample> {
            const auto x = ((2*(p%width)+1)*w/(2*width)+w-offset)%w;
            const auto physical = labels[f];
            if ((physical == 0 && x > 16) || (physical == 1 && x < 15) ||
                (physical == 2 && (x < 14 || x > 17)))
                return {};
            const double light = physical == 0 || (physical == 2 && x < 16) ? .10 : .50;
            const auto measured = physical == 2 && clipped && (x == 15 || x == 16) ? 1. : light;
            const auto incumbent = std::size_t(x >= 16);
            return SphericalSourceSample{{measured,measured,measured},physical == incumbent ? 0. : 100.};
        };
    };
    SphericalCompositionConfig config;
    config.width = w;
    config.refine_seams = false;
    config.protect_nearest_seams = true;
    const auto before = compose_spherical_samples(3,sample(false),config);
    config.refine_seams = true;
    const auto after = compose_spherical_samples(3,sample(false),config);
    require(before.conflicting_seams > 0 && after.conflicting_seams == 0 &&
                after.common_source_repairs > 0 && after.coverage == before.coverage &&
                after.owner[15] == 2 && after.owner[16] == 2 &&
                !after.nearest_worse_edges && !after.introduced_clipped_pixels,
            "A common source did not close a seam that its two incumbent sources could not repair");
    const auto rejected = compose_spherical_samples(3,sample(true),config);
    require(!rejected.common_source_repairs && rejected.conflicting_seams > 0,
            "Common-source repair hid a conflict by replacing acquired detail with saturated pixels");
    const auto wrapped = compose_spherical_samples(3,sample(false,16,{2,0,1}),config);
    require(wrapped.common_source_repairs == after.common_source_repairs &&
                !wrapped.conflicting_seams && wrapped.repair_wrap_edges > 0 &&
                wrapped.owner[31] == 0 && wrapped.owner[0] == 0,
            "Common-source repair changed after moving the edge across longitude and renumbering cameras");

    const auto extended = [&](bool blocked) {
        return [&,blocked](std::size_t f,std::size_t p,std::size_t width) -> std::optional<SphericalSourceSample> {
            if (f != 2)
                return sample(false)(f,p,width);
            const auto x = (2*(p%width)+1)*w/(2*width);
            if (x < 14 || x > (blocked ? 16 : 18))
                return {};
            const auto light = x == 14 ? .10 : x == 18 ? .50 : .75;
            return SphericalSourceSample{{light,light,light},100.};
        };
    };
    const auto joined = compose_spherical_samples(3,extended(false),config);
    require(joined.common_source_repairs && !joined.conflicting_seams && joined.owner[17] == 2 &&
                joined.owner[(w/2-1)*w+17] == 2 && !joined.nearest_worse_edges,
            "Common-source repair failed to propagate to a required adjacent region");
    const auto stopped = compose_spherical_samples(3,extended(true),config);
    require(!stopped.common_source_repairs && stopped.conflicting_seams,
            "A partial common-source move was committed without its required neighbour");
}
void guarded_projected_seam() {
    SphericalCompositionConfig config{64,128,0,false};
    const SphericalSourceSampler sample = [](std::size_t source,std::size_t pixel,std::size_t width)
        -> std::optional<SphericalSourceSample> {
        const auto x = (2*(pixel%width)+1)*64/(2*width);
        const auto y = (2*(pixel/width)+1)*64/(2*width);
        if ((x == 9 && y == 5) || (source == 0 && x > 47) || (source == 1 && x < 16))
            return {};
        // Local displacement or glare, so a global gain cannot make the
        // coarse-grid boundary at x=28 safe. The optical choice is x=29.
        const auto light = source == 1 && (x == 27 || x == 28) ? .50 : .10;
        const auto preferred = std::size_t(x >= 29);
        return SphericalSourceSample{{light,light,light},source == preferred ? 0. : 100.};
    };
    const auto unguarded = compose_spherical_samples(2,sample,config);
    require(unguarded.nearest_worse_edges > 0,
            "Analytic coarse cut did not exercise the unsafe alternative");
    config.protect_nearest_seams = true;
    const auto guarded = compose_spherical_samples(2,sample,config);
    require(guarded.coarse_proposal_refused && guarded.proposed_worse_edges > 0 &&
                guarded.owner == guarded.nearest_owner && !guarded.nearest_worse_edges,
            "A worse coarse edge was committed over the optical source baseline");
    require(guarded.coverage == unguarded.coverage && guarded.owner[5*64+9] == 255 &&
                guarded.wrap_neighbour_edges == 32 && guarded.unmeasured_seams > 0,
            "Guarded seam erased a hole or accepted an unmeasured wrap transition");
}
void radial_colour_model() {
    const auto trial = [](double quadratic,RadialProfilePolicy policy = RadialProfilePolicy::monotonic) {
        return fit_spherical_radial_colour(3,[&](std::size_t f,std::size_t p,std::size_t w)
            -> std::optional<SphericalSourceSample> {
            const auto x = p%w,y = p/w;
            const auto wave = std::sin(.05*x+.09*y+.86*f);
            const double r2 = .02+.23*wave*wave;
            const double radial = std::exp(r2*(quadratic+.8*r2));
            const double light = .22 + .12*std::sin(.04*x + .07*y);
            constexpr std::array<std::array<double,3>,3> exposure{{{1,1,1},{1.08,.94,1.11},{.87,1.14,1.04}}};
            std::array<double,3> rgb{};
            for (std::size_t c = 0; c < 3; ++c)
                rgb[c] = light*double(8+c)/10/(radial*exposure[f][c]);
            // Deliberate mismatches in training only, as a separate robust leak check.
            if (f == 1 && p%127 == 0 && (x/4+y/4)%2 == 0)
                rgb[0] *= 1.6;
            return SphericalSourceSample{rgb,0,r2};
        },policy);
    };
    const auto actual = trial(1.4);
    require(actual.candidate_available && actual.monotonic && actual.heldout_supported &&
                std::abs(actual.quadratic-1.4) < .001 && std::abs(actual.quartic-.8) < .003 &&
                actual.checks.size() == 9,"Known radial shading was not recovered on held-out RGB");
    const auto impossible = trial(-1.4,RadialProfilePolicy::free_diagnostic);
    require(impossible.candidate_available && !impossible.monotonic && !impossible.heldout_supported,
            "Photometry accepted a radial profile that brightens towards the optical centre");
    const auto constrained = trial(-1.4);
    require(constrained.candidate_available && constrained.monotonic,
            "Constrained least squares failed to fit a physically monotonic alternative");

    const SphericalSourceSampler matched = [](std::size_t f,std::size_t p,std::size_t w) {
        const auto x = p%w,y = p/w;
        const auto wave = std::sin(.062*x+.075*y+f);
        const auto r2 = .02+.22*wave*wave;
        const auto light = .28 + .04*std::sin(.07*x+.08*y);
        const auto raw = light/std::exp(.9*r2+.6*r2*r2);
        return std::optional(SphericalSourceSample{{raw,.9*raw,.8*raw},0,r2});
    };
    std::vector<RadialNativeColour> anchors;
    for (std::size_t a = 0; a < 3; ++a)
        for (std::size_t b = a+1; b < 3; ++b)
            for (std::size_t p = 73; p < 16'000; p += 1387) {
                const auto l = *matched(a,p,256),r = *matched(b,p,256);
                anchors.push_back({a,b,l.linear_rgb,r.linear_rgb,l.optical_radius_squared,
                                   r.optical_radius_squared});
            }
    const auto misleading_dense_training = [&](std::size_t f,std::size_t p,std::size_t w) {
        auto s = matched(f,p,w);
        if (f == 1 && ((p%w)/4+(p/w)/4)%2 == 0)
            for (auto &c : s->linear_rgb)
                c *= 1.5;
        return s;
    };
    const auto robust = fit_spherical_radial_colour(3,misleading_dense_training,
                                                   RadialProfilePolicy::monotonic,0,anchors);
    require(robust.heldout_supported && std::abs(robust.quadratic-.9) < 1e-9 &&
                std::abs(robust.quartic-.6) < 1e-9,
            "Native correspondence fitting incorrectly included dense candidate training samples");
}
void fixed_colour_update() {
    SphericalComposition setup;
    setup.rgb.width = 16;
    setup.rgb.height = 8;
    setup.owner.resize(128);
    setup.applied_gains.resize(2,{1,1,1});
    for (std::size_t i = 0; i < setup.owner.size(); ++i)
        setup.owner[i] = std::uint8_t(i%16 >= 8);
    const SphericalSourceSampler raw = [](std::size_t,std::size_t,std::size_t) {
        return SphericalSourceSample{{.8,.7,.6},0,.2};
    };
    const SphericalSourceSampler changed = [](std::size_t f,std::size_t,std::size_t) {
        return SphericalSourceSample{f ? std::array{1.05,.8,.7} : std::array{.8,.7,.6},0,.2};
    };
    const auto audit = audit_spherical_colour_update(setup,raw,changed);
    require(audit.new_clipped_centres == 64 && audit.worse_edges == 16 && audit.conflicting_edges == 16,
            "Brightness update failed to report new clipping or a wrap seam regression");
    const auto unchanged = audit_spherical_colour_update(setup,raw,raw);
    require(!unchanged.new_clipped_centres && !unchanged.worse_edges && !unchanged.conflicting_edges,
            "An unchanged owned image failed the photometric guard");
}
void coverage_extension() {
    SphericalComposition base;
    base.rgb.width = 16;
    base.rgb.height = 8;
    base.owner.resize(128,255);
    base.applied_gains = {{1,1,1},{1,1,1},{2,1,1}};
    base.owner[15] = base.owner[53] = base.owner[76] = 1;
    std::vector<std::uint8_t> proposed(128,255);
    for (const auto i : {0,52,75,114,120})
        proposed[i] = 0;
    proposed[115] = proposed[121] = 1;
    proposed[84] = 2;
    std::array<std::array<std::optional<SphericalSourceSample>,128>,3> original{};
    const auto set = [&](std::size_t source,std::size_t pixel,double grey) {
        original[source][pixel] = SphericalSourceSample{{grey,grey,grey},0};
    };
    set(0,0,.36);
    set(0,15,.37);
    set(1,15,.39);
    set(0,52,.1);
    set(0,53,.1);
    set(1,53,.6);
    set(0,75,.3);
    set(1,76,.3);
    set(2,84,.5);
    set(0,114,.1);
    set(0,115,.1);
    set(1,115,.6);
    set(0,120,.2);
    set(1,120,.23);
    set(1,121,.24);
    const auto audit = guard_spherical_coverage_extension(base,proposed,
        [&](std::size_t source,std::size_t p,std::size_t) {return original.at(source).at(p);});
    using Status = SphericalExtensionStatus;
    require(audit.status[0] == Status::adopted && audit.status[15] == Status::none &&
                audit.status[52] == Status::excess && audit.status[75] == Status::unmeasured &&
                audit.status[84] == Status::saturated && audit.status[114] == Status::excess &&
                audit.status[115] == Status::excess && audit.status[120] == Status::adopted &&
                audit.status[121] == Status::adopted,
            "Coverage extension bypassed a boundary, support or clipping guard");
    require(audit.added_source_edges == 2 && std::abs(audit.maximum_excess-.03) < 1e-12,
            "Coverage extension failed to include the wrap and new-to-new transitions");
    // The source gradient explains a jump in the centre-sampled mosaic. It
    // cannot excuse the same jump when the new RGB comes from another footprint.
    set(0,53,.6);
    const auto observed=[&](std::size_t source,std::size_t p,std::size_t) {return original.at(source).at(p);};
    const auto centres=guard_spherical_coverage_extension(base,proposed,observed);
    const auto partial=guard_spherical_coverage_extension(base,proposed,observed,
                                                         SphericalExtensionColour::absolute_jump);
    require(centres.status[52]==Status::adopted && partial.status[52]==Status::excess &&
                partial.status[75]==Status::unmeasured && partial.status[0]==Status::adopted,
            "Fractional coverage used a source gradient or skipped the shared-camera check");
    const auto same_subcell=[](std::size_t a,std::size_t b,std::uint8_t,std::uint8_t) {
        const auto lower=std::min(a,b);
        return (lower==75 || lower==52) && std::max(a,b)==lower+1;
    };
    const auto supported=guard_spherical_coverage_extension(base,proposed,observed,
                                    SphericalExtensionColour::absolute_jump,same_subcell);
    require(supported.status[75]==Status::adopted && supported.status[52]==Status::excess &&
                supported.status[0]==Status::unmeasured,
            "A shared subcell did not establish support or bypassed the absolute colour guard");
}
void local_reprojection() {
    SphericalComposition basis;
    basis.rgb.width=16;
    basis.rgb.height=8;
    basis.owner.assign(128,0);
    basis.owner[56]=1;
    basis.applied_gains={{1,1,1},{1,1,1}};
    const SphericalSourceSampler original=[](std::size_t,std::size_t,std::size_t)
        -> std::optional<SphericalSourceSample> {return SphericalSourceSample{{.3,.3,.3},0};};
    std::vector<std::optional<SphericalReprojectionSample>> proposal(128);
    const auto propose=[&](std::size_t i,double value) {proposal[i]=SphericalReprojectionSample{1,{value,value,value}};};
    propose(15,.31);
    propose(0,.49);
    propose(41,.33);
    propose(55,.59);
    propose(100,1);
    const auto result=guard_spherical_reprojection(basis,original,proposal);
    require(result.components==4 && result.rejected_components==3 && result.accepted[41] &&
                !result.accepted[15] && !result.accepted[0] && !result.accepted[55] && !result.accepted[100] &&
                result.touched_edges==4 && result.conflicting_before==0 && result.conflicting_after==0,
            "Local reprojection bypassed an atomic wrap, source-edge or clipping guard");
    std::vector<std::uint8_t> pinned(128),other(128);
    pinned[15]=1;
    other[0]=other[1]=other[33]=other[34]=1;
    const auto isolated=select_isolated_spherical_patch(16,8,pinned,other);
    require(!isolated[0] && !isolated[1] && isolated[33] && isolated[34],
            "Independently verified patches shared an edge across longitude wrap");
}
void frozen_joint_labels() {
    constexpr std::size_t w=16,h=8,a=3*w+w-1,b=3*w;
    SphericalComposition base;
    base.rgb.width=w;
    base.rgb.height=h;
    base.applied_gains.resize(4,{1,1,1});
    base.owner.assign(w*h,255);
    base.owner[a]=0;
    base.owner[b]=1;
    const SphericalSourceSampler observed=[](std::size_t f,std::size_t p,std::size_t)
        ->std::optional<SphericalSourceSample> {
        if (p!=a && p!=b)
            return {};
        if (f==0)return SphericalSourceSample{p==a ? std::array{.10,.2,.2} : std::array{.10,1.,.2},0};
        if (f==1)return p==b ? std::optional(SphericalSourceSample{{.90,.2,.2},0}) : std::nullopt;
        if (f==2)return SphericalSourceSample{p==a ? std::array{.55,.2,.2} : std::array{.55,1.,.2},0};
        return SphericalSourceSample{p==a ? std::array{.55,.2,1.} : std::array{.55,.2,.2},0};
    };
    std::vector<std::uint8_t> locks(w*h);
    const auto joined=repair_frozen_spherical_seam(base,observed,locks);
    require(joined.conflicts_before==1 && joined.conflicts_after==0 && joined.joint_moves==1 &&
                joined.changed_pixels==2 && joined.owner[a]==2 && joined.owner[b]==3,
            "The joint seam did not avoid two added saturated channels while repairing the longitude wrap");
    for (std::size_t p=0;p<w*h;++p)
        if (p!=a && p!=b)
            require(joined.owner[p]==base.owner[p],"The joint seam changed unobserved coverage");
    locks[a]=1;
    const auto refused=repair_frozen_spherical_seam(base,observed,locks);
    require(refused.owner==base.owner && refused.conflicts_after==1 && !refused.joint_moves,
            "The joint seam modified a protected source or invented a repair");
}

void frozen_propagation() {
    SphericalComposition base;
    base.rgb.width=16;
    base.rgb.height=8;
    base.owner.assign(128,255);
    base.owner[15]=0;
    base.owner[0]=1;
    base.owner[1]=base.owner[2]=2;
    base.applied_gains={{1,1,1},{1,1,1},{1,1,1}};
    const SphericalSourceSampler original=[](std::size_t f,std::size_t p,std::size_t)
        -> std::optional<SphericalSourceSample> {
        double value=-1;
        if (f==0 && (p==15 || p==0 || p==1))value=.2;
        if ((f==1 && p==0) || (f==2 && (p==0 || p==1)))value=.6;
        if (f==2 && p==2)value=.3;
        if (value<0)return {};
        return SphericalSourceSample{{value,value,value},0};
    };
    std::vector<std::uint8_t> protected_pixels(128);
    const auto repaired = repair_frozen_spherical_seam(base,original,protected_pixels);
    require(repaired.conflicts_before==1 && repaired.conflicts_after==0 && repaired.moves==1 &&
                repaired.changed_pixels==2 && repaired.owner[15]==0 && repaired.owner[0]==0 &&
                repaired.owner[1]==0 && repaired.owner[2]==2,
            "Frozen seam did not propagate through a third owner across longitude wrap");
    protected_pixels[1]=1;
    const auto refused = repair_frozen_spherical_seam(base,original,protected_pixels);
    require(refused.owner==base.owner && refused.conflicts_after==1 && !refused.moves,
            "The repair crossed a protected pixel or partially committed its component");
    const auto bounded = repair_frozen_spherical_seam(base,original,std::vector<std::uint8_t>(128),1);
    require(bounded.budget_exhausted && bounded.owner==base.owner,
            "Exhausted propagation published a partial seam");
}
} // namespace

int main(int argc,char **argv) try {
    require(argc==2 || argc==3,"Supply spherical test and optional output folder");
    const std::string_view mode=argv[1];
    if (mode=="periodic")
        periodic(argc==3?fs::path(argv[2]):fs::path{});
    else if (mode=="unobserved_cut" && argc==2)
        unobserved_cut();
    else if (mode=="conflicting_cut" && argc==2)
        conflicting_cut();
    else if (mode=="periodic_repair" && argc==2)
        periodic_repair();
    else if (mode=="wide_repair" && argc==2)
        wide_repair();
    else if (mode=="common_source_repair" && argc==2)
        common_source_repair();
    else if (mode=="guarded_projected_seam" && argc==2)
        guarded_projected_seam();
    else if (mode=="radial_colour" && argc==2)
        radial_colour_model();
    else if (mode=="fixed_colour_update" && argc==2)
        fixed_colour_update();
    else if (mode=="coverage_extension" && argc==2)
        coverage_extension();
    else if (mode=="local_reprojection" && argc==2)
        local_reprojection();
    else if (mode=="frozen_propagation" && argc==2)
        frozen_propagation();
    else if (mode=="frozen_joint_labels" && argc==2)
        frozen_joint_labels();
    else
        throw std::invalid_argument("Unknown spherical composition test");
} catch(const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
