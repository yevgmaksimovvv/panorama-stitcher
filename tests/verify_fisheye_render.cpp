#ifdef PANORAMA_HAVE_OPENCV_BLENDING
#include "fisheye_gap/overlap_feather.hpp"
#endif
#include "panorama/screened_gradient.hpp"
#include "fisheye_mixed_export.hpp"
#include "fisheye_commands.hpp"
#include "fisheye_factory.hpp"
#include "fisheye_factory_geometry.hpp"
#include "fisheye_duplicate_audit.hpp"
#include "fisheye_floor_recovery.hpp"
#include "panorama/coupled_deformation.hpp"
#include "panorama/detail/native_descriptor_filter.hpp"
#include "native_probe_io.hpp"
#include "fisheye_profile_io.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/detail/dense_normal.hpp"
#include "panorama/radiometry.hpp"
#include "panorama/detail/fisheye_native_matching.hpp"
#include "panorama/detail/projected_sample_grid.hpp"
#include "panorama/detail/native_harris_queries.hpp"
#include "panorama/fisheye_aperture.hpp"
#include "panorama/fisheye_device_aperture.hpp"
#include "panorama/fisheye_floor_gain.hpp"
#include "panorama/fisheye_plane.hpp"
#include "panorama/resampling.hpp"
#include "panorama/rotation_translation.hpp"
#include "panorama/scene_native_reanchor.hpp"
#include "panorama/scene_bundle.hpp"
#include "panorama/scene_depth_surface.hpp"
#include "panorama/scene_position_seed.hpp"
#include "panorama/spherical_composition.hpp"
#include "panorama/spherical_view.hpp"
#include "panorama/seam.hpp"
#include "panorama/native_blend.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <limits>
#include <memory>
#include <map>
#include <numbers>
#include <numeric>
#include <queue>
#include <ranges>
#include <regex>
#include <set>
#include <sstream>
#include <stb_image.h>

#ifdef PANORAMA_HAVE_OPENCV_BLENDING
#include "blenders.hpp"
#include <opencv2/imgproc.hpp>
#ifdef PANORAMA_HAVE_OPENCV_EXPOSURE
#include "exposure_compensate.hpp"
#endif
#endif

namespace {
using namespace panorama;
using namespace verification::native_io;
using Vector = std::array<double,3>;
using Color = std::array<std::uint8_t,3>;
using Axes = std::array<Vector,3>;
constexpr double pi = std::numbers::pi;
double dot(Vector a,Vector b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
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
Lens optical_model(const fs::path &p) {
    require(fs::file_size(p) < 4096,"Fisheye report exceeds its metadata budget");
    std::ifstream metrics(p);
    std::string report;
    require(bool(std::getline(metrics,report)),"Missing fisheye summary");
    std::smatch fields;
    const std::regex optical(R"re("projection":"(equisolid|equidistant|rectilinear)","focal_per_short_side":([-+0-9.eE]+))re");
    require(std::regex_search(report,fields,optical),"Missing radial model in fisheye summary");
    const auto projection=fields[1]=="rectilinear" ? FisheyeProjection::rectilinear :
                          fields[1]=="equisolid" ? FisheyeProjection::equisolid : FisheyeProjection::equidistant;
    Lens lens{projection,number(fields[2]),0};
    const std::regex polynomial(R"re("radial_bend":([-+0-9.eE]+))re");
    if (std::regex_search(report,fields,polynomial))
        lens.bend = number(fields[1]);
    const std::regex outer(R"re("outer_radial_bend":([-+0-9.eE]+))re");
    if (std::regex_search(report,fields,outer)) {
        lens.outer_bend = number(fields[1]);
        lens.fitted_shape = true;
    }
    const std::regex optical_shift(R"re("optical_shift_x_per_short_side":([-+0-9.eE]+),"optical_shift_y_per_short_side":([-+0-9.eE]+))re");
    if (std::regex_search(report,fields,optical_shift)) {
        lens.shift = {number(fields[1]),number(fields[2])};
        lens.fitted_shift = true;
    }
    if (report.find("\"optical_centres_per_short_side\"")!=std::string::npos) {
        const std::regex separate(R"re("optical_centres_per_short_side":\[\[([-+0-9.eE]+),([-+0-9.eE]+)\],\[([-+0-9.eE]+),([-+0-9.eE]+)\]\])re");
        require(std::regex_search(report,fields,separate) && !lens.fitted_shift && !lens.rectilinear(),
                "Invalid separate optical centres");
        lens.view_centres=std::array{Point2d{number(fields[1]),number(fields[2])},
                                     Point2d{number(fields[3]),number(fields[4])}};
        require(std::ranges::all_of(*lens.view_centres,[](Point2d p) {
            return std::max(std::abs(p.x),std::abs(p.y))<maximum_fisheye_centre_shift;
        }),"Separate optical centre escapes its fitting bounds");
    }
    require(lens.focal > 0 && 3*std::abs(lens.bend)+5*std::abs(lens.outer_bend) <= .75,
            "Invalid original lens parameters");
    lens.profile=read_radial_profile(report);
    require(!lens.rectilinear() || (!lens.profile && lens.bend==0 && lens.outer_bend==0),
            "Rectilinear optics cannot carry a fisheye radial profile");
    lens.training_guard=report.find("\"profile_training_guard\":true")!=std::string::npos;
    lens.joint_profile=report.find("\"joint_radial_profile\":true")!=std::string::npos;
    lens.bearing_profile=report.find("\"bearing_profile\":true")!=std::string::npos;
    require(!lens.bearing_profile || (lens.joint_profile && lens.profile && !lens.equisolid() &&
                lens.profile->coefficients[1]==0. && lens.profile->coefficients[3]==0.),
            "Bearing profile is missing its odd cubic model");
    require(!lens.joint_profile || (lens.profile && !lens.training_guard &&
                std::max(std::abs(lens.shift.x),std::abs(lens.shift.y))<.25),
            "Joint calibration is missing its bounded optical model");
    return lens;
}
double replay_radial_upper(const FisheyeRadialProfile &profile) {
    double sum=0;
    for (std::size_t i=0;i<profile.coefficients.size();++i)
        sum+=(i+1)*std::abs(profile.coefficients[i]);
    return sum/profile.angle_limit;
}
double replay_profile_radius(const FisheyeRadialProfile &profile,double u) {
    double radius=0,power=u;
    for (double c:profile.coefficients) {
        radius+=c*power;
        power*=u;
    }
    return radius;
}
Axes rotation(const std::vector<std::string> &r) {
    Axes columns;
    for (std::size_t j = 0; j < columns.size(); ++j)
        for (std::size_t k = 0; k < columns[j].size(); ++k)
            columns[j][k] = number(r[1+3*k+j]);
    for (std::size_t i = 0; i < columns.size(); ++i)
        for (std::size_t j = 0; j < columns.size(); ++j)
            require(std::abs(dot(columns[i],columns[j])-(i == j)) < 1e-10,"Fitted pose is not orthogonal");
    const auto a=columns[0],b=columns[1],c=columns[2];
    require(std::abs(dot({a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]},c)-1) < 1e-10,
            "Fisheye pose has the wrong handedness");
    return columns;
}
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
struct LensApertureEvidence {
    Table summaries,traces;
    std::vector<std::optional<double>> transition_radii;
    std::vector<std::size_t> border_black_levels;
    std::vector<std::optional<std::array<std::size_t,4>>> rectangle_corners;
    std::vector<std::size_t> rectangle_insets;
    std::vector<std::vector<FisheyeApertureRegion>> rectangle_regions;
    std::vector<double> relative_inner_margin;
    std::vector<bool> device_sources;
    std::optional<DeviceApertureCalibration> device_calibration;
    std::vector<std::optional<BracketApertureWitness>> bracket_witnesses;
    RgbImage ownership;
    std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> rgba{nullptr,stbi_image_free};
};
LensApertureEvidence load_aperture(const fs::path &path,std::size_t frames,int width,int height) {
    LensApertureEvidence out{csv(path/"circles.csv",13),csv(path/"rim-evidence.csv",7),
                             std::vector<std::optional<double>>(frames*360),
                             std::vector<std::size_t>(frames),
                             std::vector<std::optional<std::array<std::size_t,4>>>(frames),
                             std::vector<std::size_t>(frames),
                             read_aperture_regions(path/"rectangular-regions.csv",frames),
                             std::vector<double>(frames),
                             std::vector<bool>(frames),std::nullopt,
                             read_bracket_apertures(path/"bracket-apertures.txt",frames),
                             read_rgb8(path/"source-map.png"),{nullptr,stbi_image_free}};
    int w = 0,h = 0,c = 0;
    out.rgba.reset(stbi_load((path/"aperture-spherical-rgb.png").string().c_str(),&w,&h,&c,4));
    require(out.summaries.size() == frames && out.traces.size() == frames*360 &&
                out.rgba && w == width && h == height && c == 4 &&
                out.ownership.width == std::size_t(width) && out.ownership.height == std::size_t(height),
            "Aperture evidence does not match the frozen sphere or image count");
    if (const auto witness = path/"inner-rim-witness.csv"; fs::exists(witness))
        for (const auto &row : csv(witness,3)) {
            const auto f = index(row[0]), angle = index(row[1]);
            require(f < frames && angle < 360, "Invalid inner-rim witness index");
            auto &radius = out.transition_radii[f*360+angle];
            require(!radius && out.summaries[f][2] == "1" && out.traces[f*360+angle][3] == "1",
                    "Unexpected or repeated inner-rim witness");
            radius = number(row[2]);
        }
    if (const auto black_levels = path/"border-black-level.csv"; fs::exists(black_levels))
        for (const auto &row : csv(black_levels,2)) {
            const auto f = index(row[0]), level = index(row[1]);
            require(f < frames && level > 0 && level <= 8 && !out.border_black_levels[f],
                    "Invalid or repeated aperture black level");
            out.border_black_levels[f] = level;
        }
    if (const auto rectangles = path/"rectangular-apertures.csv"; fs::exists(rectangles))
        for (const auto &row : csv(rectangles,5)) {
            const auto f = index(row[0]);
            require(f < frames && !out.rectangle_corners[f] && out.summaries[f][2] == "0",
                    "A source has competing or repeated aperture shapes");
            out.rectangle_corners[f] = std::array{index(row[1]),index(row[2]),index(row[3]),index(row[4])};
        }
    if (const auto insets=path/"rectangular-insets.csv";fs::exists(insets))
        for (const auto &row:csv(insets,2)) {
            const auto f=index(row[0]),inset=index(row[1]);
            require(f<frames && inset && !out.rectangle_insets[f] && !out.rectangle_corners[f] &&
                        out.summaries[f][1]=="1" && out.summaries[f][2]=="0",
                    "Invalid inset rectangular aperture witness");
            out.rectangle_insets[f]=inset;
        }
    constexpr std::array relative_ledgers{
        std::pair{"relative-rim-profile.csv",8.},
        std::pair{"symmetric-relative-rim.csv",relative_rim_exterior_steps},
        std::pair{"sensor-border-rim.csv",border_fisheye_margin_steps}
    };
    for (const auto &[name,margin]:relative_ledgers)
        if (const auto relative=path/name;fs::exists(relative))
            for (const auto &row:csv(relative,1)) {
                const auto f=index(row[0]);
                require(f<frames && !out.relative_inner_margin[f] && out.summaries[f][2]=="1" &&
                            !out.rectangle_corners[f],"Invalid relative aperture witness");
                out.relative_inner_margin[f]=margin;
            }
    const auto device_sources=path/"device-apertures.csv",device_reference=path/"device-aperture-reference.txt";
    require(fs::exists(device_sources)==fs::exists(device_reference),"Incomplete device aperture witness");
    if (fs::exists(device_sources)) {
        out.device_calibration=replay_device_aperture(device_reference);
        for (const auto &row:csv(device_sources,1)) {
            const auto f=index(row[0]);
            require(f<frames && !out.device_sources[f] && out.summaries[f][2]=="1" &&
                    !out.relative_inner_margin[f] && !out.rectangle_corners[f],
                    "Invalid device aperture source in the frozen record");
            out.device_sources[f]=true;
        }
    }
    for (std::size_t f=0;f<frames;++f) {
        if (out.bracket_witnesses[f])
            require(out.summaries[f][1]=="1" && !out.device_sources[f] && !out.relative_inner_margin[f] &&
                        !out.rectangle_corners[f] && !out.rectangle_insets[f] && out.rectangle_regions[f].empty(),
                    "Exposure aperture has competing source evidence");
        if (!out.rectangle_regions[f].empty())
            require(out.summaries[f][1]=="1" && out.summaries[f][2]=="0" &&
                        !out.rectangle_corners[f] && !out.rectangle_insets[f],
                    "Local aperture regions have competing source evidence");
    }
    return out;
}
std::optional<SensorAperture> verify_optical_rim(const LensApertureEvidence &input,std::size_t frame,
                                                const RgbImage &image,const fs::path &original,bool has_pose) {
    const auto &row = input.summaries.at(frame);
    require(index(row[0]) == frame && index(row[1]) == std::size_t(has_pose) && index(row[2]) <= 1,
            "Aperture ledger changed camera participation");
    const bool accepted = row[2] == "1";
    const auto &rectangle = input.rectangle_corners[frame];
    const auto &regions=input.rectangle_regions[frame];
    const auto &bracket=input.bracket_witnesses[frame];
    const auto inset=bracket ? bracket->inset : input.rectangle_insets[frame];
    const SensorAperture model{{number(row[3]),number(row[4])},number(row[5]),number(row[6]),number(row[7]),
                               input.border_black_levels[frame],double(image.width),double(image.height),
                               rectangle.has_value() || inset>0 || (bracket && !accepted) || !regions.empty(),
                               double(inset),regions};
    require(std::abs(model.step-std::max(1.,std::min(image.width,image.height)/1024.)) < 1e-12,
            "Wrong aperture scan scale");
    if (bracket) {
        const auto candidate=replay_bracket_aperture(original,image,*bracket);
        require(candidate && bool(candidate->circle)==accepted && has_pose && !model.black_level,
                "Exposure aperture does not replay on the acquired JPEG");
        if (candidate->circle)
            require(model.centre.x==candidate->circle->centre.x && model.centre.y==candidate->circle->centre.y &&
                        model.measured==candidate->circle->measured_radius && model.safe==candidate->circle->usable_radius,
                    "Exposure aperture radius changed after verification");
        return model;
    }
    if (input.device_sources[frame]) {
        const auto candidate=device_aperture_for(*input.device_calibration,original,image);
        require(candidate && model.centre.x==candidate->centre.x && model.centre.y==candidate->centre.y &&
                model.safe==candidate->usable_radius && model.measured==candidate->measured_radius &&
                !model.black_level,"Device aperture does not replay on the acquired target JPG");
        return model;
    }
    std::array<std::size_t,4> trained{},checked{};
    std::array<std::array<std::size_t,2>,4> border_total{},border_lit{};
    std::array<bool,72> rectangle_blocks{};
    std::size_t total_training = 0,total_heldout = 0,contradictions = 0;
    double inward = model.measured;
    const auto radii = std::span(input.transition_radii).subspan(frame*360,360);
    const bool inner = std::ranges::any_of(radii,[](auto r){return r.has_value();});
    const auto black = model.black_level;
    const auto max_channel = [&](double x,double y) {
        const auto ix = std::size_t(std::clamp(std::round(x),0.,double(image.width-1)));
        const auto iy = std::size_t(std::clamp(std::round(y),0.,double(image.height-1)));
        const auto k = 3*(iy*image.width+ix);
        return std::max({image.pixels[k],image.pixels[k+1],image.pixels[k+2]});
    };
    const auto dark = [&](double x,double y) { return max_channel(x,y) <= black+8; };
    if (black) {
        require(accepted && inner,"Black-level adjustment lacks a certified inner-rim trace");
        std::vector<std::uint8_t> samples;
        const auto cx = (image.width-1)/2.,cy = (image.height-1)/2.;
        for (std::size_t angle = 0; angle < 360; ++angle) {
            if ((angle/5)%3 == 1)
                continue;
            const double theta = angle*(2*pi)/360;
            const auto u = std::cos(theta),v = std::sin(theta);
            const auto edge = std::min(cx/std::abs(u),cy/std::abs(v));
            if (!(edge >= 8*model.step))
                continue;
            for (int i = 0; i < 3; ++i) {
                const auto t = edge-i*model.step;
                samples.push_back(max_channel(cx+t*u,cy+t*v));
            }
        }
        std::ranges::sort(samples);
        require(!samples.empty() && samples[samples.size()/2] == black,
                "Aperture black level does not match the original training border");
    }
    for (std::size_t angle = 0; angle < 360; ++angle) {
        const auto &r = input.traces[360*frame+angle];
        const bool hold = (angle/5)%3 == 1;
        require(index(r[0]) == frame && index(r[1]) == angle && index(r[2]) == std::size_t(hold),
                "Aperture scan moved a held-out ray");
        const auto state = index(r[3]),x = index(r[4]),y = index(r[5]);
        require(state <= 2 && x < image.width && y < image.height,"Invalid rim scan observation");
        const double theta = 2*pi*angle/360;
        const auto u = std::cos(theta),v = std::sin(theta);
        const auto cx = (image.width-1)/2.,cy = (image.height-1)/2.;
        const auto edge = std::min(cx/std::abs(u),cy/std::abs(v));
        if (rectangle) {
            bool lit = edge >= 8*model.step;
            for (int i = 0; lit && i < 3; ++i) {
                const auto r = edge-i*model.step;
                lit = !dark(cx+r*u,cy+r*v);
            }
            require(lit == (state == 2),"Rectangular aperture conflicts with an original edge sample");
            ++border_total[angle/90][hold];
            border_lit[angle/90][hold] += lit;
            rectangle_blocks[angle/5] |= lit;
        }
        if (state == 0)
            continue;
        require(!dark(x,y),"Aperture scan labelled a dark source sample as illuminated");
        if (inner && state == 1) {
            require(radii[angle].has_value(),"Missing native inner-rim transition");
            const auto t = *radii[angle];
            require(t >= std::min(image.width,image.height)/4. && t+3*model.step <= edge+1e-8,
                    "Inner-rim witness lies outside the acquired scan");
            const auto slot = (edge-t)/model.step;
            require(std::abs(slot-std::round(slot)) < 1e-8 &&
                        std::round(cx+t*u) == x && std::round(cy+t*v) == y,
                    "Inner-rim witness does not point to its original pixel");
            for (int i = -3; i <= 3; ++i) {
                const auto offset = t+i*model.step;
                require(dark(cx+offset*u,cy+offset*v) == (i > 0),
                        "Inner-rim witness lacks the original dark-to-light transition");
            }
        } else {
            for (int i = 0; i < 3; ++i) {
                const auto t = edge-i*model.step;
                require(dark(cx+t*u,cy+t*v) == (state == 1),"Rim scan did not justify the original sensor-edge type");
            }
        }
        if (state == 1) {
            total_training += !hold;
            total_heldout += hold;
        }
        if (!accepted)
            continue;
        const auto d = std::hypot(double(x)-model.centre.x,double(y)-model.centre.y);
        require(std::abs(std::abs(d-model.measured)-number(r[6])) < 1e-9,"Saved aperture residual has changed");
        if (state == 1 && std::abs(d-model.measured) <= 3*model.step) {
            ++(hold ? checked : trained)[angle/90];
            inward = std::min(inward,d);
        }
        contradictions += state == 2 && d > model.measured+3*model.step;
    }
    require(total_training == index(row[8]) && total_heldout == index(row[10]),
            "Aperture census differs from the original boundary observations");
    if (rectangle) {
        require(!black && !inner && image.width > 4*model.step && image.height > 4*model.step &&
                    std::ranges::all_of(rectangle_blocks,[](auto lit){return lit;}),
                "Rectangular aperture lacks independent sensor-edge support");
        for (std::size_t q = 0; q < border_total.size(); ++q)
            for (std::size_t role = 0; role < 2; ++role)
                require(border_lit[q][role] >= .8*border_total[q][role],"Rectangular aperture lost angular support");
        int low = 255,high = 0;
        for (std::size_t j = 0; j < rectangle->size(); ++j) {
            std::size_t lit = 0;
            for (int y = 0; y < 3; ++y)
                for (int x = 0; x < 3; ++x) {
                    const auto a = std::round(x*model.step),b = std::round(y*model.step);
                    const int v = max_channel(j%2 == 0 ? a : image.width-1-a,j < 2 ? b : image.height-1-b);
                    lit += v > 8;
                    low = std::min(low,v);
                    high = std::max(high,v);
                }
            require(lit >= 8 && lit == (*rectangle)[j],"Rectangular aperture lacks its original corner evidence");
        }
        require(high > low,"A flat border cannot confirm a rectangular aperture");
        return model;
    }
    if (inset>0) {
        require(has_pose && !accepted && measure_rectangular_aperture_inset(image)==inset,
                "Inset rectangle does not replay on the acquired original");
        return model;
    }
    if (!regions.empty()) {
        require(has_pose && !accepted && measure_rectangular_aperture_regions(image)==regions,
                "Local aperture regions do not replay on the acquired original");
        return model;
    }
    if (!accepted)
        return {};
    if (const auto margin=input.relative_inner_margin[frame];margin>0) {

        const CircularFisheyeAperture disk{model.centre,model.measured,model.safe};
        const bool sensor_border=margin==border_fisheye_margin_steps;
        double safe=inward-margin*model.step;
        if (sensor_border) {
            const auto x=std::min(model.centre.x,model.width-1-model.centre.x);
            const auto y=std::min(model.centre.y,model.height-1-model.centre.y);
            safe=std::min(safe,std::min(x,y)-2*model.step);
        }
        const auto evidence_valid=sensor_border ? supports_sensor_border_fisheye_disk(image,disk,model.step)
                                                : supports_relative_fisheye_disk(image,disk,model.step);
        require(!black && !inner && std::abs(model.safe-safe)<1e-9 && evidence_valid,
                "Relative aperture disk does not remeasure on the original");
        auto supported=model;
        supported.measured=supported.safe;
        return supported;
    }
    const auto sufficient = [](const auto &v) { return std::ranges::all_of(v,[](auto x){return x >= 2;}); };
    require(sufficient(trained) && sufficient(checked) && !contradictions &&
                std::accumulate(trained.begin(),trained.end(),std::size_t(0)) == index(row[9]) &&
                std::accumulate(checked.begin(),checked.end(),std::size_t(0)) == index(row[11]) &&
                index(row[9]) >= .8*total_training && index(row[11]) >= .8*total_heldout &&
                std::abs(model.safe-(inward-2*model.step)) < 1e-9 && model.safe > 0,
            "Aperture circle is not supported by the fixed rim verification");
    return model;
}
bool within_aperture_regions(const SensorAperture &a,Point2d p,double margin=0) {
    return a.regions.empty() || std::ranges::any_of(a.regions,[&](const auto &r) {
        return p.x-margin>=r.first_x && p.y-margin>=r.first_y && p.x+margin<=r.last_x && p.y+margin<=r.last_y;
    });
}
bool optical_taps(const SensorAperture &a,Point2d p) {
    if (a.rectangle)
        return p.x>=a.inset && p.y>=a.inset && p.x<=a.width-1-a.inset && p.y<=a.height-1-a.inset &&
            within_aperture_regions(a,p);
    for (const auto x : {std::floor(p.x),std::ceil(p.x)})
        for (const auto y : {std::floor(p.y),std::ceil(p.y)}) {
            const auto dx = x-a.centre.x,dy = y-a.centre.y;
            if (dx*dx+dy*dy > a.safe*a.safe)
                return false;
        }
    return true;
}
bool exposed_rim_sample(const RgbImage &image,const SensorAperture &a,Point2d p) {
    if (a.rectangle)
        return false;
    auto measured = a;
    measured.safe = a.measured;
    if (!optical_taps(measured,p))
        return false;
    const auto dx = p.x-a.centre.x,dy = p.y-a.centre.y,r = std::hypot(dx,dy);
    if (!(r > 0))
        return false;
    const auto amount = std::min(r,std::max(0.,r-a.safe+std::numbers::sqrt2));
    const auto steps = std::size_t(std::ceil(amount));
    for (std::size_t i = 0; i <= steps; ++i) {
        const auto k = 1-std::min(amount,double(i))/r;
        const auto x = a.centre.x+k*dx,y = a.centre.y+k*dy;
        if (x < 0 || y < 0 || x > image.width-1 || y > image.height-1)
            return false;
        for (const auto sx : {std::size_t(std::floor(x)),std::size_t(std::ceil(x))})
            for (const auto sy : {std::size_t(std::floor(y)),std::size_t(std::ceil(y))})
                for (std::size_t c = 0; c < 3; ++c)
                    if (image.pixels[3*(sy*image.width+sx)+c] <= a.black_level+8)
                        return false;
    }
    return true;
}
bool optical_cell(const SensorAperture &a,Point2d p,Grid g,const Lens &lens,Vector ray,double angle_extent) {
    const auto theta = std::atan2(std::hypot(ray[0],ray[1]),ray[2])+angle_extent;
    if (theta >= pi-1e-6 || (lens.profile && theta>lens.profile->angle_limit) ||
        (lens.rectilinear() && theta>=pi/2))
        return false;
    double upper_focal = (lens.profile ? replay_radial_upper(*lens.profile) : lens.focal)*
        std::min(g.work_w,g.work_h)*std::max(g.width/g.work_w,g.height/g.work_h);
    if (lens.rectilinear())
        upper_focal/=std::pow(std::cos(theta),2);
    const auto margin = angle_extent/std::sin(theta)*upper_focal*
                        (lens.profile ? 1. : (1+3*std::abs(lens.bend)+5*std::abs(lens.outer_bend)))*theta+1e-6;
    return p.x-margin>a.inset && p.y-margin>a.inset &&
           p.x+margin<g.width-1-a.inset && p.y+margin<g.height-1-a.inset &&
           (a.rectangle ? within_aperture_regions(a,p,margin)
                        : std::hypot(p.x-a.centre.x,p.y-a.centre.y)+margin+std::numbers::sqrt2 < a.safe);
}
Grid grid(const std::vector<std::string> &s) {
    return {number(s[1]),number(s[2]),number(s[3]),number(s[4]),index(s[0])};
}
std::optional<SensorAperture> recorded_aperture(const LensApertureEvidence &evidence,std::size_t frame,Grid g) {
    const auto &c = evidence.summaries.at(frame);
    const auto &bracket=evidence.bracket_witnesses.at(frame);
    const auto inset=bracket ? bracket->inset : evidence.rectangle_insets.at(frame);
    const auto &regions=evidence.rectangle_regions.at(frame);
    const bool rectangle=evidence.rectangle_corners.at(frame).has_value() || inset>0 ||
        (bracket && c[2]!="1") || !regions.empty();
    if (!rectangle && c[2] != "1")
        return {};
    return SensorAperture{{number(c[3]),number(c[4])},number(c[5]),number(c[6]),number(c[7]),
                          evidence.border_black_levels.at(frame),g.width,g.height,rectangle,double(inset),regions};
}
std::optional<Point2d> project_ray(Vector r,const Grid &g,const Lens &lens) {
    const auto radial = std::hypot(r[0],r[1]);
    if (r[2] <= 0 && (radial == 0 || lens.rectilinear()))
        return {};
    const auto theta = std::atan2(radial,r[2]);
    const auto side = std::min(g.work_w,g.work_h);
    if (lens.profile && theta>lens.profile->angle_limit)
        return {};
    const auto base = lens.equisolid() ? 2*std::sin(theta/2) : theta;
    const auto fraction = base/lens.bound();
    const auto f_work = lens.focal*side;
    const auto u2 = fraction*fraction;
    const double value=lens.profile ? side*replay_profile_radius(*lens.profile,theta/lens.profile->angle_limit)
                                   : f_work*base*(1+lens.bend*u2+lens.outer_bend*u2*u2);
    const auto scale = lens.rectilinear() ? f_work/r[2] : radial > 0 ? value/radial : 0;
    const auto shift=lens.centre(g.view);
    const Point2d p{g.width*(.5+(r[0]*scale+shift.x*side)/g.work_w)-.5,
                    g.height*(.5+(r[1]*scale+shift.y*side)/g.work_h)-.5};
    return p.x >= -.5 && p.y >= -.5 && p.x < g.width-.5 && p.y < g.height-.5 ? std::optional(p) : std::nullopt;
}
std::optional<Vector> unproject(Point2d p,const Grid &g,const Lens &lens) {
    const auto shift=lens.centre(g.view);
    const auto side = std::min(g.work_w,g.work_h);
    if (lens.rectilinear()) {
        const auto x=(((p.x+.5)/g.width-.5)*g.work_w-shift.x*side)/side;
        const auto y=(((p.y+.5)/g.height-.5)*g.work_h-shift.y*side)/side;
        const auto norm=std::hypot(x,y,lens.focal);
        return Vector{x/norm,y/norm,lens.focal/norm};
    }
    if (lens.profile) {
        const auto &profile=*lens.profile;
        const double x=((p.x+.5)/g.width-.5)*g.work_w/side-shift.x;
        const double y=((p.y+.5)/g.height-.5)*g.work_h/side-shift.y;
        const auto r=std::hypot(x,y),end=replay_profile_radius(profile,1);
        if (r==0)
            return Vector{0,0,1};
        if (r>end)
            return {};
        // Bracketed Newton iteration, independent of the renderer's bisection.
        double lo=0,hi=1,u=r/end;
        for (int i=0;i<64;++i) {
            const auto difference=replay_profile_radius(profile,u)-r;
            if (std::abs(difference)<1e-14)
                break;
            if (difference>0)
                hi=u;
            else
                lo=u;
            const auto &a=profile.coefficients;
            const auto derivative=a[0]+2*a[1]*u+3*a[2]*u*u+4*a[3]*u*u*u;
            const auto next=u-difference/derivative;
            u=next>lo && next<hi ? next : (lo+hi)*.5;
        }
        require(std::abs(replay_profile_radius(profile,u)-r)<1e-12,"Profile radius did not replay");
        const auto theta=u*profile.angle_limit;
        return Vector{x*std::sin(theta)/r,y*std::sin(theta)/r,std::cos(theta)};
    }
    const auto f = lens.focal*side*lens.bound();
    const auto x = (((p.x+.5)/g.width-.5)*g.work_w-shift.x*side)/f;
    const auto y = (((p.y+.5)/g.height-.5)*g.work_h-shift.y*side)/f;
    const auto r = std::hypot(x,y);
    if (r == 0)
        return Vector{0,0,1};
    if (r >= 1+lens.bend+lens.outer_bend)
        return {};
    // Newton inverse, independent of the production bisection.
    auto radius = std::clamp(r,0.,1.);
    const auto radial_model = [&](double u) {
        const auto t = u*u;
        return u*(1+lens.bend*t+lens.outer_bend*t*t);
    };
    for (int i = 0; i < 20; ++i) {
        const auto t = radius*radius;
        radius = std::clamp(radius-(radial_model(radius)-r)/(1+3*lens.bend*t+5*lens.outer_bend*t*t),0.,1.);
    }
    require(std::abs(radial_model(radius)-r) < 1e-12,"Original radial oracle failed to converge");
    const auto theta = lens.equisolid() ? 2*std::asin(radius) : pi*radius;
    return Vector{x*std::sin(theta)/r,y*std::sin(theta)/r,std::cos(theta)};
}
void verify_radial_profile_replay() {
    const Grid g{1200,1000,600,500};
    Lens lens{FisheyeProjection::equidistant,.2,0};
    lens.shift={.002,-.003};
    lens.profile=read_radial_profile(R"({"radial_profile":[1.8,0.31,-0.04,0.05,-0.08]})");
    require(lens.profile.has_value(),"Missing replay fixture profile");
    auto work=*lens.profile;
    for (auto &v:work.coefficients)
        v*=g.work_h;
    const FisheyeSensor render({600,500},work,{lens.shift.x*g.work_h,lens.shift.y*g.work_h});
    for (double theta:{0.,.23,.85,1.49,1.795}) {
        const Vector u{.8*std::sin(theta),-.6*std::sin(theta),std::cos(theta)};
        const auto reference=render.coordinate({u[0],u[1],u[2]});
        const auto projected=project_ray(u,g,lens);
        require(reference && projected && std::hypot(projected->x-(2*reference->x+.5),
                                                     projected->y-(2*reference->y+.5))<1e-10,
                "Profile replay did not follow the native projection");
        const auto back=unproject(*projected,g,lens);
        require(back && std::hypot((*back)[0]-u[0],(*back)[1]-u[1],(*back)[2]-u[2])<1e-12,
                "Profile replay could not invert a diagnostic ray");
    }
    const Vector edge{std::sin(1.795),0,std::cos(1.795)};
    const auto center=project_ray(edge,g,lens);
    const SensorAperture aperture{{},0,0,0,0,g.width,g.height,true};
    require(center && optical_cell(aperture,*center,g,lens,edge,.001) &&
                !optical_cell(aperture,*center,g,lens,edge,.01),
            "A partially outside profile cell was certified by its center");
    require(!project_ray({std::sin(1.81),0,std::cos(1.81)},g,lens),
            "Independent replay extrapolated past certified angle");

    const Lens pinhole{FisheyeProjection::rectilinear,2.,0.};
    const auto p=project_ray({.2,.1,1.},g,pinhole);
    require(p && std::hypot(p->x-999.5,p->y-699.5)<1e-10 &&
                !project_ray({.2,.1,-1.},g,pinhole),
            "Independent pinhole replay accepts only front-facing projective coordinates");
    const auto front=unproject(*p,g,pinhole);
    require(front && std::abs((*front)[0]/(*front)[2]-.2)<1e-12 &&
                std::abs((*front)[1]/(*front)[2]-.1)<1e-12 &&
                optical_cell(aperture,*p,g,pinhole,*front,.02) &&
                !optical_cell(aperture,*p,g,pinhole,*front,.15),
            "Independent pinhole replay did not bound an acquired cell");
}
Vector local(const Axes &axes,Vector ray) {
    return {dot(axes[0],ray),dot(axes[1],ray),dot(axes[2],ray)};
}
Vector world(const Axes &axes,Vector ray) {
    Vector v{};
    for (std::size_t i = 0; i < v.size(); ++i)
        for (std::size_t j = 0; j < v.size(); ++j)
            v[i] += axes[j][i]*ray[j];
    return v;
}
std::optional<Point2d> transfer(Point2d p,const Axes &a,const Axes &b,Grid from,Grid to,const Lens &lens) {
    const auto v = unproject(p,from,lens);
    if (!v)
        return {};
    return project_ray(local(b,world(a,*v)),to,lens);
}
std::vector<CalibratedRayCamera> native_ray_cameras(const Table &sources,const std::map<std::size_t,Axes> &poses,
                                                    const Lens &lens,const LensApertureEvidence &aperture) {
    std::vector<CalibratedRayCamera> cameras(sources.size());
    for (const auto &[f,pose] : poses) {
        const auto g = grid(sources.at(f));
        const auto sensor = recorded_aperture(aperture,f,g);
        if (!sensor)
            continue;
        cameras[f] = {
            [=](Point2d p) -> std::optional<Direction3d> {
                if (p.x < 0 || p.y < 0 || p.x > g.width-1 || p.y > g.height-1 || !optical_taps(*sensor,p))
                    return {};
                const auto ray = unproject(p,g,lens);
                if (!ray)
                    return {};
                const auto direction = world(pose,*ray);
                return Direction3d{direction[0],direction[1],direction[2]};
            },
            [=](Direction3d direction) -> std::optional<Point2d> {
                const auto p = project_ray(local(pose,{direction.x,direction.y,direction.z}),g,lens);
                return p && p->x >= 0 && p->y >= 0 && p->x <= g.width-1 && p->y <= g.height-1 &&
                    optical_taps(*sensor,*p) ? p : std::nullopt;
            }
        };
    }
    return cameras;
}
struct NativeTrackAnchor {
    std::size_t claim;
    SeriesFitMatch match;
    bool held_out;
};
std::vector<NativeTrackAnchor> read_native_track_anchors(const fs::path &anchor_path,const Table &claims,
                                                          std::span<const CalibratedRayCamera> cameras) {
    std::vector<NativeTrackAnchor> anchors;
    std::set<std::size_t> seen;
    for (const auto &r : csv(anchor_path,12,4'000'000)) {
        const auto id = index(r[0]),a = index(r[1]),b = index(r[2]);
        const auto &claim = claims.at(id);
        require(seen.insert(id).second && index(claim[0]) == id && index(claim[1]) == a && index(claim[2]) == b &&
                    r[3] == claim[7] && index(r[10]) <= 1 && a < b && b < cameras.size(),
                "Native baseline anchor changed its pair or split");
        if (r[10] != "1" || !cameras[a].direction || !cameras[b].direction)
            continue;
        const PointPair p{{number(r[4]),number(r[5])},{number(r[8]),number(r[9])}};
        if (cameras[a].direction(p.left) && cameras[b].direction(p.right))
            anchors.push_back({id,{a,b,p,1},r[3]=="1"});
    }
    return anchors;
}
void review_native_baselines(const fs::path &anchor_path,const fs::path &out,const Table &sources,const Table &claims,
                             const std::map<std::size_t,Axes> &poses,const Lens &lens,
                             const LensApertureEvidence &aperture) {
    require(!fs::exists(out),"Baseline audit output must be new");
    const auto cameras = native_ray_cameras(sources,poses,lens,aperture);
    struct BaselinePair {
        std::vector<TranslationPairObservation> fitting;
        std::vector<std::pair<std::size_t,PointPair>> held_out;
        RotationTranslationFit model;
    };
    std::map<std::pair<std::size_t,std::size_t>,BaselinePair> pairs;
    for (const auto &anchor : read_native_track_anchors(anchor_path,claims,cameras)) {
        const auto &m = anchor.match;
        auto &pair = pairs[{m.source,m.target}];
        if (anchor.held_out)
            pair.held_out.emplace_back(anchor.claim,m.points);
        else
            pair.fitting.push_back({m.points,m.weight});
    }

    // Fixed original crops have radius 64. Check both photographs, even
    // when two different working-resolution descriptors chose the pixels.
    constexpr double crop_separation = 129;
    constexpr double limit = 2;
    const auto overlap = [](PointPair a,PointPair b) {
        const auto close = [](Point2d u,Point2d v) {
            return std::max(std::abs(u.x-v.x),std::abs(u.y-v.y)) <= crop_separation;
        };
        return close(a.left,b.left) || close(a.right,b.right);
    };
    const auto vector = [](Direction3d d) {return Vector{d.x,d.y,d.z};};
    fs::create_directories(out);
    std::ofstream summary(out/"native-baseline-pairs.csv"),rows(out/"native-baseline-checks.csv"),
        cycles(out/"native-baseline-triangles.csv");
    summary << std::setprecision(17)
            << "first,second,training,excluded_training,heldout,status,tx,ty,tz,training_positive,training_opposite,"
               "spatial_first,spatial_second,spatial_angle_deg,rotation_pass,positive_depth,translation_pass,gained,lost\n";
    rows << std::setprecision(17)
         << "first,second,claim,rotation_correction_px,translation_correction_px,left_depth,right_depth,status\n";
    cycles << std::setprecision(17) << "first,middle,last,normal_residual,left_scale,right_scale\n";
    for (auto &[edge,pair] : pairs) {
        const auto [a,b] = edge;
        const auto &left = cameras[a],&right = cameras[b];
        const auto before = pair.fitting.size();
        std::erase_if(pair.fitting,[&](const auto &f) {
            return std::ranges::any_of(pair.held_out,[&](const auto &h) {return overlap(f.points,h.second);});
        });
        pair.model = fit_rotation_translation(left,right,pair.fitting);
        std::array<std::vector<TranslationPairObservation>,2> blocks,disjoint;
        const auto g = grid(sources[a]);
        for (const auto &f : pair.fitting) {
            const auto x = std::size_t(4*f.points.left.x/g.width),y = std::size_t(4*f.points.left.y/g.height);
            blocks[(x+y)%2].push_back(f);
        }
        for (std::size_t k = 0; k < 2; ++k)
            for (const auto &f : blocks[k])
                if (std::ranges::none_of(blocks[1-k],[&](const auto &other) {return overlap(other.points,f.points);}))
                    disjoint[k].push_back(f);
        const auto first = fit_rotation_translation(left,right,disjoint[0]);
        const auto second = fit_rotation_translation(left,right,disjoint[1]);
        const auto angle = first.available && second.available
            ? std::acos(std::clamp(dot(vector(first.baseline),vector(second.baseline)),-1.,1.))*180/pi : -1.;
        std::size_t rotation_pass = 0,positive = 0,translation_pass = 0,gained = 0,lost = 0;
        for (const auto &[id,p] : pair.held_out) {
            const auto m = measure_rotation_translation(left,right,pair.model,p);
            const bool rigid = m.rotation_correction_px >= 0 && m.rotation_correction_px <= limit;
            const bool translated = m.translation_correction_px >= 0 && m.translation_correction_px <= limit;
            rotation_pass += rigid;
            positive += m.translation_correction_px >= 0;
            translation_pass += translated;
            gained += translated && !rigid;
            lost += rigid && !translated;
            rows << a << ',' << b << ',' << id << ',' << m.rotation_correction_px << ',' << m.translation_correction_px
                 << ',' << m.left_depth_in_baselines << ',' << m.right_depth_in_baselines << ',' << m.status << '\n';
        }
        const auto &m = pair.model;
        summary << a << ',' << b << ',' << m.fitting_rows << ',' << before-m.fitting_rows << ',' << pair.held_out.size()
                << ',' << m.status << ',' << m.baseline.x << ',' << m.baseline.y << ',' << m.baseline.z << ','
                << m.positive_depth_inliers << ',' << m.opposite_depth_inliers << ',' << disjoint[0].size()
                << ',' << disjoint[1].size() << ',' << angle << ',' << rotation_pass << ',' << positive << ','
                << translation_pass << ',' << gained << ',' << lost << '\n';
    }
    for (const auto &[edge,first] : pairs) {
        if (!first.model.available)
            continue;
        const auto [a,b] = edge;
        for (auto c = b+1; c < sources.size(); ++c) {
            const auto middle = pairs.find({b,c}),last = pairs.find({a,c});
            if (middle == pairs.end() || last == pairs.end() || !middle->second.model.available || !last->second.model.available)
                continue;
            const auto left = vector(first.model.baseline),right = vector(middle->second.model.baseline),
                       diagonal = vector(last->second.model.baseline);
            const auto uv = dot(left,right),determinant = 1-uv*uv;
            if (determinant <= 1e-12)
                continue;
            const auto x = (dot(left,diagonal)-uv*dot(right,diagonal))/determinant;
            const auto y = (dot(right,diagonal)-uv*dot(left,diagonal))/determinant;
            const auto residual = std::hypot(diagonal[0]-x*left[0]-y*right[0],
                                             diagonal[1]-x*left[1]-y*right[1],
                                             diagonal[2]-x*left[2]-y*right[2]);
            cycles << a << ',' << b << ',' << c << ',' << residual << ',' << x << ',' << y << '\n';
        }
    }
    finish(summary);
    finish(rows);
    finish(cycles);
}
void close_native_tracks(const fs::path &out,const Table &sources,std::span<char *> paths,
                         std::span<const CalibratedRayCamera> cameras,std::vector<NativeTrackAnchor> &anchors) {
    using namespace panorama::detail::native_fisheye;
    std::vector<SeriesFrame> frames;
    std::vector<SeriesFitMatch> matches;
    std::vector<std::array<std::vector<Point2d>,2>> reserved(sources.size());
    for (const auto &s : sources)
        frames.push_back({index(s[1]),index(s[2])});
    for (const auto &anchor : anchors) {
        const auto &m = anchor.match;
        matches.push_back(m);
        reserved[m.source][anchor.held_out].push_back(m.points.left);
        reserved[m.target][anchor.held_out].push_back(m.points.right);
    }
    const auto groups = assemble_scene_tracks(frames,matches);
    require(groups.completed,"Native track closure exceeded its work budget");
    std::vector<std::uint8_t> roles(groups.tracks.size());
    std::vector<std::optional<SeriesFitMatch>> seed(groups.tracks.size());
    for (std::size_t i = 0; i < anchors.size(); ++i) {
        const auto track = groups.match_tracks[i];
        roles[track] |= anchors[i].held_out ? 2 : 1;
        const auto &obs = groups.tracks[track].observations;
        if (obs.size() != 2)
            continue;
        const auto distance = [&](const SeriesFitMatch &m) {
            return std::hypot(m.points.left.x-obs[0].pixel.x,m.points.left.y-obs[0].pixel.y)+
                   std::hypot(m.points.right.x-obs[1].pixel.x,m.points.right.y-obs[1].pixel.y);
        };
        // Start from one measured edge rather than combining two medoids
        // that might have come from different raw matches.
        const auto &m = anchors[i].match;
        if (!seed[track] || distance(m)<distance(*seed[track]))
            seed[track] = m;
    }
    const auto endpoints = [&](std::size_t track) {
        const auto &m = seed[track].value();
        return std::array<SceneTrackObservation,2>{{{m.source,m.points.left},{m.target,m.points.right}}};
    };
    const auto isolated = [&](std::size_t frame,Point2d p,bool held_out) {
        return std::ranges::none_of(reserved[frame][!held_out],[&](Point2d q) {
            return std::max(std::abs(p.x-q.x),std::abs(p.y-q.y)) <= disjoint_crop_centres;
        });
    };
    const auto project = [&](std::size_t from,std::size_t to,Point2d p) -> std::optional<Point2d> {
        const auto d = cameras[from].direction(p);
        return d ? cameras[to].coordinate(*d) : std::nullopt;
    };
    struct Attempt {
        std::size_t track,third;
        bool held_out;
        std::array<NativeTrial,2> trial;
        std::array<Vector,2> source_rgb{},target_rgb{};
    };
    std::vector<Attempt> attempts;
    using Request = std::pair<std::size_t,std::size_t>;
    std::map<std::pair<std::size_t,std::size_t>,std::vector<Request>> batches;
    for (std::size_t i = 0; i < groups.tracks.size(); ++i) {
        const auto &track = groups.tracks[i];
        if (track.status != SceneTrackStatus::usable || track.observations.size() != 2 || roles[i]==3)
            continue;
        const auto [a,b] = endpoints(i);
        const bool held_out = roles[i]==2;
        if (!isolated(a.frame,a.pixel,held_out) || !isolated(b.frame,b.pixel,held_out))
            continue;
        for (std::size_t c = 0; c < cameras.size(); ++c) {
            if (c==a.frame || c==b.frame || !cameras[c].coordinate)
                continue;
            const auto x = project(a.frame,c,a.pixel),y = project(b.frame,c,b.pixel);
            if (!x || !y || !isolated(c,*x,held_out) || !isolated(c,*y,held_out))
                continue;
            const auto id = attempts.size();
            attempts.push_back({i,c,held_out,{}});
            batches[{a.frame,c}].emplace_back(id,0);
            batches[{b.frame,c}].emplace_back(id,1);
        }
    }
    const auto read = [&](std::size_t f) {
        const auto image = read_rgb8(paths[f],maximum_resampling_source_pixels);
        require(image.width == frames[f].width && image.height == frames[f].height &&
                    rgb8_fingerprint(image,maximum_resampling_source_pixels) == std::stoull(sources[f][5]),
                "Original JPEG differs during native track closure");
        return image;
    };
    auto cached = cameras.size();
    RgbImage source;
    const auto table = linear_table();
    const auto config = patch_config();
    for (const auto &[key,requests] : batches) {
        const auto [a,b] = key;
        if (cached!=a) {
            source = read(a);
            cached = a;
        }
        const auto target = read(b);
        const NativeCoordinateMap forward = [&](Point2d p) {return project(a,b,p);};
        const NativeCoordinateMap backward = [&](Point2d p) {return project(b,a,p);};
        for (const auto &[id,side] : requests) {
            auto &row = attempts[id];
            const auto o = endpoints(row.track)[side];
            row.trial[side] = audit_patch(source,target,o.pixel,forward,backward,table,config);
            const auto q = row.trial[side].matched;
            if (q && cameras[b].direction(*q) && isolated(b,*q,row.held_out)) {
                row.source_rgb[side] = native_rgb(source,o.pixel,table);
                row.target_rgb[side] = native_rgb(target,*q,table);
            } else
                row.trial[side].matched.reset();
        }
    }
    std::ofstream report(out/"native-track-closure.csv");
    report << std::setprecision(17) << "track,first,second,third,heldout,first_status,second_status,"
                                      "agreement_px,status,first_x,first_y,second_x,second_y,third_x,third_y,rgb_gap,"
                                      "third_from_first_x,third_from_first_y,third_from_second_x,third_from_second_y\n";
    for (const auto &row : attempts) {
        const auto obs = endpoints(row.track);
        const auto &a = row.trial[0],&b = row.trial[1];
        double agreement = -1,difference = -1;
        Point2d chosen{-1,-1};
        auto status = "two_acquired_matches_required";
        if (a.matched && b.matched) {
            agreement = std::hypot(a.matched->x-b.matched->x,a.matched->y-b.matched->y);
            status = "triangle_does_not_close";
            if (agreement <= config.maximum_median_drift) {
                const auto side = a.descriptor_distance <= b.descriptor_distance ? 0 : 1;
                const auto q = *row.trial[side].matched;
                difference = 0;
                for (const auto &rgb : row.source_rgb)
                    for (std::size_t c = 0; c < rgb.size(); ++c)
                        difference = std::max(difference,std::abs(rgb[c]-row.target_rgb[side][c]));
                status = "original_rgb_disagreement";
                if (difference <= NativeBlendConfig{}.maximum_colour_difference) {
                    status = "closed_original_rgb";
                    chosen = q;
                    for (const auto &o : obs) {
                        const auto m = o.frame < row.third ? SeriesFitMatch{o.frame,row.third,{o.pixel,q},1}
                                                           : SeriesFitMatch{row.third,o.frame,{q,o.pixel},1};
                        anchors.push_back({0,m,row.held_out});
                    }
                }
            }
        }
        const auto pa = a.matched.value_or(Point2d{-1,-1}),pb = b.matched.value_or(Point2d{-1,-1});
        report << row.track << ',' << obs[0].frame << ',' << obs[1].frame << ',' << row.third << ','
               << row.held_out << ',' << a.status << ',' << b.status << ',' << agreement << ',' << status << ','
               << obs[0].pixel.x << ',' << obs[0].pixel.y << ',' << obs[1].pixel.x << ',' << obs[1].pixel.y << ','
               << chosen.x << ',' << chosen.y << ',' << difference << ',' << pa.x << ',' << pa.y
               << ',' << pb.x << ',' << pb.y << '\n';
    }
    finish(report);
}
using LocalTrackLandmarks = std::map<std::pair<std::size_t,std::size_t>,std::vector<PointPair>>;
using NativeOverlapMeshes = std::map<LocalTrackLandmarks::key_type,CalibratedTrackMesh>;
template<class Read>
void measure_local_mesh_anchors(const fs::path &out,std::span<const CalibratedRayCamera> cameras,
                                std::span<const SeriesFrame> sizes,std::span<const std::size_t> frames,
                                std::span<const std::vector<Point2d>> reserved,const Read &read,
                                LocalTrackLandmarks &landmarks) {
    using namespace panorama::detail::native_fisheye;
    constexpr auto radius = std::size_t(disjoint_crop_centres);
    struct ProtectedGrid {
        std::size_t columns,rows;
        std::vector<std::vector<Point2d>> cells;
    };
    std::vector<ProtectedGrid> protected_windows;
    for (std::size_t f=0;f<cameras.size();++f) {
        const auto columns = sizes[f].width/radius+1,rows = sizes[f].height/radius+1;
        auto &g = protected_windows.emplace_back(ProtectedGrid{columns,rows,std::vector<std::vector<Point2d>>(columns*rows)});
        for (const auto p : reserved[f])
            g.cells[std::size_t(p.y)/radius*g.columns+std::size_t(p.x)/radius].push_back(p);
    }
    const auto protected_at = [&](std::size_t frame,Point2d p) {
        const auto &g = protected_windows[frame];
        const auto x = std::size_t(p.x)/radius,y = std::size_t(p.y)/radius;
        for (auto j=y ? y-1 : 0; j<std::min(y+2,g.rows); ++j)
            for (auto i=x ? x-1 : 0; i<std::min(x+2,g.columns); ++i)
                for (const auto other : g.cells[j*g.columns+i])
                    if (std::max(std::abs(p.x-other.x),std::abs(p.y-other.y))<=disjoint_crop_centres)
                        return true;
        return false;
    };
    const auto config = patch_config();
    auto search = config;
    search.query_placement = NativeQueryPlacement::source_harris_positive;
    const auto table = linear_table();
    const auto transfer = [&](std::size_t a,std::size_t b,Point2d p) -> std::optional<Point2d> {
        const auto d = cameras[a].direction(p);
        return d ? cameras[b].coordinate(*d) : std::nullopt;
    };
    std::ofstream attempts(out/"native-local-rgb-anchors.csv");
    attempts << std::setprecision(17) << "source,target,x,y,seed_x,seed_y,matched_x,matched_y,rotation_drift,"
                                        "measured_colour_gap,status,used\n";
    for (std::size_t a=0;a<cameras.size();++a) {
        const auto &source = read(a,0);
        std::vector<std::function<bool(Point2d)>> masks(cameras.size());
        for (std::size_t b=0;b<cameras.size();++b)
            if (b!=a)
                masks[b] = [&,b](Point2d p) {
                    if (protected_at(a,p))
                        return false;
                    const auto q = transfer(a,b,p);
                    return q && !protected_at(b,*q);
                };
        const auto candidates = panorama::detail::native_overlap_harris_queries(source,search,masks);
        for (std::size_t b=0;b<candidates.size();++b) {
            if (std::ranges::none_of(candidates[b],[](const auto &p) {return p.has_value();}))
                continue;
            const auto &target = read(b,1);
            const NativeCoordinateMap forward = [&](Point2d p) {return transfer(a,b,p);};
            const NativeCoordinateMap backward = [&](Point2d p) {return transfer(b,a,p);};
            auto &pairs = landmarks[{std::min(a,b),std::max(a,b)}];
            for (const auto &p : candidates[b]) {
                if (!p)
                    continue;
                const auto q = forward(*p).value();
                const auto trial = audit_patch(source,target,*p,forward,backward,table,config);
                auto status = trial.status;
                double gap = -1;
                bool used = false;
                if (trial.matched) {
                    const auto m = *trial.matched;
                    if (!cameras[b].direction(m) || protected_at(b,m))
                        status = "measured_endpoint_unavailable_or_reserved";
                    else {
                        const auto u = native_rgb(source,*p,table),v = native_rgb(target,m,table);
                        gap = 0;
                        for (std::size_t ch=0;ch<u.size();++ch)
                            gap = std::max(gap,std::abs(u[ch]-v[ch]));
                        const auto pair = a<b ? PointPair{*p,m} : PointPair{m,*p};
                        const auto near = [](Point2d x,Point2d y) {return std::hypot(x.x-y.x,x.y-y.y)<=3;};
                        if (gap>NativeBlendConfig{}.maximum_colour_difference)
                            status = "measured_colour_disagreement";
                        else if (std::ranges::any_of(pairs,[&](const auto &old) {
                                     return near(old.left,pair.left) || near(old.right,pair.right);
                                 }))
                            status = "existing_endpoint";
                        else {
                            pairs.push_back(pair);
                            status = "acquired_bidirectional_anchor";
                            used = true;
                        }
                    }
                }
                const auto m = trial.matched.value_or(Point2d{-1,-1});
                attempts << frames[a] << ',' << frames[b] << ',' << p->x << ',' << p->y << ',' << q.x << ',' << q.y
                         << ',' << m.x << ',' << m.y << ',' << trial.drift << ',' << gap << ',' << status << ',' << used << '\n';
            }
        }
    }
    finish(attempts);
}
NativeOverlapMeshes audit_local_track_mesh(const fs::path &out,const Table &sources,std::span<char *> originals,
                             std::span<const CalibratedRayCamera> cameras,std::span<const SeriesFrame> sizes,
                             std::span<const std::size_t> frames,std::span<const SceneTrack> tracks,
                             std::span<const std::size_t> testing_pairs,std::span<const std::size_t> testing,
                             const std::array<std::vector<SceneTrack>,3> &fitting,
                             std::span<const std::vector<Point2d>> reserved,bool measure_anchors) {
    using namespace panorama::detail::native_fisheye;
    constexpr std::array names{"closed","multiview","all","rgb"};
    const auto config = patch_config();
    const auto table = linear_table();
    std::ofstream summary(out/"native-local-track-results.csv"),checks(out/"native-local-track-checks.csv");
    summary << "model,cohort,train_tracks,facets,heldout_views,rotation_pass,local_seen,local_pass,"
               "two_agree,rgb_supported,guarded_pass,gained,lost\n";
    checks << std::setprecision(17)
           << "model,cohort,track,frame,x,y,votes,spread,rotation_px,local_px,rgb_supported,guarded_px,"
              "source,source_x,source_y,rotation_x,rotation_y,local_x,local_y\n";
    std::array<std::size_t,2> cached{cameras.size(),cameras.size()};
    NativeOverlapMeshes result;
    std::array<RgbImage,2> images;
    const auto read = [&](std::size_t image,std::size_t slot) -> const RgbImage & {
        if (cached[slot] != image) {
            const auto f = frames[image];
            images[slot] = read_rgb8(originals[f],maximum_resampling_source_pixels);
            const auto &raw = images[slot];
            require(raw.width==sizes[image].width && raw.height==sizes[image].height &&
                        rgb8_fingerprint(raw,maximum_resampling_source_pixels)==std::stoull(sources[f][5]),
                    "Original JPEG changed while auditing local geometry");
            cached[slot] = image;
        }
        return images[slot];
    };
    for (std::size_t arm=0;arm<fitting.size()+std::size_t(measure_anchors);++arm) {
        LocalTrackLandmarks landmarks;
        const auto &base = fitting[std::min(arm,fitting.size()-1)];
        for (const auto &track : base) {
            const auto &v = track.observations;
            for (std::size_t i=0;i<v.size();++i)
                for (std::size_t j=i+1;j<v.size();++j)
                    landmarks[{v[i].frame,v[j].frame}].push_back({v[i].pixel,v[j].pixel});
        }
        if (arm==fitting.size())
            measure_local_mesh_anchors(out,cameras,sizes,frames,reserved,read,landmarks);
        std::map<LocalTrackLandmarks::key_type,CalibratedTrackMesh> meshes;
        std::size_t facets = 0;
        for (const auto &[key,points] : landmarks) {
            const auto [a,b] = key;
            auto mesh = CalibratedTrackMesh(cameras[a],cameras[b],{sizes[a],sizes[b]},points,config.columns,config.rows);
            facets += mesh.facet_count();
            if (mesh.facet_count())
                meshes.emplace(key,std::move(mesh));
        }
        const std::array cohorts{testing_pairs,testing};
        for (std::size_t group=0;group<cohorts.size();++group) {
            const auto name = group==0 ? "pair" : "multiview";
            const auto needed = group+1;
            std::size_t evaluated=0,rotation_pass=0,local_seen=0,local_pass=0,
                        two_agree=0,verified=0,guarded_pass=0,gained=0,lost=0;
            for (const auto id : cohorts[group]) {
                const auto &v = tracks[id].observations;
                for (const auto &h : v) {
                    struct Vote {
                        const SceneTrackObservation &observation;
                        const CalibratedTrackMesh &mesh;
                        std::size_t from;
                        Point2d point;
                    };
                    std::vector<Vote> votes;
                    Direction3d average{0,0,0};
                    for (const auto &o : v) {
                        if (o.frame==h.frame)
                            continue;
                        const auto d = cameras[o.frame].direction(o.pixel).value();
                        average = {average.x+d.x,average.y+d.y,average.z+d.z};
                        const auto key = std::minmax(o.frame,h.frame);
                        const auto found = meshes.find({key.first,key.second});
                        if (found==meshes.end())
                            continue;
                        const auto side = std::size_t(o.frame>h.frame);
                        if (const auto q = found->second.transfer(side,o.pixel))
                            votes.push_back({o,found->second,side,*q});
                    }
                    const auto error = [&](std::optional<Point2d> p) {
                        return p ? std::hypot(p->x-h.pixel.x,p->y-h.pixel.y) : -1.;
                    };
                    const auto rotation_point = std::hypot(average.x,average.y,average.z)>1e-12
                        ? cameras[h.frame].coordinate(average) : std::nullopt;
                    const auto rotation = error(rotation_point);
                    double local = -1,representative_error = -1,spread = -1;
                    bool rgb_safe = false;
                    const Vote *representative = nullptr;
                    if (!votes.empty()) {
                        Point2d mean{};
                        spread = 0;
                        for (const auto &vote : votes) {
                            mean.x += vote.point.x/votes.size();
                            mean.y += vote.point.y/votes.size();
                            for (const auto &other : votes)
                                spread = std::max(spread,std::hypot(vote.point.x-other.point.x,vote.point.y-other.point.y));
                        }
                        local = error(mean);
                        // Two votes are exactly equidistant from their mean.
                        // Keep their recorded frame order instead of using roundoff as a tie break.
                        representative = &votes.front();
                        if (votes.size()>2)
                            representative = &*std::ranges::min_element(votes,{},[&](const Vote &v) {
                                return std::hypot(v.point.x-mean.x,v.point.y-mean.y);
                            });
                        representative_error = error(representative->point);
                        if (votes.size()>=needed && spread<=config.maximum_median_drift &&
                            cameras[h.frame].direction(mean)) {
                            two_agree += votes.size()>=2;
                            rgb_safe = std::ranges::all_of(votes,[&](const Vote &vote) {
                                const auto &source = read(vote.observation.frame,0),&target = read(h.frame,1);
                                return audit_patch(source,target,vote.observation.pixel,
                                    [&](Point2d p) {return vote.mesh.transfer(vote.from,p);},
                                    [&](Point2d p) {return vote.mesh.transfer(1-vote.from,p);},
                                    table,config).pass;
                            });
                        }
                    }
                    const auto guarded = rgb_safe ? representative_error : rotation;
                    const auto passes = [&](double e) {return e>=0 && e<=config.maximum_p95_drift;};
                    ++evaluated;
                    rotation_pass += passes(rotation);
                    local_seen += local>=0;
                    local_pass += passes(local);
                    verified += rgb_safe;
                    guarded_pass += passes(guarded);
                    gained += !passes(rotation) && passes(guarded);
                    lost += passes(rotation) && !passes(guarded);
                    const auto pure = rotation_point.value_or(Point2d{-1,-1});
                    const auto source = representative ? int(frames[representative->observation.frame]) : -1;
                    const auto observed = representative ? representative->observation.pixel : Point2d{-1,-1};
                    const auto mapped = representative ? representative->point : Point2d{-1,-1};
                    checks << names[arm] << ',' << name << ',' << id << ',' << frames[h.frame] << ','
                           << h.pixel.x << ',' << h.pixel.y
                           << ',' << votes.size() << ',' << spread << ',' << rotation << ',' << local << ',' << rgb_safe
                           << ',' << guarded << ',' << source << ',' << observed.x << ',' << observed.y << ','
                           << pure.x << ',' << pure.y << ',' << mapped.x << ',' << mapped.y << '\n';
                }
            }
            summary << names[arm] << ',' << name << ',' << base.size() << ',' << facets << ',' << evaluated << ','
                    << rotation_pass << ',' << local_seen << ',' << local_pass << ',' << two_agree << ',' << verified
                    << ',' << guarded_pass << ',' << gained << ',' << lost << '\n';
        }
        if (arm==fitting.size())
            for (auto &[pair,mesh] : meshes)
                result.emplace(std::pair{frames[pair.first],frames[pair.second]},std::move(mesh));
    }
    finish(summary);
    finish(checks);
    return result;
}
NativeOverlapMeshes review_native_tracks(const fs::path &anchor_path,const fs::path &out,const Table &sources,const Table &claims,
                          const std::map<std::size_t,Axes> &poses,const Lens &lens,const LensApertureEvidence &aperture,
                          std::span<char *> originals,bool close_tracks,bool refine_jointly,bool audit_local,bool measure_anchors) {
    require(!fs::exists(out),"Native track audit output must be new");
    const auto original_cameras = native_ray_cameras(sources,poses,lens,aperture);
    auto anchors = read_native_track_anchors(anchor_path,claims,original_cameras);
    fs::create_directories(out);
    if (close_tracks)
        close_native_tracks(out,sources,originals,original_cameras,anchors);
    std::vector<CalibratedRayCamera> cameras;
    std::vector<std::size_t> slot(sources.size()),frames;
    std::vector<SeriesFrame> grids;
    for (std::size_t f = 0; f < original_cameras.size(); ++f)
        if (original_cameras[f].direction) {
            slot[f] = cameras.size();
            cameras.push_back(original_cameras[f]);
            frames.push_back(f);
            grids.push_back({index(sources[f][1]),index(sources[f][2])});
        }
    require(cameras.size() >= 2,"Native tracks require at least two measured cameras");
    std::vector<SeriesFitMatch> matches;
    std::vector<std::vector<Point2d>> reserved(cameras.size());
    for (const auto &anchor : anchors) {
        auto m = anchor.match;
        m.source = slot[m.source];
        m.target = slot[m.target];
        matches.push_back(m);
        if (anchor.held_out) {
            reserved[m.source].push_back(m.points.left);
            reserved[m.target].push_back(m.points.right);
        }
    }
    const auto groups = assemble_scene_tracks(grids,matches);
    require(groups.completed,"Native track assembly exceeded its work budget");
    const auto close = [&](std::size_t frame,Point2d p) {
        return std::ranges::any_of(reserved[frame],[&](Point2d q) {
            return std::max(std::abs(p.x-q.x),std::abs(p.y-q.y)) <= 129;
        });
    };
    struct TrackRole {
        bool fitting = false,held_out = false,overlap = false;
        std::vector<std::pair<std::size_t,std::size_t>> links;
    };
    std::vector<TrackRole> roles(groups.tracks.size());
    for (std::size_t i = 0; i < matches.size(); ++i) {
        const auto &m = matches[i];
        auto &role = roles[groups.match_tracks[i]];
        role.held_out |= anchors[i].held_out;
        role.fitting |= !anchors[i].held_out;
        if (!anchors[i].held_out)
            role.overlap |= close(m.source,m.points.left) || close(m.target,m.points.right);
        role.links.emplace_back(m.source,m.target);
    }
    const auto is_closed = [](const SceneTrack &track,const TrackRole &role) {
        const auto &obs = track.observations;
        if (obs.size()<3)
            return false;
        for (std::size_t i = 0; i < obs.size(); ++i)
            for (std::size_t j = i+1; j < obs.size(); ++j)
                if (std::ranges::find(role.links,std::pair{obs[i].frame,obs[j].frame})==role.links.end())
                    return false;
        return true;
    };
    std::ofstream tracks(out/"native-track-roles.csv"),summary(out/"native-track-results.csv"),
        checks(out/"native-track-checks.csv"),centres(out/"native-track-centres.csv");
    tracks << "track,views,pair_rows,closed,role\n";
    summary << std::setprecision(17) << "model,train_tracks,train_multiview,status,finite_tracks,rank_bound,rank,required,"
        "all_train_visible,train_p95,heldout_views,rot_pass,scene_pass,gained,lost,scene_observable,rot_common_p95,scene_common_p95\n";
    checks << std::setprecision(17) << "model,track,frame,views,x,y,rotation_px,scene_px\n";
    centres << std::setprecision(17) << "model,frame,x,y,z\n";
    std::ofstream joint_summary,joint_checks,joint_poses;
    if (refine_jointly) {
        joint_summary.open(out/"native-joint-track-results.csv");
        joint_checks.open(out/"native-joint-track-checks.csv");
        joint_poses.open(out/"native-joint-track-poses.csv");
        joint_summary << std::setprecision(17) << "model,fit,status,active_train_tracks,active_train_views,rank,parameters,"
            "steps,initial_loss,final_loss,heldout_views,rot_pass,refined_pass,gained,lost,refined_observable,"
            "rotation_common_p95,refined_common_p95,retains_rotation_evidence\n";
        joint_checks << std::setprecision(17) << "model,fit,track,frame,rotation_px,seed_px,refined_px\n";
        joint_poses << std::setprecision(17) << "model,fit,frame,cx,cy,cz,dr00,dr01,dr02,dr10,dr11,dr12,dr20,dr21,dr22\n";
    }
    constexpr std::array<std::string_view,3> names{"closed","multiview","all"};
    std::array<std::vector<SceneTrack>,names.size()> fitting;
    std::vector<std::size_t> testing_pairs,testing;
    for (std::size_t i = 0; i < groups.tracks.size(); ++i) {
        const auto &track = groups.tracks[i];
        const auto &role = roles[i];
        const auto views = track.observations.size();
        auto disposition = "conflict";
        const bool closed = is_closed(track,role);
        if (track.status == SceneTrackStatus::usable) {
            if (role.fitting && role.held_out)
                disposition = "mixed_split";
            else if (role.held_out) {
                disposition = "heldout";
                if (views >= 3)
                    testing.push_back(i);
                else
                    testing_pairs.push_back(i);
            } else if (role.overlap)
                disposition = "near_heldout";
            else {
                disposition = "training";
                fitting[2].push_back(track);
                if (views>=3)
                    fitting[1].push_back(track);
                if (closed)
                    fitting[0].push_back(track);
            }
        }
        tracks << i << ',' << views << ',' << track.source_matches << ',' << closed << ',' << disposition << '\n';
    }
    const auto quantile = [](std::vector<double> v) {
        std::ranges::sort(v);
        return v.empty() ? -1. : v[(v.size()-1)*95/100];
    };
    const auto prediction = [](std::span<const CalibratedRayCamera> rig,std::span<const Direction3d> position,
                               std::span<const SceneTrackObservation> other,const SceneTrackObservation &h) {
        if (position.size() != rig.size())
            return -1.;
        const auto p = triangulate_fixed_scene_track(rig,position,other);
        if (!p)
            return -1.;
        const auto c = position[h.frame],d = rig[h.frame].direction(h.pixel).value();
        const Direction3d q{p->x-c.x,p->y-c.y,p->z-c.z};
        if (!(q.x*d.x+q.y*d.y+q.z*d.z>0))
            return -1.;
        const auto u = rig[h.frame].coordinate(q);
        return u ? std::hypot(u->x-h.pixel.x,u->y-h.pixel.y) : -1.;
    };
    const auto direction_prediction = [](std::span<const CalibratedRayCamera> rig,
                                         std::span<const SceneTrackObservation> others,const SceneTrackObservation &h) {
        Direction3d mean{0,0,0};
        for (const auto &o : others) {
            const auto d = rig[o.frame].direction(o.pixel).value();
            mean = {mean.x+d.x,mean.y+d.y,mean.z+d.z};
        }
        if (!(std::hypot(mean.x,mean.y,mean.z)>1e-12))
            return -1.;
        const auto p = rig[h.frame].coordinate(mean);
        return p ? std::hypot(p->x-h.pixel.x,p->y-h.pixel.y) : -1.;
    };
    struct Refinement {
        std::string_view name;
        CalibratedSceneBundle model;
        bool common_centre;
        std::vector<CalibratedRayCamera> corrected{};
        std::size_t passed = 0,gained = 0,lost = 0,observable = 0;
        std::vector<double> rotation_common{},refined_common{};
    };
    for (std::size_t a = 0; a < names.size(); ++a) {
        const auto model = seed_scene_positions(cameras,fitting[a]);
        for (std::size_t f = 0; f < model.centres.size(); ++f) {
            const auto p = model.centres[f];
            centres << names[a] << ',' << frames[f] << ',' << p.x << ',' << p.y << ',' << p.z << '\n';
        }
        std::vector<Refinement> alternatives;
        if (refine_jointly) {
            alternatives.push_back({"joint",refine_scene_bundle(cameras,fitting[a],model),false});
            alternatives.push_back({"directions",refine_scene_directions(cameras,fitting[a]),true});
            for (auto &candidate : alternatives) {
                const auto &adjusted = candidate.model;
                if ((!adjusted.improved && adjusted.status!="stationary") ||
                    adjusted.numerical_rank!=adjusted.camera_parameters || adjusted.cameras.size()!=cameras.size())
                    continue;
                for (std::size_t f = 0; f < cameras.size(); ++f) {
                    const auto c = adjusted.centres[f];
                    candidate.corrected.push_back(apply_world_rotation(cameras[f],adjusted.cameras[f]));
                    joint_poses << names[a] << ',' << candidate.name << ',' << frames[f] << ','
                                << c.x << ',' << c.y << ',' << c.z;
                    for (const auto v : adjusted.cameras[f])
                        joint_poses << ',' << v;
                    joint_poses << '\n';
                }
            }
        }
        std::size_t evaluated = 0,rot_pass = 0,scene_pass = 0,gained = 0,lost = 0,observable = 0;
        std::vector<double> rotation_common,scene_common;
        for (const auto id : testing) {
            const auto &obs = groups.tracks[id].observations;
            for (const auto &h : obs) {
                std::vector<SceneTrackObservation> others;
                for (const auto &o : obs)
                    if (o.frame != h.frame)
                        others.push_back(o);
                const auto r = direction_prediction(cameras,others,h);
                const auto translated = prediction(cameras,model.centres,others,h);
                ++evaluated;
                const bool pass_r = r>=0 && r<=2,pass_scene = translated>=0 && translated<=2;
                rot_pass += pass_r;
                scene_pass += pass_scene;
                gained += pass_scene && !pass_r;
                lost += pass_r && !pass_scene;
                observable += translated>=0;
                if (r>=0 && translated>=0) {
                    rotation_common.push_back(r);
                    scene_common.push_back(translated);
                }
                checks << names[a] << ',' << id << ',' << frames[h.frame] << ',' << obs.size() << ',' << h.pixel.x
                       << ',' << h.pixel.y << ',' << r << ',' << translated << '\n';
                for (auto &candidate : alternatives) {
                    const auto &rig = candidate.corrected;
                    const auto u = rig.empty() ? -1. : candidate.common_centre ? direction_prediction(rig,others,h)
                        : prediction(rig,candidate.model.centres,others,h);
                    const bool pass = u>=0 && u<=2;
                    candidate.passed += pass;
                    candidate.gained += pass && !pass_r;
                    candidate.lost += pass_r && !pass;
                    candidate.observable += u>=0;
                    if (u>=0 && r>=0) {
                        candidate.rotation_common.push_back(r);
                        candidate.refined_common.push_back(u);
                    }
                    joint_checks << names[a] << ',' << candidate.name << ',' << id << ',' << frames[h.frame] << ','
                                 << r << ',' << translated << ',' << u << '\n';
                }
            }
        }
        const auto multi = std::ranges::count_if(fitting[a],[](const SceneTrack &t) {return t.observations.size()>=3;});
        summary << names[a] << ',' << fitting[a].size() << ',' << multi << ',' << model.status << ',' << model.finite_tracks
                << ',' << model.structural_rank_bound << ',' << model.numerical_rank << ',' << model.required_rank << ','
                << model.fully_projected_tracks << ',' << model.projected_p95_px << ',' << evaluated << ',' << rot_pass
                << ',' << scene_pass << ',' << gained << ',' << lost << ',' << observable << ','
                << quantile(rotation_common) << ',' << quantile(scene_common) << '\n';
        for (const auto &candidate : alternatives) {
            const auto &fit = candidate.model;
            const auto old_p95 = quantile(candidate.rotation_common),new_p95 = quantile(candidate.refined_common);
            const bool retains = candidate.lost==0 && candidate.gained>0 && evaluated>0 && candidate.observable==evaluated &&
                                 old_p95>=0 && new_p95>=0 && new_p95<=old_p95;
            joint_summary << names[a] << ',' << candidate.name << ',' << fit.status << ',' << fit.active_tracks << ','
                          << fit.active_observations << ',' << fit.numerical_rank << ','
                          << fit.camera_parameters << ',' << fit.accepted_steps << ',' << fit.initial_loss << ','
                          << fit.final_loss << ',' << evaluated << ',' << rot_pass << ',' << candidate.passed << ','
                          << candidate.gained << ',' << candidate.lost << ',' << candidate.observable << ',' << old_p95 << ','
                          << new_p95 << ',' << retains << '\n';
        }
    }
    finish(tracks);
    finish(summary);
    finish(checks);
    finish(centres);
    if (refine_jointly) {
        finish(joint_summary);
        finish(joint_checks);
        finish(joint_poses);
    }
    if (audit_local)
        return audit_local_track_mesh(out,sources,originals,cameras,grids,frames,groups.tracks,testing_pairs,testing,fitting,
                                      reserved,measure_anchors);
    return {};
}
bool witnessed_rim_box(const RgbImage &image,const SensorAperture &a,Point2d centre,double margin) {
    const auto x0 = std::floor(centre.x-margin),x1 = std::ceil(centre.x+margin);
    const auto y0 = std::floor(centre.y-margin),y1 = std::ceil(centre.y+margin);
    if (a.rectangle || a.safe < 1 || x0 < 0 || y0 < 0 || x1 >= image.width || y1 >= image.height)
        return false;
    for (const auto x : {x0,x1})
        for (const auto y : {y0,y1})
            if (std::hypot(x-a.centre.x,y-a.centre.y) > a.measured)
                return false;
    for (auto y = std::size_t(y0); y <= std::size_t(y1); ++y)
        for (auto x = std::size_t(x0); x <= std::size_t(x1); ++x) {
            auto col = x,row = y;
            while (std::hypot(col-a.centre.x,row-a.centre.y) > a.safe) {
                const auto p = 3*(row*image.width+col);
                for (std::size_t c = 0; c < 3; ++c)
                    if (image.pixels[p+c] <= a.black_level+8)
                        return false;
                const auto dx = col-a.centre.x,dy = row-a.centre.y;
                if (std::abs(dx) > std::abs(dy))
                    col = dx > 0 ? col-1 : col+1;
                else
                    row = dy > 0 ? row-1 : row+1;
            }
        }
    return true;
}
Vector rim_direction(double x,double y,std::size_t width,std::size_t height) {
    const auto longitude=(x+.5)*2*pi/width-pi,colatitude=(y+.5)*pi/height;
    return {std::sin(colatitude)*std::sin(longitude),-std::cos(colatitude),
            std::sin(colatitude)*std::cos(longitude)};
}
double native_rim_focal_bound(Grid g,const Lens &lens) {
    const auto focal=lens.profile ? replay_radial_upper(*lens.profile) : lens.focal;
    return focal*std::min(g.work_w,g.work_h)*std::max(g.width/g.work_w,g.height/g.work_h);
}
bool witnessed_rim_angular_interval(const RgbImage &image,const SensorAperture &a,Grid g,const Lens &lens,
                                    Vector centre,double extent,double focal) {
    const auto theta=std::atan2(std::hypot(centre[0],centre[1]),centre[2])+extent;
    if (theta>=pi-1e-6 || (lens.profile && theta>lens.profile->angle_limit) ||
        (lens.rectilinear() && theta>=pi/2))
        return false;
    const auto p=project_ray(centre,g,lens);
    if (!p)
        return false;
    if (lens.rectilinear())
        focal/=std::pow(std::cos(theta),2);
    const auto margin=extent/std::sin(theta)*focal*
        (lens.profile ? 1. : (1+3*std::abs(lens.bend)+5*std::abs(lens.outer_bend)))*theta+1e-6;
    if (a.rectangle)
        return p->x-margin>=a.inset && p->y-margin>=a.inset &&
               p->x+margin<=image.width-1-a.inset && p->y+margin<=image.height-1-a.inset &&
               within_aperture_regions(a,*p,margin);
    return witnessed_rim_box(image,a,*p,margin);
}
bool witnessed_rim_subcell(const RgbImage &image,const SensorAperture &a,const Axes &pose,Grid g,const Lens &lens,
                           double centre_x,double centre_y,double half,int limit,std::size_t width,std::size_t height) {
    const auto focal=native_rim_focal_bound(g,lens);
    const auto subdivide = [&](const auto &self,double x,double y,double half,int depth) -> bool {
        const auto colatitude=(y+.5)*pi/height;
        const auto ray=local(pose,rim_direction(x,y,width,height));
        const auto extent = half*pi/height*(1+std::sin(colatitude));
        if (!a.rectangle && witnessed_rim_angular_interval(image,a,g,lens,ray,extent,focal))
            return true;
        if (!depth)
            return false;
        half *= .5;
        for (const auto dx : {-half,half})
            for (const auto dy : {-half,half})
                if (!self(self,x+dx,y+dy,half,depth-1))
                    return false;
        return true;
    };
    return subdivide(subdivide,centre_x,centre_y,half,limit);
}
bool witnessed_rim_cell(const RgbImage &image,const SensorAperture &a,const Axes &pose,Grid g,const Lens &lens,
                        std::size_t pixel,std::size_t width,std::size_t height) {
    return witnessed_rim_subcell(image,a,pose,g,lens,pixel%width,pixel/width,.5,6,width,height);
}

double split_seam_excess(const Vector &display_a,const Vector &display_b,
                         const Vector &source_a,const Vector &source_b,
                         const Vector &split_a,const Vector &split_b) {
    double excess=0.;
    for (std::size_t c=0;c<display_a.size();++c)
        excess=std::max(excess,std::abs(display_a[c]-display_b[c])-
                        std::abs(source_a[c]-split_a[c])-std::abs(split_b[c]-source_b[c]));
    return excess;
}

bool witnessed_seam_segment(const RgbImage &image,const SensorAperture &a,const Axes &pose,Grid g,const Lens &lens,
                            double x,double y,bool along_longitude,std::size_t width,std::size_t height,
                            double centre=0,double radius=.5) {
    const auto focal=native_rim_focal_bound(g,lens);
    const auto step=pi/height*(along_longitude ? std::sin((y+.5)*pi/height) : 1.);
    // Arc length bounds the ray separation throughout the interval. A 1D
    // subdivision leaves no gap between the two endpoint observations.
    const auto cover=[&](const auto &self,double offset,double half,int depth)->bool {
        const auto ray=local(pose,rim_direction(x+(along_longitude ? offset : 0),
                                               y+(along_longitude ? 0 : offset),width,height));
        if (witnessed_rim_angular_interval(image,a,g,lens,ray,half*step,focal))
            return true;
        if (!depth)
            return false;
        half*=.5;
        return self(self,offset-half,half,depth-1) && self(self,offset+half,half,depth-1);
    };
    return cover(cover,centre,radius,6);
}

void verify_seam_segment_support() {
    const Vector source_a{.28,.30,.32},source_b{.34,.36,.38};
    const Vector split_a{.30,.32,.34},split_b{.31,.33,.35};
    require(split_seam_excess(source_a,source_b,source_a,source_b,split_a,split_b)<.06,
            "Measured coverage was rejected on the original seam");
    require(split_seam_excess(source_a,Vector{.49,.51,.53},source_a,source_b,split_a,split_b)>.06,
            "A source witness certified a different jump in the encoded raster");
    RgbImage image{101,101,std::vector<std::uint8_t>(3*101*101,110)};
    const Grid grid{101,101,101,101};
    const Lens lens{FisheyeProjection::equidistant,.45,0};
    const Axes front{{{1,0,0},{0,1,0},{0,0,1}}};
    const SensorAperture circle{{50,50},32,5,1,0,101,101,false};
    require(witnessed_seam_segment(image,circle,front,grid,lens,17.5,7.5,false,32,16),
            "The seam proof lost a continuously observed optical rim");
    const auto centre=project_ray(rim_direction(17.5,7.5,32,16),grid,lens);
    require(centre.has_value(),"The seam control does not project");
    const auto p=std::size_t(std::lround(centre->y))*image.width+std::size_t(std::lround(centre->x));
    std::fill_n(image.pixels.begin()+3*p,3,0);
    for (const auto y:{7.,8.}) {
        const auto end=project_ray(rim_direction(17.5,y,32,16),grid,lens);
        require(end && exposed_rim_sample(image,circle,*end),"The dark gap touched a seam endpoint");
    }
    require(!witnessed_seam_segment(image,circle,front,grid,lens,17.5,7.5,false,32,16),
            "Two exposed endpoints certified a dark interval between them");
    const Axes rear{{{-1,0,0},{0,1,0},{0,0,-1}}};
    const SensorAperture whole{{50,50},0,0,1,0,101,101,true};
    require(witnessed_seam_segment(image,whole,rear,grid,lens,31.5,7,true,32,16),
            "A verified rectangular edge lost the longitude wrap");
}

Vector linear_sample(const RgbImage &image,double x,double y) {
    const auto ix = std::size_t(x),iy = std::size_t(y);
    const auto jx = std::min(ix+1,image.width-1),jy = std::min(iy+1,image.height-1);
    const auto u = x-ix,v = y-iy;
    Vector rgb{};
    for (std::size_t c = 0; c < rgb.size(); ++c) {
        const auto value = [&](std::size_t xx,std::size_t yy) {
            return srgb_to_linear(image.pixels[3*(yy*image.width+xx)+c]/255.);
        };
        const auto left = std::lerp(value(ix,iy),value(ix,jy),v);
        const auto right = std::lerp(value(jx,iy),value(jx,jy),v);
        rgb[c] = std::lerp(left,right,u);
    }
    return rgb;
}
Color encode(Vector rgb) {
    Color output{};
    for (std::size_t c = 0; c < output.size(); ++c)
        output[c] = std::uint8_t(std::lround(255*linear_to_srgb(std::clamp(rgb[c],0.,1.))));
    return output;
}
Color sample(const RgbImage &image,double x,double y) {
    return encode(linear_sample(image,x,y));
}
struct SeamProjectionEvidence {
    RgbImage sources;
    std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> rgba{nullptr,stbi_image_free};
    std::vector<std::optional<Vector>> gains;
};
SeamProjectionEvidence load_seam(const fs::path &path,std::size_t frames,int width,int height) {
    SeamProjectionEvidence result{read_rgb8(path/"seam-source-map.png"),{nullptr,stbi_image_free},
                                  std::vector<std::optional<Vector>>(frames)};
    int w = 0,h = 0,c = 0;
    result.rgba.reset(stbi_load((path/"spherical-seam.png").string().c_str(),&w,&h,&c,4));
    require(result.rgba && w == width && h == height && c == 4 &&
                result.sources.width == std::size_t(width) && result.sources.height == std::size_t(height),
            "Seam diagnostic changed the frozen spherical dimensions");
    for (const auto &r : csv(path/"gains.csv",4)) {
        auto &slot = result.gains.at(index(r[0]));
        require(!slot,"The seam diagnostic assigned duplicate gains");
        slot = Vector{number(r[1]),number(r[2]),number(r[3])};
        require(std::ranges::all_of(*slot,[](double x){return x > 0;}),"Invalid spherical gain");
    }
    return result;
}
struct SeamSample {
    Vector linear{};
    std::uint8_t validity = 0; // 1: conservative mask, 2: extra measured rim witness.
    double radius_squared = -1;
};
using SeamSamples=panorama::detail::ProjectedSampleGrid<SeamSample>;
using RimWitness = std::pair<std::size_t,Vector>;
struct RimExtensionWitnesses {
    std::vector<std::vector<RimWitness>> extra;
    std::vector<std::uint8_t> candidate;
    std::vector<double> axis;
};
struct RimExtensionReplay {
    std::size_t restored = 0,unchanged = 0,edges = 0;
    double max_excess = 0;
};
std::string metadata(const fs::path &path);
std::string metadata_field(const std::string &line,std::string_view key);

RimExtensionReplay verify_rim_extension(const fs::path &dir,const SeamProjectionEvidence &seams,
                                         const SeamSamples &conservative,const RimExtensionWitnesses &rim,
                                         std::span<const std::uint8_t> nominal,std::size_t width,std::size_t height) {
    const auto area = width*height;
    const auto &candidates = rim.candidate;
    const auto original_owner = [&](std::size_t p) {return seams.sources.pixels[3*p+1];};
    const auto original = [&](std::uint8_t f,std::size_t p) -> std::optional<Vector> {
        const auto &sample = conservative[(f-1)*area+p];
        if (sample.validity == 1)
            return sample.linear;
        const auto &witnesses = rim.extra[f-1];
        const auto it = std::ranges::lower_bound(witnesses,p,{},&RimWitness::first);
        return it != witnesses.end() && it->first == p ? std::optional(it->second) : std::nullopt;
    };
    const auto gained = [&](std::uint8_t f,std::size_t p) -> std::optional<Vector> {
        auto rgb = original(f,p);
        if (rgb)
            for (std::size_t c = 0; c < 3; ++c)
                (*rgb)[c] *= seams.gains[f-1].value()[c];
        return rgb;
    };
    const auto edge = [&](std::size_t a,std::size_t b,std::uint8_t u,std::uint8_t v) -> std::optional<double> {
        if (!u || !v || u == v)
            return 0.;
        const auto ua = gained(u,a),vb = gained(v,b),ub = gained(u,b),va = gained(v,a);
        require(ua && vb,"New rim seam claims a colour absent from the original");
        if (!ub && !va)
            return {};
        double excess = 0;
        for (std::size_t c = 0; c < 3; ++c) {
            const double first = ub ? std::abs((*ua)[c]-(*ub)[c]) : 0;
            const double second = va ? std::abs((*va)[c]-(*vb)[c]) : 0;
            excess = std::max(excess,std::abs((*ua)[c]-(*vb)[c])-std::max(first,second));
        }
        return excess;
    };
    const auto edges = [&](const auto &visit) {
        for (std::size_t a = 0; a < area; ++a) {
            const auto x = a%width;
            visit(a,a-x+(x+1)%width);
            if (a+width < area)
                visit(a,a+width);
        }
    };
    enum Status : std::uint8_t { absent,accepted,excessive,unknown,clipped };
    const auto risk = [](std::optional<double> excess) {
        return !excess ? unknown : *excess > .06 ? excessive : absent;
    };
    std::vector<Status> decision(area,absent);
    for (std::size_t a = 0; a < area; ++a)
        if (const auto f = candidates[a]) {
            require(!original_owner(a),"Rim attempted to replace a previous spherical pixel");
            const auto raw = original(f,a).value(),corrected = gained(f,a).value();
            decision[a] = accepted;
            for (std::size_t c = 0; c < 3; ++c)
                if (raw[c] < 1 && corrected[c] >= 1)
                    decision[a] = clipped;
        }
    edges([&](std::size_t a,std::size_t b) {
        const auto check = [&](auto p,auto q) {
            if (candidates[p] && decision[p] != clipped && original_owner(q))
                decision[p] = std::max(decision[p],risk(edge(p,q,candidates[p],original_owner(q))));
        };
        check(a,b);
        check(b,a);
    });
    const auto against_original = decision;
    edges([&](std::size_t a,std::size_t b) {
        if (against_original[a] == accepted && against_original[b] == accepted) {
            const auto severity = risk(edge(a,b,candidates[a],candidates[b]));
            decision[a] = std::max(decision[a],severity);
            decision[b] = std::max(decision[b],severity);
        }
    });
    const std::array<std::string_view,5> labels{"","adopted","excessive_source_transition",
                                               "unmeasured_source_transition","newly_saturated_channel"};
    std::vector<bool> listed(area);
    for (const auto &row : csv(dir/"cells.csv",4)) {
        const auto x = index(row[0]),y = index(row[1]),frame = index(row[2]);
        require(x < width && y < height && frame < seams.gains.size(),"Invalid rim cell ledger entry");
        const auto i = y*width+x;
        require(!listed[i] && frame+1 == candidates[i] && row[3] == labels[decision[i]],
                "Acquired support or boundary rejection differs on independent replay");
        listed[i] = true;
    }

    constexpr std::array<Color,8> palette{{{26,43,55},{94,104,119},{250,185,78},{53,160,243},
                                          {239,85,94},{191,130,235},{244,222,100},{55,224,167}}};
    std::array<std::size_t,palette.size()> counts{};
    const auto have_holes = std::ranges::any_of(std::views::iota(std::size_t{0},area),
                                               [&](auto p) {return !original_owner(p);});
    const auto blockers = have_holes ? std::optional(read_rgb8(dir/"blockers.png")) : std::nullopt;
    const bool have_restored = std::ranges::find(decision,accepted) != decision.end();
    std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> rgba(nullptr,stbi_image_free);
    if (have_restored) {
        int w = 0,h = 0,c = 0;
        rgba.reset(stbi_load((dir/"spherical-rim.png").string().c_str(),&w,&h,&c,4));
        require(rgba && std::size_t(w) == width && std::size_t(h) == height && c == 4,
                "Rim output did not preserve the frozen sphere");
    } else
        require(!fs::exists(dir/"spherical-rim.png"),"Rim emitted a redundant unchanged panorama");
    require(!blockers || (blockers->width == width && blockers->height == height),"Rim blocker map changed the grid");
    RimExtensionReplay result;
    for (std::size_t p = 0; p < area; ++p) {
        require(listed[p] == bool(candidates[p]),"Rim ledger omitted a fully witnessed cell");
        std::size_t category = 0;
        switch (decision[p]) {
        case accepted: category = 7; break;
        case excessive: category = 4; break;
        case unknown: category = 5; break;
        case clipped: category = 6; break;
        case absent:
            if (!original_owner(p)) {
                const bool support = std::ranges::any_of(rim.extra,[&](const auto &by_source) {
                    const auto hit = std::ranges::lower_bound(by_source,p,{},&RimWitness::first);
                    return hit != by_source.end() && hit->first == p;
                });
                category = !nominal[p] ? 1 : support ? 3 : 2;
            }
        }
        ++counts[category];
        if (blockers)
            require(std::equal(palette[category].begin(),palette[category].end(),blockers->pixels.begin()+3*p),
                    "Rim blocker map disagrees with raw evidence");
        if (decision[p] == accepted) {
            ++result.restored;
            const auto rgb = encode(gained(candidates[p],p).value());
            require(!seams.rgba.get()[4*p+3] && rgba.get()[4*p+3] == 255 &&
                        std::equal(rgb.begin(),rgb.end(),rgba.get()+4*p),
                    "Restored rim RGB is not the acquired colour with frozen gains");
        } else if (rgba)
            require(std::equal(seams.rgba.get()+4*p,seams.rgba.get()+4*p+4,rgba.get()+4*p),
                    "Rim changed an unstaged RGBA pixel");
    }
    result.unchanged = area-result.restored;
    edges([&](std::size_t a,std::size_t b) {
        if (decision[a] != accepted && decision[b] != accepted)
            return;
        const auto u = decision[a] == accepted ? candidates[a] : original_owner(a);
        const auto v = decision[b] == accepted ? candidates[b] : original_owner(b);
        if (u && v && u != v) {
            const auto excess = edge(a,b,u,v);
            require(excess && *excess <= .06,"Restored rim introduced a failing source transition");
            ++result.edges;
            result.max_excess = std::max(result.max_excess,*excess);
        }
    });
    const auto metrics = metadata(dir/"metrics.json");
    const std::array keys{"new_proven_cells","adopted_cells","new_source_transition_refusals",
                          "excessive_transition_refusals","unmeasured_transition_refusals","new_clip_refusals",
                          "added_measured_source_edges","no_located_frame_projection","no_measured_native_taps",
                          "centre_taps_only","uncovered_centres_after"};
    const std::array values{counts[4]+counts[5]+counts[6]+counts[7],counts[7],counts[4]+counts[5],
                            counts[4],counts[5],counts[6],result.edges,counts[1],counts[2],counts[3],
                            area-counts[0]-result.restored};
    for (std::size_t i = 0; i < keys.size(); ++i)
        require(index(metadata_field(metrics,keys[i])) == values[i],"Rim blocker totals disagree with replay");
    require(std::abs(number(metadata_field(metrics,"maximum_added_seam_excess"))-result.max_excess) < 1e-9,
            "Rim transition residual did not replay");
    return result;
}
#include "verify_fisheye_rim_area.inc"

struct RadialEvidence {
    double k2,k4,edge;
    bool heldout_supported,adopted;
    std::size_t reported_clips,reported_worse_edges;
    Table checks,prior_checks;
    std::vector<std::optional<Vector>> gains;
    std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> output{nullptr,stbi_image_free};
    std::size_t native_training = 0;
    Vector gain(std::size_t source,double radius_squared) const {
        const auto &centre = gains.at(source);
        require(centre && radius_squared >= 0 && radius_squared <= edge+1e-10,
                "Radial correction escaped the bound original sensor domain");
        const auto scale = std::exp(k2*radius_squared+k4*radius_squared*radius_squared);
        return {(*centre)[0]*scale,(*centre)[1]*scale,(*centre)[2]*scale};
    }
};
std::string metadata(const fs::path &path) {
    require(fs::file_size(path) < 8192,"Oversize photometric verdict");
    std::ifstream file(path);
    std::string line;
    require(bool(std::getline(file,line)),"Missing photometric verdict");
    return line;
}
std::string metadata_field(const std::string &line,std::string_view key) {
    const std::regex expression("\""+std::string(key)+"\":(true|false|[-+0-9.eE]+)");
    std::smatch result;
    require(std::regex_search(line,result,expression),"Malformed photometric verdict field");
    return result[1];
}
std::optional<RadialEvidence> load_radial_colour(const fs::path &seams,std::size_t frames,int width,int height,bool native) {
    const auto path = seams/(native ? "radial-colour-native" : "radial-colour");
    if (!fs::exists(path/"metrics.json"))
        return {};
    const auto log = metadata(path/"metrics.json");
    if (metadata_field(log,"candidate_available") != "true")
        return {};
    const bool keep_previous = metadata_field(metadata(seams/"metrics.json"),"colour_supported") == "true";
    RadialEvidence out{number(metadata_field(log,"quadratic")),number(metadata_field(log,"quartic")),
        number(metadata_field(log,"largest_radius_squared")),
        metadata_field(log,"heldout_supported") == "true",metadata_field(log,"adopted") == "true",
        index(metadata_field(log,"new_clip_centres")),index(metadata_field(log,"worse_seam_edges")),
        csv(path/"colour-checks.csv",7),keep_previous ? csv(seams/"colour-checks.csv",7) : Table{},
        std::vector<std::optional<Vector>>(frames)};
    if (native)
        out.native_training = index(metadata_field(log,"matched_original_training_points"));
    for (const auto &r : csv(path/"centre-gains.csv",4)) {
        auto &g = out.gains.at(index(r[0]));
        require(!g,"Duplicate calibrated radial source");
        g = Vector{number(r[1]),number(r[2]),number(r[3])};
    }
    const auto corrected = path/"corrected-rgb.png";
    require(fs::exists(corrected) == out.adopted,"Radial correction artifact bypassed its published guard");
    if (out.adopted) {
        int w = 0,h = 0,c = 0;
        out.output.reset(stbi_load(corrected.string().c_str(),&w,&h,&c,4));
        require(out.output && w == width && h == height && c == 4,"Wrong radial correction canvas");
    }
    return out;
}
void verify_radial_training(const fs::path &root,const RadialEvidence &r,const LensApertureEvidence &aperture,
                           const Table &sources,const Table &claims) {
    std::size_t count = 0;
    std::set<std::size_t> seen;
    for (const auto &row : csv(root.parent_path()/"original-anchors.csv",12)) {
        if (row[3] != "0" || row[10] != "1")
            continue;
        const auto &claim = claims.at(index(row[0]));
        const auto a = index(row[1]),b = index(row[2]);
        require(claim[7] == "0" && index(claim[1]) == a && index(claim[2]) == b && seen.insert(index(row[0])).second,
                "Native radial training used a held-out or repeated geometry match");
        if (!r.gains.at(a) || !r.gains.at(b))
            continue;
        const auto eligible = [&](std::size_t f,Point2d p) {
            const auto s = grid(sources.at(f));
            const auto bound = recorded_aperture(aperture,f,s);
            return bound && p.x >= 0 && p.y >= 0 && p.x <= s.width-1 && p.y <= s.height-1 && optical_taps(*bound,p);
        };
        count += eligible(a,{number(row[4]),number(row[5])}) && eligible(b,{number(row[8]),number(row[9])});
    }
    require(count == r.native_training && count > 0,"Native radial training census differs from guarded original anchors");
}
struct RadialHoldoutReplay {
    std::size_t checks = 0,raw_failures = 0,corrected_failures = 0;
    bool supported = false,retains_previous = true;
};
RadialHoldoutReplay verify_radial_overlap(const RadialEvidence &r,const SeamSamples &samples) {
    constexpr std::size_t width = 256,area = width*width/2;
    const auto shadow = srgb_to_linear(8/255.)+1e-12,white = srgb_to_linear(247/255.)-1e-12;
    std::map<std::array<std::size_t,3>,std::vector<std::string>> evidence;
    for (const auto &row : r.checks) {
        const std::array key{index(row[0]),index(row[1]),index(row[2])};
        require(evidence.emplace(key,row).second,"Duplicate radial held-out overlap");
    }
    RadialHoldoutReplay result;
    result.supported = r.k2 >= 0 && r.k2+2*r.k4*r.edge >= -1e-12;
    for (std::size_t a = 0; a < r.gains.size(); ++a) {
        if (!r.gains[a])
            continue;
        for (const auto edge : {0.,r.edge})
            for (const auto gain : r.gain(a,edge))
                result.supported &= gain >= 1./64 && gain <= 64;
        for (std::size_t b = a+1; b < r.gains.size(); ++b) {
            if (!r.gains[b])
                continue;
            for (std::size_t c = 0; c < 3; ++c) {
                std::size_t train = 0;
                std::vector<double> before,after;
                for (std::size_t p = 0; p < area; ++p) {
                    const auto &x = samples[a*area+p],&y = samples[b*area+p];
                    if (!x.validity || !y.validity)
                        continue;
                    const auto l = x.linear[c],u = y.linear[c];
                    if (std::min(l,u) <= shadow || std::max(l,u) >= white)
                        continue;
                    if (((p%width)/4+(p/width)/4)%2 == 0) {
                        ++train;
                    } else {
                        before.push_back(std::abs(l-u));
                        after.push_back(std::abs(l*r.gain(a,x.radius_squared)[c]-u*r.gain(b,y.radius_squared)[c]));
                    }
                }
                if (train < 128 || after.size() < 32)
                    continue;
                const std::array key{a,b,c};
                const auto &row = evidence.at(key);
                if (train != index(row[3]) || after.size() != index(row[4]))
                    throw std::runtime_error("Radial colour census "+std::to_string(a)+"/"+std::to_string(b)+"/"+
                        std::to_string(c)+" expected "+row[3]+"/"+row[4]+" got "+
                        std::to_string(train)+"/"+std::to_string(after.size()));
                std::ranges::sort(before);
                std::ranges::sort(after);
                const auto rank = (after.size()-1)*95/100;
                require(std::abs(before[rank]-number(row[5])) < 1e-10 &&
                            std::abs(after[rank]-number(row[6])) < 1e-10,
                        "Radial P95 disagrees with independent original RGB observations");
                result.raw_failures += before[rank] > .06;
                result.corrected_failures += after[rank] > .06;
                result.supported &= after[rank] <= .06 && after[rank] <= before[rank];
                for (const auto &old : r.prior_checks)
                    if (index(old[0]) == a && index(old[1]) == b && index(old[2]) == c && old[6] == "1")
                        result.retains_previous &= after[rank] <= number(old[5]);
                evidence.erase(key);
                ++result.checks;
            }
        }
    }
    result.supported &= result.checks > 0;
    require(evidence.empty() && result.supported == r.heldout_supported,"Published radial holdout decision is inconsistent");
    return result;
}
std::optional<std::pair<double,double>> reference_edge_agreement(
        const Vector &a,const Vector &b,const Vector &reference_a,const Vector &reference_b) {
    constexpr auto limit=NativeBlendConfig{}.maximum_colour_difference;
    double endpoint=0,gradient=0;
    for (std::size_t c=0;c<a.size();++c) {
        endpoint=std::max({endpoint,std::abs(a[c]-reference_a[c]),std::abs(b[c]-reference_b[c])});
        gradient=std::max(gradient,std::abs((a[c]-b[c])-(reference_a[c]-reference_b[c])));
    }
    if (endpoint>limit || gradient>limit)
        return std::nullopt;
    return std::pair{endpoint,gradient};
}

void verify_reference_edge_agreement() {
    const Vector a{.18,.25,.3},b{.62,.50,.43};
    const Vector same_a{.19,.24,.31},same_b{.60,.51,.42};
    require(reference_edge_agreement(a,b,same_a,same_b).has_value(),
            "The same observed step did not receive its third-camera witness");
    require(!reference_edge_agreement(a,b,same_b,same_a),
            "The witness authorized the reversed gradient of another feature");
    const Vector left{.22,.25,.3},right{.58,.50,.43};
    require(!reference_edge_agreement(a,b,left,right),
            "Two separate RGB matches hid a larger gradient error");
}

struct SeamReplay {
    std::size_t before = 0,after = 0,before_conflict = 0,after_conflict = 0;
    std::size_t before_unknown = 0,after_unknown = 0,new_failures = 0,changed = 0;
    std::size_t before_new_clips = 0,after_new_clips = 0;
    std::size_t wrap_edges = 0,wrap_seams = 0,without_shared_source = 0,with_rim_source = 0;
    std::size_t rim_colour_confirmed = 0,rim_colour_rejected = 0;
    double maximum_best_rim_gap = 0;
    int rgb_error = 0;
    std::size_t radial_new_clips = 0,radial_worse_edges = 0;
    int radial_rgb_error = 0;
    std::size_t previous_conflicts = 0,changed_since_previous = 0,restored_highlight_channels = 0;
    std::vector<panorama::fisheye_cli::SeamWitness> witnesses;
    std::size_t reference_witnesses=0;
    std::vector<panorama::fisheye_cli::SubpixelSeamWitness> subpixel_conflict_witnesses;
    std::vector<std::pair<std::size_t,std::size_t>> unresolved,observed_conflicts;
};
struct SeamSegmentSupport {
    std::pair<std::size_t,std::size_t> edge;
    SphericalSourceMask sources = 0;
};
std::vector<SeamSegmentSupport> pending_seam_segments(const RgbImage &map) {
    std::vector<SeamSegmentSupport> out;
    const auto add=[&](std::size_t a,std::size_t b) {
        const auto f=map.pixels[3*a+1],g=map.pixels[3*b+1];
        if (f && g && f!=g && map.pixels[3*a+2]==3 && map.pixels[3*b+2]==3)
            out.push_back({{a,b},0});
    };
    for (std::size_t y=0;y<map.height;++y)
        for (std::size_t x=0;x<map.width;++x) {
            const auto a=y*map.width+x;
            add(a,y*map.width+(x+1)%map.width);
            if (y+1<map.height)
                add(a,a+map.width);
        }
    return out;
}
SeamReplay verify_seam(const SeamProjectionEvidence &config,std::span<const std::uint8_t> prior_owner,
                       const SeamSamples &samples,std::size_t width,std::size_t height,
                       const RadialEvidence *radial,const SeamProjectionEvidence *previous = nullptr,
                       std::span<const SeamSegmentSupport> segments={}) {
    const auto area = width*height;
    const auto &map = config.sources.pixels;
    if (previous)
        require(config.gains == previous->gains,"Wider seam changed original source gains");
    const auto at = [&](std::uint8_t owner,std::size_t pixel) -> const SeamSample & {
        require(owner && owner <= config.gains.size(),"Invalid seam owner label");
        return samples[(owner-1)*area+pixel];
    };
    const auto color = [&](std::uint8_t owner,std::size_t pixel,bool corrected = false) {
        const auto &observation = at(owner,pixel);
        auto p = observation.linear;
        const auto &gain = config.gains.at(owner-1);
        require(gain.has_value(),"Spherical seam selected an undeclared source");
        const auto g = corrected ? radial->gain(owner-1,observation.radius_squared) : *gain;
        for (std::size_t c = 0; c < 3; ++c)
            p[c] *= g[c];
        return p;
    };
    struct Transition {
        std::uint8_t risk = 0;
        double excess = 0;
    };
    const auto edge = [&](std::span<const std::uint8_t> owners,std::size_t a,std::size_t b,
                          std::size_t channel,bool corrected = false) -> Transition {
        const auto sa = owners[3*a+channel],sb = owners[3*b+channel];
        if (!sa || !sb || sa == sb)
            return {};
        const auto a_in_b = at(sa,b).validity == 1,b_in_a = at(sb,a).validity == 1;
        if (!a_in_b && !b_in_a)
            return {3,0};
        const auto ca = color(sa,a,corrected),cb = color(sb,b,corrected);
        const auto aa = a_in_b ? color(sa,b,corrected) : ca;
        const auto bb = b_in_a ? color(sb,a,corrected) : cb;
        double excess = 0;
        for (std::size_t c = 0; c < 3; ++c)
            excess = std::max(excess,std::abs(ca[c]-cb[c])-
                std::max(std::abs(ca[c]-aa[c]),std::abs(cb[c]-bb[c])));
        return {std::uint8_t(excess > .06 ? 2 : 1),excess};
    };
    SeamReplay out;
    std::vector<std::uint8_t> after_risk(area);
    const auto clipped = [&](std::uint8_t f,std::size_t i) {
        const auto raw = at(f,i).linear;
        const auto gained = color(f,i);
        for (std::size_t c = 0; c < 3; ++c)
            if (raw[c] < 1 && gained[c] > 1)
                return true;
        return false;
    };
    for (std::size_t i = 0; i < area; ++i) {
        const auto old = map[3*i],now = map[3*i+1];
        require(old == prior_owner[i] && bool(old) == bool(now),
                "Spherical seam modified a measured optical hole or original reference ownership");
        require(config.rgba.get()[4*i+3] == (now ? 255 : 0),
                "Spherical seam alpha disagrees with optical support");
        Color expected{};
        if (now) {
            require(at(now,i).validity == 1,"Seam owner is outside its measured fisheye circle");
            expected = encode(color(now,i));
            out.before_new_clips += clipped(old,i);
            out.after_new_clips += clipped(now,i);
        }
        if (previous) {
            const auto prior = previous->sources.pixels[3*i+1];
            require(bool(prior) == bool(now),"Wider seam changed the acquisition mask");
            if (prior != now) {
                ++out.changed_since_previous;
                const auto a = at(prior,i).linear,b = at(now,i).linear;
                for (std::size_t c = 0; c < 3; ++c) {
                    require(!(a[c] < 1 && b[c] >= 1),"Wider seam selected a newly saturated original channel");
                    out.restored_highlight_channels += a[c] >= 1 && b[c] < 1;
                }
            }
        }
        if (radial) {
            Color encoded{};
            if (now) {
                const auto original = at(now,i).linear,g0 = color(now,i),g1 = color(now,i,true);
                bool added = false;
                for (std::size_t c = 0; c < 3; ++c)
                    added |= original[c] < 1 && g0[c] <= 1 && g1[c] > 1;
                out.radial_new_clips += added;
                encoded = encode(g1);
            }
            if (radial->output) {
                require(radial->output.get()[4*i+3] == (now ? 255 : 0),"Radial correction changed acquired coverage");
                for (std::size_t c = 0; c < 3; ++c)
                    out.radial_rgb_error = std::max(out.radial_rgb_error,std::abs(radial->output.get()[4*i+c]-encoded[c]));
            }
        }
        out.changed += old != now;
        for (std::size_t c = 0; c < 3; ++c)
            out.rgb_error = std::max(out.rgb_error,std::abs(config.rgba.get()[4*i+c]-expected[c]));
    }
    require(out.rgb_error <= 1,"Seam RGB disagrees with the original owned source");
    const auto test = [&](std::size_t a,std::size_t b,bool wrap) {
        if (!map[3*a+1] || !map[3*b+1])
            return;
        const auto before = edge(map,a,b,0),after = edge(map,a,b,1);
        if (previous) {
            const auto prior = edge(previous->sources.pixels,a,b,1);
            out.previous_conflicts += prior.risk == 2;
            require(after.risk < 2 || (after.risk == prior.risk && after.excess <= prior.excess+1e-12),
                    "Wider seam worsened a previously measured transition");
        }
        if (radial) {
            const auto corrected = edge(map,a,b,1,true);
            out.radial_worse_edges += corrected.risk >= 2 &&
                                      (after.risk != corrected.risk || corrected.excess > after.excess+1e-12);
        }
        out.wrap_edges += wrap;
        out.wrap_seams += wrap && after.risk != 0;
        out.before += before.risk != 0;
        out.after += after.risk != 0;
        out.before_conflict += before.risk == 2;
        out.after_conflict += after.risk == 2;
        if (after.risk==2) {
            out.observed_conflicts.emplace_back(a,b);
            const auto f=map[3*a+1],g=map[3*b+1];
            const auto left=color(f,a),right=color(g,b);
            for (std::uint8_t h=1;h<=config.gains.size();++h) {
                if (h==f || h==g || !config.gains[h-1] ||
                    at(h,a).validity!=1 || at(h,b).validity!=1)
                    continue;
                if (reference_edge_agreement(left,right,color(h,a),color(h,b))) {
                    ++out.reference_witnesses;
                    break;
                }
            }
        }
        out.before_unknown += before.risk == 3;
        out.after_unknown += after.risk == 3;
        out.new_failures += after.risk >= 2 && (before.risk != after.risk || after.excess > before.excess+1e-12);
        after_risk[a] = std::max(after_risk[a],after.risk);
        after_risk[b] = std::max(after_risk[b],after.risk);
        if (after.risk != 3)
            return;
        bool shared = false,extra = false;
        bool rim_colour_supported = false;
        double best_gap = std::numeric_limits<double>::infinity();
        const auto ca = color(map[3*a+1],a),cb = color(map[3*b+1],b);
        const std::pair endpoints{a,b};
        const auto support=std::ranges::lower_bound(segments,endpoints,{},&SeamSegmentSupport::edge);
        const auto covered=support!=segments.end() && support->edge==endpoints ? support->sources:SphericalSourceMask{};
        std::optional<panorama::fisheye_cli::SeamWitness> witness;
        for (std::size_t s = 0; s < config.gains.size(); ++s) {
            const auto l = samples[s*area+a].validity,r = samples[s*area+b].validity;
            shared |= l == 1 && r == 1;
            const bool rim=l==2 || r==2;
            const bool continuous=covered.test(s);
            if (!l || !r || (!rim && !continuous))
                continue;
            const auto da = color(std::uint8_t(s+1),a),db = color(std::uint8_t(s+1),b);
            double gap = 0,excess = 0;
            for (std::size_t c = 0; c < 3; ++c) {
                gap = std::max({gap,std::abs(ca[c]-da[c]),std::abs(cb[c]-db[c])});
                excess = std::max(excess,std::abs(ca[c]-cb[c])-std::abs(da[c]-db[c]));
            }
            if (rim) {
                extra=true;
                best_gap=std::min(best_gap,gap);
                rim_colour_supported |= gap<=.06 && excess<=.06;
            }
            if (continuous && gap<=.06 && excess<=.06 && (!witness || gap<witness->colour_gap))
                witness=panorama::fisheye_cli::SeamWitness{a,b,s,s,.5,gap,excess};
        }
        if (witness)
            out.witnesses.push_back(*witness);
        else
            out.unresolved.emplace_back(a,b);
        out.without_shared_source += !shared;
        out.with_rim_source += !shared && extra;
        out.rim_colour_confirmed += !shared && extra && rim_colour_supported;
        out.rim_colour_rejected += !shared && extra && !rim_colour_supported;
        if (!shared && extra)
            out.maximum_best_rim_gap = std::max(out.maximum_best_rim_gap,best_gap);
    };
    for (std::size_t y = 0; y < height; ++y)
        for (std::size_t x = 0; x < width; ++x) {
            const auto a = y*width+x;
            test(a,y*width+(x+1)%width,x+1 == width);
            if (y+1 < height)
                test(a,a+width,false);
        }
    for (std::size_t i = 0; i < area; ++i)
        require(after_risk[i] == map[3*i+2],"Stored seam risk differs from independent original RGB transition");
    if (radial && (out.radial_new_clips != radial->reported_clips ||
                   out.radial_worse_edges != radial->reported_worse_edges || out.radial_rgb_error > 1))
        throw std::runtime_error("Radial RGB audit disagrees: clips "+
            std::to_string(out.radial_new_clips)+"/"+std::to_string(radial->reported_clips)+
            ", worse edges "+std::to_string(out.radial_worse_edges)+"/"+std::to_string(radial->reported_worse_edges)+
            ", RGB error "+std::to_string(out.radial_rgb_error));
    return out;
}
void render_local_overlap(const fs::path &out,const NativeOverlapMeshes &meshes,const Table &sources,
                          std::span<char *> originals,const std::vector<CalibratedRayCamera> &cameras,
                          const SeamProjectionEvidence &seam,const SeamSamples &samples,
                          std::span<const Vector> directions,std::size_t w,std::size_t h) {
    using namespace panorama::detail::native_fisheye;
    require(!fs::exists(out),"Local panorama output must be new");
    const auto area=w*h;
    SphericalComposition basis;
    basis.rgb.width=w;
    basis.rgb.height=h;
    for (const auto &g : seam.gains)
        basis.applied_gains.push_back(g.value_or(Vector{1,1,1}));
    basis.owner.resize(area,255);
    for (std::size_t i=0;i<area;++i)
        if (const auto label = seam.sources.pixels[3*i+1])
            basis.owner[i]=label-1;
    const SphericalSourceSampler original = [&](std::size_t f,std::size_t p,std::size_t width)
        -> std::optional<SphericalSourceSample> {
        require(width==w,"Unexpected local panorama width");
        const auto &s=samples[f*area+p];
        return s.validity==1 ? std::optional(SphericalSourceSample{s.linear,0,s.radius_squared}) : std::nullopt;
    };
    using Key = NativeOverlapMeshes::key_type;
    std::map<Key,std::vector<std::size_t>> planned;
    const auto request = [&](std::size_t a,std::size_t b) {
        const auto u=basis.owner[a],v=basis.owner[b];
        if (u==255 || v==255 || u==v)
            return;
        if (meshes.contains(Key{std::min(u,v),std::max(u,v)})) {
            planned[{v,u}].push_back(a);
            planned[{u,v}].push_back(b);
        }
    };
    for (std::size_t y=0;y<h;++y)
        for (std::size_t x=0;x<w;++x) {
            const auto p=y*w+x;
            request(p,y*w+(x+1)%w);
            if (y+1<h)
                request(p,p+w);
        }
    struct Candidate {
        Point2d witness_pixel,old_pixel,new_pixel;
        double before_gap,after_gap,before_drift,after_drift;
    };
    std::vector<std::optional<SphericalReprojectionSample>> proposals(area);
    std::vector<Candidate> coordinates(area);
    std::vector<bool> protected_by_rotation(area),disagreement(area);
    std::array<std::size_t,2> cached{sources.size(),sources.size()};
    std::array<RgbImage,2> images;
    const auto read = [&](std::size_t f,std::size_t slot) -> const RgbImage & {
        if (cached[slot]!=f) {
            images[slot]=read_rgb8(originals[f],maximum_resampling_source_pixels);
            const auto &image=images[slot];
            require(image.width==index(sources[f][1]) && image.height==index(sources[f][2]) &&
                rgb8_fingerprint(image,maximum_resampling_source_pixels)==std::stoull(sources[f][5]),
                "An original JPEG changed during local panorama sampling");
            cached[slot]=f;
        }
        return images[slot];
    };
    const auto table=linear_table();
    const auto config=patch_config();
    const auto gained = [&](std::size_t f,Vector rgb) {
        for (std::size_t c=0;c<rgb.size();++c)
            rgb[c]*=basis.applied_gains[f][c];
        return rgb;
    };
    const auto distance = [](const Vector &a,const Vector &b) {
        double d=0;
        for (std::size_t c=0;c<a.size();++c)
            d=std::max(d,std::abs(a[c]-b[c]));
        return d;
    };
    std::size_t queries=0,projections=0,validated=0;
    for (auto &[pair,indices] : planned) {
        const auto [a,b]=pair;
        const auto z=std::minmax(a,b);
        const auto &mesh=meshes.at({z.first,z.second});
        const auto side=std::size_t(a>b);
        std::ranges::sort(indices);
        indices.erase(std::unique(indices.begin(),indices.end()),indices.end());
        const NativeCoordinateMap fixed=[&](Point2d p) -> std::optional<Point2d> {
            const auto d=cameras[a].direction(p);
            return d ? cameras[b].coordinate(*d) : std::nullopt;
        };
        const NativeCoordinateMap fixed_inverse=[&](Point2d q) -> std::optional<Point2d> {
            const auto d=cameras[b].direction(q);
            return d ? cameras[a].coordinate(*d) : std::nullopt;
        };
        const NativeCoordinateMap forward=[&](Point2d p) {return mesh.transfer(side,p);};
        const NativeCoordinateMap inverse=[&](Point2d q) {return mesh.transfer(1-side,q);};
        for (const auto pix : indices) {
            ++queries;
            const auto &d=directions[pix];
            const auto p=cameras[a].coordinate({d[0],d[1],d[2]});
            if (!p)
                continue;
            const auto q=forward(*p),old=fixed(*p);
            const auto &left=samples[a*area+pix],&right=samples[b*area+pix];
            if (!q || !old || left.validity!=1 || right.validity!=1)
                continue;
            ++projections;
            const auto &first=read(a,0),&second=read(b,1);
            const auto previous=audit_patch(first,second,*p,fixed,fixed_inverse,table,config);
            if (previous.pass) {
                protected_by_rotation[pix]=true;
                continue;
            }
            const auto trial=audit_patch(first,second,*p,forward,inverse,table,config);
            if (!trial.pass)
                continue;
            const auto raw=native_rgb(second,*q,table);
            const auto corrected=gained(b,raw);
            const auto previous_rgb=gained(b,right.linear),observed=gained(a,left.linear);
            const auto old_gap=distance(observed,previous_rgb),new_gap=distance(observed,corrected);
            if (!(new_gap<old_gap) || new_gap>NativeBlendConfig{}.maximum_colour_difference ||
                encode(corrected)==encode(previous_rgb))
                continue;
            ++validated;
            if (proposals[pix]) {
                const auto &first_point=coordinates[pix].new_pixel;
                disagreement[pix] = disagreement[pix] ||
                    std::hypot(q->x-first_point.x,q->y-first_point.y)>config.maximum_median_drift;
                continue;
            }
            proposals[pix]=SphericalReprojectionSample{a,raw};
            coordinates[pix]={*p,*old,*q,old_gap,new_gap,previous.drift,trial.drift};
        }
    }
    for (std::size_t p=0;p<area;++p)
        if (protected_by_rotation[p] || disagreement[p])
            proposals[p].reset();
    const auto guarded=guard_spherical_reprojection(basis,original,proposals);
    RgbImage rgb{w,h,std::vector<std::uint8_t>(3*area)},mask=rgb;
    fs::create_directories(out);
    std::ofstream ledger(out/"local-panorama-samples.csv");
    ledger << std::setprecision(17)
           << "x,y,owner,witness,witness_x,witness_y,old_x,old_y,new_x,new_y,"
              "old_rgb_gap,new_rgb_gap,old_drift,new_drift,accepted\n";
    std::size_t proposed=0,accepted=0;
    for (std::size_t p=0;p<area;++p) {
        const auto old=seam.rgba.get()+4*p;
        std::copy_n(old,3,rgb.pixels.begin()+3*p);
        std::fill_n(mask.pixels.begin()+3*p,3,old[3]);
        if (!proposals[p])
            continue;
        ++proposed;
        if (guarded.accepted[p]) {
            ++accepted;
            const auto c=encode(gained(basis.owner[p],proposals[p]->linear_rgb));
            std::copy(c.begin(),c.end(),rgb.pixels.begin()+3*p);
        }
        const auto &c=coordinates[p];
        ledger << p%w << ',' << p/w << ',' << unsigned(basis.owner[p]) << ',' << proposals[p]->witness << ','
               << c.witness_pixel.x << ',' << c.witness_pixel.y << ',' << c.old_pixel.x << ',' << c.old_pixel.y
               << ',' << c.new_pixel.x << ',' << c.new_pixel.y << ',' << c.before_gap << ',' << c.after_gap
               << ',' << c.before_drift << ',' << c.after_drift << ',' << guarded.accepted[p] << '\n';
    }
    finish(ledger);
    write_coverage_png(out/"spherical-local.png",rgb,mask);
    std::ofstream report(out/"local-panorama-summary.json");
    report << "{\"seam_queries\":" << queries << ",\"local_projections\":" << projections
           << ",\"rgb_validated_alternatives\":" << validated << ",\"proposed_pixels\":" << proposed
           << ",\"changed_pixels\":" << accepted << ",\"components\":" << guarded.components
           << ",\"rejected_components\":" << guarded.rejected_components
           << ",\"audited_edges\":" << guarded.touched_edges
           << ",\"conflicting_before\":" << guarded.conflicting_before
           << ",\"conflicting_after\":" << guarded.conflicting_after
           << ",\"unmeasured_before\":" << guarded.unmeasured_before
           << ",\"unmeasured_after\":" << guarded.unmeasured_after << ",\"panorama_permitted\":false}\n";
    finish(report);
}
struct VerifiedLocalColourSample {
    std::size_t pixel,owner;
    Vector raw;
};

std::vector<std::size_t> verify_local_overlap_rendering(const fs::path &dir,const Table &sources,std::span<char *> originals,
                                    const std::vector<CalibratedRayCamera> &cameras,const SeamProjectionEvidence &seam,
                                    const SeamSamples &samples,std::span<const Vector> rays,
                                    std::size_t width,std::size_t height,bool require_encoded_compatibility,
                                    std::vector<std::uint8_t> *encoding_exclusions=nullptr,
                                    std::vector<VerifiedLocalColourSample> *local_colours=nullptr) {
    const auto area=width*height;
    struct Replacement {
        std::size_t pixel,owner,witness;
        Point2d point;
        double gap;
        Vector raw;
    };
    std::vector<Replacement> accepted;
    std::vector<std::optional<std::size_t>> replacement(area);
    std::set<std::size_t> seen;
    const auto owner_at = [&](std::size_t p) -> int {return int(seam.sources.pixels[3*p+1])-1;};
    const auto same_coordinate = [](Point2d expected,const std::optional<Point2d> &actual) {
        return actual && std::hypot(expected.x-actual->x,expected.y-actual->y)<1e-8;
    };
    for (const auto &row : csv(dir/"local-panorama-samples.csv",15,8'000'000)) {
        const auto x=index(row[0]),y=index(row[1]),owner=index(row[2]),witness=index(row[3]);
        require(x<width && y<height && owner<sources.size() && witness<sources.size() && owner!=witness,
                "Invalid output cell or witness in local panorama");
        const auto p=y*width+x;
        require(seen.insert(p).second && owner_at(p)==int(owner) &&
                    samples[owner*area+p].validity==1 && samples[witness*area+p].validity==1,
                "Local panorama changed ownership or sampled outside original overlap");
        const auto &r=rays[p];
        const Direction3d direction{r[0],r[1],r[2]};
        require(same_coordinate({number(row[4]),number(row[5])},cameras[witness].coordinate(direction)) &&
                    same_coordinate({number(row[6]),number(row[7])},cameras[owner].coordinate(direction)),
                "Local panorama moved its frozen direction");
        const Point2d q{number(row[8]),number(row[9])};
        const double gap=number(row[11]),drift=number(row[13]);
        require(cameras[owner].direction(q).has_value() && gap>=0 && gap<=.06 && gap<number(row[10]) &&
                    drift>=0 && drift<=2 && (row[14]=="0" || row[14]=="1"),
                "Local panorama ledger exceeded its original RGB or drift bounds");
        if (row[14]=="1") {
            replacement[p]=accepted.size();
            accepted.push_back({p,owner,witness,q,gap,{}});
        }
    }
    const auto colour = [&](std::size_t f,std::size_t p,bool use_patch) -> std::optional<Vector> {
        const auto &old=samples[f*area+p];
        if (old.validity!=1)
            return {};
        Vector v=old.linear;
        if (use_patch && replacement[p] && f==accepted[*replacement[p]].owner)
            v=accepted[*replacement[p]].raw;
        const auto &gain=seam.gains[f].value();
        for (std::size_t c=0;c<v.size();++c)
            v[c]*=gain[c];
        return v;
    };
    const auto max_gap = [](const Vector &a,const Vector &b) {
        double result=0;
        for (std::size_t c=0;c<a.size();++c)
            result=std::max(result,std::abs(a[c]-b[c]));
        return result;
    };
    for (std::size_t f=0;f<sources.size();++f) {
        if (std::ranges::none_of(accepted,[&](const auto &a) {return a.owner==f;}))
            continue;
        const auto image=read_rgb8(originals[f],maximum_resampling_source_pixels);
        require(image.width==index(sources[f][1]) && image.height==index(sources[f][2]) &&
                rgb8_fingerprint(image,maximum_resampling_source_pixels)==std::stoull(sources[f][5]),
                "Local panorama replay received a different JPEG");
        for (auto &a : accepted) {
            if (a.owner!=f)
                continue;
            a.raw=linear_sample(image,a.point.x,a.point.y);
            const auto prior=colour(f,a.pixel,false).value(),revised=colour(f,a.pixel,true).value();
            const auto &old=samples[f*area+a.pixel].linear;
            for (std::size_t c=0;c<old.size();++c)
                require(!(old[c]<1 && (a.raw[c]>=1 || (prior[c]<=1 && revised[c]>1))),
                        "A corrected pixel newly saturated an original channel");
            const auto witness=colour(a.witness,a.pixel,false).value();
            require(std::abs(max_gap(witness,revised)-a.gap)<1e-9 && a.gap<max_gap(witness,prior),
                    "The corrected RGB and its reported overlap match do not replay");
        }
    }
    int w=0,h=0,c=0;
    std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> image(
        stbi_load((dir/"spherical-local.png").string().c_str(),&w,&h,&c,4),stbi_image_free);
    require(image && std::size_t(w)==width && std::size_t(h)==height && c==4,
            "Local panorama changed its spherical raster");
    for (std::size_t p=0;p<area;++p) {
        const auto *old=seam.rgba.get()+4*p,*now=image.get()+4*p;
        require(old[3]==now[3],"Local reprojection changed original alpha");
        if (!replacement[p])
            require(std::equal(old,old+4,now),"A pixel without accepted evidence changed");
        else {
            const auto rgb=encode(colour(accepted[*replacement[p]].owner,p,true).value());
            require(std::equal(rgb.begin(),rgb.end(),now),"Local panorama RGB differs from its original samples");
        }
    }
    const auto difference = [](const Vector &a,const Vector &b,const Vector &ga,const Vector &gb) {
        double d=0;
        for (std::size_t c=0;c<a.size();++c)
            d=std::max(d,std::abs(a[c]-b[c])-std::max(ga[c],gb[c]));
        return d;
    };
    const auto table=panorama::detail::native_fisheye::linear_table();
    const auto stored_rgb=[&](const stbi_uc *pixels,std::size_t p) {
        return Vector{table[pixels[4*p]],table[pixels[4*p+1]],table[pixels[4*p+2]]};
    };
    const auto seam_excess = [&](std::size_t a,std::size_t b,int f,int g,bool corrected,bool encoded=false)
            -> std::optional<double> {
        const auto x=colour(f,a,corrected).value(),y=colour(g,b,corrected).value();
        const auto other_a=colour(f,b,corrected),other_b=colour(g,a,corrected);
        if (!other_a && !other_b)
            return {};
        Vector ga{},gb{};
        for (std::size_t c=0;c<x.size();++c) {
            if (other_a)
                ga[c]=std::abs(x[c]-(*other_a)[c]);
            if (other_b)
                gb[c]=std::abs(y[c]-(*other_b)[c]);
        }
        if (encoded) {
            const auto *pixels=corrected ? image.get() : seam.rgba.get();
            return difference(stored_rgb(pixels,a),stored_rgb(pixels,b),ga,gb);
        }
        return difference(x,y,ga,gb);
    };
    if (encoding_exclusions)
        encoding_exclusions->assign(area,0);
    const auto encoded_guard=[&](bool safe,std::size_t a,std::size_t b,const char *message) {
        if (safe)
            return;
        if (encoding_exclusions)
            (*encoding_exclusions)[a]=(*encoding_exclusions)[b]=1;
        else
            require(false,message);
    };
    const auto check_encoded=require_encoded_compatibility || encoding_exclusions;
    std::size_t edges=0;
    const auto check = [&](std::size_t a,std::size_t b) {
        if (!replacement[a] && !replacement[b])
            return;
        ++edges;
        const auto f=owner_at(a),g=owner_at(b);
        if (f<0 || g<0) {
            encoded_guard(!check_encoded,a,b,"Local geometry touches an unobserved edge");
            return;
        }
        if (f!=g) {
            if (check_encoded) {
                const auto prior=seam_excess(a,b,f,g,false,true),next=seam_excess(a,b,f,g,true,true);
                encoded_guard(prior && next && *prior<=.06 && *next<=.06,a,b,
                              "Local geometry would change the set of recorded encoded seam conflicts");
            }
            const auto old=seam_excess(a,b,f,g,false),now=seam_excess(a,b,f,g,true);
            require(!now ? !old : *now<=.06+1e-12 || (old && *old>.06 && *now<=*old+1e-12),
                    "Committed local reprojection worsened a source seam");
            return;
        }
        const auto x=colour(f,a,false).value(),y=colour(f,b,false).value();
        Vector support{},zero{};
        for (std::size_t c=0;c<support.size();++c)
            support[c]=std::abs(x[c]-y[c]);
        for (const auto p : {a,b})
            if (replacement[p]) {
                const auto witness=accepted[*replacement[p]].witness;
                const auto u=colour(witness,a,false),v=colour(witness,b,false);
                if (u && v)
                    for (std::size_t c=0;c<support.size();++c)
                        support[c]=std::max(support[c],std::abs((*u)[c]-(*v)[c]));
            }
        require(difference(colour(f,a,true).value(),colour(f,b,true).value(),support,zero)<=.06+1e-12,
                "A corrected patch introduced an unsupported seam inside one source");
        if (check_encoded)
            encoded_guard(difference(stored_rgb(image.get(),a),stored_rgb(image.get(),b),support,zero)<=.06,a,b,
                          "Local geometry PNG introduced an unsupported internal edge");
    };
    for (std::size_t y=0;y<height;++y)
        for (std::size_t x=0;x<width;++x) {
            const auto p=y*width+x;
            check(p,y*width+(x+1)%width);
            if (y+1<height)
                check(p,p+width);
        }
    const auto reported=metadata(dir/"local-panorama-summary.json");
    require(index(metadata_field(reported,"changed_pixels"))==accepted.size() &&
                index(metadata_field(reported,"audited_edges"))==edges,
            "Local panorama summary disagrees with verified pixels or edges");
    std::cerr << "Local panorama replay checked " << area << " pixels, " << accepted.size()
              << " corrected originals and " << edges << " touched edges\n";
    std::vector<std::size_t> centres;
    centres.reserve(accepted.size());
    for (const auto &pixel:accepted)
        centres.push_back(pixel.pixel);
    std::ranges::sort(centres);
    if (encoding_exclusions)
        for (const auto p:centres) {
            const auto old=seam.rgba.get()+4*p,now=image.get()+4*p;
            for (std::size_t c=0;c<3;++c)
                if ((old[c]!=255 && now[c]==255) || (old[c]!=0 && now[c]==0))
                    (*encoding_exclusions)[p]=1;
        }
    if (local_colours) {
        for (const auto &sample:accepted)
            local_colours->push_back({sample.pixel,sample.owner,sample.raw});
        std::ranges::sort(*local_colours,{},&VerifiedLocalColourSample::pixel);
    }
    return centres;
}
void repair_frozen_seam_render(const fs::path &out,const SeamProjectionEvidence &old,
                              const SeamSamples &samples,std::size_t width,std::size_t height,
                              const std::optional<fs::path> &local) {
    require(!fs::exists(out),"Frozen seam repair output must be new");
    const auto area=width*height;
    SphericalComposition basis;
    basis.rgb.width=width;
    basis.rgb.height=height;
    for (const auto &g : old.gains)
        basis.applied_gains.push_back(g.value_or(Vector{1,1,1}));
    basis.owner.resize(area,255);
    for (std::size_t p=0;p<area;++p)
        if (const auto owner=old.sources.pixels[3*p+1])
            basis.owner[p]=owner-1;
    std::vector<std::uint8_t> protected_pixels(area);
    std::vector<std::size_t> retained_local;
    if (local)
        for (const auto &r : csv(*local/"local-panorama-samples.csv",15,8'000'000)) {
            if (r[14]!="1")
                continue;
            const auto x=index(r[0]),y=index(r[1]),row=y*width,p=row+x;
            retained_local.push_back(p);
            protected_pixels[p]=protected_pixels[row+(x+width-1)%width]=protected_pixels[row+(x+1)%width]=1;
            if (y)
                protected_pixels[p-width]=1;
            if (y+1<height)
                protected_pixels[p+width]=1;
        }
    const SphericalSourceSampler source=[&](std::size_t f,std::size_t p,std::size_t w)
        -> std::optional<SphericalSourceSample> {
        require(w==width,"Frozen repair changed sample width");
        const auto &s=samples[f*area+p];
        return s.validity==1 ? std::optional(SphericalSourceSample{s.linear,0,s.radius_squared}) : std::nullopt;
    };
    const auto repair=repair_frozen_spherical_seam(basis,source,protected_pixels);
    RgbImage image{width,height,std::vector<std::uint8_t>(3*area)},mask=image;
    RgbImage source_map=old.sources;
    for (std::size_t p=0;p<area;++p) {
        const auto *q=old.rgba.get()+4*p;
        std::copy_n(q,3,image.pixels.begin()+3*p);
        std::fill_n(mask.pixels.begin()+3*p,3,q[3]);
        const auto f=repair.owner[p];
        if (f!=basis.owner[p]) {
            require(f!=255 && q[3]==255 && !protected_pixels[p],"Frozen seam repair changed a protected assignment");
            auto rgb=source(f,p,width).value().linear_rgb;
            for (std::size_t c=0;c<rgb.size();++c)
                rgb[c]*=basis.applied_gains[f][c];
            const auto b=encode(rgb);
            std::copy(b.begin(),b.end(),image.pixels.begin()+3*p);
        }
        source_map.pixels[3*p+1]=f==255 ? 0 : f+1;
        source_map.pixels[3*p+2]=repair.risk[p];
    }
    fs::create_directories(out);
    write_coverage_png(out/"spherical-seam.png",image,mask);
    write_rgb_png(out/"seam-source-map.png",source_map);
    std::ofstream gains(out/"gains.csv"),summary(out/"frozen-seam-repair.json"),pairs(out/"frozen-seam-pairs.csv");
    gains << std::setprecision(17) << "frame,r,g,b\n";
    for (std::size_t f=0;f<old.gains.size();++f)
        if (const auto &g=old.gains[f])
            gains << f << ',' << (*g)[0] << ',' << (*g)[1] << ',' << (*g)[2] << '\n';
    finish(gains);
    pairs << "first,second,conflicting_before,conflicting_after\n";
    for (std::size_t f=0;f<old.gains.size();++f)
        for (auto g=f+1;g<old.gains.size();++g) {
            const auto at=old.gains.size()*f+g;
            const auto a=repair.conflicts_by_pair_before[at],b=repair.conflicts_by_pair_after[at];
            if (a || b)
                pairs << f << ',' << g << ',' << a << ',' << b << '\n';
        }
    finish(pairs);
    summary << "{\"moves\":" << repair.moves << ",\"changed_owners\":" << repair.changed_pixels
            << ",\"protected_pixels\":" << std::ranges::count(protected_pixels,std::uint8_t{1})
            << ",\"work_nodes\":" << repair.work_nodes << ",\"graph_passes\":" << repair.graph_passes
            << ",\"joint_trials\":" << repair.joint_trials << ",\"joint_moves\":" << repair.joint_moves
            << ",\"blocked_switch_centres\":" << repair.blocked_switch_centres
            << ",\"budget_exhausted\":" << std::boolalpha
            << repair.budget_exhausted << ",\"conflicting_before\":" << repair.conflicts_before
            << ",\"conflicting_after\":" << repair.conflicts_after << ",\"unmeasured_before\":"
            << repair.unmeasured_before << ",\"unmeasured_after\":" << repair.unmeasured_after
            << ",\"conflicts_without_third_camera\":" << repair.conflicts_without_third_camera
            << ",\"conflicts_with_saturated_owner\":" << repair.conflicts_with_saturated_owner
            << ",\"unmeasured_without_common_camera\":" << repair.unmeasured_without_common_camera
            << ",\"panorama_permitted\":false}\n";
    finish(summary);
    if (local) {
        int w=0,h=0,c=0;
        const std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> previous(
            stbi_load((*local/"spherical-local.png").string().c_str(),&w,&h,&c,4),stbi_image_free);
        require(previous && c==4 && std::size_t(w)==width && std::size_t(h)==height,"Protected panorama has different dimensions");
        for (const auto p : retained_local)
            std::copy_n(previous.get()+4*p,3,image.pixels.begin()+3*p);
        const auto path=out/"local";
        fs::create_directories(path);
        write_coverage_png(path/"spherical-local.png",image,mask);
        fs::copy_file(*local/"local-panorama-samples.csv",path/"local-panorama-samples.csv");
        const auto old_summary=metadata(*local/"local-panorama-summary.json");
        const auto translated = [&](std::string_view before,std::string_view after,std::size_t base) {
            const auto earlier=index(metadata_field(old_summary,before)),later=index(metadata_field(old_summary,after));
            require(later<=earlier && earlier-later<=base,"Protected patch conflicts disagree with its earlier proof");
            return base-(earlier-later);
        };
        std::ofstream proof(path/"local-panorama-summary.json");
        proof << "{\"changed_pixels\":" << retained_local.size() << ",\"audited_edges\":"
              << index(metadata_field(old_summary,"audited_edges")) << ",\"conflicting_before\":" << repair.conflicts_after
              << ",\"conflicting_after\":" << translated("conflicting_before","conflicting_after",repair.conflicts_after)
              << ",\"unmeasured_before\":" << repair.unmeasured_after << ",\"unmeasured_after\":"
              << translated("unmeasured_before","unmeasured_after",repair.unmeasured_after)
              << ",\"protected_local_replay\":true,\"panorama_permitted\":false}\n";
        finish(proof);
    }
}
#include "verify_fisheye_colour.inc"
#ifdef PANORAMA_HAVE_OPENCV_BLENDING
#include "factory-blend-edge-limits.inc"
#endif
#include "verify_fisheye_display_transition.inc"
#include "verify_fisheye_display_seams.inc"
#include "verify_fisheye_source_repair.inc"
#include "verify_fisheye_aligned_source.inc"
#include "verify_fisheye_aligned_tone.inc"
#include "verify_fisheye_saturated_tone.inc"
#include "verify_fisheye_multiband.inc"
#ifdef PANORAMA_HAVE_OPENCV_BLENDING
#include "verify_fisheye_floor_contours.inc"
#endif

struct AnchorExample {
    std::size_t claim = 0,source = 0,target = 0;
    Point2d measured,base,refit;
    double before = 0,after = 0;
};
struct AnchorReplay {
    std::size_t checked = 0, before = 0, after = 0;
    std::size_t common = 0,lost = 0,previously_measurable = 0;
    double before_p95 = -1,after_p95 = -1;
    std::optional<AnchorExample> example;
    std::optional<AnchorExample> regression;
};
AnchorReplay verify_anchors(const fs::path &root,const Table &sources,const Table &claims,
                            const std::map<std::size_t,Axes> &new_pose,const Lens &new_lens) {
    const auto baseline = root.parent_path();
    const auto prior_lens = optical_model(baseline/"metrics.json");
    if (new_lens.fitted_shape && !new_lens.joint_profile)
        require(new_lens.shift.x == prior_lens.shift.x && new_lens.shift.y == prior_lens.shift.y,
                "Outer radial refinement moved the frozen optical centre");
    std::map<std::size_t,Axes> old_pose;
    for (const auto &row : csv(baseline/"poses.csv",10))
        require(old_pose.emplace(index(row[0]),rotation(row)).second,"Duplicate original fisheye pose");
    require(!old_pose.empty() && old_pose.size() == new_pose.size() &&
                std::ranges::all_of(old_pose,[&](const auto &row){return new_pose.contains(row.first);}) &&
                old_pose.begin()->second==new_pose.at(old_pose.begin()->first) &&
                csv(baseline/"sources.csv",6) == sources && csv(baseline/"claims.csv",10) == claims,
            "Original refit changed its input claims, active cameras or reference gauge");
    if (new_lens.profile && !new_lens.joint_profile)
        require(old_pose==new_pose,"A radial profile changed its fixed camera rotations");
    std::map<std::size_t,std::vector<std::string>> heldout;
    for (auto &row : csv(baseline/"original-anchors.csv",12))
        if (row[3] == "1" && row[10] == "1") {
            const auto id = index(row[0]);
            require(claims.at(id)[7] == "1" && heldout.emplace(id,std::move(row)).second,
                    "Unexpected native anchor entered held-out validation");
        }
    AnchorReplay result;
    std::vector<double> old_error,new_error;
    for (const auto &row : csv(root/"fixed-original-anchors.csv",5)) {
        const auto id = index(row[0]),a = index(row[1]),b = index(row[2]);
        const auto &native = heldout.at(id);
        require(index(native[1]) == a && index(native[2]) == b,"Fixed native anchor changed its frames");
        const Point2d p{number(native[4]),number(native[5])},q{number(native[8]),number(native[9])};
        const auto ga = grid(sources.at(a)),gb = grid(sources.at(b));
        const auto score = [&](const auto &poses,const Lens &lens) {
            const auto u = transfer(p,poses.at(a),poses.at(b),ga,gb,lens),
                       v = transfer(q,poses.at(b),poses.at(a),gb,ga,lens);
            return u && v ? std::max(std::hypot(u->x-q.x,u->y-q.y),std::hypot(v->x-p.x,v->y-p.y)) : -1.;
        };
        const auto before = score(old_pose,prior_lens),after = score(new_pose,new_lens);
        require(std::abs(before-number(row[3])) < 1e-8 && std::abs(after-number(row[4])) < 1e-8,
                "Archived fisheye error differs from independent original-coordinate replay");
        ++result.checked;
        result.previously_measurable += before >= 0.;
        result.before += before >= 0 && before <= 2;
        result.after += after >= 0 && after <= 2;
        result.lost += before >= 0 && before <= 2 && (after < 0 || after > 2);
        if (before >= 0 && after >= 0) {
            old_error.push_back(before);
            new_error.push_back(after);
        }
        const bool gain = before > 2 && after >= 0 && after <= 2 &&
            (!result.example || before-after > result.example->before-result.example->after);
        const bool loss = before >= 0 && before <= 2 && after > 2 &&
            (!result.regression || after-before > result.regression->after-result.regression->before);
        if (gain || loss) {
            const auto u = transfer(p,old_pose.at(a),old_pose.at(b),ga,gb,prior_lens);
            const auto v = transfer(p,new_pose.at(a),new_pose.at(b),ga,gb,new_lens);
            if (u && v)
                (gain ? result.example : result.regression) = AnchorExample{id,a,b,q,*u,*v,before,after};
        }
        heldout.erase(id);
    }
    require(heldout.empty(),"Fixed original replay omitted a held-out native observation");
    result.common = old_error.size();
    if (result.common) {
        const auto k = (result.common-1)*95/100;
        std::nth_element(old_error.begin(),old_error.begin()+k,old_error.end());
        std::nth_element(new_error.begin(),new_error.begin()+k,new_error.end());
        result.before_p95 = old_error[k];
        result.after_p95 = new_error[k];
    }
    return result;
}
int verify_view_consistency(const fs::path &root,const fs::path &ledger,const Table &sources,const Table &claims,
                            const std::map<std::size_t,Axes> &poses,const Lens &lens) {
    require(!lens.fitted_shift && !lens.fitted_shape,"View consistency must be replayed on the training-only rig");
    const auto base = root.filename() == "refit" ? root.parent_path() : root;
    const auto n = sources.size();
    const auto report = csv(ledger/"views.csv",8);
    require(report.size() == n,"View-consistency census changed the camera inventory");
    std::vector<std::array<std::vector<double>,2>> edge(n*n);
    for (const auto &r : csv(base/"original-anchors.csv",12,2'000'000)) {
        if (r[10] != "1")
            continue;
        const auto a = index(r[1]), b = index(r[2]);
        const auto &claim = claims.at(index(r[0]));
        require(a < b && b < n && r[1] == claim[1] && r[2] == claim[2] && r[3] == claim[7],
                "View-consistency anchor changed its camera pair or split");
        const auto ga = grid(sources[a]),gb = grid(sources[b]);
        const Point2d p{number(r[4]),number(r[5])},q{number(r[8]),number(r[9])};
        const auto x = transfer(p,poses.at(a),poses.at(b),ga,gb,lens);
        const auto y = transfer(q,poses.at(b),poses.at(a),gb,ga,lens);
        require(r[3] == "0" || r[3] == "1","Invalid original evidence split");
        edge[a*n+b][r[3] == "1"].push_back(x && y ?
            std::max(std::hypot(x->x-q.x,x->y-q.y),std::hypot(y->x-p.x,y->y-p.y)) :
            std::numeric_limits<double>::infinity());
    }
    std::vector<std::array<std::vector<double>,2>> by_camera(n);
    std::vector<std::array<std::size_t,2>> counts(n);
    for (std::size_t a = 0; a < n; ++a)
        for (std::size_t b = a+1; b < n; ++b) {
            auto &pair = edge[a*n+b];
            if (pair[0].size() < 8)
                continue;
            for (std::size_t k = 0; k < pair.size(); ++k) {
                auto &errors = pair[k];
                if (errors.size() < 2)
                    continue;
                std::ranges::sort(errors);
                for (const auto f : {a,b}) {
                    by_camera[f][k].push_back(errors[(errors.size()-1)/2]);
                    counts[f][k] += errors.size();
                }
            }
        }
    std::array<std::vector<std::pair<double,int>>,2> rank;
    for (std::size_t f = 0; f < n; ++f) {
        require(index(report[f][0]) == f && report[f][1] == sources[f][5],"View-consistency camera hash changed");
        for (std::size_t k = 0; k < rank.size(); ++k) {
            auto &errors = by_camera[f][k];
            const auto col = 2+3*k;
            require(index(report[f][col]) == errors.size() && index(report[f][col+1]) == counts[f][k],
                    "View-consistency evidence uses a different set of peer links");
            std::ranges::sort(errors);
            const auto value = errors.size() >= 2 && counts[f][k] >= 8 ? errors[(errors.size()-1)/2] : -1.;
            require(std::abs(number(report[f][col+2])-(std::isfinite(value) ? value : -1.)) <= 1e-8,
                    "View-consistency error differs from independent original-coordinate replay");
            if (value >= 0 && std::isfinite(value))
                rank[k].emplace_back(value,int(f));
        }
    }
    const auto winner = [](auto &rows) {
        std::ranges::sort(rows,std::greater{});
        return rows.size() >= 4 && rows[0].first-rows[1].first >= 2 ? rows[0].second : -1;
    };
    const auto train = winner(rank[0]),hold = winner(rank[1]);
    const auto chosen = train == hold ? train : -1;
    const auto meta = metadata(ledger/"metrics.json");
    require(number(metadata_field(meta,"training_outlier")) == train &&
                number(metadata_field(meta,"confirmed_outlier")) == chosen,
            "Published isolation decision differs from original-coordinate replay");
    const auto path = ledger/"retained-frames.csv";
    require(fs::exists(path) == (chosen >= 0),"Missing or unapproved retained frame list");
    if (chosen >= 0) {
        const auto retained = csv(path,2);
        require(retained.size()+1 == n,"Retained candidate excluded extra sources");
        for (std::size_t i = 0; i < retained.size(); ++i)
            require(index(retained[i][0]) == i && index(retained[i][1]) == i+(i >= std::size_t(chosen)),
                    "Retained candidate did not isolate the measured frame");
    }
    return chosen;
}
struct OpticalRefinementReplay { std::size_t prior = 0,gained = 0,lost = 0; bool selected = false; };
RgbImage read_profile_photo(std::size_t frame,const Table &sources,std::span<char *> originals) {
    const auto &id=sources.at(frame);
    auto im=read_rgb8(originals[frame],maximum_resampling_source_pixels);
    require(im.width==index(id[1]) && im.height==index(id[2]) &&
                rgb8_fingerprint(im,maximum_resampling_source_pixels)==std::stoull(id[5]),
            "Profile replay was given a different original");
    return im;
}
std::size_t verify_rectilinear_anchor_ledger(const fs::path &path,const Table &sources,const Table &claims,
        const std::map<std::size_t,Axes> &poses,const Lens &lens,std::span<char *> originals) {
    using Pair=std::pair<std::size_t,std::size_t>;
    const auto rows=csv(path,12,4'000'000);
    std::map<Pair,std::vector<const std::vector<std::string> *>> pairs;
    std::set<std::size_t> seen;
    for (const auto &r:rows) {
        const auto id=index(r[0]),first=index(r[1]),second=index(r[2]);
        const auto &c=claims.at(id);
        require(seen.insert(id).second && first<second && poses.contains(first) && poses.contains(second) &&
                    index(c[0])==id && index(c[1])==first && index(c[2])==second && c[7]==r[3] && index(r[10])<=1,
                "Rectilinear native anchor changed its cameras or evidence split");
        pairs[{first,second}].push_back(&r);
    }

    constexpr double roundoff_pixels=1e-8;
    const auto table=panorama::detail::native_fisheye::linear_table();
    std::size_t measured=0;
    for (const auto &[pair,records]:pairs) {
        const auto [a,b]=pair;
        const auto first=read_profile_photo(a,sources,originals),second=read_profile_photo(b,sources,originals);
        const auto ga=grid(sources[a]),gb=grid(sources[b]);
        const auto map=[&](Grid from,Grid to,const Axes &from_pose,const Axes &to_pose) {
            const auto sensor=[&](Grid g) {
                const auto side=std::min(g.work_w,g.work_h);
                return FisheyeSensor({std::size_t(g.work_w),std::size_t(g.work_h)},lens.focal*side,
                                     FisheyeProjection::rectilinear,0.,{lens.shift.x*side,lens.shift.y*side});
            };
            const auto transform=[](Grid g) {
                const auto x=g.width/g.work_w,y=g.height/g.work_h;
                return Homography{1/x,0,.5/x-.5,0,1/y,.5/y-.5,0,0,1};
            };
            const auto to_work=transform(from),to_original=*invert_homography(transform(to));
            return NativeCoordinateMap([=,source=sensor(from),target=sensor(to)](Point2d p)
                    -> std::optional<Point2d> {
                const auto sample=project(to_work,p);
                const auto ray=sample ? source.direction(*sample) : std::nullopt;
                if (!ray)
                    return std::nullopt;
                // Keep the renderer's product order. A subpixel optimization can
                // take a different branch after a rounding change in its camera map.
                const auto rotate=[](const Axes &pose,Direction3d p,bool transpose) {
                    const auto at=[&](std::size_t i,std::size_t j){return transpose ? pose[i][j] : pose[j][i];};
                    return Direction3d{at(0,0)*p.x+at(0,1)*p.y+at(0,2)*p.z,
                                       at(1,0)*p.x+at(1,1)*p.y+at(1,2)*p.z,
                                       at(2,0)*p.x+at(2,1)*p.y+at(2,2)*p.z};
                };
                const auto q=target.coordinate(rotate(to_pose,rotate(from_pose,*ray,false),true));
                return q ? project(to_original,*q) : std::nullopt;
            });
        };
        const auto forward=map(ga,gb,poses.at(a),poses.at(b)),backward=map(gb,ga,poses.at(b),poses.at(a));
        for (const auto *record:records) {
            const auto &r=*record;
            const auto &c=claims.at(index(r[0]));
            const Point2d p{(number(c[3])+.5)*ga.width/ga.work_w-.5,(number(c[4])+.5)*ga.height/ga.work_h-.5};
            const Point2d q{(number(c[5])+.5)*gb.width/gb.work_w-.5,(number(c[6])+.5)*gb.height/gb.work_h-.5};
            require(std::hypot(p.x-number(r[4]),p.y-number(r[5]))<=roundoff_pixels &&
                        std::hypot(q.x-number(r[6]),q.y-number(r[7]))<=roundoff_pixels,
                    "Rectilinear native anchor moved its original measurement window");
            if (r[10]!="1")
                continue;
            const PointPair recorded{{number(r[4]),number(r[5])},{number(r[6]),number(r[7])}};
            const auto replay=panorama::detail::native_fisheye::remeasure_anchor(first,second,recorded,forward,backward,table);
            if (!replay.matched || replay.status!=r[11] ||
                std::hypot(replay.matched->x-number(r[8]),replay.matched->y-number(r[9]))>roundoff_pixels)
                throw std::runtime_error("Rectilinear native anchor "+r[0]+" does not replay on the original JPEG");
            ++measured;
        }
    }
    return measured;
}

std::vector<std::uint8_t> verify_boundary_seam_anchors(std::span<const DisplaySeamEdge> edges,
        const SeamProjectionEvidence &seams,const Table &sources,std::span<char *> originals,
        std::span<const CalibratedRayCamera> cameras,std::span<const Vector> rays) {
    std::vector<std::uint8_t> locked(rays.size(),1);
    std::map<std::pair<std::size_t,std::size_t>,std::vector<DisplaySeamEdge>> pairs;
    const auto owner=[&](std::size_t p){return seams.sources.pixels[3*p+1];};
    for (const auto &[p,q]:edges) {
        const auto f=owner(p),g=owner(q);
        if (f && g && f!=g && seams.rgba.get()[4*p+3]==255 && seams.rgba.get()[4*q+3]==255) {
            const auto a=std::size_t(f-1),b=std::size_t(g-1);
            if (a<b) pairs[{a,b}].emplace_back(p,q);
            else pairs[{b,a}].emplace_back(q,p);
        }
    }
    using namespace panorama::detail::native_fisheye;
    const auto table=linear_table();
    const auto config=patch_config();
    const auto sound=[&](const NativeTrial &trial){
        return trial.matched && trial.drift>=0 && trial.drift<=config.maximum_p95_drift;
    };
    for (const auto &[pair,steps]:pairs) {
        const auto [a,b]=pair;
        if (!cameras[a].direction || !cameras[b].direction)
            continue;
        const auto left=read_profile_photo(a,sources,originals),right=read_profile_photo(b,sources,originals);
        const NativeCoordinateMap forward=[&](Point2d p) {
            const auto ray=cameras[a].direction(p);
            return ray ? cameras[b].coordinate(*ray) : std::nullopt;
        };
        const NativeCoordinateMap reverse=[&](Point2d p) {
            const auto ray=cameras[b].direction(p);
            return ray ? cameras[a].coordinate(*ray) : std::nullopt;
        };
        for (const auto &[p,q]:steps) {
            const auto u=rays[p],v=rays[q];
            const auto p_native=cameras[a].coordinate({u[0],u[1],u[2]});
            const auto q_native=cameras[b].coordinate({v[0],v[1],v[2]});
            if (p_native && q_native &&
                sound(audit_patch(left,right,*p_native,forward,reverse,table,config)) &&
                sound(audit_patch(right,left,*q_native,reverse,forward,table,config)))
                locked[p]=locked[q]=0;
        }
    }
    return locked;
}

bool inside_profile_photo(const RgbImage &im,Point2d p) {
    return p.x>=0 && p.y>=0 && p.x<=im.width-1 && p.y<=im.height-1;
}
void verify_split_seams(SeamReplay &replay,const SeamProjectionEvidence &seams,
                        const SeamSamples &samples,const LensApertureEvidence &aperture,
                        const Table &sources,const std::map<std::size_t,Axes> &poses,const Lens &lens,
                        std::span<char *> originals,std::size_t width,std::size_t height,bool measured_conflicts=false,
                        std::span<const std::uint8_t> encoded={}) {
    using Pair=std::pair<std::size_t,std::size_t>;
    std::map<Pair,std::vector<Pair>> pairs;
    const auto owner=[&](std::size_t p){return std::size_t(seams.sources.pixels[3*p+1]-1);};
    const auto &queries=measured_conflicts ? replay.observed_conflicts : replay.unresolved;
    for (const auto &[a,b]:queries) {
        const auto f=owner(a),g=owner(b);
        pairs[{std::min(f,g),std::max(f,g)}].emplace_back(a,b);
    }
    constexpr int subdivisions=256;
    const auto area=width*height;
    require(encoded.empty() || (!measured_conflicts && encoded.size()==4*area),
            "Wrong encoded split seam raster");
    for (const auto &[camera,edges]:pairs) {
        const std::array frame{camera.first,camera.second};
        const std::array grids{grid(sources.at(frame[0])),grid(sources.at(frame[1]))};
        const std::array apertures{recorded_aperture(aperture,frame[0],grids[0]),
                                   recorded_aperture(aperture,frame[1],grids[1])};
        if (!apertures[0] || !apertures[1])
            continue;
        const std::array images{read_profile_photo(frame[0],sources,originals),
                                read_profile_photo(frame[1],sources,originals)};
        const std::array basis{poses.at(frame[0]),poses.at(frame[1])};
        for (const auto &[a,b]:edges) {
            if (!encoded.empty() && (encoded[4*a+3]!=255 || encoded[4*b+3]!=255))
                continue;
            const auto first=owner(a)==frame[0] ? 0U : 1U,second=1U-first;
            const bool longitude=a/width==b/width;
            const double x=double(a%width)+(longitude ? .5 : 0.);
            const double y=double(a/width)+(longitude ? 0. : .5);
            const auto covers=[&](std::size_t camera,int split,bool prefix) {
                const auto t=double(split)/subdivisions;
                const auto mid=prefix ? (t-1)*.5 : t*.5;
                const auto half=prefix ? t*.5 : (1-t)*.5;
                return witnessed_seam_segment(images[camera],*apertures[camera],basis[camera],
                                              grids[camera],lens,x,y,longitude,width,height,mid,half);
            };
            const auto reach=[&](std::size_t camera,bool prefix) {
                int known=0,bound=subdivisions;
                while (bound-known>1) {
                    const auto probe=(known+bound)/2;
                    if (covers(camera,prefix ? probe : subdivisions-probe,prefix))
                        known=probe;
                    else
                        bound=probe;
                }
                return known;
            };
            const auto right=reach(first,true),left=subdivisions-reach(second,false);
            if (left>right)
                continue;
            const auto gained=[&](std::size_t camera,Vector raw) {
                const auto &gain=*seams.gains.at(frame[camera]);
                for (std::size_t c=0;c<raw.size();++c)
                    raw[c]*=gain[c];
                return raw;
            };
            const auto ca=gained(first,samples[frame[first]*area+a].linear);
            const auto cb=gained(second,samples[frame[second]*area+b].linear);
            const auto decoded=[&](std::size_t p) {
                const auto *value=encoded.data()+4*p;
                return Vector{srgb_to_linear(value[0]/255.),srgb_to_linear(value[1]/255.),
                              srgb_to_linear(value[2]/255.)};
            };
            const auto display_a=encoded.empty()?ca:decoded(a),display_b=encoded.empty()?cb:decoded(b);
            std::optional<panorama::fisheye_cli::SeamWitness> witness;
            struct SharedPoint {Vector first,second;Point2d p,q;};
            const auto both=[&](int split) -> std::optional<SharedPoint> {
                const auto shift=double(split)/subdivisions-.5;
                const auto ray=rim_direction(x+(longitude ? shift:0),y+(longitude ? 0:shift),width,height);
                const auto p=project_ray(local(basis[first],ray),grids[first],lens);
                const auto q=project_ray(local(basis[second],ray),grids[second],lens);
                if (!p || !q || !inside_profile_photo(images[first],*p) || !inside_profile_photo(images[second],*q))
                    return {};
                return SharedPoint{gained(first,linear_sample(images[first],p->x,p->y)),
                                   gained(second,linear_sample(images[second],q->x,q->y)),*p,*q};
            };
            std::vector<int> sites;
            // A measured conflict requires original observations on both
            // shoulders of the split. Checking a single crossing can match
            // different features with the same colour.
            constexpr int shoulder=subdivisions/16;
            if (measured_conflicts) {
                for (int split=left+shoulder;split<=right-shoulder;split+=shoulder)
                    sites.push_back(split);
            } else {
                sites={(left+right)/2,left,right};
            }
            std::optional<panorama::fisheye_cli::SubpixelSeamWitness> measured;
            for (const auto split:sites) {
                const int extent=measured_conflicts ? shoulder : 0;
                if (!covers(first,split+extent,true) || !covers(second,split-extent,false))
                    continue;
                const auto sample=both(split);
                if (!sample)
                    continue;
                const auto &[m,n,p,q]=*sample;
                double shoulder_gap=0,gradient_error=0;
                if (measured_conflicts) {
                    const auto lo=both(split-shoulder),hi=both(split+shoulder);
                    if (!lo || !hi)
                        continue;
                    const auto agreement=reference_edge_agreement(lo->first,hi->first,lo->second,hi->second);
                    if (!agreement)
                        continue;
                    shoulder_gap=agreement->first;
                    gradient_error=agreement->second;
                }
                const auto t=double(split)/subdivisions;
                double gap=0.;
                for (std::size_t c=0;c<ca.size();++c)
                    gap=std::max(gap,std::abs(m[c]-n[c]));
                const auto excess=std::max(split_seam_excess(ca,cb,ca,cb,m,n),
                                           split_seam_excess(display_a,display_b,ca,cb,m,n));
                gap=std::max(gap,shoulder_gap);
                if (gap<=.06 && excess<=.06 && (!witness || gap<witness->colour_gap)) {
                    witness=panorama::fisheye_cli::SeamWitness{a,b,frame[first],frame[second],t,gap,excess};
                    if (measured_conflicts) {
                        panorama::fisheye_cli::SubpixelSeamWitness report{
                            *witness,{p.x,p.y},{q.x,q.y},{},{},gradient_error};
                        report.split_samples=std::array{m,n};
                        std::copy_n(seams.rgba.get()+4*a,3,report.first_rgb.begin());
                        std::copy_n(seams.rgba.get()+4*b,3,report.second_rgb.begin());
                        // The colour-corrected path counts jumps in decoded
                        // PNG RGB. Check the same edge in that representation.
                        const auto &point_b=samples[frame[first]*area+b];
                        const auto &point_a=samples[frame[second]*area+a];
                        const auto same_first=point_b.validity==1 ? gained(first,point_b.linear) : ca;
                        const auto same_second=point_a.validity==1 ? gained(second,point_a.linear) : cb;
                        for (std::size_t c=0;c<ca.size();++c) {
                            const auto gradient=std::max(std::abs(ca[c]-same_first[c]),std::abs(cb[c]-same_second[c]));
                            report.encoded_conflict|=std::abs(srgb_to_linear(report.first_rgb[c]/255.)-
                                srgb_to_linear(report.second_rgb[c]/255.))-gradient>.06;
                        }
                        measured=report;
                    }
                }
            }
            if (measured)
                replay.subpixel_conflict_witnesses.push_back(*measured);
            else if (witness)
                replay.witnesses.push_back(*witness);
        }
    }
    if (measured_conflicts)
        std::ranges::sort(replay.subpixel_conflict_witnesses,{},[](const auto &w){return Pair{w.edge.from,w.edge.to};});
    else
        std::ranges::sort(replay.witnesses,{},[](const auto &edge){return Pair{edge.from,edge.to};});
}
double profile_rgb_gap(const RgbImage &source,Point2d p,const RgbImage &target,Point2d q) {
    const auto a=linear_sample(source,p.x,p.y),b=linear_sample(target,q.x,q.y);
    return std::max({std::abs(a[0]-b[0]),std::abs(a[1]-b[1]),std::abs(a[2]-b[2])});
}
void verify_training_profile(const fs::path &parent,const Table &sources,const Table &training,
                             const std::map<std::size_t,Axes> &poses,const Lens &lens,
                             std::span<char *> originals) {
    const auto report=csv(parent/"profile-training-guard.csv",7,4096);
    require(report.size()==8,"Profile backtracking changed the trial budget");
    const std::vector<std::string> *selected=nullptr;
    for (std::size_t i=0;i<report.size();++i) {
        const auto &r=report[i];
        require(number(r[0])==std::ldexp(1.,-int(i)),"Profile backtracking fractions changed");
        const bool admissible=index(r[1])>0 && index(r[2])==0 && index(r[3])==0 &&
                              number(r[4])>=0 && number(r[5])>=0 && number(r[5])<number(r[4]);
        require(index(r[6])==std::size_t(admissible && !selected),"Profile backtracking skipped its first valid trial");
        if (r[6]=="1")
            selected=&r;
    }
    require(selected!=nullptr,"Rendered profile has no guarded training trial");
    const auto old=optical_model(parent/"metrics.json");
    std::array<double,2> errors{};
    std::size_t qualified=0;
    std::pair<std::size_t,std::size_t> loaded{originals.size(),originals.size()};
    RgbImage source,target;
    for (const auto &r:training) {
        const auto a=index(r[0]),b=index(r[1]);
        if (loaded!=std::pair{a,b}) {
            source=read_profile_photo(a,sources,originals);
            target=read_profile_photo(b,sources,originals);
            loaded={a,b};
        }
        const Point2d p{number(r[2]),number(r[3])},q{number(r[4]),number(r[5])};
        require(inside_profile_photo(source,p) && inside_profile_photo(target,q),
                "Profile training point is outside the original");
        const auto ga=grid(sources[a]),gb=grid(sources[b]);
        const auto measure=[&](const Lens &model) {
            const auto u=transfer(p,poses.at(a),poses.at(b),ga,gb,model);
            const auto v=transfer(q,poses.at(b),poses.at(a),gb,ga,model);
            require(u && v,"Training transfer disappeared for the guarded profile");
            const double error=std::max(std::hypot(u->x-q.x,u->y-q.y),std::hypot(v->x-p.x,v->y-p.y));
            double colour=std::numeric_limits<double>::infinity();
            if (inside_profile_photo(target,*u) &&
                std::max(std::abs(u->x-q.x),std::abs(u->y-q.y))<=fisheye_original_crop_radius-1)
                colour=profile_rgb_gap(source,p,target,*u);
            return std::pair{error,colour};
        };
        const auto [before,prior_rgb]=measure(old);
        const auto [after,next_rgb]=measure(lens);
        errors[0]+=before;
        errors[1]+=after;
        if (before<=2) {
            require(after<=2,"Guarded profile lost a confirmed training transfer");
            if (prior_rgb<=.06) {
                require(next_rgb<=.06,"Guarded profile lost a confirmed training RGB sample");
                ++qualified;
            }
        }
    }
    require(qualified==index((*selected)[1]) && std::abs(errors[0]-number((*selected)[4]))<1e-8 &&
                std::abs(errors[1]-number((*selected)[5]))<1e-8,
            "Profile backtracking score differs from independent original replay");
}
std::size_t verify_profile_isolation(const fs::path &root,const Table &sources,const Table &rgb,
                                   const std::map<std::size_t,Axes> &poses,const Lens &lens,
                                   std::span<char *> originals) {
    const auto parent=root.parent_path();
    const auto anchors=csv(parent/"original-anchors.csv",12);
    const auto subset=csv(parent/"profile-training.csv",8);
    using Key=std::array<std::string,8>;
    std::set<Key> training_ledger;
    for (const auto &r:anchors)
        if (r[3]=="0" && r[10]=="1")
            training_ledger.insert({r[1],r[2],r[4],r[5],r[8],r[9],r[6],r[7]});
    std::vector<std::vector<Point2d>> windows(sources.size());
    for (const auto &r:subset) {
        require(training_ledger.contains({r[0],r[1],r[2],r[3],r[4],r[5],r[6],r[7]}),
                "Profile training is not a subset of the original measurements");
        const auto a=index(r[0]),b=index(r[1]);
        require(a<b && b<sources.size() && poses.contains(a) && poses.contains(b),
                "Profile training changed its camera pair");
        windows[a].push_back({number(r[2]),number(r[3])});
        windows[b].push_back({number(r[4]),number(r[5])});
        windows[b].push_back({number(r[6]),number(r[7])});
    }
    if (lens.training_guard)
        verify_training_profile(parent,sources,subset,poses,lens,originals);
    const auto overlaps=[&](std::size_t f,Point2d p) {
        return std::ranges::any_of(windows.at(f),[&](Point2d q) {
            return std::max(std::abs(p.x-q.x),std::abs(p.y-q.y))<=2*fisheye_original_crop_radius+1;
        });
    };
    // Bearing refits protect the previous observations and use a second,
    // spatially disjoint ledger for independent admission.
    for (const auto &r:anchors)
        if (!lens.bearing_profile && r[3]=="1" && r[10]=="1")
            require(!overlaps(index(r[1]),{number(r[4]),number(r[5])}) &&
                        !overlaps(index(r[2]),{number(r[6]),number(r[7])}) &&
                        !overlaps(index(r[2]),{number(r[8]),number(r[9])}),
                    "A geometric holdout touches an original training window");
    const auto old=optical_model(parent/"metrics.json");
    const auto prior=csv(parent/"original-rgb.csv",9);
    std::map<std::size_t,Axes> old_poses;
    for (const auto &row:csv(parent/"poses.csv",10))
        require(old_poses.emplace(index(row[0]),rotation(row)).second,"Duplicate prior profile pose");
    require(prior.size()==rgb.size(),"Profile replay changed the RGB audit count");
    std::size_t count=0;
    std::pair<std::size_t,std::size_t> loaded{originals.size(),originals.size()};
    RgbImage source,target;
    for (std::size_t i=0;i<rgb.size();++i) {
        const auto &r=rgb[i];
        const auto a=index(r[0]),b=index(r[1]);
        require(std::equal(r.begin(),r.begin()+5,prior[i].begin()),"Profile replay moved a holdout RGB query");
        const Point2d p{number(r[3]),number(r[4])};
        const auto ga=grid(sources.at(a)),gb=grid(sources.at(b));
        const auto q=transfer(p,poses.at(a),poses.at(b),ga,gb,lens);
        if (!lens.bearing_profile)
            count+=overlaps(a,p) || (q && overlaps(b,*q));
        if (loaded!=std::pair{a,b}) {
            source=read_profile_photo(a,sources,originals);
            target=read_profile_photo(b,sources,originals);
            loaded={a,b};
        }
        const auto measured=[&](std::optional<Point2d> target_point) {
            return target_point && inside_profile_photo(source,p) && inside_profile_photo(target,*target_point)
                ? profile_rgb_gap(source,p,target,*target_point) : -1.;
        };
        const auto baseline=transfer(p,old_poses.at(a),old_poses.at(b),ga,gb,old);
        require(std::abs(measured(baseline)-number(prior[i][6]))<1e-8 &&
                    std::abs(measured(q)-number(r[6]))<1e-8,
                "Profile held-out RGB ledger differs from independent original replay");
        if (lens.bearing_profile && prior[i][7]=="1") {
            using namespace panorama::detail::native_fisheye;
            const NativeCoordinateMap frozen=[&](Point2d point) {
                return transfer(point,old_poses.at(a),old_poses.at(b),ga,gb,old);
            },forward=[&](Point2d point) {
                return transfer(point,poses.at(a),poses.at(b),ga,gb,lens);
            },backward=[&](Point2d point) {
                return transfer(point,poses.at(b),poses.at(a),gb,ga,lens);
            };
            require(r[7]=="1" && audit_patch(source,target,p,forward,backward,linear_table(),patch_config(),&frozen).pass,
                    "Bearing profile lost a previously verified original RGB window");
        }
    }
    if (lens.bearing_profile) {
        using namespace panorama::detail::native_fisheye;
        const auto witnesses=csv(parent/"independent.csv",6,4'000'000);
        std::ifstream decision(parent/"selection.json");
        std::string line;
        require(bool(std::getline(decision,line)) && witnesses.size()==index(metadata_field(line,"independent_windows")),
                "Bearing validation lost its original witness census");
        const auto table=linear_table();
        std::set<std::tuple<std::size_t,std::size_t,double,double>> seen;
        std::size_t gained=0;
        for (const auto &r:witnesses) {
            const auto a=index(r[0]),b=index(r[1]);
            const Point2d p{number(r[2]),number(r[3])};
            require(a!=b && poses.contains(a) && poses.contains(b) && seen.emplace(a,b,p.x,p.y).second,
                    "Bearing validation repeated or moved a witness to an unlocated camera");
            if (loaded!=std::pair{a,b}) {
                source=read_profile_photo(a,sources,originals);
                target=read_profile_photo(b,sources,originals);
                loaded={a,b};
            }
            const auto ga=grid(sources.at(a)),gb=grid(sources.at(b));
            const NativeCoordinateMap before=[&](Point2d q) {
                return transfer(q,old_poses.at(a),old_poses.at(b),ga,gb,old);
            },before_reverse=[&](Point2d q) {
                return transfer(q,old_poses.at(b),old_poses.at(a),gb,ga,old);
            },after=[&](Point2d q) {
                return transfer(q,poses.at(a),poses.at(b),ga,gb,lens);
            },after_reverse=[&](Point2d q) {
                return transfer(q,poses.at(b),poses.at(a),gb,ga,lens);
            };
            const auto baseline=before(p),candidate=after(p);
            const FisheyeAcquiredAperture available{target.width,target.height,{}};
            require(baseline && available.contains_interpolation_taps(*baseline) && !overlaps(a,p) &&
                        !overlaps(b,*baseline),"Bearing self-check touched an original training footprint");
            const bool before_pass=audit_patch(source,target,p,before,before_reverse,table,patch_config()).pass;
            const bool after_pass=candidate && available.contains_interpolation_taps(*candidate) && !overlaps(b,*candidate) &&
                audit_patch(source,target,p,after,after_reverse,table,patch_config(),&before).pass;
            require(index(r[4])==std::size_t(before_pass) && index(r[5])==std::size_t(after_pass) &&
                        (!before_pass || after_pass),"Bearing evidence lost a fixed source observation");
            gained+=!before_pass && after_pass;
        }
        require(gained && gained==index(metadata_field(line,"independent_gained")),
                "Bearing profile did not improve an independent source window");
    }
    return count;
}
OpticalRefinementReplay verify_optical_selection(const fs::path &root,const Table &after,const AnchorReplay &anchors,
                                                 std::optional<std::size_t> profile_overlaps={},bool bearing_profile=false) {
    const auto parent = root.parent_path();
    const auto before = csv(parent/"original-rgb.csv",9);
    require(before.size() == after.size(),"Optical refinement changed the original RGB audit count");
    OpticalRefinementReplay out;
    for (std::size_t i = 0; i < before.size(); ++i) {
        const auto &a = before[i], &b = after[i];
        require(std::equal(a.begin(),a.begin()+5,b.begin()),"Optical refinement moved a fixed original RGB query");
        out.prior += a[7] == "1";
        out.gained += a[7] == "0" && b[7] == "1";
        out.lost += a[7] == "1" && b[7] == "0";
    }
    const auto decision = parent/"selection.json";
    require(fs::file_size(decision) < 4096,"Optical refinement record exceeded the metadata budget");
    std::ifstream f(decision);
    std::string line;
    require(bool(std::getline(f,line)),"Missing optical refinement decision");
    std::smatch fields;
    const std::regex selection(R"re("selected_for_aperture_and_plane_diagnostics":(true|false))re");
    require(std::regex_search(line,fields,selection),"Optical refinement selection is malformed");
    out.selected = fields[1] == "true";
    const auto required_common=bearing_profile ? anchors.previously_measurable : anchors.checked;
    bool nonregression = !out.lost && !anchors.lost && anchors.common == required_common &&
                               anchors.before_p95 >= 0 && anchors.after_p95 <= anchors.before_p95 &&
                               (bearing_profile ||
                                (profile_overlaps ? anchors.after>anchors.before : out.gained!=0) ||
                                anchors.after_p95 < anchors.before_p95);
    if (bearing_profile)
        nonregression &= required_common>=GeometryConfig{}.minimum_inliers;
    if (profile_overlaps) {
        if (!bearing_profile)
            require(*profile_overlaps==index(metadata_field(line,"overlapping_rgb_windows")),
                    "Profile holdout overlap count did not replay");
        nonregression &= !*profile_overlaps && anchors.checked>=GeometryConfig{}.minimum_inliers;
    }
    require(out.selected == nonregression,"Optical refinement bypassed the frozen original guard");
    return out;
}
struct SupplementalReplay {
    std::size_t training = 0, prior_rgb = 0, gained = 0, lost = 0, overlaps = 0;
};
SupplementalReplay verify_supplemental(const fs::path &root,const Table &sources,const Table &claims,
                                      const Table &after,const std::map<std::size_t,Axes> &poses,const Lens &lens) {
    const auto prior = root.parent_path();
    const auto previous_lens = optical_model(prior/"metrics.json");
    std::map<std::size_t,Axes> previous_poses;
    for (const auto &r : csv(prior/"poses.csv",10))
        require(previous_poses.emplace(index(r[0]),rotation(r)).second,"Duplicate prior pose in supplemental review");
    require(previous_poses.size() == poses.size(),"Supplemental review changed the ring members");
    std::vector<std::vector<Point2d>> frozen(sources.size()),training(sources.size());
    const auto acquire = [](Point2d p,Grid g) {
        return Point2d{(p.x+.5)*g.width/g.work_w-.5,(p.y+.5)*g.height/g.work_h-.5};
    };
    for (const auto &r : claims) {
        if (r[7] != "1")
            continue;
        const auto a = index(r[1]),b = index(r[2]);
        const auto ga = grid(sources.at(a)),gb = grid(sources.at(b));
        const auto p = acquire({number(r[3]),number(r[4])},ga);
        frozen[a].push_back(p);
        frozen[b].push_back(acquire({number(r[5]),number(r[6])},gb));
        if (previous_poses.contains(a) && previous_poses.contains(b))
            if (const auto q = transfer(p,previous_poses.at(a),previous_poses.at(b),ga,gb,previous_lens))
                frozen[b].push_back(*q);
    }
    for (const auto &r : csv(prior/"original-anchors.csv",12))
        if (r[3] == "1" && r[10] == "1")
            frozen.at(index(r[2])).push_back({number(r[8]),number(r[9])});
    const auto overlaps = [](Point2d p,std::span<const Point2d> points) {
        return std::ranges::any_of(points,[&](Point2d q) {
            return std::abs(p.x-q.x) <= 129 && std::abs(p.y-q.y) <= 129;
        });
    };
    SupplementalReplay result;
    std::set<std::size_t> ids;
    for (const auto &r : csv(prior/"supplemental-anchors.csv",10)) {
        if (r[9] != "training_anchor")
            continue;
        const auto a = index(r[1]),b = index(r[2]);
        require(ids.insert(index(r[0])).second && previous_poses.contains(a) && previous_poses.contains(b),
                "Supplemental fitting point used an unavailable image or repeated a proposal");
        const Point2d p{number(r[3]),number(r[4])},q{number(r[5]),number(r[6])},
                      measured{number(r[7]),number(r[8])};
        require(!overlaps(p,frozen[a]) && !overlaps(q,frozen[b]) && !overlaps(measured,frozen[b]),
                "Supplemental fitting crop touches the frozen validation support");
        require(std::abs(q.x-measured.x) <= 8+1e-8 && std::abs(q.y-measured.y) <= 8+1e-8,
                "Supplemental original remeasurement escaped the bounded search");
        training[a].push_back(p);
        training[b].push_back(q);
        training[b].push_back(measured);
        ++result.training;
    }
    const auto before = csv(prior/"original-rgb.csv",9);
    require(before.size() == after.size(),"Supplemental refit changed the original patch test count");
    for (std::size_t i = 0; i < before.size(); ++i) {
        const auto &a = before[i], &b = after[i];
        require(std::equal(a.begin(),a.begin()+5,b.begin()),"Supplemental refit moved a frozen RGB query");
        const auto from = index(b[0]),to = index(b[1]);
        const Point2d source{number(b[3]),number(b[4])};
        const auto q = transfer(source,poses.at(from),poses.at(to),grid(sources[from]),grid(sources[to]),lens);
        result.overlaps += overlaps(source,training[from]) || (q && overlaps(*q,training[to]));
        result.prior_rgb += a[7] == "1";
        result.gained += a[7] == "0" && b[7] == "1";
        result.lost += a[7] == "1" && b[7] == "0";
    }
    return result;
}
void draw_anchor_example(const AnchorExample &e,const RgbImage &target,const fs::path &path) {
    using namespace panorama::detail::raster;
    constexpr std::size_t side = 81,panel = 324;
    require(target.width >= side && target.height >= side,"Original too small for anchor illustration");
    const auto bound = [](double at,std::size_t extent) {
        return std::size_t(std::clamp(std::floor(at)-double(side/2),0.,double(extent-side)));
    };
    const auto x = bound(e.measured.x,target.width),y = bound(e.measured.y,target.height);
    RgbImage crop{side,side,std::vector<std::uint8_t>(3*side*side)};
    for (std::size_t i = 0; i < side; ++i)
        std::copy_n(target.pixels.data()+3*((y+i)*target.width+x),3*side,crop.pixels.data()+3*side*i);
    Canvas sheet(720,452);
    sheet.text(20,20,"HELD-OUT NATIVE RGB ANCHOR "+std::to_string(e.claim),2);
    sheet.text(20,44,"FRAME "+std::to_string(e.source)+" TO FRAME "+std::to_string(e.target)+" / SAME TARGET CROP",1);
    const auto label = [](std::string_view name,double error) {
        std::ostringstream text;
        text << name << " / " << std::fixed << std::setprecision(2) << error << " PX";
        return text.str();
    };
    const auto panel_at = [&](std::size_t left,Point2d prediction,std::string title) {
        constexpr std::size_t top = 86;
        sheet.text(left,65,title,2);
        sheet.fit(crop,left,top,panel,panel,true);
        const auto mark = [&](Point2d p,Color colour,std::size_t radius) {
            const auto px = std::lround((p.x-x+.5)*4)+long(left);
            const auto py = std::lround((p.y-y+.5)*4)+long(top);
            if (px < long(left+radius) || py < long(top+radius) ||
                px+long(radius)+2 >= long(left+panel) || py+long(radius)+2 >= long(top+panel))
                return;
            sheet.rectangle(px-radius,py,2*radius+1,2,colour);
            sheet.rectangle(px,py-radius,2,2*radius+1,colour);
        };
        mark(e.measured,{103,248,105},10);
        mark(prediction,{255,166,62},5);
    };
    panel_at(20,e.base,label("BEFORE",e.before));
    panel_at(376,e.refit,label("AFTER",e.after));
    sheet.text(20,429,"GREEN MEASURED ON ORIGINAL / ORANGE PREDICTED / MAX BIDIRECTIONAL ERROR",1);
    sheet.save(path);
}
struct PlaneProjection {
    Axes forward,inverse;
    Vector source_axis,world_axis;
};
PlaneProjection plane_projection(const fs::path &path) {
    const auto matrix = csv(path,10);
    require(matrix.size() == 3 && matrix[0][0] == "source_to_world" && matrix[1][0] == "world_to_source" &&
                matrix[2][0] == "hemisphere_axes","Wrong received plane matrix schema");
    const auto triple = [&](std::size_t r,std::size_t offset) {
        return Vector{number(matrix[r][offset]),number(matrix[r][offset+1]),number(matrix[r][offset+2])};
    };
    return {{triple(0,1),triple(0,4),triple(0,7)},{triple(1,1),triple(1,4),triple(1,7)},
            triple(2,1),triple(2,4)};
}
double plane_error(const PlaneProjection &model,Point2d x,Point2d y,Grid a,Grid b,const Axes &pose,
                   const Lens &lens,bool native,const Lens *attached_lens = nullptr) {
    const auto project = [&](Vector ray,Vector from,Vector to,const Axes &map) -> std::optional<Vector> {
        const auto r = local(map,ray);
        return dot(ray,from) > 0 && dot(r,to) > 0 ? std::optional(r) : std::nullopt;
    };
    const auto &source_lens = attached_lens ? *attached_lens : lens;
    const auto u = unproject(x,a,source_lens),v = unproject(y,b,lens);
    if (!u || !v)
        return -1;
    const auto world_ray = project(*u,model.source_axis,model.world_axis,model.forward);
    const auto source_ray = project(world(pose,*v),model.world_axis,model.source_axis,model.inverse);
    if (!world_ray || !source_ray)
        return -1;
    const auto next = project_ray(local(pose,*world_ray),b,lens),prev = project_ray(*source_ray,a,source_lens);
    if (!next || !prev)
        return -1;
    return std::max(std::hypot((prev->x-x.x)*(native ? 1 : a.work_w/a.width),
                               (prev->y-x.y)*(native ? 1 : a.work_h/a.height)),
                    std::hypot((next->x-y.x)*(native ? 1 : b.work_w/b.width),
                               (next->y-y.y)*(native ? 1 : b.work_h/b.height)));
}
struct FloorPatchReplay {
    std::size_t replaced = 0,boundary = 0,unchanged = 0,filled = 0;
    std::size_t support_witnesses = 0;
    std::vector<panorama::fisheye_cli::FloorSeamConflict> remaining_conflicts;
    std::size_t remaining_unmeasured = 0;
    int rgb_error = 0;
    double maximum_excess = 0;
    bool local_aperture = false;
    bool gain_replayed = false;
    std::optional<std::size_t> donor_centres;
};
FloorPatchReplay verify_spherical_floor_patch(const fs::path &dir,const fs::path &photo,
        const Lens &lens,const SeamProjectionEvidence &base,const SeamSamples &samples,
        std::span<const Vector> rays,std::size_t width,std::size_t height,
        const Table &sources,const std::map<std::size_t,Axes> &poses,const LensApertureEvidence &aperture,
        std::span<char *> originals) {
    const auto record = csv(dir/"spherical-floor-source.csv",5);
    require(record.size() == 1,"Missing replacement floor source");
    const auto &r = record.front();
    const auto original = read_rgb8(photo,maximum_resampling_source_pixels);
    const Grid g{number(r[0]),number(r[1]),number(r[2]),number(r[3])};
    require(g.width == original.width && g.height == original.height && g.work_w > 0 && g.work_h > 0 &&
                rgb8_fingerprint(original,maximum_resampling_source_pixels) == std::stoull(r[4]),
            "Floor patch was given a different original JPEG");
    const auto plane = plane_projection(dir/"spherical-floor-plane.csv");
    const auto mask = read_rgb8(dir/"spherical-floor-mask.png");
    int w = 0,h = 0,c = 0;
    const std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> actual(
        stbi_load((dir/"spherical-floor-patch.png").string().c_str(),&w,&h,&c,4),stbi_image_free);
    require(actual && c == 4 && mask.width == width && mask.height == height &&
                std::size_t(w) == width && std::size_t(h) == height,
            "Floor patch changed the spherical raster");

    const auto flatten=[](const Axes &m) {
        return Homography{m[0][0],m[0][1],m[0][2],m[1][0],m[1][1],m[1][2],m[2][0],m[2][1],m[2][2]};
    };
    const FisheyePlaneMap physical{flatten(plane.forward),flatten(plane.inverse),
        {plane.source_axis[0],plane.source_axis[1],plane.source_axis[2]},
        {plane.world_axis[0],plane.world_axis[1],plane.world_axis[2]}};
    const auto measured_aperture=measure_fisheye_aperture(original);
    const FisheyeAcquiredAperture acquired{original.width,original.height,measured_aperture.aperture};
    const bool global_aperture=measured_aperture.aperture || measured_aperture.rectangular_corners;
    const auto observed_floor=[&](Point2d p,Vector ray) {
        if (global_aperture)
            return acquired.contains_interpolation_taps(p);
        return ray[2]>0 && std::max(std::abs(ray[0]),std::abs(ray[1]))<=2*ray[2] &&
               illuminated_fisheye_taps(original,p);
    };

    using namespace panorama::detail::native_fisheye;
    const auto config=patch_config();
    const auto colours=linear_table();
    const auto cameras=native_ray_cameras(sources,poses,lens,aperture);
    struct SupportWitness {
        Point2d point;
        double drift, rgb;
    };
    std::map<std::size_t,std::vector<SupportWitness>> by_frame;
    std::set<std::tuple<std::size_t,double,double>> seen;
    for (const auto &row : csv(dir/"native-floor-checks.csv",9)) {
        require(row[8]=="0" || row[8]=="1","Invalid floor support verdict");
        if (row[8]=="0")
            continue;
        const auto frame=index(row[0]);
        const Point2d p{number(row[1]),number(row[2])};
        const auto drift=number(row[6]),rgb=number(row[7]);
        require(frame<cameras.size() && cameras[frame].coordinate && cameras[frame].direction &&
                    seen.emplace(frame,p.x,p.y).second && drift>=0 && drift<=config.maximum_p95_drift &&
                    rgb>=0 && rgb<=NativeBlendConfig{}.maximum_colour_difference,
                "Invalid original floor support witness");
        by_frame[frame].push_back({p,drift,rgb});
    }
    // Re-measure the recorded queries on the original JPEGs before gift-wrapping their hull.
    std::vector<Point2d> support;
    for (const auto &[frame,witnesses]:by_frame) {
        const auto target=read_rgb8(originals[frame],maximum_resampling_source_pixels);
        const auto &source=sources.at(frame);
        require(target.width==index(source[1]) && target.height==index(source[2]) &&
                    rgb8_fingerprint(target,maximum_resampling_source_pixels)==std::stoull(source[5]),
                "Floor support replay was given a different reference JPEG");
        const auto &camera=cameras[frame];
        const NativeCoordinateMap forward=[&](Point2d p)->std::optional<Point2d> {
            const auto ray=unproject(p,g,lens);
            if (!ray || !observed_floor(p,*ray))
                return {};
            const auto direction=physical.direction({(*ray)[0],(*ray)[1],(*ray)[2]});
            return direction ? camera.coordinate(*direction) : std::nullopt;
        };
        const NativeCoordinateMap backward=[&](Point2d p)->std::optional<Point2d> {
            const auto world_ray=camera.direction(p);
            const auto source_ray=world_ray ? physical.source(*world_ray) : std::nullopt;
            if (!source_ray)
                return {};
            const Vector ray{source_ray->x,source_ray->y,source_ray->z};
            const auto point=project_ray(ray,g,lens);
            return point && observed_floor(*point,ray) ? point : std::nullopt;
        };
        for (const auto &witness:witnesses) {
            const auto check=audit_patch(original,target,witness.point,forward,backward,colours,config);
            require(check.pass && std::abs(check.drift-witness.drift)<=1e-6 &&
                        std::abs(check.colour_gap-witness.rgb)<=1e-8,
                    "Floor support witness did not replay on the two original JPEGs");
            support.push_back(witness.point);
        }
    }
    require(support.size() >= 3,"Floor patch has no independent support hull");
    const auto key = [](Point2d p){return std::pair{p.x,p.y};};
    const auto cross = [](Point2d a,Point2d b,Point2d p) {
        return (b.x-a.x)*(p.y-a.y)-(b.y-a.y)*(p.x-a.x);
    };
    std::vector<Point2d> hull{*std::ranges::min_element(support,{},key)};
    do {
        const auto last = hull.back();
        auto next = last;
        for (const auto p : support) {
            const auto value = cross(last,next,p);
            if (value < 0 || (value == 0 && std::hypot(p.x-last.x,p.y-last.y) >
                                           std::hypot(next.x-last.x,next.y-last.y)))
                next = p;
        }
        require(key(next) != key(last),"Degenerate support witness");
        hull.push_back(next);
    } while (key(hull.back()) != key(hull.front()) && hull.size() <= support.size());
    require(hull.size() >= 4 && key(hull.back()) == key(hull.front()),"Unclosed native support hull");

    const auto area = width*height;
    const auto original_floor = [&](std::size_t p) -> std::optional<Point2d> {
        const auto d = rays[p],direction = local(plane.inverse,d);
        if (dot(d,plane.world_axis) <= 0 || dot(direction,plane.source_axis) <= 0)
            return {};
        const auto q = project_ray(direction,g,lens);
        if (!q || q->x < 0 || q->y < 0 || q->x > g.width-1 || q->y > g.height-1)
            return {};
        return q;
    };
    const auto fixed_rgb = [&](std::size_t p) {
        const auto owner = base.sources.pixels[3*p+1];
        require(owner > 0 && owner <= base.gains.size() && base.gains[owner-1],
                "Floor seam boundary lost its fixed photograph");
        const auto &s = samples[(owner-1)*area+p];
        require(s.validity == 1,"Floor seam boundary escaped its acquired fixed image");
        auto rgb = s.linear;
        for (std::size_t k = 0; k < rgb.size(); ++k)
            rgb[k] *= (*base.gains[owner-1])[k];
        return rgb;
    };
    require(g.work_w>=2 && g.work_h>=2 && g.work_w<=std::numeric_limits<int>::max() &&
                g.work_h<=std::numeric_limits<int>::max() && g.work_w==std::floor(g.work_w) &&
                g.work_h==std::floor(g.work_h),"Floor replay has invalid working sensor dimensions");
    const FisheyeImageGrid sensor_grid{{std::size_t(g.work_w),std::size_t(g.work_h)},{original.width,original.height}};
    const FisheyeOriginalRig optics{lens.projection,
                                    lens.focal,lens.bend,{},lens.shift,lens.outer_bend,lens.profile};
    const auto neighbours=[&](std::size_t p,const auto &visit) {
        const auto x=p%width,row=p-x;
        visit(row+(x+width-1)%width);
        visit(row+(x+1)%width);
        if (p>=width)
            visit(p-width);
        if (p+width<area)
            visit(p+width);
    };
    std::optional<FisheyeAcquiredAperture> hole_aperture;
    std::size_t seed=area;
    FloorPatchReplay replay;
    replay.support_witnesses=support.size();
    for (std::size_t p=0;p<area;++p)
        if (mask.pixels[3*p] && !base.rgba.get()[4*p+3]) {
            seed=p;
            replay.local_aperture=!global_aperture;
            hole_aperture=acquired;
            break;
        }
    const auto meta = metadata(dir/"spherical-floor-patch.json");
    const auto gain_path=dir/"spherical-floor-gain.csv";
    const auto gain_declared=meta.find("\"floor_gain_applied\":true")!=std::string::npos;
    require(gain_declared==fs::exists(gain_path),"Floor exposure report and proof disagree");
#ifdef PANORAMA_HAVE_OPENCV_EXPOSURE
    std::optional<FisheyeFloorGain> applied_gain;
    if (gain_declared) {
        require(hole_aperture.has_value(),"Floor exposure requires a recorded gap");
        require(meta.find("\"floor_gain_model\":\"opencv_channels\"")!=std::string::npos,
                "Unknown floor exposure estimator");
        std::vector<FloorGainSample> overlap;
        for (const auto p:fisheye_floor_gain_overlap(base.sources,seed)) {
            const auto cell=project_fisheye_floor_cell(physical,optics,sensor_grid,*hole_aperture,p,width,height);
            if (!cell || (replay.local_aperture &&
                    !illuminated_fisheye_footprint(original,cell->native_centre,cell->native_radius)))
                continue;
            bool inside=true;
            for (std::size_t i=1;i<hull.size();++i) {
                const auto a=hull[i-1],b=hull[i];
                inside &= cross(a,b,cell->native_centre)>=cell->native_radius*std::hypot(b.x-a.x,b.y-a.y);
            }
            if (!inside)
                continue;
            const auto f=std::size_t(base.sources.pixels[3*p+1]-1);
            const auto q=project_ray(local(poses.at(f),rays[p]),grid(sources.at(f)),lens);
            if (q)
                overlap.push_back({*q,cell->native_centre,fixed_rgb(p),
                                   linear_sample(original,cell->native_centre.x,cell->native_centre.y)});
        }
        applied_gain=fit_fisheye_floor_gain(overlap);
        require(applied_gain.has_value(),"Original independent RGB rejected the reported floor exposure");
        const auto ledger=csv(gain_path,7);
        require(ledger.size()==1,"Expected one verified floor gain");
        const auto &row=ledger.front();
        const auto &fit=*applied_gain;
        for (std::size_t c=0;c<fit.multiplier.size();++c)
            require(std::abs(number(row[c])-fit.multiplier[c])<=1e-10,"Floor exposure multiplier did not replay");
        require(index(row[3])==fit.training && index(row[4])==fit.validation &&
                    index(row[5])==fit.prior_pass && index(row[6])==fit.corrected_pass,
                "Floor exposure evidence did not replay");
        replay.gain_replayed=true;
    }
#else
    require(!gain_declared,"This floor exposure proof requires the OpenCV-enabled verifier");
#endif
    const auto floor_rgb=[&](Point2d q) {
        const auto raw=linear_sample(original,q.x,q.y);
#ifdef PANORAMA_HAVE_OPENCV_EXPOSURE
        if (applied_gain) {
            const auto value=apply_fisheye_floor_gain(raw,applied_gain->multiplier);
            require(value.has_value(),"Floor exposure introduced clipping in an original sample");
            return *value;
        }
#endif
        return raw;
    };
    for (std::size_t p = 0; p < area; ++p) {
        const auto alpha = base.rgba.get()[4*p+3];
        const auto selected = mask.pixels[3*p];
        require((selected == 0 || selected == 255) && mask.pixels[3*p+1] == selected &&
                    mask.pixels[3*p+2] == selected && actual.get()[4*p+3] == (selected ? 255 : alpha),
                "Floor patch changed transparency or published an invalid ownership mask");
        if (!selected) {
            require(std::equal(actual.get()+4*p,actual.get()+4*p+3,base.rgba.get()+4*p),
                    "Floor patch modified a pixel outside its ownership mask");
            ++replay.unchanged;
            continue;
        }
        const auto q = original_floor(p);
        require(q.has_value(),"Floor patch invented a native sample");
        for (std::size_t j = 1; j < hull.size(); ++j)
            require(cross(hull[j-1],hull[j],*q) >= -1e-6,"Replacement escaped independent floor support");
        const auto value = floor_rgb(*q);
        const auto old = alpha ? std::optional(fixed_rgb(p)) : std::nullopt;
        if (hole_aperture) {
            const auto cell=project_fisheye_floor_cell(physical,optics,sensor_grid,*hole_aperture,p,width,height);
            require(cell && std::hypot(cell->native_centre.x-q->x,cell->native_centre.y-q->y)<1e-8,
                    "New floor coverage or overlap escaped a complete original angular cell");
            require(!replay.local_aperture ||
                        illuminated_fisheye_footprint(original,cell->native_centre,cell->native_radius),
                    "New floor cell uses unobserved original taps");
            for (std::size_t j=1;j<hull.size();++j) {
                const auto a=hull[j-1],b=hull[j];
                require(cross(a,b,cell->native_centre)>=cell->native_radius*std::hypot(b.x-a.x,b.y-a.y),
                        "New floor coverage escaped the measured support at a cell edge");
            }
            replay.filled+=!alpha;
        }
        const auto expected = encode(value);
        for (std::size_t k = 0; k < value.size(); ++k) {
            require(!(old && (*old)[k] < 1 && value[k] >= 1),"Replacement introduced a saturated floor channel");
            require(!hole_aperture || !old || (*old)[k]-value[k]<=.06,
                    "New floor overlap introduced a darker obstruction");
            replay.rgb_error = std::max(replay.rgb_error,std::abs(int(expected[k])-actual.get()[4*p+k]));
        }
        ++replay.replaced;
        const auto boundary = [&](std::size_t next) {
            if (mask.pixels[3*next])
                return;
            const auto peer = original_floor(next);
            require(peer.has_value(),"Floor patch has an unobserved boundary");
            if (hole_aperture)
                require(hole_aperture->contains_interpolation_taps(*peer) &&
                            (!replay.local_aperture || illuminated_fisheye_taps(original,*peer)),
                        "New floor seam has no original witness on the acquired side");
            const auto b = fixed_rgb(next),other = floor_rgb(*peer);
            for (std::size_t k = 0; k < value.size(); ++k) {
                if (hole_aperture)
                    require(std::abs(b[k]-other[k])<=.06,"New floor seam has inconsistent overlap RGB");
                replay.maximum_excess = std::max(replay.maximum_excess,std::abs(value[k]-b[k])-
                    std::max(!hole_aperture && old ? std::abs((*old)[k]-b[k]) : 0.,std::abs(value[k]-other[k])));
            }
            ++replay.boundary;
        };
        neighbours(p,boundary);
    }
    if (seed<area) {
        std::vector<std::uint8_t> visited(area);
        std::vector<std::size_t> component{seed};
        visited[seed]=1;
        const auto visit=[&](std::size_t p) {
            if (!visited[p] && !base.rgba.get()[4*p+3]) {
                require(mask.pixels[3*p]!=0,"Floor output only filled part of a connected hole");
                visited[p]=1;
                component.push_back(p);
            }
        };
        for (std::size_t i=0;i<component.size();++i)
            neighbours(component[i],visit);
        require(component.size()==replay.filled && replay.boundary,"Floor output mixed unconnected holes");
        if (replay.replaced>replay.filled) {
            // The outer seam passed above. Now prove every changed recorded
            // pixel was reached from the hole by a failing original edge.
            for (std::size_t i=0;i<component.size();++i) {
                const auto p=component[i];
                const auto source=original_floor(p);
                require(source.has_value(),"Changed hole cell lost its acquired source");
                const auto a=floor_rgb(*source);
                neighbours(p,[&](std::size_t q) {
                    if (visited[q] || !mask.pixels[3*q])
                        return;
                    const auto remote=original_floor(q);
                    require(remote.has_value(),"Changed floor overlap lost its acquired source");
                    const auto b=fixed_rgb(q),other=floor_rgb(*remote);
                    bool necessary=false;
                    for (std::size_t k=0;k<a.size();++k)
                        necessary |= std::abs(b[k]-other[k])>.06 ||
                                     std::abs(a[k]-b[k])-std::abs(a[k]-other[k])>.06;
                    if (necessary) {
                        visited[q]=1;
                        component.push_back(q);
                    }
                });
            }
            require(component.size()==replay.replaced,"Floor output changed an unnecessary observed pixel");
        }
    }
    const auto remaining = [&](std::size_t a,std::size_t b) {
        if (mask.pixels[3*a] || mask.pixels[3*b])
            return;
        const auto f = base.sources.pixels[3*a+1],j = base.sources.pixels[3*b+1];
        if (!f || !j || f == j)
            return;
        const auto &xa = samples[(f-1)*area+b],&yb = samples[(j-1)*area+a];
        if (xa.validity != 1 && yb.validity != 1) {
            ++replay.remaining_unmeasured;
            return;
        }
        const auto ca = fixed_rgb(a),cb = fixed_rgb(b);
        double excess = 0;
        for (std::size_t k = 0; k < ca.size(); ++k) {
            const auto fa = xa.validity == 1 ? std::abs(ca[k]-xa.linear[k]*(*base.gains[f-1])[k]) : 0.;
            const auto fb = yb.validity == 1 ? std::abs(cb[k]-yb.linear[k]*(*base.gains[j-1])[k]) : 0.;
            excess = std::max(excess,std::abs(ca[k]-cb[k])-std::max(fa,fb));
        }
        if (excess > .06)
            replay.remaining_conflicts.push_back({a,b,std::size_t(f-1),std::size_t(j-1),excess});
    };
    for (std::size_t p = 0; p < area; ++p) {
        remaining(p,p-p%width+(p%width+1)%width);
        if (p+width < area)
            remaining(p,p+width);
    }
    require(replay.local_aperture==(meta.find("\"local_aperture_proof\":true")!=std::string::npos),
            "Floor aperture proof does not match the original");
    if (replay.filled || meta.find("\"filled_centres\":")!=std::string::npos)
        require(replay.filled==index(metadata_field(meta,"filled_centres")),"Floor coverage count did not replay");
    require(replay.rgb_error <= 1 && replay.maximum_excess <= .06 &&
                replay.replaced == index(metadata_field(meta,"replaced_centres")) &&
                replay.boundary == index(metadata_field(meta,"seam_edges")) &&
                std::abs(replay.maximum_excess-number(metadata_field(meta,"maximum_seam_excess"))) < 1e-8 &&
                metadata_field(meta,"floor_composited") == "true",
            "Native floor replay disagrees with its published pixel or seam checks");
    const auto donor_path=dir/"spherical-floor-donors.png";
    const bool donor_declared=meta.find("\"floor_donor_centres\":")!=std::string::npos;
    require(donor_declared==fs::exists(donor_path),"Floor donor report and mask disagree");
    if (donor_declared) {
        const auto donors=read_rgb8(donor_path);
        require(donors.width==width && donors.height==height,"Floor donor mask has different raster geometry");
        constexpr double limit=NativeBlendConfig{}.maximum_colour_difference;
        const auto owner=[&](std::size_t p){return base.sources.pixels[3*p+1];};
        std::vector<bool> checked(area);
        std::size_t count=0;
        for (std::size_t p=0;p<area;++p) {
            const auto value=donors.pixels[3*p];
            require((value==0 || value==255) && donors.pixels[3*p+1]==value && donors.pixels[3*p+2]==value,
                    "Invalid binary floor donor mask");
            if (!value)
                continue;
            ++count;
            const auto x=p%width,y=p/width;
            const auto f=owner(p);
            require(f && y>0 && y+1<height,"Floor donor lacks a complete observed window");
            for (const auto yy:{y-1,y,y+1})
                for (const auto xx:{(x+width-1)%width,x,(x+1)%width}) {
                    const auto q=yy*width+xx;
                    require(!mask.pixels[3*q] && owner(q)==f,"Floor donor touches a replaced area or crosses an original seam");
                    if (checked[q])
                        continue;
                    const auto sample=original_floor(q);
                    require(sample && acquired.contains_interpolation_taps(*sample) &&
                                (global_aperture || illuminated_fisheye_taps(original,*sample)),
                            "Floor donor lacks an original observation in the moved view");
                    for (std::size_t j=1;j<hull.size();++j)
                        require(cross(hull[j-1],hull[j],*sample)>=-1e-6,"Floor donor escaped the measured floor support");
                    const auto a=fixed_rgb(q),b=linear_sample(original,sample->x,sample->y);
                    for (std::size_t k=0;k<a.size();++k)
                        require(std::abs(a[k]-b[k])<=limit,"Floor donor has inconsistent original RGB");
                    checked[q]=true;
                }
        }
        require(count==index(metadata_field(meta,"floor_donor_centres")),"Floor donor count did not replay");
        replay.donor_centres=count;
    }
    return replay;
}
void protect_floor_donor_windows(std::size_t width,std::size_t height,
        std::span<const std::uint8_t> donors,std::span<std::uint8_t> pinned) {
    const auto area=width*height;
    require(donors.size()==3*area && pinned.size()==area,"Invalid floor donor protection raster");
    for (std::size_t p=0;p<area;++p)
        if (donors[3*p]) {
            const auto x=p%width,y=p/width;
            require(y>0 && y+1<height,"Floor donor window escaped the sphere");
            for (const auto yy:{y-1,y,y+1})
                for (const auto xx:{(x+width-1)%width,x,(x+1)%width})
                    pinned[yy*width+xx]=1;
        }
}

void render_measured_floor_colour_view(const fs::path &output,const fs::path &comparison,const fs::path &floor,
        const SeamProjectionEvidence &seam,const SeamSamples &samples,std::size_t w,std::size_t h,
        const std::optional<fs::path> &verified_merge,std::span<const VerifiedLocalColourSample> local_colours) {
    const auto area=w*h;
    const auto read=[&](const fs::path &file) {
        int width=0,height=0,channels=0;
        std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> pixels(
            stbi_load(file.string().c_str(),&width,&height,&channels,4),stbi_image_free);
        require(pixels && channels==4 && std::size_t(width)==w && std::size_t(height)==h,
                "Measured floor colour view has a different raster");
        return pixels;
    };
    const auto original=read(floor/"spherical-floor-patch.png");
    const auto prior=read(comparison);
    const auto merged=verified_merge ? read(*verified_merge/"spherical-merged.png")
        : std::unique_ptr<stbi_uc,decltype(&stbi_image_free)>(nullptr,stbi_image_free);
    const auto verified=merged ? merged.get() : original.get();
    require(std::equal(verified,verified+4*area,prior.get()),
            "Floor colour view differs from the replayed floor and geometry");
    const auto mask=read_rgb8(floor/"spherical-floor-mask.png");
    require(mask.width==w && mask.height==h,"Measured floor change mask has a different raster");
    RgbImage rgb{w,h,std::vector<std::uint8_t>(3*area)};
    std::vector<std::uint8_t> pinned(area);
    const auto pin_with_edges=[&](std::size_t p) {
        pinned[p]=1;
        visit_display_neighbors(p,w,area,[&](auto q){pinned[q]=1;});
    };
    if (const auto file=floor/"spherical-floor-donors.png";fs::is_regular_file(file)) {
        const auto donors=read_rgb8(file);
        protect_floor_donor_windows(w,h,donors.pixels,pinned);
        for (std::size_t p=0;p<area;++p)
            if (pinned[p])
                require(std::equal(original.get()+4*p,original.get()+4*p+4,prior.get()+4*p),
                        "Measured floor colour view changed a verified donor window");
    }
    for (std::size_t p=0;p<area;++p) {
        const auto a=original.get()+4*p,b=prior.get()+4*p;
        const bool changed=!std::equal(a,a+3,b);
        require(a[3]==255 && b[3]==255 && (!mask.pixels[3*p] || !changed),
                "Measured floor colour view changed coverage or the verified floor");
        if (mask.pixels[3*p] || changed)
            pin_with_edges(p);
        std::copy_n(b,3,rgb.pixels.begin()+3*p);
    }
    const std::span<const std::uint8_t> recorded(prior.get(),4*area);
    const auto audit=repair_display_seams(rgb,recorded,seam,samples,mask.pixels,pinned,local_colours);
    write_display_seam_view(output,"floor-colour-view.json",rgb,recorded,audit);
}

void verify_floor_geometry_protection() {
    constexpr std::size_t w=8,h=4;
    std::array<std::uint8_t,3*w*h> donors{};
    std::array<std::uint8_t,w*h> pinned{},proposal{};
    const std::size_t centre=w,diagonal=3*w-1,safe=w+4,encoding_failure=3*w+4;
    donors[3*centre]=255;
    protect_floor_donor_windows(w,h,donors,pinned);
    require(std::ranges::count(pinned,std::uint8_t{1})==9 && pinned[diagonal],
            "An original floor donor lost a diagonal sample across the longitude wrap");
    pinned[encoding_failure]=1;
    proposal[diagonal]=proposal[safe]=proposal[encoding_failure]=1;
    const auto selected=select_isolated_spherical_patch(w,h,pinned,proposal);
    require(!selected[diagonal] && selected[safe] && !selected[encoding_failure],
            "Local geometry ignored a certified floor donor or an encoded edge exclusion");
}

std::vector<std::size_t> merge_verified_floor_and_local(const fs::path &out,const fs::path &floor,
        const fs::path &local,std::size_t width,std::size_t height,std::span<const std::uint8_t> encoding_exclusions={}) {
    require(!fs::exists(out),"Merged panorama output must be new");
    const auto area=width*height;
    const auto floor_mask=read_rgb8(floor/"spherical-floor-mask.png");
    require(floor_mask.width==width && floor_mask.height==height,"Floor protection changed dimensions");
    require(encoding_exclusions.empty() || encoding_exclusions.size()==area,"Invalid local geometry exclusion mask");
    std::vector<std::uint8_t> pinned(area),proposal(area);
    for (std::size_t p=0;p<area;++p)
        pinned[p]=floor_mask.pixels[3*p]!=0;
    const auto floor_pixels=std::ranges::count(pinned,std::uint8_t{1});
    const auto donors_path=floor/"spherical-floor-donors.png";
    if (!encoding_exclusions.empty() && fs::is_regular_file(donors_path)) {
        const auto donors=read_rgb8(donors_path);
        require(donors.width==width && donors.height==height,"Floor donor exclusion changed dimensions");
        protect_floor_donor_windows(width,height,donors.pixels,pinned);
    }
    for (const auto &r : csv(local/"local-panorama-samples.csv",15,8'000'000))
        if (r[14]=="1")
            proposal.at(index(r[1])*width+index(r[0]))=1;
    auto selected=select_isolated_spherical_patch(width,height,pinned,proposal);
    const auto disjoint_floor=std::ranges::count(selected,true);
    if (!encoding_exclusions.empty()) {
        for (std::size_t p=0;p<area;++p)
            pinned[p]|=encoding_exclusions[p];
        selected=select_isolated_spherical_patch(width,height,pinned,proposal);
    }
    const auto read = [&](const fs::path &path) {
        int w=0,h=0,c=0;
        std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> pixels(stbi_load(path.string().c_str(),&w,&h,&c,4),stbi_image_free);
        require(pixels && c==4 && std::size_t(w)==width && std::size_t(h)==height,"Merged panorama input changed dimensions");
        return pixels;
    };
    const auto first=read(floor/"spherical-floor-patch.png"),second=read(local/"spherical-local.png");
    RgbImage rgb{width,height,std::vector<std::uint8_t>(3*area)},alpha=rgb;
    std::vector<std::size_t> retained;
    for (std::size_t p=0;p<area;++p) {
        require(first.get()[4*p+3]==second.get()[4*p+3] ||
                    (floor_mask.pixels[3*p] && first.get()[4*p+3]==255 && second.get()[4*p+3]==0),
                "Independent panorama patches disagree on original alpha");
        const auto &src=selected[p] ? second : first;
        std::copy_n(src.get()+4*p,3,rgb.pixels.begin()+3*p);
        std::fill_n(alpha.pixels.begin()+3*p,3,first.get()[4*p+3]);
        if (selected[p]) {
            retained.push_back(p);
            const auto row=p-p%width,x=p%width;
            require(!pinned[p] && !pinned[row+(x+width-1)%width] && !pinned[row+(x+1)%width] &&
                    (p<width || !pinned[p-width]) && (p+width>=area || !pinned[p+width]),
                    "Merged panorama would share a previously verified patch edge");
        }
    }
    fs::create_directories(out);
    write_coverage_png(out/"spherical-merged.png",rgb,alpha);
    const auto encoded=read(out/"spherical-merged.png");
    for (std::size_t p=0;p<area;++p) {
        const auto &src=selected[p] ? second : first;
        require(std::equal(src.get()+4*p,src.get()+4*p+4,encoded.get()+4*p),
                "Merged panorama did not preserve the verified component bytes");
    }
    std::ofstream m(out/"merged-panorama-summary.json");
    const auto candidates=std::ranges::count(proposal,std::uint8_t{1});
    m << "{\"floor_pixels_preserved\":" << floor_pixels
      << ",\"local_candidates\":" << candidates << ",\"local_pixels_applied\":" << retained.size()
      << ",\"local_pixels_conflicting_with_floor\":" << candidates-disjoint_floor;
    if (!encoding_exclusions.empty())
        m << ",\"local_pixels_excluded_by_png\":" << std::size_t(disjoint_floor)-retained.size();
    m << ",\"rgba_pixels_replayed\":" << area << ",\"panorama_permitted\":false}\n";
    finish(m);
    return retained;
}
struct PlaneReplay {
    std::size_t trials = 0,working_heldout_inliers = 0,native_pass = 0;
    std::size_t original_anchors = 0,refit_rgb_trials = 0,refit_rgb_pass = 0;
    std::optional<AnchorExample> example;
    std::optional<std::size_t> raster_turn;
    std::size_t orientation_fixed = 0,orientation_rgb_pass = 0,orientation_rgb_lost = 0;
    std::size_t projected_gap = 0,gap_trials = 0,gap_passes = 0;
    std::size_t outer_gap_trials = 0,outer_gap_passes = 0;
    std::size_t gap_inside_support_hull = 0,gap_supporting_views = 0;
    double nearest_original_support = -1;
};
void verify_floor_orientation(const fs::path &plane_dir,std::size_t attached,const Table &sources,
                              const std::map<std::size_t,Axes> &poses,const Lens &lens,
                              const LensApertureEvidence *aperture,PlaneReplay &result) {
    const auto dir = plane_dir/"orientation";
    if (!fs::exists(dir/"metrics.json"))
        return;
    const auto trials = csv(dir/"training-orientations.csv",7);
    require(trials.size() == 4,"Orientation search changed its four physical alternatives");
    std::map<std::size_t,std::vector<std::string>> heldout;
    std::size_t training_samples = 0;
    for (auto &r : csv(plane_dir/"observations.csv",16)) {
        training_samples += r[2] == "0" && r[10] == "1";
        if (r[2] == "1")
            heldout.emplace(index(r[0]),std::move(r));
    }
    auto shift = lens.shift;
    double best = std::numeric_limits<double>::infinity();
    std::optional<std::size_t> winner,declared;
    for (std::size_t i = 0; i < trials.size(); ++i) {
        const auto &r = trials[i];
        require(index(r[0]) == i && number(r[1]) == shift.x && number(r[2]) == shift.y,
                "Orientation metadata does not rotate the calibrated raster offset");
        const auto loss = number(r[5]);
        if (index(r[4]) == training_samples && loss >= 0 && loss < best) {
            winner = i;
            best = loss;
        }
        if (index(r[6])) {
            require(!declared,"Orientation record selected two models");
            declared = i;
        }
        shift = {-shift.y,shift.x};
    }
    require(winner && winner == declared,"The selected raster orientation does not minimize fixed training loss");
    result.raster_turn = winner;
    auto oriented = lens;
    oriented.shift = {number(trials[*winner][1]),number(trials[*winner][2])};
    const auto prior = plane_projection(plane_dir/"plane-map.csv");
    const auto model = plane_projection(dir/"plane-map.csv");
    const auto a = grid(sources.at(attached));
    std::set<std::size_t> fixed;
    for (const auto &r : csv(dir/"fixed-original-anchors.csv",4)) {
        const auto id = index(r[0]),j = index(r[1]);
        const auto &old = heldout.at(id);
        require(old[10] == "1" && j == index(old[1]) && fixed.insert(id).second,
                "Raster orientation moved the fixed original validation set");
        const Point2d x{number(old[4]),number(old[5])},y{number(old[8]),number(old[9])};
        const auto b = grid(sources.at(j));
        const auto p0 = plane_error(prior,x,y,a,b,poses.at(j),lens,true);
        const auto p1 = plane_error(model,x,y,a,b,poses.at(j),lens,true,&oriented);
        require(std::abs(p0-number(r[2])) < 1e-7 && std::abs(p1-number(r[3])) < 1e-7,
                "Rotated floor model does not replay the frozen original endpoint");
        ++result.orientation_fixed;
    }
    std::set<std::size_t> tested;
    for (const auto &r : csv(dir/"original-rgb.csv",9)) {
        const auto id = index(r[2]);
        const auto &base = heldout.at(id);
        require(tested.insert(id).second && index(r[0]) == attached && r[1] == base[1] &&
                    r[3] == base[4] && r[4] == base[5],
                "Rotated floor audit moved a native RGB query");
        const auto d = number(r[5]),col = number(r[6]);
        const bool valid = r[8] == "native_match_measured" && d >= 0 && d <= 2 && col >= 0 && col <= .06;
        require(index(r[7]) == std::size_t(valid),"Rotated floor patch exceeded the unchanged original RGB threshold");
        result.orientation_rgb_pass += valid;
        result.orientation_rgb_lost += !valid && base[12] == "1";
    }
    for (const auto &[i,r] : heldout)
        require(tested.contains(i) && fixed.contains(i) == (r[10] == "1"),"Rotated floor review omitted held-out records");

    const auto local_dir = dir/"local";
    if (!aperture || !fs::exists(local_dir/"gap-neighbourhood-audit.csv"))
        return;
    const auto width = aperture->ownership.width,height = aperture->ownership.height;
    Point2d lo{a.width,a.height},hi{0,0};
    std::vector<Point2d> gap_rays;
    for (std::size_t i = 0; i < width*height; ++i) {
        if (aperture->ownership.pixels[3*i+1])
            continue;
        const double u = (double(i%width)+.5)*2*pi/width-pi,t = (double(i/width)+.5)*pi/height;
        const Vector ray{std::sin(t)*std::sin(u),-std::cos(t),std::sin(t)*std::cos(u)};
        const auto local_ray = local(model.inverse,ray);
        if (dot(ray,model.world_axis) <= 0 || dot(local_ray,model.source_axis) <= 0)
            continue;
        const auto p = project_ray(local_ray,a,oriented);
        if (!p || p->x < 0 || p->y < 0 || p->x > a.width-1 || p->y > a.height-1)
            continue;
        ++result.projected_gap;
        gap_rays.push_back(*p);
        lo.x = std::min(lo.x,p->x);
        lo.y = std::min(lo.y,p->y);
        hi.x = std::max(hi.x,p->x);
        hi.y = std::max(hi.y,p->y);
    }
    require(result.projected_gap > 0,"Gap audit had no missing directions to sample");
    const Point2d lower{std::max(0.,lo.x-128),std::max(0.,lo.y-128)};
    const Point2d upper{std::min(a.width-1,hi.x+128),std::min(a.height-1,hi.y+128)};
    const auto spacing = std::max(20.,std::ceil(std::sqrt((upper.x-lower.x)*(upper.y-lower.y)/500.)));
    struct Probe { Point2d p; std::size_t level; };
    std::vector<Probe> lattice;
    for (double y = std::ceil(lower.y/spacing)*spacing; y <= upper.y; y += spacing)
        for (double x = std::ceil(lower.x/spacing)*spacing; x <= upper.x; x += spacing)
            lattice.push_back({{x,y},0});
    const auto outer_file = local_dir/"gap-outer-audit.csv";
    const bool outer_audit = fs::exists(outer_file);
    if (outer_audit)
        for (std::size_t level = 1; level <= 3; ++level) {
            const auto scale = double(1U<<level);
            const auto step = spacing*scale,r = 128*scale;
            const auto left = std::max(0.,lo.x-r),top = std::max(0.,lo.y-r),
                       right = std::min(a.width-1,hi.x+r),bottom = std::min(a.height-1,hi.y+r);
            for (double y = step*std::ceil(top/step); y <= bottom; y += step)
                for (double x = step*std::ceil(left/step); x <= right; x += step)
                    if (std::max({lo.x-x,x-hi.x,lo.y-y,y-hi.y}) > r/2)
                        lattice.push_back({{x,y},level});
        }
    std::set<std::pair<std::size_t,std::size_t>> covered;
    for (const auto &[j,pose] : poses) {
        const auto b = grid(sources.at(j));
        const auto mask = recorded_aperture(*aperture,j,b);
        if (!mask)
            continue;
        for (std::size_t i = 0; i < lattice.size(); ++i) {
            const auto ray = unproject(lattice[i].p,a,oriented);
            if (!ray || dot(model.source_axis,*ray) <= 0)
                continue;
            const auto ray_world = local(model.forward,*ray);
            if (dot(model.world_axis,ray_world) <= 0)
                continue;
            const auto p = project_ray(local(pose,ray_world),b,lens);
            if (p && p->x >= 0 && p->y >= 0 && p->x <= b.width-1 && p->y <= b.height-1 && optical_taps(*mask,*p))
                covered.emplace(i,j);
        }
    }
    double nearest = std::numeric_limits<double>::infinity();
    std::vector<Point2d> supported;
    std::set<std::size_t> supporting_views;
    const auto replay = [&](const Table &table,bool wide) {
        for (const auto &r : table) {
            const auto i = index(r[0]),j = index(r[1]);
            const auto &q = lattice.at(i);
            require(covered.erase({i,j}) == 1 && q.p.x == number(r[2]) && q.p.y == number(r[3]) &&
                        q.level == (wide ? index(r[8]) : 0),
                    "Local floor test moved its frozen lattice or escaped measured original support");
            const auto drift = number(r[4]),colour = number(r[5]);
            const bool valid = r[7] == "native_match_measured" && drift >= 0 && drift <= 2 && colour >= 0 && colour <= .06;
            require(index(r[6]) == std::size_t(valid),"Local floor RGB check bypassed the original threshold");
            if (wide) {
                ++result.outer_gap_trials;
                result.outer_gap_passes += valid;
            } else {
                ++result.gap_trials;
                result.gap_passes += valid;
            }
            if (valid) {
                supported.push_back(q.p);
                supporting_views.insert(j);
                for (const auto &p : gap_rays)
                    nearest = std::min(nearest,std::hypot(p.x-q.p.x,p.y-q.p.y));
            }
        }
    };
    replay(csv(local_dir/"gap-neighbourhood-audit.csv",8),false);
    if (outer_audit)
        replay(csv(outer_file,9),true);
    require(covered.empty(),"Local floor audit omitted an observed original query");
    result.nearest_original_support = std::isfinite(nearest) ? nearest : -1;
    result.gap_supporting_views = supporting_views.size();
    const auto key = [](Point2d p){return std::pair{p.x,p.y};};
    std::ranges::sort(supported,{},key);
    supported.erase(std::ranges::unique(supported,{},key).begin(),supported.end());
    if (supported.size() >= 3) {
        std::vector<Point2d> hull;
        const auto cross = [](Point2d p,Point2d q,Point2d r) {
            return (q.x-p.x)*(r.y-p.y)-(q.y-p.y)*(r.x-p.x);
        };
        const auto append = [&](Point2d p,std::size_t start) {
            while (hull.size() > start+1 && cross(hull[hull.size()-2],hull.back(),p) <= 0)
                hull.pop_back();
            hull.push_back(p);
        };
        for (const auto &p : supported)
            append(p,0);
        const auto bottom = hull.size()-1;
        for (std::size_t i = supported.size()-1; i > 0; --i)
            append(supported[i-1],bottom);
        if (hull.size() >= 4)
            for (const auto &p : gap_rays) {
                bool in = true;
                for (std::size_t i = 1; i < hull.size(); ++i)
                    in &= cross(hull[i-1],hull[i],p) >= 0;
                result.gap_inside_support_hull += in;
            }
    }
}
PlaneReplay verify_plane(const fs::path &p,std::size_t attached,const Table &sources,const Table &claims,
                         const std::map<std::size_t,Axes> &poses,const Lens &lens,
                         const LensApertureEvidence *aperture) {
    require(attached < sources.size() && !poses.contains(attached),"Plane attachment changed a rig pose");
    const auto model = plane_projection(p/"plane-map.csv");
    const auto acquired = [](Point2d work,Grid g) {
        return Point2d{(work.x+.5)*g.width/g.work_w-.5,(work.y+.5)*g.height/g.work_h-.5};
    };
    std::set<std::size_t> visited;
    std::map<std::size_t,std::vector<std::string>> heldout;
    PlaneReplay result;
    for (const auto &r : csv(p/"observations.csv",16)) {
        const auto id = index(r[0]),j = index(r[1]);
        const auto &c = claims.at(id);
        const bool left = index(c[1]) == attached;
        require(visited.insert(id).second && index(c[0]) == id && index(c[left?2:1]) == j &&
                    index(c[left?1:2]) == attached && poses.contains(j) && c[7] == r[2],
                "Plane verification received a different held-out claim");
        const auto a = grid(sources[attached]),b = grid(sources[j]);
        const auto x = acquired({number(c[left?3:5]),number(c[left?4:6])},a);
        const auto y = acquired({number(c[left?5:3]),number(c[left?6:4])},b);
        require(std::hypot(x.x-number(r[4]),x.y-number(r[5])) < 1e-8 &&
                    std::hypot(y.x-number(r[6]),y.y-number(r[7])) < 1e-8,
                "Plane observation moved an archived native endpoint");
        const auto pair = plane_error(model,x,y,a,b,poses.at(j),lens,false);
        require(std::abs(pair-number(r[3])) < 1e-7,
                "Archived plane transfer differs from the independent ray projection");
        if (index(r[10]))
            require(std::abs(number(r[8])-y.x) <= 8+1e-8 && std::abs(number(r[9])-y.y) <= 8+1e-8,
                    "Plane patch measurement moved beyond the original search window");
        const auto drift = number(r[13]),colour = number(r[14]);
        const bool accepted = r[2] == "1" && r[15] == "native_match_measured" &&
                              drift >= 0 && drift <= 2 && colour >= 0 && colour <= .06;
        require(index(r[12]) == std::size_t(accepted),"Plane match bypassed the original RGB gate");
        ++result.trials;
        result.working_heldout_inliers += r[2] == "1" && pair >= 0 && pair <= 2.5;
        result.native_pass += accepted;
        if (r[2] == "1")
            heldout.emplace(id,r);
    }
    for (const auto &c : claims) {
        const auto a = index(c[1]),b = index(c[2]);
        require(visited.contains(index(c[0])) == ((a == attached && poses.contains(b)) ||
                                                 (b == attached && poses.contains(a))),
                "Plane replay omitted one of the received claims");
    }
    if (fs::exists(p/"native-refit-map.csv")) {
        const auto changed = plane_projection(p/"native-refit-map.csv");
        require(changed.source_axis == model.source_axis && changed.world_axis == model.world_axis,
                "Original plane refit changed the oriented hemisphere");
        std::set<std::size_t> measured;
        for (const auto &r : csv(p/"fixed-original-anchors.csv",4)) {
            const auto i = index(r[0]),j = index(r[1]);
            const auto &old = heldout.at(i);
            require(index(old[1]) == j && index(old[10]) == 1 && measured.insert(i).second,
                    "Plane refit changed its held-out original anchor set");
            const auto a = grid(sources.at(attached)),b = grid(sources.at(j));
            const Point2d x{number(old[4]),number(old[5])},y{number(old[8]),number(old[9])};
            const auto e0 = plane_error(model,x,y,a,b,poses.at(j),lens,true);
            const auto e1 = plane_error(changed,x,y,a,b,poses.at(j),lens,true);
            require(std::abs(e0-number(r[2])) < 1e-7 && std::abs(e1-number(r[3])) < 1e-7,
                    "Native plane anchor errors differ from independent ray transfer");
            if (e0 > 2 && e1 >= 0 && e1 <= 2 &&
                (!result.example || e0-e1 > result.example->before-result.example->after)) {
                const auto u = *unproject(x,a,lens);
                const auto visual = [&](const PlaneProjection &m) {
                    return project_ray(local(poses.at(j),local(m.forward,u)),b,lens);
                };
                const auto before = visual(model),after = visual(changed);
                if (before && after)
                    result.example = AnchorExample{i,attached,j,y,*before,*after,e0,e1};
            }
            ++result.original_anchors;
        }
        for (const auto &[i,r] : heldout)
            require(measured.contains(i) == (index(r[10]) == 1),"Plane refit omitted a measured fixed anchor");
        for (const auto &r : csv(p/"refit-original-rgb.csv",9)) {
            const auto i = index(r[2]);
            const auto &old = heldout.at(i);
            require(index(r[0]) == attached && r[1] == old[1] && r[3] == old[4] && r[4] == old[5],
                    "Plane refit moved an audited patch centre");
            const auto drift = number(r[5]),colour = number(r[6]);
            const bool valid = r[8] == "native_match_measured" && drift >= 0 && drift <= 2 && colour >= 0 && colour <= .06;
            require(index(r[7]) == std::size_t(valid),"Plane refit crossed the fixed original RGB limit");
            heldout.erase(i);
            ++result.refit_rgb_trials;
            result.refit_rgb_pass += valid;
        }
        require(heldout.empty(),"Refit RGB audit omitted at least one original patch");
    }
    verify_floor_orientation(p,attached,sources,poses,lens,aperture,result);
    return result;
}
#include "verify_fisheye_floor_recovery.inc"
} // namespace

#include "verify_fisheye_floor_recovery_api.inc"

#include "verify_fisheye_transport_aligned.inc"

panorama::fisheye_cli::MixedBlendEvidence panorama::fisheye_cli::select_mixed_colour(
        const fs::path &direct,const fs::path &scratch,const RgbImage &owners,
        const SphericalComposition &composition,const SphericalSourceSampler &sample,bool refine_transition,
        const FactorySeamGeometry *geometry,const fs::path &physical_reference,bool collect_colour_conflicts,
        const MixedRasterCheck &orientation_check,bool compare_seam_energy,bool feather_overlap) {
#ifndef PANORAMA_HAVE_OPENCV_BLENDING
    (void)compare_seam_energy;
    (void)feather_overlap;
    (void)scratch;
    (void)owners;
    (void)composition;
    (void)sample;
    (void)refine_transition;
    (void)geometry;
    (void)physical_reference;
    (void)collect_colour_conflicts;
    (void)orientation_check;
    return {direct};
#else
    const auto w=owners.width,h=owners.height,area=w*h;
    const auto cameras=composition.applied_gains.size();
    require(cameras>=2 && cameras<=maximum_spherical_sources && composition.owner.size()==area,
            "Mixed blend did not receive valid gains and source ownership");
    SeamProjectionEvidence seam{owners,{nullptr,stbi_image_free},{}};
    for(const auto &gain:composition.applied_gains)seam.gains.push_back(gain);
    int rw=0,rh=0,channels=0;
    seam.rgba.reset(stbi_load(direct.string().c_str(),&rw,&rh,&channels,4));
    require(seam.rgba && rw==int(w) && rh==int(h) && channels==4,"Mixed blend needs the recorded RGBA raster");
    SeamSamples samples(cameras*area);
    for(std::size_t f=0;f<cameras;++f)
        for(std::size_t p=0;p<area;++p)
            if(const auto value=sample(f,p,w))
                samples.set(f*area+p,{value->linear_rgb,1,value->optical_radius_squared});
    const auto base=audit_colour_png(direct,seam,samples,w,h,{},{},{},true);
    MixedBlendEvidence evidence{direct,base.conflicts_after,base.conflicts_after,0};
    render_full_multiband_view(scratch,direct,seam,samples,w,h,false,composition.covered<area,true,{},true);
    const auto path=scratch/"transition-preview.png";
    const auto check_details=[&](const fs::path &candidate,const SeamProjectionEvidence &reference) {
        std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> bytes(
            stbi_load(candidate.string().c_str(),&rw,&rh,&channels,4),stbi_image_free);
        require(bytes && rw==int(w) && rh==int(h) && channels==4,"Mixed detail audit needs the recorded candidate");
        const ColourRasterSamples source{reference,samples,area};
        const auto original=reference.rgba.get();
        std::size_t checked=0,weakened=0;
        const auto inspect=[&](std::size_t p,std::size_t q) {
            if(std::equal(bytes.get()+4*p,bytes.get()+4*p+3,original+4*p) &&
               std::equal(bytes.get()+4*q,bytes.get()+4*q+3,original+4*q))return;
            const auto expected=factory_detail_gradient(source,p,q);
            if(!expected)return;
            ++checked;
            const auto gradient=[&](const std::uint8_t *image) {
                return factory_encoded_luminance(image+4*q,source.linear)-
                       factory_encoded_luminance(image+4*p,source.linear);
            };
            const auto old=gradient(original),now=gradient(bytes.get());
            weakened+=now<std::min(old,*expected-local_rgb_limit) || now>std::max(old,*expected+local_rgb_limit);
        };
        for(std::size_t p=0;p<area;++p) {
            inspect(p,p-p%w+(p%w+1)%w);
            if(p+w<area)inspect(p,p+w);
        }
        return std::pair(checked,weakened);
    };
    const auto remember_conflicts=[&](MixedBlendEvidence &result,const ColourAudit &audit) {
        if(!collect_colour_conflicts)return;
        result.colour_conflict_edges.clear();
        for(const auto &edge:audit.residuals)
            result.colour_conflict_edges.emplace_back(std::minmax(edge.from,edge.to));
        std::ranges::sort(result.colour_conflict_edges);
    };
    const auto verify_transfer=[&](MixedBlendEvidence result,const ColourAudit &selected_audit) {
        remember_conflicts(result,selected_audit);
        if(physical_reference.empty())return result;
        SeamProjectionEvidence reference{owners,{nullptr,stbi_image_free},seam.gains};
        reference.rgba.reset(stbi_load(physical_reference.string().c_str(),&rw,&rh,&channels,4));
        require(reference.rgba && rw==int(w) && rh==int(h) && channels==4,
                "Transport validation needs the original-colour projection");
        const auto raw=audit_colour_png(physical_reference,reference,samples,w,h,{},{},{},true);
        const auto guarded=scratch/"transport-checked.png";
        fs::copy_file(result.selected,guarded);
        const auto constrained=constrain_factory_blend_edges(guarded,reference,samples,w,h,true);
        const auto restored=restore_selected_details(guarded,reference,samples,w,h,{},{},{});
        auto final=audit_colour_png(guarded,reference,samples,w,h,{},{},{},true);
        auto [checked,weak]=check_details(guarded,reference);
        auto final_raster=guarded;
        if(orientation_check && geometry && refine_transition && final.safe && !weak && final.conflicts_after) try {
            if(auto polished=improve_transported_tone(scratch,guarded,reference,samples,w,h,*geometry,final,
                                                    orientation_check,check_details)) {
                final_raster=std::move(polished->raster);
                final=std::move(polished->audit);
                checked=polished->details;
            }
        } catch(const std::exception &error) {
            std::cerr<<"Transport follow-up retained the verified raster: "<<error.what()<<'\n';
        }
        result.transport_verified=final.safe && !weak && final.conflicts_after<=raw.conflicts_after &&
                                  raw.unmeasured_cross_edges==final.unmeasured_cross_edges;
        std::ofstream audit(scratch/"transport-audit.json");
        audit<<"{\"accepted\":"<<std::boolalpha<<result.transport_verified<<",\"raster_safe\":"<<final.safe
             <<",\"colour_before\":"<<raw.conflicts_after<<",\"colour_after\":"<<final.conflicts_after
             <<",\"unmeasured_unchanged\":"<<(raw.unmeasured_cross_edges==final.unmeasured_cross_edges)
             <<",\"checked_details\":"<<checked<<",\"weakened_details\":"<<weak
             <<",\"channel_edits\":"<<constrained<<",\"restored_pixels\":"<<restored<<"}\n";
        finish(audit);
        if(result.transport_verified) {
            remember_conflicts(result,final);
            result.before=raw.conflicts_after;
            result.after=final.conflicts_after;
            result.measured_details=checked;
            result.selected=final_raster;
            result.tone_pixels=final.changed_pixels;
            result.tone_reviewed=true;
            result.aligned_tone_reviewed=false;
            result.tone_mask=scratch/"transport-colour-mask.png";
            const std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> pixels(
                stbi_load(final_raster.string().c_str(),&rw,&rh,&channels,4),stbi_image_free);
            require(pixels && rw==int(w) && rh==int(h) && channels==4,
                    "Could not bind the transported colour mask to the selected PNG");
            RgbImage mask{w,h,std::vector<std::uint8_t>(3*area)};
            for(std::size_t p=0;p<area;++p)if(!std::equal(pixels.get()+4*p,pixels.get()+4*p+3,reference.rgba.get()+4*p))
                std::fill_n(mask.pixels.begin()+3*p,3,255);
            write_rgb_png(result.tone_mask,mask);
            std::ofstream proof(scratch/"mixed-tone-review.json");
            proof<<std::setprecision(17)<<"{\"decision\":\"source_coordinate_transport_verified\",\"before\":"
                 <<result.before<<",\"after\":"<<result.after<<",\"edited_pixels\":"<<result.tone_pixels
                 <<",\"checked_details\":"<<checked<<",\"weakened_details\":"<<weak
                 <<",\"seam_energy_before\":"<<raw.seam_energy_after<<",\"seam_energy_after\":"<<final.seam_energy_after<<"}\n";
            finish(proof);
            std::ofstream ledger(scratch/"mixed-colour-residuals.csv");
            ledger<<std::setprecision(17)<<"from,to,first_source,second_source,excess,clipped_source_mask\n";
            for(const auto &edge:final.residuals)
                if(!edge.subpixel_witness)
                    ledger<<edge.from<<','<<edge.to<<','<<edge.first_frame<<','<<edge.second_frame
                          <<','<<edge.after<<','<<unsigned(edge.clipped_owner_mask)<<'\n';
            finish(ledger);
            fs::remove(scratch/"aligned-tone-review.json");
        }
        return result;
    };
    if(!fs::is_regular_file(path))return verify_transfer(evidence,base);
    constrain_factory_blend_edges(path,seam,samples,w,h,true);
    const auto result=audit_colour_png(path,seam,samples,w,h,{},{},{},true);
    const auto [checked,weakened]=check_details(path,seam);
    // Equal conflict counts do not imply equal stitching. Only in a
    // projection retry can a checked blend win on net gradient energy.
    // Charge all new internal excess to the candidate, not just seam rows.
    const bool smoother=compare_seam_energy && result.conflicts_after==base.conflicts_after &&
        result.seam_energy_after+result.internal_energy_increase<base.seam_energy_after;
    const bool adopt=result.safe && (result.conflicts_after<base.conflicts_after || smoother) &&
        result.unmeasured_cross_edges==base.unmeasured_cross_edges && !weakened;
    if(adopt)evidence={path,base.conflicts_after,result.conflicts_after,checked};
    std::ofstream report(scratch/"mixed-blend.json");
    report<<"{\"accepted\":"<<std::boolalpha<<adopt<<",\"before\":"<<base.conflicts_after
          <<",\"candidate\":"<<result.conflicts_after<<",\"detail_edges\":"<<checked
          <<",\"weakened_details\":"<<weakened;
    if(compare_seam_energy)report<<std::setprecision(17)<<",\"net_energy_gain\":"
        <<base.seam_energy_after-result.seam_energy_after-result.internal_energy_increase;
    report<<"}\n";
    finish(report);
    if(!refine_transition || !evidence.after)
        return verify_transfer(evidence,adopt?result:base);

    const auto &selected=adopt?result:base;
    const auto tone_base=evidence.selected;
    const ColourAudit *final_proof=&selected;
    std::optional<ColourAudit> tone;
    std::size_t tone_details=0,weakened_tone=0;
    const auto stage=scratch/"local-transition";
    const auto candidate=stage/"transition-raster.png";
    const auto read_tone_reference=[&](const fs::path &raster) {
        SeamProjectionEvidence reference{owners,{nullptr,stbi_image_free},seam.gains};
        reference.rgba.reset(stbi_load(raster.string().c_str(),&rw,&rh,&channels,4));
        require(reference.rgba && rw==int(w) && rh==int(h) && channels==4,
                "Mixed tone prior must be the exact selected raster");
        return reference;
    };
#include "fisheye_gap/overlap_trial.inc"
    std::string_view decision="retained_verified_blend";
    try {
        const auto frozen=read_tone_reference(tone_base);
        fs::create_directory(stage);
        render_display_transition({stage,std::nullopt,true},evidence.selected,selected,frozen,samples,w,h,{},{},{});
        tone=audit_colour_png(candidate,frozen,samples,w,h,{},{},{},true);
        const auto direct_check=audit_colour_png(candidate,seam,samples,w,h,{},{},{},true);
        const auto [relative_details,relative_weak]=check_details(candidate,frozen);
        const auto [direct_details,direct_weak]=check_details(candidate,seam);
        tone_details=relative_details;
        weakened_tone=relative_weak+direct_weak;
        if(tone->safe && direct_check.safe && !weakened_tone && tone->changed_pixels &&
           tone->conflicts_before==selected.conflicts_after && tone->conflicts_after<selected.conflicts_after &&
           tone->unmeasured_cross_edges==selected.unmeasured_cross_edges &&
           tone->seam_energy_after<selected.seam_energy_after) {
            evidence={candidate,base.conflicts_after,tone->conflicts_after,direct_details,tone->changed_pixels};
            evidence.tone_mask=stage/"transition-mask.png";
            final_proof=&*tone;
            decision="adopted";
        }
    } catch(const std::exception &error) {
        std::cerr<<"Mixed tone retained the verified raster: "<<error.what()<<'\n';
        decision="verification_unavailable";
    }
    std::optional<ColourAudit> aligned_proof;
    if(geometry && !final_proof->residuals.empty()) {
        std::set<RepairEdge> confirmed;
        for(const auto &edge:geometry->edges)
            if(edge.primary==FactoryEdgeStatus::aligned)
                confirmed.insert(std::minmax(edge.from,edge.to));
        std::vector<RepairEdge> eligible;
        for(const auto &edge:final_proof->residuals)
            if(!edge.subpixel_witness && confirmed.contains(std::minmax(edge.from,edge.to)))
                eligible.emplace_back(edge.from,edge.to);
        if(!eligible.empty()) {
            const auto aligned_stage=scratch/"aligned-transition";
            const auto previous_conflicts=final_proof->conflicts_after;
            const auto previous_energy=final_proof->seam_energy_after;
            std::size_t aligned_details=0,aligned_weak=0,aligned_changes=0;
            std::string_view aligned_decision="retained_verified_blend";
            try {
                const auto aligned_candidate=aligned_stage/"candidate.png";
                // The solver proposes a colour field. Its PNG must pass the
                // guards even when the unconstrained field was rejected.
                (void)try_aligned_tone(aligned_stage,evidence.selected,seam,samples,w,h,{},*final_proof,eligible,{});
                if(fs::is_regular_file(aligned_candidate)) {
                    const auto previous=read_tone_reference(evidence.selected);
                    constrain_factory_blend_edges(aligned_candidate,previous,samples,w,h,true);
                    aligned_proof=audit_colour_png(aligned_candidate,previous,samples,w,h,{},{},{},true);
                    const auto direct_check=audit_colour_png(aligned_candidate,seam,samples,w,h,{},{},{},true);
                    const auto first=read_tone_reference(tone_base);
                    const auto cumulative=audit_colour_png(aligned_candidate,first,samples,w,h,{},{},{},true);
                    const auto [relative_details,relative_weak]=check_details(aligned_candidate,previous);
                    const auto [direct_details,direct_weak]=check_details(aligned_candidate,seam);
                    const auto [cumulative_details,cumulative_weak]=check_details(aligned_candidate,first);
                    aligned_details=relative_details;
                    aligned_weak=relative_weak+direct_weak+cumulative_weak;
                    if(aligned_proof->safe && direct_check.safe && cumulative.safe && !aligned_weak &&
                       aligned_proof->changed_pixels && aligned_proof->conflicts_before==previous_conflicts &&
                       aligned_proof->conflicts_after<previous_conflicts &&
                       aligned_proof->unmeasured_cross_edges==final_proof->unmeasured_cross_edges &&
                       aligned_proof->seam_energy_after<previous_energy) {
                        const auto png=read_tone_reference(aligned_candidate);
                        RgbImage mask{w,h,std::vector<std::uint8_t>(3*area)};
                        for(std::size_t p=0;p<area;++p)
                            if(!std::equal(png.rgba.get()+4*p,png.rgba.get()+4*p+3,first.rgba.get()+4*p))
                                std::fill_n(mask.pixels.data()+3*p,3,255);
                        const auto mask_file=aligned_stage/"combined-tone-mask.png";
                        write_rgb_png(mask_file,mask);
                        evidence.tone_mask=mask_file;
                        evidence.selected=aligned_candidate;
                        evidence.after=aligned_proof->conflicts_after;
                        evidence.tone_pixels=cumulative.changed_pixels;
                        evidence.measured_details=direct_details;
                        tone_details=cumulative_details;
                        weakened_tone=cumulative_weak;
                        aligned_changes=aligned_proof->changed_pixels;
                        final_proof=&*aligned_proof;
                        aligned_decision="adopted";
                        decision="adopted";
                    }
                }
            } catch(const std::exception &error) {
                std::cerr<<"Mixed aligned tone retained the verified raster: "<<error.what()<<'\n';
                aligned_decision="verification_unavailable";
            }
            evidence.aligned_tone_reviewed=true;
            std::ofstream proof(scratch/"aligned-tone-review.json");
            proof<<std::setprecision(17)<<"{\"decision\":\""<<aligned_decision<<"\",\"confirmed_residual_edges\":"
                 <<eligible.size()<<",\"before\":"<<previous_conflicts<<",\"after\":"<<evidence.after
                 <<",\"edited_pixels\":"<<aligned_changes<<",\"checked_details\":"<<aligned_details
                 <<",\"weakened_details\":"<<aligned_weak<<",\"seam_energy_before\":"<<previous_energy
                 <<",\"seam_energy_after\":"<<final_proof->seam_energy_after<<"}\n";
            finish(proof);
        }
    }
    evidence.tone_reviewed=true;
    std::ofstream proof(scratch/"mixed-tone-review.json");
    proof<<std::setprecision(17)<<"{\"decision\":\""<<decision<<"\",\"before\":"<<selected.conflicts_after
         <<",\"after\":"<<evidence.after<<",\"edited_pixels\":"<<evidence.tone_pixels
         <<",\"checked_details\":"<<tone_details<<",\"weakened_details\":"<<weakened_tone
         <<",\"seam_energy_before\":"<<selected.seam_energy_after
         <<",\"seam_energy_after\":"<<final_proof->seam_energy_after<<"}\n";
    finish(proof);
    std::ofstream ledger(scratch/"mixed-colour-residuals.csv");
    ledger<<std::setprecision(17)<<"from,to,first_source,second_source,excess,clipped_source_mask\n";
    for(const auto &edge:final_proof->residuals)
        if(!edge.subpixel_witness)
            ledger<<edge.from<<','<<edge.to<<','<<edge.first_frame<<','<<edge.second_frame
                  <<','<<edge.after<<','<<unsigned(edge.clipped_owner_mask)<<'\n';
    finish(ledger);
    return verify_transfer(evidence,*final_proof);
#endif
}

panorama::fisheye_cli::FactoryBlendAudit panorama::fisheye_cli::blend_factory_capture(
        const fs::path &direct, const fs::path &blend_directory, const RgbImage &owners,
        const SphericalComposition &composition, const SphericalSourceSampler &sample, bool constrain_edges) {
#ifndef PANORAMA_HAVE_OPENCV_BLENDING
    (void)direct;
    (void)blend_directory;
    (void)owners;
    (void)composition;
    (void)sample;
    (void)constrain_edges;
    throw std::logic_error("Factory calibration output requires the OpenCV multiband build");
#else
    const auto w = owners.width, h = owners.height, area = w*h;
    require(composition.applied_gains.size() == 2 && composition.owner.size() == area,
            "Factory result does not have two measured source gains");
    SeamProjectionEvidence seam{owners, {nullptr, stbi_image_free}, {}};
    for (const auto &gain : composition.applied_gains)
        seam.gains.push_back(gain);
    int width = 0, height = 0, channels = 0;
    seam.rgba.reset(stbi_load(direct.string().c_str(), &width, &height, &channels, 4));
    require(seam.rgba && width == int(w) && height == int(h) && channels == 4,
            "Factory blend requires the exact direct RGBA export");

    SeamSamples samples(2*area);
    for (std::size_t p = 0; p < area; ++p) {
        for (std::size_t f = 0; f < 2; ++f)
            if (const auto observed = sample(f, p, w))
                samples.set(f*area+p, {observed->linear_rgb, 1, observed->optical_radius_squared});
        const auto code = seam.sources.pixels[3*p+1];
        const auto *rgba = seam.rgba.get()+4*p;
        require((code == 0 && rgba[3] == 0) || (code >= 1 && code <= 2 && rgba[3] == 255),
                "Factory export has inconsistent source ownership and alpha");
        if (!code)
            continue;
        const auto f = code-1;
        const auto observed = samples[f*area+p];
        require(observed.validity == 1, "Recorded factory owner has no original interpolation taps");
        auto rgb = observed.linear;
        for (std::size_t c = 0; c < rgb.size(); ++c)
            rgb[c] *= composition.applied_gains[f][c];
        const auto encoded = encode(rgb);
        for (std::size_t c = 0; c < encoded.size(); ++c)
            require(std::abs(int(encoded[c])-int(rgba[c])) <= 1,
                    "Recorded factory RGB did not reproduce from the selected source");
    }
    auto prior = audit_colour_png(direct, seam, samples, w, h, {}, {}, {}, true);
    const auto initial = prior.conflicts_after;
    const auto partial = composition.covered < area;
    render_full_multiband_view(blend_directory, direct, seam, samples, w, h, false, partial, true);
    const auto candidate_path = blend_directory/"transition-preview.png";
    if (!fs::is_regular_file(candidate_path)) {
        if (constrain_edges && initial) try {
            RgbImage rgb=composition.rgb;
            const std::span<const std::uint8_t> recorded(seam.rgba.get(),4*area);
            const auto repair=repair_display_seams(rgb,recorded,seam,samples,{},{},{},nullptr,true);
            if (repair.steps) {
                const auto path=blend_directory/"direct-tone.png";
                std::vector<double> alpha(area);
                for (std::size_t p=0;p<area;++p)
                    alpha[p]=recorded[4*p+3]/255.;
                write_fractional_coverage_png(path,rgb,alpha);
                const auto restored=constrain_factory_blend_edges(path,seam,samples,w,h,true);
                auto corrected=audit_colour_png(path,seam,samples,w,h,{},{},{},true);
                const auto detail=audit_factory_local_tone(path,seam,samples,w,h,blend_directory/"direct-tone-mask.png");
                const bool take=corrected.safe && !detail.weakened_details && !detail.unsupported_pixels &&
                    corrected.unmeasured_cross_edges.size()<=prior.unmeasured_cross_edges.size() &&
                    corrected.conflicts_after<initial && corrected.seam_energy_after<prior.seam_energy_after;
                std::ofstream proof(blend_directory/"direct-tone.json");
                proof<<std::boolalpha<<std::setprecision(17)
                     <<"{\"accepted\":"<<take<<",\"source_supported_detail_edges\":"<<detail.measured_details
                     <<",\"detail_regressions\":"<<detail.weakened_details
                     <<",\"unsupported_edited_pixels\":"<<detail.unsupported_pixels
                     <<",\"edited_pixels\":"<<corrected.changed_pixels
                     <<",\"colour_conflicts\":"<<corrected.conflicts_after
                     <<",\"interior_energy_increase\":"<<corrected.internal_energy_increase<<"}\n";
                finish(proof);
                if (take)
                    return {std::move(corrected),initial,std::nullopt,restored,false,std::nullopt,false,"local_tone_selected",true};
                return {std::move(prior),initial,std::nullopt,0,false,std::nullopt,false,"local_tone_not_verified"};
            }
        } catch (const std::exception &error) {
            std::cerr<<"Factory local tone: "<<error.what()<<'\n';
            return {std::move(prior),initial,std::nullopt,0,false,std::nullopt,false,"could_not_verify_local_tone"};
        }
        return {std::move(prior), initial, std::nullopt, 0, false, std::nullopt, false,"multiband_rejected_before_encoding"};
    }
    auto candidate = audit_colour_png(candidate_path, seam, samples, w, h, {}, {}, {}, true);
    const auto trial_conflicts = candidate.conflicts_after;
    const auto limited_path = blend_directory/"edge-limited.png";
    std::optional<ColourAudit> limited;
    std::size_t limited_restored = 0;
    std::string_view decision = "not_needed";
    if (constrain_edges && !candidate.safe) {
        try {
            fs::copy_file(candidate_path, limited_path);
            limited_restored = constrain_factory_blend_edges(limited_path, seam, samples, w, h);
            limited = audit_colour_png(limited_path, seam, samples, w, h, {}, {}, {}, true);
        } catch (const std::exception &error) {
            decision = "could_not_verify_edge_projection";
            std::cerr << "Factory edge projection: " << error.what() << '\n';
        }
    }
    const auto restored = candidate.safe ? 0 :
        restore_selected_details(candidate_path, seam, samples, w, h, {}, {}, {});
    if (restored)
        candidate = audit_colour_png(candidate_path, seam, samples, w, h, {}, {}, {}, true);
    const bool take = candidate.safe && candidate.unmeasured_cross_edges.size() <= prior.unmeasured_cross_edges.size() &&
                      candidate.conflicts_after < initial && candidate.worsened_internal_edges.empty();
    const auto limited_conflicts=limited ? std::optional(limited->conflicts_after) : std::nullopt;
    const auto &reference=take ? candidate : prior;
    const auto introduces_no_conflict=[&](const ColourAudit &proposed) {
        return std::ranges::all_of(proposed.residuals,[&](const auto &edge) {
            return std::ranges::any_of(reference.residuals,[&](const auto &previous) {
                return edge.from == previous.from && edge.to == previous.to && edge.after <= previous.after;
            });
        });
    };
    if (limited)
        decision = limited->internal_energy_increase > reference.internal_energy_increase
            ? "interior_gradient_regression" : "no_safe_seam_improvement";
    if (limited && limited->safe &&
        limited->unmeasured_cross_edges.size() <= reference.unmeasured_cross_edges.size() &&
        limited->conflicts_after < reference.conflicts_after &&
        limited->seam_energy_after <= reference.seam_energy_after &&
        limited->internal_energy_increase <= reference.internal_energy_increase &&
        introduces_no_conflict(*limited) &&
        limited->worsened_internal_edges.empty()) {
        fs::rename(limited_path,candidate_path);
        return {std::move(*limited), initial, trial_conflicts, limited_restored, true, limited_conflicts, true, "selected"};
    }
    return {take ? std::move(candidate) : std::move(prior), initial, trial_conflicts, restored, take, limited_conflicts, false,
            decision};
#endif
}

std::vector<std::optional<panorama::fisheye_cli::DuplicateAuditCamera>>
panorama::fisheye_cli::read_duplicate_audit_cameras(const fs::path &rig,const fs::path &certified_circles) {
    const auto lens=optical_model(rig/"metrics.json");
    const FisheyeOriginalRig optics{lens.projection,lens.focal,lens.bend,{},lens.shift,lens.outer_bend,lens.profile,
                                    lens.view_centres};
    const auto sources=csv(rig/"sources.csv",6);
    const auto circles=certified_circles.empty() ? Table{} : csv(certified_circles,13);
    require(certified_circles.empty() || circles.size()==sources.size(),
            "Duplicate audit aperture rows do not match the selected rig");
    std::vector<std::optional<DuplicateAuditCamera>> cameras(sources.size());
    for (const auto &row:csv(rig/"poses.csv",10)) {
        const auto frame=index(row[0]);
        auto &camera=cameras.at(frame);
        const auto &source=sources.at(frame);
        require(!camera && index(source[0])==frame,"Duplicate audit source ledger disagrees with camera poses");
        const auto columns=rotation(row);
        // Each column of camera-to-world is a row of world-to-camera.
        const Homography inverse{columns[0][0],columns[0][1],columns[0][2],
                                 columns[1][0],columns[1][1],columns[1][2],
                                 columns[2][0],columns[2][1],columns[2][2]};
        const SeriesFrame working{index(source[3]),index(source[4])};
        camera=DuplicateAuditCamera{optics.sensor(working,frame),inverse,working,index(source[1]),index(source[2]),
                                    std::stoull(source[5]),{}};
        if (!circles.empty()) {
            const auto &c=circles.at(frame);
            require(index(c[0])==frame,"Duplicate audit aperture row has a different frame");
            if (c[1]=="1" && c[2]=="1") {
                const auto radius=number(c[5]),safe=number(c[6]);
                require(safe>0. && radius>=safe,"Invalid certified duplicate audit circle");
                camera->certified_circle=CircularFisheyeAperture{{number(c[3]),number(c[4])},radius,safe};
            }
        }
    }
    return cameras;
}

int panorama::fisheye_cli::verify(int argc,char **argv,Verification *result,bool measure_dim_rim,
                                 const DisplayTransitionRequest *display,FloorContourSources *contour_sources) try {
    if (argc==2 && std::string_view(argv[1])=="--verify-local-colour-models") {
        verify_local_colour_models();
        return 0;
    }
    if (argc==2 && std::string_view(argv[1])=="--verify-reference-edge") {
        verify_reference_edge_agreement();
        return 0;
    }
    if (argc==2 && std::string_view(argv[1])=="--verify-colour-rim-protection") {
        verify_colour_rim_protection();
        return 0;
    }
    if (argc==2 && std::string_view(argv[1])=="--verify-seam-segment-support") {
        verify_seam_segment_support();
        return 0;
    }
    if (argc==2 && std::string_view(argv[1])=="--verify-radial-profile-replay") {
        verify_radial_profile_replay();
        return 0;
    }
    if (argc==2 && std::string_view(argv[1])=="--verify-floor-geometry-protection") {
        verify_floor_geometry_protection();
        return 0;
    }
#ifdef PANORAMA_HAVE_OPENCV_BLENDING
    if (argc==2 && std::string_view(argv[1])=="--verify-full-multiband-precision") {
        verify_full_multiband_precision();
        return 0;
    }
    if (argc==2 && std::string_view(argv[1])=="--verify-factory-direct-fallback") {
        constexpr std::size_t w=128, h=64;
        const auto stamp=std::chrono::steady_clock::now().time_since_epoch().count();
        const auto work=fs::temp_directory_path()/("panorama-factory-fallback-"+std::to_string(stamp));
        require(fs::create_directory(work),"Could not create isolated factory test directory");
        struct TemporaryDirectory {
            fs::path path;
            ~TemporaryDirectory() {
                std::error_code error;
                fs::remove_all(path,error);
            }
        } temporary{work};

        const RgbImage rgb{w,h,std::vector<std::uint8_t>(3*w*h,96)};
        const RgbImage alpha{w,h,std::vector<std::uint8_t>(3*w*h,255)};
        RgbImage owner{w,h,std::vector<std::uint8_t>(3*w*h)};
        SphericalComposition basis;
        basis.owner.resize(w*h);
        basis.covered=w*h;
        basis.applied_gains={{1.,1.,1.},{1.,1.,1.}};
        for (std::size_t p=0;p<w*h;++p) {
            basis.owner[p]=(p%w)>=w/2;
            owner.pixels[3*p+1]=basis.owner[p]+1;
        }
        const auto colour=srgb_to_linear(96./255.);
        const SphericalSourceSampler sample=[&](std::size_t,std::size_t,std::size_t) {
            return SphericalSourceSample{{colour,colour,colour},0.};
        };
        const auto direct=work/"direct.png";
        const auto blend=work/"blend";
        write_coverage_png(direct,rgb,alpha);
        const auto selected=blend_factory_capture(direct,blend,owner,basis,sample);
        require(!selected.used_multiband && !selected.initial_blend_conflicts &&
                !fs::exists(blend/"transition-preview.png") && fs::is_regular_file(direct) &&
                selected.selected.safe && selected.selected.conflicts_after==0 &&
                selected.selected.measured_cross_edges==2*h,
                "A withheld multiband candidate must preserve the audited direct factory export");
        return 0;
    }
#endif
    if (argc==2 && std::string_view(argv[1])=="--verify-rim-area-weights") {
        verify_rim_area_weights();
        return 0;
    }
    require(argc >= 4,"Supply FISHEYE_RUN [--anchor-example PNG | --anchor-regression PNG] [--plane DIR FRAME] [--view-consistency DIR] [--aperture DIR [--native-baseline-audit OUTPUT] [--native-track-audit OUTPUT [--close-native-tracks] [--joint-native-tracks] [--local-native-tracks [--measure-native-mesh-anchors]]] [--rim-preview PNG] [--seams DIR [--render-local-overlap OUTPUT] [--local-overlap-proof DIR] [--repair-frozen-seam OUTPUT] [--render-frozen-colour OUTPUT | --verify-frozen-colour PNG] [--against-seams DIR] [--native-radial] [--measured-rim DIR] [--render-rim-area DIR | --verify-rim-area DIR [--merge-rim-area DIR]] [--floor-patch DIR ADDITIONAL_JPEG [--render-floor-colour-view OUTPUT PNG]] [--merge-local-floor OUTPUT]]] followed by the exact original photos");
    const fs::path root(argv[1]);
    std::optional<fs::path> example,plane_path,aperture_path,rim_preview,seam_path,previous_seam_path,view_consistency;
    std::optional<fs::path> measured_rim,rim_area_output,rim_area_proof,rim_area_merge;
    std::optional<fs::path> native_baseline_audit;
    std::optional<fs::path> native_track_audit;
    std::optional<fs::path> local_overlap_output;
    std::optional<fs::path> local_overlap_proof;
    std::optional<fs::path> frozen_seam_output;
    std::optional<fs::path> frozen_colour_output,frozen_colour_proof;
    std::optional<std::pair<fs::path,fs::path>> selected_seam_proof;
    bool restore_selected_candidate=false;
    bool repair_selected_boundaries=false;
    bool verify_encoded_split_seams=false,verify_wide_seams=false;
    std::optional<fs::path> source_repair_output,saturated_tone_output,aligned_tone_output;
    std::optional<std::pair<fs::path,fs::path>> multiband_view;
    bool block_exposure=false,partial_multiband=false,floor_contours=false,coupled_seams=false;
    bool private_multiband_proposal=false;
    bool verify_boundary_seams=false;
    std::optional<std::pair<fs::path,fs::path>> floor_colour_view;
    bool harmonize_frozen_seams=false,merge_verified_geometry=false;
    std::optional<fs::path> merge_local_floor_output;
    bool merge_verified_floor_geometry=false;
    bool close_native_track_edges = false;
    bool joint_native_track_bundle = false;
    bool local_native_track_mesh = false;
    bool measure_native_mesh_anchors = false;
    std::optional<std::pair<fs::path,fs::path>> floor_patch;
    bool describe_regression = false;
    bool native_radial = false;
    std::size_t plane_frame = 0;
    int first_photo = 2;
    for (;first_photo < argc;++first_photo) {
        const std::string_view option(argv[first_photo]);
        if ((option == "--anchor-example" || option == "--anchor-regression") && first_photo+1 < argc) {
            example = argv[++first_photo];
            describe_regression = option == "--anchor-regression";
        } else if (option == "--plane" && first_photo+2 < argc) {
            plane_path = argv[++first_photo];
            plane_frame = index(argv[++first_photo]);
        } else if (option == "--view-consistency" && first_photo+1 < argc) {
            view_consistency = argv[++first_photo];
        } else if (option == "--aperture" && first_photo+1 < argc) {
            aperture_path = argv[++first_photo];
        } else if (option == "--native-baseline-audit" && first_photo+1 < argc) {
            native_baseline_audit = argv[++first_photo];
        } else if (option == "--native-track-audit" && first_photo+1 < argc) {
            native_track_audit = argv[++first_photo];
        } else if (option == "--close-native-tracks") {
            close_native_track_edges = true;
        } else if (option == "--joint-native-tracks") {
            joint_native_track_bundle = true;
        } else if (option == "--local-native-tracks") {
            local_native_track_mesh = true;
        } else if (option == "--measure-native-mesh-anchors") {
            measure_native_mesh_anchors = true;
        } else if (option == "--rim-preview" && first_photo+1 < argc) {
            rim_preview = argv[++first_photo];
        } else if (option == "--seams" && first_photo+1 < argc) {
            seam_path = argv[++first_photo];
        } else if (option == "--render-local-overlap" && first_photo+1 < argc) {
            local_overlap_output = argv[++first_photo];
        } else if (option == "--local-overlap-proof" && first_photo+1 < argc) {
            local_overlap_proof = argv[++first_photo];
        } else if (option=="--render-floor-colour-view" && first_photo+2<argc) {
            floor_colour_view.emplace(argv[first_photo+1],argv[first_photo+2]);
            first_photo+=2;
        } else if (option=="--coupled-seam-repair") {
            coupled_seams=true;
        } else if (option=="--verify-boundary-seams") {
            verify_boundary_seams=true;
        } else if (option=="--repair-floor-contours") {
            floor_contours=true;
        } else if ((option=="--render-full-multiband" || option=="--propose-full-multiband" ||
                    option=="--render-block-exposure" ||
                    option=="--render-partial-multiband") && first_photo+2<argc) {
            block_exposure=option=="--render-block-exposure";
            private_multiband_proposal=option=="--propose-full-multiband";
            partial_multiband=option=="--render-partial-multiband";
            multiband_view.emplace(argv[first_photo+1],argv[first_photo+2]);
            first_photo+=2;
        } else if (option == "--repair-frozen-seam" && first_photo+1 < argc) {
            frozen_seam_output = argv[++first_photo];
        } else if (option == "--render-frozen-colour" && first_photo+1 < argc) {
            frozen_colour_output = argv[++first_photo];
        } else if (option=="--verify-selected-seams" && first_photo+2<argc) {
            selected_seam_proof.emplace(argv[first_photo+1],argv[first_photo+2]);
            first_photo+=2;
        } else if (option=="--restore-selected-details") {
            restore_selected_candidate=true;
        } else if (option=="--repair-selected-boundaries") {
            repair_selected_boundaries=true;
        } else if (option=="--verify-wide-seams") {
            verify_wide_seams=true;
        } else if (option=="--verify-encoded-split-seams") {
            verify_encoded_split_seams=true;
        } else if (option=="--repair-saturated-seam-tone" && first_photo+1<argc) {
            require(!saturated_tone_output,"Repeated saturated tone output");
            saturated_tone_output=argv[++first_photo];
        } else if (option=="--repair-aligned-seam-tone" && first_photo+1<argc) {
            require(!aligned_tone_output,"Repeated aligned tone output");
            aligned_tone_output=argv[++first_photo];
        } else if (option=="--repair-selected-sources" && first_photo+1<argc) {
            require(!source_repair_output,"Repeated source repair output");
            source_repair_output=argv[++first_photo];
        } else if (option == "--harmonize-frozen-seams") {
            harmonize_frozen_seams=true;
        } else if (option == "--verify-frozen-colour" && first_photo+1 < argc) {
            frozen_colour_proof = argv[++first_photo];
        } else if ((option=="--merge-local-floor" || option=="--merge-verified-floor-geometry") && first_photo+1<argc) {
            require(!merge_local_floor_output,"Repeated local floor merge output");
            merge_verified_floor_geometry=option=="--merge-verified-floor-geometry";
            merge_local_floor_output=argv[++first_photo];
        } else if (option == "--measured-rim" && first_photo+1 < argc) {
            measured_rim = argv[++first_photo];
        } else if (option == "--render-rim-area" && first_photo+1 < argc) {
            rim_area_output=argv[++first_photo];
        } else if (option == "--verify-rim-area" && first_photo+1 < argc) {
            rim_area_proof=argv[++first_photo];
        } else if ((option=="--merge-rim-area" || option=="--merge-verified-layers") && first_photo+1<argc) {
            require(!rim_area_merge,"Repeated verified merge output");
            merge_verified_geometry=option=="--merge-verified-layers";
            rim_area_merge=argv[++first_photo];
        } else if (option == "--against-seams" && first_photo+1 < argc) {
            previous_seam_path = argv[++first_photo];
        } else if (option == "--floor-patch" && first_photo+2 < argc) {
            floor_patch.emplace(argv[first_photo+1],argv[first_photo+2]);
            first_photo += 2;
        } else if (option == "--native-radial") {
            native_radial = true;
        } else
            break;
    }
    require(!coupled_seams || (multiband_view && !block_exposure),"Coupled seams require an ordinary multiband reference");
    require(!verify_boundary_seams || (coupled_seams && partial_multiband),"Verified boundary seams require partial multiband");
    require(argc-first_photo >= 2,"Two original fisheye views are required for replay");
    const auto sources = csv(root/"sources.csv",6),poses = csv(root/"poses.csv",10),claims = csv(root/"claims.csv",10);
    require(sources.size() == std::size_t(argc-first_photo),"Fisheye source count changed");
    require(sources.size()<=maximum_spherical_sources,"Spherical replay received an oversized working set");
    const auto lens = optical_model(root/"metrics.json");
    require(!lens.view_centres || (sources.size()==2 && poses.size()==2 && !floor_patch && !plane_path),
            "Separate optical centres require their original two-view replay");
    int w = 0,h = 0,channels = 0;
    const auto base_nominal=root/"nominal-spherical-rgb.png";
    const auto aperture_nominal=aperture_path ? *aperture_path/"nominal-spherical-rgb.png" : fs::path{};
    const auto nominal=aperture_path && fs::is_regular_file(aperture_nominal) ? aperture_nominal : base_nominal;
    std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> png(
        stbi_load(nominal.string().c_str(),&w,&h,&channels,4),stbi_image_free);
    require(png && w>0 && h==w/2 && supported_sphere_width(std::size_t(w)) && channels==4,
            "Fisheye review is not a supported 2:1 RGBA sphere");
    const auto count = std::size_t(w)*h;
    const auto aperture = aperture_path
        ? std::optional(load_aperture(*aperture_path,sources.size(),w,h)) : std::nullopt;
    require(!native_baseline_audit || aperture.has_value(),"Native baseline audit requires verified optical apertures");
    require(!native_track_audit || aperture.has_value(),"Native track audit requires verified optical apertures");
    require(!close_native_track_edges || native_track_audit.has_value(),"Native track closure requires a track audit");
    require(!joint_native_track_bundle || native_track_audit.has_value(),"Native joint refinement requires a track audit");
    require(!local_native_track_mesh || native_track_audit.has_value(),"Native local geometry requires a track audit");
    require(!measure_native_mesh_anchors || local_native_track_mesh,"Native RGB anchors require a local mesh audit");
    require(!(rim_preview || seam_path) || aperture.has_value(),"Rim or seam replay requires the aperture review");
    const auto seams = seam_path ? std::optional(load_seam(*seam_path,sources.size(),w,h)) : std::nullopt;
    require(!measure_dim_rim || (result && seams),"Optical falloff needs a verified spherical source map");
    if (local_overlap_output) {
        require(seams && native_track_audit,"Local panorama rendering requires a frozen seam and a track audit output");
        local_native_track_mesh = measure_native_mesh_anchors = true;
    }
    require(!local_overlap_proof || seams.has_value(),"Local panorama proof requires the frozen original seam");
    require(!frozen_seam_output || seams.has_value(),"Frozen seam repair requires a verified panorama");
    require(!(frozen_colour_output || frozen_colour_proof) || seams.has_value(),
            "Frozen colour requires a verified original seam");
    require(!(frozen_colour_output && frozen_colour_proof),
            "Render or verify frozen colour in separate runs");
    require(!selected_seam_proof || (result && seams && !floor_patch && !frozen_colour_output && !frozen_colour_proof),
            "Selected seam proof requires frozen ownership and a published base raster");
    require(!restore_selected_candidate || selected_seam_proof.has_value(),
            "Restoration requires a private selected seam candidate");
    require(!repair_selected_boundaries || restore_selected_candidate,
            "Selected boundary follow-up requires the detail restoration guard");
    require(!verify_wide_seams || selected_seam_proof.has_value(),"Wide seam proof needs the selected export");
    require(!verify_encoded_split_seams || selected_seam_proof.has_value(),
            "Encoded split seams require an exact selected PNG");
    require(!saturated_tone_output || selected_seam_proof.has_value(),
            "Saturated tone repair requires an exact selected PNG");
    require(!aligned_tone_output || (selected_seam_proof.has_value() && lens.projection==FisheyeProjection::rectilinear),
            "Aligned tone repair requires an exact rectilinear selected PNG");
    require(!source_repair_output || selected_seam_proof.has_value(),
            "Source repair requires an exact selected PNG");
    require(!harmonize_frozen_seams || frozen_colour_output.has_value(),
            "Seam harmonization requires --render-frozen-colour");
    require(!merge_local_floor_output || (local_overlap_proof && floor_patch),
            "Merged panorama requires both local overlap and floor patch proofs");
    require(!measured_rim || seams.has_value(),"Optical rim replay requires the frozen seam output");
    const bool area_rim=rim_area_output || rim_area_proof;
    require(!area_rim || seams.has_value(),"Fractional rim requires a verified frozen seam");
    require(!(rim_area_output && rim_area_proof),"Render and verify the partial rim in separate invocations");
    if (display)
        require(result && frozen_colour_proof && !floor_patch,"Display transition needs a verified colour panorama");
    if (merge_verified_geometry)
        require(local_overlap_proof && frozen_colour_proof,
                "Verified geometry merge requires independent native and colour proof");
    else
        require(!rim_area_merge || rim_area_proof.has_value(),"Merged rim requires an independent area proof");
    require(!floor_patch || seams.has_value(),"Floor-patch replay requires the frozen panorama seams");
    require(!previous_seam_path || seams.has_value(),"Seam comparison requires a candidate seam");
    const auto previous_seams = previous_seam_path
        ? std::optional(load_seam(*previous_seam_path,sources.size(),w,h)) : std::nullopt;
    const auto radial = seam_path ? load_radial_colour(*seam_path,sources.size(),w,h,native_radial) : std::nullopt;
    require(!native_radial || radial.has_value(),"Missing native-matched radial photometric proposal");
    if (native_radial)
        verify_radial_training(root,*radial,*aperture,sources,claims);
    SeamSamples seam_samples(seams ? count*sources.size() : 0);
    auto seam_segments=seams ? pending_seam_segments(seams->sources) : std::vector<SeamSegmentSupport>{};
    RimExtensionWitnesses rim_extension;
    std::vector<bool> rim_neighbourhood;
    std::vector<FractionalRimObservation> rim_area(area_rim ? count : 0);
    std::optional<OffCentreRim> off_centre;
    std::vector<std::uint8_t> off_centre_neighbourhood;
    if (rim_area_output || (rim_area_proof &&
            metadata(*rim_area_proof/"rim-area.json").find("\"off_centre_candidates\":")!=std::string::npos)) {
        off_centre.emplace();
        off_centre_neighbourhood.resize(count);
    }
    if (measured_rim || area_rim) {
        rim_extension.extra.resize(sources.size());
        rim_extension.candidate.resize(count);
        rim_extension.axis.resize(count,-2);
        rim_neighbourhood.resize(count);
        for (std::size_t i = 0; i < count; ++i)
            if (!aperture->ownership.pixels[3*i+1]) {
                const auto x = i%w,row = i-x;
                rim_neighbourhood[i] = rim_neighbourhood[row+(x+w-1)%w] = rim_neighbourhood[row+(x+1)%w] = true;
                if (i >= std::size_t(w))
                    rim_neighbourhood[i-w] = true;
                if (i+w < count)
                    rim_neighbourhood[i+w] = true;
                if (off_centre) {
                    const auto tag=[&](std::size_t p) {
                        if (aperture->ownership.pixels[3*p+1]) {
                            off_centre_neighbourhood[i]=1;
                            off_centre_neighbourhood[p]=2;
                        }
                    };
                    tag(row+(x+w-1)%w);
                    tag(row+(x+1)%w);
                    if (i>=std::size_t(w))
                        tag(i-w);
                    if (i+w<count)
                        tag(i+w);
                }
            }
    }
    constexpr std::size_t radiometry_width = 256,radiometry_area = radiometry_width*radiometry_width/2;
    SeamSamples photometric_samples(radial ? sources.size()*radiometry_area : 0);
    std::vector<std::uint8_t> dim_rim(measure_dim_rim ? count : 0);
    std::vector<std::uint8_t> usable_alternate(measure_dim_rim ? count : 0);
    std::vector<double> nearest(count,-2);
    std::vector<Color> colours(count);
    std::vector<double> aperture_nearest(aperture ? count : 0,-2);
    std::vector<Color> aperture_colours(aperture ? count : 0);
    std::vector<std::uint8_t> cameras(count),aperture_cameras(aperture ? count : 0),
                              certified(aperture ? count : 0),measured_circle_coverage(aperture ? count : 0);
    std::vector<double> rim_rank(aperture ? count : 0,-2);
    std::vector<Color> rim_colour(aperture ? count : 0);
    std::vector<std::uint8_t> rim_sources(aperture ? count : 0);
    std::vector<Vector> rays;
    for (std::size_t i = 0; i < count; ++i) {
        const double longitude = (double(i%w)+.5)*2*pi/w-pi;
        const double colatitude = (double(i/w)+.5)*pi/h;
        rays.push_back({std::sin(colatitude)*std::sin(longitude),-std::cos(colatitude),
                        std::sin(colatitude)*std::cos(longitude)});
    }
    std::map<std::size_t,Axes> located;
    std::vector<std::optional<SensorAperture>> source_repair_apertures(source_repair_output ? sources.size() : 0);
    std::vector<std::size_t> located_without_aperture;
    for (const auto &r : poses) {
        const auto f = index(r[0]);
        const auto columns = rotation(r);
        require(located.emplace(f,columns).second,"Duplicate fitted fisheye frame");
        const auto &s = sources.at(f);
        require(index(s[0]) == f,"Fisheye source IDs changed");
        const auto image = read_rgb8(argv[f+first_photo],maximum_resampling_source_pixels);
        require(index(s[1]) == image.width && index(s[2]) == image.height &&
                    std::stoull(s[5]) == rgb8_fingerprint(image,maximum_resampling_source_pixels),
                "Fisheye review replay was given a different acquired image");
        const auto circle = aperture ? verify_optical_rim(*aperture,f,image,argv[f+first_photo],true) : std::nullopt;
        if (source_repair_output && circle && !circle->rectangle)
            source_repair_apertures.at(f)=*circle;
        if (aperture && !circle)
            located_without_aperture.push_back(f);
        const auto falloff=measure_dim_rim && circle && !circle->rectangle
            ? measured_fisheye_falloff(image,{circle->centre,circle->measured,circle->safe},circle->step,
                                       std::uint8_t(circle->black_level)) : 0.;
        const auto g = grid(s);
        const auto radius_squared = [&](Point2d p) {
            const auto side = std::min(g.work_w,g.work_h);
            const auto shift=lens.centre(g.view);
            const auto x = ((p.x+.5)/g.width-.5)*g.work_w/side-shift.x;
            const auto y = ((p.y+.5)/g.height-.5)*g.work_h/side-shift.y;
            return x*x+y*y;
        };
        if (radial && circle)
            for (std::size_t i = 0; i < radiometry_area; ++i) {
                const double u = (double(i%radiometry_width)+.5)*2*pi/radiometry_width-pi;
                const double t = (double(i/radiometry_width)+.5)*2*pi/radiometry_width;
                const Vector d{std::sin(t)*std::sin(u),-std::cos(t),std::sin(t)*std::cos(u)};
                const auto p = project_ray(local(columns,d),g,lens);
                if (p && p->x >= 0 && p->y >= 0 && p->x <= image.width-1 && p->y <= image.height-1 &&
                    optical_taps(*circle,*p))
                    photometric_samples.set(f*radiometry_area+i,{linear_sample(image,p->x,p->y),1,radius_squared(*p)});
            }
        for (std::size_t i = 0; i < count; ++i) {
            const auto r = local(columns,rays[i]);
            if (!aperture && r[2] <= nearest[i])
                continue;
            const auto p = project_ray(r,g,lens);
            const bool inside=p && p->x>=0 && p->y>=0 && p->x<=image.width-1 && p->y<=image.height-1;
            if (off_centre && off_centre_neighbourhood[i] && circle) {
                if (inside && optical_cell(*circle,*p,g,lens,r,pi/h))
                    off_centre->footprints[i][f]=0xffff;
                else if (!circle->rectangle) {
                    const bool propose=off_centre_neighbourhood[i]==1 &&
                        (!inside || !witnessed_rim_box(image,*circle,*p,0));
                    observe_off_centre_rim(*off_centre,image,*circle,columns,g,lens,f,i,w,h,r[2],propose);
                }
            }
            if (!inside)
                continue;
            if (r[2] > nearest[i]) {
                nearest[i] = r[2];
                cameras[i] = std::uint8_t(f+1);
                colours[i] = sample(image,p->x,p->y);
            }
            if (!circle)
                continue;
            if (aperture->ownership.pixels[3*i+1] == 0 && exposed_rim_sample(image,*circle,*p)) {
                ++rim_sources[i];
                if (r[2] > rim_rank[i]) {
                    rim_rank[i] = r[2];
                    rim_colour[i] = sample(image,p->x,p->y);
                }
            }
            if (!circle->rectangle && !measured_circle_coverage[i]) {
                auto rim = *circle;
                rim.safe = rim.measured;
                measured_circle_coverage[i] = optical_taps(rim,*p);
            }
            const bool safe = optical_taps(*circle,*p);
            if (measure_dim_rim && safe && seams->sources.pixels[3*i+1]) {
                const auto owner=seams->sources.pixels[3*i+1];
                const bool dim=falloff>0 && circle->safe-std::hypot(p->x-circle->centre.x,p->y-circle->centre.y)<=falloff;
                if (owner==f+1)
                    dim_rim[i]=dim;
                else if (!dim)
                    usable_alternate[i]=true;
            }
            if ((measured_rim || area_rim) && rim_neighbourhood[i] && !safe && witnessed_rim_box(image,*circle,*p,0)) {
                rim_extension.extra[f].emplace_back(i,linear_sample(image,p->x,p->y));
                if (!aperture->ownership.pixels[3*i+1] && (area_rim || r[2]>rim_extension.axis[i])) {
                    const bool complete=witnessed_rim_cell(image,*circle,columns,g,lens,i,w,h);
                    if (complete && r[2]>rim_extension.axis[i]) {
                        rim_extension.candidate[i]=std::uint8_t(f+1);
                        rim_extension.axis[i]=r[2];
                    }
                    if (area_rim && !complete) {
                        std::uint16_t mask=0;
                        for (unsigned y=0;y<4;++y) for (unsigned x=0;x<4;++x)
                            if (witnessed_rim_subcell(image,*circle,columns,g,lens,
                                double(i%w)+(x+.5)/4-.5,double(i/w)+(y+.5)/4-.5,.125,4,w,h))
                                mask|=std::uint16_t(1U<<(4*y+x));
                        const auto fraction=rim_solid_angle_fraction(mask,i/w,h);
                        if (mask && (fraction>rim_area[i].fraction ||
                            (fraction==rim_area[i].fraction && r[2]>rim_area[i].axis)))
                            rim_area[i]={std::uint8_t(f+1),mask,fraction,r[2]};
                    }
                }
            }
            if (seams && (safe || (seams->sources.pixels[3*i+2] == 3 && exposed_rim_sample(image,*circle,*p)))) {
                require(seams->gains[f].has_value(),"Measured aperture is missing its source gain");
                seam_samples.set(f*count+i,{linear_sample(image,p->x,p->y),std::uint8_t(safe ? 1 : 2),
                                           radial ? radius_squared(*p) : -1});
            }
            if (safe) {
                if (optical_cell(*circle,*p,g,lens,r,pi/h))
                    certified[i] = 255;
                if (r[2] > aperture_nearest[i]) {
                    aperture_nearest[i] = r[2];
                    aperture_cameras[i] = std::uint8_t(f+1);
                    aperture_colours[i] = sample(image,p->x,p->y);
                }
            }
        }
        if (circle && !seam_segments.empty()) {
            require(f<maximum_spherical_sources,"Invalid seam witness camera count");
            for (auto &segment:seam_segments) {
                const auto [a,b]=segment.edge;
                if (!seam_samples[f*count+a].validity || !seam_samples[f*count+b].validity)
                    continue;
                const bool horizontal=a/w==b/w;
                const double x=double(a%w)+(horizontal ? .5 : 0.);
                const double y=double(a/w)+(horizontal ? 0. : .5);
                if (witnessed_seam_segment(image,*circle,columns,g,lens,x,y,horizontal,w,h))
                    segment.sources.set(f);
            }
        }
    }
    if (aperture)
        for (std::size_t f = 0; f < sources.size(); ++f) {
            if (located.contains(f))
                continue;
            const auto image = read_rgb8(argv[f+first_photo],maximum_resampling_source_pixels);
            const auto &s = sources.at(f);
            require(index(s[1]) == image.width && index(s[2]) == image.height &&
                        std::stoull(s[5]) == rgb8_fingerprint(image,maximum_resampling_source_pixels),
                    "Aperture replay was given a different unlocated photo");
            (void)verify_optical_rim(*aperture,f,image,argv[f+first_photo],false);
        }
    std::size_t emitted = 0;
    std::size_t aperture_visible = 0,changed_source = 0,removed = 0,bounded_cells = 0;
    std::size_t first_removed_row = std::size_t(h),last_removed_row = 0,removed_by_inward_margin = 0;
    std::size_t rim_supported = 0,rim_multiple_sources = 0;
    int maximum_error = 0;
    int aperture_rgb_error = 0;
    RgbImage rim_rgb{std::size_t(w),std::size_t(h),std::vector<std::uint8_t>(rim_preview ? 3*count : 0)},
             rim_mask = rim_rgb;
    for (std::size_t i = 0; i < count; ++i) {
        const bool visible = nearest[i] > -2;
        emitted += visible;
        require(png.get()[4*i+3] == (visible ? 255 : 0),"Fisheye alpha did not follow the acquired projection");
        for (std::size_t c = 0; c < 3; ++c)
            maximum_error = std::max(maximum_error,std::abs(png.get()[4*i+c]-colours[i][c]));
        if (aperture) {
            const auto &map = aperture->ownership.pixels;
            const bool covered = aperture_cameras[i] != 0;
            require(map[3*i] == cameras[i] && map[3*i+1] == aperture_cameras[i] && map[3*i+2] == certified[i],
                    "Aperture owner or analytic cell support does not match the independent projection");
            require(aperture->rgba.get()[4*i+3] == (covered ? 255 : 0),
                    "Aperture alpha included an unobserved or discarded original ray");
            for (std::size_t c = 0; c < 3; ++c)
                aperture_rgb_error = std::max(aperture_rgb_error,
                    std::abs(aperture->rgba.get()[4*i+c]-aperture_colours[i][c]));
            aperture_visible += covered;
            changed_source += covered && aperture_cameras[i] != cameras[i];
            removed += !covered && visible;
            if (!covered && visible) {
                removed_by_inward_margin += measured_circle_coverage[i] != 0;
                first_removed_row = std::min(first_removed_row,i/w);
                last_removed_row = std::max(last_removed_row,i/w);
                rim_supported += rim_sources[i] > 0;
                rim_multiple_sources += rim_sources[i] > 1;
            }
            bounded_cells += certified[i] != 0;
            if (rim_preview && (covered || rim_sources[i])) {
                const auto &pixel = covered ? aperture_colours[i] : rim_colour[i];
                std::copy(pixel.begin(),pixel.end(),rim_rgb.pixels.begin()+3*i);
                std::fill_n(rim_mask.pixels.begin()+3*i,3,255);
            }
        }
    }
    require(maximum_error <= 1,"Projected fisheye colour disagrees with the original RGB pixel");
    require(aperture_rgb_error <= 1,"Aperture-rendered RGB disagrees with the acquired source taps");
    if (previous_seams)
        (void)verify_seam(*previous_seams,aperture_cameras,seam_samples,w,h,nullptr);
    auto seam = seams ? std::optional(verify_seam(*seams,aperture_cameras,seam_samples,w,h,
                                                        radial ? &*radial : nullptr,
                                                        previous_seams ? &*previous_seams : nullptr,
                                                        seam_segments)) : std::nullopt;
    if (seam && !seam->unresolved.empty())
        verify_split_seams(*seam,*seams,seam_samples,*aperture,sources,located,lens,
                           std::span(argv+first_photo,sources.size()),w,h);
    if (seam && !seam->observed_conflicts.empty())
        verify_split_seams(*seam,*seams,seam_samples,*aperture,sources,located,lens,
                           std::span(argv+first_photo,sources.size()),w,h,true);
    std::vector<std::size_t> local_geometry_centres;
    std::vector<std::uint8_t> local_geometry_exclusions;
    std::vector<VerifiedLocalColourSample> local_display_colours;
    if (local_overlap_proof)
        local_geometry_centres=verify_local_overlap_rendering(*local_overlap_proof,sources,
            std::span(argv+first_photo,sources.size()),native_ray_cameras(sources,located,lens,*aperture),
            *seams,seam_samples,rays,w,h,merge_verified_geometry,
            merge_verified_floor_geometry ? &local_geometry_exclusions : nullptr,
            floor_colour_view ? &local_display_colours : nullptr);
    if (frozen_seam_output)
        repair_frozen_seam_render(*frozen_seam_output,*seams,seam_samples,w,h,local_overlap_proof);
    std::vector<RimCell> verified_rim;
    if (area_rim)
        audit_fractional_rim(rim_area_proof ? *rim_area_proof : *rim_area_output,
                             rim_area_proof.has_value(),*seams,seam_samples,rim_extension,rim_area,off_centre,w,h,
                             &verified_rim);
    std::optional<ColourAudit> colour;
    if (frozen_colour_output) {
        colour=render_frozen_colour(*frozen_colour_output,*seams,seam_samples,
                                    native_ray_cameras(sources,located,lens,*aperture),rays,w,h,
                                    local_overlap_proof,verified_rim,seam->subpixel_conflict_witnesses,
                                    harmonize_frozen_seams);
        if (!result)
            require(colour->safe,"Encoded colour candidate failed fixed seam or protection checks");
    }
    if (frozen_colour_proof) {
        colour=audit_colour_png(*frozen_colour_proof,*seams,seam_samples,w,h,local_overlap_proof,verified_rim,
                                seam->subpixel_conflict_witnesses);
        require(colour->safe,"Encoded colour candidate failed fixed seam or protection checks");
    }
    if (selected_seam_proof) {
        const auto &[selected,comparison]=*selected_seam_proof;
        int cw=0,ch=0,channels=0;
        SeamProjectionEvidence prior{seams->sources,{nullptr,stbi_image_free},seams->gains};
        prior.rgba.reset(stbi_load(comparison.string().c_str(),&cw,&ch,&channels,4));
        require(prior.rgba && cw==w && ch==h && channels==4,
                "The selected seam proof has a different published base raster");
        colour=audit_colour_png(selected,prior,seam_samples,w,h,local_overlap_proof,verified_rim,
                                seam->subpixel_conflict_witnesses,true);
        if (restore_selected_candidate && !colour->safe) {
            const auto restored=restore_selected_details(selected,prior,seam_samples,w,h,local_overlap_proof,
                verified_rim,seam->subpixel_conflict_witnesses);
            if (restored) {
                colour=audit_colour_png(selected,prior,seam_samples,w,h,local_overlap_proof,verified_rim,
                                        seam->subpixel_conflict_witnesses,true);
                colour->restored_detail_pixels=restored;
            }
        }
        if (repair_selected_boundaries)
            finish_selected_boundaries(selected,prior,seam_samples,w,h,local_overlap_proof,verified_rim,
                                       seam->subpixel_conflict_witnesses,*colour);
        if (verify_encoded_split_seams) {
            SeamReplay gaps;
            for (const auto &[a,b]:colour->unmeasured_cross_edges)
                gaps.unresolved.emplace_back(a,b);
            if (!gaps.unresolved.empty()) {
                int ew=0,eh=0,ec=0;
                const std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> encoded(
                    stbi_load(selected.string().c_str(),&ew,&eh,&ec,4),stbi_image_free);
                require(encoded && ew==w && eh==h && ec==4,"Cannot replay selected split seams on the exported PNG");
                verify_split_seams(gaps,*seams,seam_samples,*aperture,sources,located,lens,
                                   std::span(argv+first_photo,sources.size()),w,h,false,
                                   std::span(encoded.get(),4*count));
                if (!gaps.witnesses.empty()) {
                    auto verified=audit_colour_png(selected,prior,seam_samples,w,h,local_overlap_proof,verified_rim,
                                                   seam->subpixel_conflict_witnesses,true,gaps.witnesses);
                    require(verified.measured_cross_edges==colour->measured_cross_edges+gaps.witnesses.size() &&
                            verified.unmeasured_cross_edges.size()+gaps.witnesses.size()==colour->unmeasured_cross_edges.size(),
                            "Encoded split proof did not account for the selected transition");
                    verified.restored_detail_pixels=colour->restored_detail_pixels;
                    verified.followup_seam_pixels=colour->followup_seam_pixels;
                    colour=std::move(verified);
                }
            }
            colour->encoded_split_witnesses=std::move(gaps.witnesses);
        }
        if (saturated_tone_output)
            colour=repair_saturated_seam_tone(*saturated_tone_output,selected,*seams,seam_samples,w,h,
                local_overlap_proof,verified_rim,seam->subpixel_conflict_witnesses,std::move(*colour));
        if (source_repair_output) {
            if (verified_rim.empty()) {
                const SourceRepairApertureDistance distance=[&](std::size_t frame,std::size_t pixel)
                        ->std::optional<double> {
                    const auto &circle=source_repair_apertures.at(frame);
                    if (!circle)
                        return {};
                    const auto g=grid(sources.at(frame));
                    const auto p=project_ray(local(located.at(frame),rays.at(pixel)),g,lens);
                    if (!p)
                        return {};
                    const auto rim=circle->safe-std::hypot(p->x-circle->centre.x,p->y-circle->centre.y);
                    const auto border=std::min({p->x,p->y,g.width-1.-p->x,g.height-1.-p->y});
                    return std::min(rim,border)/std::min(g.width,g.height);
                };
                const auto tone=selected.parent_path()/"saturated-tone-changes.png";
                const auto protect=saturated_tone_output && fs::is_regular_file(tone)
                    ? std::optional(tone) : std::nullopt;
                colour=repair_selected_sources(*source_repair_output,selected,*seams,seam_samples,w,h,
                    local_overlap_proof,seam->subpixel_conflict_witnesses,std::move(*colour),distance,protect);
            } else {
                require(fs::create_directory(*source_repair_output),"Source repair output already exists");
                std::ofstream decision(*source_repair_output/"source-repair.json");
                decision<<"{\"status\":\"verified_rim_protected\",\"changed_rgb\":0}\n";
            }
        }
        if (aligned_tone_output) {
            const auto refuse=[&](std::string_view status) {
                require(fs::create_directory(*aligned_tone_output),"Aligned tone output exists");
                std::ofstream decision(*aligned_tone_output/"audit.json");
                decision<<"{\"status\":\""<<status<<"\",\"edits\":0}\n";
                finish(decision);
            };
            if (!colour->safe || !verified_rim.empty()) {
                refuse("selected_raster_not_eligible");
            } else if (colour->residuals.empty()) {
                refuse("no_residuals");
            } else {
                const auto aligned=aligned_seam_geometry::automatic_windows(root,
                    std::span<char* const>(argv+first_photo,sources.size()),*colour,w,h,
                    aligned_tone_output->parent_path()/"aligned-tone-windows.csv");
                if (aligned.empty()) {
                    refuse("no_geometrically_supported_seam");
                } else if (auto updated=try_aligned_tone(*aligned_tone_output,selected,*seams,seam_samples,w,h,
                               local_overlap_proof,*colour,aligned,seam->subpixel_conflict_witnesses)) {
                    fs::copy_file(*aligned_tone_output/"candidate.png",selected,fs::copy_options::overwrite_existing);
                    fs::copy_file(*aligned_tone_output/"tone-mask.png",selected.parent_path()/"aligned-tone-mask.png");
                    colour=std::move(*updated);
                }
            }
        }
        if(verify_wide_seams)
            colour->wide_seams=audit_wide_seams(selected,prior,seam_samples,w,h);
    }
    if (rim_area_merge)
        merge_verified_rim_area(*rim_area_merge,*seams,rim_area_proof,local_overlap_proof,frozen_colour_proof,w,h);
    if (display) {
        require(fs::create_directory(display->output),"Display transition output must be new");
        const auto prior=display->output/"base";
        merge_verified_rim_area(prior,*seams,rim_area_proof,local_overlap_proof,frozen_colour_proof,w,h);
        const auto transition=render_display_transition(*display,prior/"spherical-rim-merged.png",*colour,
            *seams,seam_samples,w,h,local_overlap_proof,verified_rim,seam->subpixel_conflict_witnesses);
        require(transition.conflicts_before==colour->conflicts_after,
                "Verified display base and measured colour conflicts disagree");
        result->display_transition=transition;
    }
    if (multiband_view) {
#ifdef PANORAMA_HAVE_OPENCV_BLENDING
        require(seams.has_value() && !floor_patch,"Full multiband requires complete verified projections");
        VerifyDisplayBoundary boundary;
        if (verify_boundary_seams) {
            auto cameras=native_ray_cameras(sources,located,lens,*aperture);
            boundary=[&,cameras=std::move(cameras)](std::span<const DisplaySeamEdge> edges) {
                return verify_boundary_seam_anchors(edges,*seams,sources,
                    std::span(argv+first_photo,sources.size()),cameras,rays);
            };
        }
        const auto audit=render_full_multiband_view(multiband_view->first,multiband_view->second,*seams,seam_samples,w,h,
                                   block_exposure,partial_multiband,coupled_seams,boundary,private_multiband_proposal);
        if (partial_multiband && floor_contours) {
            const auto &directory=multiband_view->first;
            const auto blended=directory/"transition-preview.png";
            if(contour_sources)
                contour_sources->verified_multiband_base=fs::is_regular_file(blended) && audit.measured &&
                    !audit.conflicts_after && !audit.new_conflicts && !audit.worsened;
            render_floor_contour_base(directory,fs::is_regular_file(blended) ? blended : multiband_view->second,
                                      *seams,seam_samples,w,h,contour_sources);
        }
#else
        throw std::invalid_argument("Full multiband needs the OpenCV build");
#endif
    }
    const auto extension = measured_rim ? std::optional(verify_rim_extension(*measured_rim,*seams,seam_samples,
                                                                               rim_extension,cameras,w,h)) : std::nullopt;
    const auto radial_checks = radial ? std::optional(verify_radial_overlap(*radial,photometric_samples)) : std::nullopt;
    if (radial)
        require(radial->adopted == (radial_checks->supported && radial_checks->retains_previous &&
                                  !seam->radial_new_clips && !seam->radial_worse_edges),
                "Radial correction acceptance bypassed original overlap or full-output guards");
    if (rim_preview)
        write_coverage_png(*rim_preview,rim_rgb,rim_mask);
    const auto rgb = csv(root/"original-rgb.csv",9);
    std::set<std::size_t> trials;
    std::size_t passed = 0;
    std::map<std::pair<std::size_t,std::size_t>,OriginalPairAudit> original_pairs;
    for (const auto &r : rgb) {
        const auto i = index(r[2]),a = index(r[0]),b = index(r[1]);
        const auto &claim = claims.at(i);
        require(trials.insert(i).second && index(claim[0]) == i && index(claim[1]) == a && index(claim[2]) == b &&
                    claim[7] == "1" && located.contains(a) && located.contains(b),
                "Native audit replay contains a training or unavailable claim");
        const auto &src = sources.at(a);
        require(std::abs((number(claim[3])+.5)*number(src[1])/number(src[3])-.5-number(r[3])) < 1e-9 &&
                    std::abs((number(claim[4])+.5)*number(src[2])/number(src[4])-.5-number(r[4])) < 1e-9,
                "Original RGB replay moved a held-out source point");
        const auto drift = number(r[5]),colour = number(r[6]);
        const bool matched=r[8]=="native_match_measured";
        const bool within_position=drift>=0 && drift<=2;
        const bool valid=matched && within_position && colour>=0 && colour<=.06;
        require(index(r[7]) == std::size_t(valid),"Native audit passed beyond the fixed 2 px or RGB limit");
        passed += valid;
        if (result) {
            auto &pair=original_pairs.try_emplace(std::pair{a,b},OriginalPairAudit{a,b}).first->second;
            if (!matched)
                ++pair.unmatched;
            else if (!within_position)
                ++pair.outside_position_limit;
            else if (!valid)
                ++pair.outside_colour_limit;
            else
                ++pair.passed;
        }
    }
    for (const auto &c : claims)
        require(trials.contains(index(c[0])) == (c[7] == "1" && located.contains(index(c[1])) && located.contains(index(c[2]))),
                "Native audit omitted a held-out point inside the located component");
    const auto anchors = fs::exists(root/"fixed-original-anchors.csv")
        ? std::optional(verify_anchors(root,sources,claims,located,lens)) : std::nullopt;
    const auto originals=std::span(argv+first_photo,sources.size());
    auto track_anchors=root.parent_path()/"original-anchors.csv";
    if ((native_baseline_audit || native_track_audit) && !anchors && lens.rectilinear()) {
        track_anchors=root/"original-anchors.csv";
        const auto count=verify_rectilinear_anchor_ledger(track_anchors,sources,claims,located,lens,originals);
        require(count>0,"Rectilinear native audit requires original measured anchors");
        std::cout<<"Replayed "<<count<<" rectilinear native anchors from original JPEGs\n";
    }
    if (native_baseline_audit) {
        require(anchors.has_value() || lens.rectilinear(),"Native baseline audit requires original measured anchors");
        review_native_baselines(track_anchors,*native_baseline_audit,sources,claims,located,lens,*aperture);
    }
    if (native_track_audit) {
        require(anchors.has_value() || lens.rectilinear(),"Native track audit requires original measured anchors");
        const auto bank = review_native_tracks(track_anchors,*native_track_audit,sources,claims,located,lens,*aperture,
                                               originals,close_native_track_edges,joint_native_track_bundle,
                                               local_native_track_mesh,measure_native_mesh_anchors);
        if (local_overlap_output)
            render_local_overlap(*local_overlap_output,bank,sources,originals,
                                 native_ray_cameras(sources,located,lens,*aperture),*seams,seam_samples,rays,w,h);
    }
    const bool refined_lens = lens.fitted_shift || lens.fitted_shape || lens.profile || lens.view_centres;
    require(!refined_lens || anchors.has_value(),"Refined optics have no frozen native evidence");
    const auto profile_overlaps=lens.profile ? std::optional(verify_profile_isolation(
        root,sources,rgb,located,lens,std::span(argv+first_photo,sources.size())))
                                             : std::nullopt;
    const auto optics = refined_lens ? std::optional(verify_optical_selection(root,rgb,*anchors,profile_overlaps,lens.bearing_profile))
                                     : std::nullopt;
    const auto supplemental = fs::exists(root.parent_path()/"supplemental-anchors.csv")
        ? std::optional(verify_supplemental(root,sources,claims,rgb,located,lens)) : std::nullopt;
    std::optional<PlaneReplay> plane;
    if (plane_path) {
        const auto &s = sources.at(plane_frame);
        const auto im = read_rgb8(argv[plane_frame+first_photo],maximum_resampling_source_pixels);
        require(im.width == index(s[1]) && im.height == index(s[2]) &&
                    std::stoull(s[5]) == rgb8_fingerprint(im,maximum_resampling_source_pixels),
                "Unlocated plane image differs from the original");
        plane = verify_plane(*plane_path,plane_frame,sources,claims,located,lens,aperture ? &*aperture : nullptr);
    }
    if (example) {
        const auto proof = plane ? plane->example
                                 : anchors ? (describe_regression ? anchors->regression : anchors->example) : std::nullopt;
        require(proof.has_value(),"No original anchor matching the requested illustration");
        const auto f = proof->target;
        const auto im = read_rgb8(argv[f+first_photo],maximum_resampling_source_pixels);
        require(std::stoull(sources.at(f)[5]) == rgb8_fingerprint(im,maximum_resampling_source_pixels),
                "Original RGB changed before rendering the native anchor illustration");
        draw_anchor_example(*proof,im,*example);
    }
    const auto isolated = view_consistency
        ? std::optional(verify_view_consistency(root,*view_consistency,sources,claims,located,lens)) : std::nullopt;
    auto floor = floor_patch
        ? std::optional(verify_spherical_floor_patch(floor_patch->first,floor_patch->second,lens,*seams,
                            seam_samples,rays,w,h,sources,located,*aperture,std::span(argv+first_photo,sources.size())))
        : std::nullopt;
    auto witnesses=seam ? seam->witnesses : std::vector<SeamWitness>{};
    if (floor && !witnesses.empty()) {
        const auto replaced=read_rgb8(floor_patch->first/"spherical-floor-mask.png");
        std::erase_if(witnesses,[&](const auto &edge) {
            return replaced.pixels[3*edge.from] || replaced.pixels[3*edge.to];
        });
    }
    const auto raw_unmeasured=floor ? floor->remaining_unmeasured : seam ? seam->after_unknown : 0;
    require(witnesses.size()<=raw_unmeasured,"Additional seam proof exceeds the unknown edge count");
    const auto unmeasured=raw_unmeasured-witnesses.size();
    if (merge_local_floor_output)
        local_geometry_centres=merge_verified_floor_and_local(*merge_local_floor_output,floor_patch->first,
            *local_overlap_proof,w,h,local_geometry_exclusions);
    if (floor_colour_view) {
        require(floor.has_value() && bool(local_overlap_proof)==merge_verified_floor_geometry,
                "Floor colour needs independently replayed floor and geometry");
        std::erase_if(local_display_colours,[&](const auto &sample) {
            return !std::ranges::binary_search(local_geometry_centres,sample.pixel);
        });
        render_measured_floor_colour_view(floor_colour_view->first,floor_colour_view->second,
            floor_patch->first,*seams,seam_samples,w,h,merge_local_floor_output,local_display_colours);
    }
    const auto floor_conflicts=floor ? floor->remaining_conflicts.size() : 0;
    if (result) {
        result->original_pairs.clear();
        for (const auto &entry:original_pairs)
            result->original_pairs.push_back(entry.second);
        result->isolated_frame=isolated.value_or(-1);
        result->checked_pixels=count;
        result->verified_centres=aperture_visible;
        result->baseline_full_cells=bounded_cells;
        result->conflicting_edges=floor ? floor_conflicts : seam ? seam->after_conflict : 0;
        result->floor_seam_conflicts.clear();
        if (floor)
            result->floor_seam_conflicts=std::move(floor->remaining_conflicts);
        if (seam && !floor)
            result->subpixel_seam_witnesses=seam->subpixel_conflict_witnesses;
        result->unmeasured_edges=unmeasured;
        result->located_frames=located.size();
        result->located_without_aperture=std::move(located_without_aperture);
        result->floor_replaced_pixels=floor ? floor->replaced : 0;
        result->floor_donor_centres=floor ? floor->donor_centres : std::nullopt;
        result->floor_gain_replayed=floor && floor->gain_replayed;
        result->seam_witnesses=witnesses;
        result->rim_cells=std::move(verified_rim);
        result->colour=colour;
        result->local_geometry_centres=std::move(local_geometry_centres);
        for (std::size_t p=0;p<dim_rim.size();++p)
            if (usable_alternate[p])
                dim_rim[p]=0;
        result->dim_optical_rim=std::move(dim_rim);
        result->alternate_optical_rim=std::move(usable_alternate);
    }
    std::cout << "{\"rgba_centres_checked\":" << count << ",\"nominal_centres_checked\":" << emitted
              << ",\"maximum_rgb_code_error\":" << maximum_error << ",\"native_rows_checked\":" << trials.size()
              << ",\"native_rgb_pass\":" << passed;
    if (isolated)
        std::cout << ",\"view_consistency_outlier\":" << *isolated;
    if (floor)
        std::cout << std::setprecision(17) << ",\"floor_centres_replayed\":" << floor->replaced
                  << ",\"floor_support_witnesses_replayed\":" << floor->support_witnesses
                  << ",\"floor_centres_filled\":" << floor->filled
                  << ",\"floor_centres_unchanged\":" << floor->unchanged
                  << ",\"floor_boundary_edges_checked\":" << floor->boundary
                  << ",\"floor_maximum_seam_excess\":" << floor->maximum_excess
                  << ",\"floor_rgb_code_error\":" << floor->rgb_error;
    if (floor)
        std::cout << ",\"remaining_original_seam_conflicts\":" << floor_conflicts
                  << ",\"remaining_original_unmeasured_seams\":" << floor->remaining_unmeasured;
    if (floor && floor->local_aperture)
        std::cout << ",\"floor_local_aperture_proof\":true";
    if (floor && floor->donor_centres)
        std::cout << ",\"floor_donors_checked\":" << *floor->donor_centres;
    if (floor && floor->gain_replayed)
        std::cout << ",\"floor_gain_replayed\":true";
    if (!witnesses.empty())
        std::cout << ",\"seam_additional_witnesses\":" << witnesses.size()
                  << ",\"seam_split_witnesses\":" << std::ranges::count_if(witnesses,
                        [](const auto &edge){return edge.first_frame!=edge.second_frame;})
                  << ",\"seam_unmeasured_after_witnesses\":" << unmeasured;
    if (colour)
        std::cout << ",\"colour_raster_conflicts_before\":" << colour->conflicts_before
                  << ",\"colour_raster_conflicts_after\":" << colour->conflicts_after
                  << ",\"colour_changed_pixels\":" << colour->changed_pixels
                  << ",\"colour_candidate_safe\":" << std::boolalpha << colour->safe;
    if (anchors)
        std::cout << ",\"fixed_original_anchors_checked\":" << anchors->checked
                  << ",\"fixed_anchors_within_2px_before\":" << anchors->before
                  << ",\"fixed_anchors_within_2px_after\":" << anchors->after;
    if (optics) {
        const std::string_view prefix = lens.joint_profile ? "joint_radial_profile" :
            lens.fitted_shape ? "radial_shape" : "shifted_optical_centre";
        std::cout << std::setprecision(17)
                  << ",\"" << prefix << "_prior_rgb\":" << optics->prior
                  << ",\"" << prefix << "_new_rgb\":" << optics->gained
                  << ",\"" << prefix << "_lost_rgb\":" << optics->lost
                  << ",\"" << prefix << "_lost_fixed_anchors\":" << anchors->lost
                  << ",\"" << prefix << "_selected\":" << std::boolalpha << optics->selected;
    }
    if (plane)
        std::cout << ",\"plane_claims_replayed\":" << plane->trials
                  << ",\"plane_working_heldout_inliers\":" << plane->working_heldout_inliers
                  << ",\"plane_original_rgb_pass\":" << plane->native_pass
                  << ",\"plane_refit_fixed_anchors_checked\":" << plane->original_anchors
                  << ",\"plane_refit_rgb_trials_checked\":" << plane->refit_rgb_trials
                  << ",\"plane_refit_rgb_pass\":" << plane->refit_rgb_pass;
    if (plane && plane->raster_turn)
        std::cout << ",\"plane_raster_quarter_turn\":" << *plane->raster_turn
                  << ",\"plane_orientation_fixed_anchors\":" << plane->orientation_fixed
                  << ",\"plane_orientation_rgb_pass\":" << plane->orientation_rgb_pass
                  << ",\"plane_orientation_lost_rgb\":" << plane->orientation_rgb_lost
                  << ",\"plane_projected_gap_centres\":" << plane->projected_gap
                  << ",\"plane_gap_original_trials\":" << plane->gap_trials
                  << ",\"plane_gap_original_passes\":" << plane->gap_passes
                  << ",\"plane_outer_original_trials\":" << plane->outer_gap_trials
                  << ",\"plane_outer_original_passes\":" << plane->outer_gap_passes
                  << ",\"plane_gap_inside_support_hull\":" << plane->gap_inside_support_hull
                  << ",\"plane_gap_supporting_views\":" << plane->gap_supporting_views
                  << ",\"plane_nearest_support_px\":" << plane->nearest_original_support;
    if (supplemental)
        std::cout << ",\"supplemental_training_anchors_checked\":" << supplemental->training
                  << ",\"supplemental_candidate_window_overlaps\":" << supplemental->overlaps
                  << ",\"previous_native_rgb_passes\":" << supplemental->prior_rgb
                  << ",\"supplemental_native_rgb_gained\":" << supplemental->gained
                  << ",\"supplemental_native_rgb_lost\":" << supplemental->lost;
    if (aperture)
        std::cout << ",\"aperture_rays_checked\":" << aperture->traces.size()
                  << ",\"aperture_visible_centres\":" << aperture_visible
                  << ",\"aperture_changed_source_centres\":" << changed_source
                  << ",\"aperture_removed_centres\":" << removed
                  << ",\"removed_centres_still_inside_measured_rims\":" << removed_by_inward_margin
                  << ",\"removed_centres_with_exposed_original_taps\":" << rim_supported
                  << ",\"removed_centres_with_multiple_exposed_sources\":" << rim_multiple_sources
                  << ",\"aperture_full_cells_checked\":" << bounded_cells
                  << ",\"first_removed_row\":" << (removed ? int(first_removed_row) : -1)
                  << ",\"last_removed_row\":" << (removed ? int(last_removed_row) : -1)
                  << ",\"aperture_maximum_rgb_code_error\":" << aperture_rgb_error;
    if (seam)
        std::cout << ",\"seam_prior_edges_checked\":" << seam->before
                  << ",\"seam_final_edges_checked\":" << seam->after
                  << ",\"seam_prior_conflicts\":" << seam->before_conflict
                  << ",\"seam_final_conflicts\":" << seam->after_conflict
                  << ",\"seam_third_reference_witnesses\":" << seam->reference_witnesses
                  << ",\"seam_subpixel_conflict_witnesses\":" << seam->subpixel_conflict_witnesses.size()
                  << ",\"seam_prior_unmeasured\":" << seam->before_unknown
                  << ",\"seam_final_unmeasured\":" << seam->after_unknown
                  << ",\"seam_new_or_worse_edges\":" << seam->new_failures
                  << ",\"seam_changed_source_centres\":" << seam->changed
                  << ",\"seam_prior_introduced_clips\":" << seam->before_new_clips
                  << ",\"seam_final_introduced_clips\":" << seam->after_new_clips
                  << ",\"seam_wrap_edges_checked\":" << seam->wrap_edges
                  << ",\"seam_wrap_transitions\":" << seam->wrap_seams
                  << ",\"seam_unmeasured_without_shared_optical_source\":" << seam->without_shared_source
                  << ",\"seam_unmeasured_with_extra_rim_source\":" << seam->with_rim_source
                  << ",\"seam_rim_colour_confirmed\":" << seam->rim_colour_confirmed
                  << ",\"seam_rim_colour_rejected\":" << seam->rim_colour_rejected
                  << ",\"seam_maximum_best_rim_gap\":" << seam->maximum_best_rim_gap
                  << ",\"seam_rgb_code_error\":" << seam->rgb_error;
    if (previous_seams)
        std::cout << ",\"previous_repair_conflicts\":" << seam->previous_conflicts
                  << ",\"changed_since_previous_repair\":" << seam->changed_since_previous
                  << ",\"restored_highlight_channels\":" << seam->restored_highlight_channels
                  << ",\"new_saturated_original_channels\":0";
    if (extension)
        std::cout << ",\"rim_restored_cells_verified\":" << extension->restored
                  << ",\"rim_unchanged_rgba_centres\":" << extension->unchanged
                  << ",\"rim_new_source_edges_verified\":" << extension->edges
                  << ",\"rim_maximum_verified_excess\":" << extension->max_excess;
    if (radial)
        std::cout << ",\"radial_heldout_checks_replayed\":" << radial_checks->checks
                  << ",\"radial_native_training_points_checked\":" << radial->native_training
                  << ",\"radial_raw_p95_failures\":" << radial_checks->raw_failures
                  << ",\"radial_corrected_p95_failures\":" << radial_checks->corrected_failures
                  << ",\"radial_new_clip_centres\":" << seam->radial_new_clips
                  << ",\"radial_worse_seam_edges\":" << seam->radial_worse_edges
                  << ",\"radial_correction_adopted\":" << std::boolalpha << radial->adopted;
    std::cout << ",\"panorama_permitted\":false}\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
