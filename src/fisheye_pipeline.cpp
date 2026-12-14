#include "fisheye_commands.hpp"
#include "fisheye_verification_error.hpp"
#ifdef PANORAMA_HAVE_MIXED_CALIBRATION
#include "fisheye_mixed_export.hpp"
#include "fisheye_reduced_export.hpp"
#endif
#include "fisheye_factory.hpp"
#ifdef PANORAMA_HAVE_SUBJECT_SEAMS
#include "fisheye_factory_local_reprojection.hpp"
#endif
#include "fisheye_subject_seams.hpp"
#include "fisheye_factory_geometry.hpp"
#include "fisheye_seam_neighbourhood.hpp"
#include "fisheye_factory_orientation.hpp"
#include "fisheye_duplicate_audit.hpp"
#include "panorama/spherical_view_manifest.hpp"
#include "fisheye_floor_selection.hpp"
#include "fisheye_nadir_view.hpp"
#include "fisheye_registered_contour.hpp"
#include "fisheye_source_line_horizon.hpp"
#include "panorama/spherical_capacity.hpp"
#include "panorama/codecs.hpp"
#include "panorama/fisheye_aperture.hpp"
#include "panorama/fisheye_device_aperture.hpp"
#include "panorama/fisheye_floor_preview.hpp"
#include "panorama/resampling.hpp"
#include "panorama/native_blend.hpp"
#ifdef PANORAMA_HAVE_SPHERE_GAP
#include "fisheye_gap/sphere_gap_stage.hpp"
#include "fisheye_gap/pair_api.hpp"
#endif
#include <charconv>
#include <stb_image.h>

#include <algorithm>
#include <array>
#include <ranges>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numbers>
#include <span>
#include <sstream>
#include <string_view>
#include <system_error>

namespace {
namespace fs = std::filesystem;
using panorama::RgbImage;
using panorama::fisheye_cli::FloorSelection;
using panorama::fisheye_cli::Verification;

void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}

struct Scratch {
    fs::path path;
    ~Scratch() {
        std::error_code error;
        fs::remove_all(path, error);
    }
};

class Redirect {
public:
    Redirect(std::ostream &stream, std::ofstream &file)
        : stream_(stream), previous_(stream.rdbuf(file.rdbuf())), flags_(stream.flags()),
          precision_(stream.precision()) {}
    ~Redirect() {
        stream_.rdbuf(previous_);
        stream_.flags(flags_);
        stream_.precision(precision_);
    }
    Redirect(const Redirect &) = delete;
    Redirect &operator=(const Redirect &) = delete;

private:
    std::ostream &stream_;
    std::streambuf *previous_;
    std::ios::fmtflags flags_;
    std::streamsize precision_;
};

using Arguments = std::vector<std::string>;

void append_images(Arguments &arguments, std::span<const fs::path> images) {
    for (const auto &path : images)
        arguments.push_back(path.string());
}

template<class Run>
int run_stage(const fs::path &log_dir, const std::string &stage, Arguments arguments, Run run,bool trial=false) {
    std::cout << stage << std::endl;
    const auto output_log = log_dir / (stage + ".log");
    std::ofstream output(output_log), errors(log_dir / (stage + ".errors.log"));
    require(output && errors, "Could not open stage logs");
    std::vector<char *> argv;
    for (auto &argument : arguments)
        argv.push_back(argument.data());
    argv.push_back(nullptr);
    int status;
    bool written;
    {
        Redirect out(std::cout, output), err(std::cerr, errors);
        status = run(int(arguments.size()), argv.data());
        written = bool(std::cout.flush()) && bool(std::cerr.flush());
    }
    output.close();
    errors.close();
    require(written && output && errors, "Could not write stage logs");
    if (status && !trial)
        throw std::runtime_error(stage + " failed. See " + (log_dir / (stage + ".errors.log")).string());
    return status;
}

std::string lowercase_extension(const fs::path &path) {
    auto type = path.extension().string();
    for (auto &c : type)
        c = char(std::tolower(static_cast<unsigned char>(c)));
    return type;
}

bool supported_file(const fs::path &path,bool allow_insp) {
    const auto type=lowercase_extension(path);
    return type == ".jpg" || type == ".jpeg" || type == ".png" || (allow_insp && type == ".insp");
}

std::vector<fs::path> collect_images(std::span<char *> inputs,bool allow_insp) {
    std::vector<fs::path> files;
    const auto add = [&](const fs::path &file) {
        require(fs::is_regular_file(file) && supported_file(file,allow_insp), allow_insp
                ? "Inputs must be regular JPEG, PNG or INSP files" : "Inputs must be regular JPEG or PNG files");
        files.push_back(fs::canonical(file));
    };
    if (inputs.size() == 1 && fs::is_directory(inputs.front())) {
        for (const auto &entry : fs::directory_iterator(inputs.front()))
            if (entry.is_regular_file() && supported_file(entry.path(),allow_insp))
                add(entry.path());
    } else {
        for (const auto *file : inputs)
            add(file);
    }
    std::ranges::sort(files);
    for (std::size_t i = 0; i < files.size(); ++i)
        for (std::size_t j = 0; j < i; ++j)
            require(!fs::equivalent(files[i], files[j]), "Duplicate original file");
    return files;
}

Verification replay(const fs::path &logs, const std::string &stage, const fs::path &rig,
                    std::span<const fs::path> images, Arguments flags,bool measure_dim_rim=false) {
    Arguments command{"panorama_verify_fisheye_render", rig.string()};
    command.insert(command.end(), flags.begin(), flags.end());
    append_images(command, images);
    Verification result;
    run_stage(logs, stage, std::move(command), [&](int argc, char **argv) {
        return panorama::fisheye_cli::verify(argc, argv, &result,measure_dim_rim);
    });
    return result;
}

constexpr std::array<std::array<std::uint8_t, 3>, panorama::preferred_spherical_sources+1> palette{{
    {0, 0, 0}, {86, 180, 233}, {230, 159, 0}, {0, 158, 115}, {204, 121, 167}, {240, 228, 66},
    {213, 94, 0}, {0, 114, 178}, {119, 172, 52}, {179, 103, 221}, {247, 149, 170}, {22, 191, 191},
    {255, 175, 111}, {104, 130, 247}, {183, 187, 193}, {182, 220, 145},
    {119, 38, 154}, {14, 98, 71}, {198, 54, 82}, {130, 81, 49}, {104, 190, 22},
    {44, 162, 154}, {243, 100, 130}, {53, 78, 201}, {228, 199, 146}, {107, 70, 133},
    {193, 194, 58}, {134, 50, 80}, {30, 161, 226}, {223, 144, 224}, {166, 89, 107},
    {30, 107, 166}, {255, 151, 46}
}};

std::array<std::uint8_t,3> source_colour(std::size_t label) {
    if (label<palette.size())
        return palette[label];
    // The old palette does not use red code 192. The label in the blue
    // channel gives each extra source a distinct, reversible colour.
    return {192,std::uint8_t(53*label),std::uint8_t(label)};
}

enum class DualOverlapMatcher { none, full_ring, nearby, recover, annular };

constexpr std::string_view overlap_matcher_name(DualOverlapMatcher matcher) {
    if (matcher==DualOverlapMatcher::annular)
        return "opposing_fisheye_cross_sector_annular";
    if (matcher==DualOverlapMatcher::recover)
        return "opposing_fisheye_training_recovery";
    return matcher==DualOverlapMatcher::nearby ? "opposing_fisheye_angular_neighbourhood" : "opposing_fisheye_search_band";
}

struct Coverage {
    std::size_t width, height;
    std::size_t missing = 0, partial = 0, full = 0, subpixel_witnesses = 0;
    std::size_t resolved_conflicts = 0;
    std::string_view view="panorama";
};

std::string_view write_floor_preview(const fs::path &publish, const Coverage &coverage, std::span<const std::uint8_t> rgba,
                         const FloorSelection &floor,std::span<const std::uint8_t> dim_rim,
                         std::span<const std::uint8_t> alternate_rim) {
    const auto missing = coverage.missing + coverage.partial;
    const auto *guide=floor.preview_guide && !floor.preview_guide->requires_registration
        ? &*floor.preview_guide : nullptr;
    const auto preview = missing && floor.down
        ? panorama::infer_floor_preview(coverage.width, coverage.height, rgba, *floor.down, guide)
        : panorama::FloorPreview{};
    const auto optical=missing && floor.down && guide
        ? panorama::infer_floor_rim_preview(rgba,*floor.down,*guide,preview,dim_rim,alternate_rim) : std::nullopt;
    const auto publish_preview=[&](std::string_view name,std::span<const panorama::FloorPreviewPixel> alternative,
                                   bool include_baseline=true,std::span<const panorama::FloorPreviewPixel> observed_tone={}) {
        const auto area = coverage.width * coverage.height;
        RgbImage rgb{coverage.width, coverage.height, std::vector<std::uint8_t>(3 * area)};
        auto inferred = rgb;
        std::vector<double> alpha(area);
        for (std::size_t p = 0; p < area; ++p) {
            std::copy_n(rgba.begin() + 4 * p, 3, rgb.pixels.begin() + 3 * p);
            alpha[p] = rgba[4 * p + 3] / 255.;
        }
        const auto compose=[&](const auto &pixels) {
            for (const auto &pixel : pixels) {
                const auto p = pixel.index;
                std::copy(pixel.rgb.begin(), pixel.rgb.end(), rgb.pixels.begin() + 3 * p);
                std::fill_n(inferred.pixels.begin() + 3 * p, 3, pixel.inferred_alpha);
                alpha[p] = 1;
            }
        };
        if (include_baseline)
            compose(preview.pixels);
        compose(alternative);
        if (!observed_tone.empty()) {
            RgbImage observed_mask{coverage.width,coverage.height,std::vector<std::uint8_t>(3*area)};
            for (const auto &pixel:observed_tone) {
                const auto p=pixel.index;
                require(alpha[p]==1. && !inferred.pixels[3*p],
                        "Observed tone correction overlaps inferred floor coverage");
                std::copy(pixel.rgb.begin(),pixel.rgb.end(),rgb.pixels.begin()+3*p);
                std::fill_n(observed_mask.pixels.begin()+3*p,3,255);
            }
            panorama::write_rgb_png(publish/"observed-transition-mask.png",observed_mask);
        }
        panorama::write_fractional_coverage_png(publish / (std::string(name)+".png"), rgb, alpha);
        panorama::write_rgb_png(publish / (std::string(name)+"-inferred.png"), inferred);
        return std::size_t(std::ranges::count_if(alpha,[](double value){return value!=1.;}));
    };
    std::string_view view="panorama";
    auto view_missing=missing;
    if (!preview.pixels.empty()) {
        view="floor-preview";
        view_missing=publish_preview(view,{});
    }
    if (!preview.candidate_pixels.empty())
        publish_preview("floor-preview-candidate",preview.candidate_pixels);
    if (!preview.seam_pixels.empty()) {
        view="floor-preview-seam";
        view_missing=publish_preview(view,preview.seam_pixels);
    }
    if (!preview.seam_candidate_pixels.empty())
        publish_preview("floor-preview-seam-candidate",preview.seam_candidate_pixels);
    if (optical) {
        view="floor-preview-rim";
        view_missing=publish_preview(view,optical->pixels,false,optical->observed_tone);
    }
    const char *status = "insufficient_floor_support";
    if (!missing)
        status = "observed_coverage_complete";
    else if (!floor.down)
        status = "floor_direction_unavailable";
    else if (!preview.candidate_pixels.empty())
        status = "unverified_floor_preview_candidate";
    else if (!preview.pixels.empty())
        status = "inferred_preview";
    std::ofstream report(publish / "floor-preview.json");
    report << "{\"status\":\"" << status << "\",\"inferred_pixels\":" << preview.pixels.size()
           << ",\"remaining_nonopaque_pixels\":" << missing - preview.pixels.size()
           << ",\"floor_components\":" << preview.floor_components
           << ",\"accepted_components\":" << preview.accepted_components
           << ",\"oversized_components\":" << preview.oversized_components
           << ",\"unsupported_components\":" << preview.unsupported_components
           << ",\"failed_control_components\":" << preview.failed_control_components
           << ",\"control_masks\":" << preview.control_masks
           << ",\"maximum_accepted_control_rgb_error\":" << preview.maximum_accepted_control_rgb_error;
    if (guide) {
        report << ",\"guide_original_frame\":" << guide->original_frame
               << ",\"guided_components\":" << preview.guided_components
               << ",\"guided_control_masks\":" << preview.guided_control_masks
               << ",\"guided_control_passes\":" << preview.guided_control_passes
               << ",\"maximum_guided_control_error\":" << preview.maximum_guided_control_error
               << ",\"maximum_guided_seam_excess\":" << preview.maximum_guided_seam_excess
               << ",\"candidate_only_pixels\":" << preview.candidate_pixels.size()
               << ",\"candidate_remaining_nonopaque_pixels\":" << missing-preview.pixels.size()-preview.candidate_pixels.size()
               << ",\"seam_cut_attempts\":" << preview.seam_cut_attempts
               << ",\"seam_shifted_components\":" << preview.seam_shifted_components
               << ",\"seam_tapered_components\":" << preview.seam_tapered_components
               << ",\"seam_detail_components\":" << preview.seam_detail_components
               << ",\"seam_replaced_observed_pixels\":" << preview.seam_replaced_observed
               << ",\"seam_candidate_replaced_observed_pixels\":" << preview.seam_candidate_replaced_observed
               << ",\"seam_replaced_partial_pixels\":" << preview.seam_replaced_partial
               << ",\"seam_candidate_replaced_partial_pixels\":" << preview.seam_candidate_replaced_partial
               << ",\"seam_control_masks\":" << preview.seam_control_masks
               << ",\"seam_control_passes\":" << preview.seam_control_passes
               << ",\"maximum_shifted_control_error\":" << preview.maximum_shifted_control_error
               << ",\"maximum_shifted_seam_excess\":" << preview.maximum_shifted_seam_excess;
        if (preview.seam_detail_components)
            report << ",\"detail_gradient_rmse_before\":" << preview.maximum_detail_gradient_rmse_before
                   << ",\"detail_gradient_rmse_after\":" << preview.maximum_detail_gradient_rmse_after;
        if (preview.seam_crossing_components)
            report << ",\"crossing_components\":" << preview.seam_crossing_components
                   << ",\"crossing_rmse_before\":" << preview.maximum_crossing_rmse_before
                   << ",\"crossing_rmse_after\":" << preview.maximum_crossing_rmse_after;
        if (!preview.seam_guide_registration.empty()) {
            report << ",\"seam_guide_registration\":[";
            bool first=true;
            for (const auto &trial:preview.seam_guide_registration) {
                if (!first)
                    report << ',';
                first=false;
                const auto axis=trial.axis==panorama::FloorGuideAxis::x ? "x"
                               : trial.axis==panorama::FloorGuideAxis::y ? "y" : "none";
                report << "{\"tangent_shift_x\":"<<trial.shift.x<<",\"tangent_shift_y\":"<<trial.shift.y
                       << ",\"varying_axis\":\""<<axis<<"\",\"span_delta_x\":"<<trial.span_delta.x
                       << ",\"span_delta_y\":"<<trial.span_delta.y
                       << ",\"training_windows\":"<<trial.training<<",\"heldout_windows\":"<<trial.held_out
                       << ",\"heldout_pass_before\":"<<trial.before<<",\"heldout_pass_after\":"<<trial.after
                       << ",\"heldout_improved\":"<<trial.improved<<",\"heldout_lost\":"<<trial.lost
                       << ",\"supported\":"<<std::boolalpha<<trial.supported<<",\"applied\":"<<trial.applied<<'}';
            }
            report << ']';
        }
    }
    if (optical) {
        report << ",\"optical_rim_preview\":{\"image\":\"floor-preview-rim.png\","
                  "\"inferred_mask\":\"floor-preview-rim-inferred.png\",\"replaced_dim_pixels\":"
               << optical->rim_pixels << ",\"occlusion_extension_pixels\":" << optical->occlusion_extension_pixels
               << ",\"guided_controls\":" << optical->guided_controls
               << ",\"seam_controls\":" << optical->seam_controls
               << ",\"worst_guided_rgb\":" << optical->maximum_guided_error
               << ",\"worst_seam_rgb\":" << optical->maximum_seam_error
               << ",\"seam_excess\":" << optical->maximum_seam_excess;
        if (optical->tone_controls)
            report<<",\"brightness_controls\":"<<optical->tone_controls
                  <<",\"brightness_error_before\":"<<optical->tone_reference_error_before
                  <<",\"brightness_error_after\":"<<optical->tone_reference_error_after
                  <<",\"observed_tone_pixels\":"<<optical->observed_tone.size();
        if (optical->crossing_components)
            report << ",\"crossing_components\":" << optical->crossing_components
                   << ",\"crossing_rmse_before\":" << optical->maximum_crossing_rmse_before
                   << ",\"crossing_rmse_after\":" << optical->maximum_crossing_rmse_after;
        report << '}';
    }
    const bool inference=view!="panorama";
    report << ",\"view\":{\"image\":\""<<view<<".png\",\"inferred_mask\":";
    if (inference)
        report << '"' << view << "-inferred.png\"";
    else
        report << "null";
    report << ",\"provenance\":\""<<(inference ? "inferred_floor" : "observed")
           <<"\",\"remaining_nonopaque_pixels\":"<<view_missing<<"}}\n";
    report.close();
    require(bool(report), "Could not finish the inferred floor preview status");
    return view;
}

void write_json_text(std::ostream &out,std::string_view text);

void write_csv_path(std::ostream &out,const fs::path &path) {
    out<<'"';
    for (const char c:path.string()) {
        if (c=='"')
            out<<'"';
        out<<c;
    }
    out<<'"';
}

#ifdef PANORAMA_HAVE_MIXED_CALIBRATION
std::size_t write_native_observation_mask(const fs::path& path,const panorama::FisheyeAcquiredAperture& aperture) {
    const auto w=aperture.width,h=aperture.height;
    RgbImage mask{w,h,std::vector<std::uint8_t>(3*panorama::checked_area(w,h))};
    std::size_t observed=0;
    for (std::size_t y=0;y<h;++y) for (std::size_t x=0;x<w;++x) {
        if (!aperture.contains_interpolation_taps({double(x),double(y)})) continue;
        std::fill_n(mask.pixels.data()+3*(y*w+x),3,255);
        ++observed;
    }
    panorama::write_rgb_png(path,mask);
    return observed;
}

void preserve_unregistered_originals(const fs::path& output,
        std::span<const panorama::fisheye_cli::IndependentOriginal> sources,
        std::span<const fs::path> inputs,std::span<const std::string> input_hashes) {
    // The mixed estimator sorts its sources by content; do not identify
    // them by the input position or by basename.
    require(inputs.size()==sources.size() && inputs.size()==input_hashes.size(),
            "Disconnected source inventory is incomplete");
    std::multimap<fs::path,std::string> expected;
    for (std::size_t i=0;i<inputs.size();++i) expected.emplace(inputs[i],input_hashes[i]);
    const auto pending=output/".unregistered-originals.pending";
    require(fs::create_directory(pending),"Cannot stage disconnected originals");
    const Scratch cleanup{pending};
    std::ofstream record(pending/"report.json");
    record<<"{\"status\":\"separate_originals_without_verified_alignment\",\"coordinates\":\"original_sensor_pixels\","
             "\"relative_alignment_verified\":false,\"confirmed_sphere_coverage_pct\":null,\"synthetic_pixels\":0,\"views\":[";
    for (std::size_t i=0;i<sources.size();++i) {
        const auto& view=sources[i];
        const auto found=expected.find(view.file);
        require(found!=expected.end() && found->second==view.sha256 &&
                panorama::fisheye_cli::file_sha256(view.file)==view.sha256,
                "Original changed during disconnected camera diagnosis");
        expected.erase(found);
        if(i) record<<',';
        record<<"{\"original\":";
        write_json_text(record,view.file.string());
        record<<",\"sha256\":";write_json_text(record,view.sha256);
        record<<",\"width\":"<<view.aperture.width<<",\"height\":"<<view.aperture.height;
        if (view.measured) {
            const auto mask="source-"+std::to_string(i)+"-observed.png";
            const auto path=pending/mask;
            const auto count=write_native_observation_mask(path,view.aperture);
            record<<",\"observed_mask\":\""<<mask<<"\",\"observed_mask_sha256\":";
            write_json_text(record,panorama::fisheye_cli::file_sha256(path));
            record<<",\"observed_native_pixels\":"<<count;
        } else {
            record<<",\"observed_mask\":null,\"observed_native_pixels\":null,\"reason\":\"optical_footprint_unconfirmed\"";
        }
        record<<'}';
    }
    record<<"]";
    const auto logs=output/"candidates/floor/logs";
    if(fs::is_regular_file(logs/"rotation-support.csv") && fs::is_regular_file(logs/"rotation-sources.csv"))
        record<<",\"pair_support_attempt\":{\"pairs\":\"../candidates/floor/logs/rotation-support.csv\","
                "\"source_slots\":\"../candidates/floor/logs/rotation-sources.csv\"}";
    record<<"}\n";
    record.close();
    require(bool(record),"Could not record disconnected original observations");
    fs::rename(pending,output/"unregistered-originals");
}

// A non-packed frame can have a measured circular or full rectangular
// aperture. Keep the sensor observation, not an invented world direction.
// Never use this fallback for a 2:1 capture or a declared panorama.
bool preserve_single_fisheye_view(const fs::path& file,const fs::path& output) {
    int width=0,height=0,channels=0;
    require(stbi_info(file.string().c_str(),&width,&height,&channels) && width>0 && height>0,
            "Cannot read sensor JPEG dimensions");
    if (std::uint64_t(width)==2*std::uint64_t(height) || std::uint64_t(height)==2*std::uint64_t(width) ||
        std::uint64_t(width)*std::uint64_t(height)>panorama::maximum_resampling_source_pixels) return false;
    std::ifstream bytes(file,std::ios::binary);
    bytes.seekg(-2,std::ios::end);
    require(bytes && bytes.get()==0xff && bytes.get()==0xd9,"Cannot verify the end of the sensor JPEG");
    const auto rgb=panorama::read_rgb8(file,panorama::maximum_resampling_source_pixels);
    const auto measured=panorama::measure_fisheye_aperture(rgb,true,true);
    if (!measured.aperture && !measured.rectangular_corners) return false;
    if (measured.aperture) {
        const auto& circle=*measured.aperture;
        const auto span=[&](double centre,std::size_t extent) {
            return std::min(double(extent-1),centre+circle.usable_radius)
                 - std::max(0.,centre-circle.usable_radius);
        };
        if (span(circle.centre.x,rgb.width)<=.5*rgb.width ||
            span(circle.centre.y,rgb.height)<=.5*rgb.height) return false;
    }
    const panorama::FisheyeAcquiredAperture aperture{rgb.width,rgb.height,measured.aperture};
    const auto folder=output/"sensor-views";
    require(fs::create_directory(folder),"Cannot publish sensor observation");
    write_native_observation_mask(folder/"original-observed-mask.png",aperture);
    std::ofstream record(folder/"surviving-lens.json");
    record<<"{\"status\":\"one_verified_native_lens\",\"evidence\":";
    write_json_text(record,measured.aperture ? "single_aperture_spans_both_sensor_halves" :
                                              "single_rectangular_frame_with_supported_edges_and_corners");
    record<<",\"coordinates\":\"original_sensor\",\"original\":";
    write_json_text(record,file.string());
    record<<",\"original_sha256\":";
    write_json_text(record,panorama::fisheye_cli::file_sha256(file));
    record<<",\"width\":"<<rgb.width<<",\"height\":"<<rgb.height
          <<",\"observed_mask\":\"original-observed-mask.png\",\"verified_sphere\":false}\n";
    record.close();
    require(bool(record),"Could not preserve the single original lens observation");
    return true;
}
#endif

class DualSensorLayoutUnverified : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

void split_dual_capture(const fs::path &source,const fs::path &staging,const fs::path &output,
        const std::string &prefix,std::ostream &manifest,std::vector<fs::path> &paths,bool allow_black_padding,
        bool allow_one_empty_sensor) {
    std::ifstream original(source,std::ios::binary);
    std::array<unsigned char,2> marker{};
    original.read(reinterpret_cast<char *>(marker.data()),marker.size());
    require(original && marker==std::array<unsigned char,2>{0xff,0xd8},"Dual-fisheye capture must be a JPEG");
    constexpr auto view_pixel_budget=panorama::maximum_resampling_source_pixels;
    constexpr auto capture_pixel_budget=2*view_pixel_budget;
    int width=0,height=0,channels=0;
    const auto name=source.string();
    require(stbi_info(name.c_str(),&width,&height,&channels) && height>0 && width>0,
            "Cannot read dual-fisheye JPEG dimensions");
    bool horizontal=width%2==0 && width/2==height;
    const bool padded=!horizontal && !(height%2==0 && height/2==width);
    if (padded && !allow_black_padding)
        throw DualSensorLayoutUnverified("Expected a dual-fisheye JPEG with two square views");
    const auto image=panorama::read_rgb8(source,capture_pixel_budget);
    require(image.width==std::size_t(width) && image.height==std::size_t(height),
            "Decoded dual-fisheye dimensions differ from the JPEG header");
    int origin_x=0,origin_y=0;
    if(padded) {
        int left=width,right=-1,top=height,bottom=-1;
        for(int y=0;y<height;++y)for(int x=0;x<width;++x) {
            const auto* rgb=image.pixels.data()+3*(std::size_t(y)*image.width+x);
            if(std::max({rgb[0],rgb[1],rgb[2]})<=panorama::fisheye_rim_black_level_limit)continue;
            left=std::min(left,x);right=std::max(right,x);top=std::min(top,y);bottom=std::max(bottom,y);
        }
        if (right<left || bottom<top)
            throw DualSensorLayoutUnverified("No observed sensor area in packed JPEG");
        const bool side_by_side=width%2==0 && width/2<=height && bottom-top+1<=width/2;
        const bool stacked=height%2==0 && height/2<=width && right-left+1<=height/2;
        if (side_by_side==stacked)
            throw DualSensorLayoutUnverified("Padded JPEG does not identify a unique pair of square sensor regions");
        horizontal=side_by_side;
        // Centre the square around the observed interval. Every pixel above
        // the existing optical-black limit stays in the decoded view.
        if(horizontal)origin_y=std::clamp((top+bottom+1-width/2)/2,0,height-width/2);
        else origin_x=std::clamp((left+right+1-height/2)/2,0,width-height/2);
    }
    const auto side=std::size_t(horizontal?width/2:height/2);
    require(side && side<=view_pixel_budget/side,"A dual-fisheye sensor view exceeds the original-image pixel budget");
    constexpr std::array horizontal_labels{"left.png","right.png"};
    constexpr std::array vertical_labels{"top.png","bottom.png"};
    const auto &labels=horizontal?horizontal_labels:vertical_labels;
    const auto fingerprint=panorama::rgb8_fingerprint(image,capture_pixel_budget);
    const auto region=[&](std::size_t i) {
        return std::pair{std::size_t(origin_x)+(horizontal?i*side:0),
                         std::size_t(origin_y)+(horizontal?0:i*side)};
    };
    const auto is_uniform_optical_black=[&](std::size_t i) {
        const auto [x,y]=region(i);
        const auto* colour=image.pixels.data()+3*(y*image.width+x);
        if (std::max({colour[0],colour[1],colour[2]})>panorama::fisheye_rim_black_level_limit) return false;
        for (std::size_t row=0;row<side;++row) {
            const auto* first=image.pixels.data()+3*((row+y)*image.width+x);
            for (std::size_t column=0;column<side;++column)
                if (!std::equal(colour,colour+3,first+3*column)) return false;
        }
        return true;
    };
    std::optional<std::size_t> empty_sensor;
    if (allow_one_empty_sensor && !padded) {
        const bool first_empty=is_uniform_optical_black(0),second_empty=is_uniform_optical_black(1);
        if(first_empty!=second_empty)empty_sensor=first_empty?0:1;
    }
    for (std::size_t i=0;i<2;++i) {
        if (empty_sensor==i) continue;
        RgbImage view{side,side,std::vector<std::uint8_t>(3*side*side)};
        const auto [x,y]=region(i);
        for (std::size_t row=0;row<side;++row)
            std::copy_n(image.pixels.data()+3*((row+y)*image.width+x),3*side,view.pixels.data()+3*row*side);
        const auto camera=panorama::measure_fisheye_aperture(view,true,true);
        if (!camera.aperture)
            throw DualSensorLayoutUnverified(std::string("Sensor view ")+labels[i]+" has no verified circular aperture");
        const auto relative=fs::path("sensor-views")/(prefix+labels[i]);
        const auto file=staging/relative;
        panorama::write_rgb_png(file,view);
        const auto decoded=panorama::read_rgb8(file,view_pixel_budget);
        require(decoded.width==side && decoded.height==side && decoded.pixels==view.pixels,
                "Decoded sensor view differs from the original JPEG");
        manifest<<paths.size()<<',';
        write_csv_path(manifest,relative);
        manifest<<',';
        write_csv_path(manifest,source);
        manifest<<','<<x<<','<<y<<','<<side<<','<<side<<','<<fingerprint<<','
                <<panorama::rgb8_fingerprint(view,view_pixel_budget)<<'\n';
        paths.push_back(output/relative);
        if (empty_sensor) {
            // The kept view must have a certified aperture. Its pixels and
            // optical support remain in sensor coordinates, not on a sphere.
            const auto mask_name=relative.stem().string()+"-observed-mask.png";
            RgbImage mask{side,side,std::vector<std::uint8_t>(3*side*side)};
            const panorama::FisheyeAcquiredAperture aperture{side,side,camera.aperture};
            for (std::size_t row=0;row<side;++row)
                for (std::size_t column=0;column<side;++column)
                    if(aperture.contains_interpolation_taps({double(column),double(row)}))
                        std::fill_n(mask.pixels.data()+3*(row*side+column),3,255);
            panorama::write_rgb_png(file.parent_path()/mask_name,mask);
            std::ofstream record(file.parent_path()/"surviving-lens.json");
            record<<"{\"status\":\"one_verified_native_lens\",\"missing_slot_evidence\":\"uniform_decoded_optical_black\","
                  "\"image\":";
            write_json_text(record,file.filename().string());
            record<<",\"observed_mask\":";
            write_json_text(record,mask_name);
            record<<",\"empty_slot\":";
            write_json_text(record,labels[*empty_sensor]);
            record<<",\"width\":"<<side<<",\"height\":"<<side
                  <<",\"capture_binding\":\"../dual-fisheye-input.csv\",\"verified_sphere\":false}\n";
            record.close();
            require(bool(record),"Could not preserve the surviving native lens evidence");
        }
    }
    if(padded) {
        unsigned maximum=0;
        for(std::size_t y=0;y<image.height;++y)for(std::size_t x=0;x<image.width;++x) {
            if(horizontal ? (y>=std::size_t(origin_y) && y<std::size_t(origin_y)+side)
                          : (x>=std::size_t(origin_x) && x<std::size_t(origin_x)+side))continue;
            const auto* rgb=image.pixels.data()+3*(y*image.width+x);
            maximum=std::max(maximum,unsigned(std::max({rgb[0],rgb[1],rgb[2]})));
        }
        if (maximum>panorama::fisheye_rim_black_level_limit)
            throw DualSensorLayoutUnverified("Excluded padding contains observed source pixels");
        std::ofstream record(staging/"sensor-views"/(prefix+"padding.json"));
        record<<"{\"axis\":\""<<(horizontal?"horizontal":"vertical")<<"\",\"capture_width\":"<<width
              <<",\"capture_height\":"<<height<<",\"origin_x\":"<<origin_x<<",\"origin_y\":"<<origin_y
              <<",\"view_side\":"<<side<<",\"excluded_pixels\":"<<image.width*image.height-2*side*side
              <<",\"maximum_excluded_code\":"<<maximum<<"}\n";
        record.close();
        require(bool(record),"Could not record measured sensor padding");
    }
}

std::vector<fs::path> split_dual_fisheye(std::span<const fs::path> captures,const fs::path &out,
        bool allow_black_padding=false,bool preserve_single_sensor=false) {
    const Scratch staging{out/".dual-fisheye-intake"};
    require(fs::create_directories(staging.path/"sensor-views"),
            "Could not create the decoded sensor view directory");
    const auto manifest_name="dual-fisheye-input.csv";
    std::ofstream manifest(staging.path/manifest_name);
    manifest<<"view,file,original,x,y,width,height,original_rgb_fingerprint,view_rgb_fingerprint\n";
    std::vector<fs::path> paths;
    const bool multiple=captures.size()>1;
    for (std::size_t i=0;i<captures.size();++i) {
        const auto prefix=multiple ? std::to_string(i)+"-" : std::string{};
        try {
            split_dual_capture(captures[i],staging.path,out,prefix,manifest,paths,allow_black_padding,
                               preserve_single_sensor && !multiple);
        } catch (const std::exception &error) {
            if (!multiple)
                throw;
            throw std::runtime_error("Dual-fisheye capture "+captures[i].string()+": "+error.what());
        }
    }
    manifest.close();
    require(bool(manifest),"Could not record decoded sensor coordinates");
    fs::rename(staging.path/"sensor-views",out/"sensor-views");
    fs::rename(staging.path/manifest_name,out/manifest_name);
    return paths;
}

Coverage publish_images(const fs::path &publish, const fs::path &image, const fs::path &seams,
                        const fs::path &floor_mask, const Verification &proof, const FloorSelection &floor,
                        std::span<const fs::path> originals, std::span<const std::size_t> reference_slots,
                        bool preview_requested,std::span<const std::uint8_t> dim_rim,
                         std::span<const std::uint8_t> alternate_rim) {
    const auto ownership = panorama::read_rgb8(seams / "seam-source-map.png");
    int w = 0, h = 0, channels = 0;
    const std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> rgba(
        stbi_load(image.string().c_str(), &w, &h, &channels, 4), stbi_image_free);
    require(rgba && channels == 4 && w > 0 && h > 0 && w == 2 * h &&
                std::size_t(w) == ownership.width && std::size_t(h) == ownership.height &&
                ownership.width * ownership.height == proof.checked_pixels,
            "Final raster does not match the independently checked sphere");
    std::optional<RgbImage> mask;
    if (floor.selected_frame) {
        mask = panorama::read_rgb8(floor_mask);
        require(mask->width == ownership.width && mask->height == ownership.height,
                "Floor mask and checked sphere have different dimensions");
    }
    RgbImage alpha{ownership.width, ownership.height, std::vector<std::uint8_t>(ownership.pixels.size())};
    auto source_map = alpha;
    Coverage count{ownership.width, ownership.height};
    std::size_t rim = 0;
    for (std::size_t p = 0; p < proof.checked_pixels; ++p) {
        const auto a = rgba.get()[4 * p + 3];
        const auto index = ownership.pixels[3 * p + 1];
        require(index <= reference_slots.size(), "Seam map references an unknown original");
        std::size_t owner = index ? reference_slots[index - 1] + 1 : 0;
        if (mask && mask->pixels[3 * p])
            owner = *floor.selected_frame + 1;
        if (rim < proof.rim_cells.size() && proof.rim_cells[rim].pixel == p) {
            const auto &cell = proof.rim_cells[rim++];
            require(!owner && cell.alpha == a && cell.reference_frame < reference_slots.size(),
                    "Rim ledger and source map disagree");
            owner = reference_slots[cell.reference_frame] + 1;
        }
        require(bool(a) == bool(owner) && owner <= originals.size(), "Coverage has no verified original owner");
        count.missing += a == 0;
        count.partial += a > 0 && a < 255;
        count.full += a == 255;
        std::fill_n(alpha.pixels.begin() + 3 * p, 3, a);
        const auto colour=source_colour(owner);
        std::copy(colour.begin(),colour.end(),source_map.pixels.begin()+3*p);
    }
    require(rim == proof.rim_cells.size(), "Rim ledger is not sorted within the output sphere");
    std::ofstream measured;
    for (const auto &entry:proof.subpixel_seam_witnesses) {
        const auto &edge=entry.edge;
        require(edge.from<proof.checked_pixels && edge.to<proof.checked_pixels &&
                edge.first_frame<reference_slots.size() && edge.second_frame<reference_slots.size(),
                "Subpixel seam uses an unknown output pixel or original");
        const auto before=rgba.get()+4*edge.from,after=rgba.get()+4*edge.to;
        if (before[3]!=255 || after[3]!=255 ||
            !std::equal(entry.first_rgb.begin(),entry.first_rgb.end(),before) ||
            !std::equal(entry.second_rgb.begin(),entry.second_rgb.end(),after))
            continue;
        if (!measured.is_open()) {
            measured.open(publish/"seam-subpixel-witnesses.csv");
            require(bool(measured),"Could not open the original subpixel seam evidence");
            measured<<"from,to,first_source,second_source,split,linear_rgb_gap,gradient_error,"
                    "first_original_x,first_original_y,second_original_x,second_original_y\n"
                    <<std::setprecision(17);
        }
        measured<<edge.from<<','<<edge.to<<','<<reference_slots[edge.first_frame]<<','
                <<reference_slots[edge.second_frame]<<','<<edge.split<<','<<edge.colour_gap<<','
                <<entry.gradient_error<<','<<entry.first_original[0]<<','<<entry.first_original[1]<<','
                <<entry.second_original[0]<<','<<entry.second_original[1]<<'\n';
        ++count.subpixel_witnesses;
        count.resolved_conflicts+=!proof.colour || entry.encoded_conflict;
    }
    if (measured.is_open()) {
        measured.close();
        require(bool(measured),"Could not finish the original subpixel seam evidence");
    }
    fs::copy_file(image, publish / "panorama.png");
    panorama::write_rgb_png(publish / "coverage.png", alpha);
    panorama::write_rgb_png(publish / "source-map.png", source_map);
    if (preview_requested)
        count.view=write_floor_preview(publish,count,std::span(rgba.get(),4*proof.checked_pixels),floor,dim_rim,alternate_rim);
    panorama::write_spherical_view_manifest(publish,count.view);
    std::ofstream legend(publish / "sources.csv");
    legend << "source,red,green,blue,original\n";
    for (std::size_t i = 0; i < originals.size(); ++i) {
        const auto colour=source_colour(i+1);
        legend << i << ',' << unsigned(colour[0]) << ',' << unsigned(colour[1]) << ',' << unsigned(colour[2]) << ',';
        write_csv_path(legend,originals[i]);
        legend<<'\n';
    }
    legend.close();
    require(bool(legend), "Could not write the source-map legend");
    return count;
}

struct PanoramaRaster {
    std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> bytes{nullptr,stbi_image_free};

    PanoramaRaster(const fs::path &path,const Coverage &coverage,int expected_channels) {
        int w=0,h=0,channels=0;
        bytes.reset(stbi_load(path.string().c_str(),&w,&h,&channels,4));
        require(bytes && w>0 && h>0 && std::size_t(w)==coverage.width && std::size_t(h)==coverage.height &&
                (expected_channels==0 || channels==expected_channels),"Verified panorama layer has an invalid raster");
    }

    const stbi_uc *at(std::size_t position) const {return bytes.get()+4*position;}
};

bool publish_local_geometry(const fs::path &publish,const fs::path &merged,
                            const Coverage &coverage,const Verification &prior,
                            std::span<const std::size_t> moved) {
    const auto area=coverage.width*coverage.height;
    const PanoramaRaster original(publish/"panorama.png",coverage,4);
    const PanoramaRaster corrected(merged,coverage,4);
    std::vector<std::uint8_t> changed(area);
    for (const auto p:moved) {
        require(p<area && !changed[p],"Invalid independently verified geometry centre");
        changed[p]=1;
    }
    const auto protected_edge=[&](std::size_t a,std::size_t b) {
        require(a<area && b<area,"Invalid protected original edge");
        return changed[a] || changed[b];
    };
    if (std::ranges::any_of(prior.seam_witnesses,[&](const auto &e){return protected_edge(e.from,e.to);}) ||
        std::ranges::any_of(prior.subpixel_seam_witnesses,[&](const auto &e) {
            return protected_edge(e.edge.from,e.edge.to);
        }) ||
        (prior.colour && std::ranges::any_of(prior.colour->residuals,[&](const auto &e) {
            return protected_edge(e.from,e.to);
        })))
        return false;

    for (std::size_t p=0;p<area;++p) {
        const auto a=original.at(p),b=corrected.at(p);
        require(a[3]==b[3] && bool(changed[p])==!std::equal(a,a+3,b),
                "Verified geometry merge differs from the previous layers outside its replayed centres");
        if (changed[p])
            for (std::size_t c=0;c<3;++c)
                if ((a[c]!=255 && b[c]==255) || (a[c]!=0 && b[c]==0))
                    return false;
    }

    // Leave the inspected reconstruction and its boundary in the same state.
    if (coverage.view!="panorama") {
        const auto name=std::string(coverage.view);
        const PanoramaRaster view(publish/(name+".png"),coverage,4);
        const PanoramaRaster inferred(publish/(name+"-inferred.png"),coverage,0);
        const auto stable=[&](std::size_t p) {
            const auto mask=inferred.at(p);
            return std::none_of(mask,mask+3,[](auto c){return c!=0;}) &&
                   original.at(p)[3]==255 && std::equal(original.at(p),original.at(p)+4,view.at(p));
        };
        for (const auto p:moved) {
            const auto row=p/coverage.width*coverage.width,x=p%coverage.width;
            if (!stable(p) || !stable(row+(x+coverage.width-1)%coverage.width) ||
                !stable(row+(x+1)%coverage.width) || (p>=coverage.width && !stable(p-coverage.width)) ||
                (p+coverage.width<area && !stable(p+coverage.width)))
                return false;
        }
        RgbImage rgb{coverage.width,coverage.height,std::vector<std::uint8_t>(3*area)};
        std::vector<double> alpha(area);
        for (std::size_t p=0;p<area;++p) {
            std::copy_n(changed[p] ? corrected.at(p) : view.at(p),3,rgb.pixels.data()+3*p);
            alpha[p]=view.at(p)[3]/255.;
        }
        const auto replacement=publish/"registered-preview.png";
        panorama::write_fractional_coverage_png(replacement,rgb,alpha);
        fs::rename(replacement,publish/(name+".png"));
    }
    fs::copy_file(merged,publish/"panorama.png",fs::copy_options::overwrite_existing);
    panorama::write_spherical_view_manifest(publish,coverage.view);
    return true;
}

struct GeometryDecision {
    std::string_view status;
    std::size_t centres=0;
};

GeometryDecision try_local_geometry(const fs::path &logs,const fs::path &work,const fs::path &publish,
        const fs::path &rig,const fs::path &rim,const fs::path &colour,std::span<const fs::path> images,
        std::span<const std::size_t> original_slots,const Arguments &base,
        const Coverage &coverage,const Verification &prior,
        const std::optional<std::pair<fs::path,fs::path>> &floor_input) {
    const auto patches=work/"local-geometry",tracks=work/"native-tracks",merged=work/"registered";
    auto render_flags=base;
    render_flags.insert(render_flags.end(),{"--native-track-audit",tracks.string(),"--close-native-tracks",
        "--local-native-tracks","--measure-native-mesh-anchors","--render-local-overlap",patches.string()});
    const auto candidate=[&](const std::string &stage,Arguments flags,Verification &result) {
        Arguments command{"panorama_verify_fisheye_render",rig.string()};
        command.insert(command.end(),flags.begin(),flags.end());
        append_images(command,images);
        return run_stage(logs,stage,std::move(command),[&](int argc,char **argv) {
            return panorama::fisheye_cli::verify(argc,argv,&result);
        },true)==0;
    };
    Verification rendered;
    if (!candidate("native-geometry-render",std::move(render_flags),rendered))
        return {"render_rejected"};

    auto flags=base;
    flags.insert(flags.end(),{"--local-overlap-proof",patches.string()});
    if (floor_input)
        flags.insert(flags.end(),{"--floor-patch",floor_input->first.string(),floor_input->second.string(),
                                  "--merge-verified-floor-geometry",merged.string()});
    else {
        if (!prior.rim_cells.empty())
            flags.insert(flags.end(),{"--verify-rim-area",rim.string()});
        flags.insert(flags.end(),{"--verify-frozen-colour",colour.string(),"--merge-verified-layers",merged.string()});
    }
    Verification verified;
    if (!candidate("native-geometry-proof",std::move(flags),verified))
        return {"proof_rejected"};
    if (verified.local_geometry_centres.empty())
        return {"no_verified_centres"};
    const bool compatible=floor_input
        ? verified.conflicting_edges==prior.conflicting_edges &&
              verified.floor_replaced_pixels==prior.floor_replaced_pixels &&
              verified.floor_donor_centres==prior.floor_donor_centres &&
              verified.floor_gain_replayed==prior.floor_gain_replayed
        : verified.colour && verified.colour->safe && verified.colour->residuals==prior.colour->residuals &&
              verified.colour->changed_pixels==prior.colour->changed_pixels;
    if (!compatible || verified.checked_pixels!=prior.checked_pixels ||
        verified.unmeasured_edges!=prior.unmeasured_edges)
        return {"earlier_proof_changed"};
    const auto image=merged/(floor_input ? "spherical-merged.png" : "spherical-rim-merged.png");
    if (!publish_local_geometry(publish,image,coverage,prior,verified.local_geometry_centres))
        return {"touches_protected_result"};

    fs::copy_file(patches/"local-panorama-samples.csv",publish/"local-geometry-samples.csv");
    fs::copy_file(patches/"local-panorama-summary.json",publish/"local-geometry-proof.json");
    if (floor_input)
        fs::copy_file(merged/"merged-panorama-summary.json",publish/"local-geometry-merge.json");
    std::ofstream applied(publish/"local-geometry-applied.csv");
    applied<<"x,y\n";
    for (const auto p:verified.local_geometry_centres)
        applied<<p%coverage.width<<','<<p/coverage.width<<'\n';
    applied.close();
    require(bool(applied),"Could not write the applied local geometry centres");
    std::ofstream references(publish/"local-geometry-sources.csv");
    references<<"reference_frame,original_slot\n";
    for (std::size_t i=0;i<original_slots.size();++i)
        references<<i<<','<<original_slots[i]<<'\n';
    references.close();
    require(bool(references),"Could not write local geometry original frame references");
    return {"verified",verified.local_geometry_centres.size()};
}

std::optional<panorama::fisheye_cli::DisplayTransitionAudit> try_display_transition(
        const fs::path &logs,const fs::path &work,const fs::path &publish,const fs::path &rig,
        const fs::path &rim,const fs::path &colour,std::span<const fs::path> images,
        std::span<const std::size_t> reference_slots,const Arguments &base,
        const Coverage &coverage,const Verification &prior,bool geometry_published,bool refine_flat_edges) {
    const bool inferred=coverage.view!="panorama";
    const auto base_view=std::string(coverage.view);
    const std::string selection=inferred ? "floor-transition-preview" : "transition-preview";
    const auto inferred_path=inferred ? std::optional(publish/(base_view+"-inferred.png")) : std::nullopt;
    auto protected_path=inferred_path;
    const auto tone_path=publish/"observed-transition-mask.png";
    std::optional<PanoramaRaster> tone;
    if (fs::is_regular_file(tone_path)) {
        require(inferred_path.has_value(),"Observed floor tone needs a floor preview");
        tone.emplace(tone_path,coverage,0);
        const PanoramaRaster floor_mask(*inferred_path,coverage,0);
        const auto area=coverage.width*coverage.height;
        RgbImage protected_mask{coverage.width,coverage.height,std::vector<std::uint8_t>(3*area)};
        for (std::size_t p=0;p<area;++p)
            std::fill_n(protected_mask.pixels.begin()+3*p,3,std::max(tone->at(p)[0],floor_mask.at(p)[0]));
        protected_path=work/"display-protection-mask.png";
        panorama::write_rgb_png(*protected_path,protected_mask);
    }
    const panorama::fisheye_cli::DisplayTransitionRequest request{
        work/"display-transition",protected_path,inferred && refine_flat_edges};
    Arguments command{"panorama_verify_fisheye_render",rig.string()};
    command.insert(command.end(),base.begin(),base.end());
    if (!prior.rim_cells.empty())
        command.insert(command.end(),{"--verify-rim-area",rim.string()});
    if (geometry_published)
        command.insert(command.end(),{"--local-overlap-proof",(work/"local-geometry").string()});
    command.insert(command.end(),{"--verify-frozen-colour",colour.string()});
    append_images(command,images);

    Verification verified;
    const auto code=run_stage(logs,"display-transition-proof",std::move(command),[&](int argc,char **argv) {
        return panorama::fisheye_cli::verify(argc,argv,&verified,false,&request);
    },true);
    if (code || !verified.display_transition)
        return {};
    const auto &audit=*verified.display_transition;
    if (!audit.changed_pixels || audit.conflicts_before!=prior.colour->conflicts_after ||
        audit.conflicts_after>=audit.conflicts_before)
        return {};

    const auto area=coverage.width*coverage.height;
    const PanoramaRaster original(publish/"panorama.png",coverage,4);
    const PanoramaRaster replayed(request.output/"base/spherical-rim-merged.png",coverage,4);
    const PanoramaRaster mixed(request.output/"transition-raster.png",coverage,4);
    const PanoramaRaster mask(request.output/"transition-mask.png",coverage,0);
    const PanoramaRaster prior_view(publish/(base_view+".png"),coverage,4);
    std::optional<PanoramaRaster> inferred_mask;
    if (request.inferred_mask)
        inferred_mask.emplace(*request.inferred_mask,coverage,0);
    const auto stable=[&](std::size_t p) {
        const auto a=original.at(p),v=prior_view.at(p);
        if (a[3]!=255 || !std::equal(a,a+4,v))
            return false;
        if (!inferred_mask)
            return true;
        const auto m=inferred_mask->at(p);
        return m[0]==0 && m[1]==0 && m[2]==0;
    };
    RgbImage rgb{coverage.width,coverage.height,std::vector<std::uint8_t>(3*area)};
    std::vector<double> opacity(area);
    std::size_t changed=0;
    for (std::size_t p=0;p<area;++p) {
        const auto a=original.at(p),b=mixed.at(p),m=mask.at(p);
        const auto previous=prior_view.at(p);
        const bool moved=!std::equal(a,a+3,b);
        if (!std::equal(a,a+4,replayed.at(p)) || a[3]!=b[3] || m[3]!=255 ||
            !std::all_of(m,m+3,[&](auto c){return c==std::uint8_t(255*moved);}))
            return {};
        if (moved) {
            const auto row=p/coverage.width*coverage.width,x=p%coverage.width;
            if (!stable(p) || !stable(row+(x+coverage.width-1)%coverage.width) ||
                !stable(row+(x+1)%coverage.width) || (p>=coverage.width && !stable(p-coverage.width)) ||
                (p+coverage.width<area && !stable(p+coverage.width)))
                return {};
            for (std::size_t c=0;c<3;++c)
                if (a[c]!=b[c] && (a[c]==0 || a[c]==255 || b[c]==0 || b[c]==255))
                    return {};
        }
        changed+=moved;
        std::copy_n(moved ? b : previous,3,rgb.pixels.begin()+3*p);
        opacity[p]=previous[3]/255.;
    }
    if (changed!=audit.changed_pixels)
        return {};

    panorama::write_fractional_coverage_png(publish/(selection+".png"),rgb,opacity);
    if (inferred_path)
        fs::copy_file(*inferred_path,publish/(selection+"-inferred.png"));
    if (tone) {
        RgbImage combined{coverage.width,coverage.height,std::vector<std::uint8_t>(3*area)};
        for (std::size_t p=0;p<area;++p)
            std::fill_n(combined.pixels.begin()+3*p,3,std::max(tone->at(p)[0],mask.at(p)[0]));
        panorama::write_rgb_png(tone_path,combined);
    } else
        fs::copy_file(request.output/"transition-mask.png",tone_path);
    fs::copy_file(request.output/"transition-summary.json",publish/"display-transition-audit.json");
    fs::copy_file(request.output/"transition-residuals.csv",publish/"display-transition-residuals.csv");
    std::ofstream metadata(publish/"display-transition.json");
    metadata<<"{\"image\":\""<<selection<<".png\",\"base_view\":\""<<base_view
            <<".png\",\"transition_mask\":\"observed-transition-mask.png\",\"inferred_mask\":";
    if (inferred)
        metadata<<'"'<<selection<<"-inferred.png\"";
    else
        metadata<<"null";
    metadata<<",\"reference_source_originals\":[";
    for (std::size_t i=0;i<reference_slots.size();++i) {
        if (i)metadata<<',';
        metadata<<reference_slots[i];
    }
    metadata<<"]}\n";
    metadata.close();
    require(bool(metadata),"Could not write the display transition provenance");
    panorama::write_spherical_view_manifest(publish,selection);
    return audit;
}

bool publish_observed_colour_view(const fs::path &candidate,const fs::path &publish,
                                  const Coverage &coverage,std::string_view report_name,bool allow_partial=false) {
    const auto original=publish/"panorama.png";
    const auto preview=publish/"transition-preview.png";
    if (!fs::is_regular_file(candidate/"transition-preview.png"))
        return false;
    const auto area=coverage.width*coverage.height;
    const PanoramaRaster recorded(original,coverage,4);
    const PanoramaRaster blended(candidate/"transition-preview.png",coverage,4);
    RgbImage changed{coverage.width,coverage.height,std::vector<std::uint8_t>(3*area)};
    for (std::size_t p=0;p<area;++p) {
        const auto a=recorded.at(p),b=blended.at(p);
        const bool different=!std::equal(a,a+3,b);
        if (b[3]!=a[3] || (a[3]!=255 && (!allow_partial || different)))
            return false;
        std::fill_n(changed.pixels.begin()+3*p,3,255*different);
    }
    fs::copy_file(candidate/"transition-preview.png",preview,fs::copy_options::overwrite_existing);
    panorama::write_rgb_png(publish/"observed-transition-mask.png",changed);
    fs::copy_file(candidate/report_name,publish/report_name);
    panorama::write_spherical_view_manifest(publish,"transition-preview");
    return true;
}

void publish_source_repair(const fs::path &candidate,const fs::path &publish,const Coverage &coverage,
                           std::span<const std::size_t> reference_slots) {
    const PanoramaRaster checked(candidate/"source-repair-map.png",coverage,3);
    RgbImage ownership{coverage.width,coverage.height,
        std::vector<std::uint8_t>(3*coverage.width*coverage.height)};
    for (std::size_t p=0;p<coverage.width*coverage.height;++p) {
        const auto slot=checked.at(p)[1];
        require(slot<=reference_slots.size(),"Unknown source in the selected repair");
        if (slot) {
            const auto colour=source_colour(reference_slots[slot-1]+1);
            std::copy(colour.begin(),colour.end(),ownership.pixels.begin()+3*p);
        }
    }
    require(publish_observed_colour_view(candidate,publish,coverage,"source-repair-changes.png",true),
            "Source repair changed the selected coverage");
    panorama::write_rgb_png(publish/"selected-source-map.png",ownership);
    fs::copy_file(candidate/"source-repair-edits.csv",publish/"source-repair-edits.csv");
}

bool try_measured_floor_colour_view(const fs::path &logs,const fs::path &work,const fs::path &publish,
        const fs::path &rig,std::span<const fs::path> images,const Arguments &base,const Coverage &coverage,
        const std::pair<fs::path,fs::path> &floor,bool geometry_published) {
    const auto candidate=work/"floor-colour-view";
    Arguments command{"panorama_verify_fisheye_render",rig.string()};
    command.insert(command.end(),base.begin(),base.end());
    command.insert(command.end(),{"--floor-patch",floor.first.string(),floor.second.string(),
        "--render-floor-colour-view",candidate.string(),(publish/"panorama.png").string()});
    if (geometry_published)
        command.insert(command.end(),{"--local-overlap-proof",(work/"local-geometry").string(),
            "--merge-verified-floor-geometry",(work/"floor-colour-geometry").string()});
    append_images(command,images);
    if (run_stage(logs,"floor-colour-proof",std::move(command),[](int argc,char **argv) {
            return panorama::fisheye_cli::verify(argc,argv);
        },true))
        return false;
    return publish_observed_colour_view(candidate,publish,coverage,"floor-colour-view.json");
}

panorama::fisheye_cli::ColourAudit verify_published_seam_colour(const fs::path &logs,const std::string &stage,
        const fs::path &rig,std::span<const fs::path> images,const Arguments &base,const fs::path &image,
        const fs::path &comparison,const fs::path &work,bool geometry_published,
        bool restore_candidate=false,bool repair_boundaries=false,bool verify_encoded_split_seams=false,
        bool repair_sources=false,bool saturated_tone=false,bool aligned_tone=false,bool wide_seams=false) {
    auto flags=base;
    flags.insert(flags.end(),{"--verify-selected-seams",image.string(),comparison.string()});
    if(wide_seams)flags.emplace_back("--verify-wide-seams");
    if (restore_candidate)
        flags.emplace_back("--restore-selected-details");
    if (repair_boundaries)
        flags.emplace_back("--repair-selected-boundaries");
    if (verify_encoded_split_seams)
        flags.emplace_back("--verify-encoded-split-seams");
    if (repair_sources)
        flags.insert(flags.end(),{"--repair-selected-sources",(logs/"source-repair").string()});
    if (saturated_tone)
        flags.insert(flags.end(),{"--repair-saturated-seam-tone",(logs/"saturated-tone").string()});
    if (aligned_tone)
        flags.insert(flags.end(),{"--repair-aligned-seam-tone",(logs/"aligned-tone").string()});
    if (geometry_published)
        flags.insert(flags.end(),{"--local-overlap-proof",(work/"local-geometry").string()});
    auto verified=replay(logs,stage,rig,images,std::move(flags));
    require(verified.colour.has_value(),"Selected panorama has no encoded seam proof");
    return std::move(*verified.colour);
}

bool try_full_multiband_view(const fs::path &logs,const fs::path &work,const fs::path &publish,
                            const fs::path &rig,std::span<const fs::path> images,const Arguments &base,
                            const Coverage &coverage,bool earlier_transition,bool block_exposure,bool partial_blend,bool coupled_seams,
                            bool verify_boundary_seams,bool protect_selected_details,bool repair_selected_boundaries,
                            bool geometry_published,
                            panorama::fisheye_cli::FloorContourSources *floor_contours,bool guard_full_multiband) {
    const bool private_proposal=guard_full_multiband && !partial_blend && !block_exposure;
    const auto candidate=work/"full-multiband";
    const auto preview=publish/"transition-preview.png";
    const auto original=publish/"panorama.png";
    const auto &previous=earlier_transition ? preview : original;
    Arguments command{"panorama_verify_fisheye_render",rig.string()};
    command.insert(command.end(),base.begin(),base.end());
    const auto mode=partial_blend ? "--render-partial-multiband" :
        block_exposure ? "--render-block-exposure" :
        private_proposal ? "--propose-full-multiband" : "--render-full-multiband";
    command.insert(command.end(),{mode,candidate.string(),previous.string()});
    if (floor_contours)
        command.emplace_back("--repair-floor-contours");
    if (coupled_seams)
        command.emplace_back("--coupled-seam-repair");
    if (verify_boundary_seams && partial_blend)
        command.emplace_back("--verify-boundary-seams");
    append_images(command,images);
    if (run_stage(logs,"full-multiband-proof",std::move(command),[&](int argc,char **argv) {
            return panorama::fisheye_cli::verify(argc,argv,nullptr,false,nullptr,floor_contours);
        },true))
        return false;

    if (coupled_seams && fs::is_regular_file(candidate/"coupled-seams.json"))
        fs::copy_file(candidate/"coupled-seams.json",logs/"coupled-seams.json");
    if (block_exposure && fs::is_regular_file(candidate/"opencv-block-exposure.json"))
        fs::copy_file(candidate/"opencv-block-exposure.json",logs/"opencv-block-exposure.json");
    if (partial_blend && fs::is_regular_file(candidate/"full-multiband.json"))
        fs::copy_file(candidate/"full-multiband.json",logs/"partial-multiband.json");
    if (floor_contours && fs::is_regular_file(candidate/"floor-contour-base.png")) {
        fs::copy_file(candidate/"floor-contour-base.png",publish/"floor-contour-base.png");
        fs::copy_file(candidate/"floor-contour.json",publish/"floor-contour.json");
    }
    if ((protect_selected_details || private_proposal) && fs::is_regular_file(candidate/"transition-preview.png")) {
        const bool followup=repair_selected_boundaries || private_proposal;
        const auto audit=verify_published_seam_colour(logs,"multiband-selected-proof",rig,images,base,
            candidate/"transition-preview.png",previous,work,geometry_published,true,followup,private_proposal);
        const bool improved=audit.conflicts_after<audit.conflicts_before ||
            (!audit.conflicts_after && audit.seam_energy_before-audit.seam_energy_after>audit.internal_energy_increase);
        const bool complete_evidence=partial_blend || audit.unmeasured_cross_edges.empty();
        const bool eligible=audit.safe && improved && complete_evidence;
        const auto reason=!audit.safe ? "selected_detail_guard_failed" :
            !complete_evidence ? "unmeasured_source_boundaries" :
            !improved ? "no_measured_gain" : "improved_without_new_detail_errors";
        std::ofstream decision(logs/"multiband-selection.json");
        decision<<"{\"decision\":\""<<(eligible ? "eligible_for_publication" : "retained_previous_view")
                <<"\",\"reason\":\""<<reason<<"\",\"comparison\":\""<<previous.filename().string()
                <<"\",\"conflicts_before\":"<<audit.conflicts_before<<",\"conflicts_after\":"<<audit.conflicts_after
                <<",\"worsened_internal_edges\":"<<audit.worsened_internal_edges.size()
                <<",\"restored_detail_pixels\":"<<audit.restored_detail_pixels;
        if (followup)
            decision<<",\"followup_seam_pixels\":"<<audit.followup_seam_pixels;
        decision<<"}\n";
        decision.close();
        require(bool(decision),"Could not record the multiband decision");
        if (!eligible)
            return false;
        if (private_proposal || audit.restored_detail_pixels || audit.followup_seam_pixels) {
            const auto report=candidate/"full-multiband.json";
            fs::copy_file(report,logs/"multiband-proposal.json");
            std::ofstream verified(report);
            verified<<std::setprecision(17)
                    <<"{\"accepted\":true,\"verification\":\"decoded_png\",\"measured_edges\":"<<audit.measured_cross_edges
                    <<",\"seam_energy_before\":"<<audit.seam_energy_before<<",\"seam_energy_after\":"<<audit.seam_energy_after
                    <<",\"conflicts_before\":"<<audit.conflicts_before<<",\"conflicts_after\":"<<audit.conflicts_after
                    <<",\"new_conflicts\":0,\"worsened_conflicts\":0,\"changed_pixels\":"<<audit.changed_pixels
                    <<",\"restored_detail_pixels\":"<<audit.restored_detail_pixels;
            if (followup)
                verified<<",\"followup_seam_pixels\":"<<audit.followup_seam_pixels;
            verified<<",\"coverage_unchanged\":true}\n";
            verified.close();
            require(bool(verified),"Could not record the audited multiband raster");
        }
    }
    const auto published=publish_observed_colour_view(candidate,publish,coverage,"full-multiband.json",partial_blend);
    if (const auto audit=candidate/"verified-boundary-seams.json";fs::is_regular_file(audit)) {
        fs::copy_file(audit,logs/audit.filename());
        if (published)
            fs::copy_file(audit,publish/audit.filename());
    }
    return published;
}

struct RegisteredObservedTransition {
    fs::path raster;
    const panorama::fisheye_cli::DisplayTransitionAudit &audit;
};

bool merge_registered_observed_transition(panorama::fisheye_cli::RegisteredNadirView &floor,
        const PanoramaRaster &recorded,const PanoramaRaster &verified,const Coverage &coverage,
        const panorama::fisheye_cli::DisplayTransitionAudit &audit,const fs::path &publish) {
    const auto width=coverage.width,area=width*coverage.height;
    std::vector<std::size_t> edits;
    std::size_t blocked=0,changed_base=0;
    const auto unchanged=[&](std::size_t p) {
        const auto original=recorded.at(p);
        return floor.coverage[p]==original[3] &&
            std::equal(original,original+3,floor.rgb.pixels.begin()+3*p);
    };
    for (std::size_t p=0;p<area;++p) {
        const auto a=recorded.at(p),b=verified.at(p);
        require(a[3]==b[3],"The verified observed transition changed original opacity");
        changed_base += !floor.floor[p] && !unchanged(p);
        if (std::equal(a,a+3,b))
            continue;
        const auto x=p%width,row=p-x;
        const bool touches_donor=floor.floor[p] || floor.floor[row+(x+width-1)%width] ||
            floor.floor[row+(x+1)%width] || (p>=width && floor.floor[p-width]) ||
            (p+width<area && floor.floor[p+width]);
        if (touches_donor || a[3]!=255)
            ++blocked;
        edits.push_back(p);
    }
    require(edits.size()==audit.changed_pixels,"Verified observed transition has different pixel changes");
    const auto retired=std::ranges::count_if(audit.residuals,[&](const auto &edge) {
        require(edge.from<area && edge.to<area,"Observed seam witness lies outside its raster");
        return floor.floor[edge.from] || floor.floor[edge.to];
    });
    const bool accepted=!blocked && !changed_base && !retired && !edits.empty();
    if (accepted)
        for (const auto p:edits)
            std::copy_n(verified.at(p),3,floor.rgb.pixels.begin()+3*p);
    std::ofstream proof(publish/"registered-observed-transition.json");
    proof<<"{\"image\":\"floor-transition-preview.png\",\"decision\":\""
         <<(accepted ? "kept_verified_observed_transition" : "retained_registered_base")
         <<"\",\"proposed_centres\":"<<edits.size()<<",\"blocked_centres\":"<<blocked
         <<",\"changed_base_centres\":"<<changed_base<<",\"donor_residuals\":"<<retired
         <<",\"applied_centres\":"<<(accepted ? edits.size() : 0)
         <<",\"donor_and_boundary_preserved\":true";
    if (accepted)
        proof<<",\"observed_conflicts\":"<<audit.conflicts_after<<",\"observed_unresolved_edges\":"<<audit.unresolved_after
             <<",\"source_audit\":\"display-transition-audit.json\",\"residuals\":\"display-transition-residuals.csv\"";
    if (accepted && audit.flat_edges_refined)
        proof<<",\"flat_edges_refined\":"<<audit.flat_edges_refined
             <<",\"flat_witnesses_rechecked\":"<<audit.flat_witnesses_rechecked;
    proof<<"}\n";
    proof.close();
    require(bool(proof),"Could not record registered observed transition proof");
    return accepted;
}

bool verify_registered_floor_boundary(const fs::path &publish,const Coverage &coverage,
        const PanoramaRaster &prior,const panorama::fisheye_cli::NadirRegistrationEvidence &registration) {
    const PanoramaRaster output(publish/"floor-transition-preview.png",coverage,4);
    const PanoramaRaster donor(publish/"floor-transition-preview-inferred.png",coverage,3);
    std::array<double,256> linear{};
    for (std::size_t i=0;i<linear.size();++i)linear[i]=panorama::srgb_to_linear(i/255.);
    constexpr auto limit=panorama::NativeBlendConfig{}.maximum_colour_difference;
    std::size_t edges=0,wrap=0,new_outliers=0,coverage_errors=0,changed_outside=0;
    double max_excess=0.;
    const auto check=[&](std::size_t a,std::size_t b,bool wraps) {
        if (bool(donor.at(a)[0])==bool(donor.at(b)[0]))
            return;
        ++edges;
        wrap+=wraps;
        bool new_outlier=false;
        for (std::size_t c=0;c<3;++c) {
            const auto before=std::abs(linear[prior.at(a)[c]]-linear[prior.at(b)[c]]);
            const auto after=std::abs(linear[output.at(a)[c]]-linear[output.at(b)[c]]);
            max_excess=std::max(max_excess,after-before);
            new_outlier|=before<=limit && after>limit;
        }
        new_outliers+=new_outlier;
    };
    for (std::size_t y=0;y<coverage.height;++y)
        for (std::size_t x=0;x<coverage.width;++x) {
            const auto p=y*coverage.width+x;
            coverage_errors+=prior.at(p)[3]!=255 || output.at(p)[3]!=255;
            changed_outside+=!donor.at(p)[0] && !std::equal(prior.at(p),prior.at(p)+4,output.at(p));
            check(p,y*coverage.width+(x+1)%coverage.width,x+1==coverage.width);
            if (y+1<coverage.height)
                check(p,p+coverage.width,false);
        }
    const bool supported=registration.validation && 5*registration.validated>=4*registration.validation;
    const bool verified=supported && edges && !coverage_errors && !changed_outside && !new_outliers && max_excess<=limit;
    std::ofstream audit(publish/"registered-floor-boundary.json");
    audit<<std::setprecision(17)<<std::boolalpha
         <<"{\"image\":\"floor-transition-preview.png\",\"verified\":"<<verified
         <<",\"held_out_windows\":"<<registration.validation<<",\"supported_windows\":"<<registration.validated
         <<",\"boundary_edges\":"<<edges<<",\"wrap_boundary_edges\":"<<wrap
         <<",\"new_colour_outliers\":"<<new_outliers<<",\"maximum_gradient_excess\":"<<max_excess
         <<",\"coverage_errors\":"<<coverage_errors<<",\"changes_outside_donor\":"<<changed_outside<<"}\n";
    audit.close();
    require(bool(audit),"Could not record the registered floor boundary");
    return verified;
}

void write_registered_floor_boundary(const fs::path &publish,const Coverage &coverage,
        const PanoramaRaster &recorded,const panorama::fisheye_cli::RegisteredNadirView &replacement,
        const panorama::fisheye_cli::NadirRegistrationEvidence &evidence,std::size_t original_frame,
        std::vector<panorama::fisheye_cli::RegisteredFloorGradientRange> *reference_ranges) {
    const auto w=coverage.width,h=coverage.height,area=w*h;
    const PanoramaRaster selected(publish/"floor-transition-preview.png",coverage,4);
    const PanoramaRaster mask(publish/"floor-transition-preview-inferred.png",coverage,3);
    const PanoramaRaster owners(publish/"source-map.png",coverage,3);
    std::array<double,256> linear{};
    for (std::size_t i=0;i<linear.size();++i)linear[i]=panorama::srgb_to_linear(i/255.);
    constexpr auto limit=panorama::NativeBlendConfig{}.maximum_colour_difference;
    std::size_t no_source=0,conflicts=0,wrap=0,outer=0,inner=0,closed_holes=0,outside_selection=0;
    std::size_t base_witnesses=0,donor_witnesses=0;
    double max_error=0.;
    RgbImage review{w,h,std::vector<std::uint8_t>(3*area)};
    for (std::size_t p=0;p<area;++p) {
        const auto *rgb=replacement.rgb.pixels.data()+3*p;
        require(std::equal(rgb,rgb+3,selected.at(p)) && selected.at(p)[3]==replacement.coverage[p] &&
                    std::all_of(mask.at(p),mask.at(p)+3,[&](auto value){return value==replacement.floor[p];}),
                "Registered floor proof does not match the encoded export");
        if (recorded.at(p)[3]!=255 && selected.at(p)[3]==255) {
            ++closed_holes;
            outside_selection+=replacement.floor[p]!=255;
        }
    }
    std::ofstream rows(publish/"registered-floor-edges.csv");
    rows<<"from,to,kind,wrap,base_witness,donor_witness,linear_rgb_excess,status\n"<<std::setprecision(17);
    for (const auto &edge:*evidence.final_boundary) {
        const auto p=edge.from,q=edge.to;
        const bool is_outer=bool(replacement.floor[p])!=bool(replacement.floor[q]);
        const bool is_wrap=p%w==w-1 && q==p-p%w;
        wrap+=is_wrap;
        outer+=is_outer;
        inner+=!is_outer;
        const auto *owner=owners.at(p);
        const bool base=recorded.at(p)[3]==255 && recorded.at(q)[3]==255 &&
            std::any_of(owner,owner+3,[](auto channel){return channel!=0;}) &&
            std::equal(owner,owner+3,owners.at(q));
        const bool donor=edge.donor_gradient.has_value();
        base_witnesses+=base;
        donor_witnesses+=donor;
        const bool measured=(base || donor) && selected.at(p)[3]==255 && selected.at(q)[3]==255;
        panorama::fisheye_cli::RegisteredFloorGradientRange range{p,q,{},{}};
        double excess=0.;
        if (measured)
            for (std::size_t c=0;c<3;++c) {
                const auto captured=base ? linear[recorded.at(p)[c]]-linear[recorded.at(q)[c]]
                                         : (*edge.donor_gradient)[c];
                const auto registered=donor ? (*edge.donor_gradient)[c] : captured;
                const auto actual=linear[selected.at(p)[c]]-linear[selected.at(q)[c]];
                range.minimum[c]=std::min(captured,registered);
                range.maximum[c]=std::max(captured,registered);
                excess=std::max({excess,range.minimum[c]-actual,actual-range.maximum[c]});
            }
        if (measured && reference_ranges)
            reference_ranges->push_back(range);
        const auto status=!measured ? "unmeasured" : excess>limit ? "colour_conflict" : "within_limit";
        if (!measured || excess>limit) {
            const auto channel=measured ? 1 : 0;
            review.pixels[3*p+channel]=review.pixels[3*q+channel]=255;
        }
        no_source+=!measured;
        conflicts+=measured && excess>limit;
        max_error=std::max(max_error,excess);
        rows<<p<<','<<q<<','<<(is_outer?"outer":"full_contribution")<<','<<is_wrap<<','<<base<<','<<donor<<','
            <<(measured?excess:-1.)<<','<<status<<'\n';
    }
    rows.close();
    require(bool(rows),"Could not write registered floor boundary edges");
    panorama::write_rgb_png(publish/"registered-floor-witness-mask.png",review);
    std::ofstream proof(publish/"registered-floor-final-boundary.json");
    proof<<std::setprecision(17)
         <<"{\"image\":\"floor-transition-preview.png\",\"donor_original_frame\":"<<original_frame
         <<",\"closed_holes\":"<<closed_holes<<",\"holes_without_donor\":"<<outside_selection
         <<",\"registration_holdout\":"<<evidence.validation<<",\"registration_supported\":"<<evidence.validated
         <<",\"outer_edges\":"<<outer<<",\"full_contribution_edges\":"<<inner<<",\"wrap_edges\":"<<wrap
         <<",\"base_witnesses\":"<<base_witnesses<<",\"donor_witnesses\":"<<donor_witnesses
         <<",\"unmeasured_edges\":"<<no_source<<",\"colour_conflicts\":"<<conflicts
         <<",\"maximum_linear_rgb_excess\":"<<max_error
         <<",\"edges\":\"registered-floor-edges.csv\",\"mask\":\"registered-floor-witness-mask.png\"}\n";
    proof.close();
    require(bool(proof),"Could not write registered floor export proof");
}

using FloorContourResiduals=std::optional<std::vector<std::array<std::size_t,2>>>;

bool try_registered_floor_view(const fs::path &publish,const Coverage &coverage,
        const FloorSelection &floor,bool has_transition,const fs::path &logs,bool allow_gap,
        const panorama::fisheye_cli::FloorContourSources &contour_sources,bool guard_floor_tone,
        bool native_floor_samples,bool cut_floor_grid,const std::optional<RegisteredObservedTransition> &verified_observed,
        bool &retained_observed,bool *verified_full_boundary=nullptr,FloorContourResiduals *contour_review=nullptr,
        std::vector<panorama::fisheye_cli::RegisteredFloorGradientRange> *reference_ranges=nullptr) {
    const bool partial=coverage.full<coverage.width*coverage.height;
    if ((!floor.down && !floor.ring_orientation) || !floor.preview_guide ||
        (partial ? !allow_gap : !floor.preview_guide->requires_registration))
        return false;
    const auto area=coverage.width*coverage.height;
    const PanoramaRaster recorded(publish/"panorama.png",coverage,4);
    const auto transition=publish/"transition-preview.png";
    const auto contours=publish/"floor-contour-base.png";
    const bool use_contours=partial && fs::is_regular_file(contours);
    const auto prior_path=use_contours ? contours : has_transition && (!partial || fs::is_regular_file(transition))
        ? transition : publish/"panorama.png";
    const PanoramaRaster prior(prior_path,coverage,4);
    const std::span raw(recorded.at(0),4*area),before(prior.at(0),4*area);
    const auto orientation=floor.ring_orientation
        ? panorama::fisheye_cli::verify_horizon(before,coverage.width,coverage.height,
                                              floor.ring_orientation->down,true)
        : std::nullopt;
    const auto down=orientation ? std::optional(panorama::fisheye_cli::horizon_down(*orientation)) : floor.down;
    if (!down)
        return false;
    const bool certify_contour=contour_review && use_contours && guard_floor_tone && has_transition &&
        contour_sources.verified_multiband_base && fs::is_regular_file(transition);
    panorama::fisheye_cli::FloorContourProjection projection;
    const auto aligned=use_contours ? panorama::fisheye_cli::align_floor_source_pair(
        raw,before,contour_sources,*down,coverage.width,coverage.height,orientation.has_value(),
        certify_contour?&projection:nullptr) : std::nullopt;
    const auto display=aligned ? std::span<const std::uint8_t>(aligned->rgba) : before;
    panorama::fisheye_cli::NadirRegistrationEvidence evidence;
    if (verified_full_boundary) evidence.final_boundary.emplace();
    const bool check_contour=certify_contour && aligned && aligned->held_out &&
                             5*aligned->heldout_supported>=4*aligned->held_out;
    auto replacement=panorama::fisheye_cli::register_nadir_view(
        raw,display,
        *floor.preview_guide,*down,partial,&evidence,orientation.has_value(),guard_floor_tone,
        native_floor_samples||check_contour,cut_floor_grid||check_contour);
    if (partial) {
        RgbImage donor{coverage.width,coverage.height,std::vector<std::uint8_t>(3*area)};
        std::vector<double> donor_coverage(area);
        const auto &guide=floor.preview_guide->rgba;
        for (std::size_t p=0;p<area;++p) {
            std::copy_n(guide.data()+4*p,3,donor.pixels.data()+3*p);
            donor_coverage[p]=guide[4*p+3]/255.;
        }
        panorama::write_fractional_coverage_png(logs/"registered-gap-guide.png",donor,donor_coverage);
        std::ofstream attempt(logs/"registered-gap.json");
        attempt<<std::setprecision(17);
        attempt<<"{\"decision\":\""<<evidence.decision<<"\",\"donor_frame\":"<<floor.preview_guide->original_frame
               <<",\"training\":"<<evidence.training<<",\"validation\":"<<evidence.validation
               <<",\"training_inliers\":"<<evidence.training_inliers<<",\"validated\":"<<evidence.validated
               <<",\"down\":["<<down->x<<','<<down->y<<','<<down->z<<']'
               <<",\"source_cut\":{\"attempted\":"<<std::boolalpha<<evidence.cut_attempted
               <<",\"applied\":"<<evidence.cut_applied<<",\"initial_conflicts\":"<<evidence.cut_initial_conflicts
               <<",\"repaired_labels\":"<<evidence.cut_repaired_labels<<"},\"boundary_luminance\":{\"applied\":"
               <<evidence.luminance_applied<<",\"holdout_samples\":"<<evidence.luminance_samples
               <<",\"error_before\":"<<evidence.luminance_before<<",\"error_after\":"<<evidence.luminance_after
               <<",\"outliers_before\":"<<evidence.luminance_bad_before<<",\"outliers_after\":"<<evidence.luminance_bad_after
               <<",\"export_edges\":"<<evidence.luminance_export_edges
               <<",\"export_error_before\":"<<evidence.luminance_export_before
               <<",\"export_error_after\":"<<evidence.luminance_export_after
               <<",\"export_new_outliers\":"<<evidence.luminance_export_new_outliers;
        if (evidence.luminance_guarded_pixels)
            attempt<<",\"guarded_pixels\":"<<*evidence.luminance_guarded_pixels;
        attempt<<"}}\n";
    }
    if (!replacement)
        return false;
    retained_observed=verified_observed && partial && !use_contours && prior_path==publish/"panorama.png" &&
        merge_registered_observed_transition(*replacement,recorded,PanoramaRaster(verified_observed->raster,coverage,4),
                                             coverage,verified_observed->audit,publish);
    if(check_contour && evidence.grid_cut && evidence.validation && 5*evidence.validated>=4*evidence.validation &&
       evidence.luminance_export_edges && !evidence.luminance_export_new_outliers) {
        const PanoramaRaster multiband(transition,coverage,4);
        const auto checked=panorama::fisheye_cli::verify_registered_contour(*replacement,
            std::span(multiband.at(0),4*area),contour_sources,projection);
        std::ofstream contour_proof(publish/"registered-contour-audit.json");
        contour_proof<<"{\"image\":\"floor-transition-preview.png\",\"decision\":\""<<checked.decision
                     <<"\",\"observed_edges\":"<<checked.observed_edges<<",\"unmeasured\":"<<checked.unmeasured
                     <<",\"before_conflicts\":"<<checked.conflicts_before<<",\"after_conflicts\":"<<checked.conflicts_after
                     <<",\"coloured_centres\":"<<checked.corrected_pixels<<",\"detail_edges\":"<<checked.detail_edges
                     <<",\"donor_edges_for_review\":"<<evidence.grid_cut->residuals.size()<<"}\n";
        contour_proof.close();
        require(bool(contour_proof),"Could not save registered contour proof");
        if(checked.verified())
            *contour_review=evidence.grid_cut->residuals;
    }
    const bool certified=contour_review && contour_review->has_value();
    RgbImage inferred{coverage.width,coverage.height,std::vector<std::uint8_t>(3*area)};
    auto tone=inferred;
    std::vector<double> alpha(area,1.);
    for (std::size_t p=0;p<area;++p) {
        const auto value=replacement->floor[p];
        require(prior.at(p)[3]==recorded.at(p)[3] &&
                    replacement->coverage[p]>=recorded.at(p)[3] &&
                    (replacement->coverage[p]==recorded.at(p)[3] || (partial && value==255)),
                "The nadir view changed coverage without a verified donor");
        alpha[p]=replacement->coverage[p]/255.;
        std::fill_n(inferred.pixels.begin()+3*p,3,value);
        const auto rgb=replacement->rgb.pixels.begin()+3*p;
        const bool adjusted=!value && !std::equal(rgb,rgb+3,recorded.at(p));
        std::fill_n(tone.pixels.begin()+3*p,3,255*adjusted);
    }
    panorama::write_fractional_coverage_png(publish/"floor-transition-preview.png",replacement->rgb,alpha);
    panorama::write_rgb_png(publish/"floor-transition-preview-inferred.png",inferred);
    panorama::write_rgb_png(publish/"observed-transition-mask.png",tone);
    if (evidence.final_boundary)
        write_registered_floor_boundary(publish,coverage,recorded,*replacement,evidence,floor.preview_guide->original_frame,
                                        reference_ranges);
    if (verified_full_boundary && !partial)
        *verified_full_boundary=verify_registered_floor_boundary(publish,coverage,prior,evidence);
    if (retained_observed || certified) {
        const PanoramaRaster encoded(publish/"floor-transition-preview.png",coverage,4);
        for (std::size_t p=0;p<area;++p) {
            const auto rgb=replacement->rgb.pixels.begin()+3*p;
            require(std::equal(rgb,rgb+3,encoded.at(p)) && encoded.at(p)[3]==replacement->coverage[p],
                    "Encoded registered panorama differs from the verified observed transition");
        }
    }
    if(certified) {
        auto known=panorama::read_rgb8(publish/"source-map.png");
        for(std::size_t p=0;p<area;++p)
            if(replacement->floor[p] || recorded.at(p)[3]!=255 ||
               contour_sources.selected_owner[p]!=contour_sources.original_owner[p] ||
               !std::equal(recorded.at(p),recorded.at(p)+3,replacement->rgb.pixels.data()+3*p))
                std::fill_n(known.pixels.data()+3*p,3,0);
        panorama::write_rgb_png(publish/"registered-observed-source-map.png",known);
    }
    if (evidence.grid_cut) {
        const auto &audit=*evidence.grid_cut;
        std::ofstream log(logs/"floor-grid-cut.json");
        log<<std::setprecision(17)<<"{\"decision\":\""
           <<(audit.changed_owners?"applied":"retained_source_selection")
           <<"\",\"changed_owners\":"<<audit.changed_owners
           <<",\"conflicts_before\":"<<audit.conflicts_before<<",\"conflicts_after\":"<<audit.conflicts_after;
        if (audit.changed_owners) {
            const PanoramaRaster encoded(publish/"floor-transition-preview.png",coverage,4);
            const PanoramaRaster chosen(publish/"floor-transition-preview-inferred.png",coverage,3);
            for (std::size_t p=0;p<area;++p) {
                const auto expected=replacement->rgb.pixels.begin()+3*p;
                require(std::equal(expected,expected+3,encoded.at(p)) &&
                         encoded.at(p)[3]==replacement->coverage[p] &&
                         std::all_of(chosen.at(p),chosen.at(p)+3,[&](auto value){return value==replacement->floor[p];}),
                         "Encoded floor grid cut differs from its verified source choice");
            }
            log<<",\"boundary_error_before\":"<<audit.boundary_error_before
               <<",\"boundary_error_after\":"<<audit.boundary_error_after;
        }
        log<<"}\n";
        log.close();
        require(bool(log),"Could not record the selected floor grid cut");
        fs::copy_file(logs/"floor-grid-cut.json",publish/"floor-grid-cut.json");
        if (!audit.residuals.empty()) {
            std::ofstream remaining(publish/"floor-grid-cut-residuals.csv");
            remaining<<"x,y,other_x,other_y\n";
            for (const auto &[a,b]:audit.residuals)
                remaining<<a%coverage.width<<','<<a/coverage.width<<','
                         <<b%coverage.width<<','<<b/coverage.width<<'\n';
            remaining.close();
            require(bool(remaining),"Could not record the remaining floor grid conflicts");
        }
    }
    std::ofstream report(publish/"nadir-registration.json");
    report<<"{\"source_frame\":"<<floor.preview_guide->original_frame
          <<",\"training_matches\":"<<replacement->training<<",\"held_out_matches\":"<<replacement->validation
          <<",\"median_before\":"<<replacement->median_before<<",\"median_after\":"<<replacement->median_after
          <<",\"fully_replaced_pixels\":"<<replacement->fully_replaced;
    if (partial)
        report<<",\"holes_filled_from_original\":"<<replacement->holes_filled;
    if (use_contours)
        report<<",\"source_contour_report\":\"floor-contour.json\"";
    if (aligned)
        report<<",\"adjacent_source_alignment\":{\"pixels\":"<<aligned->pixels<<",\"heldout\":"<<aligned->held_out
              <<",\"heldout_supported\":"<<aligned->heldout_supported<<",\"median_before\":"<<aligned->median_before
              <<",\"median_after\":"<<aligned->median_after<<",\"taper\":"<<aligned->taper<<'}';
    if (evidence.luminance_guarded_pixels && evidence.luminance_applied)
        report<<",\"guarded_floor_tone_pixels\":"<<*evidence.luminance_guarded_pixels;
    if (evidence.native_sample_pixels)
        report<<",\"native_floor_sample_pixels\":"<<*evidence.native_sample_pixels;
    if (evidence.grid_cut)
        report<<",\"floor_grid_cut_report\":\"floor-grid-cut.json\"";
    report<<",\"provenance\":\"registered_original_floor\"}\n";
    report.close();
    require(bool(report),"Could not write the registered floor evidence");
    panorama::write_spherical_view_manifest(publish,"floor-transition-preview");
    return true;
}

void write_json_text(std::ostream &out,std::string_view text) {
    out<<'"';
    for (const unsigned char c:text) {
        if (c=='"' || c=='\\')
            out<<'\\'<<char(c);
        else if (c<32)
            out<<"\\u00"<<"0123456789abcdef"[c>>4]<<"0123456789abcdef"[c&15];
        else
            out<<char(c);
    }
    out<<'"';
}

void keep_geometry_evidence(const fs::path &from,const fs::path &logs,std::string_view prefix={}) {
    constexpr std::array sources{
        std::pair{"input-quality.csv","input-quality.csv"},
        std::pair{"pairs.csv","rotation-pairs.csv"},
        std::pair{"rotation-support.csv","rotation-support.csv"},
        std::pair{"poses.csv","rotation-poses.csv"},
        std::pair{"metrics.json","rotation-metrics.json"},
        std::pair{"aperture/circles.csv","apertures.csv"},
        std::pair{"aperture/relative-rim-profile.csv","relative-apertures.csv"},
        std::pair{"aperture/symmetric-relative-rim.csv","symmetric-relative-apertures.csv"},
        std::pair{"aperture/sensor-border-rim.csv","sensor-border-apertures.csv"},
        std::pair{"aperture/rectangular-insets.csv","rectangular-insets.csv"},
        std::pair{"aperture/rectangular-regions.csv","rectangular-regions.csv"},
        std::pair{"aperture/bracket-apertures.txt","bracket-apertures.txt"},
        std::pair{"aperture/device-apertures.csv","device-apertures.csv"},
        std::pair{"aperture/device-aperture-reference.txt","device-aperture-reference.txt"},
        std::pair{"capture-selection.csv","capture-selection.csv"},
        std::pair{"capture-poses.csv","capture-poses.csv"},
        std::pair{"capture-apertures.csv","capture-apertures.csv"},
        std::pair{"capture-working-set.json","capture-working-set.json"},
        std::pair{"aperture/metrics.json","optical-coverage.json"},
        std::pair{"aperture/aperture-coverage.png","optical-coverage.png"}
    };
    for (const auto &[source,name]:sources)
        if (fs::is_regular_file(from/source))
            fs::copy_file(from/source,logs/(std::string(prefix)+name));
}

void publish_rectangular_insets(const fs::path &aperture,const fs::path &publish,
                                std::span<const std::size_t> reference_slots) {
    const auto ledger=aperture/"rectangular-insets.csv";
    if (!fs::is_regular_file(ledger))
        return;
    std::ifstream input(ledger);
    std::string line;
    require(bool(std::getline(input,line)) && line=="frame,inset_pixels","Invalid original inset ledger");
    std::ofstream output(publish/"rectangular-insets.csv");
    output<<line<<'\n';
    while (std::getline(input,line)) {
        std::ranges::replace(line,',',' ');
        std::istringstream row(line);
        std::size_t reference=0,inset=0;
        require(bool(row>>reference>>inset) && reference<reference_slots.size() && inset>0,
                "Inset aperture does not identify a rendered source");
        output<<reference_slots[reference]<<','<<inset<<'\n';
    }
    output.close();
    require(input.eof() && bool(output),"Could not publish the original inset evidence");
}

void publish_bracket_apertures(const fs::path &aperture,const fs::path &publish,
                               std::span<const std::size_t> reference_slots) {
    const auto ledger=aperture/"bracket-apertures.txt";
    if (!fs::is_regular_file(ledger))
        return;
    const auto witnesses=panorama::read_bracket_apertures(ledger,reference_slots.size());
    std::ofstream output(publish/"bracket-apertures.txt");
    for (std::size_t frame=0;frame<witnesses.size();++frame)
        if (witnesses[frame])
            panorama::write_bracket_aperture(output,reference_slots[frame],*witnesses[frame]);
    output.close();
    require(bool(output),"Could not publish the original bracket aperture evidence");
}

void write_angular_coverage(std::ostream &out,const RgbImage &alpha,const RgbImage *estimated,
                            bool one_lens_side=false) {
    const auto w=alpha.width,h=alpha.height;
    const auto d_yaw=360./w,d_pitch=180./h;
    const auto d_theta=std::numbers::pi/double(h),d_phi=2.*std::numbers::pi/double(w);
    auto latitude_edge=1.;
    double opaque_solid_angle=0.,observed_solid_angle=0.;
    std::vector<std::uint8_t> observed_equator(w,1);
    auto first_observed_row=h,last_observed_row=h;
    std::size_t north_row=0,south_row=0;
    for(std::size_t y=0;y<h;++y) {
        const auto next_edge=std::cos(d_theta*double(y+1));
        const auto pixel_solid_angle=d_phi*(latitude_edge-next_edge);
        latitude_edge=next_edge;
        std::size_t opaque=0,observed=0;
        for(std::size_t x=0;x<w;++x) {
            const auto p=3*(y*w+x);
            const bool full=alpha.pixels[p]==255;
            const bool seen=full && (!estimated || !estimated->pixels[p]);
            opaque+=full;
            observed+=seen;
            if(y==h/2-1 || y==h/2)
                observed_equator[x]&=seen;
        }
        opaque_solid_angle+=opaque*pixel_solid_angle;
        observed_solid_angle+=observed*pixel_solid_angle;
        if(observed) {
            first_observed_row=std::min(first_observed_row,y);
            last_observed_row=y;
        }
        if(y==0)
            north_row=observed;
        if(y+1==h)
            south_row=observed;
    }
    const auto precision=out.precision();
    out<<std::setprecision(17)
       <<",\"angular_coverage\":{\"coordinates\":\"encoded_equirectangular\""
       <<(one_lens_side ? ",\"scope\":\"projected_from_one_lens_side\"" : "")
       <<",\"opaque_solid_angle_sr\":"<<opaque_solid_angle
       <<",\"observed_opaque_solid_angle_sr\":"<<observed_solid_angle
       <<",\"observed_equator_yaw_deg\":"<<std::ranges::count(observed_equator,std::uint8_t(1))*d_yaw
       <<",\"north_outer_row_observed_columns\":"<<north_row
       <<",\"south_outer_row_observed_columns\":"<<south_row
       <<",\"observed_pitch_extent_deg\":";
    if(first_observed_row==h)
        out<<"null";
    else
        out<<'['<<90.-d_pitch*(last_observed_row+1)<<','<<90.-d_pitch*first_observed_row<<']';
    out<<",\"unobserved_equator_yaw_intervals_deg\":[";
    bool first=true;
    for(std::size_t x=0;x<w;) {
        if(observed_equator[x]) {
            ++x;
            continue;
        }
        const auto begin=x;
        while(x<w && !observed_equator[x])
            ++x;
        if(!first)
            out<<',';
        first=false;
        out<<'['<<-180.+d_yaw*begin<<','<<-180.+d_yaw*x<<']';
    }
    out<<"]}"<<std::setprecision(precision);
}

std::string selected_image_name(const fs::path &publish) {
    std::ifstream manifest(publish/"spherical-view.txt");
    std::string version,selection;
    require(bool(manifest>>version>>selection),"Missing selected spherical raster name");
    return selection+".png";
}

struct PublishedSeamProof {
    std::string image;
    panorama::fisheye_cli::ColourAudit audit;
};

void write_export_original_matches(std::ostream &report,const fs::path &publish,
        std::span<const panorama::fisheye_cli::OriginalPairAudit> pairs,
        std::span<const std::size_t> reference_slots) {
    std::ofstream ledger(publish/"original-match-review.csv");
    ledger<<"first_sensor,second_sensor,first_source,second_source,checked,passed,"
            "unmatched,outside_position_limit,outside_colour_limit\n";
    std::size_t checked=0,passed=0;
    for (const auto &pair:pairs) {
        require(pair.source<reference_slots.size() && pair.target<reference_slots.size(),
                "An original match audit refers to an unknown source");
        const auto total=pair.passed+pair.unmatched+pair.outside_position_limit+pair.outside_colour_limit;
        checked+=total;
        passed+=pair.passed;
        ledger<<pair.source<<','<<pair.target<<','<<reference_slots[pair.source]<<','<<reference_slots[pair.target]
              <<','<<total<<','<<pair.passed
              <<','<<pair.unmatched<<','<<pair.outside_position_limit<<','<<pair.outside_colour_limit<<'\n';
    }
    ledger.close();
    require(bool(ledger),"Could not write the original match decisions");
    report<<",\"original_match_review\":{\"scope\":\"selected_rig_before_display_adjustments\","
            "\"checked\":"<<checked<<",\"passed\":"<<passed<<",\"pairs\":\"original-match-review.csv\","
            "\"source_legend\":\"sources.csv\",\"trial_coordinates\":\"../logs/selected-rig/original-rgb.csv\"}";
}

std::size_t write_unconfirmed_seam_coverage(std::ostream &report,const fs::path &publish,
        std::string_view image,const PanoramaRaster &view,const Coverage &coverage,std::size_t originals,
        std::span<const std::size_t> slots,std::span<const panorama::fisheye_cli::OriginalPairAudit> audits) {
    // Good colour agreement can coexist with displaced object boundaries.
    // Only flag pairs without original match support. A supported pair is
    // not a guarantee about every individual point on its seam.
    const auto key=[](const std::uint8_t *rgb) {
        return (unsigned(rgb[0])<<16) | (unsigned(rgb[1])<<8) | unsigned(rgb[2]);
    };
    std::map<unsigned,std::size_t> codes;
    for (std::size_t i=0;i<originals;++i) {
        const auto colour=source_colour(i+1);
        require(codes.emplace(key(colour.data()),i).second,"Geometry review requires unique source colours");
    }
    const auto size=coverage.width*coverage.height,w=coverage.width;
    const auto map=publish/"selected-source-map.png";
    const PanoramaRaster source(fs::is_regular_file(map) ? map : publish/"source-map.png",coverage,3);
    std::vector<std::size_t> owners(size,originals);
    for (std::size_t p=0;p<size;++p) {
        if (view.at(p)[3]!=255)
            continue;
        const auto owner=codes.find(key(source.at(p)));
        require(owner!=codes.end(),"An opaque geometry review point has no original");
        owners[p]=owner->second;
    }
    const auto pair_key=[](std::size_t a,std::size_t b){return std::pair{std::min(a,b),std::max(a,b)};};
    struct PairCoverage {std::size_t checked=0,passed=0,unconfirmed_edges=0;};
    std::map<std::pair<std::size_t,std::size_t>,PairCoverage> by_pair;
    for (const auto &audit:audits) {
        require(audit.source<slots.size() && audit.target<slots.size(),"Invalid source in geometry review");
        auto &counts=by_pair[pair_key(slots[audit.source],slots[audit.target])];
        counts.checked+=audit.passed+audit.unmatched+audit.outside_position_limit+audit.outside_colour_limit;
        counts.passed+=audit.passed;
    }
    RgbImage mask{w,coverage.height,std::vector<std::uint8_t>(3*size)};
    std::size_t total=0;
    std::ofstream edges(publish/"geometry-review.csv");
    edges<<"from,to,source_before,source_after,original_windows_checked\n";
    const auto check=[&](std::size_t p,std::size_t q) {
        const auto a=owners[p],b=owners[q];
        if (a==b || a==originals || b==originals)
            return;
        auto &counts=by_pair[pair_key(a,b)];
        if (counts.passed)
            return;
        ++counts.unconfirmed_edges;
        ++total;
        edges<<p<<','<<q<<','<<a<<','<<b<<','<<counts.checked<<'\n';
        std::fill_n(mask.pixels.begin()+3*p,3,255);
        std::fill_n(mask.pixels.begin()+3*q,3,255);
    };
    for (std::size_t p=0;p<size;++p) {
        check(p,p-p%w+(p%w+1)%w);
        if (p+w<size)
            check(p,p+w);
    }
    edges.close();
    require(bool(edges),"Could not write unconfirmed geometry boundaries");
    panorama::write_rgb_png(publish/"geometry-review.png",mask);
    report<<",\"geometry_seam_review\":{\"image\":";
    write_json_text(report,image);
    report<<",\"scope\":\"opaque_source_transitions_without_passing_original_windows\",\"unconfirmed_edges\":"<<total
          <<",\"mask\":\"geometry-review.png\",\"edges\":\"geometry-review.csv\",\"source_legend\":\"sources.csv\"}";
    return total;
}

std::size_t write_duplicate_export_review(std::ostream &report,const fs::path &publish,
        std::string_view image,const PanoramaRaster &view,const Coverage &coverage,
        std::span<const fs::path> originals,std::span<const std::size_t> reference_slots,
        const fs::path &rig,const fs::path &certified_circles,const std::optional<RgbImage> &inferred,bool registered_floor) {
    using namespace panorama::fisheye_cli;
    const auto map_name=fs::is_regular_file(publish/"selected-source-map.png")
        ? "selected-source-map.png" : "source-map.png";
    const PanoramaRaster map(publish/map_name,coverage,3);
    const auto area=coverage.width*coverage.height;
    const auto colour_code=[](const auto &rgb) {
        return (unsigned(rgb[0])<<16) | (unsigned(rgb[1])<<8) | unsigned(rgb[2]);
    };
    std::map<unsigned,std::uint8_t> codes;
    for (std::size_t i=0;i<originals.size();++i)
        require(codes.emplace(colour_code(source_colour(i+1)),std::uint8_t(i+1)).second,
                "Duplicate audit requires unique source colours");

    const auto selected_cameras=read_duplicate_audit_cameras(rig,certified_circles);
    require(selected_cameras.size()==reference_slots.size(),"Duplicate audit rig does not match reference images");
    std::vector<std::optional<DuplicateAuditCamera>> cameras(originals.size());
    for (std::size_t i=0;i<reference_slots.size();++i)
        cameras.at(reference_slots[i])=selected_cameras[i];
    std::vector<std::uint8_t> owners(area);
    for (std::size_t p=0;p<area;++p)
        if (view.at(p)[3]==255) {
            const auto label=codes.find(colour_code(map.at(p)));
            if (label!=codes.end())
                owners[p]=label->second;
        }
    const auto exclude=[&](const auto &mask) {
        require(mask.width==coverage.width && mask.height==coverage.height,
                "Duplicate audit mask differs from the selected PNG");
        for (std::size_t p=0;p<area;++p)
            if (mask.pixels[3*p] || mask.pixels[3*p+1] || mask.pixels[3*p+2])
                owners[p]=0;
    };
    if (inferred)
        exclude(*inferred);
    if (fs::is_regular_file(publish/"floor-mask.png"))
        exclude(panorama::read_rgb8(publish/"floor-mask.png"));
    if (registered_floor && fs::is_regular_file(publish/"observed-transition-mask.png"))
        exclude(panorama::read_rgb8(publish/"observed-transition-mask.png"));

    const auto checked=audit_visible_duplicates(std::span(view.at(0),4*area),coverage.width,coverage.height,
                                                owners,originals,cameras,publish);
    report<<",\"duplicate_review\":{\"image\":";
    write_json_text(report,image);
    if (!certified_circles.empty())
        report<<",\"certified_apertures\":"<<std::ranges::count_if(cameras,[](const auto &camera) {
            return camera && camera->certified_circle;
        });
    report<<",\"scope\":\"opaque_source_transitions_on_encoded_export\",\"status\":\""
          <<checked.status()
          <<"\",\"charts\":"<<checked.charts<<",\"charts_with_sources\":"<<checked.charts_with_sources
          <<",\"tested_separated_pairs\":"<<checked.tested_pairs<<",\"duplicate_windows\":"<<checked.witnesses
          <<",\"mask\":\"duplicate-witness-mask.png\",\"windows\":\"duplicate-witnesses.csv\","
            "\"source_legend\":\"sources.csv\",\"source_map\":\""<<map_name<<"\"}";
    return checked.witnesses;
}

// In split-device intake every capture supplies its left and right sensor
// views consecutively. The selected component may retain only one side.
std::vector<std::size_t> located_original_views(
        const fs::path &poses,std::span<const std::size_t> reference_slots) {
    std::ifstream input(poses);
    std::string line;
    require(bool(std::getline(input,line)) && line=="sensor,r00,r01,r02,r10,r11,r12,r20,r21,r22",
            "Invalid selected camera pose ledger");
    std::vector<std::size_t> located;
    while (std::getline(input,line)) {
        const auto comma=line.find(',');
        require(comma!=std::string::npos,"Invalid selected camera pose row");
        std::size_t slot=0;
        const auto [end,status]=std::from_chars(line.data(),line.data()+comma,slot);
        require(status==std::errc{} && end==line.data()+comma && slot<reference_slots.size(),
                "Selected camera pose refers to an unknown original");
        located.push_back(reference_slots[slot]);
    }
    require(input.eof() && !input.bad(),"Could not read selected camera pose rows");
    std::ranges::sort(located);
    require(std::ranges::adjacent_find(located)==located.end(),"A camera pose was recorded twice");
    return located;
}

void write_coverage_diagnostic(std::ostream &report,const fs::path &publish,std::string_view image,
        const PanoramaRaster &view,const Coverage &coverage,const fs::path &projection,
        std::span<const std::size_t> reference_slots) {
    const auto raster=panorama::read_rgb8(projection);
    require(raster.width==coverage.width && raster.height==coverage.height,
            "Coverage projection differs from the selected panorama grid");
    const auto area=coverage.width*coverage.height;
    RgbImage reasons{coverage.width,coverage.height,std::vector<std::uint8_t>(3*area)};
    struct ReviewCount { std::size_t transparent=0,partial=0; };
    struct SourceCount { ReviewCount aperture_limited,after_aperture; };
    std::array<ReviewCount,3> totals{};
    std::vector<SourceCount> sources(reference_slots.size());
    const auto record=[](ReviewCount &count,std::uint8_t a) {
        if (a==0) ++count.transparent;
        else ++count.partial;
    };
    for (std::size_t p=0;p<area;++p) {
        const auto nominal=raster.pixels[3*p], measured=raster.pixels[3*p+1], cell=raster.pixels[3*p+2];
        require(nominal<=sources.size() && measured<=sources.size() &&
                (!measured || nominal) && (cell==0 || (cell==255 && measured)),
                "Coverage projection uses an invalid reference source");
        const auto a=view.at(p)[3];
        if (a==255)
            continue;
        // These labels describe the selected rig's evidence before floor/rim
        // rendering. An excluded or unlocalized original may still see a ray.
        const auto reason=measured ? 2 : nominal ? 1 : 0;
        reasons.pixels[3*p+reason]=255;
        record(totals[reason],a);
        if (measured)
            record(sources[measured-1].after_aperture,a);
        else if (nominal)
            record(sources[nominal-1].aperture_limited,a);
    }
    panorama::write_rgb_png(publish/"coverage-reasons.png",reasons);
    fs::copy_file(projection,publish/"coverage-projection.png");
    std::ofstream ledger(publish/"coverage-source-review.csv");
    ledger<<"projection_label,source,aperture_limited_transparent,aperture_limited_partial,"
            "after_aperture_transparent,after_aperture_partial\n";
    for (std::size_t i=0;i<sources.size();++i) {
        const auto &entry=sources[i];
        ledger<<i+1<<','<<reference_slots[i]<<','<<entry.aperture_limited.transparent<<','
              <<entry.aperture_limited.partial<<','<<entry.after_aperture.transparent<<','
              <<entry.after_aperture.partial<<'\n';
    }
    ledger.close();
    require(bool(ledger),"Could not write the coverage source ledger");

    constexpr std::array labels{"no_nominal_projection","nominal_only_before_rim","measured_but_not_fully_exported"};
    report<<",\"coverage_diagnostic\":{\"image\":";
    write_json_text(report,image);
    report<<",\"scope\":\"selected_reference_rig_before_floor_and_rim\","
            "\"mask\":\"coverage-reasons.png\",\"projection\":\"coverage-projection.png\","
            "\"projection_channels\":[\"nominal_owner\",\"aperture_owner\",\"full_cell_witness\"],"
            "\"projection_labels\":\"coverage-source-review.csv\",\"source_legend\":\"sources.csv\","
            "\"mask_channels\":[";
    for (std::size_t i=0;i<labels.size();++i) {
        if (i) report<<',';
        write_json_text(report,labels[i]);
    }
    report<<"],\"counts\":{";
    for (std::size_t i=0;i<labels.size();++i) {
        if (i) report<<',';
        write_json_text(report,labels[i]);
        report<<":{\"transparent\":"<<totals[i].transparent<<",\"partial\":"<<totals[i].partial<<'}';
    }
    report<<"}}";
}

struct NativeSeamReview {
    std::string image;
    std::optional<panorama::fisheye_cli::FactorySeamGeometry> geometry;
    std::string_view reason;
    const char *source_map = "source-map.png";
    std::optional<panorama::fisheye_cli::SeamNeighbourhoodReview> neighbourhood;
    std::optional<panorama::fisheye_cli::PackedOrientationAudit> orientation;
    bool gap_ring=false;
    panorama::fisheye_cli::ObliqueSeamEvidence oblique;

    bool measured_displacement() const {
        return geometry && (geometry->displaced || oblique.displaced);
    }
    bool verified() const {
        return geometry && geometry->aligned && !geometry->displaced && !geometry->unmeasured &&
               (!neighbourhood || neighbourhood->supports_verification());
    }
};

NativeSeamReview review_selected_native_seams(const fs::path &publish,const fs::path &rig,
        const fs::path &circles,std::span<const fs::path> sources,const Coverage &coverage,
        bool original_provenance,bool check_neighbourhood,bool gap_ring=false) {
    NativeSeamReview review{selected_image_name(publish),{},"unsupported_selected_provenance","source-map.png",{},{},gap_ring,{}};
    if(check_neighbourhood)
        review.orientation=panorama::fisheye_cli::PackedOrientationAudit{{},"unsupported_selected_provenance"};
    const auto bound=panorama::read_spherical_view_manifest(publish);
    if (!original_provenance || !bound.inferred_mask.empty() || coverage.partial ||
        (!gap_ring && sources.size()!=2))
        return review;
    const auto cameras=panorama::fisheye_cli::read_duplicate_audit_cameras(rig,circles);
    require(cameras.size()==sources.size(),"Geometry review has a different source count");
    const auto witnesses=panorama::read_bracket_apertures(
        gap_ring ? circles.parent_path()/"bracket-apertures.txt" : fs::path{},sources.size());
    for (std::size_t i=0;i<cameras.size();++i)
        if (!cameras[i] || (!cameras[i]->certified_circle && !witnesses[i])) {
            review.reason="uncertified_sensor_aperture";
            if (review.orientation)
                review.orientation->status=review.reason;
            return review;
        }
    std::vector<RgbImage> images(sources.size());
    std::vector<panorama::FisheyeAcquiredAperture> apertures(sources.size());
    for (std::size_t i=0;i<images.size();++i) {
        const auto &camera=*cameras[i];
        auto &image=images[i];
        image=panorama::read_rgb8(sources[i],panorama::maximum_resampling_source_pixels);
        require(image.width==camera.width && image.height==camera.height &&
                panorama::rgb8_fingerprint(image,panorama::maximum_resampling_source_pixels)==camera.fingerprint,
                "Geometry review was given a different acquired image");
        if (const auto &witness=witnesses[i]) {
            const auto aperture=panorama::replay_bracket_aperture(sources[i],image,*witness);
            if (!aperture) {
                review.reason="bracket_aperture_replay_failed";
                return review;
            }
            apertures[i]=*aperture;
        } else {
            apertures[i]={image.width,image.height,camera.certified_circle};
        }
    }
    if (fs::is_regular_file(publish/"selected-source-map.png"))
        review.source_map="selected-source-map.png";
    auto owners=panorama::read_rgb8(publish/review.source_map);
    std::vector<std::array<std::uint8_t,3>> labels;
    for (std::size_t i=0;i<=sources.size();++i)
        labels.push_back(source_colour(i));
    for (std::size_t p=0;p<owners.pixels.size();p+=3) {
        const auto pixel=owners.pixels.begin()+p;
        const auto found=std::ranges::find_if(labels,[&](const auto &colour){
            return std::equal(colour.begin(),colour.end(),pixel);
        });
        require(found!=labels.end(),"Geometry review found an unknown source owner");
        pixel[1]=std::uint8_t(found-labels.begin());
    }
    const auto project=[&](std::size_t frame,capture_calibration::Ray ray)
            ->std::optional<cv::Point2d> {
        const auto pos=cameras.at(frame)->native_coordinate({ray[0],ray[1],ray[2]});
        if (!pos || !apertures.at(frame).contains_interpolation_taps(*pos))
            return {};
        return cv::Point2d(pos->x,pos->y);
    };
    std::vector<const RgbImage*> acquired;
    for (const auto &image:images)
        acquired.push_back(&image);
    if (gap_ring)
        review.geometry=panorama::fisheye_cli::review_mixed_seam_geometry(
            publish/review.image,owners,acquired,project,review.oblique);
    else
        review.geometry=panorama::fisheye_cli::review_mixed_seam_geometry(
            publish/review.image,owners,acquired,project);
    const auto &result=*review.geometry;
    review.reason=review.measured_displacement() ? "displaced_source_boundaries" :
        result.unmeasured ? "unmeasured_source_boundaries" :
        !result.aligned ? "no_shared_boundaries" : "source_boundaries_aligned";
    if(check_neighbourhood){
        review.neighbourhood=panorama::fisheye_cli::review_seam_neighbourhood(publish,bound.image,owners,acquired,project);
        review.orientation=panorama::fisheye_cli::review_packed_orientation(publish,bound.image,owners,acquired,project);
        const auto& n=*review.neighbourhood;
        if(!result.displaced){
            if(n.crossing_displaced)review.reason="displaced_neighbourhood_crosses_owners";
            else if(n.export_displaced)review.reason="displaced_export_landmarks";
            else if(!n.supports_verification())review.reason="unconfirmed_seam_neighbourhood";
        }
    }
    return review;
}

void write_native_seam_review(std::ostream &out,const NativeSeamReview &review) {
    out<<",\"geometry_review\":{\"image\":";
    write_json_text(out,review.image);
    out<<",\"status\":";
    const char *status=review.gap_ring ?
        (!review.geometry ? "not_measured" : review.measured_displacement() ? "review_required" : "no_measured_contradiction") :
        review.verified() ? "verified" : "review_required";
    write_json_text(out,status);
    out<<",\"reason\":";
    write_json_text(out,review.reason);
    if (review.geometry) {
        const auto &result=*review.geometry;
        out<<",\"method\":\"bidirectional_native_patch_correlation\","
             "\"scope\":\"source_ownership_boundaries\",\"owner_map\":";
        write_json_text(out,review.source_map);
        out<<",\"edges\":\"seam-geometry.csv\",\"mask\":\"seam-geometry.png\""
           <<",\"aligned\":"<<result.aligned<<",\"displaced\":"<<result.displaced
           <<",\"unmeasured\":"<<result.unmeasured<<",\"wrap_edges\":"<<result.wrap_edges;
        if (review.gap_ring)
            out<<",\"oblique_aligned\":"<<review.oblique.aligned<<",\"oblique_displaced\":"<<review.oblique.displaced
               <<",\"oblique_edges\":\"seam-geometry-additional.csv\"";
    }
    if (review.gap_ring)
        out<<",\"gate\":\"opt_in_gap_ring_measured_displacement\"";
    if(review.neighbourhood){
        const auto& n=*review.neighbourhood;
        out<<",\"neighbourhood\":{\"status\":\""<<(n.supports_verification()?"no_measured_contradiction":"review_required")<<"\","
              "\"method\":\"reciprocal_native_and_export_landmarks\","
              "\"scope\":\"six_padded_perspectives_around_owner_transitions\","
              "\"coordinates\":\"seam-neighbourhood.csv\",\"mask\":\"seam-neighbourhood.png\","
              "\"mask_codes\":{\"confirmed\":32,\"native_unmeasured\":48,\"export_unconfirmed\":96,"
              "\"single_owner_near_displacement\":160,\"crossing_or_export_displaced\":255},"
              "\"angular_error_units\":\"pixels_at_2048_circumference\",\"tolerance\":2,"
              "\"face_side\":512,\"template_side\":11,\"search_radius\":6,"
              "\"confirmed\":"<<n.confirmed<<",\"native_displaced\":"<<n.native_displaced
           <<",\"crossing_displaced\":"<<n.crossing_displaced<<",\"export_displaced\":"<<n.export_displaced
           <<",\"export_unconfirmed\":"<<n.export_unconfirmed<<",\"native_unmeasured\":"<<n.native_unmeasured
           <<",\"seam_faces\":"<<n.seam_faces<<",\"unmeasured_faces\":"<<n.unmeasured_faces<<'}';
    }
    out<<'}';
}

struct StitchPublication {
    std::string image;
    const char *status=nullptr;
    bool verified_before_wide_review=false;
    bool floor_seam_recovered=false;
#if defined(PANORAMA_HAVE_MIXED_CALIBRATION) && defined(PANORAMA_HAVE_SPHERE_GAP)
    panorama::fisheye_cli::MeasuredProjectionSources coverage_sources{};
#endif
};

StitchPublication write_export_report(
const fs::path &publish,const Coverage &coverage,const Verification &proof,
                                const FloorSelection &floor,bool registered_floor,bool measured_verified,
                                bool opencv_sift,bool rectilinear,bool search_relative_rim,bool used_device_aperture,
                                bool ring_horizon_requested,bool line_horizon_requested,std::size_t capture_count,bool dual_fisheye,
                                std::span<const fs::path> originals,std::span<const std::size_t> reference_slots,
                                bool bearing_profile_requested,bool bearing_profile_selected,
                                const fs::path &selected_poses,const fs::path *duplicate_rig,const fs::path &certified_circles,
                                DualOverlapMatcher dual_overlap,bool dual_optical_centres,bool separate_centres_selected,
                                const std::optional<PublishedSeamProof> &selected_proof,
                                const panorama::fisheye_cli::DisplayTransitionAudit *registered_observed_audit,
                                const fs::path &coverage_projection,const fs::path *source_line_rig,
                                std::optional<panorama::fisheye_cli::VerifiedHorizon> *selected_horizon,
                                const FloorContourResiduals *contour_review,const NativeSeamReview *dual_geometry,
                                bool audit_incomplete_ring_geometry) {
    const auto bound=panorama::read_spherical_view_manifest(publish);
    const auto image=selected_image_name(publish);
    require(!dual_geometry || dual_geometry->image==image,"Geometry review refers to a different selected PNG");
    const auto selection=fs::path(image).stem().string();
    require(!selected_proof || selected_proof->image==image,
            "Selected seam proof refers to a different exported raster");
    const PanoramaRaster view(publish/image,coverage,4);
    const auto area=coverage.width*coverage.height;
    RgbImage alpha{coverage.width,coverage.height,std::vector<std::uint8_t>(3*area)};
    auto review=alpha;
    const auto inferred=bound.inferred_mask.empty() ? std::optional<RgbImage>{}
        : std::optional(panorama::read_rgb8(publish/(selection+"-inferred.png")));
    require(!inferred || (inferred->width==coverage.width && inferred->height==coverage.height),
            "The selected inference mask differs from the export");
    std::size_t uncovered=0,partial=0,estimated=0,wrap_uncovered=0;
    for (std::size_t p=0;p<area;++p) {
        const auto a=view.at(p)[3];
        const bool approximated=inferred && inferred->pixels[3*p];
        uncovered+=a==0;
        partial+=a>0 && a<255;
        estimated+=approximated;
        std::fill_n(alpha.pixels.begin()+3*p,3,a);
        if (a<255)
            review.pixels[3*p]=255;
        if (approximated)
            review.pixels[3*p+2]=255;
    }
    for (std::size_t row=0;row<area;row+=coverage.width)
        wrap_uncovered+=view.at(row)[3]<255 || view.at(row+coverage.width-1)[3]<255;
    const auto *wide=selected_proof && selected_proof->audit.wide_seams
        ? &*selected_proof->audit.wide_seams : nullptr;
    if(wide) {
        std::ofstream windows(publish/"selected-wide-seams.csv");
        windows<<"from,to,window_radius,linear_luminance_excess_lower_bound\n"<<std::setprecision(17);
        for(const auto &window:wide->conflicts) {
            require(window.from<area && window.to<area,"Wide seam evidence escaped the selected PNG");
            windows<<window.from<<','<<window.to<<','<<window.radius<<','<<window.excess<<'\n';
            review.pixels[3*window.from+1]=review.pixels[3*window.to+1]=255;
        }
        windows.close();
        require(bool(windows),"Could not record wide seams for the selected PNG");
    }
    std::size_t selected_conflicts=0;
    if (selected_proof) {
        std::ofstream edges(publish/"selected-seam-review.csv");
        edges<<"from,to,reason,linear_excess\n"<<std::setprecision(17);
        const auto mark=[&](std::size_t p,std::size_t q,std::string_view reason,double excess) {
            require(p<area && q<area,"Selected seam witness escaped the export grid");
            review.pixels[3*p+1]=review.pixels[3*q+1]=255;
            edges<<p<<','<<q<<','<<reason<<','<<excess<<'\n';
        };
        for (const auto &edge:selected_proof->audit.residuals)
            if (!edge.subpixel_witness) {
                ++selected_conflicts;
                mark(edge.from,edge.to,"colour_conflict",edge.after);
            }
        for (const auto &[p,q]:selected_proof->audit.unmeasured_cross_edges)
            mark(p,q,"unmeasured_transition",-1);
        for (const auto &[p,q]:selected_proof->audit.worsened_internal_edges)
            mark(p,q,"worsened_internal_edge",-1);
        edges.close();
        require(bool(edges),"Could not bind seam evidence to the selected panorama");
    }
    else if (registered_observed_audit) {
        require(registered_floor && inferred && image=="floor-transition-preview.png",
                "Observed seam audit refers to a different registered export");
        for (const auto &edge:registered_observed_audit->residuals) {
            require(edge.from<area && edge.to<area && !inferred->pixels[3*edge.from] && !inferred->pixels[3*edge.to] &&
                    view.at(edge.from)[3]==255 && view.at(edge.to)[3]==255,
                    "Observed seam audit escaped the verified layer in the registered export");
            if (!edge.subpixel_witness)
                review.pixels[3*edge.from+1]=review.pixels[3*edge.to+1]=255;
        }
    }
    else if(contour_review && contour_review->has_value()) {
        for(const auto &[p,q]:**contour_review) {
            require(p<area && q<area,"Contour floor witness escaped its export");
            review.pixels[3*p+1]=review.pixels[3*q+1]=255;
        }
    }
    else if (proof.colour)
        for (const auto &edge:proof.colour->residuals)
            if (!edge.subpixel_witness && edge.from<area && edge.to<area) {
                // These are unresolved original-raster witnesses, not an assertion
                // of a defect in a separately adapted display layer.
                review.pixels[3*edge.from+1]=255;
                review.pixels[3*edge.to+1]=255;
            }
    for (const auto &edge:proof.floor_seam_conflicts) {
        require(edge.from<area && edge.to<area,"Floor seam crosses outside the export raster");
        review.pixels[3*edge.from+1]=255;
        review.pixels[3*edge.to+1]=255;
    }
    panorama::write_rgb_png(publish/"export-coverage.png",alpha);
    panorama::write_rgb_png(publish/"export-review.png",review);
    std::ofstream report(publish/"export-report.json");
    report<<"{\"image\":";
    write_json_text(report,image);
    if (opencv_sift)
        report<<",\"feature_provider\":\"opencv_sift\"";
    if (opencv_sift)
        write_export_original_matches(report,publish,proof.original_pairs,reference_slots);
    if (!coverage_projection.empty())
        write_coverage_diagnostic(report,publish,image,view,coverage,coverage_projection,reference_slots);
    if (bearing_profile_requested)
        report<<",\"bearing_profile_decision\":\"../logs/bearing-profile/selection.json\"";
    // Source transitions need their own evidence whether or not a vertical
    // axis could be verified for this partial ring.
    const bool three_lens_ring=originals.size()==3 && (floor.ring_orientation || audit_incomplete_ring_geometry);
    const auto unconfirmed_geometry=(bearing_profile_selected || three_lens_ring) &&
        !registered_floor && !floor.selected_frame && !inferred
        ? write_unconfirmed_seam_coverage(report,publish,image,view,coverage,originals.size(),reference_slots,proof.original_pairs)
        : 0;
    const auto duplicates=duplicate_rig ? write_duplicate_export_review(report,publish,image,view,coverage,
        originals,reference_slots,*duplicate_rig,certified_circles,inferred,registered_floor) : 0;
    if (dual_geometry)
        write_native_seam_review(report,*dual_geometry);
    if (dual_overlap!=DualOverlapMatcher::none)
        report<<",\"overlap_matcher\":\""<<overlap_matcher_name(dual_overlap)<<'"';
    if (dual_optical_centres)
        report<<",\"dual_optical_centres\":{\"selected\":"<<std::boolalpha<<separate_centres_selected
              <<",\"decision\":\"../logs/dual-optical-centres/selection.json\","
                "\"selected_model\":\"../logs/selected-rig/metrics.json\"}";
    if (rectilinear)
        report<<",\"lens_model\":\"rectilinear\"";
    if (search_relative_rim)
        report<<",\"relative_rim_search\":true";
    if (used_device_aperture)
        report<<",\"uses_device_aperture\":true";
    if (fs::is_regular_file(publish/"rectangular-insets.csv"))
        report<<",\"rectangular_insets\":\"rectangular-insets.csv\"";
    if (fs::is_regular_file(publish/"rectangular-regions.csv"))
        report<<",\"rectangular_regions\":\"rectangular-regions.csv\"";
    if (fs::is_regular_file(publish/"bracket-apertures.txt"))
        report<<",\"bracket_apertures\":\"bracket-apertures.txt\"";
    const bool selected_exposures=fs::is_regular_file(publish/"exposure-selection.csv");
    if (selected_exposures)
        report<<",\"exposure_selection\":\"exposure-selection.csv\"";
    if (selected_exposures || capture_count>panorama::default_fisheye_source_limit)
        report<<",\"capture_input_frames\":"<<capture_count<<",\"render_input_frames\":"<<originals.size();
    report<<",\"width\":"<<coverage.width<<",\"height\":"<<coverage.height
          <<",\"coverage_mask\":\"export-coverage.png\",\"review_mask\":\"export-review.png\""
            ",\"basis_status\":\"status.json\",\"inferred_mask\":";
    if (inferred)
        write_json_text(report,selection+"-inferred.png");
    else
        report<<"null";
    const auto raw=std::span(view.at(0),4*area);
    const bool partial_ring=floor.ring_orientation && panorama::is_incomplete_pro2_lens_ring(originals);
    const auto ring_horizon=floor.ring_orientation
        ? partial_ring
            ? panorama::fisheye_cli::verify_partial_ring_line_horizon(raw,coverage.width,coverage.height,floor.ring_orientation->down)
            : panorama::fisheye_cli::verify_horizon(raw,coverage.width,coverage.height,floor.ring_orientation->down,true)
        : std::nullopt;
    auto horizon=ring_horizon ? ring_horizon : floor.down
        ? panorama::fisheye_cli::verify_horizon(raw,coverage.width,coverage.height,*floor.down) : std::nullopt;
    bool line_horizon_selected=false;
    if (line_horizon_requested && horizon && !ring_horizon) {
        const auto seed=panorama::fisheye_cli::horizon_down(*horizon);
        const auto refined=panorama::fisheye_cli::verify_horizon(raw,coverage.width,coverage.height,seed,true);
        if (refined && refined->refinement_heldout_after>refined->refinement_heldout_before) {
            horizon=refined;
            line_horizon_selected=true;
        }
    }
    const auto nominal_line_horizon=line_horizon_requested && !horizon && !ring_horizon_requested
        ? panorama::fisheye_cli::verify_nominal_line_horizon(raw,coverage.width,coverage.height) : std::nullopt;
    if (nominal_line_horizon)
        horizon=nominal_line_horizon;
    std::optional<panorama::fisheye_cli::SourceLineHorizon> source_line;
    if (source_line_rig && !horizon) {
        source_line=panorama::fisheye_cli::review_source_line_horizon(raw,coverage.width,coverage.height,
            *source_line_rig,originals,reference_slots,publish/"source-line-horizon.csv");
        horizon=source_line->horizon;
    }
    const auto* packed_orientation=dual_geometry && dual_geometry->orientation ? &*dual_geometry->orientation : nullptr;
    if (packed_orientation && packed_orientation->horizon && !horizon)
        horizon=packed_orientation->horizon;
    if(selected_horizon)*selected_horizon=horizon;
    const bool seams_verified=selected_proof
        ? selected_proof->audit.safe && selected_proof->audit.measured_cross_edges &&
          !selected_conflicts && selected_proof->audit.unmeasured_cross_edges.empty()
        : measured_verified;
    const bool verified_before_wide_review=seams_verified && (!ring_horizon_requested || ring_horizon) &&
        !uncovered && !partial && !estimated && !unconfirmed_geometry && !duplicates &&
        (!separate_centres_selected || floor.selected_frame) &&
        (!dual_geometry || (dual_geometry->gap_ring ? !dual_geometry->measured_displacement() : dual_geometry->verified())) &&
        (!packed_orientation || horizon);
    const auto selected_status=verified_before_wide_review && (!wide || wide->conflicts.empty())
        ? "raster_and_seams_verified" : "review_required";
    report<<",\"observed_transition_mask\":"
          <<(bound.transition_mask.empty() ? "null" : "\"observed-transition-mask.png\"")
          <<",\"status\":\""<<selected_status<<"\""
          <<",\"transparent_pixels\":"<<uncovered<<",\"partial_pixels\":"<<partial
          <<",\"opaque_pixels\":"<<area-uncovered-partial<<",\"inferred_mask_pixels\":"<<estimated
          <<",\"wrap_rows_missing_full_coverage\":"<<wrap_uncovered
          <<",\"source_map_for_measured_raster\":\"source-map.png\",\"source_legend\":\"sources.csv\""
            ",\"review_mask_channels\":[\"coverage_gap\",\"unresolved_measured_raster_witness\",\"inference_annotation\"]"
            ",\"floor_mode\":";
    const auto floor_mode=registered_floor ? "registered_original_preview" : floor.selected_frame
        ? "verified_original" : estimated ? "inferred_preview" : "no_insert";
    write_json_text(report,floor_mode);
    if (registered_floor && fs::is_regular_file(publish/"registered-floor-final-boundary.json"))
        report<<",\"registered_floor_boundary\":\"registered-floor-final-boundary.json\"";
    if (registered_floor && fs::is_regular_file(publish/"registered-observed-transition.json"))
        report<<",\"registered_observed_transition\":\"registered-observed-transition.json\"";
    report<<",\"floor_source_record\":";
    if (registered_floor)
        report<<"\"nadir-registration.json\"";
    else if (floor.selected_frame)
        report<<"\"floor-mask.png\"";
    else
        report<<"null";
    if (registered_floor && fs::is_regular_file(publish/"floor-grid-cut.json")) {
        report<<",\"floor_grid_cut_report\":\"floor-grid-cut.json\"";
        if (fs::is_regular_file(publish/"floor-grid-cut-residuals.csv"))
            report<<",\"floor_grid_cut_residuals\":\"floor-grid-cut-residuals.csv\"";
    }
    const auto provenance=registered_floor ? "registered_original" : estimated ? "inferred_or_retouched"
        : floor.selected_frame ? "verified_original" : "none";
    report<<",\"floor_provenance\":{\"kind\":";
    write_json_text(report,provenance);
    report<<",\"mask\":";
    if (estimated)
        write_json_text(report,selection+"-inferred.png");
    else if (floor.selected_frame)
        write_json_text(report,"floor-mask.png");
    else
        report<<"null";
    report<<",\"source_frame\":";
    if (registered_floor)
        report<<floor.preview_guide->original_frame;
    else if (!estimated && floor.selected_frame)
        report<<*floor.selected_frame;
    else
        report<<"null";
    report<<"},\"basis_review\":{\"nonopaque_pixels\":"<<coverage.missing+coverage.partial
          <<",\"unresolved_seam_edges\":"<<proof.conflicting_edges-coverage.resolved_conflicts
          <<",\"unmeasured_seam_edges\":"<<proof.unmeasured_edges;
    if (!proof.floor_seam_conflicts.empty())
        report<<",\"floor_seam_conflicts\":\"floor-seam-conflicts.csv\"";
    report<<'}';
    if (fs::is_regular_file(publish/"saturated-tone-changes.png")) {
        report<<",\"saturated_tone_correction\":{\"kind\":\"tone_only_observed_overlap\",\"image\":";
        write_json_text(report,image);
        report<<",\"changed_mask\":\"saturated-tone-changes.png\",\"report\":\"saturated-tone.json\"}";
    }
    if (fs::is_regular_file(publish/"aligned-tone-review.json")) {
        report<<",\"aligned_seam_tone\":{\"kind\":\"tone_only_registered_overlap\",\"image\":";
        write_json_text(report,image);
        report<<",\"report\":\"aligned-tone-review.json\",\"changed_mask\":"
              <<(fs::is_regular_file(publish/"aligned-tone-mask.png") ? "\"aligned-tone-mask.png\"" : "null");
        if (fs::is_regular_file(publish/"aligned-tone-windows.csv")) {
            report<<",\"source_windows\":\"aligned-tone-windows.csv\",\"source_slot_to_original\":[";
            for (std::size_t i=0;i<reference_slots.size();++i) {
                if (i) report<<',';
                report<<reference_slots[i];
            }
            report<<']';
        }
        report<<'}';
    }
    if(contour_review && contour_review->has_value())
        report<<",\"registered_contour_proof\":\"registered-contour-audit.json\""
                ",\"observed_source_map_for_selected_image\":\"registered-observed-source-map.png\"";
    if (fs::is_regular_file(publish/"selected-source-map.png")) {
        report<<",\"source_map_for_selected_image\":\"selected-source-map.png\","
                  "\"source_repair_changes\":\"source-repair-changes.png\","
                  "\"source_repair_edits\":\"source-repair-edits.csv\",\"source_repair_slot_to_original\":[";
        for (std::size_t i=0;i<reference_slots.size();++i) {
            if (i) report<<',';
            report<<reference_slots[i];
        }
        report<<']';
    }
    if(wide) {
        report<<",\"wide_seam_review\":{\"image\":";
        write_json_text(report,image);
        report<<",\"conflicts\":"<<wide->conflicts.size()
              <<",\"windows\":\"selected-wide-seams.csv\",\"scales\":[";
        for(std::size_t i=0;i<wide->scales.size();++i) {
            if(i)report<<',';
            const auto &scale=wide->scales[i];
            report<<"{\"radius\":"<<scale.radius<<",\"measured_windows\":"<<scale.measured
                  <<",\"conflicting_windows\":"<<scale.conflicts<<'}';
        }
        report<<"]}";
    }
    if (selected_proof) {
        const auto &audit=selected_proof->audit;
        report<<",\"selected_seam_review\":{\"image\":";
        write_json_text(report,image);
        report<<",\"measured_edges\":"<<audit.measured_cross_edges
              <<",\"unmeasured_edges\":"<<audit.unmeasured_cross_edges.size()
              <<",\"unresolved_edges\":"<<selected_conflicts<<",\"worsened_internal_edges\":"
              <<audit.worsened_internal_edges.size()<<",\"preserved_details\":"<<std::boolalpha<<audit.safe
              <<",\"edges\":\"selected-seam-review.csv\"";
        if (audit.encoded_split_witnesses) {
            const auto &witnesses=*audit.encoded_split_witnesses;
            std::ofstream splits(publish/"selected-split-seams.csv");
            splits<<"from,to,first_source,second_source,split,linear_rgb_gap,seam_excess\n"<<std::setprecision(17);
            for (const auto &edge:witnesses) {
                require(edge.from<area && edge.to<area && edge.first_frame<reference_slots.size() &&
                        edge.second_frame<reference_slots.size(),"Encoded split witness escaped its source grid");
                splits<<edge.from<<','<<edge.to<<','<<reference_slots[edge.first_frame]<<','
                      <<reference_slots[edge.second_frame]<<','<<edge.split<<','<<edge.colour_gap<<','
                      <<edge.seam_excess<<'\n';
            }
            splits.close();
            require(bool(splits),"Could not publish the encoded split seam proof");
            report<<",\"verified_between_centres\":"<<witnesses.size()
                  <<",\"split_witnesses\":\"selected-split-seams.csv\"";
        }
        report<<'}';
    }
    std::vector<std::size_t> located_dual;
    if (dual_fisheye && capture_count>1)
        located_dual=located_original_views(selected_poses,reference_slots);
    const bool one_lens_side=!located_dual.empty() && std::ranges::all_of(located_dual,[&](auto id) {
        return id%2==located_dual.front()%2;
    });
    write_angular_coverage(report,alpha,registered_floor || !inferred ? nullptr : &*inferred,one_lens_side);
    report<<",\"floor_frame_for_measured_raster\":";
    if (floor.selected_frame)
        report<<*floor.selected_frame;
    else
        report<<"null";
    if (horizon) {
        report<<",\"horizon\":{\"pitch\":"<<horizon->pitch<<",\"roll\":"<<horizon->roll
              <<",\"tilt_degrees\":"<<horizon->tilt<<",\"measured_lines\":"<<horizon->lines
              <<",\"improved_directions\":"<<horizon->improved_directions
              <<",\"supported_lines_before\":"<<horizon->supported_before
              <<",\"supported_lines_after\":"<<horizon->supported_after;
        if (ring_horizon) {
            if (const auto &axis=horizon->retained_polar_axis) {
                report<<",\"method\":\"partial_ring_depth_axis_verified_without_refit\",\"vertical_line_folds\":[";
                for (std::size_t fold=0;fold<axis->directions.size();++fold) {
                    if (fold) report<<',';
                    report<<"{\"headings\":"<<axis->directions[fold]<<",\"inliers_before\":"<<axis->before[fold]
                          <<",\"inliers_after\":"<<axis->after[fold]<<'}';
                }
                report<<']';
            } else {
                report<<",\"method\":\""<<(partial_ring
                    ? "partial_ring_depth_and_lines" : "ring_depth_and_lines")<<"\"";
            }
            if (floor.ring_orientation->chart_width!=512)
                report<<",\"chart_width\":"<<floor.ring_orientation->chart_width;
            if (floor.ring_orientation->chart_half_field_degrees!=33)
                report<<",\"chart_half_field_degrees\":"<<floor.ring_orientation->chart_half_field_degrees;
            if (floor.ring_orientation->used_exposure_witness)
                report<<",\"feature_exposure\":\"verified_exposure_witness\"";
        } else if (nominal_line_horizon)
            report<<",\"method\":\"nominal_axis_refined_by_vertical_lines\"";
        else if (source_line)
            report<<",\"method\":\"original_vertical_lines_verified_on_export\"";
        else if (line_horizon_selected)
            report<<",\"method\":\"floor_axis_refined_by_vertical_lines\"";
        else if (packed_orientation && packed_orientation->horizon)
            report<<",\"method\":\"packed_source_daylight_and_vertical_lines\"";
        if (horizon->refinement_heldout_after)
            report<<",\"refinement_heldout_before\":"<<horizon->refinement_heldout_before
                  <<",\"refinement_heldout_after\":"<<horizon->refinement_heldout_after;
        report<<'}';
    }
    if (packed_orientation) {
        report<<",\"packed_orientation\":{\"status\":\""<<packed_orientation->status<<'"';
        if(fs::is_regular_file(publish/"packed-orientation.json"))
            report<<",\"evidence\":\"packed-orientation.json\"";
        report<<'}';
    }
    if (ring_horizon_requested)
        report<<",\"ring_horizon\":\""<<(ring_horizon ? "verified" : floor.ring_orientation
                    ? (partial_ring ? "partial_depth_axis_only" : "vertical_lines_unconfirmed")
                    : "polar_depth_order_unconfirmed")<<'"';
    if (partial_ring && !ring_horizon) {
        const auto axis=floor.ring_orientation->down;
        report<<",\"partial_polar_axis\":{\"status\":\"coarse_only_not_a_viewer_horizon\",\"down\":["
              <<axis.x<<','<<axis.y<<','<<axis.z<<"]}";
    }
    if (line_horizon_requested)
        report<<",\"line_horizon\":\""<<(line_horizon_selected ? "refined" : ring_horizon ? "ring_orientation_kept"
                    : nominal_line_horizon ? "nominal_lines_verified"
                    : horizon ? "previous_orientation_kept" : "no_verified_seed")<<'"';
    if (source_line_rig) {
        report<<",\"source_line_horizon\":{\"status\":\""
              <<(source_line ? source_line->status : "previous_orientation_kept")<<'"';
        if (source_line) {
            report<<",\"observations\":\"source-line-horizon.csv\",\"source_legend\":\"sources.csv\""
                    ",\"up_sign\":\"nominal_reference_hemisphere\",\"lines\":"<<source_line->lines
                  <<",\"heldout_before\":["<<source_line->before[0]<<','<<source_line->before[1]<<']'
                  <<",\"heldout_after\":["<<source_line->after[0]<<','<<source_line->after[1]<<']'
                  <<",\"heldout_frames\":["<<source_line->supported_frames[0]<<','<<source_line->supported_frames[1]<<']';
            if (source_line->fold_axis_difference_degrees)
                report<<",\"fold_axis_difference_degrees\":"<<*source_line->fold_axis_difference_degrees;
        }
        report<<'}';
    }
    if (dual_fisheye) {
        report<<",\"dual_fisheye_input\":{\"manifest\":\"../dual-fisheye-input.csv\",\"views\":"<<2*capture_count;
        if (capture_count>1)
            report<<",\"captures\":"<<capture_count;
        if (one_lens_side) {
            report<<",\"located_original_views\":[";
            for (std::size_t i=0;i<located_dual.size();++i) {
                if (i)
                    report<<',';
                report<<located_dual[i];
            }
            report<<"],\"unlocated_original_views\":[";
            bool first=true;
            for (std::size_t i=0;i<originals.size();++i) {
                if (std::ranges::binary_search(located_dual,i))
                    continue;
                if (!first)
                    report<<',';
                first=false;
                report<<i;
            }
            report<<"],\"located_lens_side\":"
                  <<located_dual.front()%2
                  <<",\"geometry_diagnostic\":\"opposite_lens_unlocated\"";
        }
        report<<'}';
    }
    if (ring_horizon_requested && !registered_floor && !floor.selected_frame) {
        const bool synchronized_capture=(originals.size()==capture_count || selected_exposures) &&
            panorama::is_single_pro2_capture(originals);
        if (ring_horizon) {
            constexpr double radius=panorama::fisheye_cli::nadir_review_radius_degrees;
            const auto down=panorama::fisheye_cli::horizon_down(*ring_horizon);
            const auto review=panorama::fisheye_cli::make_nadir_review_mask(coverage.width,coverage.height,down);
            std::size_t pixels=0,not_fully_covered=0;
            for (std::size_t i=0;i<area;++i) {
                if (!review.pixels[3*i]) continue;
                ++pixels;
                not_fully_covered+=view.at(i)[3]<255;
            }
            panorama::write_rgb_png(publish/"nadir-review.png",review);
            report<<",\"nadir_review\":{\"status\":\"clean_floor_unverified\","
                    "\"mask\":\"nadir-review.png\",\"role\":\"review_region\",\"radius_degrees\":"<<radius
                  <<",\"samples\":"<<pixels<<",\"not_fully_covered\":"<<not_fully_covered
                  <<std::setprecision(17)<<",\"down\":["<<down.x<<','<<down.y<<','<<down.z<<']';
        } else
            report<<",\"nadir_review\":{\"status\":\"direction_unverified\"";
        if (synchronized_capture)
            report<<",\"input_capture\":\"single_insta360_pro2_capture\","
                    "\"independent_nadir_frame\":\"absent_from_input\"";
        report<<'}';
    }
    report<<"}\n";
    report.close();
    require(bool(report),"Could not finish the selected export audit");
    return {image,selected_status,verified_before_wide_review};
}

StitchPublication publish_recovered_floor(const fs::path &staged,
        const panorama::fisheye_cli::FloorRecoveryResult &candidate,std::span<const fs::path> originals,
        const Coverage &coverage,const panorama::fisheye_cli::VerifiedHorizon &candidate_horizon) {
    using namespace panorama::fisheye_cli;
    require(fs::create_directory(staged),"Could not prepare verified floor publication");
    const auto from=candidate.image.parent_path();
    const auto size=coverage.width*coverage.height;
    const PanoramaRaster raster(candidate.image,coverage,4);
    const std::span rgba(raster.at(0),4*size);
    const auto seeded=verify_horizon(rgba,coverage.width,coverage.height,horizon_down(candidate_horizon),true);
    const auto horizon=seeded ? seeded : verify_nominal_line_horizon(rgba,coverage.width,coverage.height);
    require(horizon.has_value(),"No independent orientation is supported on the final recovered raster");
    const auto down=horizon_down(*horizon);
    const auto threshold=std::cos(12.*std::numbers::pi/180.);
    auto owners=panorama::read_rgb8(from/"source-map.png");
    RgbImage review{coverage.width,coverage.height,std::vector<std::uint8_t>(3*size)};
    auto nadir=review;
    require(owners.width==coverage.width && owners.height==coverage.height,"Candidate owner map size differs");
    for (std::size_t p=0;p<size;++p) {
        const auto label=owners.pixels[3*p+1];
        require(label && label<=originals.size() && raster.at(p)[3]==255,
                "Recovered PNG has no acquired owner");
        const auto colour=source_colour(label);
        std::copy(colour.begin(),colour.end(),owners.pixels.begin()+3*p);
        const auto ray=panorama::equirectangular_direction({double(p%coverage.width),double(p/coverage.width)},
                                                             coverage.width,coverage.height);
        if (ray.x*down.x+ray.y*down.y+ray.z*down.z>=threshold)
            std::fill_n(nadir.pixels.begin()+3*p,3,255);
    }
    fs::copy_file(candidate.image,staged/"panorama.png");
    fs::copy_file(from/"coverage.png",staged/"export-coverage.png");
    fs::copy_file(from/"coverage.png",staged/"coverage.png");
    fs::copy_file(from/"reprojected-sources.png",staged/"reprojected-sources.png");
    fs::copy_file(from/"original-windows.csv",staged/"floor-geometry-windows.csv");
    fs::copy_file(from/"colour.json",staged/"selected-seam-audit.json");
    panorama::write_rgb_png(staged/"source-map.png",owners);
    panorama::write_rgb_png(staged/"export-review.png",review);
    panorama::write_rgb_png(staged/"nadir-review.png",nadir);
    panorama::write_spherical_view_manifest(staged,"panorama");
    std::ofstream source(staged/"sources.csv");
    source<<"source,red,green,blue,original\n";
    for (std::size_t i=0;i<originals.size();++i) {
        const auto c=source_colour(i+1);
        source<<i<<','<<unsigned(c[0])<<','<<unsigned(c[1])<<','<<unsigned(c[2])<<',';
        write_csv_path(source,originals[i]);
        source<<'\n';
    }
    source.close();
    require(bool(source),"Could not bind recovered sphere to original JPEGs");
    std::ofstream report(staged/"export-report.json");
    report<<std::setprecision(17)<<"{\"image\":\"panorama.png\",\"status\":\"raster_and_seams_verified\",\"width\":"
          <<coverage.width<<",\"height\":"<<coverage.height<<",\"opaque_pixels\":"<<size
          <<",\"transparent_pixels\":0,\"partial_pixels\":0,\"wrap_rows_missing_full_coverage\":0,"
            "\"coverage_mask\":\"export-coverage.png\",\"review_mask\":\"export-review.png\","
            "\"inferred_mask\":null,\"inferred_mask_pixels\":0,\"source_map_for_measured_raster\":\"source-map.png\","
            "\"source_legend\":\"sources.csv\",\"floor_mode\":\"captured_reprojection\","
            "\"floor_provenance\":{\"kind\":\"reprojected_originals\",\"mask\":\"reprojected-sources.png\","
            "\"mask_green_code\":\"original_index_plus_one\"},"
            "\"nadir_review\":{\"status\":\"clean_floor_unverified\",\"mask\":\"nadir-review.png\"},"
            "\"original_geometry\":\"floor-geometry-windows.csv\",\"selected_seam_audit\":\"selected-seam-audit.json\","
            "\"selected_seam_edges\":"<<candidate.source_edges
          <<",\"duplicate_charts\":"<<candidate.duplicate_charts<<",\"duplicate_windows\":0,"
            "\"horizon\":{\"pitch\":"<<horizon->pitch<<",\"roll\":"<<horizon->roll
          <<",\"measured_lines\":"<<horizon->lines<<",\"heldout_before\":"<<horizon->refinement_heldout_before
          <<",\"heldout_after\":"<<horizon->refinement_heldout_after<<"}}\n";
    report.close();
    require(bool(report),"Could not bind verification results to the recovered export");
    (void)panorama::read_spherical_view_manifest(staged);
    return {"panorama.png","raster_and_seams_verified",true,true};
}

struct FloorRouteEvidence {
    std::string image,status;
    std::size_t opaque_pixels=0,registered_holes=0,native_supported_pairs=0;
    bool full_coverage=false,retained_safe_transitions=false,overlay_boundary_verified=false;
    bool verified_floor_overlay=false;
    std::optional<std::size_t> registered_source;
    std::optional<panorama::fisheye_cli::VerifiedHorizon> horizon;
    FloorContourResiduals contour_review;
    std::vector<panorama::fisheye_cli::RegisteredFloorGradientRange> reference_ranges;
};

void attempt_sphere_gap_stage(const fs::path &output,const fs::path &lama_model,bool component_preview,
                              const fs::path& final_export={},bool review_colour_strips=false,
                              bool structural_preview=false,bool optical_preview=false,bool rim_shape=false,bool loss_preview=false) {
#ifdef PANORAMA_HAVE_SPHERE_GAP
    try {
        auto mode=component_preview ? missing::SphereLamaMode::ComponentPreview
                                    : missing::SphereLamaMode::LocalAdmission;
        if(structural_preview) mode=missing::SphereLamaMode::StructuralPreview;
        missing::stageSphereGap(output/"result",output/"logs",output/"sphere-gap",lama_model,mode,final_export,review_colour_strips,optical_preview,rim_shape,loss_preview);
        if(!final_export.empty())std::cout<<"Финальный экспорт: "<<(final_export/"export-report.json")<<'\n';
    } catch (const std::exception &error) {
        std::ofstream failure(output/"sphere-gap-error.json");
        failure<<"{\"status\":\"optional_stage_failed\",\"full_sphere_decision\":\"refused\","
                  "\"confirmed_opaque_solid_angle_pct\":null,\"reshoot_sectors\":[],\"message\":";
        write_json_text(failure,"Сбой проверки пропусков. Строгий результат не опубликован; это не доказывает нехватку кадров.");
        failure<<",\"reason\":";
        write_json_text(failure,error.what());
        failure<<"}\n";
        std::cerr<<"Sphere gap stage: "<<error.what()<<'\n';
        if(!final_export.empty()) throw;
    }
#else
    (void)output;
    (void)lama_model;
    (void)component_preview;
    (void)final_export;
    (void)review_colour_strips;
    (void)structural_preview;
    (void)optical_preview;
    (void)rim_shape;
    (void)loss_preview;
    throw std::logic_error("Sphere gap stage missing from this build");
#endif
}

StitchPublication stitch(const fs::path &out,std::span<const fs::path> originals,bool preview_requested,
            std::size_t sphere_width,bool block_exposure,bool export_requested,bool keep_floor_registration,bool opencv_sift,bool coupled_seams,bool verify_boundary_seams,
            bool rectilinear,bool search_relative_rim,const std::optional<fs::path> &device_reference,
            bool ring_horizon_requested,bool line_horizon_requested,bool rectangular_insets,bool rotation_bundle,bool rectangular_regions,
            bool bearing_profile,bool encoded_split_seams,bool guard_floor_tone,bool native_floor_samples,bool cut_floor_grid,
            const panorama::DeviceExposureSelection *exposure_selection,bool dual_fisheye,bool repair_sources,
            bool guard_full_multiband,bool saturated_tone,bool full_bearing_review,bool duplicate_review,
            DualOverlapMatcher dual_overlap,bool dual_optical_centres,bool coverage_diagnostic,bool source_line_horizon,
            bool aligned_tone,FloorRouteEvidence *route_evidence=nullptr,bool print_result=true,bool wide_seams=false,
            bool dual_seam_geometry=false,bool floor_seam_geometry=false,bool floor_seam_recovery=false,
            bool sphere_gap_stage=false) {
    const auto logs = out / "logs";
    const auto capture_count=dual_fisheye ? originals.size()/2 :
        exposure_selection ? exposure_selection->exposures.size() : originals.size();
    fs::create_directory(logs);
    const auto exposure_record=logs/"exposure-selection.csv";
    if (exposure_selection) {
        std::ofstream ledger(exposure_record);
        ledger<<"lens,bracket,selected,aperture,supported_native_centres,original\n";
        for (const auto &entry:exposure_selection->exposures) {
            ledger<<entry.lens<<','<<entry.bracket<<','<<entry.selected<<','<<entry.evidence<<','
                  <<entry.supported_centres<<',';
            write_csv_path(ledger,entry.original);
            ledger<<'\n';
        }
        ledger.close();
        require(bool(ledger),"Could not write exposure selection evidence");
    }
    const Scratch work{out / ".work"};
    fs::create_directory(work.path);
    const auto review = work.path / "review";
    Arguments command{"panorama_fisheye_review", review.string()};
    if (rectilinear)
        command.push_back("--rectilinear");
    else
        command.insert(command.end(),{"--refine-radial-profile","--isolate-inconsistent-view"});
    if (bearing_profile)
        command.emplace_back("--bearing-profile");
    if (full_bearing_review)
        command.emplace_back("--full-bearing-review");
    if (rotation_bundle)
        command.push_back("--rotation-bundle");
    if (dual_optical_centres)
        command.push_back(dual_fisheye ? "--refine-dual-optical-centres" : "--refine-separate-jpeg-centres");
    command.push_back("--aperture-seams");
    if (sphere_width!=panorama::fisheye_cli::default_sphere_width)
        command.insert(command.end(),{"--sphere-width",std::to_string(sphere_width)});
    if (export_requested)
        command.insert(command.end(),{"--input-quality","--relative-aperture"});
    if (search_relative_rim)
        command.push_back("--search-relative-rim");
    if (rectangular_insets)
        command.push_back("--rectangular-insets");
    if (rectangular_regions)
        command.push_back("--rectangular-regions");
    if (device_reference)
        command.insert(command.end(),{"--device-aperture",device_reference->string()});
    if (sphere_gap_stage && opencv_sift && !rectilinear && dual_overlap==DualOverlapMatcher::none)
        command.emplace_back("--recover-spatial-sift");
    append_images(command, originals);
    const auto calibration=run_stage(logs,"calibration",std::move(command),[opencv_sift,rotation_bundle,dual_overlap,exposure_selection](int argc,char **argv) {
        auto provider=opencv_sift ? panorama::fisheye_cli::match_opencv_sift : nullptr;
        if (rotation_bundle)
            provider=panorama::fisheye_cli::match_opencv_sift_with_cycles;
        if (dual_overlap==DualOverlapMatcher::full_ring)
            provider=panorama::fisheye_cli::match_opencv_sift_dual_overlap;
        else if (dual_overlap==DualOverlapMatcher::nearby)
            provider=panorama::fisheye_cli::match_opencv_sift_dual_neighbourhood;
        else if (dual_overlap==DualOverlapMatcher::annular)
            provider=panorama::fisheye_cli::match_opencv_sift_dual_annular;
        else if (dual_overlap==DualOverlapMatcher::recover)
            provider=panorama::fisheye_cli::match_opencv_sift_dual_recovery;
        const auto pairs=exposure_selection ? std::span<const panorama::BracketAperturePair>(
            exposure_selection->aperture_pairs) : std::span<const panorama::BracketAperturePair>{};
        return panorama::fisheye_cli::review(argc,argv,true,provider,pairs);
    },export_requested);
    if (export_requested) {
        keep_geometry_evidence(review,logs);
        if (dual_optical_centres) {
            const auto from=review/"dual-optical-centres";
            const auto to=logs/"dual-optical-centres";
            fs::create_directory(to);
            for (const auto *name:{"selection.json","original-refit.json","metrics.json","poses.csv","sources.csv","original-rgb.csv",
                                   "refit/metrics.json","refit/fixed-original-anchors.csv","refit/original-rgb.csv"})
                if (fs::is_regular_file(from/name)) {
                    const auto path=to/name;
                    fs::create_directories(path.parent_path());
                    fs::copy_file(from/name,path);
                }
        }
        if (fs::is_regular_file(logs/"rotation-support.csv")) {
            std::ofstream paths(logs/"rotation-sources.csv");
            paths<<"frame,original\n";
            for (std::size_t i=0;i<originals.size();++i) {
                paths<<i<<',';
                write_csv_path(paths,originals[i]);
                paths<<'\n';
            }
            paths.close();
            require(bool(paths),"Could not save the rotation source paths");
        }
        require(!calibration,"Calibration failed. Inspect logs/calibration.errors.log and the input quality report.");
    }
    std::vector<fs::path> working_sources;
    if (const auto path=review/"capture-selection.csv";fs::exists(path)) {
        std::ifstream selection(path);
        std::string line;
        require(bool(std::getline(selection,line)) && line=="original,render,located",
                "Invalid capture working-set ledger");
        std::size_t indexed=0;
        while (std::getline(selection,line)) {
            std::ranges::replace(line,',',' ');
            std::istringstream row(line);
            std::size_t original;
            int render,located;
            require(bool(row>>original>>render>>located) && original==indexed && indexed<originals.size() &&
                    (located==0 || located==1) &&
                    (render==-1 || (render==int(working_sources.size()) && located==1)),
                    "Capture working-set entry differs from the calibrated originals");
            if (render>=0)
                working_sources.push_back(originals[indexed]);
            ++indexed;
        }
        require(indexed==originals.size() && working_sources.size()>=2,
                "Incomplete capture working-set ledger");
        originals=working_sources;
    }

    auto reference = review;
    int isolated = -1;
    if (fs::is_directory(review / "retained")) {
        isolated = replay(logs, "isolation-proof", review / "refit", originals,
                          {"--view-consistency", (review / "view-consistency").string()}).isolated_frame;
        require(isolated >= 0 && std::size_t(isolated) < originals.size(), "Excluded original failed independent replay");
        reference = review / "retained";
    }
    std::vector<fs::path> reference_images;
    std::vector<std::size_t> reference_slots;
    for (std::size_t i = 0; i < originals.size(); ++i)
        if (int(i) != isolated) {
            reference_images.push_back(originals[i]);
            reference_slots.push_back(i);
        }
    const auto rig = panorama::fisheye_cli::selected_rig(reference);
    const bool bearing_selected=rig.parent_path().filename()=="bearing-profile";
    const bool separate_centres_selected=rig.parent_path().filename()=="dual-optical-centres";
    if (bearing_profile) {
        const auto directory=logs/"bearing-profile";
        fs::create_directory(directory);
        for (const auto *name:{"selection.json","attempts.csv","independent.csv","profile-training.csv"})
            if (const auto record=reference/"bearing-profile"/name; fs::is_regular_file(record))
                fs::copy_file(record,directory/name);
        if (full_bearing_review) {
            const auto draft=review/"bearing-profile";
            for (const auto *name:{"full-proposal","prior-optics"})
                if (fs::is_directory(draft/name)) fs::copy(draft/name,directory/name,fs::copy_options::recursive);
            for (const auto *name:{"full-proposal-windows.csv","baseline-independent.csv"})
                if (fs::is_regular_file(draft/name))
                    fs::copy_file(draft/name,directory/name);
        }
        if (!fs::is_regular_file(directory/"selection.json")) {
            std::ofstream decision(directory/"selection.json");
            decision<<"{\"status\":\"not_evaluated_on_render_working_set\","
                      "\"selected_for_aperture_and_plane_diagnostics\":false}\n";
            decision.close();
            require(bool(decision),"Could not record the unavailable bearing trial");
        }
    }
    const auto aperture = reference / "aperture";
    const auto seams = aperture / "seams";
    if (export_requested) {
        const auto exact=logs/"selected-rig";
        fs::create_directory(exact);
        for (const auto *name:{"poses.csv","sources.csv","metrics.json","radial-profile.csv"})
            if (fs::is_regular_file(rig/name))
                fs::copy_file(rig/name,exact/name);
        // The optional coverage audit must follow the selected calibration,
        // including automatic paths which only request coverage diagnostics.
        if (coverage_diagnostic && fs::is_regular_file(reference/"claims.csv"))
            fs::copy_file(reference/"claims.csv",exact/"claims.csv");
        if (opencv_sift) {
            fs::copy_file(reference/"original-anchors.csv",exact/"original-anchors.csv");
            if (fs::is_regular_file(rig/"original-rgb.csv"))
                fs::copy_file(rig/"original-rgb.csv",exact/"original-rgb.csv");
        }
        if (fs::is_regular_file(seams/"gains.csv"))
            fs::copy_file(seams/"gains.csv",exact/"gains.csv");
    }
    const Arguments base{"--aperture", aperture.string(), "--seams", seams.string()};
    if (export_requested) {
        if (reference!=review)
            keep_geometry_evidence(reference,logs,"retained-");
        if (!fs::is_regular_file(seams/"seam-source-map.png")) {
            std::ifstream poses(rig/"poses.csv");
            std::string row;
            std::size_t located=0;
            std::getline(poses,row);
            while (std::getline(poses,row))
                located+=!row.empty();
            if (located<2)
                throw panorama::fisheye_cli::GeometryNotVerified("No independently supported overlapping pair. Only "+
                    std::to_string(located)+" camera pose(s) located. Inspect logs/rotation-support.csv and logs/rotation-sources.csv.");
            throw panorama::fisheye_cli::GeometryNotVerified(
                "No verified optical coverage. Inspect the per-frame apertures, pose graph and coverage image in logs.");
        }
    }
    auto proof = replay(logs, "seam-proof", rig, reference_images, base,preview_requested);
    const auto dim_rim=std::move(proof.dim_optical_rim);
    const auto alternate_rim=std::move(proof.alternate_optical_rim);
    auto final_raster = seams / "spherical-seam.png";
    fs::path floor_mask;
    fs::path floor_donors;
    fs::path floor_gain;
    FloorSelection floor;
    const auto floor_work = work.path / "floor";
    const auto rim = work.path / "rim";
    const auto colour_work = work.path / "colour";
    auto measured_colour=colour_work/"spherical-colour-test.png";
    const bool floor_search_blocked=export_requested && proof.located_frames>=3 && !proof.located_without_aperture.empty();
    if (floor_search_blocked) {
        // Ground charts require a measured aperture for every located
        // reference. The verified spherical raster is still usable for review.
        std::ofstream decision(logs/"floor-selection.json");
        decision<<"{\"status\":\"skipped_unverified_reference_apertures\",\"source_frames\":[";
        bool first=true;
        for (const auto i:proof.located_without_aperture) {
            require(i<reference_slots.size(),"Unmeasured aperture refers to an unknown source");
            if (!first)
                decision<<',';
            first=false;
            decision<<reference_slots[i];
        }
        decision<<"],\"selected_frame\":null}\n";
        decision.close();
        require(bool(decision),"Could not write the floor search diagnosis");
    } else if (proof.located_frames >= 3) {
        const bool has_bracket_apertures=exposure_selection && !exposure_selection->aperture_pairs.empty();
        const bool allow_partial_ring=sphere_gap_stage && ring_horizon_requested &&
            (device_reference || has_bracket_apertures) &&
            panorama::is_incomplete_pro2_lens_ring(originals);
        Arguments search{"panorama_probe_fisheye_feature_charts",
                         allow_partial_ring ? "--ground-auto-patch-orientation-partial" :
                         ring_horizon_requested ? "--ground-auto-patch-orientation" : "--ground-auto-patch",
                         review.string(), floor_work.string(), "--auto-seams"};
        append_images(search, originals);
        run_stage(logs, "floor-search", std::move(search), [&](int argc, char **argv) {
            return panorama::fisheye_cli::ground(argc, argv, &floor, preview_requested);
        });
        fs::copy_file(floor_work / "auto-floor.json", logs / "floor-selection.json");
        if (export_requested)
            for (const auto &entry:fs::directory_iterator(floor_work))
                if (entry.is_directory() && entry.path().filename().string().starts_with("frame-"))
                    for (const auto *name:{"native-floor.json","spherical-floor-patch.json"})
                        if (const auto proof=entry.path()/name;fs::is_regular_file(proof))
                            fs::copy_file(proof,logs/(entry.path().filename().string()+"-"+name));
    }
    if (floor.selected_frame) {
        const auto id = *floor.selected_frame;
        require(id < originals.size(), "Invalid original floor selection");
        const auto floor_dir = floor_work / ("frame-" + std::to_string(id));
        auto flags = base;
        flags.insert(flags.end(), {"--floor-patch", floor_dir.string(), originals[id].string()});
        proof = replay(logs, "floor-proof", rig, reference_images, std::move(flags));
        if (keep_floor_registration) {
            const auto directory=logs/"selected-floor";
            fs::create_directory(directory);
            for (const auto* name:{"spherical-floor-plane.csv","spherical-floor-source.csv",
                                   "native-floor-checks.csv","native-floor.json"})
                fs::copy_file(floor_dir/name,directory/name);
        }
        final_raster = floor_dir / "spherical-floor-patch.png";
        floor_mask = floor_dir / "spherical-floor-mask.png";
        if (proof.floor_donor_centres)
            floor_donors=floor_dir/"spherical-floor-donors.png";
        if (proof.floor_gain_replayed)
            floor_gain=floor_dir/"spherical-floor-gain.csv";
    } else if (proof.verified_centres < proof.checked_pixels) {
        auto flags = base;
        flags.insert(flags.end(), {"--render-rim-area", rim.string()});
        replay(logs, "rim-render", rig, reference_images, std::move(flags));
        flags = base;
        flags.insert(flags.end(), {"--verify-rim-area", rim.string()});
        proof = replay(logs, "rim-proof", rig, reference_images, std::move(flags));
        if (!proof.rim_cells.empty())
            final_raster = rim / "spherical-rim-area.png";
    }

    const bool harmonize=!floor.selected_frame && !proof.conflicting_edges && !proof.unmeasured_edges &&
                          proof.verified_centres==proof.checked_pixels;
    if (!floor.selected_frame && (proof.conflicting_edges || harmonize)) {
        const bool has_rim=!proof.rim_cells.empty();
        auto colour_base=base;
        if (has_rim)
            colour_base.insert(colour_base.end(),{"--verify-rim-area",rim.string()});
        auto flags=colour_base;
        flags.insert(flags.end(),{"--render-frozen-colour",colour_work.string()});
        if (harmonize)
            flags.push_back("--harmonize-frozen-seams");
        const auto candidate=replay(logs,"colour-render",rig,reference_images,std::move(flags)).colour;
        const auto improves=[&](const auto &audit) {
            if (!harmonize || audit.conflicts_before)
                return audit.conflicts_after<audit.conflicts_before;
            return !audit.conflicts_after &&
                   audit.seam_energy_before-audit.seam_energy_after>audit.internal_energy_increase;
        };
        if (candidate && candidate->safe && candidate->changed_pixels &&
            improves(*candidate)) {
            const auto &colour_png=measured_colour;
            const auto combined=work.path/"rim-colour";
            flags=colour_base;
            flags.insert(flags.end(),{"--verify-frozen-colour",colour_png.string()});
            if (has_rim)
                flags.insert(flags.end(),{"--merge-rim-area",combined.string()});
            auto verified=replay(logs,"colour-proof",rig,reference_images,std::move(flags));
            require(verified.colour && verified.colour->safe &&
                        improves(*verified.colour) &&
                        verified.colour->conflicts_before==candidate->conflicts_before &&
                        verified.colour->conflicts_after==candidate->conflicts_after &&
                        verified.colour->changed_pixels==candidate->changed_pixels &&
                        verified.colour->residuals==candidate->residuals &&
                        verified.colour->seam_energy_before==candidate->seam_energy_before &&
                        verified.colour->seam_energy_after==candidate->seam_energy_after &&
                        verified.colour->internal_energy_increase==candidate->internal_energy_increase &&
                        verified.unmeasured_edges==proof.unmeasured_edges &&
                        std::ranges::equal(verified.rim_cells,proof.rim_cells,[](const auto &a,const auto &b) {
                            return a.pixel==b.pixel && a.reference_frame==b.reference_frame && a.alpha==b.alpha;
                        }),"The independent colour proof changed the planned correction or coverage");
            verified.conflicting_edges=verified.colour->conflicts_after;
            proof=std::move(verified);
            final_raster=has_rim ? combined/"spherical-rim-merged.png" : colour_png;
        } else if (harmonize && candidate && candidate->conflicts_before) {
            // A colour can round to a different side of the fixed seam tolerance
            // when encoded. If we keep the original raster, replay its actual bytes
            // instead of reusing the zero-conflict continuous measurement.
            measured_colour=seams/"spherical-seam.png";
            flags=colour_base;
            flags.insert(flags.end(),{"--verify-frozen-colour",measured_colour.string()});
            auto verified=replay(logs,"colour-existing-proof",rig,reference_images,std::move(flags));
            require(verified.colour && verified.colour->safe && !verified.colour->changed_pixels &&
                        verified.colour->conflicts_before==candidate->conflicts_before &&
                        verified.colour->conflicts_after==candidate->conflicts_before &&
                        verified.unmeasured_edges==proof.unmeasured_edges,
                    "Encoded seam verification did not reproduce the retained raster");
            verified.conflicting_edges=verified.colour->conflicts_after;
            proof=std::move(verified);
        }
    }

    const auto publish = work.path / "publish";
    fs::create_directory(publish);
    publish_rectangular_insets(aperture,publish,reference_slots);
    if (const auto regions=aperture/"rectangular-regions.csv"; fs::is_regular_file(regions)) {
        require(isolated<0,"Local rectilinear aperture ledger cannot use isolated camera slots");
        fs::copy_file(regions,publish/regions.filename());
    }
    publish_bracket_apertures(aperture,publish,reference_slots);
    if (exposure_selection)
        fs::copy_file(exposure_record,publish/"exposure-selection.csv");
    const auto coverage = publish_images(publish, final_raster, seams, floor_mask, proof, floor, originals,
                                         reference_slots,preview_requested,dim_rim,alternate_rim);
    GeometryDecision geometry;
    const bool colour_has_conflicts=proof.colour && std::ranges::any_of(proof.colour->residuals,
        [](const auto &edge){return !edge.subpixel_witness;});
    const auto floor_input=floor.selected_frame && proof.floor_replaced_pixels
        ? std::optional(std::pair{floor_mask.parent_path(),originals[*floor.selected_frame]}) : std::nullopt;
    if (proof.located_frames>=3 && (floor_input || colour_has_conflicts))
        geometry=try_local_geometry(logs,work.path,publish,rig,rim,measured_colour,
                                    reference_images,reference_slots,base,coverage,proof,floor_input);
    std::optional<panorama::fisheye_cli::DisplayTransitionAudit> display_transition;
    if (preview_requested && proof.colour &&
        std::ranges::any_of(proof.colour->residuals,[](const auto &edge){return !edge.subpixel_witness;}))
        display_transition=try_display_transition(logs,work.path,publish,rig,rim,measured_colour,
                                                   reference_images,reference_slots,base,coverage,proof,geometry.centres>0,
                                                   saturated_tone && guard_full_multiband && !floor_input && floor.preview_guide);
    const bool partial_blend=export_requested && coverage.full>0 && coverage.full<proof.checked_pixels;
    const bool multiband_applicable=preview_requested && !floor_input && coverage.view=="panorama" &&
        (coverage.full==proof.checked_pixels || partial_blend) && proof.located_frames>=2;
    panorama::fisheye_cli::FloorContourSources contour_sources;
    const bool full_multiband=multiband_applicable &&
        try_full_multiband_view(logs,work.path,publish,rig,reference_images,base,coverage,
                                display_transition.has_value(),block_exposure,partial_blend,coupled_seams || bearing_selected,verify_boundary_seams,
                                (ring_horizon_requested && !partial_blend) || bearing_selected,bearing_selected,geometry.centres>0,
                                partial_blend && floor.preview_guide ? &contour_sources : nullptr,guard_full_multiband);
    if (coupled_seams && !fs::is_regular_file(logs/"coupled-seams.json")) {
        std::ofstream diagnostic(logs/"coupled-seams.json");
        diagnostic<<(multiband_applicable ? "{\"decision\":\"no_verified_candidate\"}\n" : "{\"decision\":\"not_applicable\"}\n");
        diagnostic.close();
        require(bool(diagnostic),"Could not write coupled seam decision");
    }
    if (block_exposure && !fs::is_regular_file(logs/"opencv-block-exposure.json")) {
        std::ofstream diagnostic(logs/"opencv-block-exposure.json");
        diagnostic << (multiband_applicable ? "{\"decision\":\"no_verified_candidate\"}\n"
                                           : "{\"decision\":\"not_applicable\"}\n");
    }
    const auto verified_observed=guard_full_multiband && display_transition && !full_multiband
        ? std::optional(RegisteredObservedTransition{work.path/"display-transition"/"transition-raster.png",
                                                     *display_transition}) : std::nullopt;
    bool retained_registered_observed=false;
    const bool registered_floor=preview_requested && !floor_input &&
        try_registered_floor_view(publish,coverage,floor,full_multiband || display_transition.has_value(),
                                  logs,export_requested,contour_sources,guard_floor_tone,native_floor_samples,cut_floor_grid,
                                  verified_observed,retained_registered_observed,
                                  route_evidence ? &route_evidence->overlay_boundary_verified : nullptr,
                                  route_evidence && !proof.unmeasured_edges ? &route_evidence->contour_review : nullptr,
                                  route_evidence ? &route_evidence->reference_ranges : nullptr);
    if (cut_floor_grid && !fs::is_regular_file(logs/"floor-grid-cut.json")) {
        std::ofstream log(logs/"floor-grid-cut.json");
        log<<"{\"decision\":\"not_applicable\"}\n";
        log.close();
        require(bool(log),"Could not record floor grid cut applicability");
    }
    const bool measured_floor_colour=preview_requested && floor_input && proof.conflicting_edges &&
        coverage.full==proof.checked_pixels &&
        try_measured_floor_colour_view(logs,work.path,publish,rig,reference_images,base,coverage,*floor_input,geometry.centres>0);
    if (!floor_donors.empty())
        fs::copy_file(floor_donors,publish/"floor-donor-mask.png");
    if (!floor_gain.empty())
        fs::copy_file(floor_gain,publish/"floor-gain.csv");
    if (proof.colour) {
        fs::copy_file(colour_work/"accepted-models.csv",publish/"colour-models.csv");
        fs::copy_file(colour_work/"accepted-holdouts.csv",publish/"colour-holdouts.csv");
    }
    if (!proof.seam_witnesses.empty()) {
        std::ofstream evidence(publish/"seam-witnesses.csv");
        evidence<<"from,to,source_before,source_after,split,linear_rgb_gap,seam_excess\n"<<std::setprecision(17);
        for (const auto &edge:proof.seam_witnesses) {
            require(edge.first_frame<reference_slots.size() && edge.second_frame<reference_slots.size(),
                    "A seam witness refers to an unknown original");
            evidence<<edge.from<<','<<edge.to<<','<<reference_slots[edge.first_frame]<<','
                    <<reference_slots[edge.second_frame]<<','<<edge.split<<','<<edge.colour_gap<<','
                    <<edge.seam_excess<<'\n';
        }
        evidence.close();
        require(bool(evidence),"Could not write the original seam witnesses");
    }
    require(coverage.resolved_conflicts<=proof.conflicting_edges,
            "Subpixel evidence exceeds the original conflict count");
    const auto unresolved=proof.conflicting_edges-coverage.resolved_conflicts;
    if (proof.colour && !proof.colour->residuals.empty()) {
        const auto &residuals=proof.colour->residuals;
        require(residuals.size()==proof.conflicting_edges &&
                std::size_t(std::ranges::count(residuals,true,&panorama::fisheye_cli::EncodedSeamConflict::subpixel_witness))
                    ==coverage.resolved_conflicts,"Stored conflict edges and subpixel proof disagree");
        std::ofstream edges(publish/"colour-conflicts.csv");
        edges<<std::setprecision(17)<<"from,to,first_source,second_source,linear_excess_before,linear_excess_after,"
               "cross_view_mask,clipped_owner_mask,protected_mask,third_views,subpixel_witness\n";
        for (const auto &edge:residuals) {
            require(edge.first_frame<reference_slots.size() && edge.second_frame<reference_slots.size(),
                    "A recorded conflict refers to an unknown original");
            edges<<edge.from<<','<<edge.to<<','<<reference_slots[edge.first_frame]<<','<<reference_slots[edge.second_frame]
                 <<','<<edge.before<<','<<edge.after<<','<<unsigned(edge.cross_view_mask)<<','
                 <<unsigned(edge.clipped_owner_mask)<<','<<unsigned(edge.protected_mask)<<','
                 <<edge.third_views<<','<<edge.subpixel_witness<<'\n';
        }
        edges.close();
        require(bool(edges),"Could not write the encoded colour conflict evidence");
    }
    const bool whole = !coverage.missing && !coverage.partial && !unresolved && !proof.unmeasured_edges;
    const auto status = whole ? "raster_and_seams_verified" : "review_required";
    std::ofstream report(publish / "status.json");
    report << "{\"status\":\"" << status << "\",\"width\":" << coverage.width << ",\"height\":" << coverage.height
           << ",\"opaque_pixels\":" << coverage.full << ",\"partial_pixels\":" << coverage.partial
           << ",\"transparent_pixels\":" << coverage.missing << ",\"baseline_full_cells_checked\":"
           << proof.baseline_full_cells << ",\"conflicting_edges\":" << proof.conflicting_edges
           << ",\"unmeasured_edges\":" << proof.unmeasured_edges << ",\"located_views\":" << proof.located_frames
           << ",\"isolated_original\":" << isolated << ",\"floor_attempts\":" << floor.attempts
           << ",\"floor_candidates_verified\":" << floor.proven_candidates << ",\"floor_original\":";
    if (floor.selected_frame)
        report << *floor.selected_frame;
    else
        report << "null";
    report << ",\"floor_replaced_pixels\":" << proof.floor_replaced_pixels
           << ",\"rim_cells_added\":" << proof.rim_cells.size();
    if (proof.floor_donor_centres)
        report<<",\"floor_donor_centres\":"<<*proof.floor_donor_centres;
    if (proof.floor_gain_replayed)
        report<<",\"floor_gain_replayed\":true";
    if (!proof.seam_witnesses.empty())
        report<<",\"additional_seam_witnesses\":"<<proof.seam_witnesses.size();
    if (coverage.subpixel_witnesses)
        report<<",\"subpixel_observed_conflict_witnesses\":"<<coverage.subpixel_witnesses
              <<",\"unresolved_conflicting_edges\":"<<unresolved;
    if (proof.colour)
        report<<",\"colour_raster_conflicts_before\":"<<proof.colour->conflicts_before
              <<",\"colour_corrected_pixels\":"<<proof.colour->changed_pixels;
    if (!geometry.status.empty())
        report<<",\"local_geometry_status\":\""<<geometry.status<<"\",\"verified_local_geometry_pixels\":"<<geometry.centres;
    if (measured_floor_colour)
        report<<",\"measured_floor_colour_view\":true";
    if (registered_floor)
        report<<",\"registered_nadir_view\":true";
    if (full_multiband)
        report<<",\"full_multiband_view\":true";
    if (display_transition)
        report<<",\"display_transition\":{\"changed_pixels\":"<<display_transition->changed_pixels
              <<",\"rgb_edges_before\":"<<display_transition->conflicts_before
              <<",\"rgb_edges_after\":"<<display_transition->conflicts_after
              <<",\"unconfirmed_rgb_edges_after\":"<<display_transition->unresolved_after<<'}';
    if (harmonize && proof.colour)
        report<<",\"seam_energy_before\":"<<std::setprecision(17)<<proof.colour->seam_energy_before
              <<",\"seam_energy_after\":"<<proof.colour->seam_energy_after
              <<",\"internal_energy_increase\":"<<proof.colour->internal_energy_increase;
    report<<"}\n";
    report.close();
    require(bool(report), "Could not finish the panorama status");
    if (export_requested && !floor_mask.empty())
        fs::copy_file(floor_mask,publish/"floor-mask.png");
    if (export_requested && !proof.floor_seam_conflicts.empty()) {
        std::ofstream conflicts(publish/"floor-seam-conflicts.csv");
        conflicts<<std::setprecision(17)<<"from_x,from_y,to_x,to_y,first_source,second_source,linear_rgb_excess\n";
        for (const auto &edge:proof.floor_seam_conflicts) {
            require(edge.first_frame<reference_slots.size() && edge.second_frame<reference_slots.size(),
                    "A floor seam conflict refers to an unknown original");
            conflicts<<edge.from%coverage.width<<','<<edge.from/coverage.width<<','
                     <<edge.to%coverage.width<<','<<edge.to/coverage.width<<','
                     <<reference_slots[edge.first_frame]<<','<<reference_slots[edge.second_frame]<<','
                     <<edge.excess<<'\n';
        }
        conflicts.close();
        require(bool(conflicts),"Could not write floor seam evidence");
    }
    std::optional<PublishedSeamProof> selected_proof;
    const bool requested_selected_proof=ring_horizon_requested || bearing_selected || encoded_split_seams || repair_sources ||
                                        aligned_tone;
    if (export_requested && (requested_selected_proof || saturated_tone) &&
        !registered_floor && !floor.selected_frame && coverage.view=="panorama" &&
        (coverage.full==proof.checked_pixels || bearing_selected || encoded_split_seams || repair_sources || saturated_tone ||
         aligned_tone) &&
        proof.rim_cells.empty()) {
        (void)panorama::read_spherical_view_manifest(publish);
        auto image=selected_image_name(publish);
        auto proposed=publish/image;
        const auto repair_directory=work.path/"selected-source-repair";
        if (repair_sources || saturated_tone || aligned_tone) {
            require(fs::create_directory(repair_directory),"Could not stage selected-panorama repair");
            proposed=repair_directory/"transition-preview.png";
            fs::copy_file(publish/image,proposed);
        }
        auto audit=verify_published_seam_colour(logs,"selected-seam-proof",rig,reference_images,base,
            proposed,publish/"panorama.png",work.path,geometry.centres>0,false,false,encoded_split_seams,repair_sources,
            saturated_tone,aligned_tone,wide_seams);
        if (repair_sources && fs::is_regular_file(repair_directory/"source-repair-map.png")) {
            publish_source_repair(repair_directory,publish,coverage,reference_slots);
            image="transition-preview.png";
        }
        if (aligned_tone && fs::is_regular_file(repair_directory/"aligned-tone-mask.png")) {
            if (!fs::is_regular_file(repair_directory/"source-repair-map.png") &&
                !fs::is_regular_file(repair_directory/"saturated-tone-changes.png"))
                require(publish_observed_colour_view(repair_directory,publish,coverage,"aligned-tone-mask.png",true),
                        "Aligned tone repair changed the acquired coverage");
            else
                fs::copy_file(repair_directory/"aligned-tone-mask.png",publish/"aligned-tone-mask.png");
            image="transition-preview.png";
        }
        if (saturated_tone && fs::is_regular_file(repair_directory/"saturated-tone-changes.png")) {
            if (!fs::is_regular_file(repair_directory/"source-repair-map.png"))
                require(publish_observed_colour_view(repair_directory,publish,coverage,"saturated-tone.json",true),
                        "Saturated tone repair changed the acquired coverage");
            else
                fs::copy_file(repair_directory/"saturated-tone.json",publish/"saturated-tone.json");
            fs::copy_file(repair_directory/"saturated-tone-changes.png",publish/"saturated-tone-changes.png");
            image="transition-preview.png";
        }
        if (requested_selected_proof || fs::is_regular_file(publish/"saturated-tone-changes.png"))
            selected_proof=PublishedSeamProof{std::move(image),std::move(audit)};
    } else if (encoded_split_seams) {
        std::ofstream decision(logs/"encoded-split-seams.json");
        decision<<"{\"status\":\"unsupported_selected_source_provenance\"}\n";
        decision.close();
        require(bool(decision),"Could not report the selected split seam availability");
    }
    if (repair_sources && !fs::is_regular_file(logs/"source-repair"/"source-repair.json")) {
        fs::create_directory(logs/"source-repair");
        std::ofstream decision(logs/"source-repair"/"source-repair.json");
        decision<<"{\"status\":\"unsupported_selected_source_provenance\",\"changed_rgb\":0}\n";
    }
    if (saturated_tone && !fs::is_regular_file(logs/"saturated-tone"/"saturated-tone.json")) {
        fs::create_directory(logs/"saturated-tone");
        std::ofstream decision(logs/"saturated-tone"/"saturated-tone.json");
        if (registered_floor && retained_registered_observed && display_transition && display_transition->flat_edges_refined)
            decision<<"{\"status\":\"adopted_registered_flat_tone\",\"flat_edges_refined\":"
                    <<display_transition->flat_edges_refined<<",\"flat_witnesses_rechecked\":"
                    <<display_transition->flat_witnesses_rechecked<<"}\n";
        else
            decision<<"{\"status\":\"unsupported_selected_source_provenance\",\"changed_rgb\":0}\n";
        decision.close();
        require(bool(decision),"Could not report saturated tone applicability");
    }
    if (aligned_tone) {
        const auto audit=logs/"aligned-tone/audit.json";
        if (fs::is_regular_file(audit)) {
            fs::copy_file(audit,publish/"aligned-tone-review.json");
        } else {
            std::ofstream decision(publish/"aligned-tone-review.json");
            decision<<"{\"status\":\"unsupported_selected_source_provenance\",\"edits\":0}\n";
            decision.close();
            require(bool(decision),"Could not report aligned tone applicability");
        }
        if (fs::is_regular_file(logs/"aligned-tone-windows.csv"))
            fs::copy_file(logs/"aligned-tone-windows.csv",publish/"aligned-tone-windows.csv");
    }
    const bool gap_ring_geometry=sphere_gap_stage && ring_horizon_requested && originals.size()>=3 &&
        panorama::is_incomplete_pro2_lens_ring(originals) && reference_slots.size()==originals.size() &&
        std::ranges::equal(reference_slots,std::views::iota(std::size_t(0),originals.size()));
    const auto dual_geometry=(dual_seam_geometry || gap_ring_geometry)
        ? std::optional(review_selected_native_seams(publish,rig,aperture/"circles.csv",reference_images,coverage,
                                                  !registered_floor && !floor.selected_frame && geometry.centres==0,
                                                  dual_overlap==DualOverlapMatcher::annular,gap_ring_geometry))
        : std::nullopt;
    std::optional<panorama::fisheye_cli::VerifiedHorizon> floor_seam_horizon;
    auto publication=export_requested
        ? write_export_report(publish,coverage,proof,floor,registered_floor,whole,opencv_sift,rectilinear,
                              search_relative_rim,fs::is_regular_file(aperture/"device-apertures.csv"),
                              ring_horizon_requested,line_horizon_requested,capture_count,dual_fisheye,originals,reference_slots,
                              bearing_profile,bearing_selected,rig/"poses.csv",
                              duplicate_review ? &rig : nullptr,
                              duplicate_review && search_relative_rim ? aperture/"circles.csv" : fs::path{},
                              dual_overlap,dual_optical_centres,separate_centres_selected,selected_proof,
                              retained_registered_observed ? &*display_transition : nullptr,
                              coverage_diagnostic ? aperture/"source-map.png" : fs::path{},
                              source_line_horizon ? &rig : nullptr,route_evidence ? &route_evidence->horizon
                                  : floor_seam_geometry ? &floor_seam_horizon : nullptr,
                              route_evidence ? &route_evidence->contour_review : nullptr,
                              dual_geometry ? &*dual_geometry : nullptr,
                              sphere_gap_stage && ring_horizon_requested && originals.size()==3 &&
                                  panorama::is_incomplete_pro2_lens_ring(originals))
        : StitchPublication{"panorama.png",status};
    if (floor_seam_geometry) {
        using namespace panorama::fisheye_cli;
        const auto trial=logs/"bearing-profile/full-proposal";
        const auto trial_seams=trial/"aperture/seams";
        const bool has_trial=fs::is_regular_file(trial_seams/"spherical-seam.png");
        std::ofstream outcome(logs/"floor-seam-geometry.json");
        require(bool(outcome),"Could not open floor seam geometry decision");
        bool applied=false;
        outcome<<"{\"candidate\":\""<<(has_trial ? "bearing-profile/full-proposal" : "selected_rig")<<"\",";
        try {
            const auto &geometry_seams=has_trial ? trial_seams : seams;
            const PanoramaRaster encoded(geometry_seams/"spherical-seam.png",coverage,4);
            const std::span rgba(encoded.bytes.get(),4*coverage.width*coverage.height);
            if (floor_seam_horizon) {
                const auto down=horizon_down(*floor_seam_horizon);
                if (const auto refined=verify_horizon(rgba,coverage.width,coverage.height,down,true))
                    floor_seam_horizon=refined;
            } else {
                floor_seam_horizon=verify_nominal_line_horizon(rgba,coverage.width,coverage.height);
            }
            if (floor_seam_horizon) {
                const auto chains=write_floor_seam_proposals(panorama::read_rgb8(geometry_seams/"seam-source-map.png"),rgba,
                    has_trial ? originals : std::span<const fs::path>(reference_images),has_trial ? trial : rig,
                    *floor_seam_horizon,logs/"floor-seam-geometry",
                    has_trial ? trial.parent_path()/"full-proposal-windows.csv" : fs::path{});
                std::string_view status="proposals_evaluated";
                if (floor_seam_recovery && has_trial && !registered_floor && !floor.selected_frame) {
                    const PanoramaRaster prior_raster(publish/publication.image,coverage,4);
                    bool incomplete=false;
                    for (std::size_t p=0;p<coverage.width*coverage.height;++p)
                        incomplete|=prior_raster.at(p)[3]!=255;
                    if (incomplete) {
                        status="recovery_candidates_refused";
                        const auto candidate=recover_floor_seams(originals,trial,rig,chains,logs/"floor-seam-recovery",audit_visible_duplicates);
                        if (candidate) {
                            const auto new_export=work.path/"recovered-export";
                            auto recovered=publish_recovered_floor(new_export,*candidate,originals,coverage,*floor_seam_horizon);
                            const auto saved=logs/"pre-floor-recovery-export";
                            fs::rename(publish,saved);
                            try {
                                fs::rename(new_export,publish);
                            } catch (...) {
                                fs::rename(saved,publish);
                                throw;
                            }
                            publication=std::move(recovered);
                            applied=true;
                            status="verified_recovery_selected";
                        }
                    } else {
                        status="prior_export_already_has_full_coverage";
                    }
                }
                outcome<<std::setprecision(17)<<"\"status\":\""<<status<<"\",\"pitch\":"
                       <<floor_seam_horizon->pitch<<",\"roll\":"<<floor_seam_horizon->roll
                       <<",\"evidence\":\"floor-seam-geometry/pairs.csv\"";
            } else {
                outcome<<"\"status\":\"no_verified_orientation\"";
            }
        } catch(const std::exception &error) {
            outcome<<"\"status\":\"no_replayable_proposal_evidence\"";
            std::cerr<<"Floor seam geometry candidate: "<<error.what()<<'\n';
        }
        outcome<<",\"applied_to_export\":"<<std::boolalpha<<applied<<"}\n";
        outcome.close();
        require(bool(outcome),"Could not record floor seam geometry decision");
    }
#if defined(PANORAMA_HAVE_MIXED_CALIBRATION) && defined(PANORAMA_HAVE_SPHERE_GAP)
    if (coverage_diagnostic && floor_seam_recovery && !publication.floor_seam_recovered &&
        !registered_floor && !floor.selected_frame && !geometry.centres) try {
        const auto calibrated=panorama::fisheye_cli::read_duplicate_audit_cameras(rig);
        require(calibrated.size()==reference_slots.size(),"Coverage retry source order differs from selected rig");
        panorama::fisheye_cli::MeasuredProjectionSources source_projections(originals.size());
        for (std::size_t i=0;i<calibrated.size();++i) {
            const auto slot=reference_slots[i];
            if (calibrated[i]) source_projections.at(slot)=
                panorama::fisheye_cli::MeasuredProjectionSource{originals[slot],*calibrated[i]};
        }
        publication.coverage_sources=std::move(source_projections);
    } catch (const std::exception& error) {
        std::cerr<<"Coverage retry calibration unavailable: "<<error.what()<<'\n';
    }
#endif
    const auto &selected=publication.image;
    const auto selected_status=publication.status;
    fs::rename(publish, out / "result");
    if (route_evidence) {
        route_evidence->image=selected;
        route_evidence->status=selected_status;
        route_evidence->native_supported_pairs=std::ranges::count_if(proof.original_pairs,
            [](const auto &pair){return pair.passed>0;});
        const auto area=coverage.width*coverage.height;
        const auto result=out/"result";
        const PanoramaRaster encoded(result/selected,coverage,4);
        for(std::size_t p=0;p<area;++p)
            route_evidence->opaque_pixels+=encoded.at(p)[3]==255;
        route_evidence->full_coverage=route_evidence->opaque_pixels==area;
        if(registered_floor && route_evidence->full_coverage) {
            route_evidence->registered_source=floor.preview_guide->original_frame;
            const PanoramaRaster direct(result/"panorama.png",coverage,4);
            const PanoramaRaster donor(result/(fs::path(selected).stem().string()+"-inferred.png"),coverage,3);
            std::size_t unproved=0;
            for(std::size_t p=0;p<area;++p)if(direct.at(p)[3]!=255) {
                const auto marked=std::all_of(donor.at(p),donor.at(p)+3,[](auto channel){return channel==255;});
                route_evidence->registered_holes+=marked;
                unproved+=!marked;
            }
            if(unproved)route_evidence->registered_holes=0;
            route_evidence->retained_safe_transitions=route_evidence->contour_review.has_value() ||
                (retained_registered_observed && display_transition && !display_transition->unresolved_after);
            route_evidence->verified_floor_overlay=whole && route_evidence->overlay_boundary_verified &&
                (!display_transition || !display_transition->unresolved_after);
        }
    } else if (print_result) {
        std::cout << selected_status << ' ' << (out / "result" / selected) << '\n';
    }
    return publication;
}
#ifdef PANORAMA_HAVE_MIXED_CALIBRATION
#ifdef PANORAMA_HAVE_SPHERE_GAP
struct CoveragePreservationAudit {
    std::size_t prior_opaque=0,unprojectable=0,retained=0,at_boundary=0,lost=0;
};

std::optional<CoveragePreservationAudit> check_partial_retry_coverage(const fs::path& mixed_result,
        const fs::path& retry_result,const panorama::fisheye_cli::MixedExportEvidence& mixed,
        const StitchPublication& retry,std::size_t width) {
    using panorama::fisheye_cli::MeasuredProjectionSource;
    if (mixed.coverage_sources.empty() || retry.coverage_sources.empty()) return std::nullopt;
    const Coverage grid{width,width/2};
    const PanoramaRaster prior(mixed_result/"panorama.png",grid,4);
    const PanoramaRaster next(retry_result/retry.image,grid,4);
    const PanoramaRaster owners(mixed_result/"source-map.png",grid,3);
    std::vector<const MeasuredProjectionSource*> peers(mixed.coverage_sources.size());
    for (std::size_t i=0;i<mixed.coverage_sources.size();++i) {
        if (!mixed.coverage_sources[i]) continue;
        const auto& original=mixed.coverage_sources[i]->original;
        const auto match=std::ranges::find_if(retry.coverage_sources,[&](const auto& source) {
            return source && source->original==original;
        });
        if (match!=retry.coverage_sources.end()) peers[i]=&**match;
    }
    const auto target_coordinate=[&](std::size_t p,std::size_t slot)->std::optional<panorama::Point2d> {
        if (slot>=peers.size() || !peers[slot]) return std::nullopt;
        const auto& source=mixed.coverage_sources[slot]->camera;
        const auto& target=peers[slot]->camera;
        const auto ray=panorama::equirectangular_direction({double(p%width),double(p/width)},width,grid.height);
        const auto native=source.native_coordinate(ray);
        if (!native || source.width!=target.width || source.height!=target.height) return std::nullopt;
        const auto direction=target.sensor.direction({(native->x+.5)*target.working_grid.width/target.width-.5,
                                                       (native->y+.5)*target.working_grid.height/target.height-.5});
        if (!direction) return std::nullopt;
        const auto& m=target.world_to_camera;
        const auto [x,y,z]=*direction;
        return panorama::equirectangular_coordinate({m[0]*x+m[3]*y+m[6]*z,
                                                       m[1]*x+m[4]*y+m[7]*z,
                                                       m[2]*x+m[5]*y+m[8]*z},width,grid.height);
    };
    const auto is_opaque=[&](std::ptrdiff_t x,std::ptrdiff_t y) {
        const auto w=std::ptrdiff_t(width),h=std::ptrdiff_t(grid.height);
        if (y<0) { y=-y-1; x+=w/2; }
        if (y>=h) { y=2*h-y-1; x+=w/2; }
        return next.at(std::size_t(y)*width+std::size_t((x%w+w)%w))[3]==255;
    };
    CoveragePreservationAudit audit;
    for (std::size_t p=0;p<width*grid.height;++p) {
        if (prior.at(p)[3]!=255) continue;
        ++audit.prior_opaque;
        const auto label=owners.at(p)[1];
        const auto mapped=label?target_coordinate(p,label-1):std::nullopt;
        if (!mapped) { ++audit.unprojectable; continue; }
        const auto x=std::lround(mapped->x),y=std::lround(mapped->y);
        if (is_opaque(x,y)) { ++audit.retained; continue; }
        // A continuous acquired sample can fall between encoded centres.
        bool near_coverage=false;
        for (int dy=-1;dy<=1;++dy) for (int dx=-1;dx<=1;++dx)
            near_coverage|=is_opaque(x+dx,y+dy);
        if (near_coverage) ++audit.at_boundary;
        else ++audit.lost;
    }
    return audit;
}
#endif

void write_automatic_export_evidence(const fs::path &result,std::span<const fs::path> originals,
                                     std::span<const std::string> input_hashes,std::span<char *const> arguments) {
    using panorama::fisheye_cli::file_sha256;
    (void)panorama::read_spherical_view_manifest(result);
    std::ifstream view(result/"spherical-view.txt");
    std::string version,selection;
    require(bool(view>>version>>selection),"Could not identify the selected PNG");
    std::vector<fs::path> files;
    for (const auto &entry:fs::directory_iterator(result))
        if (fs::is_regular_file(entry.symlink_status()) && entry.path().filename()!="export-evidence.json")
            files.push_back(entry.path().filename());
    std::ranges::sort(files);
    const auto contains=[&](const fs::path &file){return std::ranges::binary_search(files,file);};
    require(contains(selection+".png") && contains("export-report.json") && contains("export-coverage.png"),
            "Selected export is missing its PNG, report or coverage mask");

    const auto staged=result/".export-evidence.tmp";
    std::ofstream evidence(staged);
    require(bool(evidence),"Could not stage automatic export evidence");
    evidence<<"{\"schema\":\"panorama-export-evidence-v1\",\"image\":";
    write_json_text(evidence,selection+".png");
    if(contains("acceptance-review.json")) evidence<<",\"acceptance_review\":\"acceptance-review.json\"";
    evidence<<",\"inputs\":[";
    for (std::size_t i=0;i<originals.size();++i) {
        if (file_sha256(originals[i])!=input_hashes[i])
            throw std::runtime_error("Original changed during automatic export: "+originals[i].string());
        if (i) evidence<<',';
        evidence<<"{\"path\":";
        write_json_text(evidence,originals[i].string());
        evidence<<",\"sha256\":\""<<input_hashes[i]<<"\"}";
    }
    evidence<<"],\"arguments\":[";
    for (std::size_t i=0;i<arguments.size();++i) {
        if (i) evidence<<',';
        write_json_text(evidence,arguments[i]);
    }
    evidence<<"],\"files\":[";
    for (std::size_t i=0;i<files.size();++i) {
        if (i) evidence<<',';
        evidence<<"{\"name\":";
        write_json_text(evidence,files[i].string());
        evidence<<",\"sha256\":\""<<file_sha256(result/files[i])<<"\"}";
    }
    evidence<<"]}\n";
    evidence.close();
    require(bool(evidence),"Could not write automatic export evidence");
    fs::rename(staged,result/"export-evidence.json");
}

void stitch_auto_packed_jpeg(const fs::path &output,std::span<const fs::path> originals,std::size_t width,
                             bool ring_alignment,bool annular_overlap,bool postpone_result,bool local_reprojection,
                             bool coverage_diagnostic) {
    std::ofstream decision(output/"route-selection.json");
    require(bool(decision),"Could not open packed JPEG route report");
    std::string_view factory_limit;
    std::optional<std::array<int,2>> legacy_canvas;
    std::optional<std::array<int,2>> legacy_jpeg_canvas;
    try {
        panorama::fisheye_cli::stitch_factory_capture(output,originals.front(),width,
            /*measure_orientation*/true,/*constrain_edges*/true,/*search_relative_rim*/true,
            panorama::fisheye_cli::FactoryImuMode::automatic,/*review_seam_geometry*/true,
            /*automatic_plane*/false,/*allow_legacy_v1*/true,ring_alignment,/*factory_seam_repair*/postpone_result,local_reprojection,
            /*preserve_failed_observations*/coverage_diagnostic);
    } catch(const capture_calibration::MissingCameraTrailer &) {
        factory_limit="trailer_absent";
    } catch(const capture_calibration::LegacyCameraCalibration &legacy) {
        factory_limit="legacy_v1";
        legacy_canvas=legacy.canvas;
    } catch(const std::exception &error) {
        decision<<"{\"selected\":\"none\",\"attempted\":\"factory_packed_capture\",\"failure\":";
        write_json_text(decision,error.what());
        if (fs::is_regular_file(output/"logs/factory-inner-aperture.json"))
            decision<<",\"aperture_evidence\":\"logs/factory-inner-aperture.json\"";
        if (fs::is_regular_file(output/"logs/factory-v1-alignment.json"))
            decision<<",\"evidence\":\"logs/factory-v1-alignment.json\"";
        decision<<"}\n";
        throw;
    }

    if (factory_limit.empty()) {
        decision<<"{\"selected\":\"factory_packed_capture\"}\n";
        decision.close();
        require(bool(decision),"Could not record factory route selection");
        return;
    }

    const bool equirectangular_hint=factory_limit=="trailer_absent"
        && panorama::jpeg_declares_equirectangular(originals.front());
    std::string_view stage="sensor_intake";
    StitchPublication result;
    const auto write_factory_limit=[&]() {
        decision<<"\"factory\":";
        write_json_text(decision,factory_limit);
        if (legacy_canvas)
            decision<<",\"factory_canvas\":["<<(*legacy_canvas)[0]<<','<<(*legacy_canvas)[1]<<']';
        if (legacy_jpeg_canvas)
            decision<<",\"jpeg_canvas\":["<<(*legacy_jpeg_canvas)[0]<<','<<(*legacy_jpeg_canvas)[1]<<']';
        if (equirectangular_hint) {
            decision<<",\"declared_projection\":\"equirectangular\",\"projection_evidence\":\"jpeg_gpano_xmp\"";
            if (stage=="image_calibration_and_seams")
                decision<<",\"sensor_layout\":\"two_verified_circular_apertures\"";
        }
    };
    const auto write_failure=[&](const std::exception &error) {
        decision<<"{\"selected\":\"none\",\"attempted\":\"image_packed_capture\",";
        write_factory_limit();
        if(annular_overlap && stage=="image_calibration_and_seams")
            decision<<",\"overlap_log\":\"logs/calibration.log\"";
        decision<<",\"failure_stage\":";
        write_json_text(decision,stage);
        decision<<",\"original\":";
        write_json_text(decision,originals.front().string());
        decision<<",\"failure\":";
        write_json_text(decision,error.what());
        decision<<"}\n";
    };
    try {
        // The factory reader has only created its empty log directory at this point.
        require(fs::remove(output/"logs"),"Could not clear empty factory log directory");
        if (legacy_canvas) {
            std::array<int,2> decoded{};
            int channels=0;
            require(stbi_info(originals.front().string().c_str(),&decoded[0],&decoded[1],&channels),
                    "Cannot read JPEG dimensions for the legacy calibration record");
            if (decoded!=*legacy_canvas) {
                legacy_jpeg_canvas=decoded;
                // This path estimates optics from the recorded pixels. The
                // legacy reference canvas supplies only a layout check.
                require(decoded[0]>0 && decoded[1]>0 &&
                        std::uint64_t(decoded[0])*(*legacy_canvas)[1]==
                        std::uint64_t(decoded[1])*(*legacy_canvas)[0],
                        "Legacy calibration canvas has a different aspect ratio from the JPEG");
            }
        }
        const auto sensors=split_dual_fisheye(originals,output,annular_overlap,
                                             coverage_diagnostic && !equirectangular_hint);
        if (sensors.size()==1) {
            stage="single_original_lens";
            throw panorama::InsufficientLensPositions{};
        }
        stage="image_calibration_and_seams";
        result=stitch(output,sensors,/*preview_requested*/true,width,/*block_exposure*/false,/*export_requested*/true,/*keep_floor_registration*/false,
            /*opencv_sift*/true,/*coupled_seams*/false,/*verify_boundary_seams*/false,/*rectilinear*/false,
            /*search_relative_rim*/true,std::nullopt,/*ring_horizon_requested*/false,/*line_horizon_requested*/false,
            /*rectangular_insets*/false,/*rotation_bundle*/false,/*rectangular_regions*/false,/*bearing_profile*/false,
            /*encoded_split_seams*/false,/*guard_floor_tone*/false,/*native_floor_samples*/false,/*cut_floor_grid*/false,
            nullptr,/*dual_fisheye*/true,/*repair_sources*/false,/*guard_full_multiband*/false,
            /*saturated_tone*/false,/*full_bearing_review*/false,/*duplicate_review*/false,
            annular_overlap?DualOverlapMatcher::annular:DualOverlapMatcher::nearby,/*dual_optical_centres*/false,coverage_diagnostic,
            /*source_line_horizon*/false,/*aligned_tone*/false,nullptr,/*print_result*/false,
            /*wide_seams*/false,/*dual_seam_geometry*/true);
    } catch(const DualSensorLayoutUnverified &error) {
        if (coverage_diagnostic && factory_limit=="trailer_absent" && !equirectangular_hint &&
            stage=="sensor_intake" && panorama::has_pro2_capture_signature(originals.front())) {
            // A Pro 2 lens JPEG with a valid header may still be truncated.
            // Verify the payload before reporting a missing neighbour.
            try {
                std::ifstream jpeg(originals.front(),std::ios::binary);
                jpeg.seekg(-2,std::ios::end);
                require(jpeg && jpeg.get()==0xff && jpeg.get()==0xd9,
                        "Cannot verify the end of the individual sensor JPEG");
                const auto sensor=panorama::read_rgb8(originals.front(),panorama::maximum_resampling_source_pixels);
                if (sensor.width*3==sensor.height*4) {
                    stage="single_original_lens";
                    throw panorama::InsufficientLensPositions{};
                }
            } catch (const std::exception &failure) {
                write_failure(failure);
                throw;
            }
        }
        if (coverage_diagnostic && !equirectangular_hint && factory_limit=="trailer_absent" &&
            stage=="sensor_intake") {
            try {
                if (preserve_single_fisheye_view(originals.front(),output)) {
                    stage="single_original_lens";
                    throw panorama::InsufficientLensPositions{};
                }
            } catch (const std::exception& failure) {
                write_failure(failure);
                throw;
            }
        }
        if (!equirectangular_hint) {
            write_failure(error);
            throw;
        }
        constexpr std::string_view message="Input JPEG declares an equirectangular panorama in GPano XMP and has no verified two-sensor layout; provide the original sensor photographs";
        decision<<"{\"selected\":\"none\",\"failure_stage\":\"sensor_intake\","
                  "\"failure_reason\":\"already_equirectangular\",\"input_projection\":\"equirectangular\",";
        write_factory_limit();
        decision<<",\"original\":";
        write_json_text(decision,originals.front().string());
        decision<<",\"sensor_layout_failure\":";
        write_json_text(decision,error.what());
        decision<<",\"failure\":";
        write_json_text(decision,message);
        decision<<"}\n";
        decision.close();
        require(bool(decision),"Could not record equirectangular intake refusal");
        throw std::runtime_error(std::string(message));
    } catch(const std::exception &error) {
        write_failure(error);
        throw;
    }
    decision<<"{\"selected\":\"image_packed_capture\",";
    write_factory_limit();
    if(annular_overlap) {
        decision<<",\"overlap_policy\":\"cross_sector_annular_fallback\",\"overlap_log\":\"logs/calibration.log\"";
        if(fs::is_regular_file(output/"sensor-views/padding.json"))
            decision<<",\"padding_evidence\":\"sensor-views/padding.json\"";
    }
    decision<<",\"reason\":\"verified_dual_sensor_intake\",\"status\":";
    write_json_text(decision,result.status);
    decision<<",\"report\":\"result/export-report.json\",\"source_manifest\":\"dual-fisheye-input.csv\"}\n";
    decision.close();
    require(bool(decision),"Could not record image based packed JPEG route selection");
    if(!postpone_result)std::cout<<result.status<<' '<<(output/"result"/result.image)<<'\n';
}


std::string_view packed_insta360_evidence(const fs::path& file) {
    const auto extension=lowercase_extension(file);
    if(extension==".insp")return "insp_extension";
    if(extension!=".jpg"&&extension!=".jpeg")return {};
    try {
        const auto calibration=capture_calibration::read_insta360_calibration(file,true);
        int width=0,height=0,channels=0;
        if(!stbi_info(file.string().c_str(),&width,&height,&channels)||width<=0||height<=0 ||
           panorama::jpeg_declares_equirectangular(file))
            return {};
        const bool same_canvas=width==calibration.width&&height==calibration.height;
        const bool scaled_v6=calibration.lenses[0].v6_distortion.has_value()&&width%2==0&&width/2==height;
        if(same_canvas||scaled_v6)return "camera_trailer_and_jpeg_canvas";
    }catch(const std::runtime_error&) {
        // The metadata probe does not replace decoding and calibration of ordinary inputs.
    }
    return {};
}

void check_packed_capture_group(const fs::path& output,std::span<const fs::path> originals,
                                std::span<const std::string> input_hashes) {
    std::vector<std::string_view> evidence;
    evidence.reserve(originals.size());
    for(const auto& file:originals)evidence.push_back(packed_insta360_evidence(file));
    const auto first=std::ranges::find_if(evidence,[](std::string_view kind){return !kind.empty();});
    if(first==evidence.end())return;

    const auto index=std::size_t(first-evidence.begin());
    const auto message=originals[index].filename().string()+
        " is a packed INSP capture. Supply one packed capture or separate lens images for one panorama";
    std::ofstream response(output/"route-selection.json");
    require(bool(response),"Could not record packed capture group refusal");
    response<<"{\"selected\":\"none\",\"attempted\":\"packed_capture_group\","
              "\"failure_stage\":\"sensor_intake\",\"code\":\"packed_group_registration_unavailable\",\"failure\":";
    write_json_text(response,message);
    response<<",\"inputs\":[";
    for(std::size_t i=0;i<originals.size();++i){
        if(i)response<<',';
        response<<"{\"path\":";
        write_json_text(response,originals[i].string());
        response<<",\"sha256\":";
        write_json_text(response,input_hashes[i]);
        response<<",\"classification\":";
        write_json_text(response,evidence[i].empty()?"not_detected_as_packed":"packed_capture");
        if(!evidence[i].empty()){
            response<<",\"evidence\":";
            write_json_text(response,evidence[i]);
        }
        response<<'}';
    }
    response<<"]}\n";
    response.close();
    require(bool(response),"Could not write packed capture group refusal");
    throw std::runtime_error(message);
}

void stitch_auto_fisheye(const fs::path &output,std::span<const fs::path> originals,
                         std::span<const std::string> input_hashes,std::size_t width,bool ring_alignment,
                         bool keep_floor_registration,bool annular_overlap,bool postpone_packed_result,
                         bool recover_disconnected_reference,bool local_reprojection,bool sphere_gap_stage,bool rim_context_requested,
                         const fs::path& shifted_matcher,const fs::path& lama_model,bool review_colour_strips,
                         const fs::path& recovery_profile,const fs::path& recovery_matcher,bool bounded_calibration,
                         const fs::path& loop_matcher,bool projection_retry) {
    using panorama::fisheye_cli::MixedExportEvidence;
    if (originals.size()==1) {
        stitch_auto_packed_jpeg(output,originals,width,ring_alignment,annular_overlap,postpone_packed_result,
                                local_reprojection,/*coverage_diagnostic*/sphere_gap_stage);
        return;
    }
    check_packed_capture_group(output,originals,input_hashes);
    if (panorama::is_pro2_exposure_input(originals)) {
        std::ofstream report(output/"route-selection.json");
        require(bool(report),"Could not open automatic bracket route report");
        std::string_view stage="exposure_selection";
        std::size_t selected_count=0;
        std::vector<std::string> missing;
        StitchPublication published;
        bool used_recovery=false;
        bool mixed_fallback=false;
        std::vector<std::pair<fs::path,std::string>> attempts;
        const auto write_missing=[&] {
            if (missing.empty())
                return;
            report<<",\"missing_originals\":[";
            for (std::size_t i=0;i<missing.size();++i) {
                if (i)
                    report<<',';
                write_json_text(report,missing[i]);
            }
            report<<']';
        };
        const auto render=[&](const fs::path &destination,const panorama::DeviceExposureSelection &brackets,
                              bool replacement) {
            return stitch(destination,brackets.selected,/*preview_requested*/true,width,/*block_exposure*/false,
                   /*export_requested*/true,keep_floor_registration,/*opencv_sift*/true,/*coupled_seams*/false,
                   /*verify_boundary_seams*/false,/*rectilinear*/false,/*search_relative_rim*/true,
                   std::nullopt,/*ring_horizon_requested*/true,/*line_horizon_requested*/false,
                   /*rectangular_insets*/true,/*rotation_bundle*/false,/*rectangular_regions*/false,
                   /*bearing_profile*/false,/*encoded_split_seams*/false,/*guard_floor_tone*/false,
                   /*native_floor_samples*/false,/*cut_floor_grid*/false,&brackets,/*dual_fisheye*/false,
                   /*repair_sources*/false,/*guard_full_multiband*/false,/*saturated_tone*/false,
                   /*full_bearing_review*/false,/*duplicate_review*/replacement,DualOverlapMatcher::none,
                   /*dual_optical_centres*/false,/*coverage_diagnostic*/sphere_gap_stage,
                   /*source_line_horizon*/false,/*aligned_tone*/false,nullptr,/*print_result*/false,/*wide_seams*/true,
                   /*dual_seam_geometry*/false,/*floor_seam_geometry*/false,/*floor_seam_recovery*/false,
                   sphere_gap_stage && !brackets.missing_originals.empty());
        };
        const auto write_attempts=[&] {
            if (attempts.empty()) return;
            report<<",\"attempts\":[";
            for (std::size_t i=0;i<attempts.size();++i) {
                if (i) report<<',';
                const auto &[directory,decision]=attempts[i];
                report<<"{\"directory\":";
                write_json_text(report,directory.lexically_relative(output).generic_string());
                report<<",\"decision\":";
                write_json_text(report,decision);
                report<<'}';
            }
            report<<']';
        };
        try {
            std::vector<panorama::DeviceExposureSelection> recoveries;
            const auto policy=sphere_gap_stage ? panorama::IncompleteBracketPolicy::recover_available_lenses
                                               : panorama::IncompleteBracketPolicy::preserve_witnesses;
            const auto brackets=panorama::select_pro2_exposures(originals,true,policy,&recoveries);
            std::optional<unsigned> common;
            for (const auto& entry:brackets.exposures) {
                if (!entry.selected) continue;
                if (!common) common=entry.bracket;
                mixed_fallback|=*common!=entry.bracket;
            }
            selected_count=brackets.selected.size();
            missing=brackets.missing_originals;
            stage="stitching";
            if (recoveries.empty()) {
                published=render(output,brackets,false);
            } else {
                const auto candidates=output/"candidates";
                auto chosen=candidates/"common-exposure";
                fs::create_directories(chosen);
                std::string baseline_error;
                try {
                    published=render(chosen,brackets,false);
                    attempts.emplace_back(chosen,published.status);
                } catch(const std::exception &error) {
                    baseline_error=error.what();
                    attempts.emplace_back(chosen,baseline_error);
                }
                if (!published.verified_before_wide_review) {
                    for (const auto &recovery:recoveries) {
                        const auto directory=candidates/("primary-recovery-"+std::to_string(attempts.size()));
                        fs::create_directory(directory);
                        try {
                            const auto trial=render(directory,recovery,true);
                            attempts.emplace_back(directory,trial.status);
                            if (trial.verified_before_wide_review) {
                                chosen=directory;
                                published=trial;
                                used_recovery=true;
                                break;
                            }
                        } catch(const std::exception &error) {
                            attempts.emplace_back(directory,error.what());
                        }
                    }
                }
                if (!published.status)
                    throw std::runtime_error(baseline_error);
                fs::rename(chosen/"logs",output/"logs");
                fs::rename(chosen/"result",output/"result");
                fs::remove(chosen);
                for (auto &[directory,decision]:attempts)
                    if (directory==chosen) directory=output;
            }
        } catch(const std::exception &error) {
            report<<"{\"selected\":\"none\",\"attempted\":\"native_exposure_brackets\",\"originals\":"
                  <<originals.size()<<",\"failure_stage\":\""<<stage<<"\",\"failure\":";
            write_json_text(report,error.what());
            write_missing();
            write_attempts();
            report<<"}\n";
            throw;
        }
        report<<"{\"selected\":\"native_exposure_brackets\",\"reason\":";
        write_json_text(report,used_recovery ?
            (std::string_view(published.status)=="raster_and_seams_verified"
                ? "verified_primary_exposure_replacement" : "primary_exposure_replacement_needs_seam_review")
            : mixed_fallback ? "selected_available_exposures_no_common_bracket"
                             : "verified_single_pro2_capture_metadata");
        report<<",\"originals\":"<<originals.size()
              <<",\"selected_originals\":"<<selected_count<<",\"report\":\"result/export-report.json\"";
        write_missing();
        write_attempts();
        report<<"}\n";
        report.close();
        require(bool(report),"Could not record automatic bracket route selection");
        if (sphere_gap_stage && !missing.empty()) {
            std::cout<<"Пропущено JPEG в сериях экспозиций: "<<missing.size()
                     <<". Для совмещения выбрано ракурсов: "<<selected_count
                     <<". Список файлов: route-selection.json.\n";
            if (mixed_fallback)
                std::cout<<"Нет общей экспозиции. Источники выбраны отдельно по объективам. "
                            "Проверьте яркость на стыках.\n";
        }
        std::cout<<published.status<<' '<<(output/"result"/published.image)<<'\n';
        return;
    }
    const auto proposals=output/"candidates";
    const auto mixed_dir=proposals/"mixed";
    const auto legacy_dir=proposals/"floor";
    const auto reduced_dir=proposals/"floor-reduced";
    const auto recovery_dir=proposals/"floor-seam-recovery";
    fs::create_directories(mixed_dir);
    std::optional<MixedExportEvidence> mixed;
    std::vector<panorama::fisheye_cli::MixedSourceProblem> source_problems;
    std::vector<panorama::fisheye_cli::IndependentOriginal> original_observations;
    std::string mixed_error,legacy_error;
    bool mixed_geometry_unverified=false,legacy_geometry_unverified=false;
    bool bounded_rectangles=false;
    try {
        mixed=panorama::fisheye_cli::stitch_mixed_fisheye(mixed_dir,originals,width,/*review_geometry*/true,&source_problems,
                                                        &bounded_rectangles,recover_disconnected_reference,sphere_gap_stage,rim_context_requested,
                                                        sphere_gap_stage?&original_observations:nullptr,shifted_matcher,lama_model,review_colour_strips,
                                                        nullptr,bounded_calibration,loop_matcher,projection_retry);
    } catch(const std::exception &error) {
        mixed_error=error.what();
        mixed_geometry_unverified=dynamic_cast<const panorama::fisheye_cli::GeometryNotVerified*>(&error)!=nullptr;
    }
    // A missing surface can be registered from a separate photograph when
    // an input has yet to contribute an independently located aperture.
    const bool should_check_floor=!mixed || (mixed->opaque_pixels<mixed->total_pixels &&
                                             mixed->supported_apertures<originals.size());
    constexpr std::size_t floor_registration_width=2048;
    const auto registration_width=mixed?std::max(width,floor_registration_width):width;
    std::optional<FloorRouteEvidence> legacy;
    std::string_view floor_order;
    if(should_check_floor) {
        fs::create_directory(legacy_dir);
        try {
            FloorRouteEvidence evidence;
            const auto ordered=panorama::fisheye_cli::order_floor_registration_inputs(originals);
            floor_order=ordered.uses_exif_datetime?"exif_datetime_then_sha256":"sha256";
            stitch(legacy_dir,ordered.paths,/*preview_requested*/true,registration_width,/*block_exposure*/false,/*export_requested*/true,keep_floor_registration,
                   /*opencv_sift*/false,/*coupled_seams*/false,/*verify_boundary_seams*/false,/*rectilinear*/false,
                   /*search_relative_rim*/false,std::nullopt,/*ring_horizon_requested*/false,/*line_horizon_requested*/false,
                   /*rectangular_insets*/false,/*rotation_bundle*/false,/*rectangular_regions*/false,/*bearing_profile*/false,
                   /*encoded_split_seams*/false,/*guard_floor_tone*/true,/*native_floor_samples*/false,/*cut_floor_grid*/false,
                   nullptr,/*dual_fisheye*/false,/*repair_sources*/false,/*guard_full_multiband*/true,/*saturated_tone*/true,
                   /*full_bearing_review*/false,/*duplicate_review*/false,DualOverlapMatcher::none,/*dual_optical_centres*/false,
                   /*coverage_diagnostic*/sphere_gap_stage,/*source_line_horizon*/false,/*aligned_tone*/false,&evidence);
            legacy=std::move(evidence);
        } catch(const std::exception &error) {
            legacy_error=error.what();
            legacy_geometry_unverified=dynamic_cast<const panorama::fisheye_cli::GeometryNotVerified*>(&error)!=nullptr;
        }
    }
    const bool verified_gap_fill=legacy && legacy->full_coverage && legacy->registered_holes &&
        legacy->retained_safe_transitions;
    const bool verified_overlay=legacy && legacy->full_coverage && legacy->verified_floor_overlay;
    const bool verified_original_floor=verified_gap_fill || verified_overlay;
    std::string reduction_error;
    bool reduced=false;
    if(verified_original_floor && registration_width!=width) {
        try {
            require(legacy->registered_source.has_value(),"Missing reduced donor index");
            panorama::fisheye_cli::write_reduced_registered_floor(legacy_dir/"result",reduced_dir,legacy->image,
                width,*legacy->registered_source,legacy->horizon,legacy->reference_ranges);
            reduced=true;
        } catch(const std::exception &error) {
            reduction_error=error.what();
        }
    }
    const bool select_legacy=legacy && (verified_original_floor || !mixed) && reduction_error.empty();
    using SourceProblem=panorama::fisheye_cli::MixedSourceProblem;
    const auto source_reason=[](const SourceProblem &problem) {
        return problem.reason==SourceProblem::Reason::unconfirmed_geometry
            ? "unconfirmed_camera_geometry" : "unconfirmed_optical_aperture";
    };
    const bool unlocated_camera=std::ranges::any_of(source_problems,[](const SourceProblem &p) {
        return p.reason==SourceProblem::Reason::unconfirmed_geometry;
    });
    // A separately verified donor is already a valid explanation of the
    // missing area. Only try a new camera solution when the current routes
    // still lack coverage and the mixed fit lost a camera pose.
    const bool should_recover=!verified_original_floor && unlocated_camera &&
                              (!mixed || mixed->opaque_pixels<mixed->total_pixels);
    std::optional<StitchPublication> recovery;
    std::string recovery_error;
    if (should_recover) {
        try {
            require(fs::create_directory(recovery_dir),"Could not stage floor seam recovery");
            const auto ordered=panorama::fisheye_cli::order_floor_registration_inputs(originals);
            recovery=stitch(recovery_dir,ordered.paths,/*preview_requested*/true,width,/*block_exposure*/false,
                /*export_requested*/true,keep_floor_registration,/*opencv_sift*/true,/*coupled_seams*/true,/*verify_boundary_seams*/false,
                /*rectilinear*/false,/*search_relative_rim*/false,std::nullopt,
                /*ring_horizon_requested*/false,/*line_horizon_requested*/true,/*rectangular_insets*/false,
                /*rotation_bundle*/false,/*rectangular_regions*/false,/*bearing_profile*/true,
                /*encoded_split_seams*/false,/*guard_floor_tone*/false,/*native_floor_samples*/false,
                /*cut_floor_grid*/false,nullptr,/*dual_fisheye*/false,/*repair_sources*/false,
                /*guard_full_multiband*/false,/*saturated_tone*/false,/*full_bearing_review*/true,
                /*duplicate_review*/false,DualOverlapMatcher::none,/*dual_optical_centres*/false,
                /*coverage_diagnostic*/sphere_gap_stage,/*source_line_horizon*/false,/*aligned_tone*/false,
                nullptr,/*print_result*/false,/*wide_seams*/false,/*dual_seam_geometry*/false,
                /*floor_seam_geometry*/true,/*floor_seam_recovery*/true);
        } catch(const std::exception &error) {
            recovery_error=error.what();
        }
    }
    const bool complete_recovery=recovery && recovery->floor_seam_recovered;
    bool partial_recovery=false;
    std::optional<std::array<double,2>> measured_comparison;
#ifdef PANORAMA_HAVE_SPHERE_GAP
    bool coverage_audit_attempted=false;
    std::optional<CoveragePreservationAudit> coverage_audit;
    std::string coverage_audit_error;
    if(sphere_gap_stage && mixed && recovery && !select_legacy && !complete_recovery) {
        try {
            const auto prior=missing::measureSphereRoute(mixed_dir/"result",mixed_dir/"logs");
            const auto retry=missing::measureSphereRoute(recovery_dir/"result",recovery_dir/"logs");
            measured_comparison=std::array{prior.observedSolidAnglePct,retry.observedSolidAnglePct};
            // A wider opaque raster alone is not evidence that the extra camera was located.
            partial_recovery=retry.verifiedRigWithoutInference &&
                retry.observedSolidAnglePct>prior.observedSolidAnglePct;
        } catch(const std::exception &error) {
            recovery_error=error.what();
        }
        if (partial_recovery) {
            coverage_audit_attempted=true;
            try {
                coverage_audit=check_partial_retry_coverage(mixed_dir/"result",recovery_dir/"result",*mixed,*recovery,width);
                if (coverage_audit && coverage_audit->lost) partial_recovery=false;
            } catch (const std::exception& error) {
                coverage_audit_error=error.what();
            }
        }
    }
#endif
    const bool select_recovery=complete_recovery || partial_recovery;
    std::optional<FloorRouteEvidence> rectilinear;
    std::string rectilinear_error;
    bool rectilinear_geometry_unverified=false;
    const auto rectilinear_dir=proposals/"rectilinear-overlap";
    const bool try_rectilinear=!mixed && !select_legacy && !select_recovery && bounded_rectangles;
    if(try_rectilinear) {
        try {
            require(fs::create_directory(rectilinear_dir),"Could not stage rectilinear overlap check");
            FloorRouteEvidence evidence;
            stitch(rectilinear_dir,originals,/*preview_requested*/true,width,/*block_exposure*/false,
                /*export_requested*/true,keep_floor_registration,/*opencv_sift*/true,
                /*coupled_seams*/false,/*verify_boundary_seams*/false,/*rectilinear*/true,
                /*search_relative_rim*/false,std::nullopt,/*ring_horizon_requested*/false,
                /*line_horizon_requested*/true,/*rectangular_insets*/false,/*rotation_bundle*/true,
                /*rectangular_regions*/true,/*bearing_profile*/false,/*encoded_split_seams*/false,
                /*guard_floor_tone*/false,/*native_floor_samples*/false,/*cut_floor_grid*/false,
                nullptr,/*dual_fisheye*/false,/*repair_sources*/false,/*guard_full_multiband*/false,
                /*saturated_tone*/false,/*full_bearing_review*/false,/*duplicate_review*/false,
                DualOverlapMatcher::none,/*dual_optical_centres*/false,/*coverage_diagnostic*/sphere_gap_stage,
                /*source_line_horizon*/false,/*aligned_tone*/false,&evidence,/*print_result*/false);
            if(!evidence.native_supported_pairs || !evidence.opaque_pixels)
                throw panorama::fisheye_cli::GeometryNotVerified("Rectilinear candidate has no independently supported native overlap");
            rectilinear=std::move(evidence);
        } catch(const std::exception &error) {
            rectilinear_error=error.what();
            rectilinear_geometry_unverified=dynamic_cast<const panorama::fisheye_cli::GeometryNotVerified*>(&error)!=nullptr;
        }
    }
    const std::string_view selected=partial_recovery?"measured_partial_retry":select_recovery?"floor_seam_recovery":
        select_legacy?"floor":mixed?"mixed":rectilinear?"rectilinear_overlap":"none";
    const std::string_view reason=partial_recovery?"larger_measured_coverage_with_verified_surviving_rig":
        complete_recovery?"complete_acquired_sphere_with_verified_reprojection":select_legacy
        ? verified_overlay?"registered_original_floor_replaced_obstruction"
          : verified_gap_fill?"registered_original_floor_completed_coverage":"available_verified_route"
        : rectilinear?"rectangular_apertures_with_native_overlap"
        : !mixed?"no_verified_route"
        : !reduction_error.empty()?"could_not_reduce_verified_floor"
        : should_check_floor?"no_verified_original_floor"
        : mixed->opaque_pixels==mixed->total_pixels?"mixed_full_coverage":"no_unplaced_source_for_floor_registration";
    std::ofstream report(output/"route-selection.json");
    report<<"{\"selected\":";
    write_json_text(report,selected);
    report<<",\"reason\":";
    write_json_text(report,reason);
    if(selected=="mixed" && fs::is_regular_file(mixed_dir/"result/coverage-diagnosis.json"))
        report<<",\"coverage_diagnosis\":\"result/coverage-diagnosis.json\"";
    report<<",\"mixed\":{";
    if(mixed)
        report<<"\"opaque_pixels\":"<<mixed->opaque_pixels<<",\"total_pixels\":"<<mixed->total_pixels
              <<",\"supported_apertures\":"<<mixed->supported_apertures;
    else {
        report<<"\"failure\":";
        write_json_text(report,mixed_error);
    }
    report<<"},\"floor\":{\"attempted\":"<<std::boolalpha<<should_check_floor;
    if(!floor_order.empty()) {
        report<<",\"source_order\":";
        write_json_text(report,floor_order);
    }
    if(legacy)
        report<<",\"opaque_pixels\":"<<legacy->opaque_pixels
              <<",\"registered_holes\":"<<legacy->registered_holes
              <<",\"retained_safe_transitions\":"<<legacy->retained_safe_transitions
              <<",\"verified_floor_overlay\":"<<legacy->verified_floor_overlay;
    else if(should_check_floor) {
        report<<",\"failure\":";
        write_json_text(report,legacy_error);
    }
    if(should_check_floor && registration_width!=width) {
        report<<",\"registration_width\":"<<registration_width<<",\"requested_width\":"<<width
              <<",\"reduced\":"<<reduced;
        if(reduced)report<<",\"selected_opaque_pixels\":"<<width*(width/2);
        if(!reduction_error.empty()) {
            report<<",\"reduction_failure\":";
            write_json_text(report,reduction_error);
        }
    }
    report<<'}';
    if (should_recover) {
        const auto geometry=recovery_dir/"logs/floor-seam-geometry.json";
        const auto evidence=select_recovery ? fs::path("logs") : fs::path("candidates/floor-seam-recovery/logs");
        report<<",\"floor_seam_recovery\":{\"status\":";
        write_json_text(report,partial_recovery?"selected_measured_partial":select_recovery?"selected":
            recovery?"retained_prior_route":"unavailable");
        if (measured_comparison)
            report<<",\"mixed_observed_solid_angle_pct\":"<<(*measured_comparison)[0]
                  <<",\"retry_observed_solid_angle_pct\":"<<(*measured_comparison)[1];
#ifdef PANORAMA_HAVE_SPHERE_GAP
        if (coverage_audit_attempted) {
            report<<",\"prior_source_preservation\":{\"status\":";
            const auto audit_status=coverage_audit ? (coverage_audit->lost ? "observed_loss_detected" :
                coverage_audit->unprojectable ? "partial_projection_only" : "no_loss_beyond_boundary") : "not_verified";
            write_json_text(report,audit_status);
            if (coverage_audit) {
                report<<",\"method\":\"same_original_sensor_coordinate\""
                      <<",\"prior_opaque\":"<<coverage_audit->prior_opaque
                      <<",\"unprojectable\":"<<coverage_audit->unprojectable
                      <<",\"retained\":"<<coverage_audit->retained
                      <<",\"within_one_pixel_of_coverage\":"<<coverage_audit->at_boundary
                      <<",\"lost_beyond_boundary\":"<<coverage_audit->lost;
            }
            if (!coverage_audit_error.empty()) {
                report<<",\"error\":";
                write_json_text(report,coverage_audit_error);
            }
            report<<'}';
        }
#endif
        if (fs::is_regular_file(geometry)) {
            report<<",\"decision\":";
            write_json_text(report,(evidence/geometry.filename()).generic_string());
        }
        if (fs::is_regular_file(recovery_dir/"logs/floor-seam-recovery/attempts.csv")) {
            report<<",\"attempts\":";
            write_json_text(report,(evidence/"floor-seam-recovery/attempts.csv").generic_string());
        }
        if (!recovery_error.empty()) {
            report<<",\"failure\":";
            write_json_text(report,recovery_error);
        }
        report<<'}';
    }
    if(try_rectilinear) {
        report<<",\"rectilinear_overlap\":{\"attempted\":true";
        if(rectilinear) {
            report<<",\"opaque_pixels\":"<<rectilinear->opaque_pixels
                  <<",\"native_supported_pairs\":"<<rectilinear->native_supported_pairs;
        } else {
            report<<",\"failure\":";
            write_json_text(report,rectilinear_error);
        }
        report<<'}';
    }
    const bool mixed_is_evidence_only=select_recovery||rectilinear.has_value();
    if ((!select_legacy || select_recovery) && !source_problems.empty()) {
        report<<(mixed_is_evidence_only?",\"mixed_source_problems\":[":",\"source_problems\":[");
        for (std::size_t i=0;i<source_problems.size();++i) {
            if (i)
                report<<',';
            const auto &problem=source_problems[i];
            report<<"{\"original\":";
            write_json_text(report,problem.original.string());
            report<<",\"reason\":";
            write_json_text(report,source_reason(problem));
            report<<'}';
        }
        report<<(mixed_is_evidence_only?"],\"mixed_source_problem_evidence\":":"],\"source_problem_evidence\":");
        const auto mixed_logs=mixed && !select_recovery?fs::path("logs"):fs::path("candidates/mixed/logs");
        write_json_text(report,(mixed_logs/"apertures.csv").generic_string());
        constexpr auto unlocated_pairs="calibration/unlocated-pairs.csv";
        if (unlocated_camera && fs::is_regular_file(mixed_dir/"logs"/unlocated_pairs)) {
            report<<",\"mixed_initial_radial_pair_evidence\":{\"pairs\":";
            write_json_text(report,(mixed_logs/unlocated_pairs).generic_string());
            report<<",\"source_manifest\":";
            write_json_text(report,(mixed_logs/"sources.csv").generic_string());
            report<<'}';
        }
    }
    report<<"}\n";
    report.close();
    require(bool(report),"Could not record the automatic fisheye decision");
    std::string profile_failure;
#ifdef PANORAMA_HAVE_PAIR_PROFILE
    if(selected=="none" && !recovery_profile.empty() && originals.size()==2 &&
       mixed_geometry_unverified && legacy_geometry_unverified && (!try_rectilinear || rectilinear_geometry_unverified)){
        const auto alternate=output/"candidates"/"profile-pair";
        const panorama::fisheye_cli::PairProfileRequest parameters{recovery_profile,recovery_matcher};
        try{
            require(fs::create_directory(alternate),"Cannot stage calibrated pair recovery");
            const auto measured=panorama::fisheye_cli::stitch_mixed_fisheye(alternate,originals,width,true,nullptr,nullptr,
                false,sphere_gap_stage,rim_context_requested,nullptr,{},lama_model,review_colour_strips,&parameters);
            if(measured.opaque_pixels==measured.total_pixels &&
               !panorama::fisheye_cli::profile_full_raster_supported(alternate/"result"))
                throw panorama::fisheye_cli::GeometryNotVerified("Complete profile-based raster still has unverified transitions or orientation");
            const auto prior=output/"route-before-profile.json",pending=output/"profile-route.pending";
            require(!fs::exists(output/"logs") && !fs::exists(output/"result") && !fs::exists(prior) &&
                    !fs::exists(pending),"Refusing to overwrite an existing profile publication");
            std::ofstream profile(pending);
            profile<<"{\"selected\":\"profile_pair\",\"reason\":\"supported_relative_camera_pair\","
                     "\"original_decision\":\"route-before-profile.json\",\"proof\":\"logs/profile-pair/report.json\","
                     "\"physical_up_certified_by_profile\":false,\"opaque_pixels\":"<<measured.opaque_pixels<<",\"total_pixels\":"<<measured.total_pixels<<"}\n";
            profile.close();require(bool(profile),"Cannot stage profile pair receipt");
            bool logsMoved=false,resultMoved=false,priorMoved=false;
            try{
                fs::rename(alternate/"logs",output/"logs");logsMoved=true;
                fs::rename(alternate/"result",output/"result");resultMoved=true;
                fs::rename(output/"route-selection.json",prior);priorMoved=true;
                fs::rename(pending,output/"route-selection.json");
            }catch(...){
                if(priorMoved)fs::rename(prior,output/"route-selection.json");
                if(resultMoved)fs::rename(output/"result",alternate/"result");
                if(logsMoved)fs::rename(output/"logs",alternate/"logs");
                std::error_code cleanup;fs::remove(pending,cleanup);throw;
            }
            std::cout<<"Относительное положение восстановлено по JPEG и отдельной калибровке объектива. "
                     <<"Проверенные направления сохранены отдельно от пропусков. Полная сфера этим не подтверждается.\n";
            return;
        }catch(const panorama::fisheye_cli::GeometryNotVerified& error){
            profile_failure=error.what();
            std::ofstream why(alternate/"refusal.txt");why<<profile_failure<<'\n';
        }
    }
#else
    (void)recovery_profile;(void)recovery_matcher;
#endif
    if(selected=="none") {
        std::ostringstream error;
        if(!profile_failure.empty())error<<"Calibrated pair: "<<profile_failure<<". ";
        error<<"Neither fisheye route produced measured overlap.";
        if (!source_problems.empty()) {
            const auto &problem=source_problems.front();
            error<<" First unresolved input ";
            write_json_text(error,problem.original.filename().string());
            error<<" ("<<source_reason(problem)<<").";
        }
        error<<" See route-selection.json and candidates.";
        if(mixed_geometry_unverified && legacy_geometry_unverified &&
           (!try_rectilinear || rectilinear_geometry_unverified)) {
            if (sphere_gap_stage && !original_observations.empty())
                preserve_unregistered_originals(output,original_observations,originals,input_hashes);
            throw panorama::fisheye_cli::GeometryNotVerified(error.str());
        }
        throw std::runtime_error(error.str());
    }
    const auto chosen=select_recovery?recovery_dir:select_legacy?(reduced?reduced_dir:legacy_dir):
        rectilinear?rectilinear_dir:mixed_dir;
    if(select_recovery || !reduced)fs::rename(chosen/"logs",output/"logs");
    fs::rename(chosen/"result",output/"result");
    const auto image=select_recovery?recovery->image:select_legacy?legacy->image:rectilinear?rectilinear->image:"panorama.png";
    const auto status=select_recovery?recovery->status:select_legacy?legacy->status:rectilinear?rectilinear->status.c_str():"review_required";
    std::cout<<status<<' '<<(output/"result"/image)<<'\n';
}
#endif

} // namespace

#ifdef PANORAMA_HAVE_MIXED_CALIBRATION
int panorama_kernel_entry(int argc, char **argv) try {
#else
int main(int argc, char **argv) try {
#endif
    bool preview_requested=false,block_exposure=false,export_requested=false,opencv_sift=false,coupled_seams=false;
    bool rectilinear=false,search_relative_rim=false,rectangular_insets=false,rotation_bundle=false;
    bool rectangular_regions=false,verify_boundary_seams=false;
    bool ring_horizon_requested=false,line_horizon_requested=false,exposure_brackets=false,common_exposure=false;
    bool source_line_horizon=false,floor_seam_geometry=false,floor_seam_recovery=false;
    bool dual_seam_geometry=false,subject_seams=false;
    bool dual_fisheye=false,factory_calibration=false,factory_edge_limits=false,factory_imu_horizon=false;
    bool factory_seam_geometry=false,factory_auto_plane=false,factory_ring_alignment=false,local_reprojection=false;
    std::optional<fs::path> device_reference;
    auto sphere_width=panorama::fisheye_cli::default_sphere_width;
    bool bearing_profile=false,encoded_split_seams=false,guard_floor_tone=false,native_floor_samples=false,cut_floor_grid=false;
    bool repair_sources=false,guard_full_multiband=false,saturated_tone=false,full_bearing_review=false;
    bool aligned_tone=false,mixed_calibration=false,auto_fisheye=false,annular_overlap=false,packed_seam_repair=false;
    bool duplicate_review=false,dual_overlap_sift=false,dual_neighbourhood_sift=false,dual_optical_centres=false;
    bool coverage_diagnostic=false,recover_disconnected_reference=false,sphere_gap_stage=false;
    bool sphere_gap_component_preview=false,structural_preview=false,optical_preview=false,rim_shape=false,loss_preview=false;
    bool layered_export=false,review_colour_strips=false,bounded_calibration=false,projection_retry=false;
    bool rim_context_requested=false;
    fs::path sphere_gap_lama_model,shifted_matcher,recovery_profile,recovery_matcher,loop_matcher;
    int destination=1;
    while (destination<argc) {
        const std::string_view option(argv[destination]);
        if (option=="--floor-preview")
            preview_requested=true;
        else if (option=="--export")
            export_requested=preview_requested=true;
        else if (option=="--coverage-diagnostic")
            coverage_diagnostic=true;
        else if (option=="--experiment-sphere-gap-stage")
            sphere_gap_stage=true;
        else if ((option=="--experiment-sphere-gap-lama" || option=="--experiment-sphere-gap-component-lama") &&
                 destination+1<argc) {
            const bool component=option=="--experiment-sphere-gap-component-lama";
            require(sphere_gap_lama_model.empty() || component==sphere_gap_component_preview,
                    "Choose one spherical LaMa mode");
            sphere_gap_stage=true;
            sphere_gap_component_preview=component;
            sphere_gap_lama_model=argv[++destination];
            require(!sphere_gap_lama_model.empty(),"Spherical LaMa requires a model file");
        }
        else if (option=="--experiment-shifted-donor-review" && destination+1<argc) {
            require(shifted_matcher.empty(),"Duplicate shifted donor model");
            shifted_matcher=argv[++destination];
            require(!shifted_matcher.empty() && fs::is_regular_file(shifted_matcher),"Expected a DISK + LightGlue ONNX file");
        }
        else if(option=="--experiment-lcp-pair" && destination+2<argc){
            require(recovery_profile.empty(),"Duplicate lens profile option");
            recovery_profile=argv[++destination];recovery_matcher=argv[++destination];
            require((fs::is_regular_file(recovery_profile)||fs::is_directory(recovery_profile))&&fs::is_regular_file(recovery_matcher),
                    "Expected a local LCP and a local feature matcher");
        }
        else if (option=="--experiment-loop-closure") {
            require(loop_matcher.empty() && destination+1<argc,"Expected one loop closure matcher");
            loop_matcher=argv[++destination];
            require(fs::is_regular_file(loop_matcher),"Expected a local DISK/LightGlue model for loop closure");
        }
        else if (option=="--experiment-projection-retry")
            projection_retry=true;
        else if (option=="--experiment-bounded-calibration")
            bounded_calibration=true;
        else if (option=="--experiment-loss-preview") {
            loss_preview=true;
            structural_preview=true;
        }
        else if (option=="--experiment-rim-shape")
            rim_shape=true;
        else if (option=="--experiment-optical-preview")
            optical_preview=true;
        else if (option=="--experiment-structural-preview")
            structural_preview=true;
        else if (option=="--experiment-gap-colour-strips")
            review_colour_strips=true;
        else if (option=="--experiment-layered-export") {
            layered_export=true;
            sphere_gap_stage=true;
        }
        else if (option=="--experiment-lama-rim-context")
            rim_context_requested=true;
        else if (option=="--experiment-opencv-sift")
            opencv_sift=true;
        else if (option=="--experiment-mixed-calibration")
            mixed_calibration=true;
        else if (option=="--experiment-auto-fisheye")
            auto_fisheye=true;
        else if (option=="--experiment-recover-camera-component")
            recover_disconnected_reference=true;
        else if (option=="--experiment-dual-fisheye")
            dual_fisheye=true;
        else if (option=="--experiment-dual-overlap-sift")
            dual_overlap_sift=true;
        else if (option=="--experiment-dual-neighbourhood-sift")
            dual_neighbourhood_sift=true;
        else if (option=="--experiment-dual-seam-geometry")
            dual_seam_geometry=true;
        else if (option=="--experiment-dual-optical-centres")
            dual_optical_centres=true;
        else if (option=="--experiment-factory-calibration")
            factory_calibration=true;
        else if (option=="--experiment-factory-edge-limits")
            factory_edge_limits=true;
        else if (option=="--experiment-factory-imu-horizon")
            factory_imu_horizon=true;
        else if (option=="--experiment-factory-seam-geometry")
            factory_seam_geometry=true;
        else if (option=="--experiment-factory-ring-alignment")
            factory_ring_alignment=true;
        else if (option=="--experiment-factory-local-reprojection")
            local_reprojection=true;
        else if (option=="--experiment-annular-overlap")
            annular_overlap=true;
        else if (option=="--experiment-packed-seam-repair")
            packed_seam_repair=true;
        else if (option=="--experiment-factory-auto-plane")
            factory_auto_plane=true;
        else if (option=="--experiment-bearing-profile")
            bearing_profile=true;
        else if (option=="--experiment-full-bearing-review")
            full_bearing_review=bearing_profile=true;
        else if (option=="--experiment-coupled-seams")
            coupled_seams=true;
        else if (option=="--experiment-boundary-seams")
            verify_boundary_seams=true;
        else if (option=="--experiment-encoded-split-seams")
            encoded_split_seams=true;
        else if (option=="--experiment-duplicate-review")
            duplicate_review=true;
        else if (option=="--experiment-source-repair")
            repair_sources=true;
        else if (option=="--experiment-subject-seams")
            subject_seams=true;
        else if (option=="--experiment-guarded-multiband")
            guard_full_multiband=true;
        else if (option=="--experiment-saturated-seam-tone")
            saturated_tone=true;
        else if (option=="--experiment-aligned-seam-tone")
            aligned_tone=true;
        else if (option=="--experiment-guard-floor-tone")
            guard_floor_tone=true;
        else if (option=="--experiment-native-floor-samples")
            native_floor_samples=true;
        else if (option=="--experiment-floor-grid-cut")
            cut_floor_grid=true;
        else if (option=="--experiment-rectilinear")
            rectilinear=true;
        else if (option=="--experiment-rotation-bundle")
            rotation_bundle=true;
        else if (option=="--experiment-rectangular-insets")
            rectangular_insets=true;
        else if (option=="--experiment-rectangular-regions")
            rectangular_regions=true;
        else if (option=="--experiment-exposure-brackets")
            exposure_brackets=true;
        else if (option=="--experiment-common-exposure")
            common_exposure=true;
        else if (option=="--experiment-relative-rim-search")
            search_relative_rim=true;
        else if (option=="--experiment-device-aperture" && destination+1<argc)
            device_reference=argv[++destination];
        else if (option=="--experiment-ring-horizon")
            ring_horizon_requested=true;
        else if (option=="--experiment-floor-seam-recovery") {
            floor_seam_recovery=floor_seam_geometry=full_bearing_review=bearing_profile=true;
            export_requested=preview_requested=opencv_sift=line_horizon_requested=coupled_seams=true;
        }
        else if (option=="--experiment-floor-seam-geometry")
            floor_seam_geometry=true;
        else if (option=="--experiment-line-horizon")
            line_horizon_requested=true;
        else if (option=="--experiment-source-line-horizon")
            source_line_horizon=true;
        else if (option=="--experiment-block-exposure")
            block_exposure=true;
        else if (option=="--sphere-width" && destination+1<argc)
            sphere_width=panorama::fisheye_cli::parse_sphere_width(argv[++destination]);
        else
            break;
        ++destination;
    }
    require(argc>=destination+2,
            "Usage: panorama_fisheye [--floor-preview|--export] [--coverage-diagnostic] [--experiment-sphere-gap-stage|--experiment-sphere-gap-lama MODEL.onnx|--experiment-sphere-gap-component-lama MODEL.onnx] [--experiment-layered-export] [--experiment-bounded-calibration] [--experiment-projection-retry] [--experiment-loss-preview] [--experiment-loop-closure MATCHER.onnx] [--experiment-structural-preview] [--experiment-optical-preview] [--experiment-rim-shape] [--experiment-lcp-pair PROFILE.lcp MATCHER.onnx] [--experiment-gap-colour-strips] [--experiment-shifted-donor-review MATCHER.onnx] [--experiment-lama-rim-context] [--experiment-block-exposure] [--experiment-opencv-sift] [--experiment-mixed-calibration|--experiment-auto-fisheye] [--experiment-recover-camera-component] [--experiment-dual-fisheye] [--experiment-dual-overlap-sift] [--experiment-dual-neighbourhood-sift] [--experiment-dual-seam-geometry] [--experiment-dual-optical-centres] [--experiment-factory-calibration] [--experiment-factory-edge-limits] [--experiment-factory-imu-horizon] [--experiment-factory-seam-geometry] [--experiment-factory-auto-plane] [--experiment-factory-ring-alignment] [--experiment-factory-local-reprojection] [--experiment-annular-overlap] [--experiment-packed-seam-repair] [--experiment-bearing-profile] [--experiment-full-bearing-review] [--experiment-floor-seam-geometry] [--experiment-floor-seam-recovery] [--experiment-coupled-seams] [--experiment-boundary-seams] [--experiment-encoded-split-seams] [--experiment-duplicate-review] [--experiment-guarded-multiband] [--experiment-saturated-seam-tone] [--experiment-aligned-seam-tone] [--experiment-guard-floor-tone] [--experiment-native-floor-samples] [--experiment-floor-grid-cut] [--experiment-rectilinear] [--experiment-rotation-bundle] [--experiment-rectangular-insets] [--experiment-rectangular-regions] [--experiment-exposure-brackets] [--experiment-common-exposure] [--experiment-relative-rim-search] [--experiment-device-aperture REFERENCE_JPEG_DIR] [--experiment-ring-horizon] [--experiment-line-horizon] [--experiment-source-line-horizon] [--sphere-width 1024|2048|3840] NEW_OUTPUT IMAGE_DIRECTORY | ORIGINALS...");
    require(!bearing_profile || (export_requested && opencv_sift && !rectilinear && !block_exposure),
            full_bearing_review
                ? "--experiment-full-bearing-review requires --export --experiment-opencv-sift with fisheye optics"
                : "--experiment-bearing-profile requires --export --experiment-opencv-sift with fisheye optics");
    require(!floor_seam_recovery || (!auto_fisheye && !mixed_calibration && !factory_calibration && !dual_fisheye),
            "--experiment-floor-seam-recovery needs original separate JPEGs and the fisheye export route");
    require(!floor_seam_geometry || (full_bearing_review && line_horizon_requested),
            "--experiment-floor-seam-geometry requires --experiment-full-bearing-review and --experiment-line-horizon");
#ifndef PANORAMA_HAVE_SPHERE_GAP
    require(!sphere_gap_stage,"--experiment-sphere-gap-stage needs PANORAMA_ENABLE_SPHERE_GAP_EXPERIMENT");
#endif
#ifndef PANORAMA_HAVE_SPHERE_GAP_MODEL
    require(sphere_gap_lama_model.empty(),"Spherical LaMa needs PANORAMA_SPHERE_GAP_ONNX_ROOT");
#endif
#ifndef PANORAMA_HAVE_SPHERE_GAP_MODEL
    require(shifted_matcher.empty(),"Shifted donor review needs PANORAMA_SPHERE_GAP_ONNX_ROOT");
#endif
#ifndef PANORAMA_HAVE_PAIR_PROFILE
    require(loop_matcher.empty(),"Loop closure requires the experimental sphere build with ONNX Runtime and pugixml");
    require(recovery_profile.empty(),"Pair recovery requires the experimental sphere build with ONNX Runtime and pugixml");
#endif
    require(recovery_profile.empty() || (auto_fisheye && layered_export),"Profile pair recovery requires auto fisheye and layered export");
    require(loop_matcher.empty() || (auto_fisheye && layered_export),
            "Loop closure requires auto fisheye and layered export");
    require(!projection_retry || (auto_fisheye && layered_export),
            "Projection retry requires auto fisheye and layered export");
    require(!bounded_calibration || (auto_fisheye && layered_export),
            "Bounded mixed calibration requires auto fisheye and layered export");
    require(!loss_preview || (auto_fisheye && layered_export && sphere_gap_component_preview),
            "Loss preview requires auto fisheye, layered export and a component LaMa preview model");
    require(!rim_shape || optical_preview,"Rim shape guidance requires --experiment-optical-preview");
    require(!optical_preview || (auto_fisheye && layered_export && sphere_gap_component_preview && rim_context_requested),
            "Optical preview requires auto fisheye, layered export, component LaMa and optical rim context");
    require(!structural_preview || (auto_fisheye && layered_export && sphere_gap_component_preview),
            "Structural preview requires auto fisheye, layered export and a component LaMa preview model");
    require(!review_colour_strips || (auto_fisheye && layered_export),"Colour strips require auto fisheye and layered export");
    require(shifted_matcher.empty() || (auto_fisheye && layered_export && sphere_gap_component_preview),
            "Shifted donor review requires auto fisheye, layered export and a component LaMa preview model");
    require(!sphere_gap_stage || (export_requested && !factory_calibration &&
                !floor_seam_recovery && !floor_seam_geometry && !subject_seams),
            "--experiment-sphere-gap-stage requires an export route with replayable source visibility");
    if (sphere_gap_stage && !auto_fisheye && !mixed_calibration) coverage_diagnostic=true;
    require(!coverage_diagnostic || (export_requested && !factory_calibration),
            "--coverage-diagnostic requires --export with measured optical apertures");
    require(!block_exposure || preview_requested,"--experiment-block-exposure requires --floor-preview");
    require(!opencv_sift || export_requested,"--experiment-opencv-sift requires --export");
    require(!rectilinear || export_requested,"--experiment-rectilinear requires --export");
    require(!rotation_bundle || (export_requested && rectilinear),
            "--experiment-rotation-bundle requires --export and --experiment-rectilinear");
    require(!rectangular_insets || export_requested,
            "--experiment-rectangular-insets requires --export");
    require(!rectangular_regions || (export_requested && rectilinear),
            "--experiment-rectangular-regions requires --export and --experiment-rectilinear");
    require(!exposure_brackets || (export_requested && !rectilinear),
            "--experiment-exposure-brackets requires a fisheye --export");
    require(!common_exposure || exposure_brackets,
            "--experiment-common-exposure requires --experiment-exposure-brackets");
    require(!search_relative_rim || export_requested,"--experiment-relative-rim-search requires --export");
    require(!device_reference || (export_requested && !rectilinear),
            "--experiment-device-aperture requires a fisheye --export");
    require(!ring_horizon_requested || device_reference.has_value() || exposure_brackets,
            "--experiment-ring-horizon requires device aperture evidence or exposure brackets");
    require(!coupled_seams || (export_requested && !block_exposure),
            "--experiment-coupled-seams requires --export without block exposure");
    require(!verify_boundary_seams || coupled_seams,
            "--experiment-boundary-seams requires --experiment-coupled-seams");
    require(!encoded_split_seams || export_requested,"--experiment-encoded-split-seams requires --export");
    require(!duplicate_review || export_requested,"--experiment-duplicate-review requires --export");
    require(!repair_sources || export_requested,"--experiment-source-repair requires --export");
    require(!guard_full_multiband || export_requested,"--experiment-guarded-multiband requires --export");
    require(!saturated_tone || export_requested,"--experiment-saturated-seam-tone requires --export");
    require(!aligned_tone || (export_requested && rectilinear),
            "--experiment-aligned-seam-tone requires --export --experiment-rectilinear");
    require(!guard_floor_tone || export_requested,"--experiment-guard-floor-tone requires --export");
    require(!native_floor_samples || export_requested,"--experiment-native-floor-samples requires --export");
    require(!cut_floor_grid || export_requested,"--experiment-floor-grid-cut requires --export");
    require(!line_horizon_requested || export_requested,"--experiment-line-horizon requires --export");
    require(!source_line_horizon || (export_requested && rectilinear),
            "--experiment-source-line-horizon requires --export --experiment-rectilinear");
    require(!dual_fisheye || (export_requested && !rectilinear && !exposure_brackets),
            "--experiment-dual-fisheye requires a fisheye --export without exposure brackets");
    require(!dual_seam_geometry || (dual_fisheye && !factory_calibration),
            "--experiment-dual-seam-geometry requires --export --experiment-dual-fisheye without factory calibration");
    require(!dual_optical_centres || (export_requested && !rectilinear && !factory_calibration && !bearing_profile && !exposure_brackets),
            "--experiment-dual-optical-centres requires export with a compatible fisheye pair");
    const auto dual_overlap=dual_neighbourhood_sift ? DualOverlapMatcher::nearby
        : dual_overlap_sift ? DualOverlapMatcher::full_ring
        : dual_optical_centres && dual_fisheye ? DualOverlapMatcher::recover : DualOverlapMatcher::none;
    require(dual_overlap==DualOverlapMatcher::none || (dual_fisheye && !factory_calibration),
            "Projected overlap matching requires the single-capture dual-fisheye review");
    require(!factory_edge_limits || factory_calibration,
            "--experiment-factory-edge-limits requires --experiment-factory-calibration");
    require(!factory_imu_horizon || factory_calibration,
            "--experiment-factory-imu-horizon requires --experiment-factory-calibration");
    require(!factory_seam_geometry || factory_calibration,
            "--experiment-factory-seam-geometry requires --experiment-factory-calibration");
    require(!factory_ring_alignment || ((factory_calibration || auto_fisheye) && !factory_auto_plane),
            "Ring alignment requires automatic or factory export and a separate plane trial");
    require(!local_reprojection || (auto_fisheye && export_requested && factory_ring_alignment &&
            !subject_seams && !packed_seam_repair),
            "Factory local reprojection requires a separate --export --experiment-auto-fisheye --experiment-factory-ring-alignment run");
#ifndef PANORAMA_HAVE_SUBJECT_SEAMS
    require(!local_reprojection,"Factory local reprojection requires OpenSSL and nlohmann_json");
#endif
    require(!recover_disconnected_reference || (auto_fisheye && export_requested),
            "--experiment-recover-camera-component requires --export --experiment-auto-fisheye");
    require(!layered_export || (auto_fisheye && export_requested),
            "--experiment-layered-export requires --export --experiment-auto-fisheye");
    require(!rim_context_requested || ((sphere_gap_component_preview || review_colour_strips) && (auto_fisheye || mixed_calibration)),
            "Rim context requires component LaMa preview with automatic or mixed calibration");
    require(!annular_overlap || (auto_fisheye && export_requested),
            "--experiment-annular-overlap requires --export --experiment-auto-fisheye");
    require(!packed_seam_repair || (annular_overlap && !subject_seams),
            "--experiment-packed-seam-repair requires --export --experiment-auto-fisheye --experiment-annular-overlap");
    require(!factory_auto_plane || factory_calibration,
            "--experiment-factory-auto-plane requires --experiment-factory-calibration");
#ifndef PANORAMA_HAVE_MIXED_CALIBRATION
    require(!(mixed_calibration || auto_fisheye),
            "Mixed and automatic calibration require an OpenSSL-enabled panorama_fisheye build");
#endif
    if (mixed_calibration || auto_fisheye) {
        require(export_requested,"Mixed and automatic calibration require --export");
        require(!(mixed_calibration && auto_fisheye),"Select one experimental calibration route");
        require(!(factory_calibration || dual_fisheye || dual_optical_centres || rectilinear || bearing_profile ||
                  block_exposure || exposure_brackets || device_reference || repair_sources || coupled_seams ||
                  encoded_split_seams || duplicate_review || saturated_tone || guard_floor_tone || native_floor_samples ||
                  cut_floor_grid || rectangular_insets || rectangular_regions || coverage_diagnostic ||
                  search_relative_rim || ring_horizon_requested),
                "Mixed calibration is a separate native JPEG export route");
    }
    if (factory_calibration) {
        require(export_requested, "--experiment-factory-calibration requires --export");
        require(!(opencv_sift || bearing_profile || block_exposure || coupled_seams || verify_boundary_seams ||
                  encoded_split_seams || duplicate_review || repair_sources || saturated_tone || guard_floor_tone || native_floor_samples ||
                  cut_floor_grid || rectilinear || rotation_bundle || rectangular_insets || rectangular_regions ||
                  exposure_brackets || common_exposure || device_reference ||
                  ring_horizon_requested),
                "Factory calibration accepts --export, --sphere-width, --experiment-dual-fisheye, "
                "--experiment-guarded-multiband, --experiment-line-horizon, --experiment-factory-edge-limits, "
                "--experiment-relative-rim-search, --experiment-factory-imu-horizon and "
                "--experiment-factory-seam-geometry or --experiment-factory-auto-plane");
    }
    require(!subject_seams || (export_requested && !factory_calibration && !mixed_calibration && !dual_fisheye),
            "--experiment-subject-seams needs a separate-photo export or --experiment-auto-fisheye");
#ifndef PANORAMA_HAVE_SUBJECT_SEAMS
    require(!subject_seams&&!packed_seam_repair,"Seam refinement requires OpenSSL and nlohmann_json in the OpenCV build");
#endif
    const auto requested=fs::absolute(argv[destination]).lexically_normal();
    const auto output=layered_export?requested/"intermediate":requested;
    if (export_requested) {
        require(fs::create_directory(requested),"Output directory already exists");
        if(layered_export) require(fs::create_directory(output),"Could not stage intermediate composition");
    }
    const bool allows_single_capture=dual_fisheye || factory_calibration || auto_fisheye;
    const std::size_t minimum_inputs=allows_single_capture?1:2;
    std::optional<std::size_t> insufficient_input_count;
    try {
        auto images=collect_images(std::span(argv+destination+1,std::size_t(argc-destination-1)),
                                   factory_calibration || auto_fisheye);
        if (images.size()<minimum_inputs) {
            insufficient_input_count=images.size();
            throw std::runtime_error(allows_single_capture?
                "Dual-fisheye input requires at least one JPEG capture containing both views":
                "At least two originals are required");
        }
        require(!local_reprojection || images.size()==1,
                "Factory local reprojection requires one original dual-fisheye JPEG");
        require(!packed_seam_repair||images.size()==1,"Packed seam repair requires one original dual-fisheye JPEG");
        if(packed_seam_repair) {
            const auto extension=lowercase_extension(images.front());
            require(extension==".jpg"||extension==".jpeg"||extension==".insp",
                    "Packed seam repair requires an original JPEG or INSP");
        }
#ifdef PANORAMA_HAVE_MIXED_CALIBRATION
        std::vector<std::string> input_hashes;
        if(auto_fisheye || subject_seams)
            for(const auto& image:images)input_hashes.push_back(panorama::fisheye_cli::file_sha256(image));
        const auto finish_export=[&]{
            std::string refinement_status;
            try{
#ifdef PANORAMA_HAVE_SUBJECT_SEAMS
                if(subject_seams){
                    write_automatic_export_evidence(output/"result",images,input_hashes,std::span(argv,std::size_t(argc)));
                    refinement_status=panorama::fisheye_cli::refine_subject_seams(output,images);
                }
                if(packed_seam_repair&&!fs::is_regular_file(output/"result/factory-seam-transfer.json")){
                    write_automatic_export_evidence(output/"result",images,input_hashes,std::span(argv,std::size_t(argc)));
                    const auto packed_status=panorama::fisheye_cli::refine_packed_seams(output,images.front());
                    if(fs::is_regular_file(output/"dual-fisheye-input.csv"))refinement_status=packed_status;
                }
                if(auto_fisheye) panorama::fisheye_cli::write_factory_acceptance_review(output);
#endif
                write_automatic_export_evidence(output/"result",images,input_hashes,std::span(argv,std::size_t(argc)));
            }catch(...){
                if(fs::exists(output/"result"))fs::rename(output/"result",output/"unbound-result");
                throw;
            }
            if(!refinement_status.empty())
                std::cout<<refinement_status<<' '<<(output/"result"/selected_image_name(output/"result"))<<'\n';
        };
        if (auto_fisheye) {
            stitch_auto_fisheye(output,images,input_hashes,sphere_width,factory_ring_alignment,subject_seams,annular_overlap,
                                packed_seam_repair,recover_disconnected_reference,local_reprojection,sphere_gap_stage,rim_context_requested,
                                shifted_matcher,sphere_gap_lama_model,review_colour_strips,recovery_profile,recovery_matcher,
                                bounded_calibration,loop_matcher,projection_retry);
            finish_export(); // Seal the measured projection before synthesis can read it.
            if (sphere_gap_stage) attempt_sphere_gap_stage(output,sphere_gap_lama_model,sphere_gap_component_preview,
                                                          layered_export?requested/"result":fs::path{},review_colour_strips,structural_preview,optical_preview,rim_shape,loss_preview);
            return 0;
        }
        if (mixed_calibration) {
            panorama::fisheye_cli::stitch_mixed_fisheye(output,images,sphere_width,
                /*review_geometry*/false,nullptr,nullptr,/*recover_disconnected_reference*/false,sphere_gap_stage,rim_context_requested);
            if (sphere_gap_stage) attempt_sphere_gap_stage(output,sphere_gap_lama_model,sphere_gap_component_preview);
            std::cout<<"review_required "<<(output/"result"/"panorama.png")<<'\n';
            return 0;
        }
#endif
        if (factory_calibration) {
            require(images.size()==1, "Factory calibration requires one JPEG containing a simultaneous pair of lens views");
            try {
                using panorama::fisheye_cli::FactoryImuMode;
                panorama::fisheye_cli::stitch_factory_capture(output,images.front(),sphere_width,line_horizon_requested,
                                                               factory_edge_limits,search_relative_rim,
                                                               factory_imu_horizon?FactoryImuMode::requested:FactoryImuMode::off,
                                                               factory_seam_geometry,factory_auto_plane,false,factory_ring_alignment);
            } catch (const std::exception &error) {
                throw std::runtime_error(images.front().filename().string()+": "+error.what());
            }
            return 0;
        }
        require(!dual_seam_geometry || images.size()==1,
                "Dual seam geometry requires one JPEG containing both sensor views");
        require(dual_overlap==DualOverlapMatcher::none || images.size()==1,
                "Projected overlap is defined for one simultaneously recorded lens pair");
        if (dual_fisheye)
            images=split_dual_fisheye(images,output);
        require(!dual_optical_centres || images.size()==2,
                "Separate optical centres require exactly two acquired lens images");
        const auto exposures=exposure_brackets
            ? std::optional(panorama::select_pro2_exposures(images,common_exposure,
                sphere_gap_stage?panorama::IncompleteBracketPolicy::surviving_lenses_only:
                                 panorama::IncompleteBracketPolicy::reject)) : std::nullopt;
        const auto &selected=exposures ? exposures->selected : images;
        opencv_sift=opencv_sift || dual_fisheye || dual_optical_centres || rotation_bundle ||
                    selected.size()>panorama::default_fisheye_source_limit;
        if (!export_requested)
            require(fs::create_directory(output),"Output directory already exists");
        stitch(output,selected,preview_requested,sphere_width,block_exposure,export_requested,subject_seams,opencv_sift,coupled_seams,verify_boundary_seams,
               rectilinear,search_relative_rim || exposure_brackets || dual_fisheye,device_reference,ring_horizon_requested,line_horizon_requested,
               rectangular_insets || exposure_brackets,rotation_bundle,rectangular_regions,bearing_profile,encoded_split_seams,guard_floor_tone,
               native_floor_samples || cut_floor_grid,cut_floor_grid,exposures ? &*exposures : nullptr,dual_fisheye,repair_sources,guard_full_multiband,saturated_tone,full_bearing_review,duplicate_review,dual_overlap,dual_optical_centres,coverage_diagnostic,source_line_horizon,aligned_tone,
               nullptr,!subject_seams,false,dual_seam_geometry,floor_seam_geometry,floor_seam_recovery,sphere_gap_stage);
#ifdef PANORAMA_HAVE_SUBJECT_SEAMS
        if(subject_seams)finish_export();
#endif
        if (sphere_gap_stage) attempt_sphere_gap_stage(output,sphere_gap_lama_model,sphere_gap_component_preview);
    } catch (const std::exception &error) {
        if (sphere_gap_stage) {
            std::ofstream gap(requested/"sphere-gap-error.json");
            const std::string_view evidence_prefix=layered_export?"intermediate/":"";
            const bool geometry_unverified=dynamic_cast<const panorama::fisheye_cli::GeometryNotVerified*>(&error)!=nullptr;
            const bool single_lens=dynamic_cast<const panorama::InsufficientLensPositions*>(&error)!=nullptr;
            const char *status=(insufficient_input_count || single_lens)?"refused_insufficient_input":
                geometry_unverified?"refused_geometry_unverified":"refused_processing_failed";
            const char *message=single_lens?
                "Остался только один ракурс. Нужен хотя бы ещё один перекрывающийся ракурс. Для полного круга нужны остальные направления.":
                insufficient_input_count?
                "Исходных кадров недостаточно даже для запуска выбранного режима. Надёжную панораму собрать нельзя.":
                geometry_unverified?
                "Не удалось надёжно совместить кадры. Покрытие неизвестно; это не доказывает нехватку фотографий.":
                "Обработка не завершилась. Достоверного экспорта нет; причина ошибки указана в поле cause.";
            gap<<"{\"status\":\""<<status
               <<"\",\"full_sphere_decision\":\"refused\",\"confirmed_opaque_solid_angle_pct\":null,\"reshoot_sectors\":[],\"message\":";
            write_json_text(gap,message);
            if (single_lens) {
                gap<<",\"available_lens_positions\":1,\"minimum_lens_positions\":2";
                if (fs::is_regular_file(output/"sensor-views/surviving-lens.json"))
                    gap<<",\"source_observations\":\""<<evidence_prefix<<"sensor-views/surviving-lens.json\"";
            }
            if (insufficient_input_count)
                gap<<",\"available_originals\":"<<*insufficient_input_count<<",\"minimum_inputs_for_route\":"<<minimum_inputs;
            const bool preserved=geometry_unverified && fs::is_regular_file(output/"unverified-source-observations/report.json");
            const bool separate_originals=geometry_unverified && fs::is_regular_file(output/"unregistered-originals/report.json");
            if(separate_originals)
                gap<<",\"source_observations\":\""<<evidence_prefix<<"unregistered-originals/report.json\"";
            else if(preserved)
                gap<<",\"source_observations\":\""<<evidence_prefix<<"unverified-source-observations/report.json\"";
            if(layered_export) gap<<",\"intermediate\":\"intermediate\",\"failure_record\":\"intermediate/failure.json\"";
            gap<<",\"cause\":";
            write_json_text(gap,error.what());
            gap<<"}\n";
            std::cerr<<message<<'\n';
            if(separate_originals)
                std::cerr<<"Исходные кадры перечислены в unregistered-originals/report.json. "
                            "Измеренные области даны в координатах каждого JPEG; направления на сфере неизвестны. "
                            "Проверьте перекрытие или добавьте связующий ракурс.\n";
            else if(preserved)
                std::cerr<<"Снятые области сохранены по отдельным объективам в unverified-source-observations. "
                            "Их взаимная ориентация не подтверждена.\n";
        }
        if (export_requested) {
            std::ofstream failed(output/"failure.json");
            failed<<"{\"status\":\"no_verified_export\",\"diagnostics\":"
                  <<(fs::is_directory(output/"logs") ? "\"logs\"" : "null");
            if (opencv_sift)
                failed<<",\"feature_provider\":\"opencv_sift\"";
            if (dual_neighbourhood_sift || dual_overlap==DualOverlapMatcher::recover)
                failed<<",\"overlap_matcher\":\""<<overlap_matcher_name(dual_overlap)<<'"';
            if (rectilinear)
                failed<<",\"lens_model\":\"rectilinear\"";
            if (mixed_calibration)
                failed<<",\"calibration_provider\":\"mixed_fisheye\"";
            if (auto_fisheye) {
                failed<<",\"calibration_provider\":\"automatic_fisheye\"";
                if(fs::is_regular_file(output/"route-selection.json"))
                    failed<<",\"route_selection\":\"route-selection.json\"";
            }
            if (factory_calibration)
                failed<<",\"calibration_provider\":\"capture_metadata_v3\"";
            if (search_relative_rim)
                failed<<",\"relative_rim_search\":true";
            if (fs::is_regular_file(output/"logs/dual-optical-centres/selection.json"))
                failed<<",\"dual_optical_centres\":\"logs/dual-optical-centres/selection.json\"";
            if (fs::is_regular_file(output/"logs/rotation-support.csv"))
                failed<<",\"rotation_support\":\"logs/rotation-support.csv\","
                        "\"rotation_sources\":\"logs/rotation-sources.csv\"";
            failed<<",\"reason\":";
            write_json_text(failed,error.what());
            failed<<"}\n";
        }
        throw;
    }
    return 0;
} catch (const std::exception &error) {
    std::cerr << "panorama_fisheye: " << error.what() << '\n';
    return 2;
}
