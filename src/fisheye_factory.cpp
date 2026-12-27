#include "fisheye_factory.hpp"
#include "fisheye_factory_geometry.hpp"
#include "fisheye_factory_orientation.hpp"
#include "fisheye_factory_plane.hpp"
#include "fisheye_factory_qoocam.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/fisheye_native_matching.hpp"
#include "panorama/fisheye_aperture.hpp"
#include "panorama/resampling.hpp"
#include "panorama/spherical_view_manifest.hpp"

#include <fstream>
#include <iomanip>
#include <ostream>

namespace panorama::fisheye_cli {
namespace {

namespace fs = std::filesystem;
using capture_calibration::Ray;
using detail::native_fisheye::linear_table;
using detail::native_fisheye::native_rgb;

void require(bool ready, const char *message) {
    if (!ready)
        throw std::runtime_error(message);
}

void finish(std::ofstream &output) {
    output.close();
    require(bool(output), "Could not finish factory calibration report");
}

struct Scratch {
    fs::path directory;
    ~Scratch() {
        std::error_code error;
        fs::remove_all(directory, error);
    }
};

FactoryCapture read_capture(const fs::path &file, bool search_relative_rim) {
    const auto qoocam = read_qoocam_calibration(file);
    const auto metadata = qoocam ? qoocam->optics : capture_calibration::read_v3(file);
    const auto packed = read_rgb8(file, maximum_resampling_source_pixels);
    require(packed.width == std::size_t(metadata.width) && packed.height == std::size_t(metadata.height),
            "Factory calibration canvas differs from the decoded JPEG");
    FactoryCapture capture{metadata, {}, {}, qoocam ? qoocam->camera : capture_calibration::world_to_camera(metadata),
                    rgb8_fingerprint(packed, maximum_resampling_source_pixels)};
    const auto w = packed.width/2, h = packed.height;
    for (std::size_t f = 0; f < capture.image.size(); ++f) {
        auto &view = capture.image[f];
        view = {w, h, std::vector<std::uint8_t>(3*w*h)};
        for (std::size_t y = 0; y < h; ++y)
            std::copy_n(packed.pixels.begin()+3*(packed.width*y+f*w), 3*w, view.pixels.begin()+3*w*y);
        const auto observed = measure_fisheye_aperture(view, true, search_relative_rim || qoocam.has_value());
        if (!observed.aperture)
            throw std::runtime_error("Optical aperture of factory sensor " + std::to_string(f) + " could not be verified");
        capture.aperture[f] = {w, h, observed.aperture};
    }
    return capture;
}

void write_input_review(const fs::path &logs, const fs::path &file, const FactoryCapture &capture) {
    std::ofstream optical(logs/"factory-calibration.csv"), originals(logs/"factory-input.csv");
    optical << "sensor,lens_type,xi,fx,fy,cx,cy,k1,k2,k3,p1,p2,tx,ty,tz,world_to_camera_r00,"
               "world_to_camera_r01,world_to_camera_r02,world_to_camera_r10,world_to_camera_r11,"
               "world_to_camera_r12,world_to_camera_r20,world_to_camera_r21,world_to_camera_r22\n"
            << std::setprecision(17);
    originals << "original,packed_width,packed_height,rgb_fingerprint\n\"";
    for (char c : file.string()) {
        if (c == '"')
            originals << '"';
        originals << c;
    }
    originals << "\"," << capture.calibration.width << ',' << capture.calibration.height << ','
              << capture.fingerprint << '\n';
    for (std::size_t f = 0; f < capture.image.size(); ++f) {
        const auto &lens = capture.calibration.lenses[f];
        optical << f << ',' << lens.type << ',' << lens.xi << ',' << lens.fx << ',' << lens.fy
                << ',' << lens.cx << ',' << lens.cy;
        for (auto coefficient : lens.radial) optical << ',' << coefficient;
        for (auto coefficient : lens.tangential) optical << ',' << coefficient;
        for (auto offset : lens.translation) optical << ',' << offset;
        for (auto value : capture.camera[f].val) optical << ',' << value;
        optical << '\n';
    }
    finish(optical);
    finish(originals);
}

void write_source_legend(const fs::path &directory, const FactoryCapture &capture) {
    std::ofstream legend(directory/"sources.csv");
    legend << "owner_green_code,source_sensor,x,y,width,height\n";
    for (std::size_t i = 0; i < capture.image.size(); ++i)
        legend << i+1 << ',' << i << ',' << i*capture.image[i].width << ",0,"
               << capture.image[i].width << ',' << capture.image[i].height << '\n';
    finish(legend);
}

} // namespace

void stitch_factory_capture(const PipelineStreams &streams, const fs::path &output, const fs::path &file, std::size_t sphere_width,
                            bool measure_orientation, bool constrain_edges, bool search_relative_rim, FactoryImuMode imu,
                            bool review_seam_geometry,bool automatic_plane) {
    require(supported_sphere_width(sphere_width), "Unsupported factory sphere width");
    const auto logs = output/"logs";
    require(fs::create_directory(logs), "Could not create factory logs");
    auto capture = read_capture(file,search_relative_rim);
    const bool qoocam=capture.calibration.lenses.front().angular_limit>0.;
    if (qoocam) {
        write_input_review(logs,file,capture);
        require(imu!=FactoryImuMode::requested && !automatic_plane,
                "QooCam capture does not have verified factory IMU or stereo baseline parameters");
        verify_qoocam_alignment(capture,logs);
        fs::rename(logs/"factory-calibration.csv",logs/"qoocam-initial-calibration.csv");
    }
    write_input_review(logs, file, capture);
    const auto linear = linear_table();
    const SphericalSourceSampler sample = [&](std::size_t f, std::size_t p, std::size_t width)
        -> std::optional<SphericalSourceSample> {
        const auto world = equirectangular_direction({double(p%width), double(p/width)}, width, width/2);
        const auto r = capture.camera[f]*Ray(world.x, world.y, world.z);
        const auto coord = capture_calibration::project(capture.calibration.lenses[f], r);
        if (!coord || !capture.aperture[f].contains_interpolation_taps({coord->x, coord->y}))
            return {};
        return SphericalSourceSample{native_rgb(capture.image[f], {coord->x, coord->y}, linear), 1.-r[2]};
    };
    SphericalCompositionConfig config;
    config.width = sphere_width;
    const auto composition = compose_spherical_samples(2, sample, config);
    require(composition.covered && composition.seam_edges,
            "Factory capture did not give a measured transition between the two lenses");

    const Scratch work{output/".factory-staging"};
    const auto staged = work.directory/"result";
    require(fs::create_directories(staged), "Could not stage factory export");
    const auto w = sphere_width, h = w/2, area = w*h;
    constexpr auto unobserved = std::numeric_limits<std::uint8_t>::max();
    RgbImage coverage{w,h,std::vector<std::uint8_t>(3*area)};
    auto source_map = coverage, review = coverage, aperture_count = coverage;
    for (std::size_t p = 0; p < area; ++p) {
        const auto who = composition.owner[p];
        const auto count = composition.coverage[p].count();
        require(bool(count) == (who != unobserved) && (who < 2 || who == unobserved),
                "Factory source map contradicts measured coverage");
        std::fill_n(coverage.pixels.begin()+3*p, 3, count ? 255 : 0);
        source_map.pixels[3*p+1] = count ? who+1 : 0;
        std::fill_n(aperture_count.pixels.begin()+3*p, 3, std::uint8_t(127*count));
        review.pixels[3*p] = count ? 0 : 255;
    }
    const auto direct = work.directory/"direct.png";
    write_coverage_png(direct, composition.rgb, coverage);
    const auto blend_dir = work.directory/"blend";
    auto audited = blend_factory_capture(streams.diagnostics, direct, blend_dir, source_map, composition, sample, constrain_edges);
    if (constrain_edges) {
        fs::copy_file(blend_dir/"full-multiband.json",logs/"factory-multiband.json");
        if (fs::is_regular_file(blend_dir/"direct-tone.json"))
            fs::copy_file(blend_dir/"direct-tone.json",logs/"factory-direct-tone.json");
    }
    const auto selected_image = audited.used_local_tone ? blend_dir/"direct-tone.png"
        : audited.used_multiband ? blend_dir/"transition-preview.png" : direct;
    fs::rename(selected_image, staged/"panorama.png");
    if (audited.used_local_tone)
        fs::rename(blend_dir/"direct-tone-mask.png",staged/"direct-tone-mask.png");

    std::optional<FactorySeamGeometry> geometry;
    if (review_seam_geometry || automatic_plane) {
        geometry=review_factory_seam_geometry(capture,staged/"panorama.png",source_map,nullptr,automatic_plane);
        require(geometry->aligned+geometry->displaced+geometry->unmeasured==composition.seam_edges &&
                geometry->wrap_edges==composition.wrap_seam_edges,
                "Factory seam geometry does not cover the selected owner transitions");
    }
    auto overlap=composition.overlaps;
    bool applied_plane=false;
    if (automatic_plane) {
        std::optional<FactoryPlaneExport> candidate;
        try {
            candidate=select_factory_plane(streams.diagnostics,capture,staged/"panorama.png",work.directory/"automatic-plane",
                logs,source_map,coverage,composition,audited,*geometry,constrain_edges);
        } catch (const std::exception &error) {
            std::ofstream diagnostic(logs/"factory-auto-plane-error.txt");
            diagnostic<<error.what()<<'\n';
            finish(diagnostic);
            std::ofstream reason(logs/"factory-auto-plane.json");
            reason<<"{\"status\":\"retained_reference\",\"reason\":\"plane_analysis_failed\"}\n";
            finish(reason);
        }
        if (candidate) {
            for (const auto *file:{"panorama.png","seam-geometry.csv","seam-geometry.png",
                                  "seam-geometry-additional.csv","seam-geometry-additional.png","factory-plane-motion.csv"})
                fs::rename(candidate->directory/file,staged/file);
            fs::remove(staged/"direct-tone-mask.png");
            const auto candidate_blend=candidate->directory/"blend";
            if (candidate->blend.used_local_tone)
                fs::rename(candidate_blend/"direct-tone-mask.png",staged/"direct-tone-mask.png");
            if (constrain_edges) {
                fs::copy_file(candidate_blend/"full-multiband.json",logs/"factory-multiband.json",
                              fs::copy_options::overwrite_existing);
                fs::remove(logs/"factory-direct-tone.json");
                if (fs::is_regular_file(candidate_blend/"direct-tone.json"))
                    fs::copy_file(candidate_blend/"direct-tone.json",logs/"factory-direct-tone.json");
            }
            overlap=candidate->overlap;
            aperture_count=std::move(candidate->aperture);
            audited=std::move(candidate->blend);
            geometry=std::move(candidate->geometry);
            applied_plane=true;
        }
    }
    const auto &selected=audited.selected;
    std::ofstream seam_lines(staged/"selected-seam-review.csv");
    seam_lines << "from,to,reason,linear_excess\n" << std::setprecision(17);
    const auto mark = [&](std::size_t a, std::size_t b, std::string_view reason, double excess) {
        require(a < area && b < area, "Factory seam witness is outside the published raster");
        review.pixels[3*a+1] = review.pixels[3*b+1] = 255;
        seam_lines << a << ',' << b << ',' << reason << ',' << excess << '\n';
    };
    for (const auto &edge : selected.residuals)
        if (!edge.subpixel_witness)
            mark(edge.from, edge.to, "colour_conflict", edge.after);
    for (const auto &[a,b] : selected.unmeasured_cross_edges)
        mark(a, b, "unmeasured_transition", -1.);
    finish(seam_lines);
    write_rgb_png(staged/"source-map.png", source_map);
    write_rgb_png(staged/"export-coverage.png", coverage);
    write_rgb_png(staged/"export-review.png", review);
    write_rgb_png(staged/"aperture-count.png", aperture_count);
    write_source_legend(staged, capture);
    write_spherical_view_manifest(staged, "panorama");
    FactoryOrientationAudit orientation{};
    const bool measure_gravity=imu!=FactoryImuMode::off && !qoocam;
    const bool report_imu_window=measure_gravity && imu==FactoryImuMode::automatic;
    if (measure_gravity) {
        capture_calibration::FactoryImuWindow window;
        const auto gravity=capture_calibration::read_capture_gravity(file,capture.calibration,
                                                                    report_imu_window?&window:nullptr);
        orientation=verify_factory_gravity(gravity,staged/"panorama.png",logs);
        if (report_imu_window) {
            std::ofstream motion(logs/"factory-imu-window.json");
            motion<<std::setprecision(17)<<"{\"status\":\""<<gravity.status<<"\",\"window_half_width_ms\":100"
                  <<",\"samples\":"<<window.samples;
            if (window.samples)
                motion<<",\"acceleration_outliers\":"<<window.acceleration_outliers
                      <<",\"acceleration_min_g\":"<<window.acceleration_min_g
                      <<",\"acceleration_p95_g\":"<<window.acceleration_p95_g
                      <<",\"acceleration_max_g\":"<<window.acceleration_max_g
                      <<",\"rate_p95_degrees_per_second\":"<<window.rate_p95_degrees_per_second;
            motion<<"}\n";
            finish(motion);
        }
    }
    const bool verify_visual_orientation=measure_orientation && !orientation.horizon;
    if (verify_visual_orientation)
        orientation=verify_factory_orientation(capture,staged/"panorama.png",source_map,logs);

    std::ofstream report(staged/"export-report.json");
    report << "{\"status\":\"review_required\",\"image\":\"panorama.png\",\"width\":" << w
           << ",\"height\":" << h << ",\"model\":\""
           << (qoocam?"qoocam_makernote_verified_rotation":
                        applied_plane?"capture_metadata_v3_observed_plane":"capture_metadata_v3_at_infinity") << '"'
           << ",\"image_manifest\":\"spherical-view.txt\",\"coverage_mask\":\"export-coverage.png\""
              ",\"review_mask\":\"export-review.png\",\"source_map_for_selected_image\":\"source-map.png\""
              ",\"source_legend\":\"sources.csv\",\"source_inventory\":\"../logs/factory-input.csv\""
              ",\"calibration\":\"../logs/factory-calibration.csv\",\"aperture_count\":\"aperture-count.png\""
              ",\"floor_mode\":\"no_insert\",\"floor_provenance\":{\"kind\":\"none\",\"clean_floor_verified\":false}";
    if (qoocam)
        report << ",\"sensor_alignment\":\"../logs/qoocam-alignment.json\""
                  ",\"sensor_alignment_windows\":\"../logs/qoocam-alignment-windows.csv\""
                  ",\"initial_calibration\":\"../logs/qoocam-initial-calibration.csv\"";
    if (orientation.horizon) {
        report << std::setprecision(17) << ",\"horizon\":{\"pitch\":" << orientation.horizon->pitch
               << ",\"roll\":" << orientation.horizon->roll
               << ",\"status\":\"signed_orientation_candidate\",\"source\":\"" << orientation.direction_cue << "\"}";
    } else {
        report << ",\"horizon\":{\"pitch\":0,\"roll\":0,\"status\":\"unverified\"}";
    }
    if (verify_visual_orientation)
        report << ",\"horizon_evidence\":\"../logs/factory-orientation.json\"";
    if (measure_gravity)
        report << ",\"imu_horizon_evidence\":\"../logs/factory-imu-horizon.json\"";
    if (report_imu_window)
        report << ",\"imu_window_evidence\":\"../logs/factory-imu-window.json\"";
    if (search_relative_rim)
        report << ",\"relative_rim_search\":true";
    if (automatic_plane)
        report<<",\"automatic_plane_decision\":\"../logs/factory-auto-plane.json\"";
    if (applied_plane)
        report<<",\"automatic_plane_motion\":\"factory-plane-motion.csv\"";
    report << ",\"geometry_review\":{\"status\":\"review_required\",\"kind\":\""
           << (qoocam?"heldout_rotation_remaining_parallax":
               applied_plane?"observed_angular_sector_local_plane":"unrefined_infinite_distance_model") << '"';
    if (geometry)
        report << ",\"seams\":{\"image\":\"panorama.png\",\"method\":\"bidirectional_native_patch_correlation\""
                  ",\"edges\":\"seam-geometry.csv\",\"mask\":\"seam-geometry.png\",\"aligned\":" << geometry->aligned
               << ",\"displaced\":" << geometry->displaced << ",\"unmeasured\":" << geometry->unmeasured
               << ",\"wrap_edges\":" << geometry->wrap_edges << ",\"comparison_sphere_width\":2048,"
                  "\"maximum_aligned_displacement_px\":2"
               << (automatic_plane?",\"additional_edges\":\"seam-geometry-additional.csv\","
                                    "\"additional_mask\":\"seam-geometry-additional.png\"}":"}");
    report << "},\"selected_seam_review\":{\"edges\":\"selected-seam-review.csv\",\"measured_source_edges\":"
           << selected.measured_cross_edges << ",\"before_conflicts\":" << audited.direct_conflicts
           << ",\"initial_blend_conflicts\":";
    if (audited.initial_blend_conflicts)
        report << *audited.initial_blend_conflicts;
    else
        report << "null";
    report << ",\"guarded_conflicts\":" << selected.conflicts_after
           << ",\"restored_centres\":" << audited.restored_centres
           << ",\"selected_unmeasured\":" << selected.unmeasured_cross_edges.size()
           << ",\"accepted_blend\":" << std::boolalpha << audited.used_multiband;
    if (constrain_edges) {
        report << ",\"edge_limited_conflicts\":";
        if (audited.limited_conflicts)
            report << *audited.limited_conflicts;
        else
            report << "null";
        report << ",\"edge_limits_selected\":" << audited.used_edge_limits
               << ",\"edge_limits_decision\":\"" << audited.edge_limits_decision << '"';
        if (audited.used_local_tone)
            report << ",\"local_tone_mask\":\"direct-tone-mask.png\""
                   << ",\"local_tone_evidence\":\"../logs/factory-direct-tone.json\"";
    }
    report << "},\"opaque_pixels\":" << composition.covered
           << ",\"transparent_pixels\":" << area-composition.covered
           << ",\"overlap_pixels\":" << overlap
           << ",\"seam_edges\":" << composition.seam_edges
           << ",\"wrap_seam_edges\":" << composition.wrap_seam_edges << "}\n";
    finish(report);
    fs::rename(staged, output/"result");
    streams.progress << "review_required " << output/"result/panorama.png" << '\n';
}

} // namespace panorama::fisheye_cli
