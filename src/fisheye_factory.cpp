#include "fisheye_factory.hpp"
#ifdef PANORAMA_HAVE_FACTORY_WALL
#include "opencv_dis_cpu.hpp"
#endif

#include "fisheye_factory_export_review.hpp"
#include "fisheye_factory_geometry.hpp"
#include "fisheye_factory_local_reprojection.hpp"
#include "fisheye_factory_reciprocal.hpp"
#include "fisheye_factory_orientation.hpp"
#include "fisheye_factory_plane.hpp"
#include "fisheye_factory_ring.hpp"
#include "fisheye_seam_neighbourhood.hpp"
#include "fisheye_factory_qoocam.hpp"
#include "fisheye_verification_error.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/fisheye_native_matching.hpp"
#include "panorama/fisheye_aperture.hpp"
#include "panorama/resampling.hpp"
#include "panorama/spherical_view_manifest.hpp"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <set>
#include <tuple>

namespace panorama::fisheye_cli {
SeamNeighbourhoodReview review_wide_factory_seams(const std::filesystem::path &directory,
    std::span<const std::uint8_t> png,const RgbImage &owners,std::span<const RgbImage* const> sources,
    const SeamSourceProjection &project,SeamNeighbourhoodGrid grid,std::vector<SeamLandmark> *landmarks);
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

FactoryCapture read_capture(const fs::path &file, bool search_relative_rim, bool allow_legacy_v1,
                            bool request_inner_disk,const fs::path &logs) {
    const auto qoocam = read_qoocam_calibration(file);
    auto metadata = qoocam ? qoocam->optics : capture_calibration::read_insta360_calibration(file,allow_legacy_v1);
    const bool v6=metadata.lenses.front().v6_distortion.has_value();
    const auto pixel_budget=(v6?2:1)*maximum_resampling_source_pixels;
    const auto packed = read_rgb8(file, pixel_budget);
    if(v6) {
        require(packed.height && packed.width%2==0 && packed.width/2==packed.height &&
                packed.height<=maximum_resampling_source_pixels/packed.height,
                "V6 capture requires two square views within the per-sensor JPEG budget");
        const auto scale=double(packed.height)/metadata.height;
        for(auto &lens:metadata.lenses) {
            lens.fx*=scale;
            lens.fy*=scale;
            lens.cx=(lens.cx+.5)*scale-.5;
            lens.cy=(lens.cy+.5)*scale-.5;
        }
        metadata.width=int(packed.width);
        metadata.height=int(packed.height);
    }
    require(packed.width == std::size_t(metadata.width) && packed.height == std::size_t(metadata.height),
            "Factory calibration canvas differs from the decoded JPEG");
    FactoryCapture capture{metadata, {}, {}, qoocam ? qoocam->camera : capture_calibration::world_to_camera(metadata),
                    rgb8_fingerprint(packed, pixel_budget)};
    const auto w = packed.width/2, h = packed.height;
    const bool allow_inner_disk=request_inner_disk && !qoocam && !v6 && !metadata.lenses[0].legacy_v1_polynomial;
    std::array<FisheyeApertureReview,2> rims;
    for (std::size_t f = 0; f < capture.image.size(); ++f) {
        auto &view = capture.image[f];
        view = {w, h, std::vector<std::uint8_t>(3*w*h)};
        for (std::size_t y = 0; y < h; ++y)
            std::copy_n(packed.pixels.begin()+3*(packed.width*y+f*w), 3*w, view.pixels.begin()+3*w*y);
        rims[f]=measure_fisheye_aperture(view,true,search_relative_rim || qoocam.has_value());
        if (!rims[f].aperture && !allow_inner_disk)
            throw std::runtime_error("Optical aperture of factory sensor " + std::to_string(f) + " could not be verified");
        capture.aperture[f]={w,h,rims[f].aperture};
    }
    for (std::size_t f=0;f<2;++f) {
        if (rims[f].aperture) continue;
        const auto peer=1-f;
        if (rims[peer].aperture) {
            const auto &other=*rims[peer].aperture;
            const auto &known=metadata.lenses[peer],&missing=metadata.lenses[f];
            const double central=other.usable_radius-std::hypot(other.centre.x-known.cx,other.centre.y-known.cy);
            const double cap=std::min(missing.fx/known.fx,missing.fy/known.fy)*central;
            capture.inner_disk=measure_factory_inner_disk(capture.image[f],rims[f],f,{missing.cx,missing.cy},cap);
            if (capture.inner_disk->disk) {
                // Rows already include the peer cap, native bounds and both hulls.
                capture.aperture[f].native_rows=capture.inner_disk->native_rows;
                continue;
            }
        } else {
            capture.inner_disk.emplace();
            capture.inner_disk->sensor=f;
            capture.inner_disk->decision="no_independently_measured_peer";
        }
        write_factory_inner_disk(logs/"factory-inner-aperture.json",*capture.inner_disk);
        throw std::runtime_error("Optical aperture of factory sensor " + std::to_string(f) + " could not be verified");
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

void write_v6_distortion(const fs::path &logs,const FactoryCapture &capture) {
    std::ofstream out(logs/"factory-v6-distortion.csv");
    out<<"sensor,k1,k2,k3,k4,k5,px_0,py_0,px_r2,py_r2,prism_x_r2,prism_y_r2,prism_x_r4,prism_y_r4\n"
       <<std::setprecision(17);
    for(std::size_t f=0;f<2;++f){
        out<<f;
        for(const auto coefficient:*capture.calibration.lenses[f].v6_distortion)out<<','<<coefficient;
        out<<'\n';
    }
    finish(out);
}

} // namespace

namespace {
struct RingExport {
    std::size_t aligned,displaced,colour_conflicts;
    std::optional<VerifiedHorizon> horizon;
    std::vector<std::array<double,3>> gains;
};

void write_independent_source_observations(const fs::path &output,const FactoryCapture &capture,std::size_t width) {
    // Measured samples from each lens in its own coordinate system. Never
    // use an unverified inter-lens transform or blend these separate views.
    const auto staging=output/".unverified-source-observations.pending";
    require(fs::create_directory(staging),"Could not stage independent source views");
    const Scratch pending{staging};
    std::ofstream manifest(pending.directory/"report.json");
    manifest<<"{\"status\":\"separate_acquired_lens_views\",\"coordinate_system\":\"independent_lens_axes\","
             <<"\"relative_alignment_verified\":false,\"physical_orientation_verified\":false,"
             <<"\"full_sphere\":false,\"synthetic_pixels\":0,\"views\":[";
    const auto linear=linear_table();
    const auto height=width/2;
    const auto area=width*height;
    bool wrote=false;
    for(std::size_t lens=0;lens<capture.image.size();++lens) {
        RgbImage rgb{width,height,std::vector<std::uint8_t>(3*area)},coverage=rgb;
        std::size_t covered=0;
        for(std::size_t p=0;p<area;++p) {
            const auto ray=equirectangular_direction({double(p%width),double(p/width)},width,height);
            const auto at=capture_calibration::project(capture.calibration.lenses[lens],{ray.x,ray.y,ray.z});
            if(!at || !capture.aperture[lens].contains_interpolation_taps({at->x,at->y}))
                continue;
            const auto colour=native_rgb(capture.image[lens],{at->x,at->y},linear);
            for(std::size_t c=0;c<colour.size();++c)
                rgb.pixels[3*p+c]=std::uint8_t(std::lround(255.*linear_to_srgb(std::clamp(colour[c],0.,1.))));
            std::fill_n(coverage.pixels.begin()+3*p,3,255);
            ++covered;
        }
        if(!covered)continue;
        const auto sensor="sensor-"+std::to_string(lens);
        write_coverage_png(pending.directory/(sensor+".png"),rgb,coverage);
        write_rgb_png(pending.directory/(sensor+"-coverage.png"),coverage);
        if(wrote)manifest<<',';
        manifest<<"{\"source_sensor\":"<<lens<<",\"image\":\""<<sensor<<".png\",\"coverage_mask\":\""
                <<sensor<<"-coverage.png\",\"observed_pixels\":"<<covered<<",\"width\":"<<width
                <<",\"height\":"<<height<<'}';
        wrote=true;
    }
    manifest<<"]}\n";
    finish(manifest);
    if(wrote)fs::rename(pending.directory,output/"unverified-source-observations");
}

RingExport render_capture(const fs::path &output, const fs::path &file, std::size_t sphere_width,
                            bool measure_orientation, bool constrain_edges, bool search_relative_rim, FactoryImuMode imu,
                            bool review_seam_geometry,bool automatic_plane,FactoryCapture &capture,
                            const FactoryRingAlignment *ring,bool verify_visual_inclination,
                            bool report_ring_evidence,bool try_photo_posture_after_motion) {
    const auto logs = output/"logs";
    const bool legacy_v1=capture.calibration.lenses.front().legacy_v1_polynomial;
    const bool qoocam=!legacy_v1 && capture.calibration.lenses.front().angular_limit>0.;
    const bool v6=capture.calibration.lenses.front().v6_distortion.has_value();
    if (qoocam) {
        write_input_review(logs,file,capture);
        require(imu!=FactoryImuMode::requested && !automatic_plane,
                "QooCam capture does not have verified factory IMU or stereo baseline parameters");
        verify_qoocam_alignment(capture,logs);
        fs::rename(logs/"factory-calibration.csv",logs/"qoocam-initial-calibration.csv");
    }
    if(v6) {
        require(!automatic_plane,"V6 capture has no verified factory stereo plane route");
        write_v6_distortion(logs,capture);
        verify_v6_alignment(capture,logs);
    }
    write_input_review(logs, file, capture);
    if (legacy_v1)
        verify_legacy_v1_overlap(capture,logs);
    const FactoryRayMap camera_ray=[&](std::size_t f,Ray world) -> Ray {
        return ring ? ring->camera_ray(capture,f,world) : capture.camera[f]*world;
    };
    const auto linear = linear_table();
    const SphericalSourceSampler sample = [&](std::size_t f, std::size_t p, std::size_t width)
        -> std::optional<SphericalSourceSample> {
        const auto world = equirectangular_direction({double(p%width), double(p/width)}, width, width/2);
        const auto r = camera_ray(f,Ray(world.x, world.y, world.z));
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
    auto audited = blend_factory_capture(direct, blend_dir, source_map, composition, sample, constrain_edges);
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
        geometry=review_factory_seam_geometry(capture,staged/"panorama.png",source_map,ring?&camera_ray:nullptr,
                                             automatic_plane||v6||legacy_v1);
        require(geometry->aligned+geometry->displaced+geometry->unmeasured==composition.seam_edges &&
                geometry->wrap_edges==composition.wrap_seam_edges,
                "Factory seam geometry does not cover the selected owner transitions");
    }
    auto overlap=composition.overlaps;
    bool applied_plane=false;
    if (automatic_plane) {
        std::optional<FactoryPlaneExport> candidate;
        try {
            candidate=select_factory_plane(capture,staged/"panorama.png",work.directory/"automatic-plane",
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
    const bool measure_gravity=imu!=FactoryImuMode::off && !qoocam && !legacy_v1;
    const bool report_imu_window=measure_gravity && imu==FactoryImuMode::automatic;
    if (measure_gravity) {
        capture_calibration::FactoryImuWindow window;
        const auto gravity=capture_calibration::read_capture_gravity(file,capture.calibration,
                                                                    report_imu_window?&window:nullptr,verify_visual_inclination);
        orientation=verify_factory_gravity(gravity,staged/"panorama.png",logs,verify_visual_inclination);
        const bool unusable_gravity=gravity.status=="capture_imu_missing"||
            (try_photo_posture_after_motion&&gravity.status=="capture_imu_motion_during_exposure");
        if (!orientation.horizon && measure_orientation && imu==FactoryImuMode::automatic && unusable_gravity)
            orientation=verify_factory_photo_posture(file,capture,staged/"panorama.png",source_map,logs);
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
    const bool verify_visual_orientation=measure_orientation && !orientation.horizon && !ring;
    if (verify_visual_orientation)
        orientation=verify_factory_orientation(capture,staged/"panorama.png",source_map,logs);

    std::ofstream report(staged/"export-report.json");
    report << "{\"status\":\"review_required\",\"image\":\"panorama.png\",\"width\":" << w
           << ",\"height\":" << h << ",\"model\":\""
           << (legacy_v1?"capture_metadata_v1_verified_overlap":
                        qoocam?"qoocam_makernote_verified_rotation":
                        v6?"capture_metadata_v6_verified_rotation":
                        ring?"capture_metadata_v3_ring_alignment":
                        applied_plane?"capture_metadata_v3_observed_plane":"capture_metadata_v3_at_infinity") << '"'
           << ",\"image_manifest\":\"spherical-view.txt\",\"coverage_mask\":\"export-coverage.png\""
              ",\"review_mask\":\"export-review.png\",\"source_map_for_selected_image\":\"source-map.png\""
              ",\"source_legend\":\"sources.csv\",\"source_inventory\":\"../logs/factory-input.csv\""
              ",\"calibration\":\"../logs/factory-calibration.csv\",\"aperture_count\":\"aperture-count.png\""
              ",\"floor_mode\":\"no_insert\",\"floor_provenance\":{\"kind\":\"none\",\"clean_floor_verified\":false}";
    if (verify_visual_inclination && orientation.horizon) {
        const auto down=horizon_down(*orientation.horizon);
        const auto nadir=make_nadir_review_mask(w,h,down);
        std::size_t samples=0,missing=0;
        for (std::size_t p=0;p<area;++p) if(nadir.pixels[3*p]) {
            ++samples;
            missing+=coverage.pixels[3*p]!=255;
        }
        write_rgb_png(staged/"nadir-review.png",nadir);
        report<<",\"nadir_review\":{\"status\":\"clean_floor_unverified\",\"role\":\"review_region\","
                "\"mask\":\"nadir-review.png\",\"radius_degrees\":"<<nadir_review_radius_degrees
              <<",\"samples\":"<<samples<<",\"not_fully_covered\":"<<missing<<'}';
    }
    if (capture.inner_disk) {
        write_factory_inner_disk(staged/"factory-inner-aperture.json",*capture.inner_disk);
        report<<",\"inner_aperture_evidence\":\"factory-inner-aperture.json\"";
    }
    if (qoocam)
        report << ",\"sensor_alignment\":\"../logs/qoocam-alignment.json\""
                  ",\"sensor_alignment_windows\":\"../logs/qoocam-alignment-windows.csv\""
                  ",\"initial_calibration\":\"../logs/qoocam-initial-calibration.csv\"";
    if(v6)
        report<<",\"sensor_alignment\":\"../logs/factory-v6-alignment.json\""
                ",\"sensor_alignment_windows\":\"../logs/factory-v6-alignment-windows.csv\""
                ",\"v6_distortion\":\"../logs/factory-v6-distortion.csv\"";
    if (legacy_v1)
        report<<",\"sensor_alignment\":\"../logs/factory-v1-alignment.json\""
                 ",\"sensor_alignment_windows\":\"../logs/factory-v1-alignment-windows.csv\""
                 ",\"imu_horizon_status\":\"legacy_axis_mapping_unverified\"";
    if (orientation.horizon) {
        report << std::setprecision(17) << ",\"horizon\":{\"pitch\":" << orientation.horizon->pitch
               << ",\"roll\":" << orientation.horizon->roll
               << ",\"status\":\"signed_orientation_candidate\",\"source\":\"" << orientation.direction_cue << "\"}";
    } else {
        report << ",\"horizon\":{\"pitch\":0,\"roll\":0,\"status\":\"unverified\"}";
    }
    if (verify_visual_orientation)
        report << ",\"horizon_evidence\":\"../logs/factory-orientation.json\"";
    if (fs::is_regular_file(logs/"factory-photo-posture.json"))
        report << ",\"photo_posture_evidence\":\"../logs/factory-photo-posture.json\"";
    const bool transported=orientation.direction_cue=="adjacent_stationary_imu_and_export_verticals";
    const auto motion_evidence=[&](const char* name){
        if(transported)fs::create_hard_link(logs/name,staged/name);
        return (transported?std::string{}:"../logs/")+name;
    };
    if (measure_gravity)
        report << ",\"imu_horizon_evidence\":"<<std::quoted(motion_evidence("factory-imu-horizon.json"));
    if (report_imu_window)
        report << ",\"imu_window_evidence\":"<<std::quoted(motion_evidence("factory-imu-window.json"));
    if(transported){
        fs::create_hard_link(logs/"factory-imu-lines.csv",staged/"factory-imu-lines.csv");
        report<<",\"horizon_line_evidence\":\"factory-imu-lines.csv\"";
    }
    if (search_relative_rim)
        report << ",\"relative_rim_search\":true";
    if (ring)
        report<<",\"ring_alignment\":\"factory-ring-selection.json\",\"heldout_sector_evidence\":\"ring-validation.csv\"";
    if (report_ring_evidence)
        report<<",\"ring_selection_evidence\":\"factory-ring-selection.json\",\"encoded_landmark_review\":\"export-landmarks.json\""
                ",\"oblique_seam_review\":\"oblique-seam-review.json\"";
    if (automatic_plane)
        report<<",\"automatic_plane_decision\":\"../logs/factory-auto-plane.json\"";
    if (applied_plane)
        report<<",\"automatic_plane_motion\":\"factory-plane-motion.csv\"";
    report << ",\"geometry_review\":{\"status\":\"review_required\",\"kind\":\""
           << (legacy_v1?"verified_overlap_remaining_seams":
               qoocam||v6?"heldout_rotation_remaining_parallax":
               ring?"heldout_circumferential_alignment":
               applied_plane?"observed_angular_sector_local_plane":"unrefined_infinite_distance_model") << '"';
    if (geometry)
        report << ",\"seams\":{\"image\":\"panorama.png\",\"method\":\"bidirectional_native_patch_correlation\""
                  ",\"edges\":\"seam-geometry.csv\",\"mask\":\"seam-geometry.png\",\"aligned\":" << geometry->aligned
               << ",\"displaced\":" << geometry->displaced << ",\"unmeasured\":" << geometry->unmeasured
               << ",\"wrap_edges\":" << geometry->wrap_edges << ",\"comparison_sphere_width\":2048,"
                  "\"maximum_aligned_displacement_px\":2"
               << (automatic_plane||v6||legacy_v1?",\"additional_edges\":\"seam-geometry-additional.csv\","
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
    return {geometry ? geometry->aligned : 0,geometry ? geometry->displaced : 0,
            selected.conflicts_after,orientation.horizon,composition.applied_gains};
}

bool preserves_horizon(const std::optional<VerifiedHorizon> &prior,const std::optional<VerifiedHorizon> &trial) {
    if (!prior) return true;
    if (!trial) return false;
    const auto a=horizon_down(*prior),b=horizon_down(*trial);
    return a.x*b.x+a.y*b.y+a.z*b.z>=std::cos(2.*std::numbers::pi/180.);
}

void protect_shared_geometry(FactorySharedOptics &model,const FactorySeamGeometry &geometry,
                             std::size_t width) {
    const auto radius=mixed_seam_chart_radius();
    const auto spacing=radius/4.;
    const auto merge_cosine=std::cos(spacing);
    model.inner_cosine=std::cos(radius+spacing);
    model.outer_cosine=std::cos(2.*radius+spacing);
    const auto direction=[&](std::size_t p) {
        const auto d=equirectangular_direction({double(p%width),double(p/width)},width,width/2);
        return Ray{d.x,d.y,d.z};
    };
    for (const auto &edge:geometry.edges) {
        if (edge.measured!=FactoryEdgeStatus::aligned) continue;
        const auto axis=cv::normalize(direction(edge.from)+direction(edge.to));
        if (std::ranges::none_of(model.protected_axes,[&](Ray site){return axis.dot(site)>=merge_cosine;}))
            model.protected_axes.push_back(axis);
    }
}

bool verify_shared_wide(const FactoryCapture &capture,const FactoryRingAlignment &ring,
                        const fs::path &prior,const fs::path &trial,const fs::path &work) {
    const std::array<const RgbImage*,2> native{&capture.image[0],&capture.image[1]};
    using Key=std::tuple<int,int,int,int,int>;
    std::ofstream ledger(work/"wide-seam-check.csv");
    ledger<<"fold,before_confirmed,after_confirmed,before_crossing,after_crossing,"
            "before_export_displaced,after_export_displaced,before_export_unconfirmed,after_export_unconfirmed,"
            "before_unmeasured_faces,after_unmeasured_faces,lost_confirmations,passed\n";
    bool accepted=true;
    for (const auto &grid:std::array<SeamNeighbourhoodGrid,2>{{{-33.,17.},{17.,-33.}}}) {
        const auto review=[&](bool after) {
            const auto directory=(after?trial:prior)/"result";
            const auto owners=read_rgb8(directory/"source-map.png");
            const auto encoded=read_spherical_view_manifest(directory);
            const auto project=[&](std::size_t source,Ray world)->std::optional<cv::Point2d> {
                const auto ray=after?ring.camera_ray(capture,source,world):capture.camera[source]*world;
                const auto p=capture_calibration::project(capture.calibration.lenses[source],ray);
                if (!p || !capture.aperture[source].contains_interpolation_taps({p->x,p->y})) return {};
                return p;
            };
            const auto evidence=work/((after?std::string("after-"):"before-")+std::to_string(int(grid.yaw_offset)));
            require(fs::create_directory(evidence),"Could not create independent seam review");
            std::vector<SeamLandmark> landmarks;
            const auto counts=review_wide_factory_seams(evidence,encoded.image,owners,native,project,grid,&landmarks);
            std::set<Key> confirmed;
            for (const auto &line:landmarks)
                if (line.status==SeamLandmarkStatus::confirmed)
                    confirmed.emplace(line.yaw,line.pitch,line.source,line.first.x,line.first.y);
            return std::pair{counts,std::move(confirmed)};
        };
        const auto [a,before]=review(false);
        const auto [b,after]=review(true);
        const auto lost=std::ranges::count_if(before,[&](const auto &key){return !after.contains(key);});
        const bool passed=!lost && b.crossing_displaced<a.crossing_displaced && b.confirmed>a.confirmed &&
            b.export_displaced<=a.export_displaced && b.unmeasured_faces<=a.unmeasured_faces;
        ledger<<grid.yaw_offset<<','<<a.confirmed<<','<<b.confirmed<<','<<a.crossing_displaced<<','<<b.crossing_displaced
              <<','<<a.export_displaced<<','<<b.export_displaced<<','<<a.export_unconfirmed<<','<<b.export_unconfirmed
              <<','<<a.unmeasured_faces<<','<<b.unmeasured_faces<<','<<lost<<','<<std::boolalpha<<passed<<'\n';
        accepted&=passed;
    }
    finish(ledger);
    return accepted;
}

struct RingBoundaryProof {
    std::size_t corrected=0,unresolved=0,new_displaced=0,lost_aligned=0,unknown_to_displaced=0;
    std::vector<Ray> adverse_axes,preserved_alignment_sites;
};

// Measure both maps at precisely the old ownership transitions. Merely moving a
// bad cut to lower-texture pavement cannot count as correcting its geometry.
RingBoundaryProof compare_ring_boundaries(const FactoryCapture &capture,const FactoryRingAlignment &ring,
                                         const fs::path &prior,const fs::path &trial,const fs::path &work,
                                         std::optional<FactorySeamGeometry> &frozen) {
    const auto owners=read_rgb8(prior/"result/source-map.png");
    const auto evaluate=[&](const fs::path &run,const char *label,const FactoryRayMap *map) {
        const auto dir=work/label;
        fs::create_directory(dir);
        fs::create_hard_link(run/"result/panorama.png",dir/"image.png");
        return review_factory_seam_geometry(capture,dir/"image.png",owners,map,true);
    };
    const FactoryRayMap corrected=[&](std::size_t f,Ray ray) -> Ray {
        return ring.camera_ray(capture,f,ray);
    };
    if (!frozen) frozen=evaluate(prior,"prior-edges",nullptr);
    const auto &a=*frozen;
    const auto b=evaluate(trial,"trial-edges",&corrected);
    require(a.edges.size()==b.edges.size(),"Ring replay changed the edge inventory");
    RingBoundaryProof proof;
    using Status=FactoryEdgeStatus;
    const auto pending_changes=work/"boundary-changes.tmp";
    std::ofstream changes(pending_changes);
    changes<<"from,to,prior_status,trial_status\n";
    const auto status_name=[](Status status) -> std::string_view {
        switch(status) {
            case Status::aligned: return "aligned";
            case Status::displaced: return "displaced";
            case Status::unmeasured: return "unmeasured";
            default: throw std::logic_error("Missing native evidence classification at an owner transition");
        }
    };
    for(std::size_t i=0;i<a.edges.size();++i) {
        const auto &x=a.edges[i],&y=b.edges[i];
        require(x.from==y.from && x.to==y.to,"Ring replay changed seam coordinates");
        if (x.measured!=y.measured || y.measured==Status::displaced)
            changes<<x.from<<','<<x.to<<','<<status_name(x.measured)<<','<<status_name(y.measured)<<'\n';
        proof.corrected+=x.measured==Status::displaced && y.measured==Status::aligned;
        proof.unresolved+=x.measured==Status::displaced && y.measured==Status::unmeasured;
        proof.unknown_to_displaced+=x.measured==Status::unmeasured && y.measured==Status::displaced;
        proof.new_displaced+=x.measured==Status::aligned && y.measured==Status::displaced;
        proof.lost_aligned+=x.measured==Status::aligned && y.measured==Status::unmeasured;
        const bool lost=x.measured==Status::aligned&&y.measured==Status::unmeasured;
        const bool new_displacement=x.measured!=Status::displaced&&y.measured==Status::displaced;
        if(lost||new_displacement) {
            const auto ray_at=[&](std::size_t p) {
                const auto point=equirectangular_direction({double(p%owners.width),double(p/owners.width)},
                                                          owners.width,owners.height);
                return Ray{point.x,point.y,point.z};
            };
            const auto axis=cv::normalize(ray_at(x.from)+ray_at(x.to));
            (lost?proof.preserved_alignment_sites:proof.adverse_axes).push_back(axis);
        }
    }
    finish(changes);
    fs::rename(pending_changes,work/"boundary-changes.csv");
    return proof;
}

void review_selected_oblique_seams(const fs::path &output,const FactoryCapture &capture,
                                   const FactoryRingAlignment *alignment,bool observe_depth) {
    const auto result=output/"result";
    const auto staging=output/".oblique-seam-review";
    require(fs::create_directory(staging),"Could not stage the selected oblique seam review");
    const Scratch cleanup{staging};
    const auto primary_name="seam-geometry.csv";
    const auto additional_name="seam-geometry-additional.csv";
    const auto mask_name="seam-geometry-additional.png";
    const auto report_name="oblique-seam-review.json";
    bool edges_published=false;
    try {
        fs::create_hard_link(result/"panorama.png",staging/"panorama.png");
        const auto owners=read_rgb8(result/"source-map.png");
        const FactoryRayMap camera=[&](std::size_t sensor,Ray ray) {
            return alignment ? alignment->camera_ray(capture,sensor,ray) : capture.camera[sensor]*ray;
        };
        const auto checked=review_factory_seam_geometry(capture,staging/"panorama.png",owners,&camera,
                                                               /*additional*/true,/*unit_oblique_rays*/true);
        std::ifstream original(result/primary_name,std::ios::binary);
        std::ifstream replay(staging/primary_name,std::ios::binary);
        const std::istreambuf_iterator<char> end;
        require(original && replay &&
                std::equal(std::istreambuf_iterator<char>(original),end,std::istreambuf_iterator<char>(replay),end),
                "Oblique review changed the selected primary seam evidence");

        ObliqueSeamEvidence counts;
        for (const auto &edge:checked.edges) {
            if (edge.primary!=FactoryEdgeStatus::unmeasured) continue;
            counts.aligned+=edge.measured==FactoryEdgeStatus::aligned;
            counts.displaced+=edge.measured==FactoryEdgeStatus::displaced;
        }
        require(counts.aligned+counts.displaced<=checked.unmeasured,
                "Oblique review exceeds the previously unmeasured boundaries");
        std::optional<ReciprocalSeamEvidence> reciprocal;
        const auto paired_edges="seam-reciprocal.csv",paired_mask="seam-reciprocal.png";
        const auto remaining=checked.unmeasured-counts.aligned-counts.displaced;
        std::vector<const char*> published;
        published.reserve(3);
        try {
            const auto evidence=review_reciprocal_factory_seams(capture,staging,owners,camera,checked.edges,
                                                               observe_depth);
            require(evidence.attempted==remaining,"Reciprocal review used a different unmeasured seam");
            const auto publish=[&](const char* name) {
                fs::create_hard_link(staging/name,result/name);
                published.push_back(name);
            };
            publish(paired_edges);
            publish(paired_mask);
            if(evidence.depth&&evidence.depth->ambiguous)publish(reciprocal_depth_mask_name);
            reciprocal=evidence;
        } catch (const std::exception& error) {
            for(const auto name:published)fs::remove(result/name);
            std::ofstream diagnostic(output/"logs/reciprocal-seam-review-error.txt");
            diagnostic<<error.what()<<'\n';
            finish(diagnostic);
        }
        std::ofstream report(staging/report_name);
        report<<"{\"status\":\"measured\",\"image\":\"panorama.png\",\"owners\":\"source-map.png\","
                "\"scope\":\"previously_unmeasured_source_boundaries\","
                "\"method\":\"bidirectional_native_patch_correlation_at_oblique_angles\","
                "\"ray_convention\":\"unit_world_direction\","
                "\"primary_edges\":\"seam-geometry.csv\",\"edges\":\"seam-geometry-additional.csv\","
                "\"mask\":\"seam-geometry-additional.png\","
                "\"previously_unmeasured\":"<<checked.unmeasured
              <<",\"additional_aligned\":"<<counts.aligned<<",\"additional_displaced\":"<<counts.displaced
              <<",\"still_unmeasured\":"<<remaining;
        if (reciprocal) {
            report<<",\"reciprocal\":{\"status\":\"measured\","
                    "\"scope\":\"unmeasured_after_oblique_review\","
                    "\"edges\":\"seam-reciprocal.csv\",\"mask\":\"seam-reciprocal.png\",\"attempted\":"
                  <<reciprocal->attempted<<",\"aligned\":"<<reciprocal->aligned
                  <<",\"displaced\":"<<reciprocal->displaced<<",\"unmeasured\":"
                  <<reciprocal->attempted-reciprocal->aligned-reciprocal->displaced;
            if(reciprocal->depth) {
                const auto& depth=*reciprocal->depth;
                report<<",\"depth_observability\":{"
                        "\"scope\":\"unmeasured_reciprocal_edges\",\"evaluated\":"
                      <<depth.evaluated<<",\"directional_texture\":"<<depth.one_directional
                      <<",\"insufficient_normal_motion\":"<<depth.ambiguous;
                if(depth.ambiguous)report<<",\"mask\":"<<std::quoted(reciprocal_depth_mask_name);
                report<<'}';
            }
            report<<'}';
        } else {
            report<<",\"reciprocal\":{\"status\":\"unavailable\","
                    "\"diagnostic\":\"../logs/reciprocal-seam-review-error.txt\"}";
        }
        report<<"}\n";
        finish(report);
        fs::create_hard_link(staging/additional_name,result/additional_name);
        edges_published=true;
        fs::create_hard_link(staging/mask_name,result/mask_name);
    } catch (const std::exception &error) {
        if(edges_published) fs::remove(result/additional_name);
        std::ofstream diagnostic(output/"logs/oblique-seam-review-error.txt");
        diagnostic<<error.what()<<'\n';
        finish(diagnostic);
        std::ofstream report(staging/report_name);
        report<<"{\"status\":\"unavailable\",\"image\":\"panorama.png\","
                "\"reason\":\"selected_boundary_replay_failed\","
                "\"diagnostic\":\"../logs/oblique-seam-review-error.txt\"}\n";
        finish(report);
    }
    fs::rename(staging/report_name,result/report_name);
}
#ifdef PANORAMA_HAVE_FACTORY_WALL
#include "fisheye_factory_dense_ring.inc"
#endif
} // namespace

void stitch_factory_capture(const fs::path &output,const fs::path &file,std::size_t sphere_width,
                            bool measure_orientation,bool constrain_edges,bool search_relative_rim,FactoryImuMode imu,
                            bool review_seam_geometry,bool automatic_plane,bool allow_legacy_v1,bool ring_alignment,[[maybe_unused]] bool seam_repair,
                            [[maybe_unused]] bool local_reprojection,bool preserve_failed_observations) {
    require(supported_sphere_width(sphere_width),"Unsupported factory sphere width");
    require(fs::create_directory(output/"logs"),"Could not create factory logs");
    auto capture=read_capture(file,search_relative_rim,allow_legacy_v1,ring_alignment,output/"logs");
    const auto &lens=capture.calibration.lenses[0];
    const bool supports_v3_review=!lens.legacy_v1_polynomial && !lens.v6_distortion && lens.angular_limit==0.;
    const bool refine_pair=(ring_alignment || imu==FactoryImuMode::automatic) && supports_v3_review;
    const auto render=[&](const fs::path &dir,const FactoryRingAlignment *ring) {
        if (dir!=output) require(fs::create_directory(dir/"logs"),"Could not create ring trial logs");
        return render_capture(dir,file,sphere_width,measure_orientation,constrain_edges,search_relative_rim,imu,
                              review_seam_geometry||ring_alignment,automatic_plane,capture,ring,
                              refine_pair,refine_pair,imu==FactoryImuMode::automatic &&
                              !seam_repair && !local_reprojection && !ring_alignment && !automatic_plane);
    };
    if (!refine_pair) {
        const auto initial=[&] {
            try {
                return render(output,nullptr);
            } catch(const GeometryNotVerified&) {
                if(preserve_failed_observations) {
                    try {
                        write_independent_source_observations(output,capture,sphere_width);
                    } catch(const std::exception &error) {
                        std::cerr<<"Could not preserve separate acquired lens views: "<<error.what()<<'\n';
                    }
                }
                throw;
            }
        }();
#ifdef PANORAMA_HAVE_SUBJECT_SEAMS
        if(seam_repair)refine_factory_seams(output,capture,nullptr,initial.gains);
#endif
    } else {
        require(!automatic_plane,"Ring alignment and plane reprojection must be compared separately");
        const auto staging=output/".ring-comparison";
        require(fs::create_directory(staging),"Ring comparison output already exists");
        const Scratch work{staging};
        const auto prior=work.directory/"prior";
        fs::create_directories(prior);
        const auto before=render(prior,nullptr);
        auto chosen=prior;
        std::optional<FactoryRingAlignment> ring,shared_seed;
        std::optional<RingExport> after;
        RingBoundaryProof proof;
        bool compared=false;
        std::string reason;
        std::optional<FactoryRingCharts> charts;
        std::optional<FactorySeamGeometry> old_geometry;
        const auto old_coverage=read_rgb8(prior/"result/export-coverage.png");
        std::ofstream attempts(work.directory/"ring-attempts.csv");
        attempts<<"matcher,decision,corrected,became_unmeasured,unknown_to_displaced,lost_aligned,candidate_displaced,candidate_colour_conflicts\n";
        std::vector<FactoryRingMatch> forward_patches;
        std::string previous_matcher;
        const auto inspect_candidate=[&](const fs::path &trial,const fs::path &evidence,RingMatcher matcher) {
            fs::create_directory(trial);
            after=render(trial,&*ring);
            const auto coverage=read_rgb8(trial/"result/export-coverage.png");
            if (old_coverage.width!=coverage.width || old_coverage.height!=coverage.height ||
                old_coverage.pixels!=coverage.pixels) {
                reason="coverage_changed";
                return false;
            }
            if (!preserves_horizon(before.horizon,after->horizon)) {
                reason="horizon_regressed";
                return false;
            }
            proof=compare_ring_boundaries(capture,*ring,prior,trial,evidence,old_geometry);
            compared=true;
            const bool preserved=!proof.new_displaced && !proof.lost_aligned && !proof.unknown_to_displaced &&
                after->aligned>before.aligned && after->colour_conflicts<=before.colour_conflicts;
            const bool improved=proof.corrected>proof.unresolved && after->displaced<before.displaced;
            const bool improved_wide=preserved && (matcher==RingMatcher::shared || matcher==RingMatcher::refined) &&
                before.displaced==0 && after->displaced==0 && verify_shared_wide(capture,*ring,prior,trial,evidence);
            reason=preserved && (improved || improved_wide)?"improved_native_and_exported_seams":"export_nonregression_refused";
            return reason=="improved_native_and_exported_seams";
        };

        for (const auto matcher:{RingMatcher::sift,RingMatcher::patch,RingMatcher::axial,
                                 RingMatcher::shared,RingMatcher::refined,RingMatcher::dense}) {
            const bool dense=matcher==RingMatcher::dense;
#ifdef PANORAMA_HAVE_FACTORY_WALL
            if(dense && (ring_alignment || imu!=FactoryImuMode::automatic || lens.type!=62 ||
                         capture.calibration.lenses[1].type!=62))continue;
#else
            if(dense)continue;
#endif
            if (matcher==RingMatcher::shared && (lens.type!=62 || capture.calibration.lenses[1].type!=62))
                continue;
            if (matcher==RingMatcher::refined && !shared_seed) continue;
            std::string label=dense?"dense":matcher==RingMatcher::sift?"sift":matcher==RingMatcher::patch?"patch":
                matcher==RingMatcher::axial?"axial":matcher==RingMatcher::shared?"shared":"refined";
            const auto directory=work.directory/(label+"-attempt");
            const auto trial=directory/"trial";
            fs::create_directory(directory);
            ring.reset();
            after.reset();
            proof={};
            compared=false;
            reason="insufficient_heldout_sector_support";
            if (!previous_matcher.empty() && fs::is_regular_file(work.directory/"ring-validation.csv"))
                fs::rename(work.directory/"ring-validation.csv",work.directory/("ring-"+previous_matcher+"-validation.csv"));
            previous_matcher=label;
            try {
                if (!charts) charts=project_factory_overlap(capture);
                const auto validation=work.directory/"ring-validation.csv";
#ifdef PANORAMA_HAVE_FACTORY_WALL
                if(dense) {
                    const auto matches=dense_ring::match(*charts);
                    std::ofstream metrics(validation);
                    ring=validate_factory_ring(matches,metrics);
                    finish(metrics);
                } else
#endif
                if (matcher==RingMatcher::shared) {
                    ring=fit_factory_shared_optics(capture,forward_patches,validation);
                    if (ring) {
                        if (!old_geometry) {
                            const auto witness=directory/"initial-boundaries";
                            require(fs::create_directory(witness),"Could not stage reference geometry");
                            const auto exact=witness/"image.png";
                            fs::create_hard_link(prior/"result/panorama.png",exact);
                            old_geometry=review_factory_seam_geometry(capture,exact,
                                read_rgb8(prior/"result/source-map.png"),nullptr,true);
                        }
                        shared_seed=ring;
                        protect_shared_geometry(*ring->shared_optics,*old_geometry,sphere_width);
                    }
                } else if (matcher==RingMatcher::refined) {
                    ring=refine_factory_shared_optics(capture,*shared_seed,forward_patches,mixed_seam_chart_radius(),
                        work.directory/"ring-refined-local-folds.csv",work.directory/"ring-refined-axial-folds.csv");
                    if (ring) {
                        auto &model=*ring->shared_optics;
                        const auto radius=mixed_seam_chart_radius();
                        model.inner_cosine=std::cos(radius);
                        model.outer_cosine=std::cos(2.*radius);
                        // Preserve the full audited chart around every known aligned transition.
                        model.protected_axes.clear();
                        const auto ray_at=[&](std::size_t p) {
                            const auto d=equirectangular_direction({double(p%sphere_width),double(p/sphere_width)},
                                                                  sphere_width,sphere_width/2);
                            return Ray{d.x,d.y,d.z};
                        };
                        for (const auto &edge:old_geometry->edges)
                            if (edge.measured==FactoryEdgeStatus::aligned)
                                model.protected_axes.push_back(cv::normalize(ray_at(edge.from)+ray_at(edge.to)));
                    }
                } else {
                    ring=fit_factory_ring(*charts,matcher,validation,&forward_patches);
                }
                if (!ring && matcher==RingMatcher::axial && fs::is_regular_file(work.directory/"ring-axial-folds.csv"))
                    reason="insufficient_axial_disparity_support";
                if (ring) {
                    if (inspect_candidate(trial,directory,matcher)) chosen=trial;
                    else if((matcher==RingMatcher::sift || dense) && imu==FactoryImuMode::automatic &&
                            !seam_repair && !local_reprojection && compared &&
                            proof.lost_aligned && !proof.new_displaced && !proof.unknown_to_displaced &&
                            proof.corrected>proof.unresolved && after->aligned>before.aligned &&
                            after->displaced<before.displaced && after->colour_conflicts<=before.colour_conflicts) {
                        attempts<<label<<','<<reason<<','<<proof.corrected<<','<<proof.unresolved<<','
                                <<proof.unknown_to_displaced<<','<<proof.lost_aligned<<','
                                <<after->displaced<<','<<after->colour_conflicts<<'\n';
                        label+="-guard";
                        const auto guarded=work.directory/(label+"-attempt");
                        fs::create_directory(guarded);
                        const auto radius=mixed_seam_chart_radius();
                        ring->preserve_inner_cosine=std::cos(radius);
                        ring->preserve_outer_cosine=std::cos(2.*radius);
                        ring->preserve_native=std::move(proof.preserved_alignment_sites);
                        proof={};
                        compared=false;
                        if(inspect_candidate(guarded/"trial",guarded,matcher))chosen=guarded/"trial";
                    } else if (matcher==RingMatcher::refined && compared && !proof.adverse_axes.empty()) {
                        const auto guarded=work.directory/"refined-guard-attempt";
                        fs::create_directory(guarded);
                        auto &protected_axes=ring->shared_optics->protected_axes;
                        protected_axes.insert(protected_axes.end(),proof.adverse_axes.begin(),proof.adverse_axes.end());
                        proof={};
                        compared=false;
                        if (inspect_candidate(guarded/"trial",guarded,matcher)) chosen=guarded/"trial";
                    }
                }
            } catch(const std::exception &error) {
                reason="candidate_unavailable";
                std::ofstream failure(work.directory/"ring-error.txt",std::ios::app);
                failure<<label<<": "<<error.what()<<'\n';
                finish(failure);
            }
            attempts<<label<<','<<reason<<','<<proof.corrected<<','<<proof.unresolved<<','
                    <<proof.unknown_to_displaced<<','<<proof.lost_aligned<<',';
            if (after) attempts<<after->displaced<<','<<after->colour_conflicts;
            else attempts<<',';
            attempts<<'\n';
            if (chosen!=prior || !charts) break;
        }
        finish(attempts);
        const auto logs=chosen/"logs";
        for(const auto name:{"ring-validation.csv","ring-sift-validation.csv","ring-patch-validation.csv","ring-axial-folds.csv","ring-refined-local-folds.csv","ring-refined-axial-folds.csv","ring-attempts.csv","ring-error.txt"})
            if(fs::is_regular_file(work.directory/name))fs::rename(work.directory/name,logs/name);
        std::vector<std::string> comparisons;
        for(const auto matcher:{"sift","sift-guard","patch","axial","shared","refined","refined-guard","dense","dense-guard"}) {
            const auto csv=work.directory/(std::string(matcher)+"-attempt")/"boundary-changes.csv";
            if(fs::is_regular_file(csv)) {
                comparisons.push_back("ring-"+std::string(matcher)+"-boundary-changes.csv");
                fs::rename(csv,logs/comparisons.back());
            }
        }
        std::ofstream record(logs/"factory-ring-selection.json");
        record<<std::setprecision(17)<<"{\"selected\":\""<<(chosen!=prior?"corrected":"baseline")<<"\",\"reason\":\""<<reason
              <<"\",\"compared_on_old_boundaries\":{\"corrected\":"<<proof.corrected<<",\"became_unmeasured\":"<<proof.unresolved
              <<",\"evaluated\":"<<std::boolalpha<<compared<<",\"unknown_to_displaced\":"<<proof.unknown_to_displaced
              <<",\"aligned_to_displaced\":"<<proof.new_displaced<<",\"aligned_to_unmeasured\":"<<proof.lost_aligned<<'}';
        const auto metrics=[&](const char *name,const RingExport &value){
            record<<",\""<<name<<"\":{\"aligned\":"<<value.aligned<<",\"displaced\":"<<value.displaced
                  <<",\"colour_conflicts\":"<<value.colour_conflicts<<'}';
        };
        record<<",\"attempts\":\"ring-attempts.csv\"";
        record<<",\"prior_boundary_pixel_index_width\":"<<sphere_width<<",\"boundary_comparisons\":[";
        for(std::size_t i=0;i<comparisons.size();++i)record<<(i?",":"")<<std::quoted(comparisons[i]);
        record<<']';
        const auto wide=work.directory/"shared-attempt/wide-seam-check.csv";
        if (fs::is_regular_file(wide)) {
            fs::rename(wide,logs/"factory-shared-wide-seams.csv");
            record<<",\"shared_wide_seam_check\":\"factory-shared-wide-seams.csv\"";
        }
        metrics("baseline",before);
        if(after)metrics("candidate",*after);
        if (fs::is_regular_file(logs/"ring-sift-validation.csv"))
            record<<",\"initial_sift_validation\":\"ring-sift-validation.csv\",\"second_matcher\":\"bidirectional_patch_correlation\"";
        if (fs::is_regular_file(logs/"ring-patch-validation.csv"))
            record<<",\"initial_patch_validation\":\"ring-patch-validation.csv\",\"third_matcher\":\"axial_disparity\"";
        if (fs::is_regular_file(logs/"ring-axial-folds.csv"))
            record<<",\"axial_validation\":\"ring-axial-folds.csv\"";
        if(ring) {
            if(chosen!=prior&&!ring->preserve_native.empty()) {
                record<<",\"native_preservation\":{\"inner_cosine\":"<<ring->preserve_inner_cosine
                      <<",\"outer_cosine\":"<<ring->preserve_outer_cosine<<",\"axes\":[";
                for(std::size_t i=0;i<ring->preserve_native.size();++i) {
                    const auto& axis=ring->preserve_native[i];
                    record<<(i?",":"")<<'['<<axis[0]<<','<<axis[1]<<','<<axis[2]<<']';
                }
                record<<"]}";
            }
            if(chosen==prior)record<<",\"rejected_candidate_projection\":{";
            else record<<',';
            record<<(chosen==prior?"\"matcher\":":"\"selected_matcher\":")
                  <<(previous_matcher=="dense"?"\"dense_optical_flow\"":ring->shared_optics&&(ring->shared_optics->local_residual||ring->shared_optics->axial_residual)
                       ?"\"shared_optical_residuals\"":ring->shared_optics?"\"shared_optics\"":ring->disparity?"\"axial_disparity\"":
                       ring->patch_correlations?"\"bidirectional_patch_correlation\"":"\"sift\"");
            if (const auto &shared=ring->shared_optics) {
                record<<",\"shared_optics\":{\"coefficients\":["
                      <<shared->coefficients[0]<<','<<shared->coefficients[1]<<','<<shared->coefficients[2]
                      <<"],\"second_to_world\":[";
                for (int i=0;i<9;++i) record<<(i?",":"")<<shared->second_to_world.val[i];
                record<<"],\"protected_axes\":[";
                for (std::size_t i=0;i<shared->protected_axes.size();++i) {
                    const auto &axis=shared->protected_axes[i];
                    record<<(i?",":"")<<'['<<axis[0]<<','<<axis[1]<<','<<axis[2]<<']';
                }
                record<<"],\"inner_cosine\":"<<shared->inner_cosine
                      <<",\"outer_cosine\":"<<shared->outer_cosine;
                shared->write_residuals(logs);
                if (shared->local_residual) record<<",\"local_residual\":\"ring-refined-local-grid.csv\"";
                if (shared->axial_residual) record<<",\"axial_residual\":\"ring-refined-axial-grid.csv\"";
                record<<'}';
            }
            if(ring->disparity) {
                std::ofstream grid(logs/"ring-axial-grid.csv");
                ring->disparity->write(grid);
                finish(grid);
                record<<",\"optical_latitude_shift\":{\"file\":\"ring-axial-grid.csv\",\"chart_width\":"
                      <<FactoryDisparityGrid::period<<",\"chart_height\":"<<FactoryDisparityGrid::chart_height
                      <<",\"node_spacing\":"<<FactoryDisparityGrid::spacing
                      <<",\"order\":\"before_global_ray_transform\",\"interpolation\":\"periodic_bilinear_pixel_centres\"}";
            }
            record<<",\"second_world_ray_offset\":["<<ring->offset[0]<<','<<ring->offset[1]<<','<<ring->offset[2]<<']'
                  <<",\"second_world_ray_axial_second_harmonic\":["<<ring->axial_harmonic[0]<<','<<ring->axial_harmonic[1]<<']'
                  <<",\"second_world_ray_rotation\":[";
            for(int i=0;i<9;++i)record<<(i?",":"")<<ring->rotation.val[i];
            record<<']';
            if(chosen==prior)record<<'}';
        }
        record<<"}\n";
        finish(record);
        for (const auto name:{"factory-ring-selection.json","ring-validation.csv","ring-attempts.csv","ring-sift-validation.csv",
                              "ring-patch-validation.csv","ring-axial-folds.csv","ring-axial-grid.csv",
                              "ring-axial-validation.csv","factory-shared-wide-seams.csv",
                              "ring-refined-local-folds.csv","ring-refined-axial-folds.csv",
                              "ring-refined-local-grid.csv","ring-refined-axial-grid.csv"})
            if (fs::is_regular_file(logs/name))
                fs::create_hard_link(logs/name,chosen/"result"/name);
        for(const auto &name:comparisons)fs::create_hard_link(logs/name,chosen/"result"/name);
        write_factory_export_landmarks(chosen/"result",capture,chosen==prior?nullptr:&ring.value());
        require(fs::remove(output/"logs"),"Could not replace the empty factory log directory");
        fs::rename(logs,output/"logs");
        fs::rename(chosen/"result",output/"result");
#ifdef PANORAMA_HAVE_SUBJECT_SEAMS
        const bool automatic_transfer=imu==FactoryImuMode::automatic && !seam_repair && !local_reprojection;
        if(seam_repair||automatic_transfer)
            refine_factory_seams(output,capture,chosen==prior?nullptr:&ring.value(),
                                 chosen==prior?before.gains:after->gains,automatic_transfer);
#endif
        review_selected_oblique_seams(output,capture,chosen==prior?nullptr:&ring.value(),
                                      imu==FactoryImuMode::automatic && !seam_repair && !local_reprojection);
#ifdef PANORAMA_HAVE_SUBJECT_SEAMS
#ifdef PANORAMA_HAVE_FACTORY_WALL
        if(automatic_transfer && !ring_alignment && lens.type==62 && capture.calibration.lenses[1].type==62) {
            if(chosen==prior)refine_factory_observed_wall(output,capture,before.gains);
            else refine_factory_ring_structure(output,capture,after->gains,ring.value());
        }
#endif
        if(local_reprojection) {
            if(chosen!=prior) refine_factory_local_reprojection(output,capture,ring.value(),after->gains);
            else {
                std::ofstream decision(output/"result/factory-local-reprojection.json");
                decision<<"{\"status\":\"basis_retained\",\"reason\":\"ring_alignment_not_selected\"}\n";
                finish(decision);
            }
        }
#endif
    }
    std::cout<<"review_required "<<output/"result/panorama.png"<<'\n';
}

} // namespace panorama::fisheye_cli
