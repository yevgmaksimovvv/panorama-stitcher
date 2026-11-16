#pragma once
#include "mesh_fixture.hpp"
#include "native_probe_io.hpp"
#include "panorama/mesh_io.hpp"
#include "panorama/series_photometry.hpp"
#include "reference_deformed_geometry.hpp"
#include "sha256.hpp"
#include <charconv>
#include <iomanip>

// Immutable render inputs from a completed supported calibration, NOT a
// reconstructed calibration experiment. The raw observations stay with the
// producer. Reuse requires the same original identities, poses and fields.
namespace verification::colour_contract {
using namespace native_io;
using namespace panorama;
inline constexpr std::array<const char *, 7> files{"inputs.csv",
                                                   "poses.csv",
                                                   "frames.csv",
                                                   "meta.csv",
                                                   "deformation-frames.csv",
                                                   "deformation-coefficients.csv",
                                                   "producer.csv"};
inline void write(const fs::path &root, const Table &inputs, const SeriesPhotometry &photo) {
    (void)supported_series_colour_maps(photo);
    require(!fs::exists(root) && inputs.size() == photo.frames.size() &&
                photo.sampling_poses.size() == inputs.size(),
            "Invalid or existing supported colour render contract");
    require(photo.sampling_geometry == "series_poses" || photo.sampling_geometry == "deformed_series_poses" ||
                photo.sampling_geometry == "mesh_series_poses",
            "Render contract needs a canvas calibration");
    require(photo.source_deformations.empty() || photo.source_deformations.size() == inputs.size(),
            "Render contract field slots differ");
    require((photo.sampling_geometry == "mesh_series_poses") == !photo.source_meshes.empty() &&
                (photo.source_meshes.empty() || photo.source_meshes.size() == inputs.size()) &&
                series_photometry_geometry_matches(photo, photo.sampling_poses, photo.source_deformations,
                                                   photo.source_meshes),
            "Render contract geometry kind/source context differs");
    const bool extended = photo.correspondence_descriptor != "pixel_values" || photo.cohort_selection != "geometry_only_v1";
    require(photo.correspondence_descriptor == "pixel_values" || photo.correspondence_descriptor == "none" ||
                photo.correspondence_descriptor == "colour_window_means_v1", "Unknown colour correspondence descriptor");
    require(photo.cohort_selection == "geometry_only_v1" || photo.cohort_selection == "none" ||
                photo.cohort_selection == "training_colour_consistency_v2", "Unknown colour cohort selection");
    require(photo.correspondence_descriptor == "colour_window_means_v1"
                ? photo.correspondence_window_radius >= 1 && photo.correspondence_window_radius <= 4
                : photo.correspondence_window_radius == 0, "Invalid colour correspondence support");
    fs::create_directories(root);
    if (!photo.source_meshes.empty())
        write_source_meshes(root / "source-mesh", photo.source_meshes);
    std::ofstream original(root / "inputs.csv"), poses(root / "poses.csv"), frames(root / "frames.csv"),
        meta(root / "meta.csv"), field_meta(root / "deformation-frames.csv"),
        coefficients(root / "deformation-coefficients.csv"), producer(root / "producer.csv");
    original << "frame,original_path,sha256\n";
    poses << std::setprecision(17) << "frame,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
    frames << std::setprecision(17)
           << "frame,key,native_measured,measurements,native_clipped,introduced_clipping,quant_sigma,min_snr,"
              "information,g0,g1,g2,b0,b1,b2\n";
    field_meta << std::setprecision(17) << "frame,controls,radius,lipschitz_bound,bound_x,bound_y\n";
    coefficients << std::setprecision(17) << "frame,control,u,v,du,dv\n";
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        require(inputs[i].size() == 3 && index(inputs[i][0]) == i, "Render contract input order changed");
        original << i << ',' << quote(inputs[i][1]) << ',' << inputs[i][2] << '\n';
        poses << i;
        for (auto x : photo.sampling_poses[i])
            poses << ',' << x;
        poses << '\n';
        const auto &f = photo.frames[i];
        require(std::isfinite(f.matched_information_penalty) && f.matched_information_penalty >= 1,
                "Render contract has unmeasured information");
        frames << i << ',' << f.stable_key << ',' << f.native_measured << ',' << f.measurements << ','
               << f.native_clipped << ',' << f.introduced_clipping << ',' << f.canonical_quantization_sigma
               << ',' << f.minimum_evidence_snr << ',' << f.matched_information_penalty;
        for (auto x : f.map.gain)
            frames << ',' << x;
        for (auto x : f.map.bias)
            frames << ',' << x;
        frames << '\n';
        const auto *d = photo.source_deformations.empty() || !photo.source_deformations[i]
                            ? nullptr
                            : &*photo.source_deformations[i];
        if (!d)
            field_meta << i << ",0,0,0,0,0\n";
        else {
            field_meta << i << ',' << d->centres.size() << ',' << d->radius << ',' << d->lipschitz_bound
                       << ',' << d->displacement_bound.x << ',' << d->displacement_bound.y << '\n';
            for (std::size_t k = 0; k < d->centres.size(); ++k)
                coefficients << i << ',' << k << ',' << d->centres[k].x << ',' << d->centres[k].y << ','
                             << d->coefficients[k].x << ',' << d->coefficients[k].y << '\n';
        }
    }
    meta << "version,reference,anchor,attempts,deformed,native_correspondences,per_channel_clipping,"
            "warnings\n"
         << (extended ? 3 : !photo.source_meshes.empty() ? 2 : 1) << ',' << photo.reference << ',' << photo.canonical_anchor
         << ',' << photo.attempts << ','
         << (!photo.source_meshes.empty()                         ? 2
             : photo.sampling_geometry == "deformed_series_poses" ? 1
                                                                  : 0)
         << ',' << (photo.correspondence_policy == "native_adaptive_geometry") << ','
         << (photo.clipping_policy == "per_channel") << ',' << photo.warnings.size() << '\n';
    producer << "status,raw_samples_retained_with_producer\n" << quote(std::string(photo.status)) << ",1\n";
    finish(original);
    finish(poses);
    finish(frames);
    finish(meta);
    finish(field_meta);
    finish(coefficients);
    finish(producer);
    if (extended) {
        std::ofstream operation(root / "correspondence-operator.csv");
        operation << "descriptor,window_radius,cohort_selection\n" << photo.correspondence_descriptor << ','
                  << photo.correspondence_window_radius << ',' << photo.cohort_selection << '\n';
        finish(operation);
    }
    std::ofstream manifest(root / "manifest.csv");
    manifest << "file,sha256\n";
    for (auto name : files)
        manifest << name << ',' << file_sha256(root / name) << '\n';
    if (!photo.source_meshes.empty())
        for (auto name : {"source-mesh/frames.csv", "source-mesh/vertices.csv"})
            manifest << name << ',' << file_sha256(root / name) << '\n';
    if (extended) manifest << "correspondence-operator.csv," << file_sha256(root / "correspondence-operator.csv") << '\n';
    finish(manifest);
}
struct Loaded {
    SeriesPhotometry photo;
    std::size_t producer_warnings = 0;
};
inline Loaded read(const fs::path &root, const Table &inputs, std::span<const RgbImage> images,
                   std::span<const Homography> poses, std::span<const std::optional<LocalDeformation>> fields,
                   std::span<const ForwardSourceMesh> meshes = {}) {
    const auto manifest = csv(root / "manifest.csv", 2);
    const auto meta = csv(root / "meta.csv", 8);
    require(meta.size() == 1, "Missing colour contract schema metadata");
    const auto version = index(meta[0][0]);
    const bool extended = version == 3;
    require(extended || version == (meshes.empty() ? 1 : 2), "Unknown colour render contract schema");
    require(manifest.size() == files.size() + (meshes.empty() ? 0 : 2) + std::size_t(extended),
            "Incomplete colour render contract manifest");
    for (std::size_t i = 0; i < files.size(); ++i)
        require(manifest[i][0] == files[i] && manifest[i][1] == file_sha256(root / files[i]),
                "Colour render contract integrity check failed");
    if (extended) {
        const auto k = files.size() + (meshes.empty() ? 0 : 2);
        require(manifest[k][0] == "correspondence-operator.csv" &&
                    manifest[k][1] == file_sha256(root / "correspondence-operator.csv"),
                "Colour correspondence operator integrity check failed");
    }
    if (!meshes.empty()) {
        const std::array<const char *, 2> names{"source-mesh/frames.csv", "source-mesh/vertices.csv"};
        for (std::size_t k = 0; k < 2; ++k)
            require(manifest[files.size() + k][0] == names[k] &&
                        manifest[files.size() + k][1] == file_sha256(root / names[k]),
                    "Mesh render contract integrity check failed");
        const auto stored_meshes = source_mesh_fixture(root / "source-mesh");
        require(stored_meshes.size() == meshes.size(), "Cached colour mesh source count differs");
        for (std::size_t f = 0; f < meshes.size(); ++f)
            require(same_source_mesh(stored_meshes[f], meshes[f]),
                    "Cached colour belongs to different source mesh coordinates");
    }
    const auto old_inputs = csv(root / "inputs.csv", 3), stored = csv(root / "poses.csv", 10),
               frames = csv(root / "frames.csv", 15),
               controls = csv(root / "deformation-coefficients.csv", 6),
               fm = csv(root / "deformation-frames.csv", 6);
    require(
                images.size() == inputs.size() && stored.size() == inputs.size() &&
                frames.size() == inputs.size() && old_inputs.size() == inputs.size() &&
                fm.size() == inputs.size(),
            "Colour render contract schema/source mismatch");
    Loaded loaded;
    auto &out = loaded.photo;
    out.supported = true;
    out.status = "loaded_render_contract_without_raw_calibration_samples";
    out.reference = index(meta[0][1]);
    out.canonical_anchor = index(meta[0][2]);
    out.attempts = index(meta[0][3]);
    require(index(meta[0][4]) <= 2 && (index(meta[0][4]) == 2) == !meshes.empty(),
            "Cached colour geometry kind differs");
    out.sampling_geometry = !meshes.empty()     ? "mesh_series_poses"
                            : index(meta[0][4]) ? "deformed_series_poses"
                                                : "series_poses";
    out.source_meshes.assign(meshes.begin(), meshes.end());
    out.correspondence_policy = index(meta[0][5]) ? "native_adaptive_geometry" : "fixed_warp_overlap";
    if (extended) {
        const auto operation = csv(root / "correspondence-operator.csv", 3);
        require(operation.size() == 1, "Incomplete colour correspondence operator");
        const auto &descriptor = operation[0][0], &selection = operation[0][2];
        require(descriptor == "pixel_values" || descriptor == "none" || descriptor == "colour_window_means_v1",
                "Unknown cached correspondence descriptor");
        require(selection == "geometry_only_v1" || selection == "none" || selection == "training_colour_consistency_v2",
                "Unknown cached colour cohort selection");
        out.correspondence_descriptor = descriptor == "pixel_values" ? "pixel_values"
            : descriptor == "none" ? "none" : "colour_window_means_v1";
        out.cohort_selection = selection == "geometry_only_v1" ? "geometry_only_v1"
            : selection == "none" ? "none" : "training_colour_consistency_v2";
        out.correspondence_window_radius = index(operation[0][1]);
        require(out.correspondence_descriptor == "colour_window_means_v1"
                    ? out.correspondence_window_radius >= 1 && out.correspondence_window_radius <= 4
                    : out.correspondence_window_radius == 0, "Invalid cached colour measurement support");
    }
    out.clipping_policy = index(meta[0][6]) ? "per_channel" : "rgb_joint";
    loaded.producer_warnings = index(meta[0][7]);
    out.warnings = {"raw_calibration_samples_are_retained_with_the_contract_producer"};
    const auto independent = reference_deformation::read(root, inputs.size());
    out.source_deformations.resize(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        require(index(inputs[i][0]) == i && index(old_inputs[i][0]) == i &&
                    inputs[i][2] == old_inputs[i][2] && index(stored[i][0]) == i && index(frames[i][0]) == i,
                "Colour render contract input ordering/identity changed");
        Homography h{};
        for (std::size_t k = 0; k < 9; ++k)
            h[k] = number(stored[i][k + 1]);
        out.sampling_poses.push_back(h);
        SeriesColourFrame f;
        const auto &key = frames[i][1];
        const auto parsed = std::from_chars(key.data(), key.data() + key.size(), f.stable_key);
        require(parsed.ec == std::errc{} && parsed.ptr == key.data() + key.size(),
                "Invalid colour render contract fingerprint");
        f.native_measured = index(frames[i][2]) != 0;
        f.measurements = index(frames[i][3]);
        f.native_clipped = index(frames[i][4]);
        f.introduced_clipping = index(frames[i][5]);
        f.canonical_quantization_sigma = number(frames[i][6]);
        f.minimum_evidence_snr = number(frames[i][7]);
        f.matched_information_penalty = number(frames[i][8]);
        for (unsigned c = 0; c < 3; ++c) {
            f.map.gain[c] = number(frames[i][9 + c]);
            f.map.bias[c] = number(frames[i][12 + c]);
        }
        require(f.stable_key == rgb8_fingerprint(images[i]),
                "Colour render contract RGB fingerprint changed");
        out.frames.push_back(f);
        if (independent[i]) {
            LocalDeformation d;
            d.radius = number(fm[i][2]);
            d.lipschitz_bound = number(fm[i][3]);
            d.displacement_bound = {number(fm[i][4]), number(fm[i][5])};
            for (const auto &r : controls)
                if (index(r[0]) == i) {
                    d.centres.push_back({number(r[2]), number(r[3])});
                    d.coefficients.push_back({number(r[4]), number(r[5])});
                }
            (void)local_displacement(d, {.5, .5});
            out.source_deformations[i] = std::move(d);
        }
    }
    if (!meshes.empty())
        out.source_deformations.clear();
    require(series_photometry_geometry_matches(out, poses, fields, meshes),
            "Cached colour calibration belongs to a different warp");
    (void)supported_series_colour_maps(out);
    return loaded;
}
} // namespace verification::colour_contract
