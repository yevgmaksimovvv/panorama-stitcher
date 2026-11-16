#include "colour_render_contract.hpp"
#include <chrono>
#include <iostream>

namespace {
using namespace panorama;
using namespace verification::native_io;
namespace contract = verification::colour_contract;
struct Temporary {
    fs::path path = fs::temp_directory_path() /
                    ("panorama-colour-contract-" +
                     std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    ~Temporary() {
        std::error_code error;
        fs::remove_all(path, error);
    }
};
template <class F> void rejects(F action, const char *message) {
    bool refused = false;
    try {
        action();
    } catch (const std::exception &) {
        refused = true;
    }
    require(refused, message);
}
void controls() {
    Temporary temporary;
    const auto folder = temporary.path / "contract";
    std::vector<RgbImage> images;
    std::vector<Homography> poses;
    std::vector<std::optional<LocalDeformation>> fields(5);
    Table inputs;
    SeriesPhotometry photo;
    photo.supported = true;
    photo.status = "analytical_render_contract_control";
    photo.reference = photo.canonical_anchor = 0;
    photo.attempts = 320;
    photo.sampling_geometry = "deformed_series_poses";
    photo.correspondence_policy = "native_adaptive_geometry";
    for (std::size_t i = 0; i < 5; ++i) {
        RgbImage image{8, 8, std::vector<std::uint8_t>(8 * 8 * 3)};
        for (std::size_t k = 0; k < image.pixels.size(); ++k)
            image.pixels[k] = std::uint8_t((k * 13 + i * 29) % 256);
        images.push_back(image);
        auto h = identity_homography;
        h[2] = i * 4;
        poses.push_back(h);
        SeriesColourFrame f;
        f.stable_key = rgb8_fingerprint(image);
        require(f.stable_key > 256'000'000, "Fingerprint round-trip no longer exercises uint64 parsing");
        f.native_measured = true;
        f.measurements = 64;
        f.canonical_quantization_sigma = .001;
        f.minimum_evidence_snr = 2;
        f.matched_information_penalty = 1 + .1 * i;
        if (i) {
            f.map.gain = {1.1, .9, 1.05};
            f.map.bias = {-.01, .02, .03};
        }
        photo.frames.push_back(f);
        inputs.push_back(
            {std::to_string(i), "analytical-input-" + std::to_string(i), std::string(64, char('a' + i))});
    }
    LocalDeformation d;
    d.radius = .25;
    d.centres = {{.5, .5}};
    d.coefficients = {{.001, -.0002}};
    require(certify_local_deformation(d), "Analytical contract field has no certificate");
    fields[1] = d;
    photo.sampling_poses = poses;
    photo.source_deformations = fields;
    contract::write(folder, inputs, photo);
    const auto loaded = contract::read(folder, inputs, images, poses, fields);
    require(loaded.photo.frames.size() == 5 &&
                loaded.photo.correspondence_policy == photo.correspondence_policy &&
                loaded.photo.sampling_poses == poses && loaded.photo.attempts == photo.attempts,
            "Render contract changed measured metadata");
    for (std::size_t i = 0; i < 5; ++i)
        require(loaded.photo.frames[i].map.gain == photo.frames[i].map.gain &&
                    loaded.photo.frames[i].map.bias == photo.frames[i].map.bias &&
                    loaded.photo.frames[i].stable_key == photo.frames[i].stable_key &&
                    loaded.photo.frames[i].matched_information_penalty ==
                        photo.frames[i].matched_information_penalty,
                "Render contract did not round-trip exact render parameters");
    auto stale_poses = poses;
    stale_poses[2][2] += .001;
    rejects([&] { (void)contract::read(folder, inputs, images, stale_poses, fields); },
            "Stale cached pose accepted");
    auto stale_fields = fields;
    stale_fields[1]->centres[0].x += .001;
    rejects([&] { (void)contract::read(folder, inputs, images, poses, stale_fields); },
            "Moved cached kernel accepted");
    auto changed_images = images;
    changed_images[3].pixels[17] ^= 1;
    rejects([&] { (void)contract::read(folder, inputs, changed_images, poses, fields); },
            "Changed cached original RGB accepted");
    auto changed_inputs = inputs;
    changed_inputs[4][2][0] = 'f';
    rejects([&] { (void)contract::read(folder, changed_inputs, images, poses, fields); },
            "Changed cached SHA identity accepted");
    const auto frame_file = folder / "frames.csv";
    {
        std::ofstream append(frame_file, std::ios::app);
        append << "tampered\n";
        finish(append);
    }
    rejects([&] { (void)contract::read(folder, inputs, images, poses, fields); },
            "Tampered cached render map accepted");
    auto mesh_photo = photo;
    mesh_photo.source_deformations.clear();
    mesh_photo.sampling_geometry = "mesh_series_poses";
    for (std::size_t f = 0; f < images.size(); ++f) {
        const auto w = images[f].width, h = images[f].height;
        std::vector<Point2d> nodes;
        for (unsigned y = 0; y < 3; ++y)
            for (unsigned x = 0; x < 3; ++x)
                nodes.push_back({-.5 + double(x) / 2 * w + 4 * f, -.5 + double(y) / 2 * h});
        mesh_photo.source_meshes.emplace_back(w, h, 3, 3, nodes);
    }
    const auto mesh_root = temporary.path / "mesh-contract";
    contract::write(mesh_root, inputs, mesh_photo);
    const auto mesh_loaded = contract::read(mesh_root, inputs, images, poses, {}, mesh_photo.source_meshes);
    require(mesh_loaded.photo.source_meshes.size() == 5 &&
                mesh_loaded.photo.sampling_geometry == "mesh_series_poses",
            "Mesh colour contract changed the measured geometry kind");
    rejects([&] { (void)contract::read(mesh_root, inputs, images, poses, {}); },
            "Mesh colour cache was reused without its geometry snapshot");
    auto moved = mesh_photo.source_meshes;
    auto nodes = std::vector<Point2d>(moved[2].vertices().begin(), moved[2].vertices().end());
    nodes[4].x += .01;
    moved[2] = ForwardSourceMesh(8, 8, 3, 3, nodes);
    rejects([&] { (void)contract::read(mesh_root, inputs, images, poses, {}, moved); },
            "Changed mesh silently reused cached colour calibration");
    auto mean_photo = mesh_photo;
    mean_photo.correspondence_descriptor = "colour_window_means_v1";
    mean_photo.correspondence_window_radius = 3;
    mean_photo.cohort_selection = "training_colour_consistency_v2";
    const auto mean_root = temporary.path / "mean-contract";
    contract::write(mean_root, inputs, mean_photo);
    const auto mean_loaded = contract::read(mean_root, inputs, images, poses, {}, mean_photo.source_meshes);
    require(mean_loaded.photo.correspondence_descriptor == mean_photo.correspondence_descriptor &&
                mean_loaded.photo.correspondence_window_radius == 3 &&
                mean_loaded.photo.cohort_selection == mean_photo.cohort_selection,
            "Immutable colour cache lost its measurement/cohort provenance");
    {
        std::ofstream changed(mean_root / "correspondence-operator.csv", std::ios::app);
        changed << "tampered\n";
    }
    rejects([&] { (void)contract::read(mean_root, inputs, images, poses, {}, mean_photo.source_meshes); },
            "Changed colour measurement operator accepted without matching integrity binding");
    std::cout
        << "Exact colour contract round-trip; stale pose/kernel/mesh/RGB/SHA and modified map refused\n";
}
} // namespace
int main() {
    try {
        controls();
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
