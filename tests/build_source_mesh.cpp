#include "image_feature_fixture.hpp"
#include "mesh_fixture.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/inverse_mesh.hpp"
#include "panorama/native_mesh_construction.hpp"
#include <algorithm>
#include <atomic>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <thread>
using namespace panorama;
using namespace verification::native_io;
int main(int argc, char **argv) {
    try {
        require(argc == 3 || argc == 4,
                "Usage: panorama_build_source_mesh IMAGE_FEATURE_RUN NEW_OUTPUT [COARSE_MESH_SEED]");
        const auto input = fs::canonical(argv[1]), root = fs::weakly_canonical(argv[2]);
        require(!fs::exists(root), "Source mesh output must be new");
        const auto data = verification::image_feature_fixture(input);
        const LocalProjectiveConfig method;
        const LocalProjectiveModel model(data.frames, data.observations, data.reference, method);
        std::vector<ForwardSourceMesh> previous;
        if (argc == 4) {
            const auto seed = fs::canonical(argv[3]);
            require(csv(seed / "training-inputs.csv", 3) == csv(input / "training-inputs.csv", 3),
                    "Coarse numerical seed original binding differs");
            previous = verification::source_mesh_fixture(seed);
            require(previous.size() == data.images.size(), "Coarse numerical seed source slots differ");
        }
        const auto construction = build_native_source_meshes(model, {}, [](const NativeMeshConstructionProgress &p) {
            std::cout << p.phase << " F" << p.frame << ' ' << p.completed << '/' << p.total << std::endl;
        }, previous);
        require(construction.complete, construction.status.data());
        const auto &meshes = construction.meshes;
        const bool complete = construction.complete;
        const auto total_vertices = construction.source_vertices;
        fs::create_directories(root);
        fs::copy_file(input / "training-inputs.csv", root / "training-inputs.csv");
        std::ofstream coords(root / "vertices.csv"), frames(root / "frames.csv");
        coords << std::setprecision(17) << "frame,column,row,reference_x,reference_y\n";
        frames << std::setprecision(17) << "frame,width,height,columns,rows,injective,min_jacobian,status\n";
        for (std::size_t f = 0; f < meshes.size(); ++f) {
            const auto &mesh = meshes[f];
            const auto &d = mesh.domain();
            const auto &c = mesh.certificate();
            for (std::size_t y = 0; y < d.rows; ++y)
                for (std::size_t x = 0; x < d.columns; ++x) {
                    const auto p = mesh.vertices()[y * d.columns + x];
                    coords << f << ',' << x << ',' << y << ',' << p.x << ',' << p.y << '\n';
                }
            frames << f << ',' << mesh.width() << ',' << mesh.height() << ',' << d.columns << ','
                   << d.rows << ',' << c.injective << ',' << c.minimum_jacobian << ',' << c.status << '\n';
        }
        finish(coords);
        finish(frames);
        using namespace detail::raster;
        Canvas review(1230, 80 + 350 * ((meshes.size() + 2) / 3));
        review.rectangle(0, 0, 1230, 64, ink);
        review.text(16, 18, "COMPLETE ORIGINAL DOMAINS / COMMON REFERENCE MESH", 2, white);
        double left = 0, top = 0, right = 0, bottom = 0;
        bool first = true;
        for (std::size_t f = 0; f < meshes.size(); ++f) {
            const auto &mesh = meshes[f];
            for (auto p : mesh.vertices()) {
                if (first) {
                    left = right = p.x;
                    top = bottom = p.y;
                    first = false;
                }
                left = std::min(left, p.x);
                right = std::max(right, p.x);
                top = std::min(top, p.y);
                bottom = std::max(bottom, p.y);
            }
            const auto x = 10 + 410 * (f % 3), y = 80 + 350 * (f / 3);
            review.text(
                x, y,
                "F" + std::to_string(f) +
                    (mesh.certificate().injective ? " / WHOLE PHOTO - INJECTIVE" : " / GEOMETRY REFUSED"),
                1);
            review.fit(data.images[f], x, y + 24, 400, 310);
        }
        write_rgb_png(root / "originals-review.png", review.image);
        left = std::floor(left);
        top = std::floor(top);
        right = std::ceil(right);
        bottom = std::ceil(bottom);
        require((right - left + 1) * (bottom - top + 1) <= 8'000'000, "Source mesh canvas budget exceeded");
        const auto width = std::size_t(right - left + 1), height = std::size_t(bottom - top + 1);
        RgbImage checker{width, height, std::vector<std::uint8_t>(3 * width * height, 40)};
        std::size_t covered = 0;
        for (std::size_t y = 0; y < height; ++y)
            for (std::size_t x = 0; x < width; ++x) {
                std::vector<std::array<std::uint8_t, 3>> candidates;
                for (std::size_t f = 0; f < meshes.size(); ++f) {
                    const auto p =
                        source_mesh_original_coordinate(meshes[f], {left + double(x), top + double(y)});
                    const auto &im = data.images[f];
                    if (!p || p->x < 0 || p->y < 0 || p->x > im.width - 1 || p->y > im.height - 1)
                        continue;
                    const auto ix = std::size_t(std::llround(p->x)), iy = std::size_t(std::llround(p->y));
                    const auto offset = 3 * (iy * im.width + ix);
                    candidates.push_back({im.pixels[offset], im.pixels[offset + 1], im.pixels[offset + 2]});
                }
                if (candidates.empty())
                    continue;
                ++covered;
                const auto &rgb = candidates[((x / 32) + (y / 32)) % candidates.size()];
                std::copy(rgb.begin(), rgb.end(),
                          checker.pixels.begin() + std::ptrdiff_t(3 * (y * width + x)));
            }
        write_rgb_png(root / "registered-checkerboard.png", checker);
        std::ofstream meta(root / "mesh.json");
        meta << "{\"image_only_registration\":true,\"evaluation_coordinates_consumed\":false,\"reference\":"
             << data.reference << ",\"frames\":" << meshes.size() << ",\"vertices\":" << total_vertices
             << ",\"all_sources_injective\":" << (complete ? "true" : "false")
             << ",\"complete_original_domain_per_frame\":true,\"covered_pixels\":" << covered
             << ",\"exact_source_node_refinement\":true,\"source_grid_step_px\":16,\"source_node_solver_"
                "tolerance_px\":0.0001"
             << ",\"huber_native_threshold\":" << method.optimization.huber_native_threshold
             << ",\"observation_sha256\":\""
             << verification::file_sha256(input / "native-anchor-training.csv")
             << "\",\"feature_run\":" << quote(input.string())
             << ",\"accuracy_certified\":false,\"final_panorama\":false}\n";
        finish(meta);
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
