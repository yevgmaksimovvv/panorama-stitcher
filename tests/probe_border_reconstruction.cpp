#include "colour_render_contract.hpp"
#include "image_feature_fixture.hpp"
#include "panorama/native_border_reconstruction.hpp"
#include <iomanip>
#include <iostream>
using namespace panorama;
using namespace verification::native_io;
int main(int argc, char **argv) {
    try {
        require(argc == 5,
                "Usage: panorama_probe_border_reconstruction FEATURES SAVED_RENDER COLOUR_CONTRACT NEW_CSV");
        const auto features = fs::canonical(argv[1]), render = fs::canonical(argv[2]),
                   contract = fs::canonical(argv[3]);
        const fs::path output(argv[4]);
        require(!fs::exists(output), "Border reconstruction probe output must be new");
        const auto data = verification::image_feature_fixture(features);
        const auto meshes = verification::source_mesh_fixture(render / "composition/source-mesh");
        std::vector<Homography> poses;
        for (const auto &frame : data.frames)
            poses.push_back(frame.pose);
        const auto colour =
            verification::colour_contract::read(contract, csv(features / "training-inputs.csv", 3),
                                                data.images, poses, {}, meshes)
                .photo;
        const auto canvas = csv(render / "canvas.csv", 4);
        require(canvas.size() == 1, "Missing original canvas coordinates");
        const auto ox = number(canvas[0][0]), oy = number(canvas[0][1]);
        const auto width = index(canvas[0][2]);
        const auto rows = csv(render / "composition/subpixel-seam-observations.csv", 23);
        std::array<double, 256> lookup{};
        for (std::size_t c = 0; c < 256; ++c)
            lookup[c] = srgb_to_linear(c / 255.);
        const auto sample = [&](std::size_t f, Point2d p, NativeBorderReconstruction mode) {
            const auto q = source_mesh_original_coordinate(meshes[f], p, 256);
            require(q.has_value(), "Border probe point is outside acquired source cells");
            auto value = reconstruct_native_border(data.images[f], q->x, q->y, lookup, mode).linear_rgb;
            for (unsigned c = 0; c < 3; ++c)
                value[c] = colour.frames[f].map.gain[c] * value[c] + colour.frames[f].map.bias[c];
            return value;
        };
        fs::create_directories(output.parent_path());
        std::ofstream out(output);
        out << std::setprecision(17)
            << "first,second,source,target,fraction,constant_cross_jump,limited_cross_jump,constant_excess,"
               "limited_excess,unchanged_seam_limit\n";
        double maximum_old_error = 0;
        for (const auto &r : rows) {
            const auto p = index(r[0]), q = index(r[1]), s = index(r[2]), t = index(r[3]);
            const auto fraction = number(r[4]);
            const Point2d a{ox + p % width, oy + p / width}, b{ox + q % width, oy + q / width},
                at{std::lerp(a.x, b.x, fraction), std::lerp(a.y, b.y, fraction)};
            std::array<double, 2> excess{}, cross{};
            for (unsigned mode = 0; mode < 2; ++mode) {
                const auto kind = mode ? NativeBorderReconstruction::monotone_linear
                                       : NativeBorderReconstruction::constant_edge;
                const std::array values{sample(s, a, kind), sample(s, at, kind), sample(t, at, kind),
                                        sample(t, b, kind)};
                for (unsigned c = 0; c < 3; ++c) {
                    const auto native =
                        std::abs(values[0][c] - values[1][c]) + std::abs(values[2][c] - values[3][c]);
                    const auto jump = std::abs(values[0][c] - values[3][c]);
                    cross[mode] = std::max(cross[mode], jump);
                    excess[mode] = std::max(excess[mode], jump - native);
                    if (mode == 0)
                        for (unsigned k = 0; k < 4; ++k)
                            maximum_old_error = std::max(maximum_old_error,
                                                         std::abs(values[k][c] - number(r[11 + 3 * k + c])));
                }
            }
            out << p << ',' << q << ',' << s << ',' << t << ',' << fraction << ',' << cross[0] << ','
                << cross[1] << ',' << excess[0] << ',' << excess[1] << ",0.06\n";
            std::cout << "Original immutable edge " << p << '-' << q << " constant/limited excess "
                      << excess[0] << '/' << excess[1] << " (limit unchanged .06)\n";
        }
        finish(out);
        require(maximum_old_error < 2e-6, "New probe does not reproduce the original source RGB ledger");
        std::cout << "Original source ledger reproduced; maximum error " << maximum_old_error << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
