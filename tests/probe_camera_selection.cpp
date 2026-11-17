#include "native_probe_io.hpp"
#include "panorama/rotation_camera_selection_io.hpp"
#include <iostream>
using namespace panorama;
using namespace verification::native_io;
int main(int argc, char **argv) {
    try {
        require(argc == 3, "Supply saved ordinary series and new numeric camera selection output");
        const auto root = fs::canonical(argv[1]), output = fs::weakly_canonical(argv[2]);
        require(!fs::exists(output), "Camera selection output must be new");
        const auto init = root / "rotation-camera-review/initialization";
        const auto context = csv(init / "context.csv", 3), points = csv(init / "fitting-matches.csv", 7),
                   sizes = csv(root / "rotation-camera-review/native-audit/sources.csv", 4);
        require(context.size() == 1 && index(context[0][1]) == sizes.size(),
                "Camera selection numeric source context differs");
        std::vector<SeriesFrame> frames;
        std::vector<SeriesFitMatch> matches;
        for (std::size_t f = 0; f < sizes.size(); ++f) {
            require(index(sizes[f][0]) == f, "Camera selection source order differs");
            frames.push_back({index(sizes[f][1]), index(sizes[f][2])});
        }
        for (const auto &p : points)
            matches.push_back({index(p[0]),
                               index(p[1]),
                               {{number(p[2]), number(p[3])}, {number(p[4]), number(p[5])}},
                               number(p[6])});
        std::cout << "Numeric model selection / " << matches.size()
                  << " original-coordinate observations / no RGB or all-data seed loaded" << std::endl;
        const auto selection = select_rotation_camera_family(frames, matches, index(context[0][0]));
        write_rotation_camera_selection(output, selection);
        std::cout << selection.status << " / groups " << selection.tracks.size() << '\n';
        for (const auto &m : selection.candidates) {
            std::cout << rotation_camera_family_name(m.family) << " mean " << m.mean_loss << " SE "
                      << m.standard_error << '\n';
            for (std::size_t f = 0; f < m.folds.size(); ++f) {
                const auto &r = m.folds[f];
                std::cout << "  fold " << f << " train " << r.training_observations << " validation "
                          << r.validation_observations << " groups " << r.validation_tracks << " / "
                          << r.status << '\n';
            }
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
