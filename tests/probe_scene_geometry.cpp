#include "native_probe_io.hpp"
#include "panorama/scene_geometry_io.hpp"
#include <iostream>
using namespace panorama;
using namespace verification::native_io;
int main(int argc, char **argv) {
    try {
        require(argc == 3, "Supply saved ordinary series and new scene geometry selection output");
        const auto input = fs::canonical(argv[1]), output = fs::weakly_canonical(argv[2]);
        require(!fs::exists(output), "Scene output must be new");
        const auto init = input / "rotation-camera-review/initialization";
        const auto context = csv(init / "context.csv", 3), matches = csv(init / "fitting-matches.csv", 7),
                   sizes = csv(input / "rotation-camera-review/native-audit/sources.csv", 4);
        require(context.size() == 1 && index(context[0][1]) == sizes.size(),
                "Scene geometry source context differs");
        std::vector<SeriesFrame> frames;
        std::vector<SeriesFitMatch> points;
        for (const auto &s : sizes)
            frames.push_back({index(s[1]), index(s[2])});
        for (const auto &m : matches)
            points.push_back({index(m[0]),
                              index(m[1]),
                              {{number(m[2]), number(m[3])}, {number(m[4]), number(m[5])}},
                              number(m[6])});
        std::cout << "Scene CV / all " << points.size()
                  << " matching observations / no original RGB or all-data seed loaded" << std::endl;
        const auto selection = select_scene_geometry(frames, points, index(context[0][0]));
        write_scene_geometry_selection(output, selection);
        std::cout << selection.status << " / "
                  << (selection.selected ? scene_geometry_family_name(*selection.selected) : "none") << '\n';
        for (const auto &s : selection.candidates) {
            std::cout << scene_geometry_family_name(s.family) << " / qualified " << s.qualified << " / "
                      << s.mean_loss << " SE " << s.standard_error << '\n';
            for (const auto &f : s.folds)
                std::cout << "  " << f.status << " / " << f.validation_loss << '\n';
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
