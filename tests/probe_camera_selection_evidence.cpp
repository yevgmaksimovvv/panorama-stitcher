#include "json_root_flag.hpp"
#include "native_probe_io.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include <cctype>
#include <iomanip>
#include <iostream>
#include <sstream>
using namespace panorama;
using namespace verification::native_io;
namespace {
std::string decimal(double value) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(6) << value;
    return out.str();
}
std::string read(const fs::path &p) {
    std::ifstream input(p);
    require(bool(input), "Missing model-selection header");
    return {(std::istreambuf_iterator<char>(input)), {}};
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc >= 5 && (argc - 2) % 3 == 0 && (argc - 2) / 3 <= 8,
                "Supply new output and LABEL SELECTION_DIRECTORY RGB_SERIES_DIRECTORY triples");
        const auto output = fs::weakly_canonical(argv[1]);
        require(!fs::exists(output), "Camera selection illustration must be new");
        using namespace panorama::detail::raster;
        const auto count = std::size_t((argc - 2) / 3);
        Canvas canvas(1680, 150 + 190 * count);
        canvas.text(20, 20, "CAMERA FAMILY CHOICE / BEFORE THE SINGLE ORIGINAL RGB AUDIT", 2);
        canvas.text(20, 60,
                    "THREE SPATIAL FOLDS / TRAINING-ONLY SEEDS / SIMPLER MODEL WITHIN ONE STANDARD ERROR", 1);
        canvas.text(20, 90, "NUMBERS ARE TRACK-BALANCED HUBER LOSS / BAR SCALE IS SEPARATE FOR EACH ROW", 1);
        for (std::size_t row = 0; row < count; ++row) {
            const std::string label = argv[2 + 3 * row];
            require(label.size() <= 24 &&
                        std::all_of(label.begin(), label.end(),
                                    [](unsigned char c) { return std::isalnum(c) || c == '-' || c == ' '; }),
                    "Unsupported evidence label");
            const auto selection = fs::canonical(argv[3 + 3 * row]),
                       images = fs::canonical(argv[4 + 3 * row]);
            const auto scores = csv(selection / "family-scores.csv", 5),
                       frames = csv(selection / "frames.csv", 3);
            require(scores.size() == 2 && !frames.empty() && scores[0][0] == "pinhole" &&
                        scores[1][0] == "division",
                    "Selection family schema changed");
            const auto photo = read_rgb8(images / "F0.png");
            const auto measured = selection.parent_path() / "native-audit/sources.csv";
            const auto bindings = csv(
                fs::exists(measured) ? measured : images / "rotation-camera-review/native-audit/sources.csv",
                4);
            require(!bindings.empty() && index(bindings[0][1]) == photo.width &&
                        index(bindings[0][2]) == photo.height && index(frames[0][1]) == photo.width &&
                        index(frames[0][2]) == photo.height &&
                        std::stoull(bindings[0][3]) == rgb8_fingerprint(photo),
                    "Illustrated RGB differs from measured sources");
            const auto y = 120 + 190 * row;
            canvas.text(20, y, label, 2);
            canvas.fit(photo, 20, y + 25, 250, 145);
            double maximum = 0;
            for (const auto &s : scores)
                if (index(s[1]))
                    maximum = std::max(maximum, number(s[2]) + number(s[3]));
            maximum = std::max(1e-12, 1.1 * maximum);
            int chosen = -1;
            for (unsigned family = 0; family < 2; ++family) {
                const auto &s = scores[family];
                const auto yy = y + 15 + 65 * family;
                if (index(s[4]))
                    chosen = int(family);
                const auto name = family ? "DIVISION" : "PINHOLE";
                if (!index(s[1])) {
                    canvas.text(310, yy, std::string(name) + " / UNQUALIFIED", 2, muted);
                    continue;
                }
                const auto mean = number(s[2]), se = number(s[3]);
                canvas.text(310, yy, std::string(name) + " " + decimal(mean) + " / SE " + decimal(se), 1);
                canvas.rectangle(310, yy + 19, 620, 18, {220, 228, 235});
                const auto width = std::size_t(std::clamp(mean / maximum, 0., 1.) * 620);
                canvas.rectangle(310, yy + 19, width, 18, index(s[4]) ? blue : Colour{105, 145, 180});
                const auto low = std::size_t(std::clamp((mean - se) / maximum, 0., 1.) * 620),
                           high = std::size_t(std::clamp((mean + se) / maximum, 0., 1.) * 620);
                canvas.rectangle(310 + low, yy + 26, high - low + 1, 3, ink);
                canvas.rectangle(310 + low, yy + 22, 2, 11, ink);
                canvas.rectangle(310 + high, yy + 22, 2, 11, ink);
            }
            canvas.text(1010, y + 20,
                        chosen < 0 ? "NO QUALIFIED CAMERA"
                        : chosen   ? "CHOICE: DIVISION"
                                   : "CHOICE: PINHOLE",
                        2);
            const auto pairs = selection.parent_path() / "native-audit/pairs.csv";
            if (fs::exists(pairs)) {
                const auto rows = csv(pairs, 17);
                std::size_t supported = 0, required = 0;
                for (const auto &p : rows)
                    if (index(p[3])) {
                        ++required;
                        supported += bool(index(p[5]));
                    }
                const auto state = read(selection.parent_path() / "metrics.json");
                const bool accepted = verification::json_root_flag(state, "native_image_supported");
                canvas.text(1010, y + 70,
                            "RGB " + std::to_string(supported) + " / " + std::to_string(required) +
                                (accepted ? " SUPPORTED" : " REFUSED"),
                            2, accepted ? Colour{25, 130, 65} : Colour{190, 45, 40});
            } else
                canvas.text(1010, y + 70, "RGB NOT RUN", 2, muted);
            canvas.text(1010, y + 112, "MODEL CHOICE DOES NOT GRANT PANORAMA PUBLICATION", 1);
        }
        canvas.text(
            20, 130 + 190 * count,
            "ASTRO CONTROLS COME FROM ONE PHOTO / OTHER ROWS ARE CAPTURED SCENES / RGB GATES UNCHANGED", 1);
        fs::create_directories(output);
        canvas.save(output / "camera-family-selection.png");
        std::cout << "Source-bound camera selection figure / " << count << " scenes\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
