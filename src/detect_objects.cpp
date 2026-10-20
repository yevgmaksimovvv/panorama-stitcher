#include "panorama/codecs.hpp"
#include "panorama/objects.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {
using namespace panorama;
void draw(RgbImage &out, const ObjectDetection &d, std::size_t id) {
    const auto x0 = static_cast<std::size_t>(d.box.left), y0 = static_cast<std::size_t>(d.box.top),
               x1 = std::min(out.width - 1, static_cast<std::size_t>(d.box.right)),
               y1 = std::min(out.height - 1, static_cast<std::size_t>(d.box.bottom));
    const std::array<std::uint8_t, 3> c{static_cast<std::uint8_t>(50 + (d.category * 91) % 180),
                                        static_cast<std::uint8_t>(60 + (d.category * 43) % 180),
                                        static_cast<std::uint8_t>(60 + (d.category * 131) % 180)};
    const auto pixel = [&](std::size_t x, std::size_t y) {
        if (x < out.width && y < out.height)
            for (std::size_t k = 0; k < 3; ++k)
                out.pixels[3 * (y * out.width + x) + k] = c[k];
    };
    for (std::size_t x = x0; x <= x1; ++x)
        for (std::size_t t = 0; t < 2; ++t) {
            pixel(x, std::min(y0 + t, out.height - 1));
            pixel(x, y1 >= t ? y1 - t : 0);
        }
    for (std::size_t y = y0; y <= y1; ++y)
        for (std::size_t t = 0; t < 2; ++t) {
            pixel(std::min(x0 + t, out.width - 1), y);
            pixel(x1 >= t ? x1 - t : 0, y);
        }
    constexpr std::array<std::string_view, 10> digits{
        "111101101101111", "010110010010111", "111001111100111", "111001111001111", "101101111001001",
        "111100111001111", "111100111101111", "111001001001001", "111101111101111", "111101111001111"};
    const auto text = std::to_string(id);
    for (std::size_t n = 0; n < text.size(); ++n)
        for (int y = 0; y < 5; ++y)
            for (int x = 0; x < 3; ++x)
                if (digits[text[n] - '0'][y * 3 + x] == '1')
                    for (std::size_t yy = 0; yy < 2; ++yy)
                        for (std::size_t xx = 0; xx < 2; ++xx)
                            pixel(x0 + 4 + n * 8 + 2 * x + xx, y0 + 4 + 2 * y + yy);
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc != 4 && argc != 5)
            throw std::invalid_argument(
                "Usage: panorama_detect_objects OWN_MODEL INPUT.png NEW_OUTPUT [SCORE_THRESHOLD]");
        double threshold = .6;
        if (argc == 5) {
            const std::string_view s = argv[4];
            const auto [p, e] = std::from_chars(s.data(), s.data() + s.size(), threshold);
            if (e != std::errc{} || p != s.data() + s.size())
                throw std::invalid_argument("Invalid object threshold");
        }
        const std::filesystem::path out = argv[3];
        if (std::filesystem::exists(out) && !std::filesystem::is_empty(out))
            throw std::invalid_argument("Object output must be new or empty");
        const auto m = read_object_network(argv[1]);
        const auto input = read_rgb8(argv[2], 8'000'000);
        const auto detections = detect_objects(input, m, threshold);
        auto overlay = input;
        std::filesystem::create_directories(out);
        std::ofstream csv(out / "objects.csv");
        csv << std::setprecision(10) << "id,class,softmax_score,left,top,right,bottom\n";
        for (std::size_t i = 0; i < detections.size(); ++i) {
            const auto &d = detections[i];
            draw(overlay, d, i + 1);
            csv << i + 1 << ',' << object_classes[d.category] << ',' << d.score << ',' << d.box.left << ',' << d.box.top
                << ',' << d.box.right << ',' << d.box.bottom << '\n';
            std::cout << i + 1 << " " << object_classes[d.category] << " " << d.score << " [" << d.box.left << ','
                      << d.box.top << ',' << d.box.right << ',' << d.box.bottom << "]\n";
        }
        csv.flush();
        if (!csv)
            throw std::runtime_error("Cannot write own object detections");
        write_rgb_png(out / "objects.png", overlay);
        std::cout << detections.size() << " learned object boxes. Scores not calibrated; no instance masks yet.\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "panorama_detect_objects: " << e.what() << '\n';
        return 2;
    }
}
