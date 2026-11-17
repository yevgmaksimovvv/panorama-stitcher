#include "native_probe_io.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/geometry.hpp"
#include <iomanip>
#include <iostream>
#include <sstream>
using namespace panorama;
using namespace verification::native_io;
namespace {
using namespace panorama::detail::raster;
void pixel(Canvas &canvas, long long x, long long y, Colour colour) {
    if (x < 0 || y < 0 || x >= static_cast<long long>(canvas.image.width) ||
        y >= static_cast<long long>(canvas.image.height))
        return;
    for (unsigned c = 0; c < 3; ++c)
        canvas.image.pixels[3 * (std::size_t(y) * canvas.image.width + std::size_t(x)) + c] = colour[c];
}
void cross(Canvas &canvas, Point2d p, Colour colour, int radius) {
    const auto x = std::llround(p.x), y = std::llround(p.y);
    for (int d = -radius; d <= radius; ++d) {
        pixel(canvas, x + d, y, colour);
        pixel(canvas, x, y + d, colour);
    }
}
void line(Canvas &canvas, Point2d a, Point2d b, Colour colour) {
    const auto length = std::ceil(std::hypot(a.x - b.x, a.y - b.y));
    require(std::isfinite(length) && length <= 4096, "Control vector exceeds drawing budget");
    const auto steps = std::max<std::size_t>(1, std::size_t(length));
    for (std::size_t i = 0; i <= steps; ++i) {
        const auto t = double(i) / steps;
        pixel(canvas, std::llround(a.x + t * (b.x - a.x)), std::llround(a.y + t * (b.y - a.y)), colour);
    }
}
std::string value(double number) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(3) << number;
    return out.str();
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 3, "Supply retained division photograph control and new illustration directory");
        const auto input = fs::canonical(argv[1]), output = fs::weakly_canonical(argv[2]);
        require(!fs::exists(output), "Division evidence output must be new");
        const auto queries = csv(input / "known-projections.csv", 16);
        const auto sources = csv(input / "result/rotation-camera-review/native-audit/sources.csv", 4);
        const auto photo = read_rgb8(input / "result/F4.png");
        require(queries.size() == 1620 && sources.size() == 5 && index(sources[4][1]) == photo.width &&
                    index(sources[4][2]) == photo.height &&
                    std::stoull(sources[4][3]) == rgb8_fingerprint(photo),
                "Division illustration original/context binding differs");
        double before = 0, after = 0;
        std::size_t measured = 0, drawn = 0;
        for (const auto &r : queries)
            if (index(r[5])) {
                require(index(r[6]) && index(r[12]),
                        "Known visible control direction lost a model projection");
                ++measured;
                after = std::max(after, number(r[11]));
                before = std::max(before, number(r[15]));
            }
        require(measured == 1156, "Division evidence omitted known visible control points");
        Canvas canvas(1680, 850);
        canvas.text(20, 20, "DIVISION LENS / SAME RGB AND SAME IMAGE-DERIVED FITTING MATCHES", 2);
        canvas.text(20, 62, "CONTROL FROM ONE PHOTOGRAPH / INDEPENDENT KNOWN-GEOMETRY EVALUATION ONLY", 1);
        canvas.text(20, 102, "PINHOLE / MAX " + value(before) + " PX", 2);
        canvas.text(860, 102, "DIVISION LENS / MAX " + value(after) + " PX", 2);
        for (unsigned side = 0; side < 2; ++side)
            canvas.fit(photo, 20 + 840 * side, 140, 800, 600);
        const auto display = [&](Point2d p, unsigned side) {
            const auto scale = std::min(800. / photo.width, 600. / photo.height);
            const auto w = std::size_t(photo.width * scale), h = std::size_t(photo.height * scale);
            return Point2d{20 + 840 * side + (800 - w) / 2. + (p.x + .5) * w / photo.width - .5,
                           140 + (600 - h) / 2. + (p.y + .5) * h / photo.height - .5};
        };
        for (const auto &r : queries)
            if (index(r[0]) == 0 && index(r[1]) == 4 && index(r[5])) {
                ++drawn;
                const Point2d truth{number(r[7]), number(r[8])}, pinhole{number(r[13]), number(r[14])},
                    fitted{number(r[9]), number(r[10])};
                for (unsigned side = 0; side < 2; ++side) {
                    const auto a = display(truth, side), b = display(side ? fitted : pinhole, side);
                    const Colour colour = side ? Colour{20, 245, 60} : Colour{255, 30, 35};
                    cross(canvas, a, {20, 190, 255}, 4);
                    line(canvas, a, b, colour);
                    cross(canvas, b, colour, 2);
                }
            }
        canvas.text(20, 765,
                    "BLUE KNOWN POINT / RED PINHOLE / GREEN DIVISION / REAL ERROR VECTORS, NO AMPLIFICATION",
                    1);
        canvas.text(20, 795,
                    "IMAGE SHOWS WIDEST CONTROL PAIR F0 TO F4 / " + std::to_string(drawn) +
                        " KNOWN VISIBLE POINTS",
                    1);
        canvas.text(20, 825,
                    "MAXIMA ABOVE USE ALL 1156 VISIBLE POSITIONS / ALL 1620 ATTEMPTS LOGGED / NOT "
                    "INDEPENDENT CAPTURE",
                    1);
        fs::create_directories(output);
        canvas.save(output / "lens-control-comparison.png");
        std::ofstream counts(output / "comparison.csv");
        counts << std::setprecision(17)
               << "planned,known_visible,illustrated_pair_points,pinhole_max_px,division_max_px\n"
               << queries.size() << ',' << measured << ',' << drawn << ',' << before << ',' << after << '\n';
        finish(counts);
        std::cout << "Known original-pixel error " << before << " -> " << after << " / all " << measured
                  << " observed checks\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
