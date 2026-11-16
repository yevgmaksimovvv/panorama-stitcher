#include "native_probe_io.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include <bit>
#include <iomanip>
#include <iostream>
#include <sstream>
using namespace panorama;
using namespace verification::native_io;
int main(int argc, char **argv) {
    try {
        require(argc == 3, "Usage: panorama_visualize_area_risks COMPLETE_AREA_REVIEW NEW_PNG");
        const auto root = fs::canonical(argv[1]);
        const fs::path output(argv[2]);
        require(!fs::exists(output), "Area-risk image must be new");
        const auto image = read_rgb8(root / "review.png");
        const auto w = image.width, h = image.height, area = w * h;
        const auto linear = pfm(root / "review-linear.pfm", w, h);
        std::ifstream file(root / "acquired-coverage.pfm", std::ios::binary);
        std::string magic;
        std::size_t aw = 0, ah = 0;
        double scale = 0;
        file >> magic >> aw >> ah >> scale;
        file.get();
        require(file && magic == "Pf" && aw == w && ah == h &&
                    scale == (std::endian::native == std::endian::little ? -1. : 1.),
                "Area-risk alpha PFM differs");
        std::vector<float> alpha(area);
        for (std::size_t y = h; y-- > 0;)
            file.read(reinterpret_cast<char *>(alpha.data() + y * w), std::streamsize(w * sizeof(float)));
        require(bool(file), "Incomplete acquired alpha field");
        std::ifstream ledger(root / "transition-evidence.csv");
        std::string line;
        require(bool(std::getline(ledger, line)) && row(line).size() == 8,
                "Area transition ledger schema differs");
        std::vector<std::vector<std::string>> risks;
        std::size_t measured = 0, unknown = 0;
        std::size_t checked = 0;
        while (std::getline(ledger, line)) {
            require(++checked <= 2'000'000 && line.size() <= 1024, "Area-risk ledger exceeds work budget");
            const auto r = row(line);
            require(r.size() == 8, "Area transition row schema differs");
            const bool known = index(r[2]) != 0;
            const auto value = number(r[6]);
            if ((known && value > .06) || (!known && index(r[7]) == 0)) {
                risks.push_back(r);
                measured += known;
                unknown += !known;
            }
        }
        require(!ledger.bad(), "Cannot read complete area-risk ledger");
        require(!risks.empty() && risks.size() <= 64, "Area-risk visualizer expects 1..64 listed risks");
        const std::size_t columns = 3, rows = (risks.size() + columns - 1) / columns;
        detail::raster::Canvas sheet(1500, 100 + rows * 350 + 40);
        sheet.text(20, 15, "ALL UNPROVED OR CONFLICTING AREA TRANSITIONS / NO FILTERING", 2);
        sheet.text(20, 50,
                   "MEASURED EXCESS " + std::to_string(measured) + " / UNPROVED APERTURE " +
                       std::to_string(unknown) + " / SAME 0.06 LIMIT",
                   1);
        require(w >= 48 && h >= 48, "Area-risk visualizer needs at least a 48 by 48 panorama");
        const std::size_t side = 48;
        for (std::size_t i = 0; i < risks.size(); ++i) {
            const auto &r = risks[i];
            const auto p = index(r[0]), q = index(r[1]);
            require(p < area && q < area, "Risk edge outside image");
            const auto x0 = std::min(w - side, p % w > side / 2 ? p % w - side / 2 : 0),
                       y0 = std::min(h - side, p / w > side / 2 ? p / w - side / 2 : 0);
            RgbImage crop{side, side, std::vector<std::uint8_t>(3 * side * side)};
            for (std::size_t y = 0; y < side; ++y)
                for (std::size_t x = 0; x < side; ++x) {
                    const auto pixel = (y0 + y) * w + x0 + x;
                    const auto background = srgb_to_linear(((x0 + x) / 8 + (y0 + y) / 8) % 2 ? .84 : .68);
                    for (unsigned c = 0; c < 3; ++c) {
                        const auto value = alpha[pixel] * linear[pixel][c] + (1 - alpha[pixel]) * background;
                        crop.pixels[3 * (y * side + x) + c] =
                            std::uint8_t(std::lround(255 * linear_to_srgb(std::clamp(value, 0., 1.))));
                    }
                }
            const auto x = 20 + (i % columns) * 490, y = 88 + (i / columns) * 350;
            sheet.text(x, y, "EDGE " + std::to_string(p) + " / " + std::to_string(q), 1);
            sheet.fit(crop, x, y + 25, 288, 288, true);
            const auto mark = [&](std::size_t pixel, detail::raster::Colour colour) {
                const auto mx = x + 6 * (pixel % w - x0) + 3, my = y + 25 + 6 * (pixel / w - y0) + 3;
                if (mx > 7 && my > 7) {
                    sheet.rectangle(mx - 7, my, 15, 1, colour);
                    sheet.rectangle(mx, my - 7, 1, 15, colour);
                }
            };
            mark(p, {255, 130, 10});
            mark(q, {40, 200, 255});
            std::ostringstream label;
            label << std::fixed << std::setprecision(6)
                  << (index(r[2]) ? "MEASURED EXCESS " : "JUMP UPPER BOUND ") << number(r[6]);
            sheet.text(x, y + 320, label.str(), 1);
        }
        sheet.text(20, 100 + rows * 350,
                   "ORANGE AND CYAN MARK THE TWO PIXELS / UNPROVED IS NOT A MEASURED DEFECT OR A PASS", 1);
        write_rgb_png(output, sheet.image);
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
