#include "json_root_flag.hpp"
#include "native_probe_io.hpp"
#include "pair_support.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "reference_deformed_geometry.hpp"
#include "sha256.hpp"
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>

namespace {
using namespace panorama;
using namespace verification::native_io;
namespace reference = verification::reference_deformation;
using Matrix = std::array<long double, 9>;
std::string read(const fs::path &p) {
    std::ifstream in(p);
    require(bool(in), "Missing core context");
    return {std::istreambuf_iterator<char>(in), {}};
}
double metric(const std::string &json, const std::string &name) {
    const auto key = '"' + name + "\":";
    const auto pos = json.find(key);
    require(pos != std::string::npos && json.find(key, pos + key.size()) == std::string::npos,
            "Missing or duplicate core metric");
    const auto end = json.find_first_of(",}", pos + key.size());
    require(end != std::string::npos, "Malformed core metric");
    return number(json.substr(pos + key.size(), end - pos - key.size()));
}
Matrix inverse(const Matrix &h) {
    return {h[4] * h[8] - h[5] * h[7], h[2] * h[7] - h[1] * h[8], h[1] * h[5] - h[2] * h[4],
            h[5] * h[6] - h[3] * h[8], h[0] * h[8] - h[2] * h[6], h[2] * h[3] - h[0] * h[5],
            h[3] * h[7] - h[4] * h[6], h[1] * h[6] - h[0] * h[7], h[0] * h[4] - h[1] * h[3]};
}
reference::Point project(const Matrix &h, reference::Point p) {
    const auto z = h[6] * p[0] + h[7] * p[1] + h[8];
    require(std::abs(z) > 1e-20L, "Core ray crosses a projective pole");
    return {(h[0] * p[0] + h[1] * p[1] + h[2]) / z, (h[3] * p[0] + h[4] * p[1] + h[5]) / z};
}
void mark(detail::raster::Canvas &sheet, int x, int y, detail::raster::Colour c) {
    for (int d = -7; d <= 7; ++d)
        for (const auto p : {std::pair{x + d, y}, std::pair{x, y + d}})
            if (p.first >= 0 && p.second >= 0 && p.first < int(sheet.image.width) &&
                p.second < int(sheet.image.height))
                for (unsigned k = 0; k < 3; ++k)
                    sheet.image
                        .pixels[3 * (std::size_t(p.second) * sheet.image.width + std::size_t(p.first)) + k] =
                        c[k];
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(
            argc == 5,
            "Usage: panorama_inspect_core_pixels FROZEN_RUN DEFORMATION_CONTEXT CALIBRATED_RUN NEW_OUTPUT");
        const fs::path frozen(argv[1]), deformed(argv[2]), current(argv[3]), root(argv[4]);
        require(!fs::exists(root), "Core pixel output already exists");
        require(verification::json_root_flag(read(current / "verification.json"), "deformed_supported"),
                "Core diagnostic needs the measured colour result");
        const auto state = read(current / "composition-verification.json");
        const auto ox = metric(state, "origin_x"), oy = metric(state, "origin_y");
        const auto inputs = csv(frozen / "inputs.csv", 3),
                   poses = csv(frozen / "working/diagnostic-poses.csv", 10),
                   maps = csv(current / "accepted-colour-maps.csv", 7),
                   core = csv(current / "composition-constraint-core.csv", 10 + inputs.size());
        require(inputs.size() >= 5 && inputs.size() <= 15 && poses.size() == inputs.size() &&
                    maps.size() == inputs.size(),
                "Core source slots differ");
        const auto fields = reference::read(deformed, inputs.size());
        std::vector<RgbImage> images;
        std::vector<Matrix> back;
        bool native = true;
        for (std::size_t s = 0; s < inputs.size(); ++s) {
            require(index(inputs[s][0]) == s && index(poses[s][0]) == s && index(maps[s][0]) == s,
                    "Core source ordering changed");
            require(verification::file_sha256(inputs[s][1]) == inputs[s][2], "Core original photo changed");
            images.push_back(read_rgb8(frozen / "working" / ("F" + std::to_string(s) + ".png")));
            const fs::path file(inputs[s][1]);
            const auto original = file.extension() == ".ppm" ? verification::read_ppm(file) : read_rgb8(file);
            native &= original.width == images.back().width && original.height == images.back().height &&
                      original.pixels == images.back().pixels;
            Matrix h{};
            for (std::size_t k = 0; k < 9; ++k)
                h[k] = number(poses[s][k + 1]);
            back.push_back(inverse(h));
        }
        std::map<std::pair<std::size_t, std::size_t>, std::uint16_t> pixels;
        for (const auto &r : core)
            for (const auto start : {0U, 4U}) {
                const auto x = index(r[start]), y = index(r[start + 1]), w = index(r[start + 2]),
                           h = index(r[start + 3]);
                require(w && h && w <= 32 && h <= 32, "Unexpected core cell size");
                for (const auto p : {std::pair{x, y}, std::pair{x + w - 1, y}, std::pair{x, y + h - 1},
                                     std::pair{x + w - 1, y + h - 1}})
                    pixels[p] |= std::uint16_t(index(r[start ? 9 : 8]));
            }
        require(!pixels.empty() && pixels.size() <= 512, "No bounded core to inspect");
        fs::create_directories(root);
        std::ofstream out(root / "samples.csv");
        out << std::setprecision(17)
            << "canvas_x,canvas_y,world_x,world_y,source,native_x,native_y,observed,raw_r,raw_g,raw_b,"
               "canonical_r,canonical_g,canonical_b\n";
        std::map<std::size_t, std::vector<reference::Point>> observed;
        for (const auto &[pixel, sources] : pixels)
            for (std::size_t s = 0; s < inputs.size(); ++s)
                if (sources & (1U << s)) {
                    const auto &image = images[s];
                    const reference::Point world{ox + pixel.first, oy + pixel.second};
                    const auto p =
                        reference::inverse(fields[s], image.width, image.height, project(back[s], world));
                    const bool inside = p[0] >= -.5L && p[1] >= -.5L && p[0] <= image.width - .5L &&
                                        p[1] <= image.height - .5L;
                    out << pixel.first << ',' << pixel.second << ',' << double(world[0]) << ','
                        << double(world[1]) << ',' << s << ',' << double(p[0]) << ',' << double(p[1]) << ','
                        << inside;
                    std::array<long double, 3> raw{-1, -1, -1};
                    if (inside) {
                        observed[s].push_back(p);
                        const auto xx = std::clamp(p[0], 0.L, static_cast<long double>(image.width - 1)),
                                   yy = std::clamp(p[1], 0.L, static_cast<long double>(image.height - 1));
                        const auto x = std::size_t(xx), y = std::size_t(yy);
                        raw = {};
                        for (unsigned c = 0; c < 3; ++c)
                            for (unsigned dy = 0; dy < 2; ++dy)
                                for (unsigned dx = 0; dx < 2; ++dx) {
                                    const auto code =
                                        image.pixels[3 * (std::min(y + dy, image.height - 1) * image.width +
                                                          std::min(x + dx, image.width - 1)) +
                                                     c] /
                                        255.L;
                                    const auto value = code <= .04045L
                                                           ? code / 12.92L
                                                           : std::pow((code + .055L) / 1.055L, 2.4L);
                                    raw[c] +=
                                        (dx ? xx - x : 1 - (xx - x)) * (dy ? yy - y : 1 - (yy - y)) * value;
                                }
                    }
                    for (auto v : raw)
                        out << ',' << double(v);
                    for (unsigned c = 0; c < 3; ++c)
                        out << ','
                            << (inside ? number(maps[s][1 + c]) * raw[c] + number(maps[s][4 + c]) : -1);
                    out << '\n';
                }
        finish(out);
        using namespace detail::raster;
        require(!observed.empty(), "Core has no observed original source samples");
        const auto columns = std::min<std::size_t>(3, observed.size()),
                   rows = (observed.size() + columns - 1) / columns;
        Canvas sheet(560 * columns, 140 + 480 * rows);
        sheet.rectangle(0, 0, sheet.image.width, 94, ink);
        sheet.text(20, 18, "CONTRADICTION CORE / ORIGINAL PHOTO CROPS", columns > 1 ? 2 : 1, white);
        sheet.text(20, 54, "NO FITTING / NO COLOUR CHANGE / GREEN MARKS CORE SAMPLES", 1, white);
        std::size_t panel = 0;
        for (const auto &[source, points] : observed) {
            const auto &image = images[source];
            const auto size = std::min<std::size_t>({200, image.width, image.height});
            const auto x0 =
                std::size_t(std::clamp(std::llround(points[0][0]) - static_cast<long long>(size / 2), 0LL,
                                       static_cast<long long>(image.width - size)));
            const auto y0 =
                std::size_t(std::clamp(std::llround(points[0][1]) - static_cast<long long>(size / 2), 0LL,
                                       static_cast<long long>(image.height - size)));
            RgbImage crop{size, size, std::vector<std::uint8_t>(3 * size * size)};
            for (std::size_t y = 0; y < size; ++y)
                std::copy_n(image.pixels.begin() + std::ptrdiff_t(3 * ((y0 + y) * image.width + x0)),
                            3 * size, crop.pixels.begin() + std::ptrdiff_t(3 * y * size));
            const auto left = 20 + (panel % columns) * 560, top = 120 + (panel / columns) * 480;
            sheet.text(left, top, "F" + std::to_string(source) + " / ORIGINAL RGB / CROP", 2);
            sheet.fit(crop, left, top + 32, 400, 400, true);
            for (const auto p : points)
                mark(sheet, int(left + 400 * (p[0] - x0 + .5L) / size),
                     int(top + 32 + 400 * (p[1] - y0 + .5L) / size), {0, 255, 100});
            ++panel;
        }
        sheet.save(root / "source-crops.png");
        std::ofstream json(root / "inspection.json");
        json << "{\"read_only_original_samples\":true,\"geometry_changed\":false,\"colour_changed\":false,"
                "\"working_rgb_equals_originals\":"
             << (native ? "true" : "false") << ",\"core_pixels\":" << pixels.size()
             << ",\"source_views\":" << observed.size() << "}\n";
        finish(json);
        std::cout << read(root / "samples.csv");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
