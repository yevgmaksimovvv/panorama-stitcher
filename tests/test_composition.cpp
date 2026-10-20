#include "pair_support.hpp"
#include "panorama/codecs.hpp"
#include "panorama/composition.hpp"
#include "panorama/seam.hpp"
#include "stitch_cli.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stb_image.h>
#include <stdexcept>

namespace {
using namespace panorama;
void require(bool v, const char *s) {
    if (!v)
        throw std::runtime_error(s);
}
template <class F> void rejects(F f) {
    bool caught = false;
    try {
        f();
    } catch (const std::exception &) {
        caught = true;
    }
    require(caught, "Invalid composition input accepted");
}
void cut_test() {
    std::uint64_t state = 12497;
    const auto random = [&] {
        state = state * 6364136223846793005ULL + 1;
        return double((state >> 32) % 31) / 10;
    };
    for (int trial = 0; trial < 80; ++trial) {
        std::vector<double> a(9), b(9);
        for (auto &v : a)
            v = random();
        for (auto &v : b)
            v = random();
        std::vector<SeamEdge> edges;
        for (std::size_t y = 0; y < 3; ++y)
            for (std::size_t x = 0; x < 3; ++x) {
                const auto i = y * 3 + x;
                if (x < 2)
                    edges.push_back({i, i + 1, random()});
                if (y < 2)
                    edges.push_back({i, i + 3, random()});
            }
        double best = std::numeric_limits<double>::infinity();
        for (unsigned mask = 0; mask < 512; ++mask) {
            double energy = 0;
            for (std::size_t i = 0; i < 9; ++i)
                energy += (mask >> i) & 1 ? a[i] : b[i];
            for (const auto &e : edges)
                if (((mask >> e.a) ^ (mask >> e.b)) & 1)
                    energy += e.weight;
            best = std::min(best, energy);
        }
        const auto cut = minimum_binary_cut(a, b, edges);
        require(std::abs(cut.energy - best) < 1e-8 && std::abs(cut.flow - best) < 1e-8,
                "Iterative min-cut differs from exhaustive enumeration");
    }
    const std::array a{0.0, 1e10}, b{1e10, 0.0};
    const std::array edge{SeamEdge{0, 1, 7}};
    const auto forced = minimum_binary_cut(a, b, edge);
    require(forced.labels[0] == 1 && forced.labels[1] == 2 && forced.energy == 7,
            "Hard source constraints not respected");
}
RgbImage texture(std::size_t w = 128, std::size_t h = 96) {
    RgbImage out{w, h, std::vector<std::uint8_t>(3 * w * h)};
    for (std::size_t y = 0; y < h; ++y)
        for (std::size_t x = 0; x < w; ++x)
            for (std::size_t c = 0; c < 3; ++c)
                out.pixels[3 * (y * w + x) + c] = static_cast<std::uint8_t>(
                    std::lround(255 * linear_to_srgb(.4 + .15 * std::sin(.13 * x + .21 * y + .2 * c) +
                                                     .1 * std::cos(.19 * x - .11 * y))));
    return out;
}
void identity_test() {
    const auto input = texture();
    const auto out = compose_pair(input, input, identity_homography);
    require(out.panorama.width == input.width && out.panorama.height == input.height &&
                out.panorama.pixels == input.pixels,
            "Identity composition changed pixels");
    require(out.covered_pixels == input.width * input.height && out.overlap_pixels == out.covered_pixels &&
                out.conflict_pixels == 0,
            "Identity composition has missing/false conflict pixels");
    require(out.source_only == 0 && out.target_only == 0 && out.final_energy <= out.coarse_energy + 1e-6,
            "Identity coverage or seam energy invalid");
}
void union_test() {
    const auto a = texture(), b = texture();
    const Homography h{1, 0, -40, 0, 1, 17, 0, 0, 1};
    const auto r = compose_pair(a, b, h);
    require(r.origin_x == -40 && r.origin_y == 0 && r.panorama.width == 168 && r.panorama.height == 113,
            "Full footprint union was cropped");
    const auto overlap = 88 * 79;
    require(r.overlap_pixels == overlap && r.source_only == 128 * 96 - overlap && r.target_only == 128 * 96 - overlap,
            "Translated union/overlap counts wrong");
    require(r.covered_pixels == 2 * 128 * 96 - overlap && r.source_pixels >= r.source_only &&
                r.target_pixels >= r.target_only,
            "A unique source region disappeared");
    for (std::size_t i = 0; i < r.source_weight.pixels().size(); ++i)
        if (r.conflict_map.pixels[3 * i])
            require(r.source_weight.pixels()[i] == 0 || r.source_weight.pixels()[i] == 1,
                    "Conflicting areas were ghost-blended");
}
void exposure_test() {
    const auto a = texture();
    auto b = a;
    for (auto &v : b.pixels)
        v = static_cast<std::uint8_t>(std::lround(255 * linear_to_srgb(.6 * srgb_to_linear(v / 255.0) + .04)));
    const auto r = compose_pair(a, b, identity_homography);
    for (std::size_t c = 0; c < 3; ++c)
        require(std::abs(r.gain[c] - .6) < .015 && std::abs(r.bias[c] - .04) < .006,
                "Robust exposure fit did not recover known affine brightness");
    require(r.conflict_pixels == 0, "Pure exposure change became a geometric conflict");
}
void occlusion_test() {
    const auto a = texture();
    auto b = a;
    for (std::size_t y = 48; y < 84; ++y)
        for (std::size_t x = 40; x < 85; ++x)
            for (std::size_t c = 0; c < 3; ++c)
                b.pixels[3 * (y * b.width + x) + c] = c == 0 ? 250 : 24;
    const auto r = compose_pair(a, b, identity_homography);
    require(r.conflict_pixels >= 600, "Large incompatible foreground was not diagnosed");
    for (std::size_t i = 0; i < r.source_weight.pixels().size(); ++i)
        if (r.conflict_map.pixels[3 * i])
            require(r.source_weight.pixels()[i] == 0 || r.source_weight.pixels()[i] == 1, "Occlusion was blended");
    require(r.source_pixels == r.covered_pixels || r.target_pixels == r.covered_pixels,
            "Fully overlapping occlusion fragmented instead of selecting one complete observation");
    CompositionConfig old;
    old.quality_aware = false;
    const auto baseline = compose_pair(a, b, identity_homography, old);
    require(baseline.panorama.pixels == b.pixels, "Legacy fully covered target preference regressed");
}
void invalid_test() {
    const auto a = texture();
    rejects([&] { (void)compose_pair(a, a, Homography{}); });
    CompositionConfig c;
    c.coarse_step = 0;
    rejects([&] { (void)compose_pair(a, a, identity_homography, c); });
    c = {};
    c.maximum_canvas_pixels = 100;
    rejects([&] { (void)compose_pair(a, a, identity_homography, c); });
    const Homography horizon{1, 0, 0, 0, 1, 0, .02, 0, -1};
    rejects([&] { (void)compose_pair(a, a, horizon); });
    const std::array negative{-1.0}, zero{0.0};
    rejects([&] { (void)minimum_binary_cut(negative, zero, {}); });
    const std::array bad{SeamEdge{0, 1, 1}};
    rejects([&] { (void)minimum_binary_cut(zero, zero, bad); });
}
void foreground_test() {
    auto a = texture(160, 96);
    const auto large = texture(210, 96);
    RgbImage b{160, 96, std::vector<std::uint8_t>(160 * 96 * 3)};
    for (std::size_t y = 0; y < 96; ++y)
        for (std::size_t x = 0; x < 160; ++x)
            for (std::size_t c = 0; c < 3; ++c)
                b.pixels[3 * (y * 160 + x) + c] = large.pixels[3 * (y * 210 + x + 50) + c];
    for (std::size_t y = 40; y < 90; ++y)
        for (std::size_t x = 30; x < 110; ++x)
            for (std::size_t c = 0; c < 3; ++c)
                a.pixels[3 * (y * 160 + x) + c] = c == 0 ? 250 : 24;
    const auto result = compose_pair(a, b, Homography{1, 0, -50, 0, 1, 0, 0, 0, 1});
    std::size_t preserved = 0, total = 0;
    for (std::size_t y = 44; y < 86; ++y)
        for (std::size_t x = 34; x < 106; ++x) {
            ++total;
            if (result.source_weight.at(x, y) == 1)
                ++preserved;
        }
    require(preserved >= .95 * total,
            "A foreground touching source-only coverage was fragmented at the frame boundary");
}
void alpha_test() {
    const auto image = texture(8, 6);
    RgbImage mask{8, 6, std::vector<std::uint8_t>(8 * 6 * 3, 255)};
    for (std::size_t i = 0; i < 8; ++i)
        for (std::size_t c = 0; c < 3; ++c)
            mask.pixels[3 * i + c] = 0;
    const auto path =
        std::filesystem::temp_directory_path() /
        ("panorama-alpha-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".png");
    write_coverage_png(path, image, mask);
    int w = 0, h = 0, channels = 0;
    const std::unique_ptr<unsigned char, decltype(&stbi_image_free)> rgba(
        stbi_load(path.string().c_str(), &w, &h, &channels, 4), stbi_image_free);
    require(rgba && w == 8 && h == 6 && channels == 4, "Coverage PNG did not preserve RGBA output");
    for (std::size_t i = 0; i < 48; ++i) {
        for (std::size_t c = 0; c < 3; ++c)
            require(rgba.get()[4 * i + c] == image.pixels[3 * i + c], "Alpha export changed RGB samples");
        require(rgba.get()[4 * i + 3] == mask.pixels[3 * i], "Alpha export discarded observed pixels");
    }
    rejects([&] { (void)read_rgb8(path); });
    std::filesystem::remove(path);
}
void cli_test() {
    const auto call = [](std::vector<std::string_view> args) {
        std::ostringstream out, err;
        return run_stitch_pair(args, out, err);
    };
    require(call({"stitch", "--help"}) == 0 && call({"stitch"}) == 2, "Panorama CLI usage failed");
    for (const auto [option, value] : {std::pair{"--seed", "-1"}, {"--homography", "truth.txt"}, {"--unknown", "1"}})
        require(call({"stitch", "missing.png", "missing.png", "out", option, value}) == 2,
                "Invalid panorama option accepted");
}
void highlights_test() {
    auto a = texture();
    auto b = a;
    for (std::size_t y = 10; y < 60; ++y)
        for (std::size_t x = 70; x < 115; ++x)
            for (std::size_t c = 0; c < 3; ++c)
                a.pixels[3 * (y * a.width + x) + c] = 255;
    for (std::size_t i = 0; i < b.pixels.size(); ++i)
        b.pixels[i] = static_cast<std::uint8_t>(
            std::lround(255 * linear_to_srgb(.6 * srgb_to_linear(a.pixels[i] / 255.0) + .04)));
    for (std::size_t y = 10; y < 60; ++y)
        for (std::size_t x = 70; x < 115; ++x)
            for (std::size_t c = 0; c < 3; ++c)
                b.pixels[3 * (y * b.width + x) + c] = 255;
    const auto result = compose_pair(a, b, identity_homography);
    for (std::size_t c = 0; c < 3; ++c)
        require(result.highlight_samples[c] >= 32 && result.highlight_endpoint[c] > .99 &&
                    std::abs(result.gain[c] - .6) < .015,
                "Saturated white pixels corrupted exposure fit or lost their observed endpoint");
}
void probe(char **args) {
    const auto load = [](const std::filesystem::path &p) {
        return p.extension() == ".ppm" ? verification::read_ppm(p) : read_rgb8(p);
    };
    const auto a = load(args[2]), b = load(args[3]);
    Homography h{};
    std::ifstream file(args[4]);
    std::string text, line;
    std::getline(file, text);
    std::getline(file, line);
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream stream(line);
    for (auto &v : h)
        if (!(stream >> v))
            throw std::runtime_error("Invalid probe matrix CSV");
    const auto r = compose_pair(a, b, h);
    const std::filesystem::path out = args[5];
    std::filesystem::create_directories(out);
    write_rgb_png(out / "panorama.png", r.panorama);
    write_rgb_png(out / "before-checkerboard.png", r.naive_checkerboard);
    write_rgb_png(out / "coverage.png", r.coverage);
    write_rgb_png(out / "origins.png", r.source_map);
    write_rgb_png(out / "conflicts.png", r.conflict_map);
    write_rgb_png(out / "seam.png", r.seam_overlay);
    write_pfm(out / "alpha.pfm", r.source_weight);
    std::cout << "canvas " << r.panorama.width << 'x' << r.panorama.height << " origin " << r.origin_x << ','
              << r.origin_y << " union " << r.covered_pixels << " Aonly/Bonly " << r.source_only << '/' << r.target_only
              << " A/B/blended " << r.source_pixels << '/' << r.target_pixels << '/' << r.blended_pixels
              << " conflicts " << r.conflict_pixels << " seam " << r.seam_edges << " conflicting edges "
              << r.conflicting_seam_edges << " graph " << r.coarse_nodes << '/' << r.refine_nodes << " energy "
              << r.coarse_energy << " -> " << r.final_energy << std::endl;
    std::cout << "gain " << r.gain[0] << ',' << r.gain[1] << ',' << r.gain[2] << " bias " << r.bias[0] << ','
              << r.bias[1] << ',' << r.bias[2] << '\n';
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc == 6 && std::string_view(argv[1]) == "--probe") {
            probe(argv);
            return 0;
        }
        if (argc != 2)
            throw std::invalid_argument("Expected composition test name");
        const std::string_view name = argv[1];
        if (name == "cut")
            cut_test();
        else if (name == "identity")
            identity_test();
        else if (name == "union")
            union_test();
        else if (name == "exposure")
            exposure_test();
        else if (name == "occlusion")
            occlusion_test();
        else if (name == "foreground")
            foreground_test();
        else if (name == "alpha")
            alpha_test();
        else if (name == "highlights")
            highlights_test();
        else if (name == "cli")
            cli_test();
        else if (name == "invalid")
            invalid_test();
        else
            throw std::invalid_argument("Unknown composition test");
        std::cout << "composition." << name << " passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
