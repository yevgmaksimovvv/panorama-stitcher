#include "composition_fixture.hpp"
#include "evidence.hpp"
#include "fixtures.hpp"
#include "pair_support.hpp"
#include "reference_geometry.hpp"
#include "sha256.hpp"
#include "stitch_cli.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <set>
#include <sstream>
#include <stb_image.h>
#include <stdexcept>

namespace {
namespace fs = std::filesystem;
using namespace panorama;
using namespace verification;
void require(bool v, const std::string &text) {
    if (!v)
        throw std::runtime_error(text);
}
template <class T> T number(const std::string &s) {
    T value{};
    const auto [p, e] = std::from_chars(s.data(), s.data() + s.size(), value);
    require(e == std::errc{} && p == s.data() + s.size(), "Invalid composition CSV number");
    return value;
}
std::vector<std::string> record(const fs::path &path, std::string_view header, std::size_t fields) {
    std::ifstream file(path);
    std::string line;
    require(bool(std::getline(file, line)) && line == header, "Wrong composition CSV header");
    require(bool(std::getline(file, line)), "Missing composition CSV record");
    std::vector<std::string> row;
    std::istringstream stream(line);
    std::string cell;
    while (std::getline(stream, cell, ','))
        row.push_back(cell);
    require(row.size() == fields, "Invalid composition CSV field count");
    require(!std::getline(file, line), "Unexpected extra composition CSV row");
    return row;
}
reference::Matrix3 model(const fs::path &path) {
    const auto row = record(path, "h00,h01,h02,h10,h11,h12,h20,h21,h22", 9);
    reference::Matrix3 h{};
    for (std::size_t i = 0; i < 9; ++i)
        h[i] = number<double>(row[i]);
    return h;
}
struct Result {
    std::string id;
    bool accepted = false;
    std::size_t width = 0, height = 0, covered = 0, overlap = 0, source_only = 0, target_only = 0, source = 0,
                target = 0, blended = 0, conflicts = 0;
    std::size_t seam_edges = 0, conflict_edges = 0, checker_conflict_edges = 0, model_grid_points = 0;
    int max_rgb_error = 0;
    double grid_p95 = 0, coarse_energy = 0, final_energy = 0;
};
double quantile(std::vector<double> values, double q) {
    if (values.empty())
        return 0;
    std::sort(values.begin(), values.end());
    return values[static_cast<std::size_t>(std::ceil(q * (values.size() - 1)))];
}
Result run_case(std::string id, const RgbImage &a, const RgbImage &b, const ReferenceHomography *truth,
                const fs::path &output, const fs::path &run, bool should_accept) {
    const auto inputs = run / "inputs" / id, folder = run / id;
    fs::create_directories(inputs);
    const auto ap = inputs / "left.png", bp = inputs / "right.png";
    write_rgb_png(ap, a);
    write_rgb_png(bp, b);
    const std::array<std::string, 5> text{"stitch", ap.string(), bp.string(), folder.string(), "--no-regional"};
    const std::array<std::string_view, 5> args{text[0], text[1], text[2], text[3], text[4]};
    std::ostringstream out, err;
    require(run_stitch_pair(args, out, err) == 0, "End-to-end panorama CLI failed: " + err.str());
    Result result;
    result.id = id;
    result.accepted = fs::exists(folder / "composition.csv");
    require(result.accepted == should_accept,
            "Panorama acceptance did not match the selected positive/negative case: " + id);
    if (!result.accepted) {
        require(!fs::exists(folder / "panorama.png") && !fs::exists(folder / "panorama-transparent.png"),
                "Refused pair left a success-looking panorama");
        std::cout << id << ": correctly refused\n";
        return result;
    }
    const auto h = model(folder / "alignment" / "model.csv");
    const auto alpha = reference::read_pfm(folder / "source-weight.pfm");
    const auto photo = record(
        folder / "photometric.csv",
        "gain_r,gain_g,gain_b,bias_r,bias_g,bias_b,highlight_r,highlight_g,highlight_b,samples_r,samples_g,samples_b",
        12);
    std::array<double, 3> gain{}, bias{}, highlight{};
    std::array<std::size_t, 3> highlight_samples{};
    for (std::size_t i = 0; i < 3; ++i) {
        gain[i] = number<double>(photo[i]);
        bias[i] = number<double>(photo[i + 3]);
        highlight[i] = number<double>(photo[i + 6]);
        highlight_samples[i] = number<std::size_t>(photo[i + 9]);
        require(gain[i] >= .25 && gain[i] <= 4 && std::abs(bias[i]) <= .2, "Photometric fit escaped fixed bounds");
    }
    const auto oracle = reference::composite_oracle(a.pixels, a.width, a.height, b.pixels, b.width, b.height, h, gain,
                                                    bias, alpha, highlight, highlight_samples);
    const auto image = read_rgb8(folder / "panorama.png"), coverage = read_rgb8(folder / "coverage.png"),
               origins = read_rgb8(folder / "origins.png"), conflicts = read_rgb8(folder / "conflicts.png");
    result.width = image.width;
    result.height = image.height;
    require(image.width == oracle.width && image.height == oracle.height,
            "Output canvas differs from independent projected union");
    for (const auto *p : {&coverage, &origins, &conflicts})
        require(p->width == image.width && p->height == image.height, "Diagnostic map dimensions differ");
    const auto info =
        record(folder / "composition.csv",
               "width,height,origin_x,origin_y,covered,overlap,source_only,target_only,source_pixels,target_pixels,"
               "blended,conflict_pixels,seam_edges,conflicting_seam_edges,coarse_energy,final_energy",
               16);
    require(number<std::size_t>(info[0]) == image.width && number<std::size_t>(info[1]) == image.height &&
                number<long long>(info[2]) == oracle.origin_x && number<long long>(info[3]) == oracle.origin_y,
            "Exported canvas origin/extent differ");
    std::vector<std::uint8_t> labels(oracle.valid.size()), checker_labels(labels.size());
    for (std::size_t i = 0; i < oracle.valid.size(); ++i) {
        const auto valid = oracle.valid[i];
        const auto weight = alpha.pixels[i];
        const bool conflict = conflicts.pixels[3 * i] != 0;
        for (std::size_t c = 0; c < 3; ++c) {
            require(coverage.pixels[3 * i + c] == (valid ? 255 : 0),
                    "Observed source data was cropped or missing pixels fabricated");
            result.max_rgb_error =
                std::max(result.max_rgb_error, std::abs(int(image.pixels[3 * i + c]) - oracle.rgb[3 * i + c]));
        }
        if (!valid) {
            require(weight == 0, "Unobserved pixel has source contribution");
            continue;
        }
        ++result.covered;
        if (valid == 3)
            ++result.overlap;
        else if (valid == 1)
            ++result.source_only;
        else
            ++result.target_only;
        if (weight == 1)
            ++result.source;
        else if (weight == 0)
            ++result.target;
        else
            ++result.blended;
        if (conflict) {
            ++result.conflicts;
            require(weight == 0 || weight == 1, "Incompatible foreground was averaged into ghosting");
        }
        const std::array<std::uint8_t, 3> expected =
            weight == 1
                ? std::array<std::uint8_t, 3>{30, 170, 240}
                : (weight == 0 ? std::array<std::uint8_t, 3>{250, 165, 35} : std::array<std::uint8_t, 3>{180, 80, 220});
        for (std::size_t c = 0; c < 3; ++c)
            require(origins.pixels[3 * i + c] == expected[c], "Pixel provenance diagnostic is wrong");
        labels[i] = weight >= .5 ? 1 : 2;
        checker_labels[i] =
            valid == 1 ? 1 : (valid == 2 ? 2 : ((i % image.width / 32 + i / image.width / 32) % 2 ? 1 : 2));
    }
    require(result.max_rgb_error <= 1,
            "Final panorama contains pixels not reproducible from the inputs and recorded weights");
    require(result.covered == result.source + result.target + result.blended &&
                result.covered == result.source_only + result.target_only + result.overlap,
            "Pixel accounting lost coverage");
    for (std::size_t i = 0; i < oracle.valid.size(); ++i)
        if (oracle.valid[i]) {
            for (const auto j : {i % image.width + 1 < image.width ? i + 1 : oracle.valid.size(),
                                 i / image.width + 1 < image.height ? i + image.width : oracle.valid.size()})
                if (j < oracle.valid.size() && oracle.valid[j]) {
                    const bool conflict = oracle.valid[i] == 3 && oracle.valid[j] == 3 &&
                                          (conflicts.pixels[3 * i] != 0 || conflicts.pixels[3 * j] != 0);
                    if (labels[i] != labels[j]) {
                        ++result.seam_edges;
                        if (conflict)
                            ++result.conflict_edges;
                    }
                    if (checker_labels[i] != checker_labels[j] && conflict)
                        ++result.checker_conflict_edges;
                }
        }
    require(result.covered == number<std::size_t>(info[4]) && result.overlap == number<std::size_t>(info[5]) &&
                result.source_only == number<std::size_t>(info[6]) &&
                result.target_only == number<std::size_t>(info[7]) && result.source == number<std::size_t>(info[8]) &&
                result.target == number<std::size_t>(info[9]) && result.blended == number<std::size_t>(info[10]) &&
                result.conflicts == number<std::size_t>(info[11]) &&
                result.seam_edges == number<std::size_t>(info[12]) &&
                result.conflict_edges == number<std::size_t>(info[13]),
            "Exported selection/seam counts disagree with pixel maps");
    result.coarse_energy = number<double>(info[14]);
    result.final_energy = number<double>(info[15]);
    require(result.final_energy <= result.coarse_energy + 1e-5 * std::max(1.0, result.coarse_energy),
            "Fine seam optimization made the objective worse");
    int rw = 0, rh = 0, channels = 0;
    const std::unique_ptr<unsigned char, decltype(&stbi_image_free)> rgba(
        stbi_load((folder / "panorama-transparent.png").string().c_str(), &rw, &rh, &channels, 4), stbi_image_free);
    require(rgba && rw == static_cast<int>(image.width) && rh == static_cast<int>(image.height) && channels == 4,
            "Missing full-size transparent panorama");
    for (std::size_t i = 0; i < oracle.valid.size(); ++i) {
        for (std::size_t c = 0; c < 3; ++c)
            require(rgba.get()[4 * i + c] == image.pixels[3 * i + c], "Transparent export changed RGB samples");
        require(rgba.get()[4 * i + 3] == coverage.pixels[3 * i], "Transparency silently removed observed coverage");
    }
    if (truth) {
        const auto inverse = inverse_reference_homography(h);
        std::vector<double> errors;
        for (int y = 0; y < 12; ++y)
            for (int x = 0; x < 16; ++x) {
                const double px = (x + .5) * a.width / 16, py = (y + .5) * a.height / 12,
                             z = (*truth)[6] * px + (*truth)[7] * py + (*truth)[8];
                const double qx = ((*truth)[0] * px + (*truth)[1] * py + (*truth)[2]) / z,
                             qy = ((*truth)[3] * px + (*truth)[4] * py + (*truth)[5]) / z;
                if (qx < 20 || qy < 20 || qx >= b.width - 20 || qy >= b.height - 20)
                    continue;
                errors.push_back(reference_transfer_error(h, inverse, px, py, qx, qy));
            }
        result.model_grid_points = errors.size();
        result.grid_p95 = quantile(errors, .95);
        require(errors.size() >= 15 && result.grid_p95 <= 3,
                "Panorama geometry failed independent overlap-grid evaluation");
    }
    if (id == "graf-1-4-hard") {
        require(result.source_only > 10000 && result.target_only > 10000,
                "Difficult pair was reduced to a copied/cropped input");
        require(result.conflict_edges == 0 && result.checker_conflict_edges > 100,
                "The reported fragmented lower region is still cut into pieces");
    }
    for (const auto [name, suffix] : {std::pair{"panorama.png", "-panorama.png"},
                                      {"panorama-transparent.png", "-panorama-transparent.png"},
                                      {"before-checkerboard.png", "-before.png"},
                                      {"coverage.png", "-coverage.png"},
                                      {"origins.png", "-origins.png"},
                                      {"conflicts.png", "-conflicts.png"},
                                      {"seam.png", "-seam.png"}})
        fs::copy_file(folder / name, output / (id + suffix), fs::copy_options::overwrite_existing);
    render_composition_comparison(output / (id + "-comparison.png"), folder / "before-checkerboard.png",
                                  folder / "panorama.png", "PAIR PANORAMA / " + id,
                                  "FULL UNION / ALL UNIQUE SOURCE REGIONS RETAINED / CONFLICT-SAFE COMPOSITION");
    const auto prior = file_sha256(folder / "panorama.png");
    std::ostringstream retry_out, retry_err;
    require(run_stitch_pair(args, retry_out, retry_err) == 2 && file_sha256(folder / "panorama.png") == prior,
            "CLI overwrote previous panorama evidence");
    std::cout << id << ": canvas " << result.width << 'x' << result.height << ", source/target unique "
              << result.source_only << '/' << result.target_only << ", conflicting seam edges " << result.conflict_edges
              << " vs checker " << result.checker_conflict_edges << ", RGB max error " << result.max_rgb_error
              << ", grid p95 " << result.grid_p95 << std::endl;
    return result;
}
RgbImage crop(const RgbImage &image, std::size_t x0, std::size_t y0, std::size_t w, std::size_t h) {
    RgbImage out{w, h, std::vector<std::uint8_t>(3 * w * h)};
    for (std::size_t y = 0; y < h; ++y)
        std::copy_n(image.pixels.begin() + 3 * ((y + y0) * image.width + x0), 3 * w, out.pixels.begin() + 3 * y * w);
    return out;
}
void run(const fs::path &data, const fs::path &pairs, const fs::path &output, bool only_real, bool only_new,
         const fs::path &executable) {
    fs::create_directories(output);
    const auto run = output / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    require(fs::create_directory(run), "Cannot allocate fresh panorama run folder");
    {
        std::ofstream file(output / "verification.json");
        file << "{\"status\":\"running\"}\n";
    }
    std::vector<Result> results;
    if (!only_real && !only_new) {
        for (const auto &f : fixtures)
            require(file_sha256(data / f.name) == f.sha256, "Original photograph checksum mismatch");
        const auto coffee = read_rgb8(data / "coffee.png");
        const auto a = crop(coffee, 0, 0, 460, 380);
        auto b = crop(coffee, 120, 20, 460, 380);
        const ReferenceHomography shift{1, 0, -120, 0, 1, -20, 0, 0, 1};
        results.push_back(run_case("controlled-overlap", a, b, &shift, output, run, true));
        for (auto &v : b.pixels)
            v = static_cast<std::uint8_t>(std::lround(255 * linear_to_srgb(.6 * srgb_to_linear(v / 255.0) + .04)));
        results.push_back(run_case("controlled-exposure", a, b, &shift, output, run, true));
        results.push_back(
            run_case("unrelated-scenes", coffee, read_rgb8(data / "camera.png"), nullptr, output, run, false));
        RgbImage checker{192, 192, std::vector<std::uint8_t>(192 * 192 * 3)};
        for (std::size_t y = 0; y < 192; ++y)
            for (std::size_t x = 0; x < 192; ++x)
                for (std::size_t c = 0; c < 3; ++c)
                    checker.pixels[3 * (y * 192 + x) + c] = (x / 32 + y / 32) % 2 ? 220 : 32;
        results.push_back(run_case("repeated-pattern", checker, checker, nullptr, output, run, false));
    }
    const auto real = [&](const PairFixture &p) {
        require(file_sha256(pairs / p.left) == p.left_hash && file_sha256(pairs / p.right) == p.right_hash &&
                    file_sha256(pairs / p.homography) == p.homography_hash,
                "Real composition pair checksum differs");
        const auto truth = read_reference_homography(pairs / p.homography);
        results.push_back(run_case(std::string(p.id), read_ppm(pairs / p.left), read_ppm(pairs / p.right), &truth,
                                   output, run, true));
    };
    if (!pairs.empty()) {
        if (!only_new)
            for (const auto &p : pair_fixtures)
                real(p);
        if (only_new || (!only_real && fs::exists(pairs / composition_fixture.left)))
            real(composition_fixture);
    }
    require(!results.empty(), "No panorama verification cases selected");
    std::ofstream json(output / "verification.json");
    json << std::setprecision(17)
         << "{\n\"status\":\"passed\",\"implementation\":\"C++20\",\"stage\":\"full_pair_composition\",\n"
         << "\"single_homography_ablation\":true,\n"
         << "\"compiler\":\"" << PANORAMA_VERIFIER_COMPILER << "\",\"build\":\"" << PANORAMA_VERIFIER_BUILD << "\",\n"
         << "\"run_directory\":\"" << run.filename().string() << "\",\"verifier_sha256\":\"" << file_sha256(executable)
         << "\",\"composition_source_sha256\":\"" << file_sha256(fs::path(PANORAMA_SOURCE_DIR) / "src/composition.cpp")
         << "\",\n"
         << "\"no_reference_in_algorithm\":true,\"no_hidden_crop\":true,\"generated_pixels\":0,\n"
         << "\"verification\":\"independent union footprint, every final RGB sample from input images and exported "
            "alpha/gain/bias, "
            "all provenance/coverage pixels, exact transparent alpha, no blends at conflicts, seam conflict reduction, "
            "geometric reference grid\",\n"
         << "\"cases\":[\n";
    for (std::size_t i = 0; i < results.size(); ++i) {
        const auto &r = results[i];
        json << (i ? ",\n" : "") << "{\"id\":\"" << r.id << "\",\"accepted\":" << (r.accepted ? "true" : "false")
             << ",\"width\":" << r.width << ",\"height\":" << r.height << ",\"covered_pixels\":" << r.covered
             << ",\"overlap_pixels\":" << r.overlap << ",\"source_only\":" << r.source_only
             << ",\"target_only\":" << r.target_only << ",\"source_pixels\":" << r.source
             << ",\"target_pixels\":" << r.target << ",\"blended_pixels\":" << r.blended
             << ",\"conflict_pixels\":" << r.conflicts << ",\"seam_edges\":" << r.seam_edges
             << ",\"conflicting_seam_edges\":" << r.conflict_edges
             << ",\"checkerboard_conflicting_edges\":" << r.checker_conflict_edges
             << ",\"maximum_independent_rgb_error\":" << r.max_rgb_error
             << ",\"model_grid_points\":" << r.model_grid_points << ",\"model_grid_p95_px\":" << r.grid_p95
             << ",\"coarse_energy\":" << r.coarse_energy << ",\"final_energy\":" << r.final_energy << '}';
    }
    json << "\n],\n\"additional_scene_manifest\":" << composition_manifest << "}\n";
    json.flush();
    require(bool(json), "Cannot write panorama verification report");
    std::cout << "Composition verification PASSED: " << results.size() << " end-to-end cases\n";
}
} // namespace
int main(int argc, char **argv) {
    try {
        fs::path data, pairs, output;
        bool only_real = false, only_new = false;
        for (int i = 1; i < argc; ++i) {
            const std::string_view option = argv[i];
            if (option == "--only-real") {
                only_real = true;
                continue;
            }
            if (option == "--only-new") {
                only_new = true;
                continue;
            }
            if (i + 1 >= argc)
                throw std::invalid_argument("Missing panorama verifier value");
            if (option == "--data")
                data = argv[++i];
            else if (option == "--pairs")
                pairs = argv[++i];
            else if (option == "--output")
                output = argv[++i];
            else
                throw std::invalid_argument("Unknown panorama verifier option");
        }
        if (output.empty() || (!only_real && !only_new && data.empty()) || ((only_real || only_new) && pairs.empty()))
            throw std::invalid_argument("Usage: panorama_verify_composition --data REAL_DIR [--pairs PAIR_DIR] "
                                        "--output DIR [--only-real|--only-new]");
        output = fs::weakly_canonical(fs::absolute(output));
        for (const auto &path : {data, pairs})
            if (!path.empty()) {
                const auto relative = output.lexically_relative(fs::canonical(path));
                require(!relative.empty() && *relative.begin() == "..", "Output must be outside source data");
            }
        run(data, pairs, output, only_real, only_new, fs::canonical(argv[0]));
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "panorama_verify_composition: " << e.what() << '\n';
        return 1;
    }
}
