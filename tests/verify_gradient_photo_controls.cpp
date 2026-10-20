#include "evidence_space.hpp"
#include "json_root_flag.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/screened_gradient.hpp"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {
using namespace panorama;
namespace fs = std::filesystem;
using Colour = std::array<float, 3>;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
long double decode(std::uint8_t code) {
    const auto v = code / 255.L;
    return v <= .04045L ? v / 12.92L : std::pow((v + .055L) / 1.055L, 2.4L);
}
std::uint8_t encode(float value) {
    return std::uint8_t(std::lround(255 * linear_to_srgb(std::clamp(double(value), 0., 1.))));
}
std::string bytes(const fs::path &path) {
    require(fs::file_size(path) < 128'000'000, "Oversize gradient comparison file");
    std::ifstream in(path, std::ios::binary);
    require(bool(in), "Cannot read gradient comparison file");
    return {std::istreambuf_iterator<char>(in), {}};
}
long double root_number(const std::string &json, std::string_view key) {
    const auto token = "\"" + std::string(key) + "\":";
    const auto position = json.find(token);
    require(position != std::string::npos && json.find(token, position + token.size()) == std::string::npos,
            "Missing/duplicate gradient numeric field");
    const auto begin = position + token.size();
    std::size_t consumed = 0;
    const auto value = std::stold(json.substr(begin), &consumed);
    auto after = begin + consumed;
    while (after < json.size() && std::isspace(static_cast<unsigned char>(json[after])))
        ++after;
    require(std::isfinite(value) && after < json.size() && (json[after] == ',' || json[after] == '}'),
            "Malformed gradient numeric field");
    return value;
}
long double compare_number(const std::string &a, const std::string &b, std::string_view key, bool integer) {
    const auto x = root_number(a, key), y = root_number(b, key), difference = std::abs(x - y);
    if (integer)
        require(x == y && std::floor(x) == x, "Gradient integer decision/count changed across builds");
    else
        require(difference <= std::max(1e-18L, 1e-12L * std::max(std::abs(x), std::abs(y))),
                "Gradient numerical result changed beyond floating comparison tolerance");
    return difference;
}
void comparator_controls() {
    require(compare_number("{\"v\":0.0000004}", "{\"v\":0.00000040000000000000159}", "v", false) < 1e-18L,
            "Gradient floating comparison control failed");
    const auto rejects = [&](const std::string &a, const std::string &b, bool integer = false) {
        bool bad = false;
        try {
            (void)compare_number(a, b, "v", integer);
        } catch (const std::exception &) {
            bad = true;
        }
        require(bad, "Gradient comparator accepted changed/corrupt numeric evidence");
    };
    rejects("{\"v\":0.0001}", "{\"v\":0.0002}");
    rejects("{\"v\":1}", "{\"v\":2}", true);
    rejects("{\"v\":1}", "{\"v\":NaN}");
    rejects("{\"v\":1}", "{\"v\":1,\"v\":2}");
    rejects("{\"v\":1}", "{\"v\":\"1\"}");
}
long double compare_controls(const fs::path &a, const fs::path &b) {
    long double maximum = 0;
    for (const auto *name : {"coffee", "camera", "astronaut"}) {
        for (const auto *file :
             {"before.png", "after.png", "primary.pfm", "corrected.pfm", "control-sheet.png"})
            require(bytes(a / name / file) == bytes(b / name / file),
                    "Gradient photo RGB/PFM/figure is not byte-identical across builds");
        const auto first = bytes(a / name / "verification.json"),
                   second = bytes(b / name / "verification.json");
        for (const auto *key : {"real_photo_control", "independent_captures", "clean_input_bit_exact",
                                "reference_and_unique_pixels_bit_exact", "native_quality_certified"})
            require(verification::json_root_flag(first, key) == verification::json_root_flag(second, key),
                    "Gradient photo boolean decision changed across builds");
        for (const auto *key : {"known_tonal_step", "screening", "mse_before", "mse_after",
                                "maximum_laplacian_change", "maximum_laplacian_equation_error"})
            maximum = std::max(maximum, compare_number(first, second, key, false));
        for (const auto *key : {"changed_pixels", "laplacian_checks", "iterations_total"})
            (void)compare_number(first, second, key, true);
    }
    return maximum;
}
void check(const fs::path &file, const fs::path &root) {
    const auto image = read_rgb8(file, 1'000'000);
    const auto w = image.width, h = image.height, area = checked_area(w, h);
    std::vector<Colour> truth(area), primary(area), current(area);
    std::vector<std::uint8_t> observed(area, 1), fixed(area);
    for (std::size_t p = 0; p < area; ++p) {
        const auto x = p % w;
        fixed[p] = x < w / 2 || x >= w - 8;
        for (std::size_t c = 0; c < 3; ++c) {
            truth[p][c] = float(decode(image.pixels[3 * p + c]));
            primary[p][c] = x < w / 2 ? truth[p][c] : float(double(truth[p][c]) + .025);
        }
    }
    current = primary;
    ScreenedGradientConfig config;
    double maximum_detail_change = 0, maximum_laplacian_error = 0;
    std::size_t detail_checks = 0, iterations = 0;
    for (std::size_t c = 0; c < 3; ++c) {
        std::vector<GradientOffsetEdge> forcing, clean_forcing;
        std::vector<double> rhs(area);
        for (std::size_t y = 0; y < h; ++y) {
            const auto p = y * w + w / 2 - 1, q = p + 1;
            const auto clean_gradient = std::abs(double(truth[q][c]) - truth[p][c]);
            const auto shifted_p = float(double(truth[p][c]) + .025),
                       shifted_q = float(double(truth[q][c]) + .025);
            const auto gradient = std::max(clean_gradient, std::abs(double(shifted_q) - shifted_p));
            const auto jump = double(primary[q][c]) - primary[p][c],
                       delta = std::clamp(jump, -gradient, gradient) - jump;
            forcing.push_back({p, q, delta});
            if (!fixed[p])
                rhs[p] -= delta;
            if (!fixed[q])
                rhs[q] += delta;
            const auto clean_jump = double(truth[q][c]) - truth[p][c];
            clean_forcing.push_back(
                {p, q, std::clamp(clean_jump, -clean_gradient, clean_gradient) - clean_jump});
        }
        const auto pristine = solve_screened_gradient(w, h, observed, fixed, clean_forcing, config);
        require(
            pristine.converged && pristine.iterations == 0 &&
                std::all_of(pristine.offset.begin(), pristine.offset.end(), [](auto x) { return x == 0; }),
            "Gradient correction altered a clean real-photo composite");
        const auto result = solve_screened_gradient(w, h, observed, fixed, forcing, config);
        require(result.converged, "Real-photo gradient control did not converge");
        iterations += result.iterations;
        for (std::size_t p = 0; p < area; ++p) {
            current[p][c] = float(double(primary[p][c]) + result.offset[p]);
            if (fixed[p])
                require(current[p][c] == primary[p][c],
                        "Gradient changed reference/unique real-photo pixels");
        }
        for (std::size_t p = 0; p < area; ++p) {
            if (fixed[p] || rhs[p] != 0)
                continue;
            long double laplacian_change = 0, quantisation = 0;
            const auto ep = static_cast<long double>(current[p][c]) -
                            (static_cast<long double>(primary[p][c]) + result.offset[p]);
            for (auto q : {p % w ? p - 1 : area, p % w + 1 < w ? p + 1 : area, p >= w ? p - w : area,
                           p + w < area ? p + w : area})
                if (q != area) {
                    laplacian_change += (static_cast<long double>(current[p][c]) - current[q][c]) -
                                        (static_cast<long double>(primary[p][c]) - primary[q][c]);
                    const auto eq = static_cast<long double>(current[q][c]) -
                                    (static_cast<long double>(primary[q][c]) + result.offset[q]);
                    quantisation += std::abs(ep) + std::abs(eq);
                }
            const auto error = std::abs(laplacian_change + config.screening * result.offset[p]);
            require(error <= result.maximum_residual + quantisation + 1e-12L,
                    "Native real-photo Laplacian shows uncontrolled detail smoothing");
            maximum_laplacian_error = std::max(maximum_laplacian_error, double(error));
            maximum_detail_change = std::max(maximum_detail_change, double(std::abs(laplacian_change)));
            ++detail_checks;
        }
    }
    long double before = 0, after = 0;
    std::size_t changed = 0;
    RgbImage before_image = image, after_image = image, before_error = image, after_error = image;
    for (std::size_t p = 0; p < area; ++p) {
        changed += current[p] != primary[p];
        for (std::size_t c = 0; c < 3; ++c) {
            const auto a = static_cast<long double>(primary[p][c]) - truth[p][c],
                       b = static_cast<long double>(current[p][c]) - truth[p][c];
            before += a * a;
            after += b * b;
            before_image.pixels[3 * p + c] = encode(primary[p][c]);
            after_image.pixels[3 * p + c] = encode(current[p][c]);
            before_error.pixels[3 * p + c] = std::uint8_t(std::lround(255 * std::min(1.L, 20 * std::abs(a))));
            after_error.pixels[3 * p + c] = std::uint8_t(std::lround(255 * std::min(1.L, 20 * std::abs(b))));
        }
    }
    before /= 3 * area;
    after /= 3 * area;
    require(changed > 0 && after < before && detail_checks > area,
            "Real-photo tone control did not improve known truth");
    fs::create_directories(root);
    write_rgb_pfm(root / "primary.pfm", w, h, primary);
    write_rgb_pfm(root / "corrected.pfm", w, h, current);
    write_rgb_png(root / "before.png", before_image);
    write_rgb_png(root / "after.png", after_image);
    write_rgb_png(root / "error-before-x20.png", before_error);
    write_rgb_png(root / "error-after-x20.png", after_error);
    using namespace detail::raster;
    Canvas sheet(1440, 920);
    sheet.rectangle(0, 0, 1440, 100, ink);
    sheet.text(24, 20, "REAL PHOTO / KNOWN TONAL STEP / OWN GRADIENT SOLVE", 3, white);
    sheet.text(24, 68, "CONTROLLED OPERATOR TEST - NOT INDEPENDENT CAPTURES / CLEAN INPUT IS BIT-EXACT", 2,
               white);
    sheet.fit(image, 24, 135, 448, 310, true);
    sheet.fit(before_image, 496, 135, 448, 310, true);
    sheet.fit(after_image, 968, 135, 448, 310, true);
    sheet.text(24, 465, "REAL ORIGINAL", 2);
    sheet.text(496, 465, "KNOWN STEP +0.025", 2);
    sheet.text(968, 465, "GRADIENT CORRECTED", 2);
    sheet.fit(before_error, 24, 520, 684, 310, true);
    sheet.fit(after_error, 732, 520, 684, 310, true);
    sheet.text(24, 850, "ERROR BEFORE X20", 2);
    sheet.text(732, 850, "ERROR AFTER X20", 2);
    sheet.text(24, 890, "LAPLACIAN DETAIL CHANGE CHECKED AGAINST SCREENING AND ACTUAL FLOAT ROUNDING", 2,
               muted);
    sheet.save(root / "control-sheet.png");
    std::ofstream out(root / "verification.json");
    out << std::setprecision(17)
        << "{\"real_photo_control\":true,\"independent_captures\":false,\"known_tonal_step\":0.025,"
           "\"screening\":"
        << config.screening
        << ",\"clean_input_bit_exact\":true,\"reference_and_unique_pixels_bit_exact\":true,\"changed_"
           "pixels\":"
        << changed << ",\"mse_before\":" << double(before) << ",\"mse_after\":" << double(after)
        << ",\"laplacian_checks\":" << detail_checks
        << ",\"maximum_laplacian_change\":" << maximum_detail_change
        << ",\"maximum_laplacian_equation_error\":" << maximum_laplacian_error
        << ",\"iterations_total\":" << iterations << ",\"native_quality_certified\":false}\n";
    out.flush();
    require(bool(out), "Cannot save real-photo gradient oracle");
    std::cout << file.filename() << " MSE " << double(before) << " -> " << double(after)
              << " / detail checks " << detail_checks << " / max Laplacian equation error "
              << maximum_laplacian_error << std::endl;
}
} // namespace
int main(int argc, char **argv) {
    try {
        comparator_controls();
        if (argc == 2 && std::string_view(argv[1]) == "--compare-self-test") {
            std::cout << "gradient comparison positive and negative controls passed\n";
            return 0;
        }
        if (argc == 5 && std::string_view(argv[1]) == "--compare") {
            const auto maximum = std::max(compare_controls(fs::canonical(argv[2]), fs::canonical(argv[3])),
                                          compare_controls(fs::canonical(argv[2]), fs::canonical(argv[4])));
            std::cout << std::setprecision(17)
                      << "gradient comparison: 30 byte-identical RGB/PFM/figure pairs; 54 numeric "
                         "comparisons; maximum numeric difference "
                      << double(maximum) << '\n';
            return 0;
        }
        require(argc == 3, "Usage: panorama_verify_gradient_photo_controls REAL_PHOTO_DIR EVIDENCE_PARENT");
        const auto root =
            fs::absolute(argv[2]) /
            ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        verification::require_evidence_space(root, 256ULL * 1024 * 1024);
        require(!fs::exists(root), "Gradient photo evidence exists");
        for (const auto *name : {"coffee", "camera", "astronaut"})
            check(fs::path(argv[1]) / (std::string(name) + ".png"), root / name);
        std::cout << "evidence " << root << std::endl;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
