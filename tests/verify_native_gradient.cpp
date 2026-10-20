#include "json_root_flag.hpp"
#include "native_probe_io.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <bit>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <unordered_map>

namespace {
using namespace panorama;
using namespace verification::native_io;
using Colour = std::array<float, 3>;
std::string text(const fs::path &path) {
    require(fs::file_size(path) < 16'000'000, "Oversize gradient JSON");
    std::ifstream in(path);
    require(bool(in), "Cannot read gradient JSON");
    return {std::istreambuf_iterator<char>(in), {}};
}
std::vector<double> read_offset(std::istream &in, std::size_t width, std::size_t height) {
    std::string magic;
    std::size_t w = 0, h = 0;
    std::getline(in, magic);
    in >> w >> h;
    require(magic == "NATIVE_OFFSET_F64_LE_V1" && w == width && h == height && in.get() == '\n',
            "Invalid gradient double field header");
    std::vector<double> out(w * h);
    std::vector<unsigned char> bytes(8 * w);
    for (std::size_t y = 0; y < h; ++y) {
        in.read(reinterpret_cast<char *>(bytes.data()), std::streamsize(bytes.size()));
        require(bool(in), "Truncated gradient double field");
        for (std::size_t x = 0; x < w; ++x) {
            std::uint64_t bits = 0;
            for (std::size_t k = 0; k < 8; ++k)
                bits |= std::uint64_t(bytes[8 * x + k]) << (8 * k);
            out[y * w + x] = std::bit_cast<double>(bits);
            require(std::isfinite(out[y * w + x]), "Nonfinite gradient offset");
        }
    }
    require(in.peek() == std::char_traits<char>::eof(), "Extra gradient field samples");
    return out;
}
std::vector<double> read_offset(const fs::path &path, std::size_t width, std::size_t height) {
    std::ifstream in(path, std::ios::binary);
    require(bool(in), "Cannot read native gradient double field");
    return read_offset(in, width, height);
}
struct Seam {
    std::size_t p = 0, q = 0;
    std::array<double, 3> gradient{}, delta{};
};
void check(const fs::path &root, bool report) {
    const auto binding = csv(root / "binding.csv", 7);
    require(binding.size() == 1, "Missing immutable gradient binding");
    const auto &v = binding[0];
    const auto input = fs::canonical(v[0]);
    const auto reference = index(v[1]);
    const auto lambda = number(v[6]);
    require(lambda == 1. / 65536., "Native gradient screening changed");
    const fs::path bound_paths[]{input / "native/canvas.csv", input / "native/source-id.png",
                                 input / "native/coverage-bits.png", input / "native-seam-observations.csv"};
    for (std::size_t i = 0; i < 4; ++i)
        require(verification::file_sha256(bound_paths[i]) == v[i + 2],
                "Frozen native gradient evidence changed");
    const auto canvas = csv(input / "native/canvas.csv", 10), inputs = csv(input / "inputs.csv", 3),
               maps = csv(input / "native/maps.csv", 7), stats = csv(root / "solver.csv", 10),
               counts = csv(root / "render.csv", 11);
    require(canvas.size() == 1 && inputs.size() >= 5 && inputs.size() <= 15 && reference < inputs.size() &&
                maps.size() == inputs.size() && stats.size() == 3 && counts.size() == 1,
            "Gradient identity/statistics arrays differ");
    const auto width = index(canvas[0][0]), height = index(canvas[0][1]), area = checked_area(width, height);
    require(area <= 32'000'000 && number(canvas[0][9]) == .06,
            "Native gradient budget/edge threshold changed");
    for (std::size_t c = 0; c < 3; ++c)
        require(number(maps[reference][c + 1]) == 1 && number(maps[reference][c + 4]) == 0,
                "Gradient anchor was not the frozen colour reference");
    for (const auto &r : inputs)
        require(verification::file_sha256(r[1]) == r[2], "Native gradient original photo differs");
    const auto metadata = text(root / "metrics.json");
    for (const auto *flag : {"completed", "own_cpp_multigrid_pcg", "fine_residual_checked",
                             "f64_offset_preserved", "unique_and_reference_pixels_unchanged",
                             "coverage_poses_and_affine_maps_unchanged", "source_files_unchanged"})
        require(verification::json_root_flag(metadata, flag), "Missing native gradient invariant");
    for (const auto *flag : {"native_geometry_validated", "native_photometry_validated",
                             "native_quality_certified", "final_panorama_written", "training_run"})
        require(!verification::json_root_flag(metadata, flag),
                "Gradient diagnostic claimed unavailable capabilities");
    const auto primary = pfm(input / "native/native-linear.pfm", width, height),
               current = pfm(root / "native-linear.pfm", width, height);
    const auto sources = read_rgb8(input / "native/source-id.png", 32'000'000),
               coverage = read_rgb8(input / "native/coverage-bits.png", 32'000'000),
               mask = read_rgb8(root / "active-mask.png", 32'000'000),
               display = read_rgb8(root / "diagnostic-candidate.png", 32'000'000);
    for (const auto *im : {&sources, &coverage, &mask, &display})
        require(im->width == width && im->height == height, "Gradient raster shape changed");
    std::vector<std::uint8_t> observed(area), fixed(area), proposed(area);
    std::size_t unknown_count = 0, fixed_count = 0, unique_count = 0, reference_count = 0;
    for (std::size_t p = 0; p < area; ++p) {
        const auto bits = unsigned(coverage.pixels[3 * p]) | (unsigned(coverage.pixels[3 * p + 1]) << 8),
                   s = unsigned(sources.pixels[3 * p]);
        require((bits == 0) == (s == 255) && (!bits || (s < inputs.size() && (bits & (1U << s)))) &&
                    !(bits >> inputs.size()),
                "Gradient original source footprint provenance changed");
        observed[p] = bits != 0;
        if (!bits)
            continue;
        const auto unique = std::popcount(bits) < 2;
        fixed[p] = unique || s == reference;
        unknown_count += !fixed[p];
        fixed_count += fixed[p];
        unique_count += unique;
        reference_count += s == reference;
    }
    std::ifstream ledger(input / "native-seam-observations.csv"), forces(root / "forcing.csv");
    std::string line, force_line;
    require(bool(std::getline(ledger, line)) && row(line).size() == 18 &&
                bool(std::getline(forces, force_line)) && row(force_line).size() == 5,
            "Missing native gradient forcing ledger");
    std::vector<Seam> seams;
    std::unordered_map<std::size_t, std::size_t> seam_index;
    while (std::getline(ledger, line)) {
        const auto r = row(line);
        require(r.size() == 18 && seams.size() < 1'000'000, "Native gradient ledger schema/budget changed");
        Seam e;
        e.p = index(r[0]);
        e.q = index(r[1]);
        const auto bits = index(r[4]);
        require(e.p < area && e.q < area &&
                    ((e.q == e.p + 1 && e.p / width == e.q / width) || e.q == e.p + width) &&
                    index(r[2]) == sources.pixels[3 * e.p] && index(r[3]) == sources.pixels[3 * e.q],
                "Gradient forcing edge/source identity changed");
        std::array<Colour, 4> rgb{};
        for (std::size_t k = 0; k < 4; ++k)
            for (std::size_t c = 0; c < 3; ++c)
                rgb[k][c] = float(number(r[6 + 3 * k + c]));
        require(rgb[0] == primary[e.p] && rgb[3] == primary[e.q] && ((bits & 3) == 3 || (bits & 12) == 12),
                "Gradient forcing changed frozen selected/native observations");
        require(bool(std::getline(forces, force_line)), "Gradient forcing dropped a frozen edge");
        const auto f = row(force_line);
        require(f.size() == 5 && index(f[0]) == e.p && index(f[1]) == e.q,
                "Gradient forcing reordered/changed edge identity");
        for (std::size_t c = 0; c < 3; ++c) {
            double gradient = 0;
            if ((bits & 3) == 3)
                gradient = std::abs(double(rgb[0][c]) - rgb[1][c]);
            if ((bits & 12) == 12)
                gradient = std::max(gradient, std::abs(double(rgb[2][c]) - rgb[3][c]));
            const auto jump = double(primary[e.q][c]) - primary[e.p][c];
            e.gradient[c] = gradient;
            e.delta[c] = std::clamp(jump, -gradient, gradient) - jump;
            require(e.delta[c] == number(f[c + 2]) && std::abs(e.delta[c]) <= .06,
                    "Gradient forcing did not exactly derive from immutable native contrast");
        }
        require(seam_index.emplace(2 * e.p + std::size_t(e.q == e.p + width), seams.size()).second,
                "Duplicate native forcing edge");
        seams.push_back(e);
    }
    require(!ledger.bad() && !std::getline(forces, force_line) && !forces.bad(),
            "Gradient forcing has missing/extra records");
    std::array<double, 3> residual_norm{}, maximum_residual{};
    for (std::size_t c = 0; c < 3; ++c) {
        require(index(stats[c][0]) == c && index(stats[c][1]) == 1 && index(stats[c][2]) <= 256 &&
                    index(stats[c][4]) == unknown_count,
                "Gradient solver claimed wrong channel/convergence/domain");
        const auto offset = read_offset(root / ("offset-" + std::to_string(c) + ".f64"), width, height);
        std::vector<double> rhs(area);
        std::size_t fixed_forcing = 0;
        for (const auto &e : seams) {
            if (!fixed[e.p])
                rhs[e.p] -= e.delta[c];
            if (!fixed[e.q])
                rhs[e.q] += e.delta[c];
            fixed_forcing += fixed[e.p] && fixed[e.q] && e.delta[c] != 0;
        }
        long double rhs_squared = 0, residual_squared = 0;
        double maximum = 0;
        for (std::size_t p = 0; p < area; ++p) {
            require(mask.pixels[3 * p] == mask.pixels[3 * p + 1] &&
                        mask.pixels[3 * p] == mask.pixels[3 * p + 2] &&
                        (mask.pixels[3 * p] == 0 || mask.pixels[3 * p] == 255),
                    "Invalid native gradient active mask");
            const auto raw = float(double(primary[p][c]) + offset[p]);
            proposed[p] |= raw != primary[p][c];
            require(current[p][c] == (mask.pixels[3 * p] ? raw : primary[p][c]),
                    "Gradient RGB cannot be reconstructed exactly from primary plus f64 offset or explicit "
                    "restoration");
            if (!observed[p] || fixed[p]) {
                require(offset[p] == 0 && current[p][c] == primary[p][c] && !mask.pixels[3 * p],
                        "Gradient solver altered a fixed/unique/reference/hole pixel");
                continue;
            }
            // Independent finite-volume residual. No production hierarchy,
            // product(), preconditioner, solver or stopping helper is linked.
            long double residual = lambda * offset[p] - rhs[p];
            for (auto q : {p % width ? p - 1 : area, p % width + 1 < width ? p + 1 : area,
                           p >= width ? p - width : area, p + width < area ? p + width : area})
                if (q != area && observed[q])
                    residual += static_cast<long double>(offset[p]) - offset[q];
            maximum = std::max(maximum, double(std::abs(residual)));
            residual_squared += residual * residual;
            rhs_squared += static_cast<long double>(rhs[p]) * rhs[p];
        }
        const auto norm = double(std::sqrt(residual_squared)), rhs_norm = double(std::sqrt(rhs_squared));
        residual_norm[c] = norm;
        maximum_residual[c] = maximum;
        require(norm <= 1e-7 * std::max(1., rhs_norm) && maximum <= 1e-6 &&
                    fixed_forcing == index(stats[c][5]) && std::abs(rhs_norm - number(stats[c][7])) < 1e-10 &&
                    std::abs(norm - number(stats[c][8])) < 1e-10 &&
                    std::abs(maximum - number(stats[c][9])) < 1e-12,
                "Native gradient independent fine-grid equation/stopping check failed");
        std::cout << "gradient independent channel " << c << " residual " << norm << " max " << maximum
                  << std::endl;
    }
    std::size_t proposed_count = 0, changed = 0, restored = 0, clipped = 0, edges = 0, conflicts = 0;
    int maximum_code = 0;
    double maximum_excess = 0, squared_before = 0, squared_after = 0;
    for (std::size_t p = 0; p < area; ++p) {
        proposed_count += proposed[p] != 0;
        changed += current[p] != primary[p];
        restored += proposed[p] && !mask.pixels[3 * p];
        require(bool(mask.pixels[3 * p]) == (current[p] != primary[p]),
                "Native gradient mask differs from actual RGB changes");
        bool outside = false;
        for (std::size_t c = 0; c < 3; ++c) {
            const auto value = std::clamp(static_cast<long double>(current[p][c]), 0.L, 1.L);
            const auto code =
                observed[p]
                    ? std::llround(255 * (value <= .0031308L ? 12.92L * value
                                                             : 1.055L * std::pow(value, 1 / 2.4L) - .055L))
                    : 0LL;
            maximum_code = std::max(maximum_code, std::abs(int(code) - display.pixels[3 * p + c]));
            outside |= current[p][c] < 0 || current[p][c] > 1;
        }
        clipped += observed[p] && outside;
    }
    for (std::size_t q = 0; q < area; ++q)
        for (auto p : {q % width ? q - 1 : area, q >= width ? q - width : area}) {
            if (p == area || !observed[p] || !observed[q])
                continue;
            std::array<double, 3> gradient{};
            const bool cross = sources.pixels[3 * p] != sources.pixels[3 * q];
            if (cross) {
                const auto it = seam_index.find(2 * p + std::size_t(q == p + width));
                require(it != seam_index.end(),
                        "Native gradient audit omitted an original source transition");
                gradient = seams[it->second].gradient;
            } else
                for (std::size_t c = 0; c < 3; ++c)
                    gradient[c] = std::abs(double(primary[p][c]) - primary[q][c]);
            double before = 0, after = 0;
            for (std::size_t c = 0; c < 3; ++c) {
                before = std::max(before, std::abs(double(primary[p][c]) - primary[q][c]) - gradient[c]);
                after = std::max(after, std::abs(double(current[p][c]) - current[q][c]) - gradient[c]);
            }
            ++edges;
            conflicts += after > .06;
            maximum_excess = std::max(maximum_excess, after);
            if (cross) {
                squared_before += before * before;
                squared_after += after * after;
            }
        }
    require(!conflicts && maximum_excess <= .06 && maximum_code <= 1 &&
                proposed_count == index(counts[0][0]) && changed == index(counts[0][1]) &&
                restored == index(counts[0][2]) && std::abs(maximum_excess - number(counts[0][4])) < 1e-12 &&
                std::abs(squared_before - number(counts[0][5])) < 1e-9 &&
                std::abs(squared_after - number(counts[0][6])) < 1e-9 && fixed_count == index(counts[0][7]) &&
                unique_count == index(counts[0][8]) && reference_count == index(counts[0][9]) &&
                clipped == index(counts[0][10]),
            "Native gradient ALL-edge display/coverage/counter check failed");
    const auto framing = csv(input / "native/framing.csv", 5);
    require(framing.size() == 1, "Frozen native crop missing");
    const auto x0 = index(framing[0][0]), y0 = index(framing[0][1]), fw = index(framing[0][2]),
               fh = index(framing[0][3]);
    const auto crop = read_rgb8(root / "diagnostic-candidate-framed.png", 32'000'000);
    require(crop.width == fw && crop.height == fh && x0 + fw <= width && y0 + fh <= height,
            "Native gradient changed frozen presentation crop");
    for (std::size_t y = 0; y < fh; ++y)
        for (std::size_t x = 0; x < fw; ++x)
            for (std::size_t c = 0; c < 3; ++c) {
                const auto p = (y0 + y) * width + x0 + x;
                require(observed[p] && crop.pixels[3 * (y * fw + x) + c] == display.pixels[3 * p + c],
                        "Gradient crop fabricated or resampled output pixels");
            }
    if (report) {
        require(!fs::exists(root / "verification.json"), "Gradient verification already exists");
        std::ofstream out(root / "verification.json");
        out << std::setprecision(17)
            << "{\"independent_cpp_fine_grid_oracle\":true,\"all_f64_offsets_checked\":true,\"exact_float_"
               "rgb_reconstruction\":true,\"all_observed_edges_checked\":"
            << edges << ",\"strict_threshold\":0.06,\"numerical_edge_slack\":0,\"conflicts\":" << conflicts
            << ",\"maximum_excess\":" << maximum_excess << ",\"changed_pixels\":" << changed
            << ",\"restored_pixels\":" << restored
            << ",\"unique_reference_and_holes_fixed\":true,\"squared_seam_excess_before\":" << squared_before
            << ",\"squared_seam_excess_after\":" << squared_after
            << ",\"maximum_png_code_error\":" << maximum_code
            << ",\"framing_exact\":true,\"native_photometry_certified\":false,\"native_quality_certified\":"
               "false,\"final_panorama_certified\":false}\n";
        finish(out);
    }
    std::cout << "gradient ALL edges " << edges << " conflicts " << conflicts << " changed " << changed
              << " restored " << restored << " squared seams " << squared_before << " -> " << squared_after
              << std::endl;
}
void self_test() {
    require(row("\"a,b\"\"c\",2") == std::vector<std::string>{"a,b\"c", "2"},
            "Gradient CSV quoted-path control failed");
    const double jump = .04, gradient = .01;
    require(std::abs(std::clamp(jump, -gradient, gradient) - jump + .03) < 1e-16,
            "Gradient forcing sign control failed");
    require(std::clamp(-.2, -.3, .3) + .2 == 0, "Gradient natural edge would be flattened");
    const auto binary = [](double a, double b) {
        std::string data = "NATIVE_OFFSET_F64_LE_V1\n2 1\n";
        for (const auto value : {a, b}) {
            const auto bits = std::bit_cast<std::uint64_t>(value);
            for (std::size_t k = 0; k < 8; ++k)
                data.push_back(char((bits >> (8 * k)) & 255));
        }
        return data;
    };
    const auto valid = binary(0, 3.25);
    std::istringstream stream(valid);
    require(read_offset(stream, 2, 1) == std::vector<double>{0, 3.25},
            "Gradient little-endian f64 decode control failed");
    const auto rejects = [&](const std::string &data) {
        bool rejected = false;
        try {
            std::istringstream bad(data);
            (void)read_offset(bad, 2, 1);
        } catch (const std::exception &) {
            rejected = true;
        }
        require(rejected, "Gradient reference accepted corrupt double field");
    };
    rejects(valid.substr(0, valid.size() - 1));
    rejects(valid + '\0');
    rejects(binary(0, std::numeric_limits<double>::quiet_NaN()));
    rejects("WRONG_HEADER\n2 1\n");
    std::cout << "native gradient independent controls passed\n";
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--self-test")
            self_test();
        else if (argc == 3 && std::string_view(argv[1]) == "--check")
            check(fs::canonical(argv[2]), false);
        else {
            require(argc == 2,
                    "Usage: panorama_verify_native_gradient RUN_ROOT | --check RUN_ROOT | --self-test");
            check(fs::canonical(argv[1]), true);
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
