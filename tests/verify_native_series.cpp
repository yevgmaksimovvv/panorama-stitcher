#include "json_root_flag.hpp"
#include "panorama/codecs.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace {
namespace fs = std::filesystem;
using panorama::RgbImage;
using Matrix = std::array<long double, 9>;
using Point = std::array<long double, 2>;
using Colour = std::array<long double, 3>;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
std::string text(const fs::path &p) {
    require(fs::file_size(p) < 16'000'000, "Missing/oversize native JSON evidence");
    std::ifstream in(p);
    require(bool(in), "Cannot read native JSON evidence");
    return {std::istreambuf_iterator<char>(in), {}};
}
std::vector<std::string> row(std::string_view line) {
    std::vector<std::string> out;
    std::string field;
    bool quoted = false, closed = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const auto c = line[i];
        if (quoted) {
            if (c == '"') {
                if (i + 1 < line.size() && line[i + 1] == '"') {
                    field += '"';
                    ++i;
                } else {
                    quoted = false;
                    closed = true;
                }
            } else
                field += c;
        } else if (c == ',') {
            out.push_back(field);
            field.clear();
            closed = false;
        } else if (c == '"') {
            require(field.empty() && !closed, "Malformed native CSV quote");
            quoted = true;
        } else {
            require(!closed, "Native CSV text after closing quote");
            field += c;
        }
    }
    require(!quoted, "Unclosed native CSV quote");
    out.push_back(field);
    return out;
}
using Table = std::vector<std::vector<std::string>>;
Table csv(const fs::path &p, std::size_t columns, std::size_t maximum_bytes = 1'000'000) {
    require(fs::file_size(p) < maximum_bytes, "Missing/oversize native metadata CSV");
    std::ifstream in(p);
    std::string line;
    require(bool(std::getline(in, line)) && row(line).size() == columns, "Malformed native metadata header");
    Table out;
    while (std::getline(in, line)) {
        auto r = row(line);
        require(r.size() == columns, "Native CSV schema differs");
        out.push_back(std::move(r));
    }
    require(!in.bad(), "Native metadata read failed");
    return out;
}
long double number(const std::string &s) {
    std::size_t used = 0;
    const auto v = std::stold(s, &used);
    require(used == s.size() && std::isfinite(v), "Malformed native numeric field");
    return v;
}
std::size_t index(const std::string &s) {
    const auto v = number(s);
    require(v >= 0 && v <= 256'000'000 && std::floor(v) == v, "Invalid native index");
    return std::size_t(v);
}
long long coordinate(const std::string &s) {
    const auto v = number(s);
    require(std::abs(v) <= 1e9L && std::floor(v) == v, "Invalid native signed coordinate");
    return static_cast<long long>(v);
}
Matrix matrix(const std::vector<std::string> &r) {
    require(r.size() == 10, "Native matrix row shape differs");
    Matrix h;
    for (std::size_t k = 0; k < 9; ++k)
        h[k] = number(r[k + 1]);
    return h;
}
Matrix inverse(const Matrix &h) {
    return {h[4] * h[8] - h[5] * h[7], h[2] * h[7] - h[1] * h[8], h[1] * h[5] - h[2] * h[4],
            h[5] * h[6] - h[3] * h[8], h[0] * h[8] - h[2] * h[6], h[2] * h[3] - h[0] * h[5],
            h[3] * h[7] - h[4] * h[6], h[1] * h[6] - h[0] * h[7], h[0] * h[4] - h[1] * h[3]};
}
std::optional<Point> project(const Matrix &h, Point p) {
    const auto z = h[6] * p[0] + h[7] * p[1] + h[8];
    if (z == 0)
        return {};
    Point q{(h[0] * p[0] + h[1] * p[1] + h[2]) / z, (h[3] * p[0] + h[4] * p[1] + h[5]) / z};
    return std::isfinite(q[0]) && std::isfinite(q[1]) ? std::optional{q} : std::nullopt;
}
struct Canvas {
    std::size_t width, height, reference;
    long long x, y;
    bool cylinder;
    long double focal, cx, cy;
    double threshold;
};
Point forward_surface(const Canvas &c, Point p) {
    if (!c.cylinder)
        return p;
    const auto t = (p[0] - c.cx) / c.focal;
    return {c.cx + c.focal * std::atan(t), c.cy + (p[1] - c.cy) / std::sqrt(1 + t * t)};
}
std::optional<Point> reference_point(const Canvas &c, std::size_t p) {
    Point q{static_cast<long double>(c.x) + p % c.width, static_cast<long double>(c.y) + p / c.width};
    if (c.cylinder) {
        const auto a = (q[0] - c.cx) / c.focal;
        if (std::abs(a) >= std::numbers::pi_v<long double> / 2)
            return {};
        q = {c.cx + c.focal * std::tan(a), c.cy + (q[1] - c.cy) / std::cos(a)};
    }
    return q;
}
std::vector<std::array<float, 3>> pfm(const fs::path &p, std::size_t width, std::size_t height) {
    std::ifstream in(p, std::ios::binary);
    std::string magic;
    std::size_t w = 0, h = 0;
    double scale = 0;
    in >> magic >> w >> h >> scale;
    require(bool(in) && magic == "PF" && w == width && h == height && std::abs(scale) == 1 &&
                in.get() == '\n',
            "Invalid native RGB PFM header");
    std::vector<std::array<float, 3>> result(width * height);
    std::vector<unsigned char> bytes(12 * width);
    for (std::size_t y = height; y-- > 0;) {
        in.read(reinterpret_cast<char *>(bytes.data()), std::streamsize(bytes.size()));
        require(bool(in), "Truncated native float RGB");
        for (std::size_t x = 0; x < width; ++x)
            for (std::size_t c = 0; c < 3; ++c) {
                const auto offset = 4 * (3 * x + c);
                std::uint32_t bits = 0;
                for (std::size_t b = 0; b < 4; ++b)
                    bits |= std::uint32_t(bytes[offset + (scale < 0 ? b : 3 - b)]) << (8 * b);
                const auto v = std::bit_cast<float>(bits);
                require(std::isfinite(v), "Nonfinite native float RGB");
                result[y * width + x][c] = v;
            }
    }
    require(in.peek() == std::char_traits<char>::eof(), "Extra native floating pixels");
    return result;
}
struct Sampler {
    const Canvas &canvas;
    const std::vector<RgbImage> &images;
    std::vector<Matrix> backwards;
    std::vector<std::array<long double, 6>> maps;
    std::array<long double, 256> linear;
    Sampler(const Canvas &c, const std::vector<RgbImage> &rgb, const Table &poses, const Table &m)
        : canvas(c), images(rgb) {
        for (const auto &r : poses)
            backwards.push_back(inverse(matrix(r)));
        for (const auto &r : m) {
            std::array<long double, 6> map;
            for (std::size_t k = 0; k < 6; ++k)
                map[k] = number(r[k + 1]);
            maps.push_back(map);
        }
        for (std::size_t i = 0; i < 256; ++i) {
            const auto v = i / 255.L;
            linear[i] = v <= .04045L ? v / 12.92L : std::pow((v + .055L) / 1.055L, 2.4L);
        }
    }
    std::optional<Point> location(std::size_t source, const std::optional<Point> &ref) const {
        if (!ref)
            return {};
        const auto q = project(backwards[source], *ref);
        if (!q)
            return {};
        const auto &im = images[source];
        if ((*q)[0] < -1e-9L || (*q)[1] < -1e-9L || (*q)[0] > im.width - 1 + 1e-9L ||
            (*q)[1] > im.height - 1 + 1e-9L)
            return {};
        return Point{std::clamp((*q)[0], 0.L, static_cast<long double>(im.width - 1)),
                     std::clamp((*q)[1], 0.L, static_cast<long double>(im.height - 1))};
    }
    Colour colour(std::size_t source, Point p) const {
        const auto &im = images[source];
        const auto x = std::size_t(p[0]), y = std::size_t(p[1]);
        const auto u = p[0] - x, v = p[1] - y;
        Colour out{};
        for (std::size_t c = 0; c < 3; ++c) {
            long double sum = 0;
            for (std::size_t yy = 0; yy < 2; ++yy)
                for (std::size_t xx = 0; xx < 2; ++xx)
                    sum += (xx ? u : 1 - u) * (yy ? v : 1 - v) *
                           linear[im.pixels[3 * (std::min(y + yy, im.height - 1) * im.width +
                                                 std::min(x + xx, im.width - 1)) +
                                            c]];
            out[c] = maps[source][c] * sum + maps[source][3 + c];
        }
        return out;
    }
};
double output_excess(unsigned mask, const std::array<std::array<float, 3>, 4> &v,
                     const std::array<float, 3> &first, const std::array<float, 3> &second) {
    const bool a = (mask & 3) == 3, b = (mask & 12) == 12;
    if (!a && !b)
        return -1;
    double result = 0;
    for (std::size_t c = 0; c < 3; ++c) {
        double gradient = 0;
        if (a)
            gradient = std::abs(double(v[0][c]) - v[1][c]);
        if (b)
            gradient = std::max(gradient, std::abs(double(v[2][c]) - v[3][c]));
        result = std::max(result, std::abs(double(first[c]) - second[c]) - gradient);
    }
    return result;
}
double exact_excess(unsigned mask, const std::array<std::array<float, 3>, 4> &v) {
    return output_excess(mask, v, v[0], v[3]);
}
struct Rectangle {
    std::size_t x = 0, y = 0, w = 0, h = 0;
};
Rectangle opposite_axis_rectangle(const RgbImage &bits) {
    const auto width = bits.width, height = bits.height;
    std::vector<std::size_t> horizontal(height);
    Rectangle best;
    for (std::size_t x = 0; x < width; ++x) {
        for (std::size_t y = 0; y < height; ++y)
            horizontal[y] = (bits.pixels[3 * (y * width + x)] || bits.pixels[3 * (y * width + x) + 1])
                                ? horizontal[y] + 1
                                : 0;
        std::vector<std::pair<std::size_t, std::size_t>> stack;
        for (std::size_t y = 0; y <= height; ++y) {
            const auto run = y == height ? 0 : horizontal[y];
            auto start = y;
            while (!stack.empty() && stack.back().second > run) {
                const auto [begin, w] = stack.back();
                stack.pop_back();
                const Rectangle r{x + 1 - w, begin, w, y - begin};
                const auto area = r.w * r.h, old = best.w * best.h;
                if (area > old ||
                    (area == old &&
                     (r.w > best.w || (r.w == best.w && (r.y < best.y || (r.y == best.y && r.x < best.x))))))
                    best = r;
                start = begin;
            }
            if (run && (stack.empty() || stack.back().second < run))
                stack.emplace_back(start, run);
        }
    }
    return best;
}
void verify(const fs::path &root, bool write_report = true) {
    const auto stage = text(root / "pipeline.json"), native = text(root / "native/metrics.json");
    if (fs::exists(root / "native/deformation-frames.csv")) {
        const auto fields = csv(root / "native/deformation-frames.csv", 6);
        require(std::none_of(fields.begin(), fields.end(), [](const auto &r) { return index(r[1]) != 0; }),
                "Standalone native verifier does not yet implement nonlinear inverse evidence; certification "
                "refused");
    }
    require(verification::json_root_flag(stage, "processing_completed") &&
                verification::json_root_flag(stage, "native_completed") &&
                !verification::json_root_flag(stage, "reference_geometry_loaded") &&
                !verification::json_root_flag(stage, "final_panorama_written") &&
                !verification::json_root_flag(native, "native_geometry_validated") &&
                !verification::json_root_flag(native, "native_photometry_validated") &&
                !verification::json_root_flag(native, "final_panorama_written") &&
                !verification::json_root_flag(native, "camera_calibrated") &&
                !verification::json_root_flag(native, "native_quality_validated"),
            "Native diagnostic claimed missing capabilities or was incomplete");
    require(!write_report ||
                (!fs::exists(root / "verification.json") && !fs::exists(root / "verification.json.pending")),
            "Native verification output already exists");
    const auto canvas = csv(root / "native/canvas.csv", 10);
    require(canvas.size() == 1, "Native canvas identity changed");
    const auto &v = canvas[0];
    Canvas c{index(v[0]),      index(v[1]),  index(v[4]),  coordinate(v[2]), coordinate(v[3]),
             index(v[5]) == 1, number(v[6]), number(v[7]), number(v[8]),     double(number(v[9]))};
    const auto area = panorama::checked_area(c.width, c.height);
    require(index(v[5]) <= 1 && (!c.cylinder || (c.focal > 0 && c.focal <= 1e6L)),
            "Invalid native chart mode/focal");
    require(area <= 32'000'000 && c.width <= 32768 && c.height <= 32768 && c.threshold == .06,
            "Native verification budget/immutable seam threshold changed");
    const auto input = csv(root / "inputs.csv", 3), poses = csv(root / "native/poses.csv", 10),
               maps = csv(root / "native/maps.csv", 7), grids = csv(root / "native/grids.csv", 16),
               working_poses = csv(root / "working/diagnostic-poses.csv", 10);
    const auto count = input.size();
    const auto working_maps = csv(root / "working/photometry/maps.csv", 7);
    require(working_maps.size() == count, "Native working colour-map source count changed");
    require(count >= 5 && count <= 15 && poses.size() == count && maps.size() == count &&
                grids.size() == count && working_poses.size() == count && c.reference < count,
            "Native original source identity arrays differ");
    std::vector<RgbImage> originals;
    std::size_t original_pixels = 0;
    for (std::size_t i = 0; i < count; ++i) {
        require(index(input[i][0]) == i && index(poses[i][0]) == i && index(maps[i][0]) == i &&
                    index(grids[i][0]) == i && index(working_poses[i][0]) == i,
                "Native source slot identity changed");
        for (std::size_t k = 0; k < 7; ++k)
            require(number(maps[i][k]) == number(working_maps[i][k]),
                    "Native seam repair changed frozen photometric maps");
        require(verification::file_sha256(input[i][1]) == input[i][2],
                "Original file differs from RGB-only native experiment");
        originals.push_back(panorama::read_rgb8(input[i][1], 32'000'000));
        const auto &im = originals.back();
        original_pixels += panorama::checked_area(im.width, im.height);
        require(original_pixels <= 256'000'000 && im.width == index(grids[i][1]) &&
                    im.height == index(grids[i][2]),
                "Native source extent/budget changed");
        const auto h = matrix(working_poses[i]), hn = matrix(poses[i]);
        for (unsigned y = 0; y <= 4; ++y)
            for (unsigned x = 0; x <= 4; ++x) {
                const Point p{(im.width - 1) * x / 4.L, (im.height - 1) * y / 4.L};
                const auto q = project(h, {(p[0] + .5L) * index(grids[i][3]) / im.width - .5L,
                                           (p[1] + .5L) * index(grids[i][4]) / im.height - .5L});
                const auto actual = project(hn, p);
                require(q && actual, "Exported native coordinate chain has a pole");
                const Point expected{
                    ((*q)[0] + .5L) * index(grids[c.reference][1]) / index(grids[c.reference][3]) - .5L,
                    ((*q)[1] + .5L) * index(grids[c.reference][2]) / index(grids[c.reference][4]) - .5L};
                require(std::abs(expected[0] - (*actual)[0]) < 1e-6L &&
                            std::abs(expected[1] - (*actual)[1]) < 1e-6L,
                        "Exported native poses lost independent pixel-centre coordinate conversion");
            }
        for (unsigned edge = 0; edge < 4; ++edge)
            for (unsigned k = 0; k <= 20000; ++k) {
                const auto t = k / 20000.L;
                const Point p =
                    edge == 0   ? Point{(im.width - 1) * t, 0}
                    : edge == 1 ? Point{static_cast<long double>(im.width - 1), (im.height - 1) * t}
                    : edge == 2 ? Point{(im.width - 1) * t, static_cast<long double>(im.height - 1)}
                                : Point{0, (im.height - 1) * t};
                const auto q = project(hn, p);
                require(bool(q), "Native original edge crossed a projective pole");
                const auto s = forward_surface(c, *q);
                require(s[0] >= c.x - 1e-8L && s[1] >= c.y - 1e-8L &&
                            s[0] <= static_cast<long double>(c.x) + c.width - 1 + 1e-8L &&
                            s[1] <= static_cast<long double>(c.y) + c.height - 1 + 1e-8L,
                        "Native canvas cropped an original border or curved-edge extremum");
            }
    }
    const auto source = panorama::read_rgb8(root / "native/source-id.png", 32'000'000),
               coverage = panorama::read_rgb8(root / "native/coverage-bits.png", 32'000'000),
               rgb = panorama::read_rgb8(root / "native/diagnostic-primary.png", 32'000'000);
    require(source.width == c.width && source.height == c.height && coverage.width == c.width &&
                coverage.height == c.height && rgb.width == c.width && rgb.height == c.height,
            "Native serialized RGB/source/coverage shapes differ");
    const auto floating = pfm(root / "native/native-linear.pfm", c.width, c.height);
    Sampler sampler(c, originals, poses, maps);
    std::size_t checked = 0, covered = 0, negative = 0, above = 0;
    long double maximum_float = 0;
    int maximum_code = 0;
    std::vector<std::size_t> source_pixels(count), source_footprints(count);
    for (std::size_t p = 0; p < area; ++p) {
        const auto ref = reference_point(c, p);
        unsigned bits = 0;
        const auto chosen = source.pixels[3 * p];
        std::optional<Point> selected_location;
        for (std::size_t s = 0; s < count; ++s) {
            const auto q = sampler.location(s, ref);
            if (q) {
                bits |= 1U << s;
                ++source_footprints[s];
                if (chosen == s)
                    selected_location = q;
            }
        }
        const auto saved = unsigned(coverage.pixels[3 * p]) | (unsigned(coverage.pixels[3 * p + 1]) << 8);
        require(saved == bits && coverage.pixels[3 * p + 2] == 0 && source.pixels[3 * p + 1] == chosen &&
                    source.pixels[3 * p + 2] == chosen,
                "Native serialized full source union differs from independent original-footprint oracle");
        if (!bits) {
            require(chosen == 255 && floating[p] == std::array<float, 3>{0, 0, 0},
                    "Unobserved native pixel was fabricated");
            continue;
        }
        require(chosen < count && selected_location, "Native pixel selected an absent original source");
        ++covered;
        ++source_pixels[chosen];
        const auto expected = sampler.colour(chosen, *selected_location);
        for (std::size_t ch = 0; ch < 3; ++ch) {
            const auto error = std::abs(expected[ch] - floating[p][ch]);
            maximum_float = std::max(maximum_float, error);
            require(error <= 2e-6L,
                    "Native float RGB cannot be reconstructed from original codes, pose and affine map");
            const auto value = std::clamp(static_cast<long double>(floating[p][ch]), 0.L, 1.L);
            const auto encoded = std::llround(
                255 * (value <= .0031308L ? 12.92L * value : 1.055L * std::pow(value, 1 / 2.4L) - .055L));
            maximum_code = std::max(maximum_code, std::abs(int(encoded) - int(rgb.pixels[3 * p + ch])));
            ++checked;
            negative += floating[p][ch] < 0;
            above += floating[p][ch] > 1;
        }
        if (p && p % c.width == 0 && (p / c.width) % 512 == 0)
            std::cout << "native reference rows " << (p / c.width) << '/' << c.height << std::endl;
    }
    require(maximum_code <= 1 && covered > 0, "Native display encoding/reference coverage failed");
    std::cout << "native original RGB channels " << checked << " maximum float " << double(maximum_float)
              << std::endl;
    std::ifstream ledger(root / "native-seam-observations.csv");
    std::string line;
    require(bool(std::getline(ledger, line)) && row(line).size() == 18,
            "Missing native complete seam ledger");
    std::size_t edges = 0, conflicts = 0, unknown = 0;
    std::vector<std::uint8_t> problems(area);
    double maximum_excess = 0;
    for (std::size_t q = 0; q < area; ++q)
        for (const auto p : {q % c.width ? q - 1 : area, q >= c.width ? q - c.width : area}) {
            if (p == area)
                continue;
            const auto a = source.pixels[3 * p], b = source.pixels[3 * q];
            if (a == 255 || b == 255 || a == b)
                continue;
            require(bool(std::getline(ledger, line)), "Native seam ledger dropped a transition");
            const auto r = row(line);
            require(r.size() == 18, "Native seam ledger schema changed");
            require(index(r[0]) == p && index(r[1]) == q && index(r[2]) == a && index(r[3]) == b,
                    "Native seam ledger changed edge or source identity");
            const auto cp = unsigned(coverage.pixels[3 * p]) | (unsigned(coverage.pixels[3 * p + 1]) << 8),
                       cq = unsigned(coverage.pixels[3 * q]) | (unsigned(coverage.pixels[3 * q + 1]) << 8);
            const auto mask = unsigned(bool(cp & (1U << a))) | (unsigned(bool(cq & (1U << a))) << 1) |
                              (unsigned(bool(cp & (1U << b))) << 2) | (unsigned(bool(cq & (1U << b))) << 3);
            require(index(r[4]) == mask && (mask & 9) == 9,
                    "Native seam ledger invented/removed source observations");
            std::array<std::array<float, 3>, 4> values{};
            for (std::size_t k = 0; k < 4; ++k) {
                for (std::size_t ch = 0; ch < 3; ++ch)
                    values[k][ch] = float(number(r[6 + 3 * k + ch]));
                if (mask & (1U << k)) {
                    const auto frame = k < 2 ? a : b;
                    const auto pixel = (k % 2) == 0 ? p : q;
                    const auto location = sampler.location(frame, reference_point(c, pixel));
                    require(bool(location), "Native seam source left its original footprint");
                    const auto gold = sampler.colour(frame, *location);
                    for (std::size_t ch = 0; ch < 3; ++ch)
                        require(std::abs(gold[ch] - values[k][ch]) <= 2e-6L,
                                "Native unused seam-gradient RGB is not an original sample");
                } else
                    require(values[k] == std::array<float, 3>{0, 0, 0},
                            "Unavailable seam source masqueraded as observed colour");
            }
            require(values[0] == floating[p] && values[3] == floating[q],
                    "Native seam ledger selected RGB differs from the float master");
            const auto excess = exact_excess(mask, values);
            require(double(number(r[5])) == excess,
                    "Native seam gate does not exactly reproduce from serialized float observations");
            const bool missing = excess < 0, bad = !missing && excess > c.threshold;
            unknown += missing;
            conflicts += bad;
            ++edges;
            maximum_excess = std::max(maximum_excess, excess);
            if (missing || bad) {
                const auto flag = std::uint8_t(missing ? 2 : 1);
                problems[p] |= flag;
                problems[q] |= flag;
            }
        }
    require(!std::getline(ledger, line) && !ledger.bad(), "Native seam ledger has extra/unbound transitions");
    require(verification::json_root_flag(native, "seam_supported") == (!conflicts && !unknown),
            "Native seam permission contradicts strict independent 0.06 gate");
    const auto overlay = panorama::read_rgb8(root / "native/native-seam-problems.png", 32'000'000);
    require(overlay.width == c.width && overlay.height == c.height,
            "Native seam problem display changed extent");
    for (std::size_t p = 0; p < area; ++p)
        for (std::size_t ch = 0; ch < 3; ++ch) {
            const std::array<std::uint8_t, 3> colour = (problems[p] & 1)
                                                           ? std::array<std::uint8_t, 3>{255, 20, 20}
                                                           : std::array<std::uint8_t, 3>{230, 40, 245};
            require(overlay.pixels[3 * p + ch] == (problems[p] ? colour[ch] : rgb.pixels[3 * p + ch]),
                    "Native diagnostics hid a problem endpoint or altered unaffected pixels");
        }
    const auto rect = opposite_axis_rectangle(coverage);
    const auto framing = csv(root / "native/framing.csv", 5);
    require(framing.size() == 1, "Missing native exact presentation rectangle");
    require(index(framing[0][0]) == rect.x && index(framing[0][1]) == rect.y &&
                index(framing[0][2]) == rect.w && index(framing[0][3]) == rect.h &&
                index(framing[0][4]) == covered - rect.w * rect.h,
            "Native crop differs from independent opposite-axis maximal-rectangle oracle");
    const auto cropped = panorama::read_rgb8(root / "native/diagnostic-primary-framed.png", 32'000'000);
    require(cropped.width == rect.w && cropped.height == rect.h, "Native framed image changed shape");
    for (std::size_t y = 0; y < rect.h; ++y)
        for (std::size_t x = 0; x < rect.w; ++x) {
            const auto p = (rect.y + y) * c.width + rect.x + x;
            require(coverage.pixels[3 * p] || coverage.pixels[3 * p + 1],
                    "Native crop contains invented/unobserved pixels");
            for (std::size_t ch = 0; ch < 3; ++ch)
                require(cropped.pixels[3 * (y * rect.w + x) + ch] == rgb.pixels[3 * p + ch],
                        "Native crop resampled or altered original output RGB");
        }
    if (write_report) {
        std::ofstream out(root / "verification.json.pending");
        out << std::setprecision(17)
            << "{\"own_cpp_independent_verifier\":true,\"all_original_footprints_checked\":true,\"original_"
               "rgb_"
               "channels_"
               "checked\":"
            << checked << ",\"maximum_float_error\":" << double(maximum_float)
            << ",\"maximum_png_code_error\":" << maximum_code << ",\"covered_pixels\":" << covered
            << ",\"all_seam_observations_checked\":" << edges
            << ",\"seam_gate_recomputed_exactly\":true,\"seam_threshold\":0.06,\"conflicting_seam_edges\":"
            << conflicts << ",\"unknown_seam_edges\":" << unknown
            << ",\"maximum_seam_excess\":" << maximum_excess
            << ",\"native_seams_supported\":" << ((!conflicts && !unknown) ? "true" : "false")
            << ",\"framing_maximal_and_exact\":true,\"native_quality_certified\":false,\"final_panorama_"
               "certified\":"
               "false,"
               "\"negative_float_channels\":"
            << negative << ",\"above_unit_float_channels\":" << above << ",\"selected_source_pixels\":[";
        for (std::size_t i = 0; i < count; ++i)
            out << (i ? "," : "") << source_pixels[i];
        out << "],\"native_footprint_pixels\":[";
        for (std::size_t i = 0; i < count; ++i)
            out << (i ? "," : "") << source_footprints[i];
        out << "]}\n";
        out.flush();
        require(bool(out), "Cannot save native independent verification");
        out.close();
        fs::rename(root / "verification.json.pending", root / "verification.json");
    }
    std::cout << "native strict seams " << edges << " conflicts " << conflicts << " unknown " << unknown
              << " original pixels and exact maximal crop verified\n";
}
std::array<float, 15> blend_weights(const std::vector<std::string> &r, std::size_t count) {
    require(r.size() == 16, "Native blend weight schema changed");
    std::array<float, 15> weights{};
    long double sum = 0;
    std::size_t contributors = 0;
    for (std::size_t s = 0; s < 15; ++s) {
        const auto value = number(r[s + 1]);
        require(value >= 0 && value <= 1 && (s < count || value == 0), "Invalid native original-slot weight");
        weights[s] = float(value);
        require(double(weights[s]) == double(value),
                "Native weights were not serialized losslessly as their actual floats");
        sum += value;
        contributors += value > 0;
    }
    require(std::abs(sum - 1) <= 2e-6L && contributors >= 2,
            "Native blend is not a convex multi-source mixture");
    return weights;
}
void verify_blend(const fs::path &root, bool report) {
    const auto dir = root / "native-blend";
    const auto metrics = text(dir / "metrics.json");
    require(verification::json_root_flag(metrics, "completed") &&
                verification::json_root_flag(metrics, "edges_supported") &&
                verification::json_root_flag(metrics, "original_rgb_only") &&
                !verification::json_root_flag(metrics, "working_rgb_enlarged") &&
                !verification::json_root_flag(metrics, "native_quality_certified") &&
                !verification::json_root_flag(metrics, "final_panorama_certified"),
            "Native blend claimed unavailable capabilities");
    require(!report || !fs::exists(dir / "verification.json"), "Native blend verification already exists");
    const auto canvas = csv(root / "native/canvas.csv", 10);
    require(canvas.size() == 1, "Missing native blend canvas");
    const auto &v = canvas[0];
    Canvas c{index(v[0]),      index(v[1]),  index(v[4]),  coordinate(v[2]), coordinate(v[3]),
             index(v[5]) == 1, number(v[6]), number(v[7]), number(v[8]),     double(number(v[9]))};
    const auto area = panorama::checked_area(c.width, c.height);
    require(area <= 32'000'000 && c.threshold == .06, "Native blend extent/strict threshold changed");
    const auto config = csv(dir / "config.csv", 3), counts = csv(dir / "counts.csv", 8);
    require(config.size() == 1 && counts.size() == 1 && double(number(config[0][0])) == .003 &&
                double(number(config[0][1])) == .06 && double(number(config[0][2])) == .06,
            "Native blend default eligibility/edge budgets changed");
    const auto input = csv(root / "inputs.csv", 3), poses = csv(root / "native/poses.csv", 10),
               maps = csv(root / "native/maps.csv", 7), grids = csv(root / "native/grids.csv", 16);
    const auto count = input.size();
    require(count >= 5 && count <= 15 && poses.size() == count && maps.size() == count &&
                grids.size() == count && c.reference < count,
            "Native blend source identity arrays differ");
    std::vector<RgbImage> originals;
    std::size_t total = 0;
    for (std::size_t s = 0; s < count; ++s) {
        require(index(input[s][0]) == s && verification::file_sha256(input[s][1]) == input[s][2],
                "Native blend original source changed");
        originals.push_back(panorama::read_rgb8(input[s][1], 32'000'000));
        total += originals.back().width * originals.back().height;
        require(total <= 256'000'000, "Native blend original budget exceeded");
    }
    Sampler sampler(c, originals, poses, maps);
    const auto baseline = pfm(root / "native/native-linear.pfm", c.width, c.height),
               floating = pfm(dir / "native-linear.pfm", c.width, c.height);
    const auto source = panorama::read_rgb8(root / "native/source-id.png", 32'000'000),
               coverage = panorama::read_rgb8(root / "native/coverage-bits.png", 32'000'000),
               mask = panorama::read_rgb8(dir / "blend-mask.png", 32'000'000),
               rgb = panorama::read_rgb8(dir / "diagnostic-blended.png", 32'000'000);
    for (const auto *im : {&source, &coverage, &mask, &rgb})
        require(im->width == c.width && im->height == c.height, "Native blend raster shape changed");
    const auto surface = csv(root / "working/composition/surface.csv", 8);
    require(surface.size() == 1, "Missing working blend surface");
    const auto ww = index(surface[0][6]), wh = index(surface[0][7]), wa = panorama::checked_area(ww, wh);
    require(wa <= 8'000'000, "Working blend provenance budget exceeded");
    const auto work_source = panorama::read_rgb8(root / "working/composition/source-slots.png", 8'000'000);
    require(work_source.width == ww && work_source.height == wh, "Working source shape changed");
    std::vector<std::array<float, 15>> work_weights(wa);
    std::vector<std::uint8_t> work_present(wa), work_low(wa), work_band(wa);
    const auto kinds = csv(dir / "working-blend-kinds.csv", 3, 64'000'000);
    for (const auto &k : kinds) {
        const auto p = index(k[0]);
        require(p < wa && !work_present[p] && index(k[1]) <= 1 && index(k[2]) <= 1,
                "Invalid/duplicate working blend operator identity");
        work_present[p] = 1;
        work_low[p] = std::uint8_t(index(k[1]));
        work_band[p] = std::uint8_t(index(k[2]));
    }
    std::ifstream working_stream(root / "working/composition/blend-weights.csv");
    std::string line;
    require(bool(std::getline(working_stream, line)) && row(line).size() == 3,
            "Missing working blend weights");
    while (std::getline(working_stream, line)) {
        const auto r = row(line);
        require(r.size() == 3, "Working blend weight schema changed");
        const auto p = index(r[0]), s = index(r[1]);
        const auto weight = number(r[2]);
        require(p < wa && s < count && work_present[p] && !work_weights[p][s] && weight > 0 && weight <= 1,
                "Invalid/duplicate working original-slot weight");
        work_weights[p][s] = float(weight); // Nine significant digits reproduce an IEEE float exactly.
    }
    require(!working_stream.bad(), "Working blend weights read failed");
    std::vector<int> active(area, -1);
    std::vector<std::array<float, 15>> weights;
    std::ifstream stream(dir / "weights.csv");
    require(bool(std::getline(stream, line)) && row(line).size() == 16, "Missing native blend weights");
    std::size_t last = 0;
    long double maximum_error = 0;
    while (std::getline(stream, line)) {
        const auto r = row(line);
        const auto p = index(r.at(0));
        require(p < area && (weights.empty() || p > last) && weights.size() < 4'000'000,
                "Native blend weights are duplicate, unsorted or over budget");
        last = p;
        const auto w = blend_weights(r, count);
        const auto primary = source.pixels[3 * p];
        require(primary < count && w[primary] > 0, "Native blend lost immutable primary support");
        const auto x = (static_cast<long double>(c.x) + p % c.width + .5L) * index(grids[c.reference][3]) /
                           index(grids[c.reference][1]) -
                       .5L - coordinate(surface[0][4]),
                   y = (static_cast<long double>(c.y) + p / c.width + .5L) * index(grids[c.reference][4]) /
                           index(grids[c.reference][2]) -
                       .5L - coordinate(surface[0][5]);
        require(x >= 0 && y >= 0 && x < ww - 1 && y < wh - 1, "Native blend invented working border weights");
        const auto ix = std::size_t(x), iy = std::size_t(y);
        std::array<long double, 15> expected_weights{};
        bool touched = false;
        for (std::size_t dy = 0; dy < 2; ++dy)
            for (std::size_t dx = 0; dx < 2; ++dx) {
                const auto factor = (dx ? x - ix : 1 - (x - ix)) * (dy ? y - iy : 1 - (y - iy));
                if (!factor)
                    continue;
                const auto q = (iy + dy) * ww + ix + dx;
                const auto slot = work_source.pixels[3 * q];
                require(slot > 0 && slot <= count, "Native blend used unobserved working interpolation tap");
                if (!work_present[q])
                    expected_weights[slot - 1] += factor;
                else {
                    require(work_low[q] && !work_band[q],
                            "Native transfer misrepresented a detail/low-band blend");
                    touched = true;
                    for (std::size_t s = 0; s < count; ++s)
                        expected_weights[s] += factor * work_weights[q][s];
                }
            }
        require(touched, "Native mixture was not bound to a working blend");
        long double weight_sum = 0;
        for (auto value : expected_weights)
            weight_sum += value;
        for (std::size_t s = 0; s < count; ++s)
            require(std::abs(expected_weights[s] / weight_sum - w[s]) < 2e-7L,
                    "Native weights do not independently reproduce working-weight coordinate transfer");
        Colour gold{};
        for (std::size_t s = 0; s < count; ++s)
            if (w[s]) {
                const auto location = sampler.location(s, reference_point(c, p));
                require(bool(location), "Native blend selected an absent original contributor");
                const auto &im = originals[s];
                const auto xx = std::size_t((*location)[0]), yy = std::size_t((*location)[1]);
                for (std::size_t dy = 0; dy < 2; ++dy)
                    for (std::size_t dx = 0; dx < 2; ++dx) {
                        const auto factor = (dx ? (*location)[0] - xx : 1 - ((*location)[0] - xx)) *
                                            (dy ? (*location)[1] - yy : 1 - ((*location)[1] - yy));
                        if (!factor)
                            continue;
                        const auto q =
                            std::min(yy + dy, im.height - 1) * im.width + std::min(xx + dx, im.width - 1);
                        for (std::size_t ch = 0; ch < 3; ++ch)
                            require(im.pixels[3 * q + ch] > 8 && im.pixels[3 * q + ch] < 250,
                                    "Native mixture concealed a clipped original tap");
                    }
                const auto value = sampler.colour(s, *location);
                for (std::size_t ch = 0; ch < 3; ++ch) {
                    gold[ch] += w[s] * value[ch];
                    require(std::abs(double(float(value[ch])) - baseline[p][ch]) <= .06,
                            "Native contributor failed unchanged same-location colour eligibility");
                }
                for (auto q : {p % c.width ? p - 1 : area, p % c.width + 1 < c.width ? p + 1 : area,
                               p >= c.width ? p - c.width : area, p + c.width < area ? p + c.width : area}) {
                    if (q == area)
                        continue;
                    const auto next = sampler.location(s, reference_point(c, q));
                    require(bool(next), "Native detail test omitted a missing contributor neighbour");
                    const auto neighbour = sampler.colour(s, *next);
                    for (std::size_t ch = 0; ch < 3; ++ch)
                        require(std::abs(double(float(value[ch])) - float(neighbour[ch])) <= .003,
                                "Native texture guard was bypassed using smooth working RGB");
                }
            }
        for (std::size_t ch = 0; ch < 3; ++ch) {
            const auto error = std::abs(gold[ch] - floating[p][ch]);
            maximum_error = std::max(maximum_error, error);
            require(error < 2e-6L,
                    "Native mixture cannot be reconstructed from original RGB and recorded weights");
        }
        active[p] = int(weights.size());
        weights.push_back(w);
    }
    require(!stream.bad() && weights.size() == index(counts[0][0]),
            "Native mixture weights lost a contribution");
    int maximum_code = 0;
    for (std::size_t p = 0; p < area; ++p) {
        if (active[p] < 0)
            require(floating[p] == baseline[p], "Native blend modified an untracked pixel");
        for (std::size_t ch = 0; ch < 3; ++ch) {
            require(mask.pixels[3 * p + ch] == (active[p] >= 0 ? 255 : 0),
                    "Native blend mask hid/added a mixture");
            const auto value = std::clamp(static_cast<long double>(floating[p][ch]), 0.L, 1.L);
            const auto code =
                source.pixels[3 * p] == 255
                    ? 0LL
                    : std::llround(255 * (value <= .0031308L ? 12.92L * value
                                                             : 1.055L * std::pow(value, 1 / 2.4L) - .055L));
            maximum_code = std::max(maximum_code, std::abs(int(code) - rgb.pixels[3 * p + ch]));
        }
    }
    require(maximum_code <= 1, "Native blend display does not encode its actual unclipped float master");
    std::size_t edges = 0, fixed = 0, conflicts = 0, unknown = 0;
    double maximum_excess = 0, squared_before = 0, squared_after = 0;
    for (std::size_t q = 0; q < area; ++q)
        for (auto p : {q % c.width ? q - 1 : area, q >= c.width ? q - c.width : area}) {
            if (p == area)
                continue;
            const auto a = source.pixels[3 * p], b = source.pixels[3 * q];
            if (a == 255 || b == 255 || (a == b && active[p] < 0 && active[q] < 0))
                continue;
            std::array<std::array<float, 3>, 4> observations{};
            unsigned bits = 0;
            for (std::size_t k = 0; k < 4; ++k) {
                const auto s = k < 2 ? a : b;
                const auto pixel = k % 2 ? q : p;
                const auto at = sampler.location(s, reference_point(c, pixel));
                if (!at)
                    continue;
                bits |= 1U << k;
                const auto value = sampler.colour(s, *at);
                for (std::size_t ch = 0; ch < 3; ++ch)
                    observations[k][ch] = float(value[ch]);
                // Freeze selected baseline endpoint exactly as independently
                // checked by verify(), avoiding a second floating round-off.
                if (k == 0)
                    observations[k] = baseline[p];
                if (k == 3)
                    observations[k] = baseline[q];
            }
            const auto before = exact_excess(bits, observations),
                       after = output_excess(bits, observations, floating[p], floating[q]);
            ++edges;
            unknown += after < 0;
            conflicts += after > .06;
            maximum_excess = std::max(maximum_excess, after);
            if (a != b) {
                ++fixed;
                squared_before += before * before;
                squared_after += after * after;
            }
        }
    require(!unknown && !conflicts && edges == index(counts[0][1]) && fixed == index(counts[0][2]) &&
                !index(counts[0][3]) && !index(counts[0][4]) &&
                std::abs(maximum_excess - number(counts[0][5])) < 2e-6L &&
                std::abs(squared_before - number(counts[0][6])) < 1e-4L &&
                std::abs(squared_after - number(counts[0][7])) < 1e-4L,
            "Native blend strict ALL-affected-edge oracle/counts failed");
    const auto rect = opposite_axis_rectangle(coverage);
    const auto cropped = panorama::read_rgb8(dir / "diagnostic-blended-framed.png", 32'000'000);
    require(cropped.width == rect.w && cropped.height == rect.h,
            "Native blend presentation crop changed coverage");
    for (std::size_t y = 0; y < rect.h; ++y)
        for (std::size_t x = 0; x < rect.w; ++x)
            for (std::size_t ch = 0; ch < 3; ++ch)
                require(cropped.pixels[3 * (y * rect.w + x) + ch] ==
                            rgb.pixels[3 * ((rect.y + y) * c.width + rect.x + x) + ch],
                        "Native blend crop is not an exact presentation-only copy");
    if (report) {
        std::ofstream out(dir / "verification.json");
        out << std::setprecision(17)
            << "{\"own_cpp_independent_verifier\":true,\"working_weights_reproduced\":true,"
               "\"original_rgb_mixtures_reproduced\":true,\"native_detail_and_clipping_checked\":true,"
               "\"untracked_pixels_unchanged\":true,\"seam_threshold\":0.06,\"blended_pixels\":"
            << weights.size() << ",\"audited_edges\":" << edges << ",\"fixed_primary_edges\":" << fixed
            << ",\"conflicts\":" << conflicts << ",\"unknown\":" << unknown
            << ",\"maximum_excess\":" << maximum_excess
            << ",\"maximum_float_error\":" << double(maximum_error)
            << ",\"maximum_png_code_error\":" << maximum_code
            << ",\"fixed_primary_squared_excess_before\":" << squared_before
            << ",\"fixed_primary_squared_excess_after\":" << squared_after
            << ",\"framing_exact\":true,\"native_quality_certified\":false,\"final_panorama_certified\":"
               "false}\n";
        out.flush();
        require(bool(out), "Cannot save independent native blend verification");
    }
    std::cout << "native blend independent " << weights.size() << " pixels / " << edges << " edges / "
              << conflicts << " conflicts / max float " << double(maximum_error) << " / fixed squared excess "
              << squared_before << " -> " << squared_after << std::endl;
}
void self_test() {
    require(row("0,\"a,b\"\"c\",1") == std::vector<std::string>{"0", "a,b\"c", "1"},
            "Native CSV quoted-path control failed");
    const std::array<std::array<float, 3>, 4> values{
        {{.2F, .2F, .2F}, {.2F, .2F, .2F}, {.8F, .8F, .8F}, {.8F, .8F, .8F}}};
    require(exact_excess(15, values) > .5 && exact_excess(9, values) == -1,
            "Native strict contradiction/unknown controls failed");
    auto natural = values;
    natural[1] = natural[3];
    natural[2] = natural[0];
    require(exact_excess(15, natural) == 0, "Native natural-gradient control failed");
    require(output_excess(15, natural, {.1F, .1F, .1F}, {.9F, .9F, .9F}) > .06,
            "Native blend reference skipped actual RGB on equal-primary edges");
    std::vector<std::string> weights(16, "0");
    weights[1] = weights[2] = "0.5";
    require(blend_weights(weights, 5)[0] == .5F, "Native weight parser rejected exact valid provenance");
    const auto rejects_weights = [&](const auto &bad) {
        bool rejected = false;
        try {
            (void)blend_weights(bad, 5);
        } catch (const std::exception &) {
            rejected = true;
        }
        require(rejected, "Native independent weights parser accepted corrupt provenance");
    };
    auto bad = weights;
    bad[1] = "nan";
    rejects_weights(bad);
    bad = weights;
    bad[1] = "-0.5";
    rejects_weights(bad);
    bad = weights;
    bad[2] = "0.25";
    rejects_weights(bad);
    bad = weights;
    bad[2] = "0";
    bad[6] = "0.5";
    rejects_weights(bad);
    bad.pop_back();
    rejects_weights(bad);
    std::cout << "native independent CSV/exact-seam controls passed\n";
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--self-test")
            self_test();
        else if (argc == 3 && std::string_view(argv[1]) == "--check")
            verify(fs::canonical(argv[2]), false);
        else if (argc == 3 &&
                 (std::string_view(argv[1]) == "--blend" || std::string_view(argv[1]) == "--blend-check")) {
            const auto root = fs::canonical(argv[2]);
            verify(root, false);
            verify_blend(root, std::string_view(argv[1]) == "--blend");
        } else {
            require(argc == 2, "Usage: panorama_verify_native_series RUN_ROOT | --self-test");
            verify(fs::canonical(argv[1]));
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
