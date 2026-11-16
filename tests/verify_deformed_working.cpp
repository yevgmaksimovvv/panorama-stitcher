#include "json_root_flag.hpp"
#include "native_probe_io.hpp"
#include "pair_support.hpp"
#include "reference_kernel_bound.hpp"
#include "reference_regularity_bound.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <unordered_map>

// Independent original-equal working verifier. NO production projection,
// deformation, inverse, interpolation, gamma, mixture or seam operator is used.
namespace {
using namespace verification::native_io;
using panorama::RgbImage;
using P = std::array<long double, 2>;
using C = std::array<long double, 3>;
using H = std::array<long double, 9>;
std::string read_text(const fs::path &p) {
    require(fs::file_size(p) < 1'000'000, "Oversize verification metadata");
    std::ifstream in(p);
    require(bool(in), "Missing verification metadata");
    return {std::istreambuf_iterator<char>(in), {}};
}
H adjugate(H h) {
    return {h[4] * h[8] - h[5] * h[7], h[2] * h[7] - h[1] * h[8], h[1] * h[5] - h[2] * h[4],
            h[5] * h[6] - h[3] * h[8], h[0] * h[8] - h[2] * h[6], h[2] * h[3] - h[0] * h[5],
            h[3] * h[7] - h[4] * h[6], h[1] * h[6] - h[0] * h[7], h[0] * h[4] - h[1] * h[3]};
}
struct Field {
    long double radius = 0;
    std::vector<P> centres, coefficients;
    long double regular_inverse_norm = 0;
    long double analytic_bound(long double requested = 1) const {
        require(std::isfinite(radius) && radius > 0 && centres.size() == coefficients.size() &&
                    centres.size() <= 128,
                "Invalid independent compact field");
        const auto n = centres.size();
        std::vector<long double> weights(n);
        long double crude = 0;
        for (std::size_t i = 0; i < n; ++i) {
            require(std::isfinite(centres[i][0]) && std::isfinite(centres[i][1]) &&
                        std::isfinite(coefficients[i][0]) && std::isfinite(coefficients[i][1]),
                    "Nonfinite independent compact parameters");
            weights[i] = std::hypot(coefficients[i][0], coefficients[i][1]) * (2.109375L / radius);
            require(std::isfinite(weights[i]), "Unbounded independent compact derivative");
            crude += weights[i];
        }
        if (crude < 1)
            return crude;
        // Independent flood fill, not production DSU/cache. Outward support
        // boxes enclose disks; transitive overlaps must belong to one group.
        const auto inf = std::numeric_limits<long double>::infinity();
        const auto box = [&](std::size_t i) {
            return std::array<long double, 4>{
                std::nextafter(centres[i][0] - radius, -inf), std::nextafter(centres[i][0] + radius, inf),
                std::nextafter(centres[i][1] - radius, -inf), std::nextafter(centres[i][1] + radius, inf)};
        };
        std::vector<bool> visited(n);
        long double maximum = 0;
        for (std::size_t start = 0; start < n; ++start) {
            if (visited[start] || weights[start] == 0)
                continue;
            std::vector<std::size_t> queue{start};
            visited[start] = true;
            long double total = 0;
            for (std::size_t k = 0; k < queue.size(); ++k) {
                const auto i = queue[k];
                const auto a = box(i);
                total += weights[i];
                for (std::size_t j = 0; j < n; ++j) {
                    if (visited[j] || weights[j] == 0)
                        continue;
                    const auto b = box(j);
                    if (a[0] <= b[1] && b[0] <= a[1] && a[2] <= b[3] && b[2] <= a[3]) {
                        visited[j] = true;
                        queue.push_back(j);
                    }
                }
            }
            maximum = std::max(maximum, total);
        }
        if (maximum >= 1)
            maximum = std::min(
                maximum, verification::reference_kernel::cancellation_bound(radius, centres, coefficients));
        if (maximum >= 1)
            maximum = std::min(maximum, verification::reference_kernel::spatial_bound(
                                            radius, centres, coefficients, requested));
        return maximum;
    }
    std::array<long double, 6> evaluate(P p, P target) const {
        std::array<long double, 6> out{p[0] - target[0], p[1] - target[1], 1, 0, 0, 1};
        for (std::size_t i = 0; i < centres.size(); ++i) {
            const auto x = p[0] - centres[i][0], y = p[1] - centres[i][1], r = std::hypot(x, y) / radius;
            if (r >= 1)
                continue;
            const auto t = 1 - r, phi = std::pow(t, 4) * (1 + 4 * r),
                       dx = -20 * t * t * t * x / (radius * radius),
                       dy = -20 * t * t * t * y / (radius * radius);
            out[0] += coefficients[i][0] * phi;
            out[1] += coefficients[i][1] * phi;
            out[2] += coefficients[i][0] * dx;
            out[3] += coefficients[i][0] * dy;
            out[4] += coefficients[i][1] * dx;
            out[5] += coefficients[i][1] * dy;
        }
        return out;
    }
    P inverse(P target) const {
        auto p = target;
        for (unsigned k = 0; k < 64; ++k) {
            const auto r = evaluate(p, target);
            const auto norm = std::hypot(r[0], r[1]);
            const auto attainable=regular_inverse_norm>0
                ? std::max(1e-14L,64*std::numeric_limits<long double>::epsilon()*(1+std::hypot(target[0],target[1]))*regular_inverse_norm)
                : 1e-14L;
            if (regular_inverse_norm>0 ? norm*regular_inverse_norm<=attainable : norm<attainable)
                return p;
            const auto det = r[2] * r[5] - r[3] * r[4];
            require(det > 0, "Independent nonlinear inverse encountered a fold");
            const P delta{(r[5] * r[0] - r[3] * r[1]) / det, (-r[4] * r[0] + r[2] * r[1]) / det};
            bool moved = false;
            for (long double step = 1; step >= 1.L / 65536; step *= .5L) {
                const P next{p[0] - step * delta[0], p[1] - step * delta[1]};
                const auto q = evaluate(next, target);
                if (std::hypot(q[0], q[1]) < norm) {
                    p = next;
                    moved = true;
                    break;
                }
            }
            require(moved, "Independent Newton inverse exhausted its line search");
        }
        throw std::runtime_error("Independent Newton inverse did not converge");
    }
};
struct Oracle {
    std::vector<RgbImage> images;
    std::vector<H> inverse;
    std::vector<Field> fields;
    long long ox = 0, oy = 0;
    std::size_t width = 0, height = 0;
    bool cells = false;
    std::array<long double, 256> gamma;
    std::optional<C> sample(std::size_t source, long double x, long double y) const {
        const auto &im = images[source];
        const auto &h = inverse[source];
        const auto z = h[6] * x + h[7] * y + h[8];
        if (z == 0)
            return {};
        auto px = (h[0] * x + h[1] * y + h[2]) / z, py = (h[3] * x + h[4] * y + h[5]) / z;
        if (!fields[source].centres.empty()) {
            const P target{(px + .5L) / im.width, (py + .5L) / im.height};
            const auto p = fields[source].inverse(target);
            px += (p[0] - target[0]) * im.width;
            py += (p[1] - target[1]) * im.height;
        }
        if (!std::isfinite(px) || !std::isfinite(py))
            return {};
        if (cells ? (px < -.5L || py < -.5L || px >= im.width - .5L || py >= im.height - .5L)
                  : (px < 0 || py < 0 || px > im.width - 1 || py > im.height - 1))
            return {};
        px = std::clamp(px, 0.L, static_cast<long double>(im.width - 1));
        py = std::clamp(py, 0.L, static_cast<long double>(im.height - 1));
        const auto ix = std::size_t(px), iy = std::size_t(py);
        const auto u = px - ix, v = py - iy;
        C out{};
        for (std::size_t dy = 0; dy < 2; ++dy)
            for (std::size_t dx = 0; dx < 2; ++dx)
                for (std::size_t c = 0; c < 3; ++c)
                    out[c] += (dx ? u : 1 - u) * (dy ? v : 1 - v) *
                              gamma[im.pixels[3 * (std::min(iy + dy, im.height - 1) * im.width +
                                                   std::min(ix + dx, im.width - 1)) +
                                              c]];
        return out;
    }
    std::optional<C> pixel(std::size_t source, std::size_t p) const {
        return sample(source, static_cast<long double>(ox) + p % width,
                      static_cast<long double>(oy) + p / width);
    }
};
#include "verify_working_seams.hpp"
void verify(const fs::path &input, const fs::path &composition, const fs::path &output) {
    require(!fs::exists(output), "Original RGB verification output must be new");
    const auto meta = read_text(composition / "metrics.json");
    require(verification::json_root_flag(meta, "completed") &&
                verification::json_root_flag(meta, "original_colours_for_review"),
            "Verifier requires complete original-colour review, never unsupported calibrated maps");
    const auto inputs = csv(input / "inputs.csv", 3), poses = csv(input / "working/diagnostic-poses.csv", 10),
               surface = csv(composition / "surface.csv", 8);
    Oracle o;
    const auto n = inputs.size();
    require(n >= 5 && n <= 15 && poses.size() == n && surface.size() == 1 && surface[0][0] == "planar",
            "Invalid full original source chart");
    o.ox = std::stoll(surface[0][4]);
    o.oy = std::stoll(surface[0][5]);
    o.width = index(surface[0][6]);
    o.height = index(surface[0][7]);
    const auto area = o.width * o.height;
    require(area && area <= 8'000'000, "Original verification raster budget exceeded");
    o.cells = meta.find("\"source_pixel_support\":\"complete_pixels\"") != std::string::npos;
    for (std::size_t i = 0; i < 256; ++i) {
        const auto c = i / 255.L;
        o.gamma[i] = c <= .04045L ? c / 12.92L : std::pow((c + .055L) / 1.055L, 2.4L);
    }
    for (std::size_t i = 0; i < n; ++i) {
        require(index(inputs[i][0]) == i && index(poses[i][0]) == i &&
                    verification::file_sha256(inputs[i][1]) == inputs[i][2],
                "Original source identity changed");
        const fs::path path = inputs[i][1];
        o.images.push_back(path.extension() == ".ppm" ? verification::read_ppm(path)
                                                      : panorama::read_rgb8(path));
        const auto working = panorama::read_rgb8(input / "working" / ("F" + std::to_string(i) + ".png"));
        require(
            o.images[i].width == working.width && o.images[i].height == working.height &&
                o.images[i].pixels == working.pixels,
            "Verifier explicitly refuses a resized working image; this check is original-resolution only");
        H h;
        for (std::size_t k = 0; k < 9; ++k)
            h[k] = std::stold(poses[i][k + 1]);
        for (auto v : h)
            require(std::isfinite(v), "Nonfinite original verification pose");
        const auto inverse = adjugate(h);
        require(std::isfinite(h[0] * inverse[0] + h[1] * inverse[3] + h[2] * inverse[6]) &&
                    h[0] * inverse[0] + h[1] * inverse[3] + h[2] * inverse[6] != 0,
                "Singular original verification pose");
        o.inverse.push_back(inverse);
    }
    o.fields.resize(n);
    if (fs::exists(composition / "deformation-frames.csv")) {
        const auto slots = csv(composition / "deformation-frames.csv", 6),
                   coefficients = csv(composition / "deformation-coefficients.csv", 6);
        require(slots.size() == n, "Lost deformation source slots");
        for (const auto &r : coefficients)
            require(index(r[0]) < n && index(r[1]) < 128, "Unknown deformation coefficient source/control");
        for (std::size_t i = 0; i < n; ++i) {
            require(index(slots[i][0]) == i, "Reordered deformation source");
            auto &field = o.fields[i];
            field.radius = number(slots[i][2]);
            for (const auto &r : coefficients)
                if (index(r[0]) == i) {
                    require(index(r[1]) == field.centres.size(), "Reordered deformation controls");
                    field.centres.push_back({std::stold(r[2]), std::stold(r[3])});
                    field.coefficients.push_back({std::stold(r[4]), std::stold(r[5])});
                }
            require(field.centres.size() == index(slots[i][1]) && field.centres.size() <= 128,
                    "Lost deformation control");
            if (field.centres.empty())
                continue;
            require(field.radius >= 1e-4L && field.radius <= 2, "Invalid compact support radius");
            const auto bound = field.analytic_bound(number(slots[i][3]));
            require(bound<=number(slots[i][3])+1e-13L,"Independent field gradient bound exceeds its declaration");
            if(bound>=1) {
                const auto minimum=verification::reference_regularity::minimum_singular(field.radius,field.centres,field.coefficients);
                require(minimum>0,"Independent original-RGB verifier has no global regularity proof");
                field.regular_inverse_norm=1/minimum;
            }
        }
    }
    const auto source = panorama::read_rgb8(composition / "source-slots.png"),
               coverage = panorama::read_rgb8(composition / "coverage.png"),
               png = panorama::read_rgb8(composition / "refused-candidate.png");
    require(source.width == o.width && source.height == o.height && coverage.width == o.width &&
                coverage.height == o.height && png.width == o.width && png.height == o.height,
            "Original output raster extent changed");
    const auto master = pfm(composition / "refused-linear.pfm", o.width, o.height);
    std::vector<int> mix(area, -1);
    Table mixtures;
    if (fs::exists(composition / "convex-handoffs.csv"))
        mixtures = csv(composition / "convex-handoffs.csv", n + 4);
    for (std::size_t i = 0; i < mixtures.size(); ++i) {
        const auto p = index(mixtures[i][0]);
        require(p < area && mix[p] < 0, "Invalid duplicate mixture pixel");
        mix[p] = int(i);
    }
    long double max_error = 0;
    unsigned max_code = 0;
    std::size_t checked = 0, covered = 0, single = 0;
    for (std::size_t p = 0; p < area; ++p) {
        std::vector<std::optional<C>> colours;
        unsigned bits = 0;
        for (std::size_t s = 0; s < n; ++s) {
            colours.push_back(o.pixel(s, p));
            if (colours.back())
                bits |= 1U << s;
        }
        const auto code = source.pixels[3 * p];
        require(bool(bits) == bool(code) && coverage.pixels[3 * p] == (bits ? 255 : 0),
                "Independent full original union disagrees with output coverage");
        if (!bits) {
            require(master[p] == std::array<float, 3>{}, "No-data pixel invented RGB");
            continue;
        }
        require(code <= n && colours[code - 1], "Primary source has no original observation");
        ++covered;
        C expected = *colours[code - 1];
        if (mix[p] >= 0) {
            expected = {};
            long double sum = 0;
            unsigned active = 0;
            const auto &r = mixtures[std::size_t(mix[p])];
            for (std::size_t s = 0; s < n; ++s) {
                const auto w = number(r[1 + s]);
                require(w >= 0 && w <= 1, "Invalid convex source weight");
                sum += w;
                if (w) {
                    require(bool(colours[s]), "Convex handoff borrowed unavailable original RGB");
                    ++active;
                    for (std::size_t c = 0; c < 3; ++c)
                        expected[c] += w * (*colours[s])[c];
                }
            }
            require(active == 2 && std::abs(sum - 1) < 1e-6L && number(r[code]) > 0,
                    "Invalid observed convex mixture provenance");
            for (std::size_t c = 0; c < 3; ++c)
                require(float(number(r[n + 1 + c])) == master[p][c],
                        "Mixture receipt differs from float master");
        } else
            single += (bits & (bits - 1)) == 0;
        for (std::size_t c = 0; c < 3; ++c) {
            max_error = std::max(max_error, std::abs(expected[c] - master[p][c]));
            require(std::abs(expected[c] - master[p][c]) <= 2e-6L,
                    "Original-gamma/adjugate/Newton/mixture RGB oracle disagrees with float master");
            const auto linear = std::clamp(expected[c], 0.L, 1.L),
                       encoded = linear <= .0031308L ? 12.92L * linear
                                                     : 1.055L * std::pow(linear, 1 / 2.4L) - .055L;
            const auto truth = unsigned(std::llround(encoded * 255));
            max_code = std::max(max_code, unsigned(std::abs(int(truth) - png.pixels[3 * p + c])));
            ++checked;
        }
    }
    require(max_code <= 1 && covered > 0 && checked > 0,
            "Original RGB display encoding/reference coverage failed");
    const auto seams = audit_original_seams(o, composition, source, master, mix, mixtures,
                                            verification::json_root_flag(meta, "seam_supported"));
    fs::create_directories(output);
    std::ofstream report(output / "verification.json");
    report << std::setprecision(17) << "{\"original_resolution\":true,\"original_frames\":" << n
           << ",\"covered_pixels\":" << covered << ",\"original_rgb_channels_checked\":" << checked
           << ",\"unique_pixels_checked\":" << single << ",\"mixture_pixels_checked\":" << mixtures.size()
           << ",\"maximum_float_error\":" << double(max_error) << ",\"maximum_rgb8_error\":" << max_code
           << ",\"all_seams_independently_audited\":" << (seams.completed ? "true" : "false")
           << ",\"joined_edges_checked\":" << seams.edges
           << ",\"conflicting_joined_edges\":" << seams.conflicts
           << ",\"unknown_joined_edges\":" << seams.unknown
           << ",\"maximum_joined_edge_excess\":" << seams.maximum_excess
           << ",\"estimated_coverage_gaps_independently_verified\":" << seams.gaps
           << ",\"native_geometry_certified\":false,\"native_"
              "colour_certified\":false,\"final_panorama_certified\":false}\n";
    finish(report);
    std::cout << "independent original RGB channels " << checked << " max float " << double(max_error)
              << " RGB8 " << max_code << '\n';
}
void verifier_controls() {
    Field separated;
    separated.radius = .1L;
    separated.centres = {P{.2L, .5L}, P{.8L, .5L}};
    separated.coefficients = {P{.03L, 0}, P{.03L, 0}};
    const auto exact = .03L * 2.109375L / .1L;
    require(2 * exact > 1 && std::abs(separated.analytic_bound() - exact) < 1e-15L,
            "Independent graph did not separate disjoint derivative supports");
    separated.centres[1] = separated.centres[0];
    require(separated.analytic_bound() > 1, "Independent graph accepted overlapping unsafe controls");
    separated.centres = {P{0, .5L}, P{.15L, .5L}, P{.3L, .5L}};
    separated.coefficients.assign(3, P{.02L, 0});
    require(separated.analytic_bound() < 1, "Independent cell proof lost a safe transitive overlap");
    separated.radius = .1L;
    separated.centres = {P{.4L, .5L}, P{.4001L, .5L}};
    separated.coefficients = {P{.1L, 0}, P{-.1L, 0}};
    require(separated.analytic_bound() < .021L, "Independent Hessian bound lost nearby signed cancellation");
    separated.coefficients[1][0] = .1L;
    require(separated.analytic_bound() > 1, "Independent signed bound accepted a same-sign fold");
    Field f;
    f.radius = .3L;
    f.centres = {P{.25L, .25L}, P{.75L, .75L}};
    f.coefficients = {P{.003L, -.002L}, P{-.002L, .001L}};
    for (unsigned y = 0; y <= 40; ++y)
        for (unsigned x = 0; x <= 40; ++x) {
            const P p{static_cast<long double>(x) / 40, static_cast<long double>(y) / 40};
            auto target = p;
            for (std::size_t i = 0; i < 2; ++i) {
                const auto radius = std::hypot(p[0] - f.centres[i][0], p[1] - f.centres[i][1]) / .3L;
                const auto value = radius >= 1 ? 0 : std::pow(1 - radius, 4) * (1 + 4 * radius);
                target[0] += f.coefficients[i][0] * value;
                target[1] += f.coefficients[i][1] * value;
            }
            const auto inverse = f.inverse(target);
            require(std::hypot(inverse[0] - p[0], inverse[1] - p[1]) < 2e-13L,
                    "Independent Newton reference failed a known polynomial deformation");
        }
    Oracle o;
    o.width = 2;
    o.height = 2;
    o.images.assign(3, RgbImage{16, 16, std::vector<std::uint8_t>(16 * 16 * 3)});
    o.fields.resize(3);
    o.inverse = {H{1, 0, 15.1L, 0, 1, 8, 0, 0, 1}, H{1, 0, -1.1L, 0, 1, 8, 0, 0, 1},
                 H{1, 0, 0, 0, 1, 8, 0, 0, 1}};
    require(independent_gap_interval(o, 0, 0, 1, .45L, .55L, 1) &&
                independent_gap_interval(o, 1, 0, 1, .45L, .55L, 0),
            "Independent analytic no-data enclosure missed an exact affine gap");
    require(!independent_gap_interval(o, 2, 0, 1, .45L, .55L, 0) &&
                !independent_gap_interval(o, 0, 0, 1, .2L, .3L, 1),
            "Independent no-data enclosure certified an observing camera");
    const auto root = fs::temp_directory_path() /
                      ("panorama-original-verifier-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    require(fs::create_directory(root), "Cannot create isolated verifier controls");
    struct Cleanup {
        fs::path path;
        ~Cleanup() {
            std::error_code ignored;
            fs::remove_all(path, ignored);
        }
    } cleanup{root};
    Oracle stream;
    stream.width = 2;
    stream.height = 1;
    stream.cells = true;
    stream.images.assign(5, RgbImage{16, 16, std::vector<std::uint8_t>(16 * 16 * 3)});
    stream.fields.resize(5);
    stream.inverse.assign(5, H{1, 0, 0, 0, 1, 8, 0, 0, 1});
    stream.gamma.fill(0);
    RgbImage owners{2, 1, {1, 1, 1, 2, 2, 2}};
    std::vector<std::array<float, 3>> master{{0, 0, 0}, {.2f, .2f, .2f}};
    const std::vector<int> no_mix(2, -1);
    const Table no_rows;
    const std::string header = "first,second,source,first_observed,second_observed,pr,pg,pb,qr,qg,qb\n";
    const auto save = [&](const fs::path &p, const std::string &s) {
        std::ofstream out(p);
        out << s;
        finish(out);
    };
    const auto rejected = [&](auto action) {
        bool refused = false;
        try {
            action();
        } catch (const std::exception &) {
            refused = true;
        }
        require(refused, "Corrupted source/coverage seam evidence was accepted");
    };
    const auto ledger = root / "raw-seam-observations.csv";
    save(ledger, header + "0,1,0,1,1,0,0,0,0,0,0\n0,1,1,1,1,0,0,0,0,0,0\n");
    const auto bad = audit_original_seams(stream, root, owners, master, no_mix, no_rows, false);
    require(bad.completed && bad.conflicts == 1 && bad.unknown == 0,
            "Independent strict seam audit missed an injected RGB jump");
    rejected([&] { (void)audit_original_seams(stream, root, owners, master, no_mix, no_rows, true); });
    save(ledger, header + "0,1,0,1,1,0,0,0,.2,.2,.2\n0,1,1,1,1,0,0,0,0,0,0\n");
    rejected([&] { (void)audit_original_seams(stream, root, owners, master, no_mix, no_rows, false); });
    save(ledger, header + "0,1,0,1,1,0,0,0,0,0,0\n");
    rejected([&] { (void)audit_original_seams(stream, root, owners, master, no_mix, no_rows, false); });
    save(ledger, header);
    master[1] = {};
    stream.inverse = {H{1, 0, 15.1L, 0, 1, 8, 0, 0, 1}, H{1, 0, -1.1L, 0, 1, 8, 0, 0, 1},
                      H{1, 0, 32, 0, 1, 8, 0, 0, 1}, H{1, 0, 32, 0, 1, 8, 0, 0, 1},
                      H{1, 0, 32, 0, 1, 8, 0, 0, 1}};
    const auto gap_rows = [&](bool inconsistent, bool missing) {
        std::string out = "first,second,begin,end,intervals,source,min_u,max_u,min_v,max_v,outside_side\n";
        for (unsigned s = 0; s < (missing ? 4U : 5U); ++s)
            out += "0,1," + std::string(inconsistent && s == 1 ? "0.1,0.2" : "0.45,0.55") + ",3," +
                   std::to_string(s) + ",0,0,0,0," + (s == 1 ? "0" : "1") + "\n";
        return out;
    };
    save(root / "coverage-gap-proofs.csv", gap_rows(false, false));
    const auto valid = audit_original_seams(stream, root, owners, master, no_mix, no_rows, true);
    require(valid.completed && valid.gaps == 1 && valid.edges == 0,
            "Independent all-camera interval guard rejected an exact no-data edge");
    save(root / "coverage-gap-proofs.csv", gap_rows(true, false));
    rejected([&] { (void)audit_original_seams(stream, root, owners, master, no_mix, no_rows, true); });
    save(root / "coverage-gap-proofs.csv", gap_rows(false, true));
    rejected([&] { (void)audit_original_seams(stream, root, owners, master, no_mix, no_rows, true); });
    save(root / "coverage-gap-proofs.csv", gap_rows(false, false));
    stream.inverse[2] = {1, 0, 0, 0, 1, 8, 0, 0, 1};
    rejected([&] { (void)audit_original_seams(stream, root, owners, master, no_mix, no_rows, true); });
    std::cout << "independent original inverse/coverage/seam receipt corruption controls passed\n";
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc == 5 && std::string_view(argv[1]) == "--field-shape") {
            const fs::path input(argv[2]),output(argv[4]);
            require(!fs::exists(output),"Field-shape diagnostic already exists");
            Field field;field.radius=number(argv[3]);
            require(field.radius>=1e-4L && field.radius<=2,"Invalid field-shape radius");
            const auto rows=csv(input,5);
            require(!rows.empty() && rows.size()<=128,"Field-shape control budget exceeded");
            for(const auto &r:rows) {
                require(index(r[0])==field.centres.size(),"Field-shape control order changed");
                field.centres.push_back({number(r[1]),number(r[2])});
                field.coefficients.push_back({number(r[3]),number(r[4])});
            }
            long double left=field.centres[0][0]-field.radius,right=field.centres[0][0]+field.radius,
                        top=field.centres[0][1]-field.radius,bottom=field.centres[0][1]+field.radius;
            for(auto p:field.centres) {left=std::min(left,p[0]-field.radius);right=std::max(right,p[0]+field.radius);
                top=std::min(top,p[1]-field.radius);bottom=std::max(bottom,p[1]+field.radius);}
            long double maximum=0,minimum_det=1,minimum_singular=1;
            P max_at{},min_at{};
            for(unsigned y=0;y<=128;++y)for(unsigned x=0;x<=192;++x) {
                const P p{left+(right-left)*x/192,top+(bottom-top)*y/128};
                const auto value=field.evaluate(p,p);
                const auto a=value[2],b=value[3],c=value[4],d=value[5];
                const auto norm=(std::hypot(a+d-2,c-b)+std::hypot(a-d,c+b))/2;
                const auto determinant=a*d-b*c;
                const auto small=std::abs(std::hypot(a+d,c-b)-std::hypot(a-d,c+b))/2;
                if(norm>maximum){maximum=norm;max_at=p;}
                if(determinant<minimum_det){minimum_det=determinant;min_at=p;}
                minimum_singular=std::min(minimum_singular,small);
            }
            const auto proof=field.analytic_bound();
            std::ofstream json(output);
            json<<std::setprecision(17)<<"{\"own_cpp_field_shape_diagnostic\":true,\"samples\":24897,\"controls\":"<<rows.size()
                <<",\"radius\":"<<double(field.radius)<<",\"sampled_maximum_displacement_derivative\":"<<double(maximum)
                <<",\"sampled_maximum_at_u\":"<<double(max_at[0])<<",\"sampled_maximum_at_v\":"<<double(max_at[1])
                <<",\"sampled_minimum_map_determinant\":"<<double(minimum_det)<<",\"sampled_minimum_at_u\":"<<double(min_at[0])
                <<",\"sampled_minimum_at_v\":"<<double(min_at[1])<<",\"sampled_minimum_map_singular_value\":"<<double(minimum_singular)
                <<",\"independent_global_derivative_bound\":"<<double(proof)
                <<",\"sampling_is_certificate\":false,\"used_for_step_selection\":false,\"image_accuracy_certified\":false}\n";
            finish(json);
            std::cout<<"field shape sampled Jd "<<double(maximum)<<" min det "<<double(minimum_det)<<" independent derivative bound "<<double(proof)<<'\n';
            return 0;
        }
        if (argc == 6 && std::string_view(argv[1]) == "--field-proof") {
            const fs::path input(argv[2]), output(argv[5]);
            require(!fs::exists(output), "Independent field-proof output already exists");
            Field field;
            field.radius = number(argv[3]);
            const auto declared = number(argv[4]);
            require(field.radius >= 1e-4L && field.radius <= 2 && declared > 0 && declared < 1,
                    "Invalid independent field-proof parameters");
            const auto rows = csv(input, 5);
            require(!rows.empty() && rows.size() <= 128, "Independent field-proof work budget exceeded");
            for (const auto &r : rows) {
                require(index(r[0]) == field.centres.size(), "Unscaled field-proof controls were reordered");
                field.centres.push_back({number(r[1]), number(r[2])});
                field.coefficients.push_back({number(r[3]), number(r[4])});
            }
            const auto proved = field.analytic_bound(declared);
            require(proved < 1 && proved <= declared + 1e-13L,
                    "Independent cell/Hessian proof refused the declared derivative bound");
            std::ofstream json(output);
            json << std::setprecision(17)
                 << "{\"own_cpp_independent_field_proof\":true,\"controls\":" << rows.size()
                 << ",\"radius\":" << double(field.radius) << ",\"declared_bound\":" << double(declared)
                 << ",\"independently_proved_bound\":" << double(proved) << ",\"parameter_sha256\":\""
                 << verification::file_sha256(input)
                 << "\",\"unsampled_cells_bounded_by_hessian\":true,"
                    "\"image_accuracy_certified\":false,\"final_panorama_certified\":false}\n";
            finish(json);
            std::cout << "independent field/Hessian bound " << double(proved) << " <= " << double(declared)
                      << '\n';
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
            verifier_controls();
            return 0;
        }
        require(argc == 4, "Usage: panorama_verify_deformed_working FROZEN_RUN COMPOSITION NEW_OUTPUT");
        verify(argv[1], argv[2], argv[3]);
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
