#include "json_root_flag.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/radiometry.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
namespace {
namespace fs = std::filesystem;
using Matrix = std::array<long double, 9>;
using Point = std::array<long double, 2>;
using Colour = std::array<float, 3>;
using Table = std::vector<std::vector<std::string>>;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
long double number(const std::string &s) {
    std::size_t used = 0;
    const auto v = std::stold(s, &used);
    require(used == s.size() && std::isfinite(v), "Malformed diagnosis number");
    return v;
}
Table csv(const fs::path &path, std::size_t count) {
    std::ifstream in(path);
    require(bool(in), "Missing frozen CSV");
    std::string line;
    std::getline(in, line);
    Table out;
    while (std::getline(in, line)) {
        std::istringstream row(line);
        std::string s;
        std::vector<std::string> cells;
        while (std::getline(row, s, ','))
            cells.push_back(s);
        require(cells.size() == count, "Frozen CSV schema differs");
        out.push_back(std::move(cells));
    }
    return out;
}
Matrix inverse(const Matrix &h) {
    return {h[4] * h[8] - h[5] * h[7], h[2] * h[7] - h[1] * h[8], h[1] * h[5] - h[2] * h[4],
            h[5] * h[6] - h[3] * h[8], h[0] * h[8] - h[2] * h[6], h[2] * h[3] - h[0] * h[5],
            h[3] * h[7] - h[4] * h[6], h[1] * h[6] - h[0] * h[7], h[0] * h[4] - h[1] * h[3]};
}
Matrix multiply(const Matrix &a, const Matrix &b) {
    Matrix h{};
    long double scale = 0;
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j) {
            for (std::size_t k = 0; k < 3; ++k)
                h[3 * i + j] += a[3 * i + k] * b[3 * k + j];
            scale = std::max(scale, std::abs(h[3 * i + j]));
        }
    require(scale > 0, "Singular diagnostic matrix");
    for (auto &v : h)
        v /= scale;
    return h;
}
std::optional<Point> project(const Matrix &h, Point p) {
    const auto z = h[6] * p[0] + h[7] * p[1] + h[8];
    if (std::abs(z) < 1e-18L)
        return {};
    Point q{(h[0] * p[0] + h[1] * p[1] + h[2]) / z, (h[3] * p[0] + h[4] * p[1] + h[5]) / z};
    if (!std::isfinite(q[0]) || !std::isfinite(q[1]))
        return {};
    return q;
}
double distance(Point a, Point b) { return double(std::hypot(a[0] - b[0], a[1] - b[1])); }
struct Image {
    std::size_t w = 0, h = 0;
    std::vector<Colour> linear, code;
};
Image decode(const panorama::RgbImage &rgb) {
    Image out{rgb.width, rgb.height, {}, {}};
    out.linear.resize(rgb.width * rgb.height);
    out.code.resize(out.linear.size());
    std::array<float, 256> lut{};
    for (std::size_t k = 0; k < 256; ++k) {
        const long double x = k / 255.L;
        lut[k] = float(x <= .04045L ? x / 12.92L : std::pow((x + .055L) / 1.055L, 2.4L));
    }
    for (std::size_t i = 0; i < out.linear.size(); ++i)
        for (std::size_t c = 0; c < 3; ++c) {
            const auto k = rgb.pixels[3 * i + c];
            out.linear[i][c] = lut[k];
            out.code[i][c] = float(k / 255.);
        }
    return out;
}
bool inside(Point p, const Image &image) {
    return p[0] >= 0 && p[1] >= 0 && p[0] <= image.w - 1 && p[1] <= image.h - 1;
}
Colour sample(const std::vector<Colour> &pixels, const Image &image, Point point) {
    const auto x = std::size_t(point[0]), y = std::size_t(point[1]);
    const auto xx = std::min(x + 1, image.w - 1), yy = std::min(y + 1, image.h - 1);
    const double u = double(point[0] - x), v = double(point[1] - y);
    Colour out;
    for (std::size_t c = 0; c < 3; ++c)
        out[c] = float(
            std::lerp(std::lerp(double(pixels[y * image.w + x][c]), double(pixels[y * image.w + xx][c]), u),
                      std::lerp(double(pixels[yy * image.w + x][c]), double(pixels[yy * image.w + xx][c]), u), v));
    return out;
}
struct Mean {
    std::uint8_t mask = 0, code_mask = 0;
    std::array<float, 3> a{-1, -1, -1}, b{-1, -1, -1}, encoded_a{-1, -1, -1}, encoded_b{-1, -1, -1};
};
Mean measure(const Image &a, const Image &b, const Matrix &h, Point target) {
    Mean out;
    const auto x = std::size_t(target[0]), y = std::size_t(target[1]);
    if (x < 3 || y < 3 || x + 3 >= b.w || y + 3 >= b.h || (x - 3) / 32 != x / 32 || (x + 3) / 32 != x / 32 ||
        (y - 3) / 32 != y / 32 || (y + 3) / 32 != y / 32)
        return out;
    std::array<double, 3> sa{}, sb{}, ea{}, eb{};
    std::array<bool, 3> valid{true, true, true};
    std::array<bool, 3> code_valid{true, true, true};
    constexpr float code_low = float(1. / 255.), code_high = float(254. / 255.);
    for (int dy = -3; dy <= 3; ++dy)
        for (int dx = -3; dx <= 3; ++dx) {
            const Point t{target[0] + dx, target[1] + dy};
            const auto p = project(h, t);
            if (!p || !inside(*p, a))
                return out;
            const auto value = sample(a.linear, a, *p);
            const auto code = sample(a.code, a, *p);
            const auto i = std::size_t(t[1]) * b.w + std::size_t(t[0]);
            for (std::size_t c = 0; c < 3; ++c) {
                valid[c] =
                    valid[c] && value[c] >= .01 && value[c] <= .99 && b.linear[i][c] >= .01 && b.linear[i][c] <= .99;
                code_valid[c] = code_valid[c] && code[c] >= code_low && code[c] <= code_high &&
                                b.code[i][c] >= code_low && b.code[i][c] <= code_high;
                sa[c] += value[c];
                sb[c] += b.linear[i][c];
                ea[c] += code[c];
                eb[c] += b.code[i][c];
            }
        }
    for (std::size_t c = 0; c < 3; ++c) {
        if (valid[c])
            out.mask |= std::uint8_t(1U << c);
        if (code_valid[c])
            out.code_mask |= std::uint8_t(1U << c);
        out.a[c] = float(sa[c] / 49);
        out.b[c] = float(sb[c] / 49);
        out.encoded_a[c] = float(ea[c] / 49);
        out.encoded_b[c] = float(eb[c] / 49);
    }
    require(out.mask != 7 || out.code_mask == 7, "Native-code range policy lost an old RGB-joint observation");
    return out;
}
double percentile(std::vector<double> values, double p) {
    if (values.empty())
        return -1;
    std::sort(values.begin(), values.end());
    return values[std::size_t(p * (values.size() - 1))];
}
double correlation(const std::vector<double> &a, const std::vector<double> &b) {
    if (a.size() < 2)
        return -2;
    long double ax = 0, bx = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        ax += a[i];
        bx += b[i];
    }
    ax /= a.size();
    bx /= a.size();
    long double xx = 0, yy = 0, xy = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const auto x = a[i] - ax, y = b[i] - bx;
        xx += x * x;
        yy += y * y;
        xy += x * y;
    }
    return xx > 0 && yy > 0 ? double(xy / std::sqrt(xx * yy)) : -2;
}
std::vector<double> ranks(const std::vector<double> &v) {
    std::vector<std::size_t> ids(v.size());
    std::iota(ids.begin(), ids.end(), 0);
    std::sort(ids.begin(), ids.end(), [&](auto a, auto b) { return v[a] < v[b]; });
    std::vector<double> r(v.size());
    for (std::size_t first = 0; first < ids.size();) {
        auto last = first + 1;
        while (last < ids.size() && v[ids[first]] == v[ids[last]])
            ++last;
        for (auto i = first; i < last; ++i)
            r[ids[i]] = .5 * (first + last - 1);
        first = last;
    }
    return r;
}
using Manifest = std::vector<std::pair<std::string, std::string>>;
struct CodeFit {
    bool available = false;
    double gain = 1, bias = 0;
    std::size_t training = 0, validation = 0;
};
bool code_site(const Mean &m, std::size_t channel, std::size_t cohort) {
    return cohort == 0   ? m.mask == 7
           : cohort == 1 ? bool(m.mask & (1U << channel))
                         : bool(m.code_mask & (1U << channel));
}
CodeFit fit_code(const std::vector<Mean> &means, const std::vector<std::pair<Point, bool>> &sites, std::size_t channel,
                 std::size_t cohort) {
    CodeFit out;
    std::vector<double> a, b;
    for (std::size_t i = 0; i < means.size(); ++i)
        if (code_site(means[i], channel, cohort)) {
            if (sites[i].second)
                ++out.validation;
            else {
                a.push_back(means[i].encoded_a[channel]);
                b.push_back(means[i].encoded_b[channel]);
            }
        }
    out.training = a.size();
    if (a.size() < 128 || out.validation < 32)
        return out;
    const bool forward = percentile(a, .9) - percentile(a, .1) >= percentile(b, .9) - percentile(b, .1);
    const auto &x = forward ? a : b;
    const auto &y = forward ? b : a;
    std::vector<double> weights(a.size(), 1);
    double slope = 1, intercept = 0;
    for (int iteration = 0; iteration < 8; ++iteration) {
        long double sum = 0, mx = 0, my = 0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            sum += weights[i];
            mx += weights[i] * x[i];
            my += weights[i] * y[i];
        }
        mx /= sum;
        my /= sum;
        long double xx = 0, xy = 0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            xx += weights[i] * (x[i] - mx) * (x[i] - mx);
            xy += weights[i] * (x[i] - mx) * (y[i] - my);
        }
        if (xx < 1e-10)
            return out;
        slope = double(xy / xx);
        intercept = double(my - slope * mx);
        std::vector<double> errors;
        for (std::size_t i = 0; i < x.size(); ++i)
            errors.push_back(std::abs(slope * x[i] + intercept - y[i]));
        const double delta = std::max(3 / (255 * std::sqrt(12.)), 2.5 * percentile(errors, .5) / .6744897501960817);
        for (std::size_t i = 0; i < x.size(); ++i)
            weights[i] = errors[i] > delta ? delta / errors[i] : 1;
    }
    if (!std::isfinite(slope) || !std::isfinite(intercept) || slope <= 0)
        return out;
    out.gain = forward ? slope : 1 / slope;
    out.bias = forward ? intercept : -intercept / slope;
    out.available = out.gain >= 1. / 64 && out.gain <= 64 && std::abs(out.bias) <= 16;
    return out;
}
double code_prediction(const Image &image, const Matrix &h, Point target, std::size_t channel, const CodeFit &fit) {
    long double sum = 0;
    for (int dy = -3; dy <= 3; ++dy)
        for (int dx = -3; dx <= 3; ++dx) {
            const auto p = project(h, {target[0] + dx, target[1] + dy});
            require(p && inside(*p, image), "Code prediction left a measured patch");
            const auto x = std::size_t((*p)[0]), y = std::size_t((*p)[1]);
            const auto u = (*p)[0] - x, v = (*p)[1] - y;
            for (std::size_t yy = 0; yy < 2; ++yy)
                for (std::size_t xx = 0; xx < 2; ++xx) {
                    const auto &pixel =
                        image.code[std::min(y + yy, image.h - 1) * image.w + std::min(x + xx, image.w - 1)];
                    const long double value = fit.gain * pixel[channel] + fit.bias;
                    const auto linear = value <= .04045L ? value / 12.92L : std::pow((value + .055L) / 1.055L, 2.4L);
                    sum += (xx ? u : 1 - u) * (yy ? v : 1 - v) * linear;
                }
        }
    return double(sum / 49);
}
Manifest snapshot(const fs::path &root) {
    Manifest out;
    for (const auto &file : fs::recursive_directory_iterator(root)) {
        require(!file.is_symlink(), "Frozen evidence contains a symlink");
        if (file.is_regular_file())
            out.emplace_back(fs::relative(file.path(), root).generic_string(), verification::file_sha256(file.path()));
    }
    std::sort(out.begin(), out.end());
    return out;
}
std::string digest(const Manifest &items) {
    std::string text;
    for (const auto &[name, hash] : items) {
        text += name;
        text.push_back('\0');
        text += hash;
        text.push_back('\n');
    }
    return verification::sha256({reinterpret_cast<const std::uint8_t *>(text.data()), text.size()});
}
bool within(const fs::path &parent, const fs::path &child) {
    auto a = parent.begin(), b = child.begin();
    while (a != parent.end() && b != child.end() && *a == *b) {
        ++a;
        ++b;
    }
    return a == parent.end();
}
struct Run {
    fs::path root;
    Table edges, attempts, channels, observations;
    std::vector<Matrix> maps;
    std::vector<std::vector<std::pair<Point, bool>>> sites;
};
Run load(const fs::path &root) {
    Run r;
    r.root = root;
    r.edges = csv(root / "photometry/edges.csv", 11);
    r.channels = csv(root / "photometry/channels.csv", 16);
    r.attempts = csv(root / "photometry/attempts.csv", 6);
    r.observations = csv(root / "photometry/observations.csv", 16);
    r.maps.resize(r.edges.size());
    r.sites.resize(r.edges.size());
    const auto rows = csv(root / "photometry/sampling-models.csv", 10);
    require(rows.size() == r.edges.size(), "Missing frozen sampling model");
    for (const auto &row : rows) {
        const auto e = std::size_t(number(row[0]));
        require(e < r.maps.size(), "Invalid model edge");
        for (std::size_t k = 0; k < 9; ++k)
            r.maps[e][k] = number(row[k + 1]);
    }
    for (const auto &row : r.attempts) {
        const auto e = std::size_t(number(row[0]));
        require(e < r.sites.size(), "Invalid sampling edge");
        r.sites[e].push_back({Point{number(row[2]), number(row[3])}, number(row[4]) != 0});
    }
    return r;
}
void compare_clipping(const fs::path &original, const fs::path &updated, const fs::path &legacy,
                      const fs::path &output) {
    const auto root = fs::weakly_canonical(
        output / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())));
    for (const auto &input : {original, updated, legacy})
        require(!within(fs::weakly_canonical(input), root), "Policy output cannot modify its input");
    const auto frozen = snapshot(original), changed_snapshot = snapshot(updated), legacy_snapshot = snapshot(legacy);
    const auto old = load(original / "result");
    const auto changed_edges = csv(updated / "photometry/edges.csv", 11);
    const auto legacy_edges = csv(legacy / "photometry/edges.csv", 11);
    require(old.edges == legacy_edges && old.edges.size() == changed_edges.size(),
            "Explicit legacy policy did not reproduce the frozen edge decisions");
    require(old.channels == csv(legacy / "photometry/channels.csv", 16),
            "Explicit legacy policy did not reproduce the frozen channel fits");
    std::ifstream metrics(updated / "photometry/metrics.json");
    require(bool(metrics), "Missing current photometric decision");
    const std::string decision{std::istreambuf_iterator<char>(metrics), {}};
    require(!verification::json_root_flag(decision, "photometry_supported") &&
                !verification::json_root_flag(decision, "final_panorama_written"),
            "This Leuven refusal comparison unexpectedly received a supported result");
    for (const auto &path : {updated, legacy})
        require(csv(original / "result/photometry/sampling-models.csv", 10) ==
                    csv(path / "photometry/sampling-models.csv", 10),
                "Clipping comparison changed sampling geometry");
    using Key = std::array<std::size_t, 4>; // edge, native target x/y, channel; not a mutable observation ordinal.
    const auto make_key = [](const auto &row) {
        Key value{};
        for (auto [column, slot] : {std::pair{0, 0}, {5, 1}, {6, 2}, {7, 3}}) {
            const auto v = number(row[column]);
            require(v >= 0 && v == std::floor(v) && v < 1000000, "Malformed observation identity");
            value[slot] = std::size_t(v);
        }
        require(value[3] < 3, "Invalid colour channel");
        return value;
    };
    const auto index = [&](const Table &rows) {
        std::map<Key, std::vector<std::string>> result;
        for (const auto &row : rows)
            require(result.emplace(make_key(row), row).second, "Duplicated observation identity");
        return result;
    };
    const auto before = index(old.observations);
    const auto after = index(csv(updated / "photometry/observations.csv", 17));
    const auto replay = index(csv(legacy / "photometry/observations.csv", 17));
    require(before.size() == replay.size(), "Legacy replay changed its observation count");
    for (const auto &[identity, row] : before) {
        for (const auto *rows : {&after, &replay}) {
            const auto found = rows->find(identity);
            require(found != rows->end() && number(found->second[16]) == 1,
                    "A frozen RGB-joint observation was lost or invalidated");
            for (std::size_t c = 2; c < 14; ++c)
                require(number(row[c]) == number(found->second[c]),
                        "An old split, coordinate, mean, raw sample or native quantization value changed");
        }
    }
    using Counts = std::array<std::size_t, 3>;
    std::vector<Counts> old_counts(old.edges.size()), new_counts(old.edges.size());
    std::array<Counts, 2> total{};
    for (const auto &[identity, row] : before) {
        require(identity[0] < old.edges.size(), "Old observation has no edge");
        ++old_counts[identity[0]][identity[3]];
        ++total[0][identity[3]];
    }
    for (const auto &[identity, row] : after) {
        require(identity[0] < old.edges.size(), "New observation has no edge");
        require(number(row[16]) == 0 || number(row[16]) == 1, "Eligibility is not a bit");
        if (number(row[16])) {
            ++new_counts[identity[0]][identity[3]];
            ++total[1][identity[3]];
        }
    }
    std::size_t eligible_before = 0, eligible_after = 0;
    for (std::size_t e = 0; e < old.edges.size(); ++e) {
        require(std::equal(old.edges[e].begin(), old.edges[e].begin() + 4, changed_edges[e].begin()),
                "New policy changed geometric edge identity");
        eligible_before += number(old.edges[e][4]) != 0;
        eligible_after += number(changed_edges[e][4]) != 0;
    }
    require(!old.edges.empty() && fs::create_directories(root), "Policy output already exists or no edge exists");
    std::ofstream counts(root / "counts.csv");
    counts << "edge,source,target,channel,old_valid,new_valid,retained_old,added\n";
    for (std::size_t e = 0; e < old.edges.size(); ++e)
        for (std::size_t c = 0; c < 3; ++c) {
            require(new_counts[e][c] >= old_counts[e][c], "Per-channel observations regressed");
            counts << e << ',' << old.edges[e][2] << ',' << old.edges[e][3] << ',' << c << ',' << old_counts[e][c]
                   << ',' << new_counts[e][c] << ',' << old_counts[e][c] << ',' << new_counts[e][c] - old_counts[e][c]
                   << '\n';
        }
    // Show edge 0, the fixed original 1/6 stress pair in the frozen Leuven run.
    // The complete 15-edge counts are retained; this is not a best-pair selection.
    const std::size_t selected = 0;
    const auto source = std::size_t(number(old.edges[selected][2]));
    const auto target = std::size_t(number(old.edges[selected][3]));
    require(old.edges.size() == 15 && source == 1 && target == 2,
            "Expected the fixed six-frame Leuven order, not another scene");
    const auto a = panorama::read_rgb8(original / "input" / ("F" + std::to_string(source) + ".png"));
    const auto b = panorama::read_rgb8(original / "input" / ("F" + std::to_string(target) + ".png"));
    using namespace panorama::detail::raster;
    Canvas plot(1800, 1100);
    plot.rectangle(0, 0, 1800, 96, ink);
    plot.text(24, 20, "LEUVEN / REAL PHOTOS / CHANNEL OBSERVATIONS RETAINED", 3, white);
    plot.text(24, 63, "SAME GEOMETRY / SAME 7X7 WINDOWS / SAME CLIPPING LIMITS / NO TRAINING", 2, white);
    plot.text(24, 118, "SOURCE F" + std::to_string(source) + " / ORIGINAL PHOTO 1", 2);
    plot.text(620, 118, "TARGET F" + std::to_string(target) + " / ORIGINAL PHOTO 6", 2);
    plot.fit(a, 24, 150, 552, 368, true);
    plot.fit(b, 620, 150, 552, 368, true);
    plot.text(1216, 160, "OLD POINTS: GRAY", 2);
    plot.text(1216, 196, "RESTORED POINTS: GREEN", 2);
    plot.text(1216, 252, "ALL OLD MEANS RETAINED", 2);
    plot.text(1216, 288, "LEGACY FITS REPRODUCED", 2);
    plot.text(1216, 344,
              "PAIR LINKS " + std::to_string(eligible_before) + " TO " + std::to_string(eligible_after) + " OF " +
                  std::to_string(old.edges.size()),
              2);
    plot.text(1216, 400, "FULL COLOUR STILL REFUSED", 2);
    plot.text(24, 560, "REGRESSION ELIGIBILITY / MARKERS ON THE ORIGINAL TARGET PHOTO / NOT OBJECT MASKS", 2);
    const std::array<std::string, 3> labels{"RED", "GREEN", "BLUE"};
    for (std::size_t c = 0; c < 3; ++c) {
        auto dimmed = b;
        for (auto &value : dimmed.pixels)
            value = std::uint8_t(value * .55);
        const auto x = 24 + 596 * c;
        plot.text(x, 610,
                  labels[c] + " / " + std::to_string(old_counts[selected][c]) + " TO " +
                      std::to_string(new_counts[selected][c]),
                  2);
        plot.fit(dimmed, x, 650, 552, 368, true);
        const double ratio = std::min(552. / b.width, 368. / b.height);
        const auto dw = std::size_t(b.width * ratio), dh = std::size_t(b.height * ratio);
        for (const auto &[identity, row] : after)
            if (identity[0] == selected && identity[3] == c && number(row[16])) {
                const auto px = std::size_t(std::llround((identity[1] + .5) * dw / b.width - .5));
                const auto py = std::size_t(std::llround((identity[2] + .5) * dh / b.height - .5));
                const auto colour = before.contains(identity) ? panorama::detail::raster::Colour{170, 180, 190}
                                                              : panorama::detail::raster::Colour{50, 255, 100};
                plot.rectangle(x + (552 - dw) / 2 + std::min(px, dw - 3), 650 + (368 - dh) / 2 + std::min(py, dh - 3),
                               3, 3, colour);
            }
    }
    plot.text(24, 1050, "OWN C++ / NO REFERENCE H IN THIS COMPARISON / COUNTS INCLUDE TRAINING AND FIXED HOLDOUT", 2);
    plot.save(root / "channel-retention.png");
    require(snapshot(original) == frozen && snapshot(updated) == changed_snapshot &&
                snapshot(legacy) == legacy_snapshot,
            "Clipping comparison modified its input evidence");
    std::ofstream json(root / "comparison.json");
    json
        << "{\"all_old_observations_retained_exactly\":true,\"legacy_fits_exact\":true,\"same_sampling_geometry\":true,"
           "\"reference_H_loaded\":false,\"old_rows_retained\":"
        << before.size() << ",\"old_valid_channels\":[" << total[0][0] << ',' << total[0][1] << ',' << total[0][2]
        << "],\"new_valid_channels\":[" << total[1][0] << ',' << total[1][1] << ',' << total[1][2]
        << "],\"eligible_edges_before\":" << eligible_before << ",\"eligible_edges_after\":" << eligible_after
        << ",\"frozen_input_digest\":\"" << digest(frozen) << "\",\"new_result_digest\":\"" << digest(changed_snapshot)
        << "\",\"legacy_result_digest\":\"" << digest(legacy_snapshot) << "\"}\n";
    for (auto *stream : {&json, &counts}) {
        stream->flush();
        require(bool(*stream), "Cannot save clipping comparison");
    }
    std::cout << root << " retained " << before.size() << " old channel observations, eligible " << eligible_before
              << " -> " << eligible_after << '/' << old.edges.size() << '\n';
}
void compare_builds(const fs::path &a, const fs::path &b) {
    const auto pngs = [](const fs::path &root) {
        std::vector<std::string> names;
        for (const auto &file : fs::directory_iterator(root / "photometry"))
            if (file.path().extension() == ".png") {
                require(!file.is_symlink() && file.is_regular_file(), "PNG is not an ordinary evidence file");
                names.push_back(file.path().filename().string());
            }
        std::sort(names.begin(), names.end());
        return names;
    };
    const auto images = pngs(a);
    require(!images.empty() && images == pngs(b), "Photometric PNG presence differs across builds");
    for (const auto &name : images)
        require(verification::file_sha256(a / "photometry" / name) ==
                    verification::file_sha256(b / "photometry" / name),
                "Photometric RGB/RGBA/mask/diagnostic image differs across builds");
    require(verification::file_sha256(a / "photometry/metrics.json") ==
                verification::file_sha256(b / "photometry/metrics.json"),
            "Photometric decision/configuration metadata differ across builds");
    double maximum = 0;
    std::size_t values = 0;
    for (const auto &[name, columns] :
         {std::pair{"maps.csv", 7}, {"reference-information-frames.csv", 2}, {"reference-information-edges.csv", 5}}) {
        require(fs::exists(a / "photometry" / name) == fs::exists(b / "photometry" / name),
                "Numeric evidence presence differs across builds");
        if (!fs::exists(a / "photometry" / name))
            continue;
        const auto first = csv(a / "photometry" / name, columns), second = csv(b / "photometry" / name, columns);
        require(first.size() == second.size(), "Numeric row count differs across builds");
        for (std::size_t row = 0; row < first.size(); ++row)
            for (std::size_t c = 0; c < std::size_t(columns); ++c) {
                maximum = std::max(maximum, double(std::abs(number(first[row][c]) - number(second[row][c]))));
                ++values;
            }
    }
    require(maximum <= 1e-12, "Colour maps or matched information differ beyond rounding tolerance");
    std::cout << std::setprecision(17) << "{\"image_count\":" << images.size()
              << ",\"images_and_root_metadata_byte_identical\":true,\"numeric_values_checked\":" << values
              << ",\"maximum_numeric_difference\":" << maximum << "}\n";
}
void self_test() {
    const Matrix identity{1, 0, 0, 0, 1, 0, 0, 0, 1}, shift{1, 0, 4, 0, 1, -3, 0, 0, 1};
    const auto back = project(multiply(inverse(shift), shift), {17, 29});
    require(back && distance(*back, {17, 29}) < 1e-12, "Evaluation inverse/product failed");
    panorama::RgbImage rgb{64, 64, std::vector<std::uint8_t>(3 * 64 * 64)};
    for (std::size_t y = 0; y < 64; ++y)
        for (std::size_t x = 0; x < 64; ++x) {
            const auto i = 3 * (y * 64 + x);
            rgb.pixels[i] = 255;
            rgb.pixels[i + 1] = std::uint8_t(70 + x);
            rgb.pixels[i + 2] = std::uint8_t(80 + y);
        }
    const auto image = decode(rgb);
    const auto point = measure(image, image, identity, {16, 16});
    require(point.mask == 6 && point.code_mask == 6 && point.a[1] == point.b[1] && point.a[2] == point.b[2] &&
                point.a[0] == 1,
            "Channel validity incorrectly erased unsaturated channels");
    require(measure(image, image, identity, {32, 16}).mask == 0, "Evaluation window crossed a fixed holdout block");
    for (std::size_t i = 0; i < 64 * 64; ++i)
        rgb.pixels[3 * i + 1] = 10;
    const auto dark = decode(rgb);
    const auto dark_point = measure(dark, dark, identity, {16, 16});
    require(!(dark_point.mask & 2) && (dark_point.code_mask & 2),
            "Available low code values were falsely called clipped");
    require(correlation({1, 2, 3}, {4, 5, 6}) > 1 - 1e-12 &&
                correlation(ranks({1, 1, 3}), ranks({2, 2, 6})) > 1 - 1e-12,
            "Diagnostic Pearson/rank correlation failed");
    std::cout << "series colour diagnosis self-test passed\n";
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
            self_test();
            return 0;
        }
        if (argc == 6 && std::string_view(argv[1]) == "--compare-clipping") {
            compare_clipping(argv[2], argv[3], argv[4], argv[5]);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--compare-builds") {
            compare_builds(argv[2], argv[3]);
            return 0;
        }
        require(argc == 5,
                "Usage: panorama_diagnose_series_colour DEFAULT_RUN_ROOT DIRECT_RESULT EVAL_H_ROOT OUTPUT_ROOT");
        const auto original = fs::weakly_canonical(argv[1]);
        const auto direct_root = fs::weakly_canonical(argv[2]);
        const auto eval = fs::weakly_canonical(argv[3]);
        const auto root = fs::weakly_canonical(
            fs::path(argv[4]) / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())));
        for (const auto &input : {original, direct_root, eval})
            require(!within(input, root), "Diagnostic output cannot mutate its frozen inputs");
        const auto frozen_default = snapshot(original), frozen_direct = snapshot(direct_root);
        const auto global = load(original / "result");
        const auto direct = load(direct_root);
        require(global.edges.size() == 15 && direct.edges.size() == 15, "Expected all15 frozen pairs");
        std::vector<Image> images;
        for (std::size_t i = 0; i < 6; ++i)
            images.push_back(decode(panorama::read_rgb8(original / "input" / ("F" + std::to_string(i) + ".png"))));
        constexpr std::array<std::size_t, 6> order{3, 0, 5, 1, 4, 2};
        constexpr std::array<std::string_view, 5> hashes{
            "ff26d194219dc26f56adfd3dcedf2dd0d38e790a53fda63a889cf88b96ac5168",
            "17a746802b4b165dca3605d7322f6e2723d57ce38df0dccb166105a67ecd46c5",
            "b7e5347f2a9e4aef94351a3a6142e6076c06dcb538a34f26a1fa4c430c477651",
            "9c311bfaf46fd1575eea64af6bc640f2b73caa47fd478aa917d5c24d8b65fd8a",
            "8adf8e4340ed76f8b5c78ab746b0cdcdf7526ca6e7b4150013ed8786ec502aa6"};
        std::array<Matrix, 6> from_first;
        from_first[0] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        // No reference data are opened until normal output snapshots are complete.
        for (std::size_t i = 1; i < 6; ++i) {
            const auto path = eval / ("H1to" + std::to_string(i + 1) + "p");
            require(verification::file_sha256(path) == hashes[i - 1], "Evaluation-only homography changed");
            std::ifstream in(path);
            for (auto &v : from_first[i])
                require(bool(in >> v) && std::isfinite(v), "Invalid evaluation H");
        }
        require(fs::create_directories(root), "Diagnostic output already exists");
        std::cout << root << std::endl;
        std::ofstream stats(root / "fits.csv"), drifts(root / "geometry.csv"), scatter(root / "scatter.csv"),
            code_stats(root / "coded-affine.csv");
        code_stats << std::setprecision(17)
                   << "mode,edge,source_original,target_original,geometry,cohort,channel,training,validation,gain_code,"
                      "bias_code,available,native_prediction_correlation,native_median,native_p95,locked_median_limit,"
                      "locked_p95_limit,passes_locked_native_gate\n";
        stats << std::setprecision(17)
              << "mode,edge,source_original,target_original,geometry,cohort,channel,observations,training,validation,"
                 "supported,gain,bias,pearson_linear,spearman_linear,pearson_code,spearman_code,median,p95,median_"
                 "limit,p95_limit,reason\n";
        drifts << std::setprecision(17)
               << "mode,edge,source_original,target_original,reference_overlap,estimate_outside_reference_overlap,"
                  "median_error,p95_error,max_error\n";
        scatter
            << std::setprecision(17)
            << "mode,edge,geometry,tx,ty,validation,mask,channel,linear_source,linear_target,code_source,code_target\n";
        std::array<std::array<std::size_t, 4>, 2> supported_counts{};
        std::array<std::array<std::size_t, 6>, 2> code_supported{};
        double maximum_reproduction = 0;
        using namespace panorama::detail::raster;
        Canvas plot(1800, 1280);
        plot.rectangle(0, 0, 1800, 110, ink);
        plot.text(24, 20, "LEUVEN 1-6 / EVALUATION ONLY / NATIVE FIXED TARGET SITES", 3, white);
        plot.text(24, 70, "GREY: CODE-RANGE CHANNEL / BLUE: OLD RGB-JOINT TRAIN / ORANGE: OLD RGB-JOINT VALIDATION", 2,
                  white);
        for (std::size_t mode = 0; mode < 2; ++mode) {
            const auto &run = mode ? direct : global;
            const std::string mode_name = mode ? "direct" : "global";
            for (std::size_t e = 0; e < 15; ++e) {
                const auto a = std::size_t(number(run.edges[e][2])), b = std::size_t(number(run.edges[e][3]));
                require(a < 6 && b < 6 && run.edges[e][2] == global.edges[e][2] &&
                            run.edges[e][3] == global.edges[e][3] && run.sites[e] == global.sites[e],
                        "Frozen modes changed target domains/order");
                const auto reference = multiply(from_first[order[a]], inverse(from_first[order[b]]));
                std::vector<Mean> estimated, truth;
                std::vector<double> errors;
                std::size_t outside = 0;
                const auto back = inverse(run.maps[e]);
                for (const auto &[target, validation] : run.sites[e]) {
                    (void)validation;
                    estimated.push_back(measure(images[a], images[b], run.maps[e], target));
                    truth.push_back(measure(images[a], images[b], reference, target));
                    const auto actual = project(reference, target);
                    if (actual && inside(*actual, images[a])) {
                        const auto proposed = project(run.maps[e], target);
                        const auto reversed = project(back, *actual);
                        if (!proposed || !reversed)
                            errors.push_back(INFINITY);
                        else {
                            errors.push_back(std::max(distance(*actual, *proposed), distance(target, *reversed)));
                            outside += !inside(*proposed, images[a]);
                        }
                    }
                }
                drifts << mode_name << ',' << e << ',' << order[a] + 1 << ',' << order[b] + 1 << ',' << errors.size()
                       << ',' << outside << ',' << percentile(errors, .5) << ',' << percentile(errors, .95) << ','
                       << percentile(errors, 1) << '\n';
                for (const auto &row : run.observations)
                    if (std::size_t(number(row[0])) == e) {
                        const auto k = std::size_t(number(row[1])), c = std::size_t(number(row[7]));
                        std::size_t site = 0;
                        while (site < run.sites[e].size() && (run.sites[e][site].first[0] != number(row[5]) ||
                                                              run.sites[e][site].first[1] != number(row[6])))
                            ++site;
                        require(site < estimated.size() && c < 3 && estimated[site].mask == 7,
                                "Current joint sampling was not reproduced");
                        (void)k;
                        maximum_reproduction =
                            std::max({maximum_reproduction, std::abs(double(estimated[site].a[c] - number(row[8]))),
                                      std::abs(double(estimated[site].b[c] - number(row[9])))});
                    }
                for (std::size_t joint_kind = 0; joint_kind < 3; ++joint_kind)
                    for (std::size_t geometry_kind = 0; geometry_kind < 2; ++geometry_kind) {
                        const auto &values = geometry_kind ? truth : estimated;
                        const auto &mapping = geometry_kind ? reference : run.maps[e];
                        bool edge_supported = true;
                        for (std::size_t c = 0; c < 3; ++c) {
                            const auto fit = fit_code(values, run.sites[e], c, joint_kind);
                            std::vector<double> predicted, observed, errors;
                            if (fit.available)
                                for (std::size_t k = 0; k < values.size(); ++k)
                                    if (run.sites[e][k].second && code_site(values[k], c, joint_kind)) {
                                        const auto p =
                                            code_prediction(images[a], mapping, run.sites[e][k].first, c, fit);
                                        predicted.push_back(p);
                                        observed.push_back(values[k].b[c]);
                                        errors.push_back(std::abs(p - values[k].b[c]));
                                    }
                            const auto &locked = run.channels.at(3 * e + c);
                            const double scale = number(locked[4]) != 0 ? 1 : double(number(locked[7]));
                            const double median_limit = double(number(locked[10])) * scale,
                                         p95_limit = double(number(locked[11])) * scale;
                            const auto corr = correlation(predicted, observed), median = percentile(errors, .5),
                                       p95 = percentile(errors, .95);
                            const bool pass = fit.available && errors.size() >= 32 && corr >= .94 &&
                                              median <= median_limit && p95 <= p95_limit;
                            edge_supported &= pass;
                            code_stats << mode_name << ',' << e << ',' << order[a] + 1 << ',' << order[b] + 1 << ','
                                       << (geometry_kind ? "evaluation_H" : "estimated") << ','
                                       << (joint_kind == 0   ? "rgb_joint"
                                           : joint_kind == 1 ? "linear_channel"
                                                             : "code_channel")
                                       << ',' << c << ',' << fit.training << ',' << fit.validation << ',' << fit.gain
                                       << ',' << fit.bias << ',' << fit.available << ',' << corr << ',' << median << ','
                                       << p95 << ',' << median_limit << ',' << p95_limit << ',' << pass << '\n';
                        }
                        code_supported[mode][2 * joint_kind + geometry_kind] += edge_supported;
                    }
                for (std::size_t cohort = 0; cohort < 4; ++cohort) {
                    bool edge_est = true, edge_ref = true;
                    for (std::size_t c = 0; c < 3; ++c)
                        for (std::size_t geometry_kind = 0; geometry_kind < 2; ++geometry_kind) {
                            std::vector<panorama::radiometry::Sample> points;
                            std::vector<double> x, y, encoded_x, encoded_y;
                            for (std::size_t k = 0; k < estimated.size(); ++k) {
                                const auto &m = geometry_kind ? truth[k] : estimated[k];
                                const bool own = cohort % 2 ? bool(m.mask & (1U << c)) : m.mask == 7;
                                const bool other =
                                    cohort % 2 ? bool((geometry_kind ? estimated[k] : truth[k]).mask & (1U << c))
                                               : (geometry_kind ? estimated[k] : truth[k]).mask == 7;
                                if (!own || (cohort >= 2 && !other))
                                    continue;
                                const auto val = run.sites[e][k].second;
                                points.push_back({m.a[c], m.b[c], val});
                                if (val) {
                                    x.push_back(m.a[c]);
                                    y.push_back(m.b[c]);
                                    encoded_x.push_back(m.encoded_a[c]);
                                    encoded_y.push_back(m.encoded_b[c]);
                                }
                            }
                            const auto fit = panorama::radiometry::fit_relation(points);
                            if (cohort < 2) {
                                if (geometry_kind)
                                    edge_ref &= fit.supported;
                                else
                                    edge_est &= fit.supported;
                            }
                            if (cohort == 0 && geometry_kind == 0) {
                                const auto &saved = run.channels.at(3 * e + c);
                                require(fit.training == std::size_t(number(saved[5])) &&
                                            fit.validation == std::size_t(number(saved[6])) &&
                                            fit.supported == (number(saved[2]) != 0) &&
                                            std::abs(fit.validation_correlation - number(saved[9])) < 1e-10,
                                        "Frozen normal affine gate was not exactly reproduced");
                            }
                            const std::array<std::string_view, 4> cohort_names{"rgb_joint_full", "channel_full",
                                                                               "rgb_joint_common", "channel_common"};
                            stats << mode_name << ',' << e << ',' << order[a] + 1 << ',' << order[b] + 1 << ','
                                  << (geometry_kind ? "evaluation_H" : "estimated") << ',' << cohort_names[cohort]
                                  << ',' << c << ',' << points.size() << ',' << fit.training << ',' << fit.validation
                                  << ',' << fit.supported << ',' << fit.proposed_gain << ',' << fit.proposed_bias << ','
                                  << correlation(x, y) << ',' << correlation(ranks(x), ranks(y)) << ','
                                  << correlation(encoded_x, encoded_y) << ','
                                  << correlation(ranks(encoded_x), ranks(encoded_y)) << ','
                                  << (fit.fitted_source_to_target ? fit.validation_median_target
                                                                  : fit.validation_median_source)
                                  << ','
                                  << (fit.fitted_source_to_target ? fit.validation_p95_target
                                                                  : fit.validation_p95_source)
                                  << ',' << fit.validation_median_limit << ',' << fit.validation_p95_limit << ','
                                  << fit.reason << '\n';
                            if (order[a] == 0 && order[b] == 5 && cohort == 1 && mode == 0) {
                                const int px = 24 + int(c) * 592, py = 150 + int(geometry_kind) * 540, w = 536, h = 392;
                                float ymax = .01F;
                                const auto &measurements = geometry_kind ? truth : estimated;
                                for (const auto *pool : {&estimated, &truth})
                                    for (const auto &m : *pool)
                                        if (m.code_mask & (1U << c))
                                            ymax = std::max(ymax, m.b[c]);
                                ymax = float(std::ceil(ymax * 10) / 10);
                                plot.text(px, py - 25,
                                          std::string(geometry_kind ? "PUBLISHED H / " : "ESTIMATED H / ") +
                                              std::string(1, "RGB"[c]) + " / YMAX " + std::to_string(ymax).substr(0, 4),
                                          2);
                                plot.rectangle(px, py, w, h, white);
                                for (int layer = 0; layer < 2; ++layer)
                                    for (std::size_t k = 0; k < measurements.size(); ++k) {
                                        const auto &m = measurements[k];
                                        if (!(m.code_mask & (1U << c)) || bool(m.mask == 7) != bool(layer))
                                            continue;
                                        const auto sx = px + int(m.a[c] * (w - 1));
                                        const auto sy = py + h - 1 - int(m.b[c] / ymax * (h - 1));
                                        const auto colour =
                                            m.mask != 7              ? panorama::detail::raster::Colour{175, 180, 187}
                                            : run.sites[e][k].second ? panorama::detail::raster::Colour{245, 130, 20}
                                                                     : panorama::detail::raster::Colour{25, 100, 220};
                                        plot.rectangle(sx, sy, 2, 2, colour);
                                    }
                                for (std::size_t k = 0; k < measurements.size(); ++k) {
                                    const auto &m = measurements[k];
                                    if (!(m.code_mask & (1U << c)))
                                        continue;
                                    scatter << mode_name << ',' << e << ','
                                            << (geometry_kind ? "evaluation_H" : "estimated") << ','
                                            << run.sites[e][k].first[0] << ',' << run.sites[e][k].first[1] << ','
                                            << run.sites[e][k].second << ',' << int(m.mask) << ',' << c << ',' << m.a[c]
                                            << ',' << m.b[c] << ',' << m.encoded_a[c] << ',' << m.encoded_b[c] << '\n';
                                }
                            }
                        }
                    if (cohort < 2) {
                        supported_counts[mode][2 * cohort] += edge_est;
                        supported_counts[mode][2 * cohort + 1] += edge_ref;
                    }
                }
            }
        }
        require(maximum_reproduction < 3e-7, "Frozen normal means disagree with diagnostic arithmetic");
        require(snapshot(original) == frozen_default && snapshot(direct_root) == frozen_direct,
                "Evaluation modified frozen production evidence");
        plot.text(24, 1190, "X: SOURCE LINEAR RGB (0,1) / Y: TARGET LINEAR RGB (0,LABELLED MAX) / ALL AVAILABLE POINTS",
                  2);
        plot.text(24, 1230, "NO MODEL FROM THIS DIAGNOSIS IS EXPORTED TO THE PRODUCTION PIPELINE", 2);
        plot.save(root / "leuven-1-6-scatter.png");
        std::ofstream json(root / "diagnosis.json");
        json << std::setprecision(17)
             << "{\"production_outputs_unchanged\":true,\"reference_H_used_only_by_diagnosis\":true,\"no_production_"
                "models_exported\":true,\"default_snapshot\":\""
             << digest(frozen_default) << "\",\"direct_snapshot\":\"" << digest(frozen_direct)
             << "\",\"maximum_mean_reproduction_error\":" << maximum_reproduction
             << ",\"supported_rgb_joint_edges\":{\"global_estimated\":" << supported_counts[0][0]
             << ",\"global_evaluation_H\":" << supported_counts[0][1]
             << ",\"direct_estimated\":" << supported_counts[1][0]
             << ",\"direct_evaluation_H\":" << supported_counts[1][1]
             << "},\"supported_per_channel_edges\":{\"global_estimated\":" << supported_counts[0][2]
             << ",\"global_evaluation_H\":" << supported_counts[0][3]
             << ",\"direct_estimated\":" << supported_counts[1][2]
             << ",\"direct_evaluation_H\":" << supported_counts[1][3]
             << "},\"code_affine_native_prediction_locked_budget_edges\":{\"global_joint_estimated\":"
             << code_supported[0][0] << ",\"global_joint_reference\":" << code_supported[0][1]
             << ",\"global_channel_estimated\":" << code_supported[0][2]
             << ",\"global_channel_reference\":" << code_supported[0][3]
             << ",\"global_code_range_estimated\":" << code_supported[0][4]
             << ",\"global_code_range_reference\":" << code_supported[0][5]
             << "},\"code_native_prediction_applied_before_bilinear_without_clamping\":true,"
                "\"encoded_statistics_are_not_linear_gate_decisions\":true}\n";
        for (auto *out : {&stats, &drifts, &scatter, &json, &code_stats}) {
            out->flush();
            require(bool(*out), "Cannot save diagnosis");
        }
        std::cout << "Joint supported edges estimated/reference: " << supported_counts[0][0] << '/'
                  << supported_counts[0][1] << " global, " << supported_counts[1][0] << '/' << supported_counts[1][1]
                  << " direct\n";
        std::cout << "Code-affine, native locked budget: " << code_supported[0][0] << '/' << code_supported[0][1]
                  << " joint, " << code_supported[0][2] << '/' << code_supported[0][3] << " per-channel global\n";
        std::cout << "Code-range native locked budget: " << code_supported[0][4] << '/' << code_supported[0][5] << '\n';
        std::cout << "Expanded channel edges estimated/reference: " << supported_counts[0][2] << '/'
                  << supported_counts[0][3] << " global, " << supported_counts[1][2] << '/' << supported_counts[1][3]
                  << " direct\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
