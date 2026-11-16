#include "native_probe_io.hpp"
#include "pair_support.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/native_image_geometry.hpp"
#include "reference_deformed_geometry.hpp"
#include "sha256.hpp"
#include <iomanip>
#include <iostream>
#include <map>
#include <tuple>

namespace {
using namespace panorama;
using namespace verification::native_io;
namespace reference = verification::reference_deformation;
struct Observation {
    std::size_t source, target;
    Point2d p, q;
};
struct Cycle {
    Observation a, b;
    Point2d inferred_a, inferred_b;
    NativeGeometryObservation direct;
};
double distance(Point2d p, Point2d q) { return std::hypot(p.x - q.x, p.y - q.y); }
double quantile(std::vector<double> values, double fraction) {
    if (values.empty())
        return -1;
    std::sort(values.begin(), values.end());
    return values[std::size_t(std::ceil(fraction * (values.size() - 1)))];
}
void segment(detail::raster::Canvas &sheet, Point2d p, Point2d q, detail::raster::Colour colour) {
    const auto n = std::size_t(std::ceil(std::max(std::abs(q.x - p.x), std::abs(q.y - p.y))));
    for (std::size_t i = 0; i <= n; ++i) {
        const auto t = n ? double(i) / n : 0;
        const auto x = std::llround(p.x + (q.x - p.x) * t), y = std::llround(p.y + (q.y - p.y) * t);
        if (x >= 0 && y >= 0 && x < static_cast<long long>(sheet.image.width) &&
            y < static_cast<long long>(sheet.image.height))
            sheet.rectangle(std::size_t(x), std::size_t(y), 1, 1, colour);
    }
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 5,
                "Usage: panorama_inspect_training_cycles FROZEN_RUN FIELD_CONTEXT POOLED_CSV NEW_OUTPUT");
        const fs::path frozen(argv[1]), context(argv[2]), pool(argv[3]), root(argv[4]);
        require(!fs::exists(root), "Training cycle output already exists");
        const auto inputs = csv(frozen / "inputs.csv", 3),
                   pose_rows = csv(frozen / "working/diagnostic-poses.csv", 10), rows = csv(pool, 13);
        require(inputs.size() >= 2 && inputs.size() <= 15 && pose_rows.size() == inputs.size(),
                "Cycle source slots differ");
        std::vector<RgbImage> images;
        std::vector<Homography> poses;
        auto independent = reference::read(context, inputs.size());
        std::vector<std::optional<LocalDeformation>> fields(inputs.size());
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            require(index(inputs[i][0]) == i && index(pose_rows[i][0]) == i &&
                        verification::file_sha256(inputs[i][1]) == inputs[i][2],
                    "Cycle original identity changed");
            const fs::path file(inputs[i][1]);
            images.push_back(file.extension() == ".ppm" ? verification::read_ppm(file) : read_rgb8(file));
            const auto work = read_rgb8(frozen / "working" / ("F" + std::to_string(i) + ".png"));
            require(images[i].width == work.width && images[i].height == work.height &&
                        images[i].pixels == work.pixels,
                    "Cycle query refuses resized source RGB");
            Homography h{};
            for (unsigned k = 0; k < 9; ++k)
                h[k] = number(pose_rows[i][k + 1]);
            poses.push_back(h);
            if (independent[i]) {
                LocalDeformation d;
                d.radius = double(independent[i]->radius);
                for (auto p : independent[i]->centres)
                    d.centres.push_back({double(p[0]), double(p[1])});
                for (auto p : independent[i]->coefficients)
                    d.coefficients.push_back({double(p[0]), double(p[1])});
                require(certify_local_deformation(d), "Cycle prior field has no certificate");
                fields[i] = std::move(d);
            }
        }
        const auto field = [&](std::size_t i) { return fields[i] ? &*fields[i] : nullptr; };
        std::map<std::tuple<std::size_t, double, double>, std::vector<Observation>> groups;
        for (const auto &r : rows) {
            const auto s = index(r[1]), t = index(r[2]);
            require(s < images.size() && t < images.size() && s != t && index(r[12]) == 1,
                    "Cycle observation source/provenance changed");
            if (!index(r[10]) || !index(r[11]))
                continue; // Fitting evidence only; holdout is untouched.
            const Point2d p{number(r[4]), number(r[5])}, q{number(r[6]), number(r[7])};
            groups[{s, p.x, p.y}].push_back({s, t, p, q});
        }
        std::vector<Cycle> cycles;
        for (const auto &[key, values] : groups) {
            (void)key;
            for (std::size_t a = 0; a < values.size(); ++a)
                for (std::size_t b = a + 1; b < values.size(); ++b) {
                    if (values[a].target == values[b].target)
                        continue;
                    const auto s = values[a].source;
                    const auto back = invert_homography(poses[s]);
                    require(bool(back), "Cycle source pose is singular");
                    const auto infer = [&](const Observation &o) {
                        const auto relative = multiply_homographies(*back, poses[o.target]);
                        require(bool(relative), "Cycle relative pose is singular");
                        const auto q = project(
                            *relative, deform_image_coordinate(field(o.target), images[o.target].width,
                                                               images[o.target].height, o.q));
                        require(bool(q), "Cycle implied point crosses a pole");
                        return *q;
                    };
                    cycles.push_back({values[a], values[b], infer(values[a]), infer(values[b]), {}});
                }
        }
        require(!cycles.empty() && cycles.size() <= 1024,
                "No bounded repeated training locations across targets");
        std::map<std::pair<std::size_t, std::size_t>, std::vector<std::size_t>> by_pair;
        for (std::size_t i = 0; i < cycles.size(); ++i)
            by_pair[{cycles[i].a.target, cycles[i].b.target}].push_back(i);
        for (const auto &[pair, indices] : by_pair) {
            const auto [a, b] = pair;
            const auto inv = invert_homography(poses[b]);
            require(bool(inv), "Cycle target pose is singular");
            const auto relative = multiply_homographies(*inv, poses[a]);
            require(bool(relative), "Cycle target relative pose is singular");
            std::vector<Point2d> queries;
            for (auto i : indices)
                queries.push_back(cycles[i].a.q);
            const auto measured = measure_native_border_points(images[a], images[b], *relative, queries, {},
                                                               5, {16, false}, field(a), field(b));
            for (std::size_t i = 0; i < indices.size(); ++i)
                cycles[indices[i]].direct = measured[i].point;
        }
        fs::create_directories(root);
        std::ofstream out(root / "cycles.csv");
        out << std::setprecision(17)
            << "source,target_a,target_b,px,py,ax,ay,bx,by,implied_source_gap,direct_match_valid,direct_x,"
               "direct_y,direct_closure_error,direct_roundtrip,status\n";
        std::vector<double> implied, closure, valid_implied;
        for (const auto &c : cycles) {
            const auto gap = distance(c.inferred_a, c.inferred_b),
                       error = c.direct.match_valid ? distance(c.direct.matched, c.b.q) : -1;
            implied.push_back(gap);
            if (c.direct.match_valid) {
                closure.push_back(error);
                valid_implied.push_back(gap);
            }
            out << c.a.source << ',' << c.a.target << ',' << c.b.target << ',' << c.a.p.x << ',' << c.a.p.y
                << ',' << c.a.q.x << ',' << c.a.q.y << ',' << c.b.q.x << ',' << c.b.q.y << ',' << gap << ','
                << c.direct.match_valid << ',' << c.direct.matched.x << ',' << c.direct.matched.y << ','
                << error << ',' << c.direct.roundtrip << ',' << c.direct.status << '\n';
        }
        finish(out);
        std::ofstream json(root / "verification.json");
        json << std::setprecision(17) << "{\"triplets\":" << cycles.size()
             << ",\"direct_native_matches\":" << closure.size()
             << ",\"implied_source_gap_median\":" << quantile(implied, .5)
             << ",\"implied_source_gap_p95\":" << quantile(implied, .95)
             << ",\"direct_valid_implied_source_gap_median\":" << quantile(valid_implied, .5)
             << ",\"direct_valid_implied_source_gap_p95\":" << quantile(valid_implied, .95)
             << ",\"direct_closure_median\":" << quantile(closure, .5)
             << ",\"direct_closure_p95\":" << quantile(closure, .95)
             << ",\"original_rgb_identity_checked\":true,\"fitting_evidence_only\":true,\"validation_"
                "modified\":false,\"reference_geometry_loaded\":false,\"candidate_adopted\":false}\n";
        finish(json);
        // All measurements remain in CSV. A single source/target triplet can
        // be shown without superimposing unrelated frame coordinates.
        const auto s = cycles.front().a.source, a = cycles.front().a.target, b = cycles.front().b.target;
        using namespace detail::raster;
        Canvas sheet(1680, 610);
        sheet.rectangle(0, 0, 1680, 90, ink);
        sheet.text(20, 18, "TRAINING CYCLE CHECK / ORIGINAL PHOTOGRAPHS", 2, white);
        sheet.text(20, 54, "CYAN: DIRECT NATIVE MATCH VALID / RED: STORED TO DIRECT TARGET DISPLACEMENT", 1,
                   white);
        const std::array<std::size_t, 3> slots{s, a, b};
        const auto display = [&](std::size_t panel, Point2d p) {
            const auto &image = images[slots[panel]];
            const auto ratio = std::min(520. / image.width, 416. / image.height);
            const auto w = std::max<std::size_t>(1, std::size_t(image.width * ratio)),
                       h = std::max<std::size_t>(1, std::size_t(image.height * ratio));
            return Point2d{20. + 560 * panel + (520 - w) / 2. + (p.x + .5) * w / image.width - .5,
                           130. + (416 - h) / 2. + (p.y + .5) * h / image.height - .5};
        };
        for (std::size_t i = 0; i < 3; ++i) {
            sheet.text(20 + 560 * i, 104, "FRAME " + std::to_string(slots[i]) + " / NATIVE RGB", 2);
            sheet.fit(images[slots[i]], 20 + 560 * i, 130, 520, 416);
        }
        for (const auto &c : cycles)
            if (c.a.source == s && c.a.target == a && c.b.target == b) {
                const auto p = display(0, c.a.p), left = display(1, c.a.q), right = display(2, c.b.q);
                const Colour colour = c.direct.match_valid ? Colour{0, 240, 255} : Colour{255, 183, 0};
                segment(sheet, {p.x - 2, p.y}, {p.x + 2, p.y}, colour);
                segment(sheet, left, right, colour);
                if (c.direct.match_valid)
                    segment(sheet, right, display(2, c.direct.matched), {255, 32, 48});
            }
        sheet.text(20, 565,
                   "NO FITTING / NO HELDOUT RETARGETING / EVERY TRIPLET AND FAILURE IS RETAINED IN CSV", 1);
        sheet.text(
            20, 587,
            "CHART DISAGREEMENT IS NOT GROUND TRUTH / DIRECT MATCHES CHECK THE MEASURED CYCLE SEPARATELY", 1);
        sheet.save(root / "training-cycles.png");
        std::cout << "training triplets " << cycles.size() << " direct native " << closure.size()
                  << " implied p95 " << quantile(implied, .95) << " closure p95 " << quantile(closure, .95)
                  << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
