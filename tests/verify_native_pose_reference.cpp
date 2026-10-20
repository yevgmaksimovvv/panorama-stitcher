#include "native_probe_io.hpp"
#include "pair_support.hpp"
#include "panorama/detail/direct_patch.hpp"
#include "panorama/detail/gradient_patch.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>

// Published evaluation matrices are read ONLY by this verifier, after fitting
// is complete. Pose-error metrics use no production projection/fitting/matching.
// A SEPARATE labelled diagnostic reconstructs the production fitting objective;
// it does not generate or authorize a geometry proposal.
namespace {
using namespace verification::native_io;
using Matrix = verification::ReferenceHomography;
using panorama::RgbImage;
using namespace panorama::detail::raster;
struct Point {
    double x, y;
};
Matrix product(const Matrix &a, const Matrix &b) {
    Matrix out{};
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j) {
            long double value = 0;
            for (std::size_t k = 0; k < 3; ++k)
                value += static_cast<long double>(a[3 * i + k]) * b[3 * k + j];
            out[3 * i + j] = double(value);
        }
    return out;
}
std::optional<Point> project(const Matrix &h, Point p) {
    long double scale = 0;
    for (auto v : h)
        scale = std::max(scale, std::abs(static_cast<long double>(v)));
    if (!std::isfinite(scale) || scale == 0)
        return {};
    std::array<long double, 9> m;
    for (std::size_t i = 0; i < 9; ++i)
        m[i] = h[i] / scale;
    const auto z = m[6] * p.x + m[7] * p.y + m[8];
    if (!std::isfinite(z) || z == 0)
        return {};
    const Point q{double((m[0] * p.x + m[1] * p.y + m[2]) / z), double((m[3] * p.x + m[4] * p.y + m[5]) / z)};
    if (!std::isfinite(q.x) || !std::isfinite(q.y))
        return {};
    return q;
}
Matrix inverse(const Matrix &h) { return verification::inverse_reference_homography(h); }
double quantile(std::vector<double> v, unsigned percent) {
    if (v.empty())
        return -1;
    std::sort(v.begin(), v.end());
    return v[(v.size() - 1) * percent / 100];
}
struct Observation {
    std::size_t pair, direction, cell, from, to;
    Point source{}, reference{}, before{}, after{};
    bool overlap = false, valid_before = false, valid_after = false;
    double before_error = -1, after_error = -1;
};
struct Summary {
    std::size_t overlap = 0, invalid_before = 0, invalid_after = 0;
    std::vector<double> before, after;
};
std::vector<Observation> evaluate(std::size_t pair, std::size_t first, std::size_t second,
                                  std::span<const RgbImage> images, const Matrix &truth, const Matrix &before,
                                  const Matrix &after) {
    std::vector<Observation> out;
    for (std::size_t d = 0; d < 2; ++d) {
        const auto a = d ? second : first, b = d ? first : second;
        const auto actual = d ? inverse(truth) : truth, old = d ? inverse(before) : before,
                   proposed = d ? inverse(after) : after;
        for (std::size_t y = 0; y < 18; ++y)
            for (std::size_t x = 0; x < 24; ++x) {
                Observation o{pair, d, 24 * y + x, a, b};
                o.source = {double(x + 1) * (images[a].width - 1) / 25,
                            double(y + 1) * (images[a].height - 1) / 19};
                const auto q = project(actual, o.source);
                if (q && q->x >= 6 && q->y >= 6 && q->x <= images[b].width - 7 &&
                    q->y <= images[b].height - 7) {
                    o.overlap = true;
                    o.reference = *q;
                    const auto p = project(old, o.source), r = project(proposed, o.source);
                    if (p) {
                        o.before = *p;
                        o.valid_before = true;
                        o.before_error = std::hypot(p->x - q->x, p->y - q->y);
                    }
                    if (r) {
                        o.after = *r;
                        o.valid_after = true;
                        o.after_error = std::hypot(r->x - q->x, r->y - q->y);
                    }
                }
                out.push_back(o);
            }
    }
    return out;
}
Summary summarize(std::span<const Observation> observations) {
    Summary out;
    for (const auto &o : observations)
        if (o.overlap) {
            ++out.overlap;
            out.invalid_before += !o.valid_before;
            out.invalid_after += !o.valid_after;
            if (o.valid_before)
                out.before.push_back(o.before_error);
            if (o.valid_after)
                out.after.push_back(o.after_error);
        }
    return out;
}
Colour colour(double error) {
    return error <= 1 ? Colour{20, 180, 70} : error <= 2 ? Colour{235, 170, 0} : Colour{235, 40, 40};
}
void mark(Canvas &canvas, int x, int y, Colour c) {
    for (int dy = -3; dy <= 3; ++dy)
        for (int dx = -3; dx <= 3; ++dx) {
            const auto xx = x + dx, yy = y + dy;
            if (xx >= 0 && yy >= 0 && xx < int(canvas.image.width) && yy < int(canvas.image.height))
                for (std::size_t k = 0; k < 3; ++k)
                    canvas.image.pixels[3 * (std::size_t(yy) * canvas.image.width + std::size_t(xx)) + k] =
                        c[k];
        }
}
RgbImage crop(const RgbImage &image, Point centre, const std::optional<Matrix> &h = {}) {
    static const auto lut = [] {
        std::array<double, 256> result;
        for (std::size_t i = 0; i < 256; ++i) {
            const auto v = i / 255.;
            result[i] = v <= .04045 ? v / 12.92 : std::pow((v + .055) / 1.055, 2.4);
        }
        return result;
    }();
    RgbImage out{61, 61, std::vector<std::uint8_t>(61 * 61 * 3, 238)};
    for (std::size_t y = 0; y < 61; ++y)
        for (std::size_t x = 0; x < 61; ++x) {
            const Point p{centre.x + double(x) - 30, centre.y + double(y) - 30};
            const auto q = h ? project(*h, p) : std::optional{p};
            if (!q || q->x < 0 || q->y < 0 || q->x > image.width - 1 || q->y > image.height - 1)
                continue;
            const auto ix = std::size_t(q->x), iy = std::size_t(q->y);
            const auto u = q->x - ix, v = q->y - iy;
            for (std::size_t c = 0; c < 3; ++c) {
                double value = 0;
                for (std::size_t dy = 0; dy < 2; ++dy)
                    for (std::size_t dx = 0; dx < 2; ++dx) {
                        const auto index = 3 * (std::min(iy + dy, image.height - 1) * image.width +
                                                std::min(ix + dx, image.width - 1)) +
                                           c;
                        value += (dx ? u : 1 - u) * (dy ? v : 1 - v) * lut[image.pixels[index]];
                    }
                const auto srgb = value <= .0031308 ? 12.92 * value : 1.055 * std::pow(value, 1 / 2.4) - .055;
                out.pixels[3 * (y * 61 + x) + c] = std::uint8_t(std::lround(255 * std::clamp(srgb, 0., 1.)));
            }
        }
    return out;
}
void figure(const fs::path &path, std::span<const RgbImage> images, std::span<const Observation> obs,
            const Matrix &truth, const Matrix &before, const Matrix &after, const Summary &s) {
    Canvas canvas(1680, 1080);
    canvas.rectangle(0, 0, 1680, 110, ink);
    canvas.text(24, 20, "NATIVE POSE REFERENCE / EVALUATION ONLY", 3, white);
    canvas.text(24, 72, "PUBLISHED H NEVER ENTERS FITTING / FIXED TRUTH-OVERLAP GRID / ALL POINTS IN CSV", 2,
                white);
    const auto &source = images[obs[0].from];
    for (std::size_t k = 0; k < 2; ++k) {
        const auto origin = 24 + 832 * k;
        canvas.text(origin, 132, k ? "PROPOSAL / REFERENCE EVALUATION" : "BASELINE", 2);
        canvas.fit(source, origin, 165, 800, 420, true);
        const auto ratio = std::min(800. / source.width, 420. / source.height);
        const auto w = std::size_t(source.width * ratio), h = std::size_t(source.height * ratio);
        const auto ox = origin + (800 - w) / 2, oy = 165 + (420 - h) / 2;
        for (const auto &o : obs)
            if (!o.direction) {
                auto c = !o.overlap                              ? Colour{145, 150, 155}
                         : !(k ? o.valid_after : o.valid_before) ? Colour{180, 40, 210}
                                                                 : colour(k ? o.after_error : o.before_error);
                mark(canvas, int(std::lround(ox + (o.source.x + .5) * w / source.width - .5)),
                     int(std::lround(oy + (o.source.y + .5) * h / source.height - .5)), c);
            }
    }
    canvas.text(24, 606, "GREEN <=1 PX / YELLOW 1-2 / RED >2 / GREY NO REFERENCE OVERLAP / PURPLE UNDEFINED",
                2);
    canvas.text(24, 638,
                "BOTH DIRECTIONS / N=" + std::to_string(s.overlap) + " / P95 " +
                    std::to_string(quantile(s.before, 95)) + " -> " + std::to_string(quantile(s.after, 95)) +
                    " ORIGINAL PX",
                2);
    const Observation *worst = nullptr;
    for (const auto &o : obs)
        if (o.overlap && o.valid_before && (!worst || o.before_error > worst->before_error))
            worst = &o;
    if (worst) {
        const auto tr = worst->direction ? inverse(truth) : truth,
                   old = worst->direction ? inverse(before) : before,
                   proposed = worst->direction ? inverse(after) : after;
        const std::array<RgbImage, 4> patches{
            crop(images[worst->from], worst->source), crop(images[worst->to], worst->source, old),
            crop(images[worst->to], worst->source, proposed), crop(images[worst->to], worst->source, tr)};
        const std::array<std::string_view, 4> labels{"SOURCE ORIGINAL", "BEFORE H ONLY", "AFTER H ONLY",
                                                     "REFERENCE H - EVAL"};
        for (std::size_t k = 0; k < 4; ++k) {
            canvas.fit(patches[k], 24 + 416 * k, 690, 384, 260, true);
            canvas.text(24 + 416 * k, 968, labels[k], 2);
        }
        canvas.text(24, 1006,
                    "WORST BASELINE REFERENCE ERROR / 61 X 61 NATIVE CROP / PALE = OUTSIDE ORIGINAL", 2,
                    muted);
    }
    canvas.text(24, 1046, "REFERENCE POSE ERRORS DO NOT CERTIFY COLOUR / DETAIL / DYNAMICS / FINAL PANORAMA",
                2, muted);
    canvas.save(path);
}
void objective_diagnostic(const fs::path &run, const fs::path &root, std::span<const RgbImage> images,
                          std::span<const Matrix> before, std::span<const Matrix> after,
                          std::span<const Matrix> from_first) {
    const auto rows = csv(run / "fitting-samples.csv", 9);
    std::ifstream result_file(run / "result.json");
    const std::string result((std::istreambuf_iterator<char>(result_file)), {});
    // Patch-loss reconstruction does not apply to point-reprojection fitting.
    // The geometric reference grid is independent of either fitting objective.
    if (result.find("\"fitting_sampling_mode\":\"native_matches\"") != std::string::npos)
        return;
    const bool footprint =
        result.find("\"fitting_sampling_mode\":\"matched_footprint\"") != std::string::npos;
    const bool angular = result.find("\"fitting_sampling_mode\":\"gradient_field\"") != std::string::npos;
    struct Patch {
        std::size_t edge, from, to;
        panorama::CanonicalPatch source;
        std::array<panorama::Point2d, 81> locations;
        double weight;
        std::array<panorama::Point2d, 81> source_gradients{};
    };
    std::vector<panorama::FloatImage> gray;
    std::vector<Matrix> coordinates;
    std::vector<panorama::detail::GradientPlanes> gradients;
    for (const auto &im : images) {
        gray.push_back(panorama::gaussian_blur(panorama::to_grayscale(im), 1));
        coordinates.push_back({2. / (im.width - 1), 0, -1, 0, 2. / (im.height - 1), -1, 0, 0, 1});
    }
    if (angular)
        for (const auto &im : gray) {
            auto g = panorama::sobel(im);
            gradients.push_back({std::move(g.x), std::move(g.y)});
        }
    std::vector<std::size_t> counts(105);
    for (const auto &r : rows)
        if (index(r[5])) {
            require(index(r[0]) < counts.size(), "Fit diagnostic edge budget exceeded");
            ++counts[index(r[0])];
        }
    std::vector<Patch> patches;
    for (const auto &r : rows)
        if (index(r[5])) {
            const auto edge = index(r[0]), from = index(r[1]), to = index(r[2]);
            require(from < images.size() && to < images.size(), "Fit diagnostic source index changed");
            const auto x = number(r[3]), y = number(r[4]);
            const auto source =
                footprint ? panorama::detail::sample_footprint_direct_source(
                                gray[from], {x, y}, product(inverse(before[to]), before[from]), 12, .01)
                          : panorama::sample_canonical_patch(gray[from], x, y, 0, 12, .01);
            require(bool(source), "Fit diagnostic could not reproduce a frozen source patch");
            Patch p{edge, from, to, *source, {}, 1 / std::sqrt(double(counts[edge]))};
            for (std::size_t k = 0; k < 81; ++k)
                p.locations[k] = {2 * (x + (double(k % 9) - 4) * 3) / (images[from].width - 1) - 1,
                                  2 * (y + (double(k / 9) - 4) * 3) / (images[from].height - 1) - 1};
            if (angular) {
                const auto sampled =
                    panorama::detail::sample_direct_source_gradients(gradients[from], p.locations);
                require(bool(sampled), "Frozen gradient samples were not reproduced");
                p.source_gradients = *sampled;
            }
            patches.push_back(p);
        }
    const auto loss = [](double d) { return d <= .3 ? .5 * d * d : .3 * (d - .15); };
    const auto measured = [&](const Patch &p, std::span<const Matrix> poses) {
        const auto h = product(coordinates[p.to], product(product(inverse(poses[p.to]), poses[p.from]),
                                                          inverse(coordinates[p.from])));
        const auto value =
            angular ? panorama::detail::linearize_gradient_direct_patch(
                          gray[p.to], gradients[p.to], p.source_gradients, p.locations,
                          {images[p.from].width, images[p.from].height}, h, {}, false, .005, 32'000'000)
            : footprint
                ? panorama::detail::linearize_footprint_direct_patch(
                      gray[p.to], p.source, p.locations,
                      panorama::detail::direct_footprint_step(images[p.from].width, images[p.from].height), h,
                      {}, false, 1e-6, 3, 32'000'000)
                : panorama::detail::linearize_direct_patch(gray[p.to], p.source, p.locations, h, {}, false,
                                                           1e-6, 0, 32'000'000);
        return value.observed ? std::sqrt(value.squared_distance) : -1.;
    };
    std::vector<Matrix> truth;
    // Only relative maps enter the residuals, so an arbitrary common chart is
    // harmless here. The original fixed fitting centres/targets are unchanged.
    for (const auto &h : from_first)
        truth.push_back(inverse(h));
    std::ofstream data(root / "frozen-fitting-objective.csv");
    data << std::setprecision(17)
         << "patch,edge,source,target,before_distance,proposal_distance,reference_observed,reference_"
            "distance\n";
    std::size_t selected = 0, missing = 0;
    double old_cost = 0, new_cost = 0, true_cost = 0, max_reproduction_error = 0;
    for (const auto &r : rows)
        if (index(r[5])) {
            const auto &p = patches[selected];
            const auto a = measured(p, before), b = measured(p, after), c = measured(p, truth);
            require(a >= 0 && b >= 0, "A frozen fitting patch vanished from the reproduced objective");
            max_reproduction_error =
                std::max({max_reproduction_error, std::abs(a - number(r[6])), std::abs(b - number(r[7]))});
            require(max_reproduction_error < 1e-7,
                    "Fit objective diagnostic disagrees with exported patch residuals");
            old_cost += p.weight * loss(a);
            new_cost += p.weight * loss(b);
            missing += c < 0;
            if (c >= 0)
                true_cost += p.weight * loss(c);
            data << selected++ << ',' << p.edge << ',' << p.from << ',' << p.to << ',' << a << ',' << b << ','
                 << (c >= 0) << ',' << c << '\n';
        }
    finish(data);
    std::ofstream curves(root / "reference-direction-curves.csv");
    curves << std::setprecision(17)
           << "frame,fraction_toward_reference,observed_cost_sum,missing_patches,fixed_patch_count\n";
    for (std::size_t frame = 0; frame < images.size(); ++frame) {
        const auto chart = product(after[0], inverse(truth[0]));
        auto target = product(chart, truth[frame]);
        require(target[8] != 0 && after[frame][8] != 0, "Reference direction crosses an invalid pose gauge");
        for (auto &v : target)
            v /= target[8];
        // Nine predeclared diagnostic points, not an optimization or model
        // selection step. Missing patches remain explicit; no partial sum is
        // a whole-objective comparison or an admission criterion.
        for (unsigned step = 0; step <= 8; ++step) {
            const auto t = step / 8.;
            std::vector<Matrix> proposal(after.begin(), after.end());
            for (std::size_t k = 0; k < 9; ++k)
                proposal[frame][k] = (1 - t) * after[frame][k] / after[frame][8] + t * target[k];
            std::size_t unavailable = 0;
            double cost = 0;
            for (const auto &p : patches) {
                const auto d = measured(p, proposal);
                if (d < 0)
                    ++unavailable;
                else
                    cost += p.weight * loss(d);
            }
            curves << frame << ',' << t << ',' << cost << ',' << unavailable << ',' << patches.size() << '\n';
        }
    }
    finish(curves);
    std::ofstream json(root / "objective-diagnostic.json");
    json << std::setprecision(17)
         << "{\"production_loss_reconstruction_only\":true,\"production_pixel_kernel_used\":true,\"reference_"
            "loaded_after_fitting_only\":true,\"geometry_proposal_generated\":false,\"selected_frozen_"
            "patches\":"
         << selected << ",\"maximum_exported_distance_reproduction_error\":" << max_reproduction_error
         << ",\"cost_before\":" << old_cost << ",\"cost_proposal\":" << new_cost
         << ",\"reference_missing_patches\":" << missing
         << ",\"reference_complete_cost\":" << (missing ? -1 : true_cost)
         << ",\"partial_reference_cost_sum\":" << true_cost
         << ",\"matched_footprint_sampling\":" << (footprint ? "true" : "false")
         << ",\"gradient_field_sampling\":" << (angular ? "true" : "false")
         << ",\"native_geometry_certified\":false,\"final_panorama_certified\":false}\n";
    finish(json);
    std::cout << "frozen fitting objective " << old_cost << " -> " << new_cost << " / reference "
              << (missing ? -1 : true_cost) << " / missing " << missing << std::endl;
}
void verify(const fs::path &run, const fs::path &reference, const fs::path &root,
            const std::optional<fs::path> &comparison = {}) {
    require(!fs::exists(root), "Native pose reference output already exists");
    const auto old_root = comparison ? run : run / "before",
               new_root = comparison ? *comparison : run / "proposal";
    const auto inputs = csv(old_root / "inputs.csv", 3), new_inputs = csv(new_root / "inputs.csv", 3),
               old_poses = csv(old_root / "poses.csv", 10), new_poses = csv(new_root / "poses.csv", 10),
               pairs = csv(old_root / "pairs.csv", 17);
    require(inputs == new_inputs && inputs.size() >= 2 && inputs.size() <= 15 &&
                inputs.size() == old_poses.size() && inputs.size() == new_poses.size(),
            "Native reference source arrays differ");
    std::vector<RgbImage> images;
    std::vector<Matrix> truth, before, after;
    std::vector<std::string> reference_hashes;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto path = fs::canonical(inputs[i][1]);
        require(path.parent_path() == reference && index(inputs[i][0]) == i &&
                    verification::file_sha256(path) == inputs[i][2],
                "Native reference original identity changed");
        const auto stem = path.stem().string();
        require(stem.size() == 4 && stem.starts_with("img") && stem[3] >= '1' && stem[3] <= '6',
                "Native reference expects explicit Oxford img1..img6 originals");
        images.push_back(verification::read_ppm(path));
        Matrix a, b;
        require(index(old_poses[i][0]) == i && index(new_poses[i][0]) == i,
                "Native reference pose index changed");
        for (std::size_t k = 0; k < 9; ++k) {
            a[k] = number(old_poses[i][k + 1]);
            b[k] = number(new_poses[i][k + 1]);
        }
        before.push_back(a);
        after.push_back(b);
        if (stem[3] == '1') {
            truth.push_back({1, 0, 0, 0, 1, 0, 0, 0, 1});
            reference_hashes.push_back("identity-img1");
        } else {
            const auto file = reference / (std::string("H1to") + stem[3] + "p");
            reference_hashes.push_back(verification::file_sha256(file));
            truth.push_back(verification::read_reference_homography(file));
        }
    }
    fs::create_directories(root);
    std::ofstream rows(root / "reference-grid.csv"), stats(root / "reference-pairs.csv"),
        manifest(root / "reference-inputs.csv");
    rows << std::setprecision(17)
         << "pair,direction,cell,source,target,sx,sy,reference_x,reference_y,truth_overlap,valid_before,"
            "valid_after,before_error,after_error\n";
    stats << std::setprecision(17)
          << "pair,first,second,required,planned,truth_overlap,invalid_before,invalid_after,median_before,"
             "median_after,p95_before,p95_after,max_before,max_after\n";
    std::size_t planned = 0, overlap = 0, invalid = 0;
    std::vector<double> errors_before, errors_after;
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        const auto a = index(pairs[i][1]), b = index(pairs[i][2]);
        require(a < b && b < images.size(), "Invalid native reference pair");
        const auto tr = product(truth[b], inverse(truth[a])), old = product(inverse(before[b]), before[a]),
                   proposed = product(inverse(after[b]), after[a]);
        const auto grid = evaluate(i, a, b, images, tr, old, proposed);
        const auto s = summarize(grid);
        for (const auto &o : grid)
            rows << i << ',' << o.direction << ',' << o.cell << ',' << o.from << ',' << o.to << ','
                 << o.source.x << ',' << o.source.y << ',' << o.reference.x << ',' << o.reference.y << ','
                 << o.overlap << ',' << o.valid_before << ',' << o.valid_after << ',' << o.before_error << ','
                 << o.after_error << '\n';
        stats << i << ',' << a << ',' << b << ',' << pairs[i][3] << ',' << grid.size() << ',' << s.overlap
              << ',' << s.invalid_before << ',' << s.invalid_after << ',' << quantile(s.before, 50) << ','
              << quantile(s.after, 50) << ',' << quantile(s.before, 95) << ',' << quantile(s.after, 95) << ','
              << quantile(s.before, 100) << ',' << quantile(s.after, 100) << '\n';
        figure(root / ("pair-F" + std::to_string(a) + "-F" + std::to_string(b) + ".png"), images, grid, tr,
               old, proposed, s);
        planned += grid.size();
        overlap += s.overlap;
        invalid += s.invalid_after;
        errors_before.insert(errors_before.end(), s.before.begin(), s.before.end());
        errors_after.insert(errors_after.end(), s.after.begin(), s.after.end());
    }
    manifest << "frame,original_sha256,reference_h_sha256\n";
    for (std::size_t i = 0; i < inputs.size(); ++i)
        manifest << i << ',' << inputs[i][2] << ',' << reference_hashes[i] << '\n';
    finish(rows);
    finish(stats);
    finish(manifest);
    if (!comparison)
        objective_diagnostic(run, root, images, before, after, truth);
    std::ofstream json(root / "verification.json");
    json << std::setprecision(17)
         << "{\"external_reference_evaluation_only\":true,\"reference_used_for_fitting\":false,\"fixed_grid_"
            "planned\":"
         << planned << ",\"fixed_reference_overlap\":" << overlap
         << ",\"invalid_proposal_projections\":" << invalid
         << ",\"reference_median_before\":" << quantile(errors_before, 50)
         << ",\"reference_median_after\":" << quantile(errors_after, 50)
         << ",\"reference_p95_before\":" << quantile(errors_before, 95)
         << ",\"reference_p95_after\":" << quantile(errors_after, 95)
         << ",\"cold_rgb_alignment_comparison\":" << (comparison ? "true" : "false")
         << ",\"all_grid_attempts_retained\":true,\"reference_verifier_not_an_admission_gate\":true,\"native_"
            "geometry_certified\":false,\"final_panorama_certified\":false}\n";
    finish(json);
    std::cout << "native reference points " << overlap << '/' << planned << " p95 "
              << quantile(errors_before, 95) << " -> " << quantile(errors_after, 95) << " / evaluation only"
              << std::endl;
}
void self_test() {
    std::vector<RgbImage> im(2, RgbImage{192, 160, std::vector<std::uint8_t>(192 * 160 * 3)});
    const Matrix truth{1, 0, 8, 0, 1, 0, 0, 0, 1}, wrong{1, 0, 11.25, 0, 1, 0, 0, 0, 1};
    const auto rows = evaluate(0, 0, 1, im, truth, wrong, truth);
    const auto s = summarize(rows);
    require(rows.size() == 864 && s.overlap > 700 && std::abs(quantile(s.before, 95) - 3.25) < 1e-12 &&
                quantile(s.after, 100) == 0,
            "Independent native pose reference known-error control failed");
    for (double scale : {1e-120, 1e120}) {
        auto scaled = truth;
        for (auto &v : scaled)
            v *= scale;
        const auto a = project(truth, {37, 29}), b = project(scaled, {37, 29});
        require(a && b && std::hypot(a->x - b->x, a->y - b->y) < 1e-12,
                "Independent native reference depends on arbitrary projective scale");
    }
    std::cout << "native pose reference controls passed\n";
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--self-test")
            self_test();
        else if (argc == 6 && std::string_view(argv[1]) == "--compare")
            verify(fs::canonical(argv[2]), fs::canonical(argv[4]), fs::weakly_canonical(argv[5]),
                   fs::canonical(argv[3]));
        else {
            require(argc == 4, "Usage: panorama_verify_native_pose_reference REFINEMENT_RUN "
                               "OXFORD_REFERENCE_DIR NEW_OUTPUT | --compare BASELINE_AUDIT "
                               "PROPOSAL_AUDIT OXFORD_REFERENCE_DIR NEW_OUTPUT | --self-test");
            verify(fs::canonical(argv[1]), fs::canonical(argv[2]), fs::weakly_canonical(argv[3]));
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
