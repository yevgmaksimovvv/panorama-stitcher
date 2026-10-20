#include "alignment_cli.hpp"
#include "evidence.hpp"
#include "fixtures.hpp"
#include "oriented_support.hpp"
#include "pair_fixtures.hpp"
#include "reference_geometry.hpp"
#include "reference_harris.hpp"
#include "reference_oriented.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace {
namespace fs = std::filesystem;
using namespace panorama;
using namespace verification;
using Rows = std::vector<std::vector<std::string>>;
void require(bool value, const std::string &message) {
    if (!value)
        throw std::runtime_error(message);
}
template <class T> T numeric(const std::string &s) {
    T value{};
    const auto [p, e] = std::from_chars(s.data(), s.data() + s.size(), value);
    require(e == std::errc{} && p == s.data() + s.size(), "Invalid alignment CSV numeric cell");
    return value;
}
Rows table(const fs::path &path, std::string_view expected, std::size_t fields) {
    std::ifstream in(path);
    std::string line;
    require(bool(std::getline(in, line)) && line == expected, "Wrong CSV header: " + path.string());
    Rows rows;
    while (std::getline(in, line)) {
        std::istringstream stream(line);
        std::vector<std::string> row;
        std::string cell;
        while (std::getline(stream, cell, ','))
            row.push_back(cell);
        require(row.size() == fields, "Wrong alignment CSV column count");
        rows.push_back(std::move(row));
        require(rows.size() <= 1000, "Alignment CSV row budget exceeded");
    }
    require(in.eof(), "Cannot finish CSV read");
    return rows;
}
std::optional<Homography> model(const fs::path &path) {
    const auto rows = table(path, "h00,h01,h02,h10,h11,h12,h20,h21,h22", 9);
    if (rows.empty())
        return std::nullopt;
    require(rows.size() == 1, "Multiple model rows");
    Homography h{};
    for (std::size_t i = 0; i < 9; ++i) {
        h[i] = numeric<double>(rows[0][i]);
        require(std::isfinite(h[i]), "Non-finite model CSV coefficient");
    }
    return h;
}
struct ExportedMatch {
    std::size_t id, left, right;
    PointPair points;
    double distance, error;
    bool inlier, used;
};
std::vector<ExportedMatch> matches(const fs::path &path) {
    const auto rows = table(
        path, "stage_match,left_group,right_group,ax,ay,bx,by,distance,model_error,inlier,used_final", 11);
    std::vector<ExportedMatch> result;
    for (const auto &r : rows)
        result.push_back(
            {numeric<std::size_t>(r[0]),
             numeric<std::size_t>(r[1]),
             numeric<std::size_t>(r[2]),
             {{numeric<double>(r[3]), numeric<double>(r[4])}, {numeric<double>(r[5]), numeric<double>(r[6])}},
             numeric<double>(r[7]),
             numeric<double>(r[8]),
             numeric<int>(r[9]) == 1,
             numeric<int>(r[10]) == 1});
    return result;
}
struct Counts {
    std::size_t green = 0, yellow = 0, red = 0;
};
void count(Counts &c, LineAssessment a) {
    if (a == LineAssessment::Consistent)
        ++c.green;
    else if (a == LineAssessment::Borderline)
        ++c.yellow;
    else if (a == LineAssessment::Inconsistent)
        ++c.red;
}
std::string caption(std::string_view text, const Counts &c) {
    return std::string(text) + " / GREEN " + std::to_string(c.green) + " / YELLOW " +
           std::to_string(c.yellow) + " / RED " + std::to_string(c.red);
}
double percentile(std::vector<double> values, double q) {
    if (values.empty())
        return 0;
    std::sort(values.begin(), values.end());
    return values[static_cast<std::size_t>(std::ceil(q * (values.size() - 1)))];
}
std::array<double, 4> signed_geometry_residual(const Homography &h, const PointPair &point) {
    const auto inverse = inverse_reference_homography(h);
    const auto forward = [&](const Homography &m, Point2d p) {
        const auto z = m[6] * p.x + m[7] * p.y + m[8];
        return Point2d{(m[0] * p.x + m[1] * p.y + m[2]) / z, (m[3] * p.x + m[4] * p.y + m[5]) / z};
    };
    const auto a = forward(h, point.left), b = forward(inverse, point.right);
    return {a.x - point.right.x, a.y - point.right.y, b.x - point.left.x, b.y - point.left.y};
}
double central_median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const auto n = values.size();
    require(n != 0, "Empty robust fitting residuals");
    return n % 2 ? values[n / 2] : (values[n / 2 - 1] + values[n / 2]) / 2;
}
double hull(std::vector<Point2d> p, std::size_t w, std::size_t h) {
    // Independent gift-wrapping hull, not the production monotone-chain implementation.
    if (p.size() < 3)
        return 0;
    const auto first =
        std::min_element(p.begin(), p.end(),
                         [](auto a, auto b) { return std::tie(a.x, a.y) < std::tie(b.x, b.y); }) -
        p.begin();
    std::vector<Point2d> edge;
    std::size_t current = static_cast<std::size_t>(first);
    do {
        edge.push_back(p[current]);
        auto next = (current + 1) % p.size();
        for (std::size_t k = 0; k < p.size(); ++k)
            if (k != current) {
                const auto a = p[current], b = p[next], c = p[k];
                const double cross = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
                if (cross < 0 ||
                    (cross == 0 && std::hypot(c.x - a.x, c.y - a.y) > std::hypot(b.x - a.x, b.y - a.y)))
                    next = k;
            }
        current = next;
        require(edge.size() <= p.size(), "Independent hull did not close");
    } while (current != static_cast<std::size_t>(first));
    double sum = 0;
    for (std::size_t i = 0; i < edge.size(); ++i) {
        const auto a = edge[i], b = edge[(i + 1) % edge.size()];
        sum += a.x * b.y - b.x * a.y;
    }
    return std::abs(sum) / (2 * double(w) * h);
}
struct Result {
    std::string id, reason;
    bool accepted = false;
    Counts initial, final;
    std::size_t initial_count = 0, final_count = 0, stage_count = 0, final_stage = 0, grid_count = 0,
                checked_rows = 0;
    double corner_drift = 0, grid_median = 0, grid_p95 = 0, grid_max = 0, qr_difference = 0,
           photometric_error = 0, warp_error = 0;
};
double verify_registration(const fs::path &folder, const RgbImage &a, const RgbImage &b,
                           const Homography &h) {
    const auto ref =
        reference::registration_oracle(a.pixels, a.width, a.height, b.pixels, b.width, b.height, h);
    const std::array names{"alignment-checkerboard.png", "alignment-overlay.png", "alignment-difference.png",
                           "alignment-coverage.png"};
    const std::array<const std::vector<std::uint8_t> *, 4> expected{&ref.checkerboard, &ref.overlay,
                                                                    &ref.difference, &ref.coverage};
    for (std::size_t k = 0; k < names.size(); ++k) {
        const auto image = read_rgb8(folder / names[k]);
        require(image.width == b.width && image.height == b.height, "Registered diagnostic extent differs");
        for (std::size_t i = 0; i < image.pixels.size(); ++i)
            require(std::abs(int(image.pixels[i]) - (*expected[k])[i]) <= (k == 3 ? 0 : 1),
                    "Registered diagnostic pixel differs from independent oracle: " + std::string(names[k]));
    }
    const auto field = reference::read_pfm(folder / "alignment-difference.pfm");
    const double error = reference::maximum_error(field, ref.luminance_error);
    require(error <= 3e-7, "Registration float field differs from independent oracle");
    return error;
}
Result run_case(std::string id, const RgbImage &a, const RgbImage &b, const fs::path &run,
                const fs::path &output, const ReferenceHomography *truth, bool disjoint = false) {
    const auto inputs = run / "inputs" / id, folder = run / id;
    fs::create_directories(inputs);
    const auto ap = inputs / "left.png", bp = inputs / "right.png";
    write_rgb_png(ap, a);
    write_rgb_png(bp, b);
    const std::array<std::string, 4> texts{"align", ap.string(), bp.string(), folder.string()};
    const std::array<std::string_view, 4> args{texts[0], texts[1], texts[2], texts[3]};
    std::ostringstream out, err;
    require(run_align_pair(args, out, err) == 0, "Production alignment CLI failed: " + err.str());
    const auto decision = table(folder / "decision.csv", "accepted,selected_stage,stage_count,reasons", 4);
    require(decision.size() == 1, "Missing alignment decision");
    Result result;
    result.id = id;
    result.accepted = numeric<int>(decision[0][0]) == 1;
    result.final_stage = numeric<std::size_t>(decision[0][1]);
    result.stage_count = numeric<std::size_t>(decision[0][2]);
    result.reason = decision[0][3];
    const auto history =
        table(folder / "stages.csv",
              "stage,name,adopted,decision,accepted,inliers,inlier_ratio,hull_left,hull_right,median_"
              "error,p95_error,support_drift,corner_drift",
              13);
    require(history.size() == result.stage_count && result.stage_count <= 4 &&
                result.final_stage < history.size(),
            "Invalid stage history");
    const auto final_model = model(folder / "model.csv");
    require(final_model.has_value() == result.accepted, "Model exported for a refused alignment");
    const auto final = matches(folder / "matches.csv");
    result.final_count = final.size();
    require(result.accepted || final.empty(), "Refused pair exported accepted correspondences");
    std::optional<Homography> previous;
    const auto gray_a = reference::harris_luminance(a.pixels, a.width, a.height),
               gray_b = reference::harris_luminance(b.pixels, b.width, b.height);
    const auto smooth_a = reference::oriented_gaussian(gray_a, 1),
               smooth_b = reference::oriented_gaussian(gray_b, 1);
    ReferenceHomography inverse_truth{};
    if (truth)
        inverse_truth = inverse_reference_homography(*truth);
    const auto assess = [&](const ExportedMatch &m) {
        return truth ? error_assessment(reference_transfer_error(*truth, inverse_truth, m.points.left.x,
                                                                 m.points.left.y, m.points.right.x,
                                                                 m.points.right.y))
                     : (disjoint ? LineAssessment::Inconsistent : LineAssessment::Unknown);
    };
    std::vector<CorrespondenceLine> initial_lines, final_lines, error_lines;
    std::vector<PointPair> support;
    std::ofstream reference_csv(folder / "reference-evaluation.csv");
    reference_csv << std::setprecision(17) << "stage,row,used_final,reference_error_px,assessment\n";
    for (std::size_t stage = 0; stage < history.size(); ++stage) {
        const auto &summary = history[stage];
        require(numeric<std::size_t>(summary[0]) == stage, "Non-contiguous stage IDs");
        const auto rows = matches(folder / ("stage-" + std::to_string(stage) + ".csv"));
        const auto candidate = model(folder / ("stage-" + std::to_string(stage) + "-model.csv"));
        std::optional<ReferenceHomography> inverse;
        if (candidate)
            inverse = inverse_reference_homography(*candidate);
        std::size_t inliers = 0, used = 0;
        std::set<std::size_t> left_ids, right_ids;
        std::vector<double> residuals;
        std::vector<Point2d> left_points, right_points;
        if (stage == 0)
            result.initial_count = rows.size();
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto &m = rows[i];
            require(m.id == i && left_ids.insert(m.left).second && right_ids.insert(m.right).second,
                    "Stage is not one-to-one by physical feature groups");
            const auto &p = m.points.left;
            const auto &q = m.points.right;
            const double error = candidate
                                     ? reference_transfer_error(*candidate, *inverse, p.x, p.y, q.x, q.y)
                                     : std::numeric_limits<double>::infinity();
            require((std::isinf(error) && std::isinf(m.error)) || std::abs(error - m.error) <= 1e-8,
                    "Exported geometric residual differs from independent projection/inversion");
            require(m.inlier == (candidate && error <= 2.5),
                    "Inlier label differs from exported model and fixed threshold");
            require(m.used == (result.accepted && stage == result.final_stage && m.inlier),
                    "Exported final-use flag inconsistent");
            if (m.inlier) {
                ++inliers;
                residuals.push_back(error);
                left_points.push_back(p);
                right_points.push_back(q);
            }
            if (stage > 0 && summary[1] == "guided_projective") {
                require(previous.has_value(), "Guided stage has no accepted initial model");
                const auto pa = reference::canonical_oracle(smooth_a, p.x, p.y, 0);
                const auto pb = reference::projective_patch_oracle(smooth_b, *previous, p.x, p.y, q.x, q.y);
                require(pa && pb, "Guided output contains a rejected independent photometric patch");
                double squared = 0;
                for (std::size_t k = 0; k < 81; ++k) {
                    const double d = double(pa->values[k]) - (*pb)[k];
                    squared += d * d;
                }
                result.photometric_error =
                    std::max(result.photometric_error, std::abs(std::sqrt(squared) - m.distance));
                require(m.distance <= .55 && result.photometric_error <= 3e-6,
                        "Guided patch distance differs from independent sampler");
            }
            const auto assessment = assess(m);
            const CorrespondenceLine line{static_cast<std::size_t>(std::lround(p.x)),
                                          static_cast<std::size_t>(std::lround(p.y)),
                                          static_cast<std::size_t>(std::lround(q.x)),
                                          static_cast<std::size_t>(std::lround(q.y)), assessment};
            if (stage == 0) {
                initial_lines.push_back(line);
                count(result.initial, assessment);
            }
            if (m.used) {
                ++used;
                count(result.final, assessment);
                final_lines.push_back(line);
                support.push_back(m.points);
                if (assessment == LineAssessment::Borderline || assessment == LineAssessment::Inconsistent)
                    error_lines.push_back(line);
                const auto &saved = final.at(used - 1);
                require(saved.id == m.id && saved.left == m.left && saved.right == m.right &&
                            saved.points.left.x == p.x && saved.points.left.y == p.y &&
                            saved.points.right.x == q.x && saved.points.right.y == q.y &&
                            saved.distance == m.distance && saved.error == m.error && saved.inlier &&
                            saved.used,
                        "Final CSV differs from selected stage");
            }
            reference_csv << stage << ',' << i << ',' << m.used << ',';
            if (truth)
                reference_csv << reference_transfer_error(*truth, inverse_truth, p.x, p.y, q.x, q.y);
            else
                reference_csv << "inf";
            reference_csv << ',' << static_cast<int>(assessment) << '\n';
            ++result.checked_rows;
        }
        if (summary[1] == "robust_geometric") {
            const auto stem = "stage-" + std::to_string(stage);
            const auto inherited = table(folder / (stem + "-inherits.csv"), "parent_stage", 1);
            require(inherited.size() == 1, "Robust stage has no unique parent");
            const auto parent = numeric<std::size_t>(inherited[0][0]);
            require(parent < stage, "Robust stage provenance is cyclic");
            const auto frozen_rows = matches(folder / ("stage-" + std::to_string(parent) + ".csv"));
            const auto parent_model = model(folder / ("stage-" + std::to_string(parent) + "-model.csv"));
            require(parent_model && candidate, "Robust fitting has no original and proposed models");
            require(frozen_rows.size() == rows.size(), "Robust stage dropped original correspondences");
            const auto checks = table(folder / (stem + "-frozen-robust.csv"),
                                      "stage_match,before_error,after_error,positive_weight", 4);
            const auto fit = table(folder / (stem + "-fit.csv"), "noise_scale,cost_before,cost_after", 3);
            require(fit.size() == 1, "Robust stage lost frozen objective values");
            std::vector<double> deviations;
            for (const auto &point : frozen_rows)
                if (point.inlier) {
                    const auto residual = signed_geometry_residual(*parent_model, point.points);
                    deviations.insert(deviations.end(), residual.begin(), residual.end());
                }
            const auto centre = central_median(deviations);
            for (auto &v : deviations)
                v = std::abs(v - centre);
            const auto noise = std::max(1e-6, 1.482602218505602 * central_median(deviations));
            require(std::abs(noise - numeric<double>(fit[0][0])) < 1e-8,
                    "Robust fit changed the frozen MAD scale");
            double before_cost = 0, after_cost = 0;
            std::size_t selected = 0;
            for (std::size_t i = 0; i < rows.size(); ++i) {
                const auto &p = frozen_rows[i], &q = rows[i];
                require(p.id == q.id && p.left == q.left && p.right == q.right &&
                            p.points.left.x == q.points.left.x && p.points.left.y == q.points.left.y &&
                            p.points.right.x == q.points.right.x && p.points.right.y == q.points.right.y &&
                            p.distance == q.distance,
                        "Robust fitting moved or substituted an original measurement");
                if (p.inlier) {
                    const auto before = signed_geometry_residual(*parent_model, p.points);
                    const auto after = signed_geometry_residual(*candidate, p.points);
                    const auto squared = [](const auto &residual) {
                        double sum = 0;
                        for (auto v : residual)
                            sum += v * v;
                        return sum / 2;
                    };
                    const auto weight = 1 / (1 + squared(after) / (noise * noise));
                    before_cost += noise * noise * std::log1p(squared(before) / (noise * noise));
                    after_cost += noise * noise * std::log1p(squared(after) / (noise * noise));
                    require(selected < checks.size() && numeric<std::size_t>(checks[selected][0]) == i &&
                                std::abs(numeric<double>(checks[selected][1]) - p.error) < 1e-8 &&
                                std::abs(numeric<double>(checks[selected][2]) - q.error) < 1e-8 &&
                                numeric<double>(checks[selected][3]) > 0 &&
                                numeric<double>(checks[selected][3]) <= 1,
                            "Frozen robust observations or positive weights were lost");
                    require(std::abs(weight - numeric<double>(checks[selected][3])) < 1e-8,
                            "Robust weight differs from the independently reconstructed geometric objective");
                    ++selected;
                }
            }
            require(selected == checks.size(), "Robust stage injected extra fitting points");
            require(std::abs(before_cost - numeric<double>(fit[0][1])) < 1e-7 * std::max(1., before_cost) &&
                        std::abs(after_cost - numeric<double>(fit[0][2])) < 1e-7 * std::max(1., after_cost) &&
                        after_cost <= before_cost + 1e-12 * std::max(1., before_cost) &&
                        (numeric<int>(summary[2]) != 1 || after_cost < before_cost),
                    "Robust cost reduction failed independent verification on the entire frozen set");
        }
        require(inliers == numeric<std::size_t>(summary[5]), "Stage inlier count differs from mask");
        if (stage == result.final_stage)
            require(used == final.size(), "Final accepted count differs");
        if (!rows.empty())
            require(std::abs(double(inliers) / rows.size() - numeric<double>(summary[6])) <= 1e-14,
                    "Inlier ratio differs");
        if (inliers >= 3)
            require(std::abs(hull(left_points, a.width, a.height) - numeric<double>(summary[7])) <= 1e-12 &&
                        std::abs(hull(right_points, b.width, b.height) - numeric<double>(summary[8])) <=
                            1e-12,
                    "Hull coverage differs from independent gift wrapping");
        if (inliers > 0)
            require(std::abs(percentile(residuals, .5) - numeric<double>(summary[9])) <= 1e-8 &&
                        std::abs(percentile(residuals, .95) - numeric<double>(summary[10])) <= 1e-8,
                    "Residual distribution differs");
        if (numeric<int>(summary[2]) == 1)
            previous = candidate;
    }
    require(result.final.red == 0, "Geometry kept a reference-inconsistent outlier");
    reference_csv.flush();
    require(bool(reference_csv), "Cannot write reference evaluation CSV");
    if (result.accepted) {
        require(!support.empty() &&
                    final_model ==
                        model(folder / ("stage-" + std::to_string(result.final_stage) + "-model.csv")),
                "Final model differs from adopted stage");
        const auto &summary = history[result.final_stage];
        result.corner_drift = numeric<double>(summary[12]);
        require(numeric<int>(summary[4]) == 1 && support.size() >= 8 && numeric<double>(summary[6]) >= .35 &&
                    std::min(numeric<double>(summary[7]), numeric<double>(summary[8])) >= .01 &&
                    numeric<double>(summary[11]) <= 4 && result.corner_drift <= 8,
                "Accepted result violates a mandatory sufficiency/stability gate");
        std::vector<reference::PlanarPair> qp;
        for (const auto &p : support)
            qp.push_back({p.left.x, p.left.y, p.right.x, p.right.y});
        const auto oracle = reference::qr_homography(qp);
        const auto refit = fit_homography(support);
        require(oracle && refit, "Independent support refit failed");
        for (const auto &p : support) {
            const auto x = *project(*oracle, p.left), y = *project(*refit, p.left);
            result.qr_difference = std::max(result.qr_difference, std::hypot(x.x - y.x, x.y - y.y));
        }
        require(result.qr_difference <= .1,
                "Homogeneous DLT differs excessively from independent inhomogeneous QR refit");
        result.warp_error = verify_registration(folder, a, b, *final_model);
        if (truth) {
            std::vector<double> errors;
            const auto inverse = inverse_reference_homography(*final_model);
            for (int y = 0; y < 12; ++y)
                for (int x = 0; x < 16; ++x) {
                    const Point2d p{(x + .5) * a.width / 16, (y + .5) * a.height / 12};
                    const auto q = *project(*truth, p);
                    if (q.x < 20 || q.y < 20 || q.x >= b.width - 20 || q.y >= b.height - 20)
                        continue;
                    if (std::ranges::any_of(support, [&](const auto &s) {
                            return std::hypot(p.x - s.left.x, p.y - s.left.y) < 3;
                        }))
                        continue;
                    errors.push_back(reference_transfer_error(*final_model, inverse, p.x, p.y, q.x, q.y));
                }
            result.grid_count = errors.size();
            result.grid_median = percentile(errors, .5);
            result.grid_p95 = percentile(errors, .95);
            result.grid_max = percentile(errors, 1);
            std::cout << id << " independent grid p95=" << result.grid_p95 << " max=" << result.grid_max
                      << " points=" << result.grid_count << " limit=3" << std::endl;
            require(result.grid_count >= 15 && result.grid_p95 <= 3,
                    "Estimated model inaccurate on held-out overlap grid");
        }
        fs::copy_file(folder / "alignment-checkerboard.png", output / (id + "-registration.png"),
                      fs::copy_options::overwrite_existing);
        fs::copy_file(folder / "alignment-coverage.png", output / (id + "-coverage.png"),
                      fs::copy_options::overwrite_existing);
        fs::copy_file(folder / "alignment-difference.png", output / (id + "-difference.png"),
                      fs::copy_options::overwrite_existing);
    } else
        require(!fs::exists(folder / "alignment-checkerboard.png"),
                "Refused alignment left a success-looking registration image");
    write_rgb_png(folder / "initial-reference.png", correspondence_image(a, b, initial_lines));
    write_rgb_png(folder / "final-reference.png", correspondence_image(a, b, final_lines));
    write_rgb_png(folder / "errors-reference.png", correspondence_image(a, b, error_lines));
    constexpr std::string_view note =
        "OWN DLT + RANSAC + IMAGE-DRIVEN GUIDED PATCHES / NO REFERENCE IN THE ALGORITHM";
    const std::string subtitle =
        "REFERENCE COLOURS ONLY / ALL LINKS SHOWN / " + std::string(result.accepted ? "ACCEPTED" : "REFUSED");
    render_match_sheet(
        output / (id + "-comparison.png"),
        std::array{
            MatchEvidencePanel{caption("BEFORE GEOMETRY", result.initial), folder / "initial-reference.png"},
            MatchEvidencePanel{caption("AFTER GEOMETRY AND BOUNDED REFINEMENT", result.final),
                               folder / "final-reference.png"}},
        "VERIFIED ALIGNMENT / " + id, subtitle, note);
    render_match_sheet(output / (id + "-matches.png"),
                       std::array{MatchEvidencePanel{caption("FINAL MODEL INLIERS", result.final),
                                                     folder / "final-reference.png"}},
                       "VERIFIED ALIGNMENT / " + id, subtitle, note);
    render_match_sheet(output / (id + "-errors-only.png"),
                       std::array{MatchEvidencePanel{"ALL FINAL YELLOW/RED LINKS / COUNT " +
                                                         std::to_string(error_lines.size()),
                                                     folder / "errors-reference.png"}},
                       "VERIFIED ALIGNMENT / ERROR-ONLY / " + id, subtitle, note);
    // Confirm refusal to reuse a nonempty output, without modifying existing evidence.
    std::ostringstream retry_out, retry_err;
    const auto prior_hash = file_sha256(folder / "metrics.json");
    require(run_align_pair(args, retry_out, retry_err) == 2 &&
                file_sha256(folder / "metrics.json") == prior_hash,
            "CLI reused/stomped a previous evidence directory");
    std::cout << id << ": " << result.initial_count << " -> " << result.final_count
              << " accepted=" << result.accepted << " final green/yellow/red " << result.final.green << '/'
              << result.final.yellow << '/' << result.final.red << " grid p95=" << result.grid_p95
              << " corner drift=" << result.corner_drift << std::endl;
    return result;
}
RgbImage crop(const RgbImage &image, std::size_t x0, std::size_t y0, std::size_t w, std::size_t h) {
    RgbImage out{w, h, std::vector<std::uint8_t>(3 * w * h)};
    for (std::size_t y = 0; y < h; ++y)
        std::copy_n(image.pixels.begin() + 3 * ((y + y0) * image.width + x0), 3 * w,
                    out.pixels.begin() + 3 * y * w);
    return out;
}
RgbImage rotate(const RgbImage &image) {
    RgbImage out{image.height, image.width, std::vector<std::uint8_t>(image.pixels.size())};
    for (std::size_t y = 0; y < image.height; ++y)
        for (std::size_t x = 0; x < image.width; ++x)
            for (std::size_t c = 0; c < 3; ++c)
                out.pixels[3 * (x * out.width + image.height - 1 - y) + c] =
                    image.pixels[3 * (y * image.width + x) + c];
    return out;
}
RgbImage half(const RgbImage &image) {
    RgbImage out{image.width / 2, image.height / 2,
                 std::vector<std::uint8_t>(3 * (image.width / 2) * (image.height / 2))};
    for (std::size_t c = 0; c < 3; ++c) {
        FloatImage channel(image.width, image.height);
        for (std::size_t i = 0; i < channel.pixels().size(); ++i)
            channel.pixels()[i] = srgb_to_linear(image.pixels[3 * i + c] / 255.0);
        const auto small = oriented_pyramid_level(channel, 2);
        for (std::size_t i = 0; i < small.pixels().size(); ++i)
            out.pixels[3 * i + c] =
                static_cast<std::uint8_t>(std::lround(255 * linear_to_srgb(small.pixels()[i])));
    }
    return out;
}
void run(const fs::path &data, const fs::path &pairs, const fs::path &output, bool only_real,
         const fs::path &executable) {
    fs::create_directories(output);
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto root = output / ("run-" + std::to_string(stamp));
    require(fs::create_directory(root), "Cannot allocate fresh verifier run directory");
    {
        std::ofstream initial(output / "verification.json");
        initial << "{\"status\":\"running\"}\n";
    }
    std::vector<Result> results;
    if (!only_real) {
        for (const auto &f : fixtures)
            require(file_sha256(data / f.name) == f.sha256, "Original photo checksum mismatch");
        const auto coffee = read_rgb8(data / "coffee.png");
        const auto a = crop(coffee, 0, 0, 460, 380);
        auto b = crop(coffee, 120, 20, 460, 380);
        const ReferenceHomography shift{1, 0, -120, 0, 1, -20, 0, 0, 1}, identity{1, 0, 0, 0, 1, 0, 0, 0, 1};
        results.push_back(run_case("controlled-overlap", a, b, root, output, &shift));
        require(results.back().accepted && results.back().final.green >= 20, "Overlap failed to align");
        for (auto &v : b.pixels)
            v = static_cast<std::uint8_t>(
                std::lround(255 * linear_to_srgb(.6 * srgb_to_linear(v / 255.0) + .04)));
        results.push_back(run_case("controlled-exposure", a, b, root, output, &shift));
        require(results.back().accepted && results.back().final.green >= 20,
                "Exposure control failed to align");
        results.push_back(run_case("unrelated-scenes", coffee, read_rgb8(data / "camera.png"), root, output,
                                   nullptr, true));
        require(!results.back().accepted && results.back().final_count == 0,
                "Unrelated scenes were accepted");
        RgbImage checker{192, 192, std::vector<std::uint8_t>(192 * 192 * 3)};
        for (std::size_t y = 0; y < 192; ++y)
            for (std::size_t x = 0; x < 192; ++x)
                for (std::size_t c = 0; c < 3; ++c)
                    checker.pixels[3 * (y * 192 + x) + c] = (x / 32 + y / 32) % 2 ? 220 : 32;
        results.push_back(run_case("repeated-pattern", checker, checker, root, output, &identity));
        require(!results.back().accepted, "Ambiguous checker accepted");
        const ReferenceHomography rotation{0, -1, double(coffee.height - 1), 1, 0, 0, 0, 0, 1};
        results.push_back(
            run_case("controlled-rotation-90", coffee, rotate(coffee), root, output, &rotation));
        require(results.back().accepted && results.back().final.green >= 30, "Rotation failed to align");
        const ReferenceHomography scale{.5, 0, -.25, 0, .5, -.25, 0, 0, 1};
        results.push_back(run_case("controlled-scale-half", coffee, half(coffee), root, output, &scale));
        require(results.back().accepted && results.back().final.green >= 8, "Scaling failed to align");
    }
    if (!pairs.empty())
        for (const auto &p : pair_fixtures) {
            require(file_sha256(pairs / p.left) == p.left_hash &&
                        file_sha256(pairs / p.right) == p.right_hash &&
                        file_sha256(pairs / p.homography) == p.homography_hash,
                    "Real pair checksum mismatch");
            const auto h = read_reference_homography(pairs / p.homography);
            results.push_back(run_case(std::string(p.id), read_ppm(pairs / p.left), read_ppm(pairs / p.right),
                                       root, output, &h));
            require(results.back().accepted && results.back().final.green >= 30,
                    "Real overlapping frames failed to align");
        }
    require(!results.empty(), "No verification cases");
    std::ofstream json(output / "verification.json");
    json << std::setprecision(17)
         << "{\n\"status\":\"passed\",\"stage\":\"geometry_and_adaptive_alignment\",\"implementation\":\"C++"
            "20\",\n"
         << "\"compiler\":\"" << PANORAMA_VERIFIER_COMPILER << "\",\"build\":\"" << PANORAMA_VERIFIER_BUILD
         << "\",\n"
         << "\"verifier_sha256\":\"" << file_sha256(executable) << "\",\"run_directory\":\""
         << root.filename().string() << "\",\n"
         << "\"geometry_source_sha256\":\"" << file_sha256(fs::path(PANORAMA_SOURCE_DIR) / "src/geometry.cpp")
         << "\",\n"
         << "\"reference_geometry_used_in_algorithm\":false,\"confidence_is_calibrated_probability\":false,\n"
         << "\"fixed_gates\":{\"ransac_max_symmetric_error_px\":2.5,\"min_inliers\":8,\"min_ratio\":0.35,"
            "\"min_hull_"
            "fraction\":0.01,"
            "\"max_support_drift_px\":4,\"max_corner_drift_px\":8,\"guided_rounds_limit\":2},\n"
         << "\"independent_checks\":\"all exported residuals and masks; gift-wrapping hulls; Householder QR "
            "vs fresh "
            "DLT refit; "
            "guided patch distances; complete registered diagnostic pixels; untouched overlap "
            "grid\",\n\"cases\":[\n";
    for (std::size_t i = 0; i < results.size(); ++i) {
        const auto &r = results[i];
        json << (i ? ",\n" : "") << "{\"id\":\"" << r.id
             << "\",\"accepted\":" << (r.accepted ? "true" : "false") << ",\"reason\":\"" << r.reason
             << "\",\"initial_matches\":" << r.initial_count << ",\"final_matches\":" << r.final_count
             << ",\"initial_green\":" << r.initial.green << ",\"initial_yellow\":" << r.initial.yellow
             << ",\"initial_red\":" << r.initial.red << ",\"final_green\":" << r.final.green
             << ",\"final_yellow\":" << r.final.yellow << ",\"final_red\":" << r.final.red
             << ",\"stage_count\":" << r.stage_count << ",\"final_stage\":" << r.final_stage
             << ",\"corner_drift_p95\":" << r.corner_drift << ",\"untouched_grid_points\":" << r.grid_count
             << ",\"grid_median_px\":" << r.grid_median << ",\"grid_p95_px\":" << r.grid_p95
             << ",\"grid_max_px\":" << r.grid_max << ",\"maximum_qr_dlt_difference_px\":" << r.qr_difference
             << ",\"maximum_guided_distance_error\":" << r.photometric_error
             << ",\"maximum_warp_float_error\":" << r.warp_error
             << ",\"checked_stage_rows\":" << r.checked_rows << '}';
    }
    json << "\n],\n\"dataset_manifest\":" << pair_manifest << "}\n";
    json.flush();
    require(bool(json), "Cannot write alignment verification report");
    std::cout << "Alignment verification PASSED: " << results.size() << " end-to-end cases\n";
}
} // namespace
int main(int argc, char **argv) {
    try {
        fs::path data, pairs, output;
        bool only_real = false;
        for (int i = 1; i < argc; ++i) {
            const std::string_view option = argv[i];
            if (option == "--only-real") {
                only_real = true;
                continue;
            }
            if (i + 1 >= argc)
                throw std::invalid_argument("Missing option value");
            if (option == "--data")
                data = argv[++i];
            else if (option == "--pairs")
                pairs = argv[++i];
            else if (option == "--output")
                output = argv[++i];
            else
                throw std::invalid_argument("Unknown verifier option");
        }
        if (output.empty() || (!only_real && data.empty()) || (only_real && pairs.empty()))
            throw std::invalid_argument("Usage: panorama_verify_alignment --data REAL_DIR [--pairs PAIR_DIR] "
                                        "--output DIR [--only-real]");
        output = fs::weakly_canonical(fs::absolute(output));
        for (const auto &p : {data, pairs})
            if (!p.empty()) {
                const auto relative = output.lexically_relative(fs::canonical(p));
                require(!relative.empty() && *relative.begin() == "..", "Output must be outside source data");
            }
        run(data, pairs, output, only_real, fs::canonical(argv[0]));
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "panorama_verify_alignment: " << e.what() << '\n';
        return 1;
    }
}
