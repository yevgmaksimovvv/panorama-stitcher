#pragma once
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/series_composition.hpp"
#include "reference_deformed_geometry.hpp"
#include <fstream>
#include <iomanip>

namespace verification::compact_composition {
inline void run(const std::filesystem::path &root, std::span<const panorama::RgbImage> images,
                const panorama::SeriesPipelineResult &geometry, const panorama::SeriesPhotometry &photometry,
                std::span<const std::optional<panorama::LocalDeformation>> fields,
                const std::vector<std::optional<reference_deformation::Field>> &independent_fields,
                bool field_coefficients_updated = false) {
    using namespace panorama;
    using native_io::require;
    SeriesCompositionConfig config;
    config.pixel_support = PixelSupport::complete_pixels;
    config.subpixel_bridge_evidence = true;
    config.prove_coverage_gaps = true;
    config.feather_radius = 0;
    config.convex_handoff_repair = true;
    const auto result = compose_series(images, geometry, photometry, config, fields);
    require(result.surface.kind == SeriesSurfaceKind::planar,
            "Compact original-RGB oracle requires an explicit planar chart");
    {
        std::ofstream core(root / "composition-constraint-core.csv");
        core << "a_x,a_y,a_width,a_height,b_x,b_y,b_width,b_height,a_sources,b_sources";
        for (std::size_t s = 0; s < images.size(); ++s)
            core << ",allowed_to_" << s;
        core << '\n';
        for (const auto &edge : result.atlas_constraint_core) {
            bool first = true;
            for (const auto &cell : {edge.first_cell, edge.second_cell})
                for (auto value : cell) {
                    core << (first ? "" : ",") << value;
                    first = false;
                }
            core << ',' << edge.first_sources << ',' << edge.second_sources;
            for (std::size_t s = 0; s < images.size(); ++s)
                core << ',' << edge.allowed_target[s];
            core << '\n';
        }
        native_io::finish(core);
        std::ofstream steps(root / "composition-atlas-refinement.csv");
        steps << "attempt,nodes,core_nodes,core_edges,maximum_core_cell_side,status\n";
        for (const auto &step : result.atlas_refinement_log)
            steps << step.attempt << ',' << step.nodes << ',' << step.core_nodes << ',' << step.core_edges
                  << ',' << step.maximum_core_cell_side << ',' << step.status << '\n';
        native_io::finish(steps);
        std::ofstream joint(root / "composition-joint-trials.csv");
        joint << "pixels,existing_pixels,outer_rounds,links,iterations,changed_pixels,maximum_excess,outer_"
                 "status,status\n";
        joint << std::setprecision(17);
        for (const auto &trial : result.joint_handoff_trials)
            joint << trial.pixels << ',' << trial.existing_pixels << ',' << trial.outer_rounds << ','
                  << trial.links << ',' << trial.iterations << ',' << trial.changed_pixels << ','
                  << trial.maximum_excess << ',' << trial.outer_status << ',' << trial.status << '\n';
        native_io::finish(joint);
    }
    std::size_t checked = 0, coverage_checked = 0;
    double maximum_float_error = 0;
    int maximum_code_error = 0;
    std::size_t checked_subpixel = 0;
    double maximum_subpixel_error = 0;
    std::size_t checked_gap_sources = 0;
    if (!result.linear_rgb.empty()) {
        using Matrix = std::array<long double, 9>;
        using Point = reference_deformation::Point;
        std::vector<Matrix> inverse;
        for (const auto &h : geometry.diagnostic_poses)
            inverse.push_back(
                {h[4] * h[8] - h[5] * h[7], h[2] * h[7] - h[1] * h[8], h[1] * h[5] - h[2] * h[4],
                 h[5] * h[6] - h[3] * h[8], h[0] * h[8] - h[2] * h[6], h[2] * h[3] - h[0] * h[5],
                 h[3] * h[7] - h[4] * h[6], h[1] * h[6] - h[0] * h[7], h[0] * h[4] - h[1] * h[3]});
        std::array<long double, 256> lut{};
        for (unsigned i = 0; i < 256; ++i) {
            const auto c = i / 255.L;
            lut[i] = c <= .04045L ? c / 12.92L : std::pow((c + .055L) / 1.055L, 2.4L);
        }
        const auto sample = [&](std::size_t source,
                                Point world) -> std::optional<std::array<long double, 3>> {
            const auto &image = images[source];
            const auto &h = inverse[source];
            const auto z = h[6] * world[0] + h[7] * world[1] + h[8];
            if (std::abs(z) < 1e-20L)
                return {};
            const Point mapped{(h[0] * world[0] + h[1] * world[1] + h[2]) / z,
                               (h[3] * world[0] + h[4] * world[1] + h[5]) / z};
            auto p =
                reference_deformation::inverse(independent_fields[source], image.width, image.height, mapped);
            if (p[0] < -.5L || p[1] < -.5L || p[0] > image.width - .5L || p[1] > image.height - .5L)
                return {};
            p[0] = std::clamp(p[0], 0.L, static_cast<long double>(image.width - 1));
            p[1] = std::clamp(p[1], 0.L, static_cast<long double>(image.height - 1));
            const auto x = std::size_t(p[0]), y = std::size_t(p[1]);
            std::array<long double, 3> colour{};
            for (unsigned c = 0; c < 3; ++c) {
                for (unsigned dy = 0; dy < 2; ++dy)
                    for (unsigned dx = 0; dx < 2; ++dx)
                        colour[c] += (dx ? p[0] - x : 1 - (p[0] - x)) * (dy ? p[1] - y : 1 - (p[1] - y)) *
                                     lut[image.pixels[3 * (std::min(y + dy, image.height - 1) * image.width +
                                                           std::min(x + dx, image.width - 1)) +
                                                      c]];
                colour[c] =
                    photometry.frames[source].map.gain[c] * colour[c] + photometry.frames[source].map.bias[c];
            }
            return colour;
        };
        const auto area = result.panorama.width * result.panorama.height;
        require(result.linear_rgb.size() == area && result.source_index.size() == area &&
                    result.coverage.pixels.size() == 3 * area,
                "Compact composition lost floating RGB, coverage or provenance");
        std::vector<const SeriesBlendPixel *> blends(area, nullptr);
        for (const auto &blend : result.blends) {
            require(blend.pixel < area && !blends[blend.pixel] && !blend.radiometric_band,
                    "Compact oracle cannot silently ignore duplicate or band-domain blends");
            blends[blend.pixel] = &blend;
        }
        for (const auto &blend : result.convex_handoffs) {
            require(blend.pixel < area && !blends[blend.pixel] && !blend.radiometric_band,
                    "Convex fusion has duplicate or unaccounted source provenance");
            blends[blend.pixel] = &blend;
            require(result.review_risk.size() == area && (result.review_risk[blend.pixel] & 16),
                    "A calibrated mixed pixel omitted its mandatory source-risk flag");
        }
        for (std::size_t p = 0; p < area; ++p) {
            const Point world{static_cast<long double>(result.origin_x) + p % result.panorama.width,
                              static_cast<long double>(result.origin_y) + p / result.panorama.width};
            std::array<std::optional<std::array<long double, 3>>, 15> originals;
            bool observed = false;
            for (std::size_t s = 0; s < images.size(); ++s) {
                originals[s] = sample(s, world);
                observed |= bool(originals[s]);
            }
            require(observed == bool(result.coverage.pixels[3 * p]),
                    "Composition coverage differs from independent complete original footprints");
            ++coverage_checked;
            if (!observed) {
                require(result.source_index[p] == 255, "Unobserved pixel claims an original source");
                continue;
            }
            const auto source = result.source_index[p];
            require(source < images.size() && originals[source],
                    "Composition primary pixel is not observed in its original image");
            std::array<long double, 3> expected = *originals[source];
            if (blends[p]) {
                expected = {};
                long double sum = 0;
                for (std::size_t s = 0; s < 15; ++s) {
                    const auto weight = blends[p]->weights[s];
                    require(std::isfinite(weight) && weight >= 0,
                            "Composition has invalid original-source blend weights");
                    if (!weight)
                        continue;
                    require(s < images.size() && originals[s],
                            "Blended source is not independently available");
                    sum += weight;
                    for (unsigned c = 0; c < 3; ++c)
                        expected[c] += weight * (*originals[s])[c];
                }
                require(std::abs(sum - 1) < 1e-6L, "Composition blend weights do not sum to one");
            }
            for (unsigned c = 0; c < 3; ++c) {
                maximum_float_error =
                    std::max(maximum_float_error, double(std::abs(expected[c] - result.linear_rgb[p][c])));
                const auto value = std::clamp(expected[c], 0.L, 1.L);
                const auto code = int(
                    std::llround(255 * (value <= .0031308L ? 12.92L * value
                                                           : 1.055L * std::pow(value, 1 / 2.4L) - .055L)));
                maximum_code_error =
                    std::max(maximum_code_error, std::abs(code - int(result.panorama.pixels[3 * p + c])));
                ++checked;
            }
        }
        require(maximum_float_error <= 2e-6 && maximum_code_error <= 1,
                "Composition RGB differs from independent original samples and weights");
        for (const auto &seam : result.subpixel_seams) {
            require(seam.first < area && seam.second < area && seam.first_source < images.size() &&
                        seam.second_source < images.size() && seam.observation.observed,
                    "Subpixel seam has invalid original provenance");
            const Point p{static_cast<long double>(result.origin_x) + seam.first % result.panorama.width,
                          static_cast<long double>(result.origin_y) + seam.first / result.panorama.width},
                q{static_cast<long double>(result.origin_x) + seam.second % result.panorama.width,
                  static_cast<long double>(result.origin_y) + seam.second / result.panorama.width};
            const auto ap = sample(seam.first_source, p), bq = sample(seam.second_source, q);
            require(ap && bq, "Original subpixel seam endpoints disappeared");
            bool found = false;
            std::size_t queries = 0;
            for (unsigned level = 1; level <= 6 && !found; ++level) {
                const unsigned denominator = 1U << level;
                for (unsigned numerator = 1; numerator < denominator; numerator += 2) {
                    const auto fraction = static_cast<long double>(numerator) / denominator;
                    const Point at{p[0] + fraction * (q[0] - p[0]), p[1] + fraction * (q[1] - p[1])};
                    ++queries;
                    const auto a = sample(seam.first_source, at), b = sample(seam.second_source, at);
                    if (!a || !b)
                        continue;
                    require(double(fraction) == seam.observation.fraction &&
                                queries == seam.observation.queries,
                            "Subpixel handoff was selected using RGB instead of first geometric support");
                    const std::array<std::array<long double, 3>, 4> colours{*ap, *a, *b, *bq};
                    long double excess = 0, mismatch = 0;
                    for (unsigned c = 0; c < 3; ++c) {
                        const auto contrast = std::abs((*ap)[c] - (*a)[c]) + std::abs((*b)[c] - (*bq)[c]);
                        require(std::abs(contrast - seam.observation.native_contrast[c]) < 2e-6L,
                                "Subpixel native contrast differs from original RGB");
                        excess = std::max(excess, std::abs((*ap)[c] - (*bq)[c]) - contrast);
                        mismatch = std::max(mismatch, std::abs((*a)[c] - (*b)[c]));
                        for (unsigned k = 0; k < 4; ++k)
                            maximum_subpixel_error =
                                std::max(maximum_subpixel_error,
                                         double(std::abs(colours[k][c] - seam.observation.colours[k][c])));
                    }
                    require(maximum_subpixel_error < 2e-6 &&
                                std::abs(excess - seam.observation.excess) < 2e-6L &&
                                std::abs(mismatch - seam.observation.mismatch) < 2e-6L,
                            "Subpixel seam arithmetic disagrees with independent original observations");
                    found = true;
                    break;
                }
            }
            require(found, "Claimed subpixel overlap is not independently observed");
            ++checked_subpixel;
        }
        for (const auto &gap : result.coverage_gaps) {
            require(gap.proof.proved && gap.first < area && gap.second < area && gap.proof.begin >= 0 &&
                        gap.proof.end <= 1 && gap.proof.end > gap.proof.begin &&
                        gap.proof.sources.size() == images.size(),
                    "Malformed estimated coverage gap");
            const long double x = static_cast<long double>(result.origin_x) +
                                  gap.first % result.panorama.width,
                              y = static_cast<long double>(result.origin_y) +
                                  gap.first / result.panorama.width,
                              dx = static_cast<long double>(gap.second % result.panorama.width) -
                                   gap.first % result.panorama.width,
                              dy = static_cast<long double>(gap.second / result.panorama.width) -
                                   gap.first / result.panorama.width,
                              a = gap.proof.begin, b = gap.proof.end;
            require(std::abs(dx) + std::abs(dy) == 1, "Coverage gap endpoints are not adjacent");
            for (std::size_t s = 0; s < images.size(); ++s) {
                const auto &h = inverse[s];
                const auto &image = images[s];
                const auto nx = h[0] * x + h[1] * y + h[2], ny = h[3] * x + h[4] * y + h[5],
                           d = h[6] * x + h[7] * y + h[8], sx = h[0] * dx + h[1] * dy,
                           sy = h[3] * dx + h[4] * dy, sd = h[6] * dx + h[7] * dy;
                const auto da = d + a * sd, db = d + b * sd;
                require(da * db > 0, "Gap interval crosses a projective horizon");
                std::array<long double, 4> bounds{};
                if (!independent_fields[s]) {
                    const auto u1 = ((nx + a * sx) / da + .5L) / image.width,
                               u2 = ((nx + b * sx) / db + .5L) / image.width,
                               v1 = ((ny + a * sy) / da + .5L) / image.height,
                               v2 = ((ny + b * sy) / db + .5L) / image.height;
                    bounds = {std::min(u1, u2) - 1e-11L, std::max(u1, u2) + 1e-11L, std::min(v1, v2) - 1e-11L,
                              std::max(v1, v2) + 1e-11L};
                } else {
                    const auto &field = *independent_fields[s];
                    const auto t = (a + b) / 2, z = d + t * sd;
                    const auto centre = field.inverse(
                        {((nx + t * sx) / z + .5L) / image.width, ((ny + t * sy) / z + .5L) / image.height},
                        1e-14L);
                    const auto denominator = std::min(std::abs(da), std::abs(db));
                    const auto speed =
                        std::hypot((sx * d - nx * sd) / image.width, (sy * d - ny * sd) / image.height) /
                        (denominator * denominator);
                    const auto inverse_norm=field.contraction<1?1/(1-field.contraction):field.inverse_norm;
                    const auto radius = speed * (b - a) * inverse_norm / 2 + 1e-11L;
                    bounds = {centre[0] - radius, centre[0] + radius, centre[1] - radius, centre[1] + radius};
                }
                const auto side = gap.proof.sources[s].outside_side;
                require(side == 0   ? bounds[1] < 0
                        : side == 1 ? bounds[0] >= 1
                        : side == 2 ? bounds[3] < 0
                        : side == 3 ? bounds[2] >= 1
                                    : false,
                        "Independent analytic original-footprint enclosure refuted a no-data interval");
                ++checked_gap_sources;
            }
            require(result.review_risk.size() == area && (result.review_risk[gap.first] & 64) &&
                        (result.review_risk[gap.second] & 64),
                    "Estimated gap omitted its mandatory uncertainty mask");
        }
        write_coverage_png(root / "composition-candidate.png", result.panorama, result.coverage);
        write_rgb_png(root / "composition-seams.png", result.seam_overlay);
        {
            std::ofstream weights(root / "convex-original-weights.csv");
            weights << std::setprecision(17) << "pixel";
            for (std::size_t s = 0; s < images.size(); ++s)
                weights << ",source_" << s;
            weights << '\n';
            for (const auto &blend : result.convex_handoffs) {
                weights << blend.pixel;
                for (std::size_t s = 0; s < images.size(); ++s)
                    weights << ',' << blend.weights[s];
                weights << '\n';
            }
            native_io::finish(weights);
        }
        using namespace detail::raster;
        Canvas sheet(1680, 1480);
        sheet.rectangle(0, 0, 1680, 102, ink);
        sheet.text(24, 20, "CALIBRATED SERIES / OWN C++ / ALL ORIGINAL VIEWS RETAINED", 3, white);
        sheet.text(24, 64,
                   !result.coverage_gaps.empty()
                       ? "ESTIMATED NO-DATA GAP / MARKED COMPONENTS / NOT A CERTIFIED JOIN"
                   : result.seam_supported ? "SEAM GATES PASSED / NATIVE GEOMETRY IS NOT CERTIFIED"
                                           : "SEAM GATES REFUSED / DIAGNOSTIC CANDIDATE ONLY",
                   2, white);
        sheet.fit(result.panorama, 40, 130, 1600, 1240);
        auto display_status = std::string(result.status);
        std::replace(display_status.begin(), display_status.end(), '_', ' ');
        sheet.text(24, 1400, "STATUS / " + display_status, 2);
        sheet.text(24, 1432,
                   "CONFLICT SEAMS " + std::to_string(result.conflicting_seam_edges) + " / UNKNOWN " +
                       std::to_string(result.unknown_seam_edges) + " / COVERED " +
                       std::to_string(result.covered_pixels),
                   2);
        sheet.save(root / "composition-review.png");
        if (!result.review_risk.empty()) {
            auto overlay = result.panorama;
            for (std::size_t p = 0; p < area; ++p)
                if (result.review_risk[p] & 64) {
                    const auto x = p % overlay.width, y = p / overlay.width;
                    for (long long dy = -3; dy <= 3; ++dy)
                        for (long long dx = -3; dx <= 3; ++dx) {
                            const auto xx = static_cast<long long>(x) + dx,
                                       yy = static_cast<long long>(y) + dy;
                            if (xx >= 0 && yy >= 0 && xx < static_cast<long long>(overlay.width) &&
                                yy < static_cast<long long>(overlay.height)) {
                                const auto i = 3 * (std::size_t(yy) * overlay.width + std::size_t(xx));
                                overlay.pixels[i] = 255;
                                overlay.pixels[i + 1] = 0;
                                overlay.pixels[i + 2] = 255;
                            }
                        }
                }
            write_rgb_png(root / "estimated-gap-markers.png", overlay);
        }
    }
    std::ofstream json(root / "composition-verification.json");
    json << std::setprecision(17) << "{\"status\":\"" << result.status
         << "\",\"composition_completed\":" << (result.completed ? "true" : "false")
         << ",\"seam_supported\":" << (result.seam_supported ? "true" : "false")
         << ",\"width\":" << result.panorama.width << ",\"height\":" << result.panorama.height
         << ",\"origin_x\":" << result.origin_x << ",\"origin_y\":" << result.origin_y
         << ",\"atlas_status\":\"" << result.constraint_atlas_status
         << "\",\"atlas_core_nodes\":" << result.constraint_atlas_core_nodes
         << ",\"atlas_core_edges\":" << result.constraint_atlas_core_edges
         << ",\"covered_pixels\":" << result.covered_pixels << ",\"seam_edges\":" << result.seam_edges
         << ",\"conflicting_seam_edges\":" << result.conflicting_seam_edges
         << ",\"unknown_seam_edges\":" << result.unknown_seam_edges
         << ",\"maximum_seam_excess\":" << result.maximum_seam_excess
         << ",\"rgb_channels_checked\":" << checked << ",\"coverage_pixels_checked\":" << coverage_checked
         << ",\"maximum_float_error\":" << maximum_float_error
         << ",\"maximum_rgb8_error\":" << maximum_code_error
         << ",\"subpixel_bridge_evidence_enabled\":true,\"subpixel_seams_checked\":" << checked_subpixel
         << ",\"maximum_subpixel_sample_error\":" << maximum_subpixel_error
         << ",\"proved_estimated_gaps\":" << result.coverage_gaps.size()
         << ",\"convex_mixed_pixels\":" << result.convex_handoffs.size()
         << ",\"maximum_convex_work_pixels\":" << config.maximum_convex_handoffs
         << ",\"gap_source_intervals_independently_checked\":" << checked_gap_sources
         << ",\"gaps_are_certified_joins\":false,\"continuous_panorama_claimed\":false"
         << ",\"native_geometry_validated\":false,\"final_panorama_written\":false,\"thresholds_changed\":"
            "false,\"global_homographies_refitted\":false,\"local_field_coefficients_updated\":"
         << (field_coefficients_updated ? "true" : "false") << "}\n";
    native_io::finish(json);
}
} // namespace verification::compact_composition
