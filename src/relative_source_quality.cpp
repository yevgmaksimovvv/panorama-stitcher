#include "panorama/relative_source_quality.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace panorama {
RelativeSourceQuality compare_registered_sources(std::span<const RegisteredQualitySource> sources,
                                                 const SourceQualityWindow &window, const SourceQualityConfig &config) {
    validate_source_quality_config(config);
    if (sources.size() < 2 || sources.size() > 15 || !std::isfinite(window.minimum) || !std::isfinite(window.maximum) ||
        window.minimum > 0 || window.maximum < 1 || window.minimum < -1000000 || window.maximum > 1000000)
        throw std::invalid_argument("Invalid relative source-quality window/count");
    const auto gain = 1 / (window.maximum - window.minimum);
    std::size_t total = 0;
    RelativeSourceQuality result;
    for (const auto &source : sources) {
        const auto area = checked_area(source.width, source.height);
        if (!source.width || !source.height || area > 8000000 || total + area > 32000000 || source.width > 8000000 ||
            source.height > 8000000 || source.x > 8000000 - source.width || source.y > 8000000 - source.height ||
            source.luminance.size() != area || source.noise.size() != area || source.focus.size() != area ||
            source.observed.size() != area || !std::isfinite(source.quantization_floor) ||
            source.quantization_floor < 0 || source.quantization_floor > 1)
            throw std::invalid_argument("Invalid relative source-quality dimensions/budget");
        total += area;
        for (std::size_t p = 0; p < area; ++p)
            if (source.observed[p] > 1 || !std::isfinite(source.luminance[p]) || !std::isfinite(source.noise[p]) ||
                !std::isfinite(source.focus[p]) || (source.noise[p] < 0 && source.noise[p] != -1) ||
                (source.focus[p] < 0 && source.focus[p] != -1) ||
                (source.observed[p] && (source.luminance[p] < window.minimum || source.luminance[p] > window.maximum)))
                throw std::invalid_argument("Malformed relative source-quality measurements");
        result.loss.emplace_back(area, 0);
        result.comparisons.emplace_back(area, 0);
        result.better_than.emplace_back(area, 0);
    }
    const auto margin = config.radius + std::size_t(std::ceil(6 * config.smoothing_sigma));
    for (std::size_t a = 0; a < sources.size(); ++a)
        for (std::size_t b = a + 1; b < sources.size(); ++b) {
            const auto &first = sources[a], &second = sources[b];
            const auto x0 = std::max(first.x, second.x), y0 = std::max(first.y, second.y);
            const auto x1 = std::min(first.x + first.width, second.x + second.width),
                       y1 = std::min(first.y + first.height, second.y + second.height);
            if (x0 >= x1 || y0 >= y1 || x1 - x0 <= 2 * margin || y1 - y0 <= 2 * margin)
                continue;
            const auto width = x1 - x0, height = y1 - y0, area = checked_area(width, height);
            // Sum of pairwise intersections <= (n-1)/2 * total cached pixels.
            if (result.examined_pixels + area > 224000000)
                throw std::length_error("Relative source-quality pair work budget exceeded");
            result.examined_pixels += area;
            ++result.examined_pairs;
            FloatImage left(width, height), right(width, height);
            SourceQualityMaps qa{FloatImage(width, height), FloatImage(width, height), FloatImage(width, height, -1),
                                 FloatImage(width, height), FloatImage(width, height)};
            auto qb = qa;
            std::vector<std::uint8_t> observed(area);
            for (std::size_t y = 0; y < height; ++y)
                for (std::size_t x = 0; x < width; ++x) {
                    const auto p = y * width + x;
                    const auto i = (y0 + y - first.y) * first.width + x0 + x - first.x,
                               j = (y0 + y - second.y) * second.width + x0 + x - second.x;
                    observed[p] = first.observed[i] && second.observed[j];
                    if (first.observed[i])
                        left.pixels()[p] = float((first.luminance[i] - window.minimum) * gain);
                    if (second.observed[j])
                        right.pixels()[p] = float((second.luminance[j] - window.minimum) * gain);
                    qa.noise_sigma.pixels()[p] = first.noise[i] < 0 ? -1 : float(first.noise[i] * gain);
                    qb.noise_sigma.pixels()[p] = second.noise[j] < 0 ? -1 : float(second.noise[j] * gain);
                }
            const auto pair =
                compare_source_quality(left, right, observed, qa, qb, config, first.quantization_floor * gain,
                                       second.quantization_floor * gain, true);
            for (std::size_t y = margin; y + margin < height; ++y)
                for (std::size_t x = margin; x + margin < width; ++x) {
                    const auto p = y * width + x;
                    const auto i = (y0 + y - first.y) * first.width + x0 + x - first.x,
                               j = (y0 + y - second.y) * second.width + x0 + x - second.x;
                    if (!observed[p] || first.focus[i] < 0 || second.focus[j] < 0 ||
                        pair.shape_correlation.pixels()[p] < .97 || pair.blur_preference.pixels()[p] < -1)
                        continue;
                    const auto na = std::max(double(first.noise[i]), first.quantization_floor),
                               nb = std::max(double(second.noise[j]), second.quantization_floor);
                    if (first.noise[i] < 0 || second.noise[j] < 0)
                        continue;
                    const auto da = pair.residuals->reblur_a.pixels()[p] / (gain * gain),
                               db = pair.residuals->reblur_b.pixels()[p] / (gain * gain);
                    // Squared-error proxies in the SAME canonical units;
                    // separately normalized sharpness/noise votes are not MSE.
                    const auto preference = (db - da + nb * nb - na * na) / (da + db + na * na + nb * nb + 5e-5);
                    result.loss[a][i] += float(std::max(0., -preference));
                    result.loss[b][j] += float(std::max(0., preference));
                    ++result.comparisons[a][i];
                    ++result.comparisons[b][j];
                    ++result.compared_points;
                    if (preference > .05)
                        result.better_than[a][i] |= std::uint16_t(1U << b);
                    if (preference < -.05)
                        result.better_than[b][j] |= std::uint16_t(1U << a);
                }
        }
    for (std::size_t source = 0; source < sources.size(); ++source)
        for (std::size_t p = 0; p < result.loss[source].size(); ++p)
            result.loss[source][p] =
                result.comparisons[source][p] ? result.loss[source][p] / result.comparisons[source][p] : -1;
    return result;
}
QualityPatchSupport enforce_quality_patch_support(std::size_t width, std::size_t height,
                                                  std::span<const std::uint8_t> baseline,
                                                  std::span<std::uint8_t> candidate, std::size_t patch_side,
                                                  const QualityTransition &safe) {
    const auto area = checked_area(width, height);
    if (!width || !height || area > 8000000 || baseline.size() != area || candidate.size() != area || !patch_side ||
        patch_side > 129 || patch_side % 2 == 0)
        throw std::invalid_argument("Invalid quality-update support dimensions/budget");
    for (std::size_t p = 0; p < area; ++p)
        if ((baseline[p] > 14 && baseline[p] != 255) || (candidate[p] > 14 && candidate[p] != 255) ||
            (baseline[p] == 255) != (candidate[p] == 255))
            throw std::invalid_argument("Quality support changed an unknown/native source domain");
    std::vector<std::uint16_t> square(width + 1);
    std::vector<std::uint8_t> certified(area), visited(area);
    QualityPatchSupport result;
    const auto edges = [&](auto check) {
        for (std::size_t p = 0; p < area; ++p)
            if (baseline[p] != 255) {
                if (p % width + 1 < width && baseline[p + 1] != 255)
                    check(p, p + 1);
                if (p + width < area && baseline[p + width] != 255)
                    check(p, p + width);
            }
    };
    if (safe)
        edges([&](auto p, auto q) {
            if (!safe(p, q, baseline[p], baseline[q]) || !safe(p, q, candidate[p], candidate[q]))
                throw std::invalid_argument("Quality support requires already safe baseline and candidate fields");
        });
    std::vector<std::size_t> restored;
    for (std::size_t pass = 0; pass < 8; ++pass) {
        result.passes = pass + 1;
        result.retained_components = 0;
        const auto before = result.restored_pixels;
        restored.clear();
        std::fill(square.begin(), square.end(), 0);
        std::fill(certified.begin(), certified.end(), 0);
        std::fill(visited.begin(), visited.end(), 0);
        for (std::size_t y = 0; y < height; ++y) {
            std::uint16_t diagonal = 0;
            for (std::size_t x = 0; x < width; ++x) {
                const auto p = y * width + x;
                const auto top = square[x + 1];
                if (candidate[p] == baseline[p])
                    square[x + 1] = 0;
                else {
                    const bool left_same = x && candidate[p - 1] == candidate[p];
                    const bool top_same = y && candidate[p - width] == candidate[p];
                    const bool diagonal_same = x && y && candidate[p - width - 1] == candidate[p];
                    const auto smaller =
                        std::min({left_same ? square[x] : std::uint16_t(0), top_same ? top : std::uint16_t(0),
                                  diagonal_same ? diagonal : std::uint16_t(0)});
                    square[x + 1] = std::uint16_t(std::min(patch_side, std::size_t(smaller) + 1));
                    certified[p] = square[x + 1] >= patch_side;
                }
                diagonal = top;
            }
        }
        std::vector<std::size_t> component;
        for (std::size_t seed = 0; seed < area; ++seed) {
            if (visited[seed] || candidate[seed] == baseline[seed])
                continue;
            component.clear();
            component.push_back(seed);
            visited[seed] = 1;
            std::uint16_t sources = 0, certificates = 0;
            for (std::size_t at = 0; at < component.size(); ++at) {
                const auto p = component[at];
                sources |= std::uint16_t(1U << candidate[p]);
                if (certified[p])
                    certificates |= std::uint16_t(1U << candidate[p]);
                const auto visit = [&](std::size_t q) {
                    if (!visited[q] && candidate[q] != baseline[q] && candidate[q] == candidate[p]) {
                        visited[q] = 1;
                        component.push_back(q);
                    }
                };
                if (p % width)
                    visit(p - 1);
                if (p % width + 1 < width)
                    visit(p + 1);
                if (p >= width)
                    visit(p - width);
                if (p + width < area)
                    visit(p + width);
            }
            if (sources & ~certificates) {
                ++result.rejected_components;
                result.restored_pixels += component.size();
                for (const auto p : component) {
                    candidate[p] = baseline[p];
                    restored.push_back(p);
                }
            } else
                ++result.retained_components;
        }
        if (safe) {
            const auto restore = [&](std::size_t p) {
                if (candidate[p] != baseline[p]) {
                    candidate[p] = baseline[p];
                    restored.push_back(p);
                    ++result.restored_pixels;
                    ++result.native_restored_pixels;
                }
            };
            const auto check = [&](std::size_t p, std::size_t q) {
                if (baseline[p] == 255 || baseline[q] == 255 || safe(p, q, candidate[p], candidate[q]))
                    return;
                if (candidate[p] == baseline[p] && candidate[q] == baseline[q])
                    throw std::logic_error("Quality support invalidated an immutable baseline transition");
                restore(p);
                restore(q);
            };
            for (std::size_t at = 0; at < restored.size(); ++at) {
                const auto p = restored[at];
                if (p % width)
                    check(p - 1, p);
                if (p % width + 1 < width)
                    check(p, p + 1);
                if (p >= width)
                    check(p - width, p);
                if (p + width < area)
                    check(p, p + width);
            }
        }
        if (result.restored_pixels == before) {
            result.converged = true;
            if (safe)
                edges([&](auto p, auto q) {
                    if (!safe(p, q, candidate[p], candidate[q]))
                        throw std::logic_error("Unsafe final quality support field");
                });
            return result;
        }
    }
    for (std::size_t p = 0; p < area; ++p)
        if (candidate[p] != baseline[p]) {
            candidate[p] = baseline[p];
            ++result.restored_pixels;
        }
    result.retained_components = 0;
    return result;
}
} // namespace panorama
