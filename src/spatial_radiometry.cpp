#include "panorama/spatial_radiometry.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>

namespace panorama {
namespace {
bool finite(const SpatialColourBasis &x) {
    return std::all_of(x.begin(), x.end(), [](auto v) { return std::isfinite(v); });
}
struct Solution {
    std::vector<double> coefficients;
    std::size_t rank = 0;
};
Solution qr(std::vector<double> a, std::vector<double> y, std::size_t columns) {
    const auto rows = y.size();
    Solution out;
    if (rows < columns)
        return out;
    std::vector<double> scale(columns), answer(columns);
    std::vector<std::size_t> permutation(columns);
    std::iota(permutation.begin(), permutation.end(), 0);
    for (std::size_t j = 0; j < columns; ++j) {
        for (std::size_t i = 0; i < rows; ++i)
            scale[j] = std::hypot(scale[j], a[i * columns + j]);
        if (!(scale[j] > 0))
            return out;
        for (std::size_t i = 0; i < rows; ++i)
            a[i * columns + j] /= scale[j];
    }
    for (std::size_t k = 0; k < columns; ++k) {
        std::size_t pivot = k;
        double largest = -1;
        for (std::size_t j = k; j < columns; ++j) {
            double squared = 0;
            for (std::size_t i = k; i < rows; ++i)
                squared += a[i * columns + j] * a[i * columns + j];
            if (squared > largest) {
                largest = squared;
                pivot = j;
            }
        }
        if (!(largest > 1e-16))
            return out;
        if (pivot != k) {
            for (std::size_t i = 0; i < rows; ++i)
                std::swap(a[i * columns + k], a[i * columns + pivot]);
            std::swap(permutation[k], permutation[pivot]);
        }
        const auto alpha = -std::copysign(std::sqrt(largest), a[k * columns + k]);
        std::vector<double> reflector(rows - k);
        for (std::size_t i = k; i < rows; ++i)
            reflector[i - k] = a[i * columns + k];
        reflector[0] -= alpha;
        double squared = 0;
        for (auto v : reflector)
            squared += v * v;
        if (!(squared > 0))
            return out;
        for (std::size_t j = k + 1; j < columns; ++j) {
            double dot = 0;
            for (std::size_t i = k; i < rows; ++i)
                dot += reflector[i - k] * a[i * columns + j];
            dot *= 2 / squared;
            for (std::size_t i = k; i < rows; ++i)
                a[i * columns + j] -= dot * reflector[i - k];
        }
        double dot = 0;
        for (std::size_t i = k; i < rows; ++i)
            dot += reflector[i - k] * y[i];
        dot *= 2 / squared;
        for (std::size_t i = k; i < rows; ++i)
            y[i] -= dot * reflector[i - k];
        a[k * columns + k] = alpha;
        ++out.rank;
    }
    for (std::size_t i = columns; i-- > 0;) {
        double value = y[i];
        for (std::size_t j = i + 1; j < columns; ++j)
            value -= a[i * columns + j] * answer[j];
        answer[i] = value / a[i * columns + i];
    }
    out.coefficients.resize(columns);
    for (std::size_t j = 0; j < columns; ++j) {
        const auto original = permutation[j];
        out.coefficients[original] = answer[j] / scale[original];
    }
    return out;
}
double p95(std::vector<double> values) {
    if (values.empty())
        return -1;
    std::sort(values.begin(), values.end());
    return values[std::size_t(.95 * (values.size() - 1))];
}
} // namespace
SpatialColourBasis spatial_colour_basis(double u, double v) {
    if (!std::isfinite(u) || !std::isfinite(v) || std::abs(u) > 1 + 1e-9 || std::abs(v) > 1 + 1e-9)
        throw std::invalid_argument("Spatial colour coordinates are outside the original frame");
    return {1, u, v, u * u, u * v, v * v};
}
double spatial_colour_value(const SpatialColourBasis &coefficients, const SpatialColourBasis &basis) {
    return std::inner_product(coefficients.begin(), coefficients.end(), basis.begin(), 0.);
}
double maximum_spatial_colour_correction(const SpatialColourBasis &c) {
    if (!finite(c))
        throw std::invalid_argument("Nonfinite spatial colour field");
    double maximum = 0;
    const auto check = [&](double u, double v) {
        if (u >= -1 && u <= 1 && v >= -1 && v <= 1)
            maximum = std::max(maximum, std::abs(spatial_colour_value(c, spatial_colour_basis(u, v))));
    };
    for (auto u : {-1., 1.})
        for (auto v : {-1., 1.})
            check(u, v);
    for (auto fixed : {-1., 1.}) {
        if (c[3] != 0)
            check(-(c[1] + c[4] * fixed) / (2 * c[3]), fixed);
        if (c[5] != 0)
            check(fixed, -(c[2] + c[4] * fixed) / (2 * c[5]));
    }
    const auto determinant = 4 * c[3] * c[5] - c[4] * c[4];
    if (determinant != 0)
        check((c[4] * c[2] - 2 * c[5] * c[1]) / determinant, (c[4] * c[1] - 2 * c[3] * c[2]) / determinant);
    return maximum;
}
SpatialColourResult fit_spatial_colour(std::span<const SpatialColourObservation> observations,
                                       std::size_t frames, std::size_t reference,
                                       const SpatialColourConfig &config) {
    if (frames < 2 || frames > 15 || reference >= frames || observations.size() > 200'000 ||
        !config.minimum_training_per_pair || !config.minimum_validation_per_pair || !config.iterations ||
        config.iterations > 16 || !std::isfinite(config.huber) || config.huber <= 0 || config.huber > .1 ||
        !std::isfinite(config.maximum_correction) || config.maximum_correction <= 0 ||
        config.maximum_correction > .25)
        throw std::invalid_argument("Invalid spatial colour solver budget");
    SpatialColourResult out;
    out.frames = frames;
    out.reference = reference;
    out.fields.resize(frames);
    out.maximum_corrections.resize(frames);
    out.residuals.assign(observations.size(), {-1, -1, -1});
    const auto columns = 6 * (frames - 1);
    const auto column = [&](std::size_t frame) { return 6 * (frame < reference ? frame : frame - 1); };
    for (const auto &o : observations) {
        if (o.first >= frames || o.second >= frames || o.first >= o.second || o.eligible_channels > 7 ||
            !finite(o.first_basis) || !finite(o.second_basis) || std::abs(o.first_basis[0] - 1) > 1e-12 ||
            std::abs(o.second_basis[0] - 1) > 1e-12)
            throw std::invalid_argument("Invalid immutable spatial colour observation");
        for (std::size_t k = 1; k < 6; ++k)
            if (std::abs(o.first_basis[k]) > 1 + 1e-9 || std::abs(o.second_basis[k]) > 1 + 1e-9)
                throw std::invalid_argument("Spatial mean basis left the original native square");
        for (std::size_t c = 0; c < 3; ++c)
            if (!std::isfinite(o.first_colour[c]) || !std::isfinite(o.second_colour[c]) ||
                std::abs(o.first_colour[c]) > 1e6 || std::abs(o.second_colour[c]) > 1e6)
                throw std::invalid_argument("Invalid native colour mean");
    }
    for (std::size_t c = 0; c < 3; ++c) {
        std::vector<std::size_t> training;
        for (std::size_t i = 0; i < observations.size(); ++i)
            if (!observations[i].validation && (observations[i].eligible_channels & (1U << c)))
                training.push_back(i);
        out.training[c] = training.size();
        if (training.size() < columns) {
            out.status = "refused_spatial_training_count";
            return out;
        }
        std::vector<double> design(training.size() * columns), target(training.size()),
            weights(training.size(), 1);
        for (std::size_t i = 0; i < training.size(); ++i) {
            const auto &o = observations[training[i]];
            target[i] = o.second_colour[c] - o.first_colour[c];
            for (std::size_t k = 0; k < 6; ++k) {
                if (o.first != reference)
                    design[i * columns + column(o.first) + k] = o.first_basis[k];
                if (o.second != reference)
                    design[i * columns + column(o.second) + k] = -o.second_basis[k];
            }
        }
        Solution solution;
        for (std::size_t iteration = 0; iteration < config.iterations; ++iteration) {
            auto matrix = design, rhs = target;
            for (std::size_t i = 0; i < training.size(); ++i) {
                const auto w = std::sqrt(weights[i]);
                rhs[i] *= w;
                for (std::size_t k = 0; k < columns; ++k)
                    matrix[i * columns + k] *= w;
            }
            solution = qr(std::move(matrix), std::move(rhs), columns);
            if (!iteration)
                out.rank[c] = solution.rank; // Data-only, before robust reweighting.
            if (solution.rank != columns) {
                out.status = "refused_spatial_data_rank";
                return out;
            }
            for (std::size_t i = 0; i < training.size(); ++i) {
                double predicted = 0;
                for (std::size_t k = 0; k < columns; ++k)
                    predicted += design[i * columns + k] * solution.coefficients[k];
                const auto error = std::abs(predicted - target[i]);
                weights[i] = error <= config.huber ? 1 : config.huber / error;
            }
        }
        for (std::size_t frame = 0; frame < frames; ++frame)
            if (frame != reference)
                for (std::size_t k = 0; k < 6; ++k)
                    out.fields[frame][c][k] = solution.coefficients[column(frame) + k];
    }
    out.candidate_available = true;
    out.bounded = true;
    for (std::size_t s = 0; s < frames; ++s)
        for (std::size_t c = 0; c < 3; ++c) {
            out.maximum_corrections[s][c] = maximum_spatial_colour_correction(out.fields[s][c]);
            out.bounded &= out.maximum_corrections[s][c] <= config.maximum_correction;
        }
    for (std::size_t i = 0; i < observations.size(); ++i) {
        const auto &o = observations[i];
        for (std::size_t c = 0; c < 3; ++c)
            if (o.eligible_channels & (1U << c))
                out.residuals[i][c] = std::abs(
                    o.first_colour[c] + spatial_colour_value(out.fields[o.first][c], o.first_basis) -
                    o.second_colour[c] - spatial_colour_value(out.fields[o.second][c], o.second_basis));
    }
    bool checks = true;
    for (std::size_t a = 0; a < frames; ++a)
        for (std::size_t b = a + 1; b < frames; ++b)
            for (std::size_t c = 0; c < 3; ++c) {
                SpatialColourPairCheck check;
                check.first = a;
                check.second = b;
                check.channel = c;
                std::vector<double> before, after;
                long double mse_before = 0, mse_after = 0;
                for (std::size_t i = 0; i < observations.size(); ++i) {
                    const auto &o = observations[i];
                    if (o.first != a || o.second != b || !(o.eligible_channels & (1U << c)))
                        continue;
                    if (!o.validation) {
                        ++check.training;
                        continue;
                    }
                    const auto e = std::abs(o.first_colour[c] - o.second_colour[c]);
                    before.push_back(e);
                    after.push_back(out.residuals[i][c]);
                    mse_before += e * e;
                    mse_after += after.back() * after.back();
                }
                check.validation = before.size();
                if (!check.training && !check.validation)
                    continue;
                if (!before.empty()) {
                    check.mse_before = double(mse_before / before.size());
                    check.mse_after = double(mse_after / before.size());
                    check.p95_before = p95(before);
                    check.p95_after = p95(after);
                }
                check.supported = check.training >= config.minimum_training_per_pair &&
                                  check.validation >= config.minimum_validation_per_pair &&
                                  check.mse_after <= check.mse_before + 1e-24 &&
                                  check.p95_after <= check.p95_before + 1e-12;
                checks &= check.supported;
                out.checks.push_back(check);
            }
    out.supported = out.bounded && checks && !out.checks.empty();
    out.status = out.supported  ? "spatial_colour_heldout_nonregression_supported"
                 : !out.bounded ? "refused_spatial_whole_frame_amplitude"
                                : "refused_spatial_pair_heldout_nonregression";
    return out;
}
} // namespace panorama
