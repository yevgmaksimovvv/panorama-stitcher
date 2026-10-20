#include "panorama/matching.hpp"
#include "panorama/filters.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace panorama {
namespace {
double sample(const FloatImage &image, double x, double y) {
    const auto x0 = static_cast<std::size_t>(x), y0 = static_cast<std::size_t>(y);
    const auto x1 = std::min(x0 + 1, image.width() - 1), y1 = std::min(y0 + 1, image.height() - 1);
    const double fx = x - x0, fy = y - y0;
    return (1 - fy) * ((1 - fx) * image.at(x0, y0) + fx * image.at(x1, y0)) +
           fy * ((1 - fx) * image.at(x0, y1) + fx * image.at(x1, y1));
}
struct Nearest {
    std::size_t first = std::numeric_limits<std::size_t>::max(), second = std::numeric_limits<std::size_t>::max();
    double d1 = std::numeric_limits<double>::infinity(), d2 = std::numeric_limits<double>::infinity();
    void consider(std::size_t index, double distance) {
        if (distance < d1 || (distance == d1 && index < first)) {
            second = first;
            d2 = d1;
            first = index;
            d1 = distance;
        } else if (distance < d2 || (distance == d2 && index < second)) {
            second = index;
            d2 = distance;
        }
    }
    bool two() const { return second != std::numeric_limits<std::size_t>::max(); }
    bool ratio_ok(double ratio) const { return two() && d2 > 1e-24 && d1 < ratio * ratio * d2; }
};
void validate_descriptors(std::span<const PatchDescriptor> descriptors) {
    if (descriptors.size() > 10000)
        throw std::invalid_argument("Descriptor set exceeds 10000 items");
    for (const auto &d : descriptors) {
        double norm = 0;
        for (auto v : d.values) {
            if (!std::isfinite(v))
                throw std::invalid_argument("Non-finite descriptor");
            norm += static_cast<double>(v) * v;
        }
        if (std::abs(norm - 1) > 1e-3)
            throw std::invalid_argument("Matching requires unit-L2 descriptors");
    }
}
} // namespace
void validate_patch_config(const PatchConfig &c) {
    if (c.radius < 2 || c.radius > 64 || !std::isfinite(c.pre_sigma) || c.pre_sigma < 0 || c.pre_sigma > 8 ||
        (c.pre_sigma > 0 && c.pre_sigma < 0.25) || !std::isfinite(c.minimum_stddev) || c.minimum_stddev <= 0 ||
        c.minimum_stddev > 0.5)
        throw std::invalid_argument("Invalid patch radius, smoothing sigma or contrast floor");
}
PatchSet describe_patches(const FloatImage &input, std::span<const Keypoint> points, const PatchConfig &config) {
    validate_patch_config(config);
    validate_finite(input);
    if (input.pixels().size() > harris_pixel_budget || points.size() > 10000)
        throw std::invalid_argument("Patch extraction budget exceeded");
    for (auto v : input.pixels())
        if (v < 0 || v > 1)
            throw std::invalid_argument("Patch input must be linear luminance in [0,1]");
    for (const auto &p : points)
        if (p.x >= input.width() || p.y >= input.height() || !std::isfinite(p.response))
            throw std::invalid_argument("Invalid descriptor keypoint");
    const auto smooth = config.pre_sigma > 0 ? gaussian_blur(input, config.pre_sigma) : input;
    const auto margin = config.radius + static_cast<std::size_t>(std::ceil(3 * config.pre_sigma));
    PatchSet result;
    for (std::size_t index = 0; index < points.size(); ++index) {
        const auto &p = points[index];
        if (p.x < margin || p.y < margin || p.x + margin >= input.width() || p.y + margin >= input.height()) {
            result.rejected.push_back({index, PatchRejection::Boundary});
            continue;
        }
        std::array<double, patch_dimensions> samples{};
        double mean = 0;
        for (std::size_t y = 0; y < patch_side; ++y)
            for (std::size_t x = 0; x < patch_side; ++x) {
                const double sx = static_cast<double>(p.x) - config.radius + 2.0 * config.radius * x / (patch_side - 1);
                const double sy = static_cast<double>(p.y) - config.radius + 2.0 * config.radius * y / (patch_side - 1);
                samples[y * patch_side + x] = sample(smooth, sx, sy);
                mean += samples[y * patch_side + x];
            }
        mean /= patch_dimensions;
        double sum_squared = 0;
        for (auto v : samples)
            sum_squared += (v - mean) * (v - mean);
        const double stddev = std::sqrt(sum_squared / patch_dimensions);
        if (stddev < config.minimum_stddev) {
            result.rejected.push_back({index, PatchRejection::LowContrast});
            continue;
        }
        PatchDescriptor d;
        d.keypoint_index = index;
        d.point = p;
        d.mean = mean;
        d.stddev = stddev;
        const double norm = std::sqrt(sum_squared);
        for (std::size_t i = 0; i < samples.size(); ++i)
            d.values[i] = static_cast<float>((samples[i] - mean) / norm);
        result.descriptors.push_back(d);
    }
    return result;
}
void validate_match_config(const MatchConfig &c) {
    if (!std::isfinite(c.ratio) || c.ratio <= 0 || c.ratio >= 1 || !std::isfinite(c.maximum_distance) ||
        c.maximum_distance <= 0 || c.maximum_distance > 2)
        throw std::invalid_argument("Matching requires ratio in (0,1), maximum L2 distance in (0,2]");
}
std::string_view match_decision_name(MatchDecision d) {
    switch (d) {
    case MatchDecision::Accepted:
        return "accepted";
    case MatchDecision::NoTarget:
        return "no_target";
    case MatchDecision::NoSecondNeighbour:
        return "no_second_neighbour";
    case MatchDecision::ForwardRatio:
        return "forward_ratio";
    case MatchDecision::Distance:
        return "distance";
    case MatchDecision::NotMutual:
        return "not_mutual";
    case MatchDecision::ReverseRatio:
        return "reverse_ratio";
    }
    throw std::invalid_argument("Unknown match decision");
}
MatchResult match_patches(std::span<const PatchDescriptor> query, std::span<const PatchDescriptor> train,
                          const MatchConfig &config) {
    validate_match_config(config);
    validate_descriptors(query);
    validate_descriptors(train);
    if (!query.empty() && train.size() > matching_pair_budget / query.size())
        throw std::invalid_argument("Matching exceeds 4 million pair evaluations");
    std::vector<Nearest> forward(query.size()), reverse(train.size());
    for (std::size_t a = 0; a < query.size(); ++a)
        for (std::size_t b = 0; b < train.size(); ++b) {
            double distance = 0;
            for (std::size_t k = 0; k < patch_dimensions; ++k) {
                const double delta = static_cast<double>(query[a].values[k]) - train[b].values[k];
                distance += delta * delta;
            }
            forward[a].consider(b, distance);
            reverse[b].consider(a, distance);
        }
    MatchResult result;
    for (std::size_t a = 0; a < query.size(); ++a) {
        const auto &n = forward[a];
        MatchProposal proposal;
        proposal.query = a;
        if (!train.empty()) {
            proposal.train = n.first;
            proposal.distance = std::sqrt(n.d1);
            proposal.second_distance = n.two() ? std::sqrt(n.d2) : 0;
            proposal.ratio = n.two() && n.d2 > 0 ? std::sqrt(n.d1 / n.d2) : 1;
            if (!n.two())
                proposal.decision = MatchDecision::NoSecondNeighbour;
            else if (!n.ratio_ok(config.ratio))
                proposal.decision = MatchDecision::ForwardRatio;
            else if (n.d1 > config.maximum_distance * config.maximum_distance)
                proposal.decision = MatchDecision::Distance;
            else if (reverse[n.first].first != a)
                proposal.decision = MatchDecision::NotMutual;
            else if (!reverse[n.first].ratio_ok(config.ratio))
                proposal.decision = MatchDecision::ReverseRatio;
            else {
                proposal.decision = MatchDecision::Accepted;
                result.matches.push_back(proposal);
            }
        }
        result.proposals.push_back(proposal);
    }
    return result;
}
} // namespace panorama
