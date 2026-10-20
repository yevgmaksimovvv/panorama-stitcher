#include "oriented_support.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <type_traits>

namespace verification {
namespace {
void require(bool v, const char *s) {
    if (!v)
        throw std::runtime_error(s);
}
template <class T> T number(const std::string &text) {
    T value{};
    const auto [p, e] = std::from_chars(text.data(), text.data() + text.size(), value);
    require(e == std::errc{} && p == text.data() + text.size(), "Invalid oriented CSV number");
    if constexpr (std::is_floating_point_v<T>)
        require(std::isfinite(value), "Non-finite oriented CSV number");
    return value;
}
std::vector<std::vector<std::string>> rows(const std::filesystem::path &path, std::size_t fields) {
    std::ifstream in(path);
    std::string line;
    require(static_cast<bool>(std::getline(in, line)), "Missing oriented CSV header");
    std::vector<std::vector<std::string>> result;
    while (std::getline(in, line)) {
        std::istringstream row(line);
        std::string cell;
        std::vector<std::string> cells;
        while (std::getline(row, cell, ','))
            cells.push_back(cell);
        require(cells.size() == fields, "Wrong oriented CSV column count");
        result.push_back(std::move(cells));
        require(result.size() <= 2000, "Oriented CSV row budget exceeded");
    }
    require(in.eof(), "Cannot finish reading oriented CSV");
    return result;
}
} // namespace
panorama::OrientedFeatures read_oriented_features(const std::filesystem::path &root, std::string_view side) {
    panorama::OrientedFeatures result;
    const auto path = [&](std::string_view tail) { return root / (std::string(side) + std::string(tail)); };
    for (const auto &r : rows(path("-groups.csv"), 5)) {
        require(number<std::size_t>(r[0]) == result.groups.size(), "Non-contiguous physical groups");
        result.groups.push_back(
            {number<double>(r[1]), number<double>(r[2]), number<double>(r[3]), number<float>(r[4])});
    }
    for (const auto &r : rows(path("-detections.csv"), 9)) {
        require(number<std::size_t>(r[0]) == result.detections.size(), "Non-contiguous detector IDs");
        result.detections.push_back({number<std::size_t>(r[1]), number<std::size_t>(r[2]), number<std::size_t>(r[3]),
                                     number<std::size_t>(r[4]), number<double>(r[5]), number<double>(r[6]),
                                     number<double>(r[7]), number<float>(r[8])});
    }
    for (const auto &r : rows(path("-descriptors.csv"), 90)) {
        require(number<std::size_t>(r[0]) == result.descriptors.size(), "Non-contiguous oriented descriptor IDs");
        panorama::OrientedPatch d;
        d.group = number<std::size_t>(r[1]);
        d.detection = number<std::size_t>(r[2]);
        d.x = number<double>(r[3]);
        d.y = number<double>(r[4]);
        d.scale = number<double>(r[5]);
        d.angle = number<double>(r[6]);
        d.patch.mean = number<double>(r[7]);
        d.patch.stddev = number<double>(r[8]);
        for (std::size_t k = 0; k < 81; ++k)
            d.patch.values[k] = number<float>(r[9 + k]);
        result.descriptors.push_back(d);
    }
    for (const auto &r : rows(path("-rejected.csv"), 3)) {
        require(r[2] == "no_orientation" || r[2] == "low_contrast_or_boundary", "Unknown oriented rejection reason");
        result.rejected.push_back({number<std::size_t>(r[0]), number<double>(r[1]),
                                   r[2] == "no_orientation" ? "no_orientation" : "low_contrast_or_boundary"});
    }
    for (const auto &r : rows(path("-pyramid.csv"), 5))
        result.pyramid.push_back({number<double>(r[0]), number<std::size_t>(r[1]), number<std::size_t>(r[2]),
                                  number<std::size_t>(r[3]), number<std::size_t>(r[4])});
    return result;
}
std::vector<panorama::OrientedProposal> read_oriented_proposals(const std::filesystem::path &path) {
    std::vector<panorama::OrientedProposal> result;
    for (const auto &r : rows(path, 8)) {
        panorama::OrientedProposal p;
        p.query_group = number<std::size_t>(r[0]);
        p.train_group = number<std::size_t>(r[1]);
        p.left_descriptor = number<std::size_t>(r[2]);
        p.right_descriptor = number<std::size_t>(r[3]);
        p.distance = number<double>(r[4]);
        p.second_distance = number<double>(r[5]);
        p.ratio = number<double>(r[6]);
        bool found = false;
        for (auto decision : {panorama::MatchDecision::Accepted, panorama::MatchDecision::NoTarget,
                              panorama::MatchDecision::NoSecondNeighbour, panorama::MatchDecision::ForwardRatio,
                              panorama::MatchDecision::Distance, panorama::MatchDecision::NotMutual,
                              panorama::MatchDecision::ReverseRatio})
            if (panorama::match_decision_name(decision) == r[7]) {
                p.decision = decision;
                found = true;
                break;
            }
        require(found, "Unknown oriented match decision");
        result.push_back(p);
    }
    return result;
}
Repeatability centre_repeatability(std::span<const panorama::PhysicalFeature> a,
                                   std::span<const panorama::PhysicalFeature> b, const ReferenceHomography &h,
                                   std::size_t aw, std::size_t ah, std::size_t bw, std::size_t bh) {
    if (a.size() > 2000 || b.size() > 2000)
        throw std::invalid_argument("Repeatability diagnostic budget exceeded");
    const auto inverse = inverse_reference_homography(h);
    const auto inside = [](double x, double y, std::size_t w, std::size_t height) {
        return w > 40 && height > 40 && x >= 20 && y >= 20 && x < static_cast<double>(w) - 20 &&
               y < static_cast<double>(height) - 20;
    };
    const auto projected = [&](const ReferenceHomography &matrix, const panorama::PhysicalFeature &p, std::size_t w,
                               std::size_t height) {
        const double z = matrix[6] * p.x + matrix[7] * p.y + matrix[8];
        if (!std::isfinite(z) || std::abs(z) < 1e-12)
            return false;
        return inside((matrix[0] * p.x + matrix[1] * p.y + matrix[2]) / z,
                      (matrix[3] * p.x + matrix[4] * p.y + matrix[5]) / z, w, height);
    };
    std::vector<bool> av(a.size()), bv(b.size()), used_a(a.size()), used_b(b.size());
    Repeatability result;
    for (std::size_t i = 0; i < a.size(); ++i) {
        av[i] = inside(a[i].x, a[i].y, aw, ah) && projected(h, a[i], bw, bh);
        if (av[i])
            ++result.visible_left;
    }
    for (std::size_t j = 0; j < b.size(); ++j) {
        bv[j] = inside(b[j].x, b[j].y, bw, bh) && projected(inverse, b[j], aw, ah);
        if (bv[j])
            ++result.visible_right;
    }
    std::vector<std::tuple<double, std::size_t, std::size_t>> candidates;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (av[i])
            for (std::size_t j = 0; j < b.size(); ++j)
                if (bv[j]) {
                    const double e = reference_transfer_error(h, inverse, a[i].x, a[i].y, b[j].x, b[j].y);
                    if (e <= 3)
                        candidates.emplace_back(e, i, j);
                }
    std::sort(candidates.begin(), candidates.end());
    for (const auto [error, i, j] : candidates) {
        (void)error;
        if (!used_a[i] && !used_b[j]) {
            used_a[i] = true;
            used_b[j] = true;
            ++result.unique_pairs;
        }
    }
    const auto denominator = std::min(result.visible_left, result.visible_right);
    result.defined = denominator > 0;
    if (result.defined)
        result.fraction = static_cast<double>(result.unique_pairs) / denominator;
    return result;
}
} // namespace verification
