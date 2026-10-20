#pragma once
#include "panorama/reliability.hpp"
#include <cmath>

namespace verification {
inline panorama::PairAlignment grid_alignment(std::size_t width = 256, std::size_t height = 256, double noise = 0,
                                              bool localized = false, bool conflict = false) {
    using namespace panorama;
    PairAlignment a;
    AlignmentStage s;
    s.name = "controlled_correspondences";
    std::vector<PointPair> pairs;
    for (std::size_t y = 16; y + 16 < height; y += localized ? 8 : 16)
        for (std::size_t x = 16; x + 16 < width; x += localized ? 8 : 16) {
            if (localized && (x > 40 || y > 40))
                continue;
            if (conflict && std::abs(double(x) - width / 2.) < 40 && std::abs(double(y) - height / 2.) < 40)
                continue;
            const auto id = pairs.size();
            pairs.push_back(
                {{double(x), double(y)}, {x + noise * std::sin(id * 2.12), y + noise * std::cos(id * 1.73)}});
        }
    if (conflict)
        for (int y = -16; y <= 16; y += 8)
            for (int x = -16; x <= 16; x += 8)
                pairs.push_back({{width / 2. + x - 10, height / 2. + y}, {width / 2. + x, height / 2. + y}});
    for (std::size_t i = 0; i < pairs.size(); ++i)
        s.matches.push_back({i, i, pairs[i], 0});
    s.geometry = estimate_pair_geometry(pairs, width, height, width, height);
    s.adopted = s.geometry.accepted;
    a.accepted = s.geometry.accepted;
    a.rejection_reasons = s.geometry.rejection_reasons;
    a.stages.push_back(std::move(s));
    return a;
}
} // namespace verification
