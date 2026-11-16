#include "panorama/projective_lattice.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace panorama {
ProjectiveLattice::ProjectiveLattice(MeshDomain domain, std::span<const CoupledDeformationFrame> frames,
                                     std::span<const Homography> poses)
    : domain_(domain) {
    const auto &g = domain;
    if (frames.size() < 2 || frames.size() > 15 || g.columns < 2 || g.rows < 2 || g.columns > 1025 ||
        g.rows > 1025 || g.columns * g.rows > 40000 || poses.size() != g.columns * g.rows * frames.size() ||
        !std::isfinite(g.left) || !std::isfinite(g.top) || !std::isfinite(g.right) ||
        !std::isfinite(g.bottom) || g.left >= g.right || g.top >= g.bottom ||
        std::max({std::abs(g.left), std::abs(g.right), std::abs(g.top), std::abs(g.bottom)}) > 1e9)
        throw std::invalid_argument("Invalid projective lattice dimensions/work budget");
    for (const auto &f : frames)
        if (!f.width || !f.height || f.width > 32'000'000 / f.height || f.prior || !invert_homography(f.pose))
            throw std::invalid_argument("Invalid projective lattice source frame");
    frames_.assign(frames.begin(), frames.end());
    poses_.reserve(poses.size());
    for (std::size_t i = 0; i < poses.size(); ++i) {
        auto h = poses[i];
        const auto &f = frames[i % frames.size()];
        for (auto value : h)
            if (!std::isfinite(value))
                throw std::invalid_argument("Nonfinite projective lattice matrix");
        const auto z = h[6] * (f.width - 1) / 2. + h[7] * (f.height - 1) / 2. + h[8];
        if (!std::isfinite(z) || z == 0)
            throw std::invalid_argument("Projective lattice centre has a pole");
        for (auto &value : h)
            value /= z;
        if (!invert_homography(h))
            throw std::invalid_argument("Singular projective lattice node");
        for (double y : {-.5, double(f.height) - .5})
            for (double x : {-.5, double(f.width) - .5})
                if (!(h[6] * x + h[7] * y + h[8] > 1e-12) || !project(h, {x, y}))
                    throw std::invalid_argument("Projective lattice node crosses ORIGINAL source support");
        poses_.push_back(h);
    }
}
Homography ProjectiveLattice::pose(std::size_t frame, Point2d r) const {
    if (frame >= frames_.size() || !std::isfinite(r.x) || !std::isfinite(r.y))
        throw std::invalid_argument("Invalid projective lattice query");
    const auto &g = domain_;
    const auto u = std::clamp((r.x - g.left) / (g.right - g.left), 0., 1.) * (g.columns - 1),
               v = std::clamp((r.y - g.top) / (g.bottom - g.top), 0., 1.) * (g.rows - 1);
    const auto x = std::min(std::size_t(u), g.columns - 2), y = std::min(std::size_t(v), g.rows - 2);
    const auto a = u - x, b = v - y;
    const auto at = [&](std::size_t xx, std::size_t yy) -> const Homography & {
        return poses_[(yy * g.columns + xx) * frames_.size() + frame];
    };
    Homography out{};
    for (unsigned k = 0; k < 9; ++k)
        out[k] = std::lerp(std::lerp(at(x, y)[k], at(x + 1, y)[k], a),
                           std::lerp(at(x, y + 1)[k], at(x + 1, y + 1)[k], a), b);
    return out;
}
std::optional<Point2d> ProjectiveLattice::reference_point(std::size_t frame, Point2d p,
                                                          std::size_t iterations) const {
    if (frame >= frames_.size() || !iterations || iterations > 128 || !std::isfinite(p.x) ||
        !std::isfinite(p.y) || p.x < -.5 || p.y < -.5 || p.x > frames_[frame].width - .5 ||
        p.y > frames_[frame].height - .5)
        throw std::invalid_argument("Invalid projective lattice original query/budget");
    auto r = project(frames_[frame].pose, p);
    if (!r)
        return {};
    for (std::size_t i = 0; i < iterations; ++i) {
        const auto next = project(pose(frame, *r), p);
        if (!next)
            return {};
        const auto update = std::hypot(next->x - r->x, next->y - r->y);
        r = next;
        if (update <= 1e-7)
            return r;
    }
    return {};
}
} // namespace panorama
