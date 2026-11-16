#pragma once
#include "panorama/geometry.hpp"
#include <algorithm>
#include <cmath>
#include <span>
#include <stdexcept>
#include <vector>

namespace verification {
// Pixelwise intensity conversion has no spatial support. Native matching
// reads bilinear samples; source structure additionally samples p +/- 1.
// Translation search and its analytic refinement NEVER leave [-R,R]^2.
// Reserving the closed rectangle of bilinear neighbours therefore covers ALL
// coarse/subpixel basins, including failed candidates and reverse matching.
class NativeReadReservation {
    struct Raster {
        std::size_t width, height, marked = 0;
        std::vector<std::uint8_t> pixels;
        std::vector<std::uint32_t> integral;
        std::vector<std::int32_t> difference;
    };
    std::vector<Raster> frames_;
    bool frozen_ = false;
    bool deferred_ = false;
    std::size_t rectangles_ = 0, difference_cells_ = 0;
    void require_readable() const {
        if (deferred_ && !frozen_)
            throw std::logic_error("Deferred heldout reservation must be frozen before querying");
    }
    struct Bounds {
        std::size_t left, top, right, bottom;
    };
    std::optional<Bounds> bounds(std::size_t frame, panorama::Point2d p, double radius) const {
        if (frame >= frames_.size() || !std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(radius) ||
            radius < 0 || radius > 32)
            throw std::invalid_argument("Invalid native read footprint");
        const auto &r = frames_[frame];
        const auto low_x = std::floor(p.x - radius), low_y = std::floor(p.y - radius);
        const auto high_x = std::floor(p.x + radius) + 1, high_y = std::floor(p.y + radius) + 1;
        if (high_x < 0 || high_y < 0 || low_x >= r.width || low_y >= r.height)
            return {};
        const auto left = std::size_t(std::max(0., low_x)), top = std::size_t(std::max(0., low_y));
        const auto right = std::size_t(std::min(double(r.width - 1), high_x));
        const auto bottom = std::size_t(std::min(double(r.height - 1), high_y));
        return Bounds{left, top, right, bottom};
    }
    template <class Visit>
    void box(std::size_t frame, panorama::Point2d p, double radius, const Visit &visit) const {
        const auto b = bounds(frame, p, radius);
        if (!b)
            return;
        const auto &r = frames_[frame];
        for (auto y = b->top; y <= b->bottom; ++y)
            for (auto x = b->left; x <= b->right; ++x)
                visit(y * r.width + x);
    }

  public:
    explicit NativeReadReservation(std::span<const std::array<std::size_t, 2>> sizes, bool deferred = false)
        : deferred_(deferred) {
        if (sizes.empty() || sizes.size() > 15)
            throw std::invalid_argument("Invalid native reservation source count");
        std::size_t total = 0;
        for (auto size : sizes) {
            const auto [width, height] = size;
            if (!width || !height || width > 32'000'000 / height || total > 32'000'000 - width * height)
                throw std::length_error("Native read reservation pixel budget exceeded");
            total += width * height;
            frames_.push_back({width, height, 0, std::vector<std::uint8_t>(width * height), {}, {}});
        }
    }
    void reserve(std::size_t frame, panorama::Point2d p, double radius) {
        if (frozen_)
            throw std::logic_error("Cannot modify an immutable heldout read reservation");
        if (deferred_) {
            const auto b = bounds(frame, p, radius);
            if (!b)
                return;
            if (rectangles_ >= 2'000'000)
                throw std::length_error("Heldout rectangle work budget exceeded");
            auto &r = frames_[frame];
            const auto stride = r.width + 1;
            if (r.difference.empty()) {
                if (stride > 64'000'000 / (r.height + 1) ||
                    difference_cells_ > 64'000'000 - stride * (r.height + 1))
                    throw std::length_error("Heldout difference-mask work budget exceeded");
                r.difference.assign(stride * (r.height + 1), 0);
                difference_cells_ += r.difference.size();
            }
            ++r.difference[b->top * stride + b->left];
            --r.difference[b->top * stride + b->right + 1];
            --r.difference[(b->bottom + 1) * stride + b->left];
            ++r.difference[(b->bottom + 1) * stride + b->right + 1];
            ++rectangles_;
            return;
        }
        box(frame, p, radius, [&](auto pixel) {
            auto &r = frames_[frame];
            if (!r.pixels[pixel]) {
                r.pixels[pixel] = 1;
                ++r.marked;
            }
        });
    }
    bool overlaps(std::size_t frame, panorama::Point2d p, double radius) const {
        require_readable();
        const auto b = bounds(frame, p, radius);
        if (!b)
            return false;
        const auto &r = frames_[frame];
        if (!r.marked)
            return false;
        if (!r.integral.empty()) {
            const auto stride = r.width + 1;
            const auto br = r.integral[(b->bottom + 1) * stride + b->right + 1],
                       tl = r.integral[b->top * stride + b->left];
            const auto tr = r.integral[b->top * stride + b->right + 1],
                       bl = r.integral[(b->bottom + 1) * stride + b->left];
            return std::uint64_t(br) + tl > std::uint64_t(tr) + bl;
        }
        for (auto y = b->top; y <= b->bottom; ++y)
            for (auto x = b->left; x <= b->right; ++x)
                if (r.pixels[y * r.width + x])
                    return true;
        return false;
    }
    // Exact integer summed-area tables. Immutable after construction: a stale
    // prefix can never silently admit newly reserved pixels. Build into a
    // temporary first, so allocation failure leaves the mutable mask intact.
    void freeze() {
        if (frozen_)
            return;
        if (deferred_)
            for (auto &r : frames_)
                if (!r.difference.empty()) {
                    // Integrate a COPY. A failed allocation or check can be retried
                    // without interpreting an already integrated buffer as deltas.
                    auto counts = r.difference;
                    const auto stride = r.width + 1;
                    std::vector<std::uint8_t> marked(r.width * r.height);
                    std::size_t count = 0;
                    for (std::size_t y = 0; y < r.height; ++y) {
                        std::int64_t row = 0;
                        for (std::size_t x = 0; x < r.width; ++x) {
                            row += counts[y * stride + x];
                            const auto value = row + (y ? counts[(y - 1) * stride + x] : 0);
                            if (value < 0 || value > std::int64_t(rectangles_))
                                throw std::logic_error("Invalid heldout rectangle union");
                            counts[y * stride + x] = std::int32_t(value);
                            marked[y * r.width + x] = value > 0;
                            count += value > 0;
                        }
                    }
                    r.pixels = std::move(marked);
                    r.marked = count;
                }
        std::vector<std::vector<std::uint32_t>> prefixes(frames_.size());
        std::size_t allocated = 0;
        for (std::size_t f = 0; f < frames_.size(); ++f) {
            const auto &r = frames_[f];
            if (!r.marked)
                continue;
            const auto stride = r.width + 1;
            if (stride > 64'000'000 / (r.height + 1) || allocated > 64'000'000 - stride * (r.height + 1))
                throw std::length_error("Heldout integral-mask work budget exceeded");
            allocated += stride * (r.height + 1);
            auto &prefix = prefixes[f];
            prefix.assign(stride * (r.height + 1), 0);
            for (std::size_t y = 0; y < r.height; ++y) {
                std::uint32_t row = 0;
                for (std::size_t x = 0; x < r.width; ++x) {
                    row += r.pixels[y * r.width + x];
                    prefix[(y + 1) * stride + x + 1] = prefix[y * stride + x + 1] + row;
                }
            }
            if (prefix.back() != r.marked)
                throw std::logic_error("Heldout integral mask lost reserved pixels");
        }
        for (std::size_t f = 0; f < frames_.size(); ++f)
            frames_[f].integral = std::move(prefixes[f]);
        frozen_ = true;
        for (auto &r : frames_)
            std::vector<std::int32_t>().swap(r.difference);
    }
    bool reserved_pixel(std::size_t frame, std::size_t x, std::size_t y) const {
        require_readable();
        if (frame >= frames_.size() || x >= frames_[frame].width || y >= frames_[frame].height)
            throw std::out_of_range("Native reservation pixel outside original image");
        return frames_[frame].pixels[y * frames_[frame].width + x] != 0;
    }
    std::size_t count(std::size_t frame) const {
        require_readable();
        return frames_.at(frame).marked;
    }
};
inline std::vector<std::array<int, 2>> native_square_offsets(std::size_t radius) {
    if (radius > 12)
        throw std::invalid_argument("Native footprint window budget exceeded");
    std::vector<std::array<int, 2>> out;
    for (int y = -int(radius); y <= int(radius); ++y)
        for (int x = -int(radius); x <= int(radius); ++x)
            out.push_back({x, y});
    return out;
}
template <class Mapper, class Visit>
bool visit_native_direction_reads(std::size_t source, std::size_t target, panorama::Point2d centre,
                                  std::span<const std::array<int, 2>> offsets, std::size_t search_radius,
                                  const Mapper &map, const Visit &visit) {
    if (offsets.empty() || offsets.size() > 625 || search_radius < 2 || search_radius > 24)
        throw std::invalid_argument("Invalid native direction read budget");
    for (auto offset : offsets) {
        const panorama::Point2d p{centre.x + offset[0], centre.y + offset[1]};
        visit(source, p, 1.); // Value and central-difference source gradients, all bilinear neighbours.
        const auto q = map(p);
        if (!q)
            return false;
        visit(target, *q, double(search_radius));
    }
    return true;
}
struct NativePairReadAudit {
    bool forward_known = false, reverse_known = false;
    bool forward_overlap = false, reverse_overlap = false;
    bool disjoint() const { return forward_known && reverse_known && !forward_overlap && !reverse_overlap; }
};
// Admission is geometric. Check BOTH full search footprints against the
// immutable heldout reservation; a small matching residual never overrides it.
template <class Forward, class Reverse>
NativePairReadAudit
audit_native_pair_reads(const NativeReadReservation &reserved, std::size_t source, std::size_t target,
                        panorama::Point2d source_centre, panorama::Point2d target_centre,
                        std::span<const std::array<int, 2>> forward_offsets,
                        std::span<const std::array<int, 2>> reverse_offsets, std::size_t search_radius,
                        const Forward &forward, const Reverse &reverse) {
    NativePairReadAudit out;
    out.forward_known = visit_native_direction_reads(
        source, target, source_centre, forward_offsets, search_radius, forward,
        [&](auto f, auto p, auto r) { out.forward_overlap |= reserved.overlaps(f, p, r); });
    out.reverse_known = visit_native_direction_reads(
        target, source, target_centre, reverse_offsets, search_radius, reverse,
        [&](auto f, auto p, auto r) { out.reverse_overlap |= reserved.overlaps(f, p, r); });
    return out;
}
} // namespace verification
