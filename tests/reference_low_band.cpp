#include "reference_low_band.hpp"
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace verification {
std::map<std::size_t, BandReferenceColour> reference_low_band(std::size_t width, std::size_t height, std::size_t radius,
                                                              std::span<const std::size_t> requested,
                                                              const BandReferencePixel &sample) {
    if (!width || !height || width > 8000000 / height || !radius || radius > 64 || !sample)
        throw std::invalid_argument("Invalid independent low-band reference dimensions");
    std::vector<std::uint8_t> needed(width * height);
    for (const auto p : requested) {
        if (p >= needed.size() || needed[p])
            throw std::invalid_argument("Duplicate/out-of-bounds independent band request");
        needed[p] = 1;
    }
    std::map<std::size_t, BandReferenceColour> result;
    const auto side = 2 * radius + 1;
    if (width < side || height < side || requested.empty())
        return result;
    const auto count = side * side;
    std::vector<BandReferenceColour> ring(side * width), column(width), row(width);
    std::vector<std::size_t> ring_support(side * width), column_support(width);
    std::vector<std::uint8_t> row_support(width);
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            const auto value = sample(x, y);
            row_support[x] = bool(value);
            row[x] = value.value_or(BandReferenceColour{});
            for (const auto v : row[x])
                if (!std::isfinite(v))
                    throw std::invalid_argument("Nonfinite independent band source");
        }
        BandReferenceColour sum{};
        std::size_t support = 0;
        for (std::size_t x = 0; x < width; ++x) {
            for (std::size_t c = 0; c < 3; ++c) {
                sum[c] += row[x][c];
                if (x >= side)
                    sum[c] -= row[x - side][c];
            }
            support += row_support[x];
            if (x >= side)
                support -= row_support[x - side];
            if (x + 1 < side)
                continue;
            const auto center_x = x - radius, r = (y % side) * width + center_x;
            for (std::size_t c = 0; c < 3; ++c) {
                column[center_x][c] += sum[c] - ring[r][c];
                ring[r][c] = sum[c];
            }
            column_support[center_x] += support;
            column_support[center_x] -= ring_support[r];
            ring_support[r] = support;
            if (y + 1 < side)
                continue;
            const auto p = (y - radius) * width + center_x;
            if (needed[p] && column_support[center_x] == count) {
                auto value = column[center_x];
                for (auto &v : value)
                    v /= count;
                result.emplace(p, value);
            }
        }
    }
    return result;
}
} // namespace verification
