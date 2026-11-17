#pragma once
#include "panorama/image.hpp"
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace verification {
// Reference matrices belong to acquired pixels, never to filesystem iteration order.
// Return zero-based reference indices, proving a complete, unambiguous bijection.
inline std::vector<std::size_t> bind_reference_images(std::span<const panorama::RgbImage> acquired,
                                                     std::span<const panorama::RgbImage> reference) {
    if (acquired.empty() || acquired.size() != reference.size())
        throw std::runtime_error("Reference image counts differ");
    std::vector<bool> used(reference.size());
    std::vector<std::size_t> binding;
    for (const auto &image : acquired) {
        std::optional<std::size_t> found;
        for (std::size_t r = 0; r < reference.size(); ++r) {
            const auto &candidate = reference[r];
            if (image.width != candidate.width || image.height != candidate.height ||
                image.pixels != candidate.pixels)
                continue;
            if (found)
                throw std::runtime_error("Reference image identity is ambiguous");
            found = r;
        }
        if (!found || used[*found])
            throw std::runtime_error("Reference image identity is missing or reused");
        used[*found] = true;
        binding.push_back(*found);
    }
    return binding;
}
} // namespace verification
