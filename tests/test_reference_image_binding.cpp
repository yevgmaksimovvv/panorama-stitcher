#include "reference_image_binding.hpp"
#include <array>
#include <iostream>

namespace {
template <class F> void rejects(F action) {
    try {
        action();
    } catch (const std::runtime_error &) {
        return;
    }
    throw std::runtime_error("Invalid reference identity was accepted");
}
}
int main() {
    try {
        using panorama::RgbImage;
        const std::array<RgbImage, 3> reference{{{1, 1, {12, 23, 34}},
                                                {1, 1, {23, 34, 45}},
                                                {1, 1, {34, 45, 56}}}};
        auto acquired = std::array{reference[2], reference[0], reference[1]};
        if (verification::bind_reference_images(acquired, reference) != std::vector<std::size_t>{2, 0, 1})
            throw std::runtime_error("Reordered image pixels were bound by ordinal position");
        acquired[0].pixels[0] ^= 1;
        rejects([&] { verification::bind_reference_images(acquired, reference); });
        acquired[0] = acquired[1];
        rejects([&] { verification::bind_reference_images(acquired, reference); });
        auto ambiguous = reference;
        ambiguous[1] = ambiguous[0];
        rejects([&] { verification::bind_reference_images(ambiguous, ambiguous); });
        acquired = reference;
        acquired[0].width = 3;
        rejects([&] { verification::bind_reference_images(acquired, reference); });
        std::cout << "Reference binding: permutation, pixel substitution, reuse, ambiguity and dimensions passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
