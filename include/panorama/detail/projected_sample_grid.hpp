#pragma once

#include <array>
#include <cassert>
#include <cstddef>
#include <memory>
#include <vector>

namespace panorama::detail {
// Angular samples tend to occupy contiguous parts of a scanline. Allocate a
// block only when a projected aperture actually contributes to it. A missing
// sample still has exactly the same representation as a dense empty cell.
template<class Sample>
class ProjectedSampleGrid {
public:
    explicit ProjectedSampleGrid(std::size_t size,Sample missing={})
        : size_(size),missing_(missing),pages_(size/page_size+(size%page_size!=0)) {}

    [[nodiscard]] const Sample &operator[](std::size_t index) const {
        assert(index<size_);
        const auto &page=pages_[index/page_size];
        return page ? (*page)[index%page_size] : missing_;
    }

    void set(std::size_t index,Sample sample) {
        assert(index<size_);
        auto &page=pages_[index/page_size];
        if (!page) {
            page=std::make_unique_for_overwrite<std::array<Sample,page_size>>();
            page->fill(missing_);
        }
        (*page)[index%page_size]=sample;
    }

private:
    static constexpr std::size_t page_size=256;
    std::size_t size_;
    Sample missing_;
    std::vector<std::unique_ptr<std::array<Sample,page_size>>> pages_;
};
} // namespace panorama::detail
