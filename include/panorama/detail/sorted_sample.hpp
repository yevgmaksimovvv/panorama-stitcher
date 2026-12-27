#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace panorama::detail {
// Copy observations whose order is significant, or take ownership of a scratch vector.
class SortedSample {
  public:
    explicit SortedSample(std::vector<double> values) : values_(std::move(values)) {
        std::sort(values_.begin(), values_.end());
    }

    std::size_t size() const { return values_.size(); }

    // Select an observed value, without interpolation between adjacent ranks.
    double lower(double p, double empty) const {
        return values_.empty() ? empty : values_[std::size_t(std::floor(position(p)))];
    }
    double upper(double p, double empty) const {
        return values_.empty() ? empty : values_[std::size_t(std::ceil(position(p)))];
    }

  private:
    double position(double p) const {
        if (!(p >= 0 && p <= 1))
            throw std::invalid_argument("Quantile probability outside [0,1]");
        return p * (values_.size() - 1);
    }
    std::vector<double> values_;
};
} // namespace panorama::detail
