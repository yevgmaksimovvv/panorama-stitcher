#pragma once
#include "panorama/adaptive_alignment.hpp"
#include <deque>

namespace panorama::detail {
// One instance per pass over the pairs of a series. Attempts keep their own
// copies. Never retain grayscale images or change the extraction budget.
class AdaptiveFeatureCache {
public:
    explicit AdaptiveFeatureCache(std::size_t limit = 64 * 1024 * 1024) : limit_(limit) {}
    AdaptivePairAlignment align(const RgbImage &a, const RgbImage &b, const AdaptiveAlignmentConfig &config);
    std::size_t retained_bytes() const { return retained_; }
    std::size_t size() const { return entries_.size(); }

private:
    enum class Pass { base, richer };
    struct Entry {
        const RgbImage *frame;
        std::uint64_t fingerprint;
        Pass pass;
        OrientedConfig config;
        OrientedFeatures features;
    };
    const OrientedFeatures &get(const RgbImage &frame, const FloatImage &gray, Pass pass,
                                const OrientedConfig &config, OrientedFeatures &scratch);
    // Appending the right frame must not invalidate references to the left.
    std::deque<Entry> entries_;
    std::size_t limit_, retained_ = 0;
};
} // namespace panorama::detail
