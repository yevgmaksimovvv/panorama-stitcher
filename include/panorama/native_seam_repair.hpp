#pragma once
#include "panorama/native_render.hpp"
#include <optional>
namespace panorama {
struct NativeRepairSample {
    std::array<float, 3> colour{};
    bool native_clipped = false;
};
using NativeRepairSampler = std::function<std::optional<NativeRepairSample>(std::size_t source, std::size_t pixel)>;
void validate_native_repair_config(const NativeRepairConfig &config);
// Repair INITIAL infeasible primary seams using our directed binary cuts.
// Only the two existing source labels inside a bounded component envelope may
// change. Other sources and all outer observations remain fixed. The original
// footprint union, geometric maps, colour maps and threshold never change.
// Infeasible/work-limited cuts leave unresolved edges as failures, not passes.
void repair_native_primary_seams(NativePrimaryComposition &field, const NativeRepairConfig &config,
                                 const NativeRepairSampler &sample);
} // namespace panorama
