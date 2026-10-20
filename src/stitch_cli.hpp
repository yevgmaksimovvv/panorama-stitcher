#pragma once
#include <functional>
#include <iosfwd>
#include <span>
#include <string_view>

namespace panorama {
struct RegionalPairAlignment;
struct RegionalComposition;
using RegionalStitchObserver = std::function<void(const RegionalPairAlignment &, const RegionalComposition &)>;
// Read-only completed-result observer for an embedded inspector or verifier.
// No models or reference geometry can be supplied through this interface.
int run_stitch_pair(std::span<const std::string_view> args, std::ostream &out, std::ostream &err,
                    const RegionalStitchObserver &observer = {});
} // namespace panorama
