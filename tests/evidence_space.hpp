#pragma once
#include <cstdint>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>

namespace verification {
inline bool evidence_budget_available(std::uintmax_t available, std::uintmax_t required) {
    return required > 0 && available != std::numeric_limits<std::uintmax_t>::max() && available >= required;
}
inline void require_evidence_space(std::filesystem::path destination, std::uintmax_t required) {
    destination = std::filesystem::absolute(destination);
    while (!std::filesystem::exists(destination)) {
        const auto parent = destination.parent_path();
        if (parent == destination)
            throw std::runtime_error("ENVIRONMENT: cannot inspect evidence destination volume");
        destination = parent;
    }
    const auto info = std::filesystem::space(destination);
    if (!evidence_budget_available(info.available, required))
        throw std::runtime_error(
            "ENVIRONMENT: insufficient evidence disk budget; required=" + std::to_string(required) +
            " available=" + std::to_string(info.available) + ". No new evidence directory is created.");
}
} // namespace verification
