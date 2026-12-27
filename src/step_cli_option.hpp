#pragma once

#include <charconv>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace panorama::step_cli {
struct OptionValue {
    std::string_view name;
    std::span<const std::string_view> remaining;
    const char *invalid_number;

    std::string_view text() const {
        if (remaining.empty())
            throw std::invalid_argument("Missing option value");
        return remaining.front();
    }

    template <class T> T number() const {
        if (remaining.empty())
            throw std::invalid_argument("Missing option value: " + std::string(name));
        const auto value = remaining.front();
        if (!value.empty()) {
            T result{};
            const auto last = value.data() + value.size();
            const auto [end, error] = std::from_chars(value.data(), last, result);
            if (error == std::errc{} && end == last)
                return result;
        }
        throw std::invalid_argument(std::string(invalid_number) + ": " + std::string(name));
    }

    // A trailing unknown option historically reported a missing value first.
    std::invalid_argument unknown(const char *message) const {
        return std::invalid_argument(remaining.empty() ? "Missing option value" : message);
    }
};
} // namespace panorama::step_cli
