#pragma once

#include <cstddef>
#include <initializer_list>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace step_cli_test {
struct NumberCase {
    std::string_view option, low, high;
    const char *nonfinite_error = nullptr; // Only floating-point options parse NaN and infinity.
};

template <class Run>
std::size_t check_numbers(Run run, const std::vector<std::string_view> &prefix, const char *invalid,
                          const char *guard, std::initializer_list<NumberCase> cases) {
    std::size_t count = 0;
    // All five commands validate the configuration before protecting the source directory.
    // Reaching that guard proves acceptance without decoding images or writing output.
    for (const auto &[option, low, high, nonfinite_error] : cases) {
        const auto check = [&](std::optional<std::string_view> value, const std::string &message) {
            auto args = prefix;
            args.push_back(option);
            if (value)
                args.push_back(*value);
            std::ostringstream out, err;
            const auto expected = std::string(prefix.front()) + ": " + message + "\n";
            if (run(args, out, err) != 2 || !out.str().empty() || err.str() != expected)
                throw std::runtime_error(std::string(option) + " " + std::string(value.value_or("<missing>")) +
                                         " expected " + expected + "got " + err.str());
            ++count;
        };
        check(low, guard);
        check(high, guard);
        check(std::nullopt, "Missing option value: " + std::string(option));
        const auto syntax = std::string(invalid) + ": " + std::string(option);
        for (auto value : {"", "1x", "+1", nonfinite_error ? "1e999" : "18446744073709551616"})
            check(value, syntax);
        for (auto value : {"nan", "inf", "-inf"})
            check(value, nonfinite_error ? nonfinite_error : syntax);
    }
    return count;
}
} // namespace step_cli_test
