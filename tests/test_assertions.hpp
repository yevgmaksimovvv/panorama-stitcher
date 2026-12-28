#pragma once

#include <exception>
#include <stdexcept>
#include <string>

namespace panorama::testing {
inline void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}

inline void require(bool condition, const std::string &message) {
    if (!condition)
        throw std::runtime_error(message);
}

// The caller chooses the expected exception. Any other type must reach the runner.
template<class Exception>
constexpr auto expect_throw(const char *message) {
    return [message](auto operation) {
        try {
            operation();
        } catch (const Exception &) {
            return;
        }
        throw std::runtime_error(message);
    };
}
} // namespace panorama::testing
