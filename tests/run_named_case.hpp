#pragma once

#include <exception>
#include <initializer_list>
#include <iostream>
#include <string_view>

namespace panorama::testing {
struct NamedCase {
    std::string_view name;
    void (*run)();
};

struct Messages {
    std::string_view usage;
    std::string_view unknown;
    std::string_view prefix{};
    std::string_view suffix{};
};

inline int run_named_case(int argc, char **argv, Messages messages, std::initializer_list<NamedCase> cases) {
    if (argc != 2) {
        std::cerr << messages.usage << '\n';
        return 1;
    }
    const std::string_view name = argv[1];
    for (const auto &test : cases) {
        if (test.name != name)
            continue;
        try {
            test.run();
            if (!messages.prefix.empty() || !messages.suffix.empty())
                std::cout << messages.prefix << name << messages.suffix;
            return 0;
        } catch (const std::exception &error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    std::cerr << messages.unknown << '\n';
    return 1;
}
} // namespace panorama::testing
