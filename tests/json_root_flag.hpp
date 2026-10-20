#pragma once
#include <cctype>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace verification {
// Extracts one plain-ASCII root boolean from our generated JSON evidence.
// This is not a general JSON validator. Nested fields and quoted text cannot
// override the root flag; duplicates, wrong types and broken nesting fail closed.
inline bool json_root_flag(std::string_view text, std::string_view key) {
    const auto fail = []() -> void { throw std::runtime_error("Malformed or missing root JSON boolean"); };
    if (text.size() > 16'000'000 || key.empty())
        fail();
    const auto skip_space = [&](std::size_t i) {
        while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i])))
            ++i;
        return i;
    };
    const auto first = skip_space(0);
    if (first == text.size() || text[first] != '{')
        fail();
    std::vector<char> nesting;
    std::optional<bool> result;
    bool ended = false;
    for (std::size_t i = first; i < text.size(); ++i) {
        const char c = text[i];
        if (ended) {
            if (!std::isspace(static_cast<unsigned char>(c)))
                fail();
            continue;
        }
        if (c == '"') {
            const auto start = ++i;
            bool escaped = false;
            while (i < text.size() && text[i] != '"') {
                if (text[i] == '\\') {
                    escaped = true;
                    if (++i == text.size())
                        fail();
                }
                ++i;
            }
            if (i == text.size())
                fail();
            if (nesting.size() == 1 && !escaped && text.substr(start, i - start) == key) {
                auto at = skip_space(i + 1);
                if (at < text.size() && text[at] == ':') {
                    if (result)
                        fail();
                    at = skip_space(at + 1);
                    const auto is_true = text.substr(at, 4) == "true", is_false = text.substr(at, 5) == "false";
                    if (!is_true && !is_false)
                        fail();
                    const auto after = skip_space(at + (is_true ? 4 : 5));
                    if (after == text.size() || (text[after] != ',' && text[after] != '}'))
                        fail();
                    result = is_true;
                }
            }
        } else if (c == '{' || c == '[') {
            if (nesting.size() >= 128)
                fail();
            nesting.push_back(c);
        } else if (c == '}' || c == ']') {
            if (nesting.empty() || nesting.back() != (c == '}' ? '{' : '['))
                fail();
            nesting.pop_back();
            ended = nesting.empty();
        }
    }
    if (!ended || !nesting.empty() || !result)
        fail();
    return *result;
}
} // namespace verification
