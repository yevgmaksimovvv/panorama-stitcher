#include "fisheye_commands.hpp"

#include <fstream>
#include <map>

namespace panorama::fisheye_cli {
namespace {
namespace fs = std::filesystem;
constexpr std::size_t selection_limit = 4096;
constexpr auto selection_key = U"selected_for_aperture_and_plane_diagnostics";

// Validate the whole record, including unused values. Only root fields reach the
// decision and the independent replay. Views into the record never escape read_rig_selection.
class SelectionReader {
    using Fields = std::map<std::u32string, std::string_view>;
    std::string_view input;

    static void check(bool valid) {
        if (!valid)
            throw std::runtime_error("Malformed fisheye selection JSON");
    }

    char peek() const { return input.empty() ? '\0' : input.front(); }

    unsigned char next() {
        check(!input.empty());
        const auto c = static_cast<unsigned char>(input.front());
        input.remove_prefix(1);
        return c;
    }

    bool take(char c) {
        if (peek() != c)
            return false;
        input.remove_prefix(1);
        return true;
    }

    void space() {
        while (take(' ') || take('\n') || take('\r') || take('\t')) {}
    }

    char32_t hex_quad() {
        check(input.size() >= 4);
        unsigned value = 0;
        const auto end = input.data() + 4;
        const auto parsed = std::from_chars(input.data(), end, value, 16);
        check(parsed.ec == std::errc{} && parsed.ptr == end);
        input.remove_prefix(4);
        return value;
    }

    char32_t escape() {
        const auto c = next();
        if (c != 'u') {
            constexpr std::string_view codes = "\"\\/bfnrt";
            const auto i = codes.find(char(c));
            check(i != codes.npos);
            return U"\"\\/\b\f\n\r\t"[i];
        }
        const auto first = hex_quad();
        if (first < 0xd800 || first > 0xdfff)
            return first;
        check(first < 0xdc00 && take('\\') && take('u'));
        const auto second = hex_quad();
        check(second >= 0xdc00 && second <= 0xdfff);
        return 0x10000 + (first - 0xd800) * 1024 + (second - 0xdc00);
    }

    char32_t character() {
        const auto c = next();
        check(c >= 0x20);
        if (c == '\\')
            return escape();
        if (c < 0x80)
            return c;
        check(c >= 0xc2 && c <= 0xf4);
        const int length = c < 0xe0 ? 2 : c < 0xf0 ? 3 : 4;
        char32_t code = c & (0x7f >> length);
        for (int i = 1; i < length; ++i) {
            const auto byte = next();
            check((byte & 0xc0) == 0x80);
            code = (code << 6) | (byte & 0x3f);
        }
        check((length < 3 || code >= 0x800) && (length < 4 || code >= 0x10000));
        check(code <= 0x10ffff && (code < 0xd800 || code > 0xdfff));
        return code;
    }

    std::u32string string() {
        check(take('"'));
        std::u32string result;
        while (!take('"'))
            result.push_back(character());
        return result;
    }

    void digits() {
        const auto n = input.find_first_not_of("0123456789");
        check(!input.empty() && n != 0);
        input.remove_prefix(n == input.npos ? input.size() : n);
    }

    void number() {
        take('-');
        if (!take('0'))
            digits();
        if (take('.'))
            digits();
        if (take('e') || take('E')) {
            if (!take('-'))
                take('+');
            digits();
        }
    }

    void value(unsigned depth) {
        // A byte cap alone would still allow thousands of recursive calls.
        if (depth > 64)
            throw std::runtime_error("Fisheye selection nesting limit exceeded");
        if (peek() == '{') {
            object(depth);
        } else if (take('[')) {
            space();
            if (take(']'))
                return;
            do {
                space();
                value(depth + 1);
                space();
            } while (take(','));
            check(take(']'));
        } else if (peek() == '"') {
            string();
        } else if (input.starts_with("true") || input.starts_with("null")) {
            input.remove_prefix(4);
        } else if (input.starts_with("false")) {
            input.remove_prefix(5);
        } else {
            number();
        }
    }

    Fields object(unsigned depth) {
        check(take('{'));
        space();
        Fields fields;
        if (take('}'))
            return fields;
        do {
            space();
            auto key = string();
            space();
            check(take(':'));
            space();
            const auto start = input;
            value(depth + 1);
            const auto token = start.substr(0, start.size() - input.size());
            if (!fields.emplace(std::move(key), token).second)
                throw std::runtime_error("Duplicate field in fisheye selection");
            space();
        } while (take(','));
        check(take('}'));
        return fields;
    }

public:
    explicit SelectionReader(std::string_view record) : input(record) {}

    RigSelection read() {
        space();
        auto fields = object(0);
        space();
        check(input.empty());
        const auto it = fields.find(selection_key);
        if (it == fields.end())
            throw std::runtime_error("Missing top-level fisheye selection flag");
        if (it->second != "true" && it->second != "false")
            throw std::runtime_error("Fisheye selection flag must be boolean");
        return {it->second == "true", std::string(fields[U"independent_windows"]),
                std::string(fields[U"independent_gained"]), std::string(fields[U"overlapping_rgb_windows"])};
    }
};
} // namespace

RigSelection read_rig_selection(const fs::path &path) {
    try {
        if (!fs::is_regular_file(path))
            throw std::runtime_error("Missing or unreadable fisheye selection");
        std::array<char, selection_limit> bytes;
        std::ifstream input(path, std::ios::binary);
        input.read(bytes.data(), bytes.size());
        if (input.bad() || (!input && !input.eof()))
            throw std::runtime_error("Unreadable fisheye selection");
        if (input.gcount() == selection_limit)
            throw std::runtime_error("Oversize fisheye selection");
        return SelectionReader({bytes.data(), std::size_t(input.gcount())}).read();
    } catch (const std::runtime_error &error) {
        throw std::runtime_error(path.string() + ": " + error.what());
    }
}

fs::path selected_rig(const fs::path &run, const fs::path *chosen_rig) {
    constexpr const char *stages[] = {"dual-optical-centres", "bearing-profile", "radial-profile-joint",
                                       "radial-profile", "radial-shape", "optical-centre"};
    // In-process callers already know the result. Never substitute a different
    // camera (including the unfiltered set in place of retained frames).
    if (chosen_rig) {
        bool belongs = *chosen_rig == run || *chosen_rig == run / "refit";
        for (const auto *stage : stages)
            belongs = belongs || *chosen_rig == run / stage / "refit";
        if (chosen_rig->empty() || !belongs || !fs::is_regular_file(*chosen_rig / "poses.csv"))
            throw std::runtime_error("Chosen camera poses are unavailable for this fisheye run");
        return *chosen_rig;
    }
    for (const auto *stage : stages) {
        const auto dir = run / stage;
        const auto decision = dir / "selection.json";
        if (!fs::is_regular_file(dir / "refit/poses.csv") || !fs::exists(fs::symlink_status(decision)))
            continue;
        if (read_rig_selection(decision).selected)
            return dir / "refit";
    }
    return fs::exists(run / "refit/poses.csv") ? run / "refit" : run;
}
} // namespace panorama::fisheye_cli
