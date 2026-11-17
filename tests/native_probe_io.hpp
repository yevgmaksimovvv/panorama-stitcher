#pragma once
#include "panorama/codecs.hpp"
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace verification::native_io {
namespace fs = std::filesystem;
inline void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
inline std::vector<std::string> row(std::string_view line) {
    std::vector<std::string> out;
    std::string field;
    bool quoted = false, closed = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const auto c = line[i];
        if (quoted) {
            if (c != '"')
                field += c;
            else if (i + 1 < line.size() && line[i + 1] == '"') {
                field += c;
                ++i;
            } else {
                quoted = false;
                closed = true;
            }
        } else if (c == ',') {
            out.push_back(field);
            field.clear();
            closed = false;
        } else if (c == '"') {
            require(field.empty() && !closed, "Malformed native probe CSV quote");
            quoted = true;
        } else {
            require(!closed, "Native probe text after CSV quote");
            field += c;
        }
    }
    require(!quoted, "Unclosed native probe CSV quote");
    out.push_back(field);
    return out;
}
inline std::string quote(const std::string &s) {
    std::string out = "\"";
    for (auto c : s) {
        out += c;
        if (c == '"')
            out += '"';
    }
    return out + '"';
}
using Table = std::vector<std::vector<std::string>>;
inline Table csv(const fs::path &p, std::size_t columns, std::uintmax_t maximum_bytes = 1'000'000) {
    require(fs::file_size(p) < maximum_bytes, "Oversize native probe metadata");
    std::ifstream in(p);
    std::string line;
    require(bool(std::getline(in, line)) && row(line).size() == columns, "Invalid native probe CSV header");
    Table out;
    while (std::getline(in, line)) {
        auto r = row(line);
        require(r.size() == columns, "Native probe CSV schema changed");
        out.push_back(std::move(r));
    }
    require(!in.bad(), "Native probe metadata read failed");
    return out;
}
struct CameraTable {
    Table rows;
    bool division = false;
};
inline CameraTable camera_csv(const fs::path &p, std::size_t pinhole_columns) {
    std::ifstream input(p);
    std::string header;
    require(bool(std::getline(input, header)), "Missing camera CSV header");
    const auto fields = row(header);
    const bool division = fields.size() == pinhole_columns + 2;
    require(fields.size() == pinhole_columns ||
                (division && fields[pinhole_columns] == "division_coefficient" &&
                 fields[pinhole_columns + 1] == "division_radius_squared"),
            "Unknown camera sensor-model schema");
    return {csv(p, fields.size()), division};
}
inline double number(const std::string &s) {
    std::size_t n = 0;
    const auto value = std::stod(s, &n);
    require(n == s.size() && std::isfinite(value), "Invalid native probe number");
    return value;
}
inline std::size_t index(const std::string &s) {
    const auto v = number(s);
    require(v >= 0 && v <= 256'000'000 && std::floor(v) == v, "Invalid native probe index");
    return std::size_t(v);
}
inline void finish(std::ofstream &out) {
    out.flush();
    require(bool(out), "Cannot save native probe evidence");
}
inline std::vector<std::array<float, 3>> pfm(const fs::path &p, std::size_t width, std::size_t height) {
    std::ifstream in(p, std::ios::binary);
    std::string magic;
    std::size_t w = 0, h = 0;
    double scale = 0;
    in >> magic >> w >> h >> scale;
    require(in && magic == "PF" && w == width && h == height && std::abs(scale) == 1 && in.get() == '\n',
            "Invalid native input PFM");
    std::vector<std::array<float, 3>> out(width * height);
    std::vector<unsigned char> bytes(12 * width);
    for (std::size_t y = height; y-- > 0;) {
        in.read(reinterpret_cast<char *>(bytes.data()), std::streamsize(bytes.size()));
        require(bool(in), "Truncated native PFM");
        for (std::size_t x = 0; x < width; ++x)
            for (std::size_t c = 0; c < 3; ++c) {
                const auto offset = 4 * (3 * x + c);
                std::uint32_t bits = 0;
                for (std::size_t b = 0; b < 4; ++b)
                    bits |= std::uint32_t(bytes[offset + (scale < 0 ? b : 3 - b)]) << (8 * b);
                const auto v = std::bit_cast<float>(bits);
                require(std::isfinite(v), "Nonfinite native input PFM");
                out[y * width + x][c] = v;
            }
    }
    require(in.peek() == std::char_traits<char>::eof(), "Extra native PFM data");
    return out;
}
inline void write_offset(const fs::path &p, std::size_t width, std::size_t height,
                         std::span<const double> values) {
    require(values.size() == width * height, "Offset binary dimensions differ");
    std::ofstream out(p, std::ios::binary);
    out << "NATIVE_OFFSET_F64_LE_V1\n" << width << ' ' << height << '\n';
    std::vector<unsigned char> bytes(8 * width);
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            const auto value = values[y * width + x];
            require(std::isfinite(value), "Nonfinite native double offset");
            const auto bits = std::bit_cast<std::uint64_t>(value);
            for (std::size_t b = 0; b < 8; ++b)
                bytes[8 * x + b] = std::uint8_t(bits >> (8 * b));
        }
        out.write(reinterpret_cast<const char *>(bytes.data()), std::streamsize(bytes.size()));
    }
    finish(out);
}
} // namespace verification::native_io
