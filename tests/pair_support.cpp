#include "pair_support.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace verification {
namespace {
void require(bool v, const char *text) {
    if (!v)
        throw std::runtime_error(text);
}
template <class T> T numeric(const std::string &s) {
    T v{};
    const auto [p, e] = std::from_chars(s.data(), s.data() + s.size(), v);
    require(e == std::errc{} && p == s.data() + s.size(), "Invalid numeric CSV cell");
    return v;
}
std::vector<std::vector<std::string>> csv(const std::filesystem::path &path, std::size_t count) {
    std::ifstream in(path);
    std::string line;
    require(static_cast<bool>(std::getline(in, line)), "Missing CSV header");
    std::vector<std::vector<std::string>> rows;
    while (std::getline(in, line)) {
        std::istringstream stream(line);
        std::string cell;
        std::vector<std::string> row;
        while (std::getline(stream, cell, ','))
            row.push_back(cell);
        require(row.size() == count, "CSV field count mismatch");
        rows.push_back(std::move(row));
        require(rows.size() <= 10000, "CSV row budget exceeded");
    }
    require(in.eof(), "CSV read failed");
    return rows;
}
std::string token(std::istream &in) {
    while (in >> std::ws && in.peek() == '#') {
        std::string comment;
        std::getline(in, comment);
    }
    std::string s;
    in >> s;
    require(static_cast<bool>(in), "Truncated PPM header");
    return s;
}
} // namespace
panorama::RgbImage read_ppm(const std::filesystem::path &path) {
    std::ifstream in(path, std::ios::binary);
    require(token(in) == "P6", "Only binary RGB PPM fixtures are supported");
    const auto w = numeric<std::size_t>(token(in)), h = numeric<std::size_t>(token(in));
    require(token(in) == "255" && panorama::checked_area(w, h) <= 8'000'000, "Unsupported PPM depth or size");
    char separator = 0;
    in.get(separator);
    require(separator == '\n' || separator == '\r' || separator == ' ' || separator == '\t',
            "Missing PPM raster separator");
    if (separator == '\r' && in.peek() == '\n')
        in.get();
    panorama::RgbImage image{w, h, std::vector<std::uint8_t>(3 * w * h)};
    in.read(reinterpret_cast<char *>(image.pixels.data()), static_cast<std::streamsize>(image.pixels.size()));
    require(static_cast<bool>(in) && in.peek() == std::char_traits<char>::eof(), "Truncated or trailing PPM data");
    return image;
}
std::vector<panorama::Keypoint> read_pair_keypoints(const std::filesystem::path &path) {
    std::vector<panorama::Keypoint> result;
    for (const auto &r : csv(path, 3))
        result.push_back({numeric<std::size_t>(r[0]), numeric<std::size_t>(r[1]), numeric<float>(r[2])});
    return result;
}
std::vector<panorama::PatchDescriptor> read_pair_descriptors(const std::filesystem::path &path) {
    std::vector<panorama::PatchDescriptor> result;
    for (const auto &r : csv(path, 87)) {
        panorama::PatchDescriptor d;
        d.keypoint_index = numeric<std::size_t>(r[0]);
        d.point = {numeric<std::size_t>(r[1]), numeric<std::size_t>(r[2]), numeric<float>(r[3])};
        d.mean = numeric<double>(r[4]);
        d.stddev = numeric<double>(r[5]);
        for (std::size_t i = 0; i < 81; ++i)
            d.values[i] = numeric<float>(r[i + 6]);
        result.push_back(d);
    }
    return result;
}
std::vector<ParsedProposal> read_pair_proposals(const std::filesystem::path &path) {
    std::vector<ParsedProposal> result;
    for (const auto &r : csv(path, 6))
        result.push_back({numeric<std::size_t>(r[0]), numeric<std::size_t>(r[1]), numeric<double>(r[2]),
                          numeric<double>(r[3]), numeric<double>(r[4]), r[5]});
    return result;
}
ReferenceHomography read_reference_homography(const std::filesystem::path &path) {
    std::ifstream in(path);
    ReferenceHomography h{};
    for (auto &v : h)
        require(static_cast<bool>(in >> v) && std::isfinite(v), "Invalid reference homography");
    require((in >> std::ws).eof(), "Trailing reference homography data");
    return h;
}
ReferenceHomography inverse_reference_homography(const ReferenceHomography &h) {
    const double a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], i = h[7], j = h[8];
    const double determinant = a * (e * j - f * i) - b * (d * j - f * g) + c * (d * i - e * g);
    require(std::isfinite(determinant) && determinant != 0, "Singular reference homography");
    ReferenceHomography out{e * j - f * i, c * i - b * j, b * f - c * e, f * g - d * j, a * j - c * g,
                            c * d - a * f, d * i - e * g, b * g - a * i, a * e - b * d};
    for (auto &v : out) {
        v /= determinant;
        require(std::isfinite(v), "Non-finite inverse reference homography");
    }
    return out;
}
double reference_transfer_error(const ReferenceHomography &h, const ReferenceHomography &inverse, double ax, double ay,
                                double bx, double by) {
    const auto error = [](const ReferenceHomography &m, double x, double y, double target_x, double target_y) {
        const double z = m[6] * x + m[7] * y + m[8];
        if (!std::isfinite(z) || std::abs(z) < 1e-12)
            return std::numeric_limits<double>::infinity();
        return std::hypot((m[0] * x + m[1] * y + m[2]) / z - target_x, (m[3] * x + m[4] * y + m[5]) / z - target_y);
    };
    return std::max(error(h, ax, ay, bx, by), error(inverse, bx, by, ax, ay));
}
panorama::LineAssessment error_assessment(double error) {
    if (std::isnan(error) || error < 0)
        return panorama::LineAssessment::Unknown;
    if (error <= 3)
        return panorama::LineAssessment::Consistent;
    if (error <= 6)
        return panorama::LineAssessment::Borderline;
    return panorama::LineAssessment::Inconsistent;
}
} // namespace verification
