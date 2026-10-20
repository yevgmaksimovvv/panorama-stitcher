#include "object_dataset.hpp"
#include <algorithm>
#include <charconv>
#include <fstream>
#include <iterator>
#include <stdexcept>
namespace panorama {
namespace {
std::string_view tag(std::string_view xml, std::string_view name) {
    const auto open = "<" + std::string(name) + ">", close = "</" + std::string(name) + ">";
    const auto first = xml.find(open);
    if (first == xml.npos)
        throw std::invalid_argument("Missing VOC annotation tag: " + std::string(name));
    const auto last = xml.find(close, first + open.size());
    if (last == xml.npos)
        throw std::invalid_argument("Unclosed VOC annotation tag");
    auto result = xml.substr(first + open.size(), last - first - open.size());
    while (!result.empty() &&
           (result.front() == ' ' || result.front() == '\n' || result.front() == '\r' || result.front() == '\t'))
        result.remove_prefix(1);
    while (!result.empty() &&
           (result.back() == ' ' || result.back() == '\n' || result.back() == '\r' || result.back() == '\t'))
        result.remove_suffix(1);
    return result;
}
std::size_t number(std::string_view xml, std::string_view name) {
    const auto v = tag(xml, name);
    std::size_t value = 0;
    const auto [p, e] = std::from_chars(v.data(), v.data() + v.size(), value);
    if (e != std::errc{} || p != v.data() + v.size())
        throw std::invalid_argument("Invalid VOC annotation number");
    return value;
}
bool identifier(std::string_view id) {
    return !id.empty() && id.size() <= 32 &&
           std::all_of(id.begin(), id.end(), [](char c) { return (c >= '0' && c <= '9') || c == '_'; });
}
} // namespace
std::vector<std::string> read_object_split(const std::filesystem::path &root, std::string_view split) {
    if (split != "train" && split != "val" && split != "trainval" && split != "test")
        throw std::invalid_argument("Unsupported object dataset split");
    std::ifstream in(root / "ImageSets/Main" / (std::string(split) + ".txt"));
    if (!in)
        throw std::runtime_error("Cannot open VOC split");
    std::vector<std::string> ids;
    std::string id;
    while (in >> id) {
        if (!identifier(id) || ids.size() >= 100000)
            throw std::invalid_argument("Invalid VOC image identifier/budget");
        ids.push_back(id);
    }
    if (!in.eof() || ids.empty())
        throw std::runtime_error("Invalid or empty VOC split");
    auto sorted = ids;
    std::sort(sorted.begin(), sorted.end());
    if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
        throw std::invalid_argument("Duplicate VOC split image");
    return ids;
}
ObjectRecord read_object_annotation(const std::filesystem::path &path, std::string id) {
    if (!identifier(id) || std::filesystem::file_size(path) > 2'000'000)
        throw std::invalid_argument("Invalid VOC annotation identifier/size");
    std::ifstream in(path);
    const std::string xml{std::istreambuf_iterator<char>(in), {}};
    if (xml.empty() || !in)
        throw std::runtime_error("Cannot read VOC annotation");
    ObjectRecord out;
    out.id = std::move(id);
    const auto size = tag(xml, "size");
    out.width = number(size, "width");
    out.height = number(size, "height");
    if (checked_area(out.width, out.height) > 8'000'000)
        throw std::invalid_argument("VOC image budget exceeded");
    std::string_view remaining = xml;
    while (true) {
        const auto first = remaining.find("<object>");
        if (first == remaining.npos)
            break;
        remaining.remove_prefix(first);
        const auto last = remaining.find("</object>");
        if (last == remaining.npos || out.objects.size() >= 1000)
            throw std::invalid_argument("Invalid VOC object list");
        const auto object = remaining.substr(0, last + 9);
        remaining.remove_prefix(last + 9);
        const auto name = tag(object, "name");
        const auto it = std::find(object_classes.begin(), object_classes.end(), name);
        if (it == object_classes.end() || it == object_classes.begin())
            throw std::invalid_argument("Unknown VOC object category");
        const auto box = tag(object, "bndbox");
        const auto x1 = number(box, "xmin"), y1 = number(box, "ymin"), x2 = number(box, "xmax"),
                   y2 = number(box, "ymax");
        if (!x1 || !y1 || x2 < x1 || y2 < y1 || x2 > out.width || y2 > out.height)
            throw std::invalid_argument("VOC object box outside image");
        const auto difficult = number(object, "difficult"), truncated = number(object, "truncated");
        if (difficult > 1 || truncated > 1)
            throw std::invalid_argument("Invalid VOC flags");
        out.objects.push_back({{double(x1 - 1), double(y1 - 1), double(x2), double(y2)},
                               static_cast<std::uint32_t>(it - object_classes.begin()),
                               bool(difficult),
                               bool(truncated)});
    }
    return out;
}
} // namespace panorama
