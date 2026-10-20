#pragma once
#include "panorama/objects.hpp"
#include <string>
namespace panorama {
struct AnnotatedObject {
    ObjectBox box;
    std::uint32_t category = 0;
    bool difficult = false, truncated = false;
};
struct ObjectRecord {
    std::string id;
    std::size_t width = 0, height = 0;
    std::vector<AnnotatedObject> objects;
};
std::vector<std::string> read_object_split(const std::filesystem::path &root, std::string_view split);
ObjectRecord read_object_annotation(const std::filesystem::path &path, std::string id);
} // namespace panorama
