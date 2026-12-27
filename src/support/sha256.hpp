#pragma once
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>

namespace verification {
std::string sha256(std::span<const std::uint8_t> bytes);
std::string file_sha256(const std::filesystem::path &path);
void hash_self_test();
} // namespace verification
