#pragma once
#include <iosfwd>
#include <span>
#include <string_view>
namespace panorama {
int run_step03(std::span<const std::string_view> argv, std::ostream &out, std::ostream &err);
}
