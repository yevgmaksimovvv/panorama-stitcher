#pragma once
#include <iosfwd>
#include <span>
#include <string_view>
namespace panorama {
int run_align_series(std::span<const std::string_view> args, std::ostream &out, std::ostream &err);
}
