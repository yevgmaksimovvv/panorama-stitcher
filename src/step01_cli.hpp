#pragma once

#include <iosfwd>
#include <span>
#include <string_view>

namespace panorama {
// Same entry point for the executable and in-process CLI contract tests.
// argv includes the program name. No child process or shell is involved.
int run_step01(std::span<const std::string_view> argv, std::ostream &out, std::ostream &err);
} // namespace panorama
