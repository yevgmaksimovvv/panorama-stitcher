#pragma once

#include <stdexcept>

namespace panorama::fisheye_cli {

// The solver ran, but could not establish verified overlap, poses or coverage.
class GeometryNotVerified final : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

} // namespace panorama::fisheye_cli
