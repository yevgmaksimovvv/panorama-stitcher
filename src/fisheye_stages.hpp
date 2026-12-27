#pragma once

#include "fisheye_ground.hpp"
#include "fisheye_review.hpp"
#include "fisheye_verification.hpp"

namespace panorama::fisheye_cli {

// Each invocation owns its log files. Only stage names go to the caller's progress stream.
struct StageLogs {
    std::filesystem::path directory;
    std::ostream &progress;

    [[nodiscard]] std::optional<std::filesystem::path> calibrate(const ReviewRequest &request, bool trial) const;
    [[nodiscard]] FloorSelection floor(const FloorRequest &request) const;
    Verification replay(const std::string &name, const VerificationRequest &request) const;
    [[nodiscard]] std::optional<Verification> try_replay(const std::string &name,
                                                       const VerificationRequest &request) const;
};

} // namespace panorama::fisheye_cli
