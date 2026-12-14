#pragma once

#include <filesystem>

namespace missing {

struct SphereRouteProof {
    double observedSolidAnglePct;
    bool verifiedRigWithoutInference;
};

enum class SphereLamaMode { LocalAdmission, ComponentPreview, StructuralPreview };

SphereRouteProof measureSphereRoute(const std::filesystem::path& measuredComposition,
                                   const std::filesystem::path& nativeEvidence);

// Called only after real source visibility and composition have been locked.
// An optional final export is assembled and sealed after this stage.
// The unmodified source raster remains an independently viewable layer.
void stageSphereGap(const std::filesystem::path& measuredComposition,
                    const std::filesystem::path& nativeEvidence,
                    const std::filesystem::path& destination,
                    const std::filesystem::path& verifiedLamaModel={},
                    SphereLamaMode lamaMode=SphereLamaMode::LocalAdmission,
                    const std::filesystem::path& finalExport={},bool reviewColourStrips=false,
                    bool opticalPreview=false,bool rimShape=false,bool lossPreview=false);

} // namespace missing
