#pragma once

#include "native_probe_io.hpp"
#include "panorama/fisheye_rotation.hpp"
#include "panorama/fisheye_aperture.hpp"

namespace verification::native_io {
inline std::optional<panorama::FisheyeRadialProfile> read_radial_profile(std::string_view json) {
    constexpr std::string_view key="\"radial_profile\":";
    const auto start=json.find(key);
    if (start==std::string_view::npos)
        return {};
    auto list=json.substr(start+key.size());
    const auto end=list.find(']');
    require(!list.empty() && list.front()=='[' && end!=std::string_view::npos,
            "Malformed native radial profile");
    const auto fields=row(list.substr(1,end-1));
    require(fields.size()==5,"A native radial profile requires one angle and four coefficients");
    panorama::FisheyeRadialProfile profile{number(fields[0]),{}};
    for (std::size_t i=0;i<profile.coefficients.size();++i)
        profile.coefficients[i]=number(fields[i+1]);
    // Validate the serialized calibration before any consumer projects it.
    (void)panorama::FisheyeSensor({2,2},profile);
    return profile;
}

inline std::vector<std::vector<panorama::FisheyeApertureRegion>> read_aperture_regions(
        const fs::path &path,std::size_t frames) {
    std::vector<std::vector<panorama::FisheyeApertureRegion>> regions(frames);
    if (!fs::is_regular_file(path))
        return regions;
    for (const auto &entry : csv(path,5)) {
        const auto frame=index(entry[0]);
        const panorama::FisheyeApertureRegion region{index(entry[1]),index(entry[2]),index(entry[3]),index(entry[4])};
        require(frame<frames && regions[frame].size()<panorama::maximum_rectangular_aperture_regions &&
                    region.first_x<region.last_x && region.first_y<region.last_y,
                "Invalid local aperture witness");
        regions[frame].push_back(region);
    }
    return regions;
}

} // namespace verification::native_io
