// Extracted from tests/probe_fisheye_feature_charts.cpp and its includes.
// Original implementation by MyWurger (687efbb), chosen rig handling by
// YevgMaksimov (2655b71).
#include "fisheye_commands.hpp"
#include "fisheye_ground.hpp"
#include "support/native_probe_io.hpp"

#include <iostream>

namespace panorama::fisheye_cli {
using namespace verification::native_io;

int ground(int argc,char **argv) try {
    const auto mode = argc >= 2 ? std::string_view(argv[1]) : std::string_view{};
    const bool measure_orientation=mode=="--ground-auto-patch-orientation";
    const bool auto_patch = argc >= 7 && (mode == "--ground-auto-patch" || measure_orientation);
    require(auto_patch,
            "Use --ground[-native|-patch|-references|-lines] FISHEYE_RUN OUTPUT_DIR ATTACHED_FRAME "
            "[BASE_SEAMS for patch] ORIGINALS. For --ground-gap-controls pass the same arguments as --ground-patch. "
            "For automatic selection, use --ground-auto-patch FISHEYE_RUN OUTPUT_DIR BASE_SEAMS|--auto-seams ORIGINALS");
    const fs::path run(argv[2]),out(argv[3]);
    FloorRequest request;
    request.run=run;
    request.output=out;
    request.originals.assign(argv+5,argv+argc);
    if (std::string_view(argv[4])!="--auto-seams")
        request.base_seams=argv[4];
    request.measure_orientation=measure_orientation;
    (void)select_floor_and_save(request);
    return 0;
} catch (const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}

} // namespace panorama::fisheye_cli
