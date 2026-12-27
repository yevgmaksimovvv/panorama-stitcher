// Extracted from tests/probe_fisheye_feature_charts.cpp and its includes.
// Original implementation by MyWurger (687efbb), chosen rig handling by
// YevgMaksimov (2655b71).
#include "fisheye_commands.hpp"
#include "fisheye_ground.hpp"
#include "support/native_probe_io.hpp"

#include <iostream>
#include <sstream>
#include <utility>

namespace panorama::fisheye_cli {
using namespace verification::native_io;

int ground(int argc,char **argv,FloorSelection *result,bool request_preview_guide,
           const fs::path *chosen_rig) try {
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
    if (chosen_rig)
        request.chosen_rig=*chosen_rig;
    request.request_preview_guide=request_preview_guide;
    request.measure_orientation=measure_orientation;
    std::ostringstream report;
    auto selection=select_floor(request,report);
    std::ofstream file(out/"auto-floor.json");
    file<<report.str();
    finish(file);
    if (result)
        *result=std::move(selection);
    return 0;
} catch (const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}

} // namespace panorama::fisheye_cli
