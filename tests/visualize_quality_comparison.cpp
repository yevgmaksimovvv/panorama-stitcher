#include "native_probe_io.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include <iomanip>
#include <iostream>
#include <sstream>
using namespace panorama;
using namespace verification::native_io;
int main(int argc, char **argv) {
    try {
        require(argc == 3, "Usage: panorama_visualize_quality_comparison COMPLETED_TEST_RUN NEW_PNG");
        const auto root = fs::canonical(argv[1]);
        const fs::path output(argv[2]);
        require(!fs::exists(output), "Comparison output must be new");
        const auto metrics = csv(root / "quality-oracle.csv", 7);
        require(metrics.size() == 1, "Missing completed quality oracle");
        const auto aware = number(metrics[0][0]), disabled = number(metrics[0][1]);
        require(aware <= disabled + 1e-12 && number(metrics[0][2]) <= number(metrics[0][3]) + 1e-12,
                "Comparison does not demonstrate a nondegrading source-selection result");
        const auto before = read_rgb8(root / "result/quality-disabled/planar-panorama.png"),
                   after = read_rgb8(root / "result/composition/planar-panorama.png"),
                   seams = read_rgb8(root / "result/composition/seams.png"),
                   sources = read_rgb8(root / "result/composition/source-map.png");
        require(before.width == after.width && before.height == after.height &&
                    seams.width == after.width && sources.width == after.width,
                "Comparison changed the shared original-image canvas");
        using namespace panorama::detail::raster;
        Canvas sheet(1800, 1050);
        sheet.rectangle(0, 0, 1800, 100, ink);
        sheet.text(24, 20, "SOURCE QUALITY / OWN C++ / SAME GEOMETRY AND COLOUR", 3, white);
        sheet.text(24, 66, "ONE REAL PHOTO / FIVE CONTROLLED JPEG AND ORIGINAL CROPS / NOT INDEPENDENT CAPTURES", 2, white);
        sheet.text(24, 124, "BEFORE / QUALITY SELECTION DISABLED", 2);
        sheet.text(924, 124, "AFTER / DETAILS SUPPORTED BY MULTIPLE SOURCES", 2);
        sheet.fit(before, 24, 158, 852, 360, true);
        sheet.fit(after, 924, 158, 852, 360, true);
        sheet.text(24, 548, "SEAMS / GREEN PASSED THE FIXED ORIGINAL-RGB BOUND", 2);
        sheet.text(924, 548, "SOURCE OWNERSHIP / COLOUR IDENTIFIES AN INPUT", 2);
        sheet.fit(seams, 24, 580, 852, 350, true);
        sheet.fit(sources, 924, 580, 852, 350, true);
        std::ostringstream label;
        label << std::setprecision(7) << "INDEPENDENT LINEAR-RGB MSE / BEFORE " << disabled << " / AFTER " << aware;
        if (disabled > 0) label << " / REDUCTION " << std::setprecision(4) << 100 * (1 - aware / disabled) << " PERCENT";
        sheet.text(24, 960, label.str(), 2);
        sheet.text(24, 1005, "FULL SOURCE UNION PRESERVED / NO QUALITY LABELS OR CLEAN IMAGE GIVEN TO THE ALGORITHM", 2);
        write_rgb_png(output, sheet.image);
        std::cout << output << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
