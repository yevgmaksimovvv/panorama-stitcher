#include "fisheye_review.hpp"

#include <iostream>

namespace panorama::fisheye_cli {

int review(int argc,char **argv) try {
    ReviewRequest request;
    auto &options=request.options;
    int first_image = 2;
    for (; first_image < argc; ++first_image) {
        const std::string_view option(argv[first_image]);
        if (option=="--sphere-width" && first_image+1<argc)
            options.sphere_width=parse_sphere_width(argv[++first_image]);
        else if (option == "--refine-original")
            options.remeasure = true;
        else if (option == "--refine-optical-centre") {
            options.remeasure = true;
            options.refine_centre = true;
        } else if (option == "--refine-radial-shape") {
            options.remeasure = true;
            options.refine_centre = true;
            options.refine_shape = true;
        } else if (option == "--refine-radial-profile") {
            options.remeasure = true;
            options.refine_centre = true;
            options.refine_profile = true;
        } else if (option == "--refine-dual-optical-centres" || option == "--refine-separate-jpeg-centres") {
            options.remeasure=true;
            options.dual_optical_centres=option == "--refine-dual-optical-centres"
                ? DualCentreReview::full_step : DualCentreReview::half_step;
        } else if (option == "--bearing-profile") {
            options.bearing_profile=true;
        } else if (option=="--full-bearing-review") {
            options.bearing_profile=true;
            options.full_bearing_review=true;
        }
        else if (option == "--attach-planes")
            options.attach_planes = true;
        else if (option == "--audit-floor-gap") {
            options.remeasure = true;
            options.refine_centre = true;
            options.attach_planes = true;
            options.measure_apertures = true;
            options.floor_gap = true;
        }
        else if (option == "--lens-aperture")
            options.measure_apertures = true;
        else if (option == "--aperture-seams") {
            options.measure_apertures = true;
            options.compose_seams = true;
        } else if (option == "--audit-rim-cells") {
            options.measure_apertures = true;
            options.compose_seams = true;
            options.rim_cells = true;
        } else if (option == "--aperture-vignetting") {
            options.measure_apertures = true;
            options.compose_seams = true;
            options.radial_colour = true;
        } else if (option == "--isolate-inconsistent-view") {
            options.remeasure = true;
            options.isolate_view = true;
        }
        else if (option=="--input-quality")
            request.report_input_quality=true;
        else if (option=="--relative-aperture")
            options.relative_aperture=true;
        else if (option=="--search-relative-rim") {
            options.relative_aperture=true;
            options.search_relative_rim=true;
        }
        else if (option=="--device-aperture" && first_image+1<argc)
            request.device_reference=argv[++first_image];
        else if (option=="--rectilinear") {
            options.rectilinear=true;
            options.remeasure=true;
        }
        else if (option=="--rotation-bundle")
            options.rotation_bundle=true;
        else if (option=="--rectangular-insets")
            options.rectangular_insets=true;
        else if (option=="--rectangular-regions")
            options.rectangular_regions=true;
        else if (option == "--extra-anchors" && first_image+1 < argc)
            request.extra_file = argv[++first_image];
        else
            break;
    }
    if (argc>=2)
        request.output=argv[1];
    if (first_image<argc)
        request.originals.assign(argv+first_image,argv+argc);
    (void)review_originals(request,std::cout);
    return 0;
} catch (const std::exception &e) {
    std::cerr << "panorama_fisheye_review: " << e.what() << '\n';
    return 2;
}

} // namespace panorama::fisheye_cli
