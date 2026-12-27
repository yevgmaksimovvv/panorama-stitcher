#include "fisheye_commands.hpp"
#include "support/native_probe_io.hpp"

#include <iostream>
#include <utility>

namespace panorama::fisheye_cli {
using namespace verification::native_io;

int verify(int argc, char **argv, Verification *result, bool measure_dim_rim,
           const DisplayTransitionRequest *display, FloorContourSources *contour_sources) try {
    require(argc >= 4,"Supply FISHEYE_RUN [--anchor-example PNG | --anchor-regression PNG] [--plane DIR FRAME] [--view-consistency DIR] [--aperture DIR [--native-baseline-audit OUTPUT] [--native-track-audit OUTPUT [--close-native-tracks] [--joint-native-tracks] [--local-native-tracks [--measure-native-mesh-anchors]]] [--rim-preview PNG] [--seams DIR [--render-local-overlap OUTPUT] [--local-overlap-proof DIR] [--repair-frozen-seam OUTPUT] [--render-frozen-colour OUTPUT | --verify-frozen-colour PNG] [--against-seams DIR] [--native-radial] [--measured-rim DIR] [--render-rim-area DIR | --verify-rim-area DIR [--merge-rim-area DIR]] [--floor-patch DIR ADDITIONAL_JPEG [--render-floor-colour-view OUTPUT PNG]] [--merge-local-floor OUTPUT]]] followed by the exact original photos");
    VerificationRequest request;
    request.root = argv[1];
    if (result)
        request.mode = VerificationMode::inspect_candidate;
    request.measure_dim_rim = measure_dim_rim;
    if (display)
        request.display = *display;
    request.contour_sources = contour_sources;
    int first_photo = 2;
    for (;first_photo < argc;++first_photo) {
        const std::string_view option(argv[first_photo]);
        if ((option == "--anchor-example" || option == "--anchor-regression") && first_photo+1 < argc) {
            request.example = argv[++first_photo];
            request.describe_regression = option == "--anchor-regression";
        } else if (option == "--plane" && first_photo+2 < argc) {
            request.plane_path = argv[++first_photo];
            request.plane_frame = index(argv[++first_photo]);
        } else if (option == "--view-consistency" && first_photo+1 < argc) {
            request.view_consistency = argv[++first_photo];
        } else if (option == "--aperture" && first_photo+1 < argc) {
            request.aperture_path = argv[++first_photo];
        } else if (option == "--native-baseline-audit" && first_photo+1 < argc) {
            request.native_baseline_audit = argv[++first_photo];
        } else if (option == "--native-track-audit" && first_photo+1 < argc) {
            request.native_track_audit = argv[++first_photo];
        } else if (option == "--close-native-tracks") {
            request.close_native_track_edges = true;
        } else if (option == "--joint-native-tracks") {
            request.joint_native_track_bundle = true;
        } else if (option == "--local-native-tracks") {
            request.local_native_track_mesh = true;
        } else if (option == "--measure-native-mesh-anchors") {
            request.measure_native_mesh_anchors = true;
        } else if (option == "--rim-preview" && first_photo+1 < argc) {
            request.rim_preview = argv[++first_photo];
        } else if (option == "--seams" && first_photo+1 < argc) {
            request.seam_path = argv[++first_photo];
        } else if (option == "--render-local-overlap" && first_photo+1 < argc) {
            request.local_overlap_output = argv[++first_photo];
        } else if (option == "--local-overlap-proof" && first_photo+1 < argc) {
            request.local_overlap_proof = argv[++first_photo];
        } else if (option=="--render-floor-colour-view" && first_photo+2<argc) {
            request.floor_colour_view.emplace(argv[first_photo+1],argv[first_photo+2]);
            first_photo+=2;
        } else if (option=="--coupled-seam-repair") {
            request.coupled_seams=true;
        } else if (option=="--verify-boundary-seams") {
            request.verify_boundary_seams=true;
        } else if (option=="--repair-floor-contours") {
            request.floor_contours=true;
        } else if ((option=="--render-full-multiband" || option=="--propose-full-multiband" ||
                    option=="--render-block-exposure" ||
                    option=="--render-partial-multiband") && first_photo+2<argc) {
            request.block_exposure=option=="--render-block-exposure";
            request.private_multiband_proposal=option=="--propose-full-multiband";
            request.partial_multiband=option=="--render-partial-multiband";
            request.multiband_view.emplace(argv[first_photo+1],argv[first_photo+2]);
            first_photo+=2;
        } else if (option == "--repair-frozen-seam" && first_photo+1 < argc) {
            request.frozen_seam_output = argv[++first_photo];
        } else if (option == "--render-frozen-colour" && first_photo+1 < argc) {
            request.frozen_colour_output = argv[++first_photo];
        } else if (option=="--verify-selected-seams" && first_photo+2<argc) {
            request.selected_seam_proof.emplace(argv[first_photo+1],argv[first_photo+2]);
            first_photo+=2;
        } else if (option=="--restore-selected-details") {
            request.restore_selected_candidate=true;
        } else if (option=="--repair-selected-boundaries") {
            request.repair_selected_boundaries=true;
        } else if (option=="--verify-wide-seams") {
            request.verify_wide_seams=true;
        } else if (option=="--verify-encoded-split-seams") {
            request.verify_encoded_split_seams=true;
        } else if (option=="--repair-saturated-seam-tone" && first_photo+1<argc) {
            require(!request.saturated_tone_output,"Repeated saturated tone output");
            request.saturated_tone_output=argv[++first_photo];
        } else if (option=="--repair-aligned-seam-tone" && first_photo+1<argc) {
            require(!request.aligned_tone_output,"Repeated aligned tone output");
            request.aligned_tone_output=argv[++first_photo];
        } else if (option=="--repair-selected-sources" && first_photo+1<argc) {
            require(!request.source_repair_output,"Repeated source repair output");
            request.source_repair_output=argv[++first_photo];
        } else if (option == "--harmonize-frozen-seams") {
            request.harmonize_frozen_seams=true;
        } else if (option == "--verify-frozen-colour" && first_photo+1 < argc) {
            request.frozen_colour_proof = argv[++first_photo];
        } else if ((option=="--merge-local-floor" || option=="--merge-verified-floor-geometry") && first_photo+1<argc) {
            require(!request.merge_local_floor_output,"Repeated local floor merge output");
            request.merge_verified_floor_geometry=option=="--merge-verified-floor-geometry";
            request.merge_local_floor_output=argv[++first_photo];
        } else if (option == "--measured-rim" && first_photo+1 < argc) {
            request.measured_rim = argv[++first_photo];
        } else if (option == "--render-rim-area" && first_photo+1 < argc) {
            request.rim_area_output=argv[++first_photo];
        } else if (option == "--verify-rim-area" && first_photo+1 < argc) {
            request.rim_area_proof=argv[++first_photo];
        } else if ((option=="--merge-rim-area" || option=="--merge-verified-layers") && first_photo+1<argc) {
            require(!request.rim_area_merge,"Repeated verified merge output");
            request.merge_verified_geometry=option=="--merge-verified-layers";
            request.rim_area_merge=argv[++first_photo];
        } else if (option == "--against-seams" && first_photo+1 < argc) {
            request.previous_seam_path = argv[++first_photo];
        } else if (option == "--floor-patch" && first_photo+2 < argc) {
            request.floor_patch.emplace(argv[first_photo+1],argv[first_photo+2]);
            first_photo += 2;
        } else if (option == "--native-radial") {
            request.native_radial = true;
        } else
            break;
    }
    for (int i=first_photo; i<argc; ++i)
        request.originals.emplace_back(argv[i]);
    auto verified = verify_render(request, std::cout, std::cerr);
    if (result)
        *result = std::move(verified);
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}

} // namespace panorama::fisheye_cli
