add_library(panorama_core)
target_include_directories(panorama_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(panorama_core PUBLIC cxx_std_20)
target_link_libraries(panorama_core PUBLIC Threads::Threads)

# Pixels, feature matching and pairs
target_sources(panorama_core PRIVATE
    src/image.cpp src/filters.cpp src/quality.cpp src/harris.cpp src/matching.cpp
    src/oriented_matching.cpp src/geometry.cpp src/guided_matching.cpp src/alignment.cpp
    src/anchor_quality.cpp src/registration.cpp src/seam.cpp src/composition.cpp src/regions.cpp
    src/objects.cpp src/object_proposals.cpp src/object_masks.cpp src/reliability.cpp
    src/alignment_audit.cpp src/adaptive_alignment.cpp src/gradient_descriptor.cpp
    src/adaptive_nonmaxima.cpp)

# Lens models, cameras and spherical views
target_sources(panorama_core PRIVATE
    src/division_lens.cpp src/projective_lens.cpp src/projective_lens_bundle.cpp
    src/projective_local_refinement.cpp src/projective_local_features.cpp
    src/scene_geometry_selection.cpp src/scene_geometry_review.cpp src/rotation_loop.cpp
    src/spherical_composition.cpp src/spherical_view.cpp src/spherical_view_manifest.cpp
    src/area_view.cpp src/spherical_radial_colour.cpp)
if(panorama_with_diagnostics)
    target_sources(panorama_core PRIVATE src/spherical_depth_composition.cpp src/spherical_direction_layer.cpp)
endif()
target_sources(panorama_core PRIVATE
    src/spherical_coverage.cpp src/native_cell_index.cpp src/planar_motion_discovery.cpp
    src/rotation_camera_selection.cpp)

# Photometry and series registration
target_sources(panorama_core PRIVATE
    src/radiometry.cpp src/radiometry_audit.cpp src/series_graph.cpp src/series_validation.cpp
    src/series_refinement.cpp src/series_match_refinement.cpp src/series_grid_matching.cpp
    src/series_update_guard.cpp src/direct_patch.cpp src/series_direct_refinement.cpp)
if(panorama_with_diagnostics)
    target_sources(panorama_core PRIVATE src/series_direct_pyramid.cpp)
endif()
target_sources(panorama_core PRIVATE
    src/direct_patch_footprint.cpp src/gradient_patch.cpp src/robust_homography.cpp
    src/series_pipeline.cpp src/series_canvas.cpp)

# Seams, deformations, meshes and source sampling
target_sources(panorama_core PRIVATE
    src/multilabel_seam.cpp src/safe_fusion.cpp src/constraint_atlas.cpp src/local_deformation.cpp
    src/local_regularity.cpp src/local_regular_inverse.cpp src/coupled_deformation.cpp)
if(panorama_with_diagnostics)
    target_sources(panorama_core PRIVATE src/adaptive_native_refinement.cpp src/moving_dlt.cpp)
endif()
target_sources(panorama_core PRIVATE
    src/native_features.cpp src/native_mesh_construction.cpp src/series_mesh_registration.cpp
    src/local_projective_model.cpp src/inverse_mesh.cpp src/projective_lattice.cpp
    src/local_kernel_prior.cpp src/subpixel_bridge.cpp src/coverage_gap.cpp src/convex_handoff.cpp
    src/resampling.cpp)
if(panorama_with_diagnostics)
    target_sources(panorama_core PRIVATE src/native_area_raster.cpp)
endif()
target_sources(panorama_core PRIVATE
    src/native_area_guard.cpp src/native_coverage_union.cpp src/native_projective_source.cpp
    src/native_border_reconstruction.cpp src/framing.cpp src/blend_guard.cpp
    src/radiometric_band.cpp src/relative_source_quality.cpp src/series_surface.cpp)

# Rotation, fisheye and scene reconstruction
target_sources(panorama_core PRIVATE
    src/rotation_focal.cpp src/rotation_camera.cpp src/fisheye_rotation.cpp
    src/fisheye_refinement.cpp src/fisheye_native_matching.cpp src/fisheye_plane.cpp
    src/fisheye_floor_preview.cpp src/fisheye_aperture.cpp src/rotation_sensor_map.cpp
    src/rotation_sensor_refinement.cpp src/rotation_translation.cpp src/match_groups.cpp
    src/scene_tracks.cpp)
if(panorama_with_diagnostics)
    target_sources(panorama_core PRIVATE src/scene_track_extension.cpp)
endif()
target_sources(panorama_core PRIVATE src/scene_position_seed.cpp src/scene_bundle.cpp)
if(panorama_with_diagnostics)
    target_sources(panorama_core PRIVATE src/scene_bundle_validation.cpp)
endif()
target_sources(panorama_core PRIVATE src/scene_depth_surface.cpp)
if(panorama_with_diagnostics)
    target_sources(panorama_core PRIVATE src/scene_depth_refinement.cpp)
endif()
target_sources(panorama_core PRIVATE
    src/scene_native_reanchor.cpp src/rotation_camera_validation.cpp src/rotation_camera_bundle.cpp
    src/rotation_camera_initialization.cpp src/native_geometry.cpp src/native_image_geometry.cpp
    src/native_footprint.cpp src/native_refinement_guard.cpp)

# Image file codecs are isolated from the algorithm library.
add_library(panorama_codecs STATIC src/codecs.cpp src/region_visualization.cpp src/object_visualization.cpp src/reliability_visualization.cpp src/source_quality_visualization.cpp)
target_sources(panorama_codecs PRIVATE src/fisheye_device_aperture.cpp)
target_sources(panorama_codecs PRIVATE src/mesh_io.cpp)
target_sources(panorama_codecs PRIVATE src/radiometry_evidence.cpp)
target_include_directories(panorama_codecs SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb")
target_link_libraries(panorama_codecs PUBLIC panorama_core)

add_library(panorama_visuals STATIC src/match_visualization.cpp)
target_link_libraries(panorama_visuals PUBLIC panorama_core)

# Production tools and verifiers share these modules without depending on tests/.
add_library(panorama_sha256 STATIC src/support/sha256.cpp)
target_compile_features(panorama_sha256 PUBLIC cxx_std_20)
target_include_directories(panorama_sha256 PUBLIC src/support)

# Only response curve tests and controls link this library.
add_library(panorama_response_curve STATIC EXCLUDE_FROM_ALL src/response_curve.cpp)
target_sources(panorama_response_curve PRIVATE src/series_response_curve.cpp)
target_sources(panorama_response_curve PRIVATE src/response_holdout.cpp)
target_link_libraries(panorama_response_curve PUBLIC panorama_core)
