add_library(panorama_series_photometry STATIC src/series_photometry.cpp)
target_link_libraries(panorama_series_photometry PUBLIC panorama_core)
add_library(panorama_series_colour_io STATIC src/series_photometry_visualization.cpp)
target_link_libraries(panorama_series_colour_io PUBLIC panorama_series_photometry panorama_codecs)

add_library(panorama_native_render STATIC)
add_library(panorama_native_render_io STATIC)
if(panorama_with_diagnostics)
    target_sources(panorama_native_render PRIVATE
        src/native_render.cpp src/native_seam_repair.cpp src/native_blend.cpp src/spatial_radiometry.cpp)
    target_sources(panorama_native_render_io PRIVATE
        src/native_render_visualization.cpp src/native_blend_visualization.cpp)
endif()
target_sources(panorama_native_render PRIVATE src/screened_gradient.cpp)
target_link_libraries(panorama_native_render PUBLIC panorama_core panorama_series_photometry)
target_sources(panorama_native_render_io PRIVATE
    src/native_image_geometry_io.cpp src/rotation_camera_io.cpp src/spherical_composition_io.cpp
    src/rotation_camera_selection_io.cpp src/scene_geometry_io.cpp src/planar_exposure_review.cpp)
target_link_libraries(panorama_native_render_io PUBLIC panorama_native_render panorama_codecs)

add_library(panorama_series_composition STATIC src/series_composition.cpp)
add_library(panorama_series_composition_io STATIC src/series_composition_visualization.cpp)
if(panorama_with_diagnostics)
    target_sources(panorama_series_composition PRIVATE src/native_composition_evidence.cpp)
    target_sources(panorama_series_composition_io PRIVATE src/native_composition_evidence_visualization.cpp)
endif()
target_sources(panorama_series_composition PRIVATE src/series_area_borders.cpp)
target_link_libraries(panorama_series_composition PUBLIC panorama_series_photometry)
target_sources(panorama_series_composition_io PRIVATE src/series_area_borders_io.cpp)
target_link_libraries(panorama_series_composition_io PUBLIC panorama_series_composition panorama_codecs)

add_library(panorama_series_app STATIC src/series_cli.cpp src/series_visualization.cpp)
target_include_directories(panorama_series_app PUBLIC src)
target_link_libraries(panorama_series_app PUBLIC panorama_codecs panorama_visuals
    PRIVATE panorama_series_colour_io panorama_native_render_io panorama_series_composition_io)
add_executable(panorama_align_series src/align_series.cpp)
target_link_libraries(panorama_align_series PRIVATE panorama_series_app)
