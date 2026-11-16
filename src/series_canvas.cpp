#include "panorama/series_canvas.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace panorama {
SeriesCanvasPreview preview_series_canvas(std::span<const RgbImage> images, std::span<const Homography> poses,
                                          std::size_t maximum_pixels, std::size_t tile_size,
                                          std::span<const radiometry::ColourMap> colour,
                                          const SeriesSurface &surface,
                                          std::span<const std::optional<LocalDeformation>> deformations, PixelSupport support,
                                          std::span<const ForwardSourceMesh> meshes) {
    validate_series_surface(surface);
    if (images.size() < 2 || images.size() > 15 || poses.size() != images.size() || maximum_pixels < 1 ||
        maximum_pixels > 32000000 || tile_size < 1 || tile_size > 256)
        throw std::invalid_argument("Invalid series canvas dimensions/budget");
    if (!colour.empty() && colour.size() != images.size())
        throw std::invalid_argument("Series preview colour maps do not match frames");
    if (!deformations.empty() && deformations.size() != images.size())
        throw std::invalid_argument("Series preview deformations do not match original source slots");
    if(!meshes.empty() && (meshes.size()!=images.size() || !deformations.empty() || surface.kind!=SeriesSurfaceKind::planar))
        throw std::invalid_argument("Series preview meshes require complete planar source slots");
    for (const auto &map : colour)
        for (std::size_t channel = 0; channel < 3; ++channel)
            if (!std::isfinite(map.gain[channel]) || !std::isfinite(map.bias[channel]) ||
                map.gain[channel] <= 0 || map.gain[channel] > 128 || std::abs(map.bias[channel]) > 16)
                throw std::invalid_argument("Invalid series preview colour map");
    SeriesCanvasPreview out;
    std::vector<Homography> inverses;
    std::size_t total = 0;
    double minx = std::numeric_limits<double>::infinity(), miny = minx, maxx = -minx, maxy = -minx;
    for (std::size_t i = 0; i < images.size(); ++i) {
        const auto &image = images[i];
        const auto area = checked_area(image.width, image.height);
        if (area > 8000000 || image.pixels.size() != 3 * area || total + area > 32000000)
            throw std::invalid_argument("Series preview image budget exceeded");
        total += area;
        const auto inverse = invert_homography(poses[i]);
        if (!inverse) {
            out.status = "rejected_preview_pose";
            return out;
        }
        inverses.push_back(*inverse);
        const auto *deformation = deformations.empty() || !deformations[i] ? nullptr : &*deformations[i];
        if(!meshes.empty() && (meshes[i].width()!=image.width || meshes[i].height()!=image.height))
            throw std::invalid_argument("Series preview mesh original dimensions differ");
        const auto bounds = meshes.empty()?
            deformed_series_surface_bounds({image.width, image.height}, poses[i], surface, deformation,8'000'000,support):
            std::optional<SeriesSurfaceBounds>{source_mesh_surface_bounds(meshes[i])};
        if (!bounds) {
            out.status = "rejected_preview_footprint";
            return out;
        }
        minx = std::min(minx, bounds->min_x);
        miny = std::min(miny, bounds->min_y);
        maxx = std::max(maxx, bounds->max_x);
        maxy = std::max(maxy, bounds->max_y);
    }
    out.origin_x = std::llround(std::floor(minx));
    out.origin_y = std::llround(std::floor(miny));
    const auto width = std::size_t(std::ceil(maxx) - out.origin_x + 1),
               height = std::size_t(std::ceil(maxy) - out.origin_y + 1);
    if (width > 65536 || height > 65536) {
        out.status = "rejected_preview_encoded_side_budget";
        return out;
    }
    if (width > maximum_pixels || height > maximum_pixels || width > maximum_pixels / height) {
        out.status = "rejected_preview_canvas_budget";
        return out;
    }
    const auto area = checked_area(width, height);
    out.checkerboard = {width, height, std::vector<std::uint8_t>(3 * area)};
    out.coverage = out.checkerboard;
    out.source_index.assign(area, 255);
    std::array<double, 256> linear;
    for (std::size_t i = 0; i < 256; ++i)
        linear[i] = srgb_to_linear(i / 255.);
    for (std::size_t y = 0; y < height; ++y)
        for (std::size_t x = 0; x < width; ++x) {
            const Point2d world{double(out.origin_x) + x, double(out.origin_y) + y};
            const auto reference = series_reference_point(surface, world);
            if (!reference)
                continue;
            std::array<std::size_t, 15> available{};
            std::array<Point2d, 15> locations{};
            std::size_t count = 0;
            for (std::size_t i = 0; i < images.size(); ++i) {
                auto p = meshes.empty()?project(inverses[i], *reference):source_mesh_original_coordinate(meshes[i],*reference);
                if (p && !deformations.empty() && deformations[i]) {
                    p = undeform_image_coordinate(&*deformations[i], images[i].width, images[i].height, *p);
                    if (!p)
                        throw std::runtime_error("Local inverse exhausted; preview coverage is unknown");
                }
                if (p && inside_pixel_support(images[i].width,images[i].height,p->x,p->y,support)) {
                    p->x=std::clamp(p->x,0.,double(images[i].width-1));
                    p->y=std::clamp(p->y,0.,double(images[i].height-1));
                    available[count] = i;
                    locations[count] = *p;
                    ++count;
                }
            }
            if (!count)
                continue;
            const auto which = (x / tile_size + y / tile_size) % count, source = available[which];
            const auto p = locations[which];
            const auto &image = images[source];
            const auto x0 = std::size_t(p.x), y0 = std::size_t(p.y), x1 = std::min(image.width - 1, x0 + 1),
                       y1 = std::min(image.height - 1, y0 + 1);
            const double u = p.x - x0, v = p.y - y0;
            const auto index = y * width + x;
            out.source_index[index] = std::uint8_t(source);
            ++out.covered_pixels;
            out.overlap_pixels += count > 1;
            for (std::size_t c = 0; c < 3; ++c) {
                const auto sample = [&](auto xx, auto yy) {
                    return linear[image.pixels[3 * (yy * image.width + xx) + c]];
                };
                double value = std::lerp(std::lerp(sample(x0, y0), sample(x1, y0), u),
                                         std::lerp(sample(x0, y1), sample(x1, y1), u), v);
                if (!colour.empty())
                    value = colour[source].gain[c] * value + colour[source].bias[c];
                out.checkerboard.pixels[3 * index + c] =
                    std::uint8_t(std::lround(255 * linear_to_srgb(std::clamp(value, 0., 1.))));
                out.coverage.pixels[3 * index + c] = 255;
            }
        }
    out.written = true;
    out.status = surface.kind == SeriesSurfaceKind::planar ? "diagnostic_union_preview"
                                                           : "diagnostic_cylindrical_union_preview";
    return out;
}
SeriesCanvasPreview preview_series_canvas(std::span<const RgbImage> images, std::span<const Homography> poses,
                                          std::size_t maximum_pixels, std::size_t tile_size,
                                          std::span<const radiometry::ColourMap> colour) {
    return preview_series_canvas(images, poses, maximum_pixels, tile_size, colour, {});
}
SeriesCanvasPreview preview_series_canvas(std::span<const RgbImage> images, std::span<const Homography> poses,
                                          std::size_t maximum_pixels, std::size_t tile_size) {
    return preview_series_canvas(images, poses, maximum_pixels, tile_size, {});
}
} // namespace panorama
