#include "panorama/series_validation.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace panorama {
namespace {
double quantile(std::vector<double> values, double p) {
    if (values.empty())
        return -1;
    std::sort(values.begin(), values.end());
    return values[static_cast<std::size_t>(p * (values.size() - 1))];
}
struct Location {
    Point2d centre;
    std::optional<CanonicalPatch> source;
};
} // namespace
SeriesImageEvidence evaluate_series_images(std::span<const RgbImage> images,
                                           std::span<const SeriesEdge> edges, const SeriesGraph &graph,
                                           const AlignmentConfig &config, std::size_t columns,
                                           std::size_t rows,
                                           std::span<const std::optional<LocalDeformation>> fields) {
    validate_alignment_config(config);
    if (images.size() < 2 || images.size() > 15 || graph.hypotheses.size() > 64 ||
        edges.size() > images.size() * (images.size() - 1) / 2 ||
        graph.eligible_edges.size() != edges.size() || columns < 2 || columns > 32 || rows < 2 || rows > 32 ||
        (!fields.empty() && fields.size() != graph.hypotheses.size() * images.size()))
        throw std::invalid_argument("Invalid series image-validation budget");
    std::vector<FloatImage> gray;
    std::vector<std::vector<Location>> locations(images.size());
    std::size_t total_pixels = 0;
    for (std::size_t i = 0; i < images.size(); ++i) {
        const auto &image = images[i];
        const auto area = checked_area(image.width, image.height);
        if (area > 8'000'000 || image.pixels.size() != 3 * area || total_pixels + area > 32'000'000)
            throw std::invalid_argument("Series image-validation memory budget exceeded");
        total_pixels += area;
        gray.push_back(gaussian_blur(to_grayscale(image), 1));
        for (std::size_t y = 1; y <= rows; ++y)
            for (std::size_t x = 1; x <= columns; ++x) {
                const Point2d p{double(x) * (image.width - 1) / (columns + 1),
                                double(y) * (image.height - 1) / (rows + 1)};
                locations[i].push_back(
                    {p, sample_canonical_patch(gray.back(), p.x, p.y, 0, config.guided.patch_radius,
                                               config.guided.minimum_stddev)});
            }
    }
    for (const auto &e : edges)
        if (e.source >= images.size() || e.target >= images.size() || e.source == e.target)
            throw std::invalid_argument("Image-validation edge outside frame set");
    SeriesImageEvidence out;
    out.columns = columns;
    out.rows = rows;
    for (std::size_t hypothesis = 0; hypothesis < graph.hypotheses.size(); ++hypothesis) {
        const auto &h = graph.hypotheses[hypothesis];
        if (h.to_reference.size() != images.size())
            throw std::invalid_argument("Image-validation pose dimensions differ");
        std::vector<SeriesEdgeImageEvidence> current(edges.size());
        for (std::size_t j = 0; j < edges.size(); ++j) {
            auto &evidence = current[j];
            evidence.errors.resize(2 * columns * rows, -1);
            if (!graph.eligible_edges[j])
                continue;
            const auto &edge = edges[j];
            const auto back = invert_homography(h.to_reference[edge.target]);
            const auto model =
                back ? multiply_homographies(*back, h.to_reference[edge.source]) : std::nullopt;
            const auto inverse = model ? invert_homography(*model) : std::nullopt;
            if (!model || !inverse)
                continue;
            std::vector<double> values;
            for (bool reverse : {false, true}) {
                const auto from = reverse ? edge.target : edge.source,
                           to = reverse ? edge.source : edge.target;
                const auto &mapping = reverse ? *inverse : *model;
                const auto field = [&](std::size_t frame) -> const LocalDeformation * {
                    if (fields.empty())
                        return nullptr;
                    const auto &f = fields[hypothesis * images.size() + frame];
                    return f ? &*f : nullptr;
                };
                const auto map = [&](Point2d p) {
                    return map_deformed_pair(mapping, {images[from].width, images[from].height, field(from)},
                                             {images[to].width, images[to].height, field(to)}, p);
                };
                for (std::size_t k = 0; k < locations[from].size(); ++k) {
                    const auto &source = locations[from][k];
                    const auto predicted = map(source.centre);
                    if (!source.source || !predicted)
                        continue;
                    const auto target =
                        sample_mapped_patch(gray[to], map, source.centre, *predicted,
                                            config.guided.patch_radius, config.guided.minimum_stddev);
                    if (!target)
                        continue;
                    double squared = 0;
                    for (std::size_t n = 0; n < 81; ++n) {
                        const double difference = double(source.source->values[n]) - target->values[n];
                        squared += difference * difference;
                    }
                    const double error = std::sqrt(squared);
                    evidence.errors[k + (reverse ? columns * rows : 0)] = error;
                    values.push_back(error);
                }
            }
            evidence.measured = values.size();
            evidence.median = quantile(values, .5);
            evidence.p95 = quantile(values, .95);
        }
        out.hypotheses.push_back(std::move(current));
    }
    return out;
}
} // namespace panorama
