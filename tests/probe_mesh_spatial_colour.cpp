#include "colour_render_contract.hpp"
#include "image_feature_fixture.hpp"
#include "panorama/series_photometry.hpp"
#include "panorama/spatial_radiometry.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>
using namespace panorama;
using namespace verification::native_io;
namespace {
struct Row {
    SpatialColourObservation value;
    std::vector<std::size_t> taps;
};
SpatialColourBasis basis_taps(const RgbImage &image, Point2d p, std::size_t offset,
                              std::vector<std::size_t> &taps) {
    require(p.x >= 0 && p.y >= 0 && p.x <= image.width - 1 && p.y <= image.height - 1,
            "Spatial mean lost its original centre-supported taps");
    const auto x = std::size_t(p.x), y = std::size_t(p.y), xx = std::min(x + 1, image.width - 1),
               yy = std::min(y + 1, image.height - 1);
    const auto u = p.x - x, v = p.y - y;
    const std::array<std::size_t, 4> xs{x, xx, x, xx}, ys{y, y, yy, yy};
    const std::array<double, 4> weights{(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v};
    SpatialColourBasis out{};
    for (unsigned k = 0; k < 4; ++k)
        if (weights[k] > 0) {
            const auto b =
                spatial_colour_basis(2 * (xs[k] + .5) / image.width - 1, 2 * (ys[k] + .5) / image.height - 1);
            for (unsigned j = 0; j < 6; ++j)
                out[j] += weights[k] * b[j];
            taps.push_back(offset + ys[k] * image.width + xs[k]);
        }
    return out;
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 5,
                "Usage: panorama_probe_mesh_spatial_colour FEATURES SAVED_RENDER COLOUR_CONTRACT NEW_OUTPUT");
        const auto features = fs::canonical(argv[1]), render = fs::canonical(argv[2]),
                   contract = fs::canonical(argv[3]), root = fs::weakly_canonical(argv[4]);
        require(!fs::exists(root), "Spatial mesh colour output must be new");
        const auto data = verification::image_feature_fixture(features);
        const auto meshes = verification::source_mesh_fixture(render / "composition/source-mesh");
        std::vector<Homography> poses;
        for (const auto &f : data.frames)
            poses.push_back(f.pose);
        const auto base =
            verification::colour_contract::read(contract, csv(features / "training-inputs.csv", 3),
                                                data.images, poses, {}, meshes)
                .photo;
        SeriesPipelineResult geometry;
        geometry.geometry_supported = geometry.initial.graph.accepted = true;
        geometry.initial.graph.reference = data.reference;
        geometry.diagnostic_poses = poses;
        for (const auto &im : data.images)
            geometry.initial.frames.push_back({im.width, im.height});
        for (std::size_t a = 0; a < data.images.size(); ++a)
            for (std::size_t b = a + 1; b < data.images.size(); ++b) {
                SeriesEdge e;
                e.source = a;
                e.target = b;
                e.mandatory_pair_gates_passed = true;
                geometry.initial.edges.push_back(e);
                geometry.protected_edges.push_back(1);
            }
        SeriesPhotometryConfig config;
        std::cout << "Collecting original-image colour means and separate per-point geometric evidence; no "
                     "seam marker is read"
                  << std::endl;
        const auto measured = estimate_series_photometry(data.images, geometry, config, {}, meshes);
        std::vector<std::size_t> offsets;
        std::size_t total_pixels = 0;
        for (const auto &im : data.images) {
            offsets.push_back(total_pixels);
            total_pixels += im.width * im.height;
        }
        require(total_pixels <= 32'000'000, "Spatial tap-guard pixel budget exceeded");
        // Same canonical spatial partition for all views. Its geometric width
        // is chosen before fitting, from a conservative source-window footprint.
        double maximum_jacobian = 1;
        for (const auto &mesh : meshes) {
            const auto &d = mesh.domain();
            const auto points = mesh.vertices();
            const auto sx = double(mesh.width()) / (d.columns - 1), sy = double(mesh.height()) / (d.rows - 1);
            for (std::size_t y = 0; y + 1 < d.rows; ++y)
                for (std::size_t x = 0; x + 1 < d.columns; ++x) {
                    const auto a = points[y * d.columns + x], b = points[y * d.columns + x + 1],
                               c = points[(y + 1) * d.columns + x], e = points[(y + 1) * d.columns + x + 1];
                    for (unsigned u = 0; u < 2; ++u)
                        for (unsigned v = 0; v < 2; ++v) {
                            const auto dx = Point2d{((b.x - a.x) + v * (e.x - b.x - c.x + a.x)) / sx,
                                                    ((b.y - a.y) + v * (e.y - b.y - c.y + a.y)) / sx},
                                       dy = Point2d{((c.x - a.x) + u * (e.x - b.x - c.x + a.x)) / sy,
                                                    ((c.y - a.y) + u * (e.y - b.y - c.y + a.y)) / sy};
                            maximum_jacobian =
                                std::max(maximum_jacobian,
                                         std::sqrt(dx.x * dx.x + dx.y * dx.y + dy.x * dy.x + dy.y * dy.y));
                        }
                }
        }
        std::size_t block = 32;
        while (block < 4 * maximum_jacobian * (config.patch_radius + 1) * std::sqrt(2.))
            block *= 2;
        require(block <= 4096, "Spatial validation-block geometry budget exceeded");
        std::vector<Row> rows;
        std::size_t geometric_unknown = 0;
        for (const auto &edge : measured.edges)
            for (std::size_t i = 0; i < edge.observations.size(); ++i) {
                const auto &p = edge.observations[i];
                bool verified = false;
                for (const auto &channel : edge.correspondence_geometry) {
                    require(channel.size() == edge.observations.size(),
                            "Spatial registration evidence lost attempts");
                    const auto &o = channel[i];
                    verified |= o.match_valid && o.predicted_distance >= 0 && o.predicted_distance <= .35 &&
                                o.symmetric_drift >= 0 && o.symmetric_drift <= 2;
                }
                if (!verified) {
                    ++geometric_unknown;
                    continue;
                }
                const auto world = meshes[edge.target].original_to_reference(p.target);
                require(world.has_value(), "Spatial target has no common coordinate");
                Row r;
                r.value.first = edge.source;
                r.value.second = edge.target;
                r.value.sample = rows.size();
                r.value.eligible_channels = p.valid_channels;
                r.value.validation = (static_cast<long long>(std::floor(world->x / block)) +
                                      2 * static_cast<long long>(std::floor(world->y / block))) %
                                         4 ==
                                     0;
                for (unsigned c = 0; c < 3; ++c) {
                    r.value.first_colour[c] = base.frames[edge.source].map.gain[c] * p.source_mean[c] +
                                              base.frames[edge.source].map.bias[c];
                    r.value.second_colour[c] = base.frames[edge.target].map.gain[c] * p.target_mean[c] +
                                               base.frames[edge.target].map.bias[c];
                }
                const int radius = int(config.patch_radius);
                const auto area = double((2 * radius + 1) * (2 * radius + 1));
                for (int y = -radius; y <= radius; ++y)
                    for (int x = -radius; x <= radius; ++x) {
                        const Point2d q{p.target.x + x, p.target.y + y};
                        const auto other = map_source_mesh_pair(meshes[edge.target], meshes[edge.source], q);
                        require(other.has_value(), "Spatial source mean lost an acquired coordinate");
                        const auto a = basis_taps(data.images[edge.source], *other, offsets[edge.source],
                                                  r.taps),
                                   b = basis_taps(data.images[edge.target], q, offsets[edge.target], r.taps);
                        for (unsigned k = 0; k < 6; ++k) {
                            r.value.first_basis[k] += a[k] / area;
                            r.value.second_basis[k] += b[k] / area;
                        }
                    }
                if (r.value.first > r.value.second) {
                    std::swap(r.value.first, r.value.second);
                    std::swap(r.value.first_basis, r.value.second_basis);
                    std::swap(r.value.first_colour, r.value.second_colour);
                }
                std::sort(r.taps.begin(), r.taps.end());
                r.taps.erase(std::unique(r.taps.begin(), r.taps.end()), r.taps.end());
                rows.push_back(std::move(r));
            }
        // All held-out means remain. Only TRAINING channels touching any held-
        // out ORIGINAL native tap are excluded, before any colour residual.
        std::vector<std::uint8_t> validation_taps(3 * total_pixels);
        std::size_t rejected_training_channels = 0;
        for (const auto &r : rows)
            if (r.value.validation)
                for (auto p : r.taps)
                    for (unsigned c = 0; c < 3; ++c)
                        if (r.value.eligible_channels & (1U << c))
                            validation_taps[3 * p + c] = 1;
        for (auto &r : rows)
            if (!r.value.validation)
                for (unsigned c = 0; c < 3; ++c)
                    if (r.value.eligible_channels & (1U << c))
                        for (auto p : r.taps)
                            if (validation_taps[3 * p + c]) {
                                r.value.eligible_channels &= std::uint8_t(~(1U << c));
                                ++rejected_training_channels;
                                break;
                            }
        std::vector<SpatialColourObservation> observations;
        for (const auto &r : rows)
            observations.push_back(r.value);
        std::cout << "Spatial observations " << observations.size() << " / block " << block
                  << " / training channels excluded by disjoint-tap guard " << rejected_training_channels
                  << std::endl;
        const SpatialColourConfig field_config;
        const auto fit = fit_spatial_colour(observations, data.images.size(), base.reference, field_config);
        // No boundary/seam coordinates have entered collection or fitting.
        fs::create_directories(root);
        std::ofstream fields(root / "fields.csv"), checks(root / "checks.csv"), meta(root / "result.json");
        fields << std::setprecision(17) << "frame,channel,c0,c1,c2,c3,c4,c5\n";
        for (std::size_t f = 0; f < fit.fields.size(); ++f)
            for (unsigned c = 0; c < 3; ++c) {
                fields << f << ',' << c;
                for (auto v : fit.fields[f][c])
                    fields << ',' << v;
                fields << '\n';
            }
        checks << std::setprecision(17)
               << "first,second,channel,training,validation,mse_before,mse_after,p95_before,p95_after,"
                  "supported\n";
        std::size_t supported = 0;
        for (const auto &c : fit.checks) {
            supported += c.supported;
            checks << c.first << ',' << c.second << ',' << c.channel << ',' << c.training << ','
                   << c.validation << ',' << c.mse_before << ',' << c.mse_after << ',' << c.p95_before << ','
                   << c.p95_after << ',' << c.supported << '\n';
        }
        meta << "{\"candidate_available\":" << (fit.candidate_available ? "true" : "false")
             << ",\"supported\":" << (fit.supported ? "true" : "false") << ",\"status\":\"" << fit.status
             << "\",\"observations\":" << observations.size() << ",\"native_validation_block\":" << block
             << ",\"geometric_unknown_observations\":" << geometric_unknown
             << ",\"training_channels_excluded_for_validation_overlap\":" << rejected_training_channels
             << ",\"native_new_field_train_validation_tap_overlap\":0,\"validation_is_conditional_on_"
                "immutable_base_colour\":true,\"maximum_correction\":0.06,\"seam_marker_used_for_fit\":false,"
                "\"quality_thresholds_changed\":false,\"applied_to_renderer\":false}\n";
        finish(fields);
        finish(checks);
        finish(meta);
        std::cout << fit.status << " / held-out pair/channel checks " << supported << '/' << fit.checks.size()
                  << " / correction bound unchanged .06" << std::endl;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
