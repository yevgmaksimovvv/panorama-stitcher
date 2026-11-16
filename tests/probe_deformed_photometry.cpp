#include "compact_composition_probe.hpp"
#include "colour_render_contract.hpp"
#include "json_root_flag.hpp"
#include "native_probe_io.hpp"
#include "pair_support.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/native_image_geometry.hpp"
#include "panorama/series_photometry.hpp"
#include "reference_deformed_geometry.hpp"
#include "sha256.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace {
using namespace panorama;
using namespace verification::native_io;
namespace oracle = verification::reference_deformation;
using Matrix = std::array<long double, 9>;
std::string read_text(const fs::path &path) {
    std::ifstream in(path);
    require(bool(in), "Missing frozen metadata");
    return {std::istreambuf_iterator<char>(in), {}};
}
Matrix inverse(Matrix h) {
    return {h[4] * h[8] - h[5] * h[7], h[2] * h[7] - h[1] * h[8], h[1] * h[5] - h[2] * h[4],
            h[5] * h[6] - h[3] * h[8], h[0] * h[8] - h[2] * h[6], h[2] * h[3] - h[0] * h[5],
            h[3] * h[7] - h[4] * h[6], h[1] * h[6] - h[0] * h[7], h[0] * h[4] - h[1] * h[3]};
}
oracle::Point project(Matrix h, oracle::Point p) {
    const auto z = h[6] * p[0] + h[7] * p[1] + h[8];
    require(std::abs(z) > 1e-20L, "Independent projection has a pole");
    return {(h[0] * p[0] + h[1] * p[1] + h[2]) / z, (h[3] * p[0] + h[4] * p[1] + h[5]) / z};
}
std::array<float, 3> sample(const RgbImage &image, oracle::Point p) {
    require(p[0] >= 0 && p[1] >= 0 && p[0] <= image.width - 1 && p[1] <= image.height - 1,
            "Independent native sample is outside source");
    static const auto lut = [] {
        std::array<float, 256> out{};
        for (unsigned i = 0; i < 256; ++i) {
            const auto c = i / 255.L;
            out[i] = float(c <= .04045L ? c / 12.92L : std::pow((c + .055L) / 1.055L, 2.4L));
        }
        return out;
    }();
    const auto x = std::size_t(p[0]), y = std::size_t(p[1]);
    std::array<float, 3> out{};
    for (unsigned c = 0; c < 3; ++c) {
        long double value = 0;
        for (unsigned dy = 0; dy < 2; ++dy)
            for (unsigned dx = 0; dx < 2; ++dx)
                value += (dx ? p[0] - x : 1 - (p[0] - x)) * (dy ? p[1] - y : 1 - (p[1] - y)) *
                         lut[image.pixels[3 * (std::min(y + dy, image.height - 1) * image.width +
                                               std::min(x + dx, image.width - 1)) +
                                          c]];
        out[c] = float(value);
    }
    return out;
}
void line(detail::raster::Canvas &canvas, double x, double y, double xx, double yy,
          detail::raster::Colour colour) {
    const auto steps = std::size_t(std::ceil(std::max(std::abs(xx - x), std::abs(yy - y))));
    for (std::size_t i = 0; i <= steps; ++i) {
        const auto t = steps ? double(i) / steps : 0;
        const auto a = std::llround(std::lerp(x, xx, t)), b = std::llround(std::lerp(y, yy, t));
        if (a >= 0 && b >= 0 && a < static_cast<long long>(canvas.image.width) &&
            b < static_cast<long long>(canvas.image.height))
            for (unsigned c = 0; c < 3; ++c)
                canvas.image.pixels[3 * (std::size_t(b) * canvas.image.width + std::size_t(a)) + c] =
                    colour[c];
    }
}
void cross(detail::raster::Canvas &canvas, double x, double y, detail::raster::Colour colour) {
    line(canvas, x - 3, y, x + 3, y, colour);
    line(canvas, x, y - 3, x, y + 3, colour);
}
struct Check {
    std::size_t observations = 0, channels = 0;
    double position = 0, mean = 0;
};
Check verify(const SeriesPhotometry &result, std::span<const RgbImage> images,
             std::span<const Homography> poses, const std::vector<std::optional<oracle::Field>> &fields) {
    Check out;
    for (const auto &edge : result.edges) {
        const auto a = edge.source, b = edge.target;
        Matrix ha{}, hb{};
        std::copy(poses[a].begin(), poses[a].end(), ha.begin());
        std::copy(poses[b].begin(), poses[b].end(), hb.begin());
        const auto hi = inverse(ha);
        const auto map = [&](oracle::Point p) {
            const auto q = oracle::forward(fields[b], images[b].width, images[b].height, p);
            return oracle::inverse(fields[a], images[a].width, images[a].height, project(hi, project(hb, q)));
        };
        for (const auto &p : edge.observations) {
            const auto q = map({p.target.x, p.target.y});
            out.position = std::max(out.position, double(std::hypot(q[0] - p.source.x, q[1] - p.source.y)));
            std::array<double, 3> a_mean{}, b_mean{};
            for (int dy = -3; dy <= 3; ++dy)
                for (int dx = -3; dx <= 3; ++dx) {
                    const oracle::Point target{p.target.x + dx, p.target.y + dy};
                    const auto av = sample(images[a], map(target)), bv = sample(images[b], target);
                    for (unsigned c = 0; c < 3; ++c) {
                        a_mean[c] += av[c];
                        b_mean[c] += bv[c];
                    }
                }
            for (unsigned c = 0; c < 3; ++c) {
                out.mean = std::max({out.mean, std::abs(double(float(a_mean[c] / 49)) - p.source_mean[c]),
                                     std::abs(double(float(b_mean[c] / 49)) - p.target_mean[c])});
                out.channels += 2;
            }
            ++out.observations;
        }
    }
    require(out.observations > 0 && out.position < 1e-6 && out.mean < 3e-7,
            "Nonlinear measurements differ from independent original-RGB oracle");
    return out;
}
std::size_t conflicts(const SeriesPhotometry &r) {
    return std::count_if(r.edges.begin(), r.edges.end(), [](const auto &e) { return e.critical_conflict; });
}
double percentile(std::vector<double> values, double fraction) {
    if (values.empty())
        return -1;
    std::sort(values.begin(), values.end());
    return values[std::size_t(fraction * (values.size() - 1))];
}
double correlation(const std::vector<double> &a, const std::vector<double> &b) {
    require(a.size() == b.size(), "Diagnostic cohorts differ");
    if (a.empty())
        return -2;
    long double ax = 0, bx = 0, aa = 0, bb = 0, ab = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        ax += a[i];
        bx += b[i];
    }
    ax /= a.size();
    bx /= a.size();
    for (std::size_t i = 0; i < a.size(); ++i) {
        const auto x = a[i] - ax, y = b[i] - bx;
        aa += x * x;
        bb += y * y;
        ab += x * y;
    }
    return aa > 0 && bb > 0 ? double(ab / std::sqrt(aa * bb)) : -2;
}
// Reference files are opened only AFTER both production estimates are frozen.
// This function exports evaluation only; it cannot return candidate geometry,
// fitted colour maps or acceptance decisions to the estimator/compositor.
void diagnose_conflicts(const fs::path &manifest, const fs::path &root, const SeriesPhotometry &result,
                        std::span<const RgbImage> images, std::span<const Homography> poses,
                        std::span<const std::optional<LocalDeformation>> fields) {
    const auto rows = csv(manifest, 2);
    require(rows.size() == images.size(), "Evaluation reference slots differ");
    std::vector<Matrix> reference_to_image;
    std::ofstream manifest_copy(root / "evaluation-reference-sha256.csv");
    manifest_copy << "frame,path,sha256\n";
    for (std::size_t i = 0; i < rows.size(); ++i) {
        require(index(rows[i][0]) == i, "Evaluation reference ordering differs");
        Matrix h{1, 0, 0, 0, 1, 0, 0, 0, 1};
        if (rows[i][1] != "identity") {
            const auto file = fs::path(rows[i][1]).is_absolute() ? fs::path(rows[i][1])
                                                                 : manifest.parent_path() / rows[i][1];
            const auto known = verification::read_reference_homography(file);
            std::copy(known.begin(), known.end(), h.begin());
            manifest_copy << i << ',' << quote(fs::absolute(file).string()) << ','
                          << verification::file_sha256(file) << '\n';
        } else
            manifest_copy << i << ",identity,identity\n";
        reference_to_image.push_back(h);
    }
    finish(manifest_copy);
    std::ofstream json(root / "conflict-diagnosis.json"), channels(root / "conflict-diagnosis-channels.csv"),
        cohort(root / "geometry-cohort.csv");
    json << std::setprecision(17)
         << "{\"evaluation_only\":true,\"reference_used_for_fitting\":false,\"pairs\":[";
    channels << std::setprecision(17)
             << "edge,source,target,channel,heldout_common_sites,current_correlation,reference_correlation,"
                "current_median,current_p95,reference_median,reference_p95,reference_unavailable_sites\n";
    cohort << std::setprecision(17)
           << "edge,channel,total_sites,geometry_supported_sites,training,validation,correlation,median,p95,"
              "median_limit,p95_limit,reason\n";
    bool first = true;
    for (std::size_t e = 0; e < result.edges.size(); ++e) {
        const auto &edge = result.edges[e];
        if (!edge.critical_conflict)
            continue;
        const auto a = edge.source, b = edge.target;
        require((fields.empty() || (!fields[a] && !fields[b])),
                "Global native auditor cannot silently ignore local deformations");
        const std::array<NativeGeometryPair, 1> pair{{{std::min(a, b), std::max(a, b), true}}};
        const auto geometry = audit_native_image_geometry(images, poses, pair);
        const auto &g = geometry.pairs.at(0);
        std::vector<Point2d> queries;
        for (const auto &p : edge.observations)
            queries.push_back(p.target);
        std::vector<NativeGeometryObservation> native_points;
        for (std::size_t start = 0; start < queries.size(); start += 4096) {
            const auto points =
                measure_native_pair_points(images[b], images[a], *edge.sampling_model,
                                           std::span<const Point2d>(queries).subspan(
                                               start, std::min<std::size_t>(4096, queries.size() - start)));
            native_points.insert(native_points.end(), points.begin(), points.end());
        }
        require(native_points.size() == edge.observations.size(), "Geometric cohort omitted attempts");
        std::array<std::vector<radiometry::Sample>, 3> geometry_samples;
        std::size_t geometric = 0;
        const NativeImageGeometryConfig gates;
        detail::raster::Canvas mask(images[b].width, images[b].height);
        mask.image = images[b];
        std::ofstream points_csv(root / ("geometry-cohort-pair-" + std::to_string(e) + ".csv"));
        points_csv
            << std::setprecision(17)
            << "index,tx,ty,validation,match_valid,predicted_distance,symmetric_drift,accepted,status\n";
        for (std::size_t k = 0; k < native_points.size(); ++k) {
            const auto &p = edge.observations[k];
            const auto &n = native_points[k];
            const bool accepted = n.match_valid && n.predicted_distance <= gates.maximum_patch_distance &&
                                  n.symmetric_drift <= gates.maximum_p95_drift;
            geometric += accepted;
            points_csv << k << ',' << p.target.x << ',' << p.target.y << ',' << p.validation << ','
                       << n.match_valid << ',' << n.predicted_distance << ',' << n.symmetric_drift << ','
                       << accepted << ',' << n.status << '\n';
            cross(mask, p.target.x, p.target.y,
                  accepted ? detail::raster::Colour{0, 255, 100} : detail::raster::Colour{255, 70, 70});
            for (unsigned c = 0; c < 3; ++c) {
                const bool valid = accepted && (p.valid_channels & (1U << c));
                geometry_samples[c].push_back(
                    {valid ? p.source_mean[c] : 0, valid ? p.target_mean[c] : 0, p.validation});
            }
        }
        finish(points_csv);
        mask.save(root / ("geometry-cohort-pair-" + std::to_string(e) + ".png"));
        for (unsigned c = 0; c < 3; ++c) {
            const auto f = radiometry::fit_relation(geometry_samples[c]);
            cohort << e << ',' << c << ',' << native_points.size() << ',' << geometric << ',' << f.training
                   << ',' << f.validation << ',' << f.validation_correlation << ','
                   << f.validation_median_target << ',' << f.validation_p95_target << ','
                   << f.validation_median_limit << ',' << f.validation_p95_limit << ',' << f.reason << '\n';
        }
        std::vector<double> position;
        std::array<std::vector<double>, 3> current, truth, target, current_error, truth_error;
        std::size_t unavailable = 0;
        const auto inverse_target = inverse(reference_to_image[b]);
        const auto mapping = [&](oracle::Point p) {
            return project(reference_to_image[a], project(inverse_target, p));
        };
        for (const auto &p : edge.observations) {
            const auto q = mapping({p.target.x, p.target.y});
            position.push_back(double(std::hypot(q[0] - p.source.x, q[1] - p.source.y)));
            if (!p.validation)
                continue;
            bool valid = true;
            std::array<double, 3> mean{};
            for (int dy = -3; dy <= 3 && valid; ++dy)
                for (int dx = -3; dx <= 3; ++dx) {
                    const auto s = mapping({p.target.x + dx, p.target.y + dy});
                    if (s[0] < 0 || s[1] < 0 || s[0] > images[a].width - 1 || s[1] > images[a].height - 1) {
                        valid = false;
                        break;
                    }
                    const auto rgb = sample(images[a], s);
                    for (unsigned c = 0; c < 3; ++c)
                        mean[c] += rgb[c] / 49.;
                }
            if (!valid) {
                ++unavailable;
                continue;
            }
            for (unsigned c = 0; c < 3; ++c)
                if (p.valid_channels & (1U << c)) {
                    current[c].push_back(p.source_mean[c]);
                    truth[c].push_back(mean[c]);
                    target[c].push_back(p.target_mean[c]);
                    const auto &fit = edge.channels[c];
                    current_error[c].push_back(std::abs(fit.proposed_gain * p.source_mean[c] +
                                                        fit.proposed_bias - p.target_mean[c]));
                    truth_error[c].push_back(
                        std::abs(fit.proposed_gain * mean[c] + fit.proposed_bias - p.target_mean[c]));
                }
        }
        json << (first ? "" : ",") << "{\"edge\":" << e << ",\"source\":" << a << ",\"target\":" << b
             << ",\"native_geometry_supported\":" << (g.supported ? "true" : "false")
             << ",\"eligible\":" << g.eligible << ",\"matched\":" << g.matched
             << ",\"native_median_drift_px\":" << g.median_drift << ",\"native_p95_drift_px\":" << g.p95_drift
             << ",\"reference_median_error_px\":" << percentile(position, .5)
             << ",\"reference_p95_error_px\":" << percentile(position, .95)
             << ",\"reference_max_error_px\":" << percentile(position, 1) << "}";
        first = false;
        for (unsigned c = 0; c < 3; ++c)
            channels << e << ',' << a << ',' << b << ',' << c << ',' << current[c].size() << ','
                     << correlation(current[c], target[c]) << ',' << correlation(truth[c], target[c]) << ','
                     << percentile(current_error[c], .5) << ',' << percentile(current_error[c], .95) << ','
                     << percentile(truth_error[c], .5) << ',' << percentile(truth_error[c], .95) << ','
                     << unavailable << '\n';
    }
    json << "]}\n";
    finish(json);
    finish(channels);
    finish(cohort);
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc >= 4, "Usage: panorama_probe_deformed_photometry FROZEN_RUN COMPOSITION NEW_OUTPUT "
                           "[--evaluate-references MANIFEST_CSV] [--native-correspondences]");
        fs::path reference_manifest;
        fs::path cached_colour;
        bool compose_candidate = false;
        SeriesPhotometryConfig measurement_config;
        for (int i = 4; i < argc; ++i) {
            const std::string_view option(argv[i]);
            if (option == "--native-correspondences")
                measurement_config.require_native_correspondences = true;
            else if (option == "--legacy-correspondences")
                measurement_config.require_native_correspondences = false;
            else if (option == "--compose-candidate")
                compose_candidate = true;
            else if(option=="--cached-colour" && i+1<argc)
                cached_colour=fs::canonical(argv[++i]);
            else if (option == "--evaluate-references" && i + 1 < argc)
                reference_manifest = argv[++i];
            else
                throw std::invalid_argument("Unknown compact photometry option");
        }
        const fs::path frozen(argv[1]), composition(argv[2]), root(argv[3]);
        require(!fs::exists(root), "Compact photometry output already exists");
        const auto inputs = csv(frozen / "inputs.csv", 3),
                   pose_rows = csv(frozen / "working/diagnostic-poses.csv", 10),
                   edge_rows = csv(frozen / "working/edges.csv", 12);
        require(inputs.size() >= 5 && inputs.size() <= 15 && pose_rows.size() == inputs.size(),
                "Frozen source slots differ");
        const auto state = read_text(frozen / "working/geometry.json");
        require(verification::json_root_flag(state, "geometry_supported") &&
                    verification::json_root_flag(state, "initial_graph_supported"),
                "Frozen geometry is unsupported");
        std::vector<RgbImage> images;
        SeriesPipelineResult geometry;
        geometry.geometry_supported = geometry.initial.graph.accepted = true;
        bool native_equal = true;
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            require(index(inputs[i][0]) == i && index(pose_rows[i][0]) == i, "Frozen frame order changed");
            require(verification::file_sha256(inputs[i][1]) == inputs[i][2],
                    "Original photo SHA-256 changed");
            const fs::path file(inputs[i][1]);
            const auto original = file.extension() == ".ppm" ? verification::read_ppm(file) : read_rgb8(file);
            images.push_back(read_rgb8(frozen / "working" / ("F" + std::to_string(i) + ".png")));
            native_equal &= original.width == images.back().width &&
                            original.height == images.back().height &&
                            original.pixels == images.back().pixels;
            geometry.initial.frames.push_back({images.back().width, images.back().height});
            Homography h{};
            for (std::size_t k = 0; k < 9; ++k)
                h[k] = number(pose_rows[i][k + 1]);
            geometry.diagnostic_poses.push_back(h);
        }
        for (std::size_t e = 0; e < edge_rows.size(); ++e) {
            const auto &r = edge_rows[e];
            require(index(r[0]) == e && index(r[1]) < inputs.size() && index(r[2]) < inputs.size(),
                    "Frozen edge order changed");
            SeriesEdge edge;
            edge.source = index(r[1]);
            edge.target = index(r[2]);
            edge.mandatory_pair_gates_passed = index(r[3]);
            geometry.initial.edges.push_back(edge);
            geometry.protected_edges.push_back(std::uint8_t(index(r[5])));
        }
        const bool candidate_poses_loaded=fs::exists(composition/"candidate-poses.csv");
        if(candidate_poses_loaded) {
            const auto candidate_rows=csv(composition/"candidate-poses.csv",10);
            require(candidate_rows.size()==images.size(),"Photometric candidate camera slots differ");
            for(std::size_t f=0;f<candidate_rows.size();++f) {
                require(index(candidate_rows[f][0])==f,"Photometric candidate camera order changed");
                Homography h{};for(unsigned k=0;k<9;++k)h[k]=number(candidate_rows[f][k+1]);
                require(bool(invert_homography(h)),"Photometric candidate camera is singular");
                geometry.diagnostic_poses[f]=h;
            }
        }
        const auto independent_fields = oracle::read(composition, images.size());
        const auto frame_rows = csv(composition / "deformation-frames.csv", 6),
                   controls = csv(composition / "deformation-coefficients.csv", 6);
        std::vector<std::optional<LocalDeformation>> fields(images.size());
        for (std::size_t i = 0; i < fields.size(); ++i)
            if (independent_fields[i]) {
                LocalDeformation d;
                d.radius = number(frame_rows[i][2]);
                d.lipschitz_bound = number(frame_rows[i][3]);
                d.displacement_bound = {number(frame_rows[i][4]), number(frame_rows[i][5])};
                for (const auto &r : controls)
                    if (index(r[0]) == i) {
                        d.centres.push_back({number(r[2]), number(r[3])});
                        d.coefficients.push_back({number(r[4]), number(r[5])});
                    }
                fields[i] = std::move(d);
            }
        if(!cached_colour.empty()) {
            require(compose_candidate && reference_manifest.empty(),"Cached colour mode only renders an immutable measured contract");
            const auto cached=verification::colour_contract::read(cached_colour,inputs,images,geometry.diagnostic_poses,fields);
            require(cached.photo.correspondence_policy==(measurement_config.require_native_correspondences?"native_adaptive_geometry":"fixed_warp_overlap"),"Cached colour correspondence policy differs");
            fs::create_directories(root);
            verification::compact_composition::run(root,images,geometry,cached.photo,fields,independent_fields);
            std::ofstream verified(root/"verification.json");verified<<"{\"deformed_supported\":true,\"own_cpp_cached_colour_render\":true,\"original_rgb_identity_checked\":true,\"geometry_context_checked\":true,\"colour_calibration_recomputed\":false,\"raw_calibration_samples_loaded\":false,\"producer_warnings\":"<<cached.producer_warnings<<",\"reference_geometry_loaded\":false,\"final_panorama_written\":false}\n";finish(verified);
            return 0;
        }
        SeriesPhotometryConfig legacy_config;
        legacy_config.require_native_correspondences = false;
        const auto baseline = estimate_series_photometry(images, geometry, legacy_config);
        const auto measured = estimate_series_photometry(images, geometry, measurement_config, fields);
        const auto checked = verify(measured, images, geometry.diagnostic_poses, independent_fields);
        require(series_photometry_geometry_matches(measured, geometry.diagnostic_poses, fields),
                "Measured context is unbound");
        fs::create_directories(root);
        if(measured.supported)verification::colour_contract::write(root/"colour-render-contract",inputs,measured);
        if (compose_candidate) {
            std::cout
                << "Composing candidate with measured colours; native/final certification remains separate"
                << std::endl;
            verification::compact_composition::run(root, images, geometry, measured, fields,
                                                   independent_fields);
        }
        if (!reference_manifest.empty())
            diagnose_conflicts(reference_manifest, root, measured, images, geometry.diagnostic_poses, fields);
        if (measurement_config.require_native_correspondences) {
            std::ofstream evidence(root / "correspondence-geometry.csv");
            evidence << std::setprecision(17)
                     << "edge,index,channel,tx,ty,validation,clipping_valid,calibration_admitted,eligible,"
                        "match_valid,predicted_distance,best_distance,second_distance,roundtrip,symmetric_"
                        "drift,status\n";
            for (std::size_t e = 0; e < measured.edges.size(); ++e) {
                const auto &edge = measured.edges[e];
                for (std::size_t c = 0; c < 3; ++c)
                    for (std::size_t k = 0; k < edge.correspondence_geometry[c].size(); ++k) {
                        const auto &n = edge.correspondence_geometry[c][k];
                        const auto &p = edge.observations[k];
                        evidence << e << ',' << k << ',' << c << ',' << p.target.x << ',' << p.target.y << ','
                                 << p.validation << ',' << bool(p.valid_channels & (1U << c)) << ','
                                 << bool(p.geometry_channels & (1U << c)) << ',' << n.eligible << ','
                                 << n.match_valid << ',' << n.predicted_distance << ',' << n.best_distance
                                 << ',' << n.second_distance << ',' << n.roundtrip << ',' << n.symmetric_drift
                                 << ',' << n.status << '\n';
                    }
            }
            finish(evidence);
        }
        if (measured.supported) {
            std::ofstream maps(root / "accepted-colour-maps.csv");
            maps << std::setprecision(17) << "frame,gain_r,gain_g,gain_b,bias_r,bias_g,bias_b\n";
            const auto accepted = supported_series_colour_maps(measured);
            for (std::size_t i = 0; i < accepted.size(); ++i) {
                maps << i;
                for (auto x : accepted[i].gain)
                    maps << ',' << x;
                for (auto x : accepted[i].bias)
                    maps << ',' << x;
                maps << '\n';
            }
            finish(maps);
        }
        std::ofstream channels(root / "channels.csv");
        channels << std::setprecision(17)
                 << "mode,edge,source,target,critical,channel,training,validation,gain,bias,correlation,"
                    "median_limit,p95_limit,reason\n";
        for (unsigned mode = 0; mode < 2; ++mode) {
            const auto &r = mode ? measured : baseline;
            for (std::size_t e = 0; e < r.edges.size(); ++e)
                for (unsigned c = 0; c < 3; ++c) {
                    const auto &edge = r.edges[e];
                    const auto &fit = edge.channels[c];
                    channels << (mode ? "deformed" : "global") << ',' << e << ',' << edge.source << ','
                             << edge.target << ',' << edge.critical_conflict << ',' << c << ','
                             << fit.training << ',' << fit.validation << ',' << fit.proposed_gain << ','
                             << fit.proposed_bias << ',' << fit.validation_correlation << ','
                             << fit.validation_median_limit << ',' << fit.validation_p95_limit << ','
                             << fit.reason << '\n';
                }
        }
        finish(channels);
        // Select a diagnostic edge by mean coordinate change, AFTER estimation.
        // This selection never enters fitting, validation or thresholds.
        std::size_t chosen = 0;
        double largest = -1;
        for (std::size_t e = 0; e < measured.edges.size(); ++e) {
            const auto &edge = measured.edges[e];
            double sum = 0;
            for (const auto &p : edge.observations) {
                const auto q = panorama::project(*edge.sampling_model, p.target);
                require(bool(q), "Global diagnostic sample has a pole");
                sum += std::hypot(q->x - p.source.x, q->y - p.source.y);
            }
            const auto mean = edge.observations.empty() ? 0 : sum / edge.observations.size();
            if (mean > largest) {
                largest = mean;
                chosen = e;
            }
        }
        using namespace detail::raster;
        Canvas sheet(1680, 900);
        sheet.rectangle(0, 0, 1680, 102, ink);
        sheet.text(24, 20, "COLOUR SAMPLING / SAME ORIGINAL PHOTOS / FIXED THRESHOLDS", 3, white);
        sheet.text(24, 64, "CANDIDATE GEOMETRY / MEASUREMENTS ONLY / NOT A FINISHED PANORAMA", 2, white);
        const auto &edge = measured.edges[chosen];
        sheet.text(24, 122, "SOURCE F" + std::to_string(edge.source) + " / ORANGE OLD / CYAN GEOMETRY-AWARE",
                   2);
        sheet.text(864, 122, "TARGET F" + std::to_string(edge.target) + " / WHITE SAMPLE CENTRES", 2);
        const auto draw_image = [&](std::size_t frame, std::size_t x) {
            const auto &image = images[frame];
            const auto scale = std::min(792. / image.width, 592. / image.height);
            const auto w = std::size_t(image.width * scale), h = std::size_t(image.height * scale);
            sheet.fit(image, x, 156, 792, 592, true);
            return std::array<double, 3>{double(x + (792 - w) / 2), double(156 + (592 - h) / 2), scale};
        };
        const auto left = draw_image(edge.source, 24), right = draw_image(edge.target, 864);
        const auto stride = std::max<std::size_t>(1, (edge.observations.size() + 59) / 60);
        for (std::size_t i = 0; i < edge.observations.size(); i += stride) {
            const auto &p = edge.observations[i];
            const auto old = panorama::project(*edge.sampling_model, p.target);
            const auto x = left[0] + (p.source.x + .5) * left[2] - .5,
                       y = left[1] + (p.source.y + .5) * left[2] - .5;
            const auto xx = left[0] + (old->x + .5) * left[2] - .5,
                       yy = left[1] + (old->y + .5) * left[2] - .5;
            line(sheet, xx, yy, x, y, {255, 160, 0});
            cross(sheet, xx, yy, {255, 160, 0});
            cross(sheet, x, y, {0, 255, 255});
            cross(sheet, right[0] + (p.target.x + .5) * right[2] - .5,
                  right[1] + (p.target.y + .5) * right[2] - .5, white);
        }
        sheet.text(24, 772,
                   "GLOBAL CONFLICT EDGES " + std::to_string(conflicts(baseline)) + " / DEFORMED " +
                       std::to_string(conflicts(measured)),
                   2);
        sheet.text(24, 804,
                   "ALL " + std::to_string(checked.channels) +
                       " PATCH-MEAN CHANNELS CHECKED BY INDEPENDENT RGB ORACLE",
                   2);
        sheet.text(24, 836,
                   measured.supported
                       ? "COLOUR MODEL SUPPORTED / FINAL GEOMETRY AND SEAMS STILL REQUIRE VALIDATION"
                       : "COLOUR MODEL REFUSED / DO NOT APPLY CANDIDATE COEFFICIENTS",
                   2);
        sheet.text(24, 868,
                   "GRID MARKS ARE COLOUR MEASUREMENT LOCATIONS / THEY ARE NOT VERIFIED FEATURE MATCHES", 2);
        sheet.save(root / "sampling-geometry.png");
        std::ofstream json(root / "verification.json");
        json << std::setprecision(17)
             << "{\"implementation\":\"own "
                "C++20\",\"geometry_refitted\":false,\"thresholds_changed\":false,\"final_panorama_written\":"
                "false,\"frames\":"
             << images.size() << ",\"working_rgb_equals_originals\":" << (native_equal ? "true" : "false")
             << ",\"global_supported\":" << (baseline.supported ? "true" : "false")
             << ",\"deformed_supported\":" << (measured.supported ? "true" : "false")
             << ",\"global_conflict_edges\":" << conflicts(baseline)
             << ",\"deformed_conflict_edges\":" << conflicts(measured) << ",\"correspondence_policy\":\""
             << measured.correspondence_policy << "\""
             << ",\"evaluation_references_loaded\":" << (!reference_manifest.empty() ? "true" : "false")
             << ",\"observations_checked\":" << checked.observations
             << ",\"mean_channels_checked\":" << checked.channels
             << ",\"maximum_coordinate_error_px\":" << checked.position
             << ",\"maximum_mean_error\":" << checked.mean << ",\"diagnostic_edge\":" << chosen
             << ",\"mean_coordinate_change_px\":" << largest << ",\"status\":\"" << measured.status
             << "\",\"reasons\":[";
        for (std::size_t i = 0; i < measured.reasons.size(); ++i)
            json << (i ? ",\"" : "\"") << measured.reasons[i] << '"';
        json << "]}\n";
        finish(json);
        for (const auto &r : inputs)
            require(verification::file_sha256(r[1]) == r[2], "Original changed during compact probe");
        std::cout << read_text(root / "verification.json");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
