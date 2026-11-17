#include "native_probe_io.hpp"
#include "panorama/adaptive_native_refinement.hpp"
#include "panorama/mesh_io.hpp"
#include "panorama/native_image_geometry_io.hpp"
#include "panorama/rotation_camera_validation.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <iterator>
using namespace panorama;
using namespace verification::native_io;
int main(int argc, char **argv) {
    try {
        require(argc == 3 || argc == 4,
                "Supply native series run, new bounded-model output and optional coarse series run");
        const auto input = fs::canonical(argv[1]), out = fs::weakly_canonical(argv[2]);
        require(!fs::exists(out), "Bounded proposal output must be new");
        const auto sizes = csv(input / "native-global-baseline/sources.csv", 4),
                   poses = csv(input / "native-global-baseline/poses.csv", 10),
                   sample = csv(input / "native-global-baseline/sampling-poses.csv", 10),
                   points = csv(input / "native-features.csv", 6), edges = csv(input / "edges.csv", 12);
        require(sizes.size() == poses.size() && sizes.size() == sample.size(),
                "Bounded source arrays differ");
        std::vector<RgbImage> images;
        std::vector<CoupledDeformationFrame> frames;
        std::vector<Homography> sampling;
        std::size_t reference = sizes.size();
        for (std::size_t f = 0; f < sizes.size(); ++f) {
            images.push_back(read_rgb8(input / ("F" + std::to_string(f) + ".png")));
            require(index(sizes[f][0]) == f && images[f].width == index(sizes[f][1]) &&
                        images[f].height == index(sizes[f][2]) &&
                        rgb8_fingerprint(images[f]) == std::stoull(sizes[f][3]),
                    "Bounded original binding differs");
            Homography h{}, s{};
            for (unsigned k = 0; k < 9; ++k) {
                h[k] = number(poses[f][k + 1]);
                s[k] = number(sample[f][k + 1]);
            }
            sampling.push_back(s);
            frames.push_back({images[f].width, images[f].height, h, {}});
            bool identity = h[8] != 0;
            for (unsigned k = 0; k < 9 && identity; ++k)
                identity = std::abs(h[k] / h[8] - identity_homography[k]) < 1e-12;
            if (identity) {
                require(reference == sizes.size(), "Ambiguous bounded reference");
                reference = f;
            }
        }
        require(reference < sizes.size(), "Bounded model reference absent");
        std::vector<CoupledDeformationObservation> fitting, local;
        for (const auto &r : points)
            fitting.push_back(
                {index(r[0]), index(r[1]), {number(r[2]), number(r[3])}, {number(r[4]), number(r[5])}});
        if (argc == 4) {
            const auto coarse = fs::canonical(argv[3]);
            // A historical camera-review export is acceptable only when every
            // source pixel and the initial matching/pose state are identical.
            for (const auto name : {"edges.csv", "common-claims.csv", "diagnostic-poses.csv"}) {
                std::ifstream a(input / name, std::ios::binary), b(coarse / name, std::ios::binary);
                require(a && b &&
                            std::equal(std::istreambuf_iterator<char>(a), {},
                                       std::istreambuf_iterator<char>(b), {}),
                        "Coarse fitting state differs from the native run");
            }
            for (std::size_t f = 0; f < images.size(); ++f) {
                const auto original = read_rgb8(coarse / ("F" + std::to_string(f) + ".png"));
                require(original.width == images[f].width && original.height == images[f].height &&
                            original.pixels == images[f].pixels,
                        "Coarse fitting original pixels differ");
            }
            const auto exported = coarse / "coarse-fitting.csv";
            const auto rows = csv(fs::exists(exported)
                                      ? exported
                                      : coarse / "rotation-camera-review/initialization/fitting-matches.csv",
                                  7);
            local = std::move(fitting);
            fitting.clear();
            for (const auto &r : rows) {
                require(number(r[6]) > 0, "Nonpositive coarse fitting weight");
                fitting.push_back(
                    {index(r[0]), index(r[1]), {number(r[2]), number(r[3])}, {number(r[4]), number(r[5])}});
            }
        }
        CoupledDeformationConfig config;
        config.huber_native_threshold = GeometryConfig{}.inlier_threshold;
        std::cout << "Bounded source model / global fitting " << fitting.size() << " / local fitting "
                  << local.size() << std::endl;
        const auto fit = refine_adaptive_native_geometry(frames, fitting, local, reference, config);
        fs::create_directories(out);
        std::ofstream state(out / "model.json");
        state << std::boolalpha << std::setprecision(17) << "{\"available\":" << fit.available
              << ",\"status\":\"" << fit.status << "\",\"global_fitting_observations\":" << fitting.size()
              << ",\"local_fitting_observations\":" << local.size()
              << ",\"coarse_state_verified\":" << (argc == 4) << ",\"coarse_edge_weights_applied\":false"
              << ",\"local_model_requested\":" << fit.local_model_requested
              << ",\"huber_native_threshold\":" << config.huber_native_threshold
              << ",\"regularization\":" << config.regularization << ",\"radius\":" << config.new_field_radius
              << ",\"panorama_adopted\":false}\n";
        finish(state);
        require(fit.available && fit.model.proposed_poses.size() == frames.size() &&
                    fit.model.proposed.size() == frames.size(),
                "Bounded model proposal unavailable");
        std::vector<ForwardSourceMesh> meshes;
        std::ofstream certificates(out / "certificates.csv");
        certificates << std::setprecision(17) << "frame,vertices,injective,min_jacobian,status\n";
        bool injective = true;
        for (std::size_t f = 0; f < frames.size(); ++f) {
            const auto w = frames[f].width, h = frames[f].height, nx = (w + 15) / 16 + 1,
                       ny = (h + 15) / 16 + 1;
            std::vector<Point2d> vertices;
            vertices.reserve(nx * ny);
            if (fit.model.proposed[f]) {
                auto field = *fit.model.proposed[f];
                require(certify_local_deformation(field),
                        "Bounded proposal lost its global field certificate");
            }
            for (std::size_t y = 0; y < ny; ++y)
                for (std::size_t x = 0; x < nx; ++x) {
                    const Point2d p{-.5 + double(w) * x / (nx - 1), -.5 + double(h) * y / (ny - 1)};
                    const auto deformed = deform_image_coordinate(
                        fit.model.proposed[f] ? &*fit.model.proposed[f] : nullptr, w, h, p);
                    const auto q = project(fit.model.proposed_poses[f], deformed);
                    require(bool(q), "Bounded field crosses a source pole");
                    vertices.push_back(*q);
                }
            meshes.emplace_back(w, h, nx, ny, vertices);
            const auto &c = meshes.back().certificate();
            injective = injective && c.injective;
            certificates << f << ',' << vertices.size() << ',' << c.injective << ',' << c.minimum_jacobian
                         << ',' << c.status << '\n';
        }
        finish(certificates);
        require(injective, "Sampled bounded source meshes still lack injectivity");
        write_source_meshes(out / "meshes", meshes);
        std::vector<NativeGeometryPair> obligations;
        for (const auto &r : edges)
            obligations.push_back({index(r[1]), index(r[2]), bool(index(r[5]))});
        const auto audit = audit_native_image_geometry(
            images, fit.model.proposed_poses, obligations, rotation_camera_native_config(),
            [&](auto done, auto total) {
                std::cout << "Bounded native image audit " << done << '/' << total << std::endl;
            },
            {}, meshes, sampling);
        write_native_image_geometry(out / "native-audit", images, fit.model.proposed_poses, audit,
                                    audit.configuration, false);
        std::cout << "Bounded source proposal, native support " << audit.image_alignment_supported
                  << " / no panorama adoption\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
