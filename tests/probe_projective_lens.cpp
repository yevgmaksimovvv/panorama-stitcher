#include "native_probe_io.hpp"
#include "panorama/native_image_geometry_io.hpp"
#include "panorama/projective_lens_bundle.hpp"
#include "panorama/rotation_camera_validation.hpp"
#include "reference_projective_lens.hpp"
#include <iomanip>
#include <iostream>
using namespace panorama;
using namespace verification::native_io;
int main(int argc, char **argv) {
    try {
        require(argc == 3 || (argc == 4 && std::string_view(argv[3]) == "--plain"),
                "Supply ordinary series, new projective output and optional --plain");
        const auto input = fs::canonical(argv[1]), output = fs::weakly_canonical(argv[2]);
        require(!fs::exists(output), "Projective experiment output must be new");
        const auto review = input / "rotation-camera-review", init = review / "initialization";
        const auto sizes = csv(review / "native-audit/sources.csv", 4),
                   poses = csv(input / "diagnostic-poses.csv", 10),
                   points = csv(init / "fitting-matches.csv", 7), edges = csv(input / "edges.csv", 12),
                   context = csv(init / "context.csv", 3),
                   sampling_rows = csv(init / "frozen-sampling-poses.csv", 10);
        require(context.size() == 1 && sizes.size() == poses.size() && sizes.size() == sampling_rows.size() &&
                    index(context[0][1]) == sizes.size(),
                "Projective experiment source context differs");
        const auto reference = index(context[0][0]);
        std::vector<RgbImage> images;
        std::vector<ProjectiveLensSource> sources;
        std::vector<Homography> sampling;
        for (std::size_t f = 0; f < sizes.size(); ++f) {
            images.push_back(read_rgb8(input / ("F" + std::to_string(f) + ".png")));
            require(index(sizes[f][0]) == f && index(sizes[f][1]) == images[f].width &&
                        index(sizes[f][2]) == images[f].height &&
                        std::stoull(sizes[f][3]) == rgb8_fingerprint(images[f]),
                    "Projective original RGB binding changed");
            Homography h{}, s{};
            require(index(poses[f][0]) == f && index(sampling_rows[f][0]) == f,
                    "Projective pose/source order differs");
            for (unsigned j = 0; j < 9; ++j) {
                h[j] = number(poses[f][j + 1]);
                s[j] = number(sampling_rows[f][j + 1]);
            }
            sources.emplace_back(SeriesFrame{images[f].width, images[f].height}, h);
            sampling.push_back(s);
        }
        std::vector<SeriesFitMatch> matches;
        for (const auto &p : points)
            matches.push_back({index(p[0]),
                               index(p[1]),
                               {{number(p[2]), number(p[3])}, {number(p[4]), number(p[5])}},
                               number(p[6])});
        ProjectiveLensBundleConfig config;
        config.refine_division_lenses = argc == 3;
        std::cout << "Projective " << (config.refine_division_lenses ? "division" : "plain") << " / all "
                  << matches.size() << " image matching observations / no evaluation H" << std::endl;
        const auto fit = refine_projective_lens_sources(sources, matches, reference, config);
        std::cout << fit.status << " / " << fit.initial_cost << " -> " << fit.final_cost << " / rank "
                  << fit.numerical_rank << '/' << fit.parameters << std::endl;
        fs::create_directories(output);
        long double independent = 0;
        const auto loss = [&](Point2d actual, Point2d expected) {
            const auto r = std::hypot((long double)actual.x - expected.x, (long double)actual.y - expected.y),
                       h = (long double)config.huber_pixels;
            return r <= h ? .5L * r * r : h * (r - .5L * h);
        };
        if (fit.final_cost >= 0) {
            for (const auto &m : matches) {
                const auto q = verification::reference_plane_pair(
                               fit.proposed[m.source], fit.proposed[m.target], m.points.left, false),
                           p = verification::reference_plane_pair(
                               fit.proposed[m.target], fit.proposed[m.source], m.points.right, false);
                require(p && q, "Independent fitted plane projection disappeared");
                independent += m.weight * (loss(*q, m.points.right) + loss(*p, m.points.left));
            }
            require(std::abs(independent - fit.final_cost) <= 1e-8L * (1 + independent),
                    "Projective fitting cost differs from independent reprojection");
        }
        std::ofstream model(output / "model.json"), parameters(output / "models.csv"),
            trace(output / "steps.csv");
        model << std::boolalpha << std::setprecision(17) << "{\"status\":\"" << fit.status
              << "\",\"converged\":" << fit.converged
              << ",\"source_domain_limited\":" << fit.source_domain_limited
              << ",\"numerically_stalled\":" << fit.numerically_stalled
              << ",\"initial_cost\":" << fit.initial_cost << ",\"final_cost\":" << fit.final_cost
              << ",\"independent_cost_difference\":" << double(std::abs(independent - fit.final_cost))
              << ",\"rank\":" << fit.numerical_rank << ",\"parameters\":" << fit.parameters
              << ",\"observations\":" << matches.size()
              << ",\"refine_division\":" << config.refine_division_lenses
              << ",\"source_domain_rejections\":" << fit.source_domain_rejections
              << ",\"panorama_adopted\":false,\"rgb_thresholds_changed\":false}\n";
        finish(model);
        parameters << std::setprecision(17)
                   << "frame,width,height,beta,h0,h1,h2,h3,h4,h5,h6,h7,h8,injective,numerator_lower,"
                      "numerator_upper,status\n";
        for (std::size_t f = 0; f < fit.proposed.size(); ++f) {
            const auto &s = fit.proposed[f];
            parameters << f << ',' << s.width() << ',' << s.height() << ',' << s.division_coefficient();
            for (auto v : s.homography())
                parameters << ',' << v;
            const auto &c = s.certificate();
            parameters << ',' << c.injective << ',' << c.numerator_lower << ',' << c.numerator_upper << ','
                       << c.status << '\n';
        }
        finish(parameters);
        trace << std::setprecision(17) << "iteration,trial,cost,increment,damping,accepted,status\n";
        for (const auto &s : fit.steps)
            trace << s.iteration << ',' << s.trial << ',' << s.cost << ',' << s.increment << ',' << s.damping
                  << ',' << s.accepted << ',' << s.status << '\n';
        finish(trace);
        if (std::all_of(fit.proposed.begin(), fit.proposed.end(),
                        [](const auto &s) { return s.certificate().injective; }) &&
            fit.final_cost >= 0) {
            std::vector<Homography> selected;
            for (const auto &s : fit.proposed)
                selected.push_back(s.homography());
            std::vector<NativeGeometryPair> pairs;
            for (const auto &r : edges)
                pairs.push_back({index(r[1]), index(r[2]), bool(index(r[3]))});
            const auto audit = audit_native_image_geometry(
                images, selected, pairs, rotation_camera_native_config(),
                [&](auto done, auto total) {
                    std::cout << "Projective native " << done << '/' << total << std::endl;
                },
                {}, {}, sampling, {}, fit.proposed);
            write_native_image_geometry(output / "native-audit", images, selected, audit, audit.configuration,
                                        false);
            std::cout << "Native RGB supported " << audit.image_alignment_supported
                      << " / no panorama adoption" << std::endl;
        }
        for (std::size_t f = 0; f < images.size(); ++f)
            fs::create_symlink(fs::canonical(input / ("F" + std::to_string(f) + ".png")),
                               output / ("F" + std::to_string(f) + ".png"));
        fs::copy_file(init / "fitting-matches.csv", output / "fitting-matches.csv");
        fs::copy_file(input / "edges.csv", output / "edges.csv");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
