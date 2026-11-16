#include "json_root_flag.hpp"
#include "native_probe_io.hpp"
#include "pair_support.hpp"
#include "panorama/coupled_deformation.hpp"
#include "sha256.hpp"
#include <iomanip>
#include <iostream>
#include <map>
#include <queue>

int main(int argc, char **argv) {
    using namespace panorama;
    using namespace verification::native_io;
    try {
        require(argc == 3, "Usage: panorama_fit_native_feature_bundle IMAGE_FEATURE_RUN NEW_OUTPUT");
        const auto input = fs::canonical(argv[1]), root = fs::weakly_canonical(argv[2]);
        require(!fs::exists(root), "Native feature bundle output must be new");
        std::ifstream mf(input / "native-features.json");
        const std::string text((std::istreambuf_iterator<char>(mf)), {});
        require(verification::json_root_flag(text, "image_only_native_features"),
                "Native bundle requires an image-only observation collection");
        const auto inputs = csv(input / "training-inputs.csv", 3),
                   stored = csv(input / "training-initial-poses.csv", 10),
                   rows = csv(input / "native-anchor-training.csv", 8);
        require(inputs.size() >= 2 && inputs.size() <= 15 && inputs.size() == stored.size() &&
                    rows.size() >= 8 && rows.size() <= 4096,
                "Native bundle input slots/observation budget differ");
        std::vector<CoupledDeformationFrame> frames;
        std::optional<std::size_t> reference;
        for (std::size_t f = 0; f < inputs.size(); ++f) {
            require(index(inputs[f][0]) == f && index(stored[f][0]) == f &&
                        verification::file_sha256(inputs[f][1]) == inputs[f][2],
                    "Native bundle original binding changed");
            const fs::path path(inputs[f][1]);
            const auto image = path.extension() == ".ppm" ? verification::read_ppm(path) : read_rgb8(path);
            Homography h{};
            for (unsigned k = 0; k < 9; ++k)
                h[k] = number(stored[f][k + 1]);
            frames.push_back({image.width, image.height, h, {}});
            bool identity = h[8] != 0;
            for (unsigned k = 0; k < 9 && identity; ++k)
                identity = std::abs(h[k] / h[8] - identity_homography[k]) < 1e-12;
            if (identity && !reference)
                reference = f;
        }
        if (!reference)
            reference = 0;
        std::vector<CoupledDeformationObservation> observations;
        std::map<std::pair<std::size_t, std::size_t>, std::vector<PointPair>> pairs;
        for (const auto &r : rows) {
            const auto s = index(r[2]), t = index(r[3]);
            require(s < frames.size() && t < frames.size() && s != t, "Invalid native feature bundle node");
            const Point2d p{number(r[4]), number(r[5])}, q{number(r[6]), number(r[7])};
            observations.push_back({s, t, p, q});
            pairs[std::minmax(s, t)].push_back(s < t ? PointPair{p, q} : PointPair{q, p});
        }
        std::vector<std::vector<std::size_t>> graph(frames.size());
        for (const auto &[pair, points] : pairs)
            if (points.size() >= GeometryConfig{}.minimum_inliers && fit_homography(points)) {
                graph[pair.first].push_back(pair.second);
                graph[pair.second].push_back(pair.first);
            }
        std::vector<bool> seen(frames.size());
        std::vector<std::size_t> queue{*reference};
        seen[*reference] = true;
        for (std::size_t i = 0; i < queue.size(); ++i)
            for (auto f : graph[queue[i]])
                if (!seen[f]) {
                    seen[f] = true;
                    queue.push_back(f);
                }
        require(queue.size() == frames.size(),
                "Native feature bundle lacks a connected nondegenerate camera-support graph");
        CoupledDeformationConfig config;
        config.refine_global_poses = true;
        config.refine_local_fields = true;
        const auto result = refine_coupled_deformations(frames, observations, *reference, config);
        require(result.proposed.size() == frames.size() && result.proposed_poses.size() == frames.size(),
                "Native bundle has no complete numerical proposal");
        fs::create_directories(root);
        fs::copy_file(input/"training-inputs.csv",root/"training-inputs.csv");
        fs::copy_file(input/"training-initial-poses.csv",root/"training-initial-poses.csv");
        std::ofstream poses(root / "candidate-poses.csv"), meta(root / "deformation-frames.csv"),
            coefs(root / "deformation-coefficients.csv"), residuals(root / "fitting-residuals.csv"),
            steps(root / "fitting-steps.csv");
        poses << std::setprecision(17) << "frame,h0,h1,h2,h3,h4,h5,h6,h7,h8\n";
        meta << std::setprecision(17) << "frame,controls,radius,lipschitz_bound,bound_x,bound_y\n";
        coefs << std::setprecision(17) << "frame,control,u,v,du,dv\n";
        for (std::size_t f = 0; f < frames.size(); ++f) {
            poses << f;
            for (auto h : result.proposed_poses[f])
                poses << ',' << h;
            poses << '\n';
            const auto &d = result.proposed[f];
            if (!d) {
                meta << f << ",0,0,0,0,0\n";
                continue;
            }
            meta << f << ',' << d->centres.size() << ',' << d->radius << ',' << d->lipschitz_bound << ','
                 << d->displacement_bound.x << ',' << d->displacement_bound.y << '\n';
            for (std::size_t i = 0; i < d->centres.size(); ++i)
                coefs << f << ',' << i << ',' << d->centres[i].x << ',' << d->centres[i].y << ','
                      << d->coefficients[i].x << ',' << d->coefficients[i].y << '\n';
        }
        residuals << std::setprecision(17) << "observation,source,target,native_symmetric_rms_px\n";
        for (std::size_t i = 0; i < result.fitting_residuals.size(); ++i)
            residuals << i << ',' << observations[i].source << ',' << observations[i].target << ','
                      << result.fitting_residuals[i] *
                             std::sqrt(double(frames[*reference].width) * frames[*reference].height)
                      << '\n';
        steps << std::setprecision(17)
              << "iteration,amount,squared_error,objective,maximum_gradient_bound,sweep,frozen_fields,frozen_"
                 "poses\n";
        for (std::size_t i = 0; i < result.steps.size(); ++i) {
            const auto &s = result.steps[i];
            steps << i << ',' << s.amount << ',' << s.squared_error << ',' << s.objective << ','
                  << s.maximum_lipschitz_bound << ',' << s.sweep << ',' << s.frozen_frames << ','
                  << s.frozen_pose_frames << '\n';
        }
        finish(poses);
        finish(meta);
        finish(coefs);
        finish(residuals);
        finish(steps);
        std::ofstream json(root / "native-feature-bundle.json");
        json << std::setprecision(17)
             << "{\"image_only_feature_bundle\":true,\"numerical_proposal_available\":true,\"optimizer_"
                "moved\":"
             << (result.available ? "true" : "false") << ",\"status\":\"" << result.status
             << "\",\"optimization_status\":\"" << result.optimization_status
             << "\",\"observations\":" << observations.size() << ",\"frames\":" << frames.size()
             << ",\"reference\":" << *reference << ",\"unknowns\":" << result.unknowns
             << ",\"iterations\":" << result.iterations
             << ",\"initial_squared_error\":" << result.initial_squared_error
             << ",\"final_squared_error\":" << result.final_squared_error
             << ",\"regularization\":" << config.regularization
             << ",\"kernel_radius\":" << config.new_field_radius
            << ",\"observation_sha256\":\""<<verification::file_sha256(input/"native-anchor-training.csv")<<"\""
            << ",\"native_pose_coordinates\":true"
            << ",\"evaluation_coordinates_consumed\":false,\"reference_geometry_loaded\":false,\"quality_"
                "thresholds_changed\":false"
                ",\"native_image_accuracy_certified\":false,\"final_panorama_written\":false,\"adopted\":"
                "false}\n";
        finish(json);
        std::cout << "Image-only native bundle: " << observations.size() << " observations, "
                  << result.unknowns << " unknowns, " << result.iterations << " steps; data error "
                  << result.initial_squared_error << " -> " << result.final_squared_error << std::endl;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
