#include "native_probe_io.hpp"
#include "pair_support.hpp"
#include "panorama/local_projective_model.hpp"
#include "panorama/native_image_geometry.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <map>
using namespace panorama;
using namespace verification::native_io;
struct Stats {
    std::vector<double> errors;
    std::size_t unknown = 0;
    double max_cycle = 0;
};
double percentile(std::vector<double> x, double p) {
    if (x.empty() || std::any_of(x.begin(), x.end(), [](double v) { return v < 0; }))
        return -1;
    std::sort(x.begin(), x.end());
    return x[std::size_t(std::ceil(p * (x.size() - 1)))];
}
int main(int argc, char **argv) {
    try {
        require(
            argc == 4,
            "Usage: panorama_evaluate_local_projective_model IMAGE_FEATURE_RUN EVALUATION_RUN NEW_OUTPUT");
        const auto input = fs::canonical(argv[1]), evaluation = fs::canonical(argv[2]),
                   root = fs::weakly_canonical(argv[3]);
        require(!fs::exists(root), "Local query evaluation output must be new");
        const auto inputs = csv(input / "training-inputs.csv", 3),
                   stored = csv(input / "training-initial-poses.csv", 10),
                   points = csv(input / "native-anchor-training.csv", 8);
        require(inputs == csv(evaluation / "training-inputs.csv", 3), "Evaluation original binding differs");
        std::vector<CoupledDeformationFrame> frames;
        std::optional<std::size_t> reference;
        for (std::size_t f = 0; f < inputs.size(); ++f) {
            require(verification::file_sha256(inputs[f][1]) == inputs[f][2], "Local query original changed");
            const fs::path p(inputs[f][1]);
            const auto image = p.extension() == ".ppm" ? verification::read_ppm(p) : read_rgb8(p);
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
        for (const auto &r : points)
            observations.push_back(
                {index(r[2]), index(r[3]), {number(r[4]), number(r[5])}, {number(r[6]), number(r[7])}});
        const LocalProjectiveModel model(frames, observations,
                                         *reference); // No query labels have been read yet.
        const auto queries = csv(evaluation / "pooled-observations.csv", 13);
        fs::create_directories(root);
        std::ofstream out(root / "queries.csv");
        out << std::setprecision(17)
            << "region,query,source,target,forward_error,backward_error,symmetric_error,cycle_error,forward_"
               "iterations,backward_iterations,status\n";
        std::map<std::size_t, Stats> groups;
        std::size_t count = 0;
        double global_cycle = 0;
        for (const auto &r : queries)
            if (index(r[10]) && !index(r[11])) {
                const auto region = index(r[0]), source = index(r[1]), target = index(r[2]);
                const Point2d p{number(r[4]), number(r[5])}, q{number(r[6]), number(r[7])};
                const auto a = model.map_pair(source, target, p), b = model.map_pair(target, source, q);
                double ef = -1, eb = -1, error = -1, cycle = -1;
                std::string_view status = "query_iteration_not_converged";
                if (a.available && b.available) {
                    const auto back = model.map_pair(target, source, a.target_point);
                    if (back.available) {
                        ef = std::hypot(a.target_point.x - q.x, a.target_point.y - q.y);
                        eb = std::hypot(b.target_point.x - p.x, b.target_point.y - p.y);
                        error = std::max(ef, eb);
                        cycle = std::hypot(back.target_point.x - p.x, back.target_point.y - p.y);
                        global_cycle = std::max(global_cycle, cycle);
                        status = "numerical_local_field_proposal";
                    }
                }
                auto &stats = groups[region];
                stats.errors.push_back(error);
                stats.unknown += error < 0;
                stats.max_cycle = std::max(stats.max_cycle, cycle);
                out << region << ',' << r[3] << ',' << source << ',' << target << ',' << ef << ',' << eb
                    << ',' << error << ',' << cycle << ',' << a.iterations << ',' << b.iterations << ','
                    << status << '\n';
                ++count;
                if (count % 10 == 0)
                    std::cout << "Self-consistent local query " << count << std::endl;
            }
        finish(out);
        std::ofstream summary(root / "regions.csv");
        summary << std::setprecision(17)
                << "region,points,unknown,median,p95,max_cycle,correspondence_gate\n";
        std::size_t passed = 0;
        for (const auto &[region, s] : groups) {
            const auto median = percentile(s.errors, .5), p95 = percentile(s.errors, .95);
            const bool ok = !s.unknown && median >= 0 && median <= 1 && p95 <= 2 &&
                            s.max_cycle <= NativeImageGeometryConfig{}.maximum_roundtrip;
            passed += ok;
            summary << region << ',' << s.errors.size() << ',' << s.unknown << ',' << median << ',' << p95
                    << ',' << s.max_cycle << ',' << ok << '\n';
            std::cout << "Region " << region << " median " << median << " p95 " << p95 << " unknown "
                      << s.unknown << " cycle " << s.max_cycle << " gate " << ok << std::endl;
        }
        finish(summary);
        std::ofstream meta(root / "verification.json");
        meta << std::setprecision(17)
             << "{\"image_only_registration_model\":true,\"input_observations\":" << observations.size()
             << ",\"evaluation_points\":" << count << ",\"regions_passed\":" << passed
             << ",\"regions\":" << groups.size() << ",\"maximum_sampled_cycle_error\":" << global_cycle
             << ",\"evaluation_labels_consumed_by_model\":false,\"quality_thresholds_changed\":false,"
                "\"global_no_fold_certificate\":false,\"independent_scene_accuracy_claimed\":false,"
                "\"adopted\":false}\n";
        finish(meta);
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
