#include "native_probe_io.hpp"
#include "pair_support.hpp"
#include "panorama/robust_homography.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>
namespace {
using namespace panorama;
using namespace verification::native_io;
double p95(std::vector<double> values) {
    if (values.empty()) return -1;
    std::sort(values.begin(), values.end());
    return values[(values.size() - 1) * 95 / 100];
}
}
int main(int argc, char **argv) {
    try {
        require(argc == 4 || argc == 5,
                "Usage: panorama_probe_robust_homography CASE_DIR STAGE NEW_OUTPUT [EVALUATION_ONLY_H]");
        const auto input = fs::canonical(argv[1]), output = fs::weakly_canonical(argv[3]);
        const auto stage = index(argv[2]);
        require(!fs::exists(output), "Robust probe output already exists");
        const auto model = csv(input / ("stage-" + std::to_string(stage) + "-model.csv"), 9),
                   rows = csv(input / ("stage-" + std::to_string(stage) + ".csv"), 11);
        require(model.size() == 1, "Robust probe expected one initial model");
        Homography h;
        for (std::size_t k = 0; k < 9; ++k) h[k] = number(model[0][k]);
        const auto a = read_rgb8(input / "left.png"), b = read_rgb8(input / "right.png");
        std::vector<PointPair> all, frozen;
        for (const auto &r : rows) {
            all.push_back({{number(r[3]), number(r[4])}, {number(r[5]), number(r[6])}});
            if (index(r[9])) frozen.push_back(all.back());
        }
        const auto fit = refine_homography_robust(frozen, h);
        const auto before = assess_pair_geometry_candidate(all, h, a.width, a.height, b.width, b.height),
                   after = assess_pair_geometry_candidate(all, fit.proposed, a.width, a.height, b.width, b.height);
        fs::create_directories(output);
        std::ofstream table(output / "all-points.csv"), matrix(output / "proposal.csv"), json(output / "result.json");
        table << std::setprecision(17) << "point,ax,ay,bx,by,original_inlier,before_error,after_error,after_inlier\n";
        matrix << "h0,h1,h2,h3,h4,h5,h6,h7,h8\n" << std::setprecision(17);
        for (std::size_t k = 0; k < 9; ++k) matrix << (k ? "," : "") << fit.proposed[k];
        matrix << '\n';
        for (std::size_t i = 0; i < all.size(); ++i) {
            const auto &p = all[i];
            table << i << ',' << p.left.x << ',' << p.left.y << ',' << p.right.x << ',' << p.right.y << ','
                  << rows[i][9] << ',' << before.errors[i] << ',' << after.errors[i] << ','
                  << unsigned(after.inliers[i]) << '\n';
        }
        double frozen_reference_p95 = -1, new_support_reference_p95 = -1;
        double model_before_p95 = -1, model_after_p95 = -1;
        if (argc == 5) {
            // Loaded AFTER estimation only; original support is evaluated as
            // well as the new classification, so relabelling cannot hide it.
            const auto truth = verification::read_reference_homography(argv[4]),
                       inverse = verification::inverse_reference_homography(truth),
                       old_inverse = verification::inverse_reference_homography(h),
                       new_inverse = verification::inverse_reference_homography(fit.proposed);
            std::vector<double> fixed, changed, old_grid, new_grid;
            for (std::size_t i = 0; i < all.size(); ++i) {
                const auto &p = all[i];
                const auto e = verification::reference_transfer_error(truth, inverse, p.left.x, p.left.y,
                                                                       p.right.x, p.right.y);
                if (index(rows[i][9])) fixed.push_back(e);
                if (after.inliers[i]) changed.push_back(e);
            }
            for (std::size_t y = 1; y <= 18; ++y)
                for (std::size_t x = 1; x <= 24; ++x) {
                    const auto px = double(x) * (a.width - 1) / 25, py = double(y) * (a.height - 1) / 19;
                    const auto z = truth[6] * px + truth[7] * py + truth[8];
                    const auto qx = (truth[0] * px + truth[1] * py + truth[2]) / z,
                               qy = (truth[3] * px + truth[4] * py + truth[5]) / z;
                    if (qx < 0 || qy < 0 || qx > b.width - 1 || qy > b.height - 1) continue;
                    old_grid.push_back(verification::reference_transfer_error(h, old_inverse, px, py, qx, qy));
                    new_grid.push_back(verification::reference_transfer_error(fit.proposed, new_inverse, px, py, qx, qy));
                }
            frozen_reference_p95 = p95(fixed); new_support_reference_p95 = p95(changed);
            model_before_p95 = p95(old_grid); model_after_p95 = p95(new_grid);
        }
        json << std::setprecision(17) << "{\"own_cpp_robust_fit\":true,\"all_original_rows_retained\":true,"
             << "\"acceptance_threshold_unchanged\":2.5,\"raw_rows\":" << all.size()
             << ",\"frozen_fitting_rows\":" << frozen.size() << ",\"scale\":" << fit.noise_scale
             << ",\"cost_before\":" << fit.cost_before << ",\"cost_after\":" << fit.cost_after
             << ",\"before_inliers\":" << before.inlier_count << ",\"after_inliers\":" << after.inlier_count
             << ",\"proposal_geometry_gates_passed\":" << (after.accepted ? "true" : "false")
             << ",\"reference_loaded_after_estimation_only\":" << (argc == 5 ? "true" : "false")
             << ",\"unchanged_old_correspondences_reference_p95\":" << frozen_reference_p95
             << ",\"new_primary_support_reference_p95\":" << new_support_reference_p95
             << ",\"fixed_grid_model_reference_before_p95\":" << model_before_p95
             << ",\"fixed_grid_model_reference_after_p95\":" << model_after_p95
             << ",\"admission_granted\":false,\"final_panorama_written\":false}\n";
        finish(table); finish(matrix); finish(json);
        std::cout << "fixed model reference p95 " << model_before_p95 << " -> " << model_after_p95
                  << " / frozen point reference p95 remains " << frozen_reference_p95
                  << " / new support " << new_support_reference_p95 << " / native gates " << after.accepted << '\n';
    } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
