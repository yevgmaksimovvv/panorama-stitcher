#include "native_probe_io.hpp"
#include "reference_projective_lens.hpp"
#include <iomanip>
#include <iostream>
using namespace panorama;
using namespace verification::native_io;
int main(int argc, char **argv) {
    try {
        require(argc == 3, "Supply exact planar native audit and new geometric prediction proof");
        const auto input = fs::canonical(argv[1]), output = fs::weakly_canonical(argv[2]);
        require(!fs::exists(output), "Planar native proof output must be new");
        const auto rows = csv(input / "source-projective-lenses.csv", 19);
        std::vector<ProjectiveLensSource> sources;
        for (const auto &r : rows) {
            require(index(r[0]) == sources.size(), "Planar native source order changed");
            Homography h{};
            for (unsigned k = 0; k < 9; ++k)
                h[k] = number(r[k + 6]);
            sources.emplace_back(SeriesFrame{index(r[2]), index(r[3])}, h, number(r[4]));
            require(sources.back().certificate().injective && sources.back().radius_squared() == number(r[5]),
                    "Whole-source model or lens normalization changed");
        }
        std::ifstream ledger(input / "observations.csv");
        std::string line;
        require(bool(std::getline(ledger, line)) && row(line).size() == 26,
                "Planar native observation schema changed");
        std::size_t planned = 0, eligible = 0, matched = 0;
        double maximum_prediction = 0, maximum_drift = 0;
        while (std::getline(ledger, line)) {
            const auto r = row(line);
            require(r.size() == 26, "Malformed planar native observation");
            ++planned;
            if (!index(r[23]))
                continue;
            ++eligible;
            const auto from = index(r[3]), to = index(r[4]);
            require(from < sources.size() && to < sources.size(), "Planar native frame index changed");
            const Point2d p{number(r[5]), number(r[6])};
            const auto q = verification::reference_plane_pair(sources[from], sources[to], p, false);
            require(bool(q), "Independent planar prediction became unobservable");
            maximum_prediction =
                std::max(maximum_prediction, std::hypot(q->x - number(r[7]), q->y - number(r[8])));
            if (index(r[24])) {
                ++matched;
                const Point2d target{number(r[9]), number(r[10])};
                const auto back =
                    verification::reference_plane_pair(sources[to], sources[from], target, false);
                require(bool(back), "Independent matched planar return disappeared");
                const Point2d returned{number(r[11]), number(r[12])};
                const auto forward_correction = std::hypot(q->x - target.x, q->y - target.y),
                           backward_correction = std::hypot(back->x - returned.x, back->y - returned.y);
                const auto drift = std::max(forward_correction, backward_correction);
                maximum_drift = std::max({maximum_drift, std::abs(drift - number(r[22])),
                                          std::abs(forward_correction - number(r[20])),
                                          std::abs(backward_correction - number(r[21]))});
                require(std::abs(std::hypot(returned.x - p.x, returned.y - p.y) - number(r[19])) < 1e-7,
                        "Saved native round-trip drift changed");
            }
        }
        std::cout << "Independent planar check: rows " << planned << " eligible " << eligible << " matched "
                  << matched << " max prediction " << maximum_prediction << " max drift " << maximum_drift
                  << std::endl;
        require(!ledger.bad() && eligible && matched && maximum_prediction < 1e-7 && maximum_drift < 1e-7,
                "Saved planar native geometry disagrees with independent projection and radial bisection");
        fs::create_directories(output);
        std::ofstream proof(output / "verification.json");
        proof << std::setprecision(17) << "{\"all_planned_rows_read\":" << planned
              << ",\"all_eligible_predictions_checked\":" << eligible
              << ",\"all_matched_symmetric_drifts_checked\":" << matched
              << ",\"maximum_prediction_difference_px\":" << maximum_prediction
              << ",\"maximum_symmetric_drift_difference_px\":" << maximum_drift
              << ",\"scope\":\"independent geometric predictions, forward/backward search corrections and "
                 "round trip; patch distances are not independently recomputed "
                 "here\",\"publication_permitted\":false}\n";
        finish(proof);
        std::cout << "All planar native predictions " << eligible << " / max " << maximum_prediction
                  << " / drift " << maximum_drift << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
