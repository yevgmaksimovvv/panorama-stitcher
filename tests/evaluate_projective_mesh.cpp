#include "mesh_fixture.hpp"
#include "pair_support.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <map>
using namespace panorama;
using namespace verification::native_io;
double percentile(std::vector<double> p, double fraction) {
    if (p.empty() || std::any_of(p.begin(), p.end(), [](double x) { return x < 0; }))
        return -1;
    std::sort(p.begin(), p.end());
    return p[std::size_t(std::ceil(fraction * (p.size() - 1)))];
}
struct Region {
    std::vector<double> errors;
    std::size_t unknown = 0;
    double cycle = 0;
};
int main(int argc, char **argv) {
    try {
        require(argc == 4, "Usage: panorama_evaluate_projective_mesh MESH_RUN EVALUATION_RUN NEW_OUTPUT");
        const auto input = fs::canonical(argv[1]), evaluation = fs::canonical(argv[2]),
                   root = fs::weakly_canonical(argv[3]);
        require(!fs::exists(root), "Mesh review output must be new");
        const auto meshes = verification::source_mesh_fixture(input);
        const auto inputs = csv(input / "training-inputs.csv", 3);
        require(inputs == csv(evaluation / "training-inputs.csv", 3),
                "Mesh evaluation source binding differs");
        std::vector<RgbImage> images;
        for (const auto &i : inputs) {
            require(verification::file_sha256(i[1]) == i[2], "Mesh review original changed");
            const fs::path p(i[1]);
            images.push_back(p.extension() == ".ppm" ? verification::read_ppm(p) : read_rgb8(p));
        }
        // All fields/certificates are constructed before evaluation targets.
        const auto queries = csv(evaluation / "pooled-observations.csv", 13);
        std::map<std::size_t, Region> regions;
        fs::create_directories(root);
        std::ofstream out(root / "queries.csv");
        out << std::setprecision(17)
            << "region,query,source,target,forward_error,backward_error,symmetric_error,cycle_error,status\n";
        std::size_t count = 0;
        for (const auto &r : queries)
            if (index(r[10]) && !index(r[11])) {
                const auto region = index(r[0]), s = index(r[1]), t = index(r[2]);
                require(s < meshes.size() && t < meshes.size(), "Mesh evaluation source index invalid");
                const Point2d p{number(r[4]), number(r[5])}, q{number(r[6]), number(r[7])};
                const auto a = meshes[s].original_to_reference(p), b = meshes[t].original_to_reference(q);
                const auto forward = a ? meshes[t].reference_to_original(*a) : std::nullopt,
                           backward = b ? meshes[s].reference_to_original(*b) : std::nullopt;
                const auto back_reference =
                    forward ? meshes[t].original_to_reference(*forward) : std::nullopt;
                const auto cycle =
                    back_reference ? meshes[s].reference_to_original(*back_reference) : std::nullopt;
                double ef = -1, eb = -1, error = -1, ec = -1;
                if (forward && backward && cycle) {
                    ef = std::hypot(forward->x - q.x, forward->y - q.y);
                    eb = std::hypot(backward->x - p.x, backward->y - p.y);
                    error = std::max(ef, eb);
                    ec = std::hypot(cycle->x - p.x, cycle->y - p.y);
                }
                auto &stats = regions[region];
                stats.errors.push_back(error);
                stats.unknown += error < 0;
                stats.cycle = std::max(stats.cycle, ec);
                out << region << ',' << r[3] << ',' << s << ',' << t << ',' << ef << ',' << eb << ',' << error
                    << ',' << ec << ',' << (error < 0 ? "mesh_query_unavailable" : "measured") << '\n';
                ++count;
            }
        finish(out);
        std::ofstream groups(root / "regions.csv");
        groups << std::setprecision(17) << "region,points,unknown,median,p95,max_cycle,correspondence_gate\n";
        std::size_t passed = 0;
        for (const auto &[region, s] : regions) {
            const auto m = percentile(s.errors, .5), p = percentile(s.errors, .95);
            const bool ok = !s.unknown && m >= 0 && m <= 1 && p <= 2 && s.cycle <= .5;
            passed += ok;
            groups << region << ',' << s.errors.size() << ',' << s.unknown << ',' << m << ',' << p << ','
                   << s.cycle << ',' << ok << '\n';
            std::cout << "Shared mesh region " << region << " median " << m << " p95 " << p << " unknown "
                      << s.unknown << " gate " << ok << '\n';
        }
        finish(groups);
        std::ofstream meta(root / "verification.json");
        meta << "{\"actual_shared_mesh_evaluated\":true,\"evaluation_queries\":" << count
             << ",\"passed_regions\":" << passed << ",\"regions\":" << regions.size()
             << ",\"thresholds_changed\":false,\"final_panorama\":false}\n";
        finish(meta);
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
