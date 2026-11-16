#include "native_probe_io.hpp"
#include "pair_support.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <set>
#include <tuple>

// Original-pixel frozen-target oracle. No production guard, projection,
// fitting or matching call, and no published reference matrix is loaded.
namespace {
using namespace verification::native_io;
using Matrix = verification::ReferenceHomography;
struct Point {
    long double x, y;
};
Matrix inverse(const Matrix &h) { return verification::inverse_reference_homography(h); }
Matrix product(const Matrix &a, const Matrix &b) {
    Matrix c{};
    for (std::size_t y = 0; y < 3; ++y)
        for (std::size_t x = 0; x < 3; ++x) {
            long double sum = 0;
            for (std::size_t k = 0; k < 3; ++k)
                sum += static_cast<long double>(a[3 * y + k]) * b[3 * k + x];
            c[3 * y + x] = double(sum);
        }
    return c;
}
Point projected(const Matrix &h, Point p) {
    const auto z = h[6] * p.x + h[7] * p.y + h[8];
    require(std::isfinite(z) && z != 0, "Frozen oracle lost a required projection");
    Point q{(h[0] * p.x + h[1] * p.y + h[2]) / z, (h[3] * p.x + h[4] * p.y + h[5]) / z};
    require(std::isfinite(q.x) && std::isfinite(q.y), "Frozen oracle projection is nonfinite");
    return q;
}
long double distance(Point a, Point b) { return std::hypot(a.x - b.x, a.y - b.y); }
double error(const Matrix &h, Point source, Point target) {
    return double(
        std::max(distance(projected(h, source), target), distance(projected(inverse(h), target), source)));
}
double percentile(std::vector<double> values, unsigned q) {
    if (values.empty())
        return -1;
    std::sort(values.begin(), values.end());
    return values[(values.size() - 1) * q / 100];
}
Table large_csv(const fs::path &path, std::size_t columns) {
    require(fs::file_size(path) <= 64'000'000, "Frozen oracle metadata budget exceeded");
    std::ifstream input(path);
    std::string line;
    require(bool(std::getline(input, line)) && row(line).size() == columns,
            "Frozen oracle metadata header changed");
    Table result;
    while (std::getline(input, line)) {
        require(line.size() < 2048 && result.size() < 200'000, "Frozen oracle CSV row budget exceeded");
        result.push_back(row(line));
        require(result.back().size() == columns, "Frozen oracle CSV columns changed");
    }
    require(!input.bad(), "Frozen oracle CSV read failed");
    return result;
}
void verify(const fs::path &root, const fs::path &output) {
    require(!fs::exists(root/"before/source-mesh") && !fs::exists(root/"proposal/source-mesh") &&
            !fs::exists(root/"before/sampling.csv") && !fs::exists(root/"proposal/sampling.csv"),
            "This legacy frozen H/RBF verifier cannot certify source-mesh updates");
    require(!fs::exists(output), "Frozen oracle output already exists");
    const auto original = csv(root / "before/inputs.csv", 3), other = csv(root / "proposal/inputs.csv", 3),
               before = large_csv(root / "before/observations.csv", 26),
               after = large_csv(root / "proposal/observations.csv", 26),
               old_models = csv(root / "before/poses.csv", 10),
               new_models = csv(root / "proposal/poses.csv", 10), pairs = csv(root / "before/pairs.csv", 17),
               frozen = large_csv(root / "frozen-validation.csv", 11),
               stats = csv(root / "frozen-pairs.csv", 9),
               samples = large_csv(root / "fitting-samples.csv", 9),
               config = csv(root / "before/config.csv", 15);
    require(original == other && original.size() >= 2 && original.size() <= 15 &&
                original.size() == old_models.size() && original.size() == new_models.size() &&
                before.size() == after.size() && pairs.size() == stats.size() && config.size() == 1,
            "Frozen oracle source arrays changed");
    const auto columns = index(config[0][0]), rows = index(config[0][1]), grid = columns * rows;
    require(columns >= 4 && columns <= 32 && rows >= 4 && rows <= 32 &&
                before.size() == pairs.size() * 2 * grid,
            "Frozen oracle lost fixed grid observations");
    std::vector<Matrix> old_poses, new_poses;
    for (std::size_t i = 0; i < original.size(); ++i) {
        require(index(original[i][0]) == i && index(old_models[i][0]) == i && index(new_models[i][0]) == i &&
                    verification::file_sha256(original[i][1]) == original[i][2],
                "Frozen oracle original SHA/pose identity changed");
        Matrix a, b;
        for (std::size_t k = 0; k < 9; ++k) {
            a[k] = number(old_models[i][k + 1]);
            b[k] = number(new_models[i][k + 1]);
        }
        old_poses.push_back(a);
        new_poses.push_back(b);
    }
    std::size_t lost_eligible = 0, lost_matches = 0, position = 0, regressed = 0;
    double maximum_error = 0;
    bool material_gain = false;
    using Location = std::tuple<std::size_t, long long, long long>;
    const auto location = [](std::size_t frame, double x, double y) {
        return Location{frame, std::llround(x * 1e6), std::llround(y * 1e6)};
    };
    std::set<Location> validation_centres;
    for (std::size_t pair = 0; pair < pairs.size(); ++pair) {
        const auto a = index(pairs[pair][1]), b = index(pairs[pair][2]);
        require(a < b && b < original.size(), "Frozen oracle pair frames changed");
        std::vector<double> before_errors, after_errors;
        for (std::size_t offset = 0; offset < 2 * grid; ++offset) {
            const auto &o = before[pair * 2 * grid + offset], &p = after[pair * 2 * grid + offset];
            const bool reverse = offset >= grid;
            const auto source = index(o[3]), target = index(o[4]);
            require(index(o[0]) == pair && index(p[0]) == pair && index(o[1]) == reverse && o[1] == p[1] &&
                        index(o[2]) == offset % grid && o[2] == p[2] && source == (reverse ? b : a) &&
                        target == (reverse ? a : b) && o[3] == p[3] && o[4] == p[4] && o[5] == p[5] &&
                        o[6] == p[6],
                    "Frozen oracle point identity/location changed");
            validation_centres.insert(location(source, number(o[5]), number(o[6])));
            lost_eligible += index(o[23]) && !index(p[23]);
            lost_matches += index(o[24]) && !index(p[24]);
            if (!index(o[24]))
                continue;
            require(position < frozen.size(), "A frozen baseline target was dropped");
            const auto &f = frozen[position++];
            for (std::size_t k = 0; k < 5; ++k)
                require(f[k] == o[k], "Frozen oracle matched-target identity was replaced");
            require(f[5] == o[5] && f[6] == o[6] && f[7] == o[9] && f[8] == o[10],
                    "Frozen oracle detected an after-only reselected target");
            const Point centre{number(o[5]), number(o[6])}, point{number(o[9]), number(o[10])};
            const auto old = product(inverse(old_poses[target]), old_poses[source]),
                       candidate = product(inverse(new_poses[target]), new_poses[source]);
            const auto old_error = error(old, centre, point), new_error = error(candidate, centre, point);
            maximum_error = std::max(
                {maximum_error, std::abs(old_error - number(f[9])), std::abs(new_error - number(f[10]))});
            require(maximum_error < 1e-7,
                    "Frozen native coordinate errors disagree with independent matrix oracle");
            before_errors.push_back(old_error);
            after_errors.push_back(new_error);
        }
        const auto old50 = percentile(before_errors, 50), new50 = percentile(after_errors, 50),
                   old95 = percentile(before_errors, 95), new95 = percentile(after_errors, 95);
        const bool worse = !before_errors.empty() && (new50 > old50 + 1e-8 || new95 > old95 + 1e-8);
        regressed += worse;
        material_gain |= !before_errors.empty() && (new50 < old50 - 1e-6 || new95 < old95 - 1e-6);
        const auto &s = stats[pair];
        require(index(s[0]) == pair && s[1] == pairs[pair][3] && index(s[3]) == before_errors.size() &&
                    index(s[8]) == worse,
                "Frozen pair counts/regression gate changed");
        for (auto [actual, expected] : {std::pair{number(s[4]), old50},
                                        {number(s[5]), new50},
                                        {number(s[6]), old95},
                                        {number(s[7]), new95}})
            require(std::abs(actual - expected) < 1e-7,
                    "Frozen native quantile disagrees with independent oracle");
    }
    require(position == frozen.size(), "Frozen validation contains non-baseline targets");
    for (const auto &s : samples)
        if (index(s[5]))
            require(!validation_centres.contains(location(index(s[1]), number(s[3]), number(s[4]))),
                    "A fitting centre reused a native validation centre");
    const bool safe = position && !lost_eligible && !lost_matches && !regressed;
    std::ifstream result_file(root / "result.json");
    const std::string result((std::istreambuf_iterator<char>(result_file)), {});
    const auto declared = [&](const std::string &key, std::size_t value) {
        return result.find("\"" + key + "\":" + std::to_string(value) + ",") != std::string::npos;
    };
    const bool chart_checked = result.find("\"original_native_chart_preserved\":true") != std::string::npos;
    if (chart_checked) {
        const std::string key = "\"fixed_native_reference_frame\":";
        const auto start = result.find(key);
        require(start != std::string::npos, "Native chart claim has no fixed camera identity");
        const auto end = result.find(',', start + key.size());
        require(end != std::string::npos, "Native chart reference identity is truncated");
        const auto anchor = index(result.substr(start + key.size(), end - start - key.size()));
        require(anchor < old_poses.size() && old_poses[anchor] == new_poses[anchor] &&
                    result.find("\"fixed_native_reference_pose_bit_exact\":true") != std::string::npos,
                "Native update silently changed its frozen chart/reference pose");
    }
    require(declared("frozen_validation_points", position) &&
                declared("lost_eligible_validation_points", lost_eligible) &&
                declared("lost_native_matches", lost_matches) &&
                declared("regressed_frozen_pairs", regressed),
            "Frozen oracle decision counts differ from the exported result");
    if (!safe || !material_gain)
        require(result.find("\"geometry_proposal_admitted\":false") != std::string::npos,
                "Unsafe native proposal was admitted");
    std::ofstream json(output);
    json << std::setprecision(17)
         << "{\"verified\":true,\"own_cpp_independent_frozen_target_oracle\":true,\"production_guard_or_"
            "projection_called\":false,\"published_reference_matrices_loaded\":false,\"all_grid_rows_"
            "checked\":"
         << before.size() << ",\"frozen_targets_checked\":" << position
         << ",\"maximum_coordinate_error\":" << maximum_error << ",\"lost_eligible\":" << lost_eligible
         << ",\"lost_matches\":" << lost_matches << ",\"regressed_pairs\":" << regressed
         << ",\"incremental_nonregressing\":" << (safe ? "true" : "false")
         << ",\"native_chart_binding_checked\":" << (chart_checked ? "true" : "false")
         << ",\"fitting_validation_centres_distinct\":true,\"pixel_footprints_disjoint\":false,\"scene_"
            "independent\":false,\"native_geometry_certified\":false,\"final_panorama_certified\":false}\n";
    finish(json);
    std::cout << root << " / frozen targets " << position << " / max independent error " << maximum_error
              << " / safe " << safe << std::endl;
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
            const Matrix identity{1, 0, 0, 0, 1, 0, 0, 0, 1}, translated{1, 0, 8, 0, 1, -3, 0, 0, 1};
            require(error(identity, {17, 29}, {20.25L, 29}) == 3.25 &&
                        error(product(inverse(translated), translated), {17, 29}, {17, 29}) < 1e-12 &&
                        percentile({0, 1, 2, 3, 4}, 50) == 2 && percentile({0, 1, 2, 3, 4}, 95) == 3,
                    "Independent frozen-target oracle controls failed");
            std::cout << "independent frozen-target oracle controls passed\n";
            return 0;
        }
        require(argc == 3, "Usage: panorama_verify_native_refinement REFINEMENT_RUN NEW_JSON");
        verify(fs::canonical(argv[1]), fs::absolute(argv[2]));
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
