#include "panorama/local_projective_model.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace panorama;
using M = std::array<long double, 9>;
using P = std::array<long double, 2>;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
M inverse(M h) {
    return {h[4] * h[8] - h[5] * h[7], h[2] * h[7] - h[1] * h[8], h[1] * h[5] - h[2] * h[4],
            h[5] * h[6] - h[3] * h[8], h[0] * h[8] - h[2] * h[6], h[2] * h[3] - h[0] * h[5],
            h[3] * h[7] - h[4] * h[6], h[1] * h[6] - h[0] * h[7], h[0] * h[4] - h[1] * h[3]};
}
P mapped(M h, P p) {
    const auto z = h[6] * p[0] + h[7] * p[1] + h[8];
    return {(h[0] * p[0] + h[1] * p[1] + h[2]) / z, (h[3] * p[0] + h[4] * p[1] + h[5]) / z};
}
int main() {
    try {
        std::vector<CoupledDeformationFrame> frames(3);
        for (auto &f : frames) {
            f.width = 800;
            f.height = 640;
        }
        const std::array<M, 3> truth{{{1, 0, 0, 0, 1, 0, 0, 0, 1},
                                      {1.02L, .01L, 7, -.01L, .99L, -3, .00003L, -.00002L, 1},
                                      {.98L, -.02L, -4, .02L, 1.01L, 5, -.00002L, .00001L, 1}}};
        std::vector<CoupledDeformationObservation> observations;
        for (unsigned y = 0; y < 8; ++y)
            for (unsigned x = 0; x < 10; ++x) {
                const P world{100.L + 55 * x, 100.L + 45 * y};
                std::array<P, 3> p{};
                for (unsigned f = 0; f < 3; ++f)
                    p[f] = mapped(inverse(truth[f]), world);
                for (unsigned s = 0; s < 3; ++s)
                    for (unsigned t = s + 1; t < 3; ++t)
                        observations.push_back(
                            {s, t, {double(p[s][0]), double(p[s][1])}, {double(p[t][0]), double(p[t][1])}});
            }
        const LocalProjectiveModel exact(frames, observations, 0);
        long double maximum = 0;
        for (P world : {P{237.5L, 212.5L}, P{457.5L, 347.5L}})
            for (unsigned s = 0; s < 3; ++s)
                for (unsigned t = 0; t < 3; ++t)
                    if (s != t) {
                        const auto p = mapped(inverse(truth[s]), world), q = mapped(inverse(truth[t]), world);
                        const auto result = exact.map_pair(s, t, {double(p[0]), double(p[1])});
                        require(result.available, "Exact multi-view local model did not converge");
                        maximum = std::max(
                            maximum, std::hypot(result.target_point.x - q[0], result.target_point.y - q[1]));
                        require(result.local.poses[0] == identity_homography,
                                "Local model changed the reference camera gauge");
                        const auto seeded =
                            exact.map_pair(s, t, {double(p[0]), double(p[1])}, 16, 1e-4,
                                           Point2d{double(world[0]) + 20, double(world[1]) - 15});
                        require(seeded.available && std::hypot(seeded.target_point.x - q[0],
                                                               seeded.target_point.y - q[1]) < .01,
                                "A numerical warm start changed independently known projective geometry");
                    }
        require(maximum < .01, "Unseen projective queries failed independent native-coordinate ground truth");
        observations.clear();
        const auto raw = [](unsigned f, unsigned region, P world) {
            const P shift = f == 0   ? P{0, 0}
                            : f == 1 ? (region ? P{-8, -1} : P{8, 1})
                                     : (region ? P{3, -5} : P{-3, 5});
            return P{world[0] - shift[0], world[1] - shift[1]};
        };
        for (unsigned region = 0; region < 2; ++region)
            for (unsigned y = 0; y < 6; ++y)
                for (unsigned x = 0; x < 8; ++x) {
                    const P world{140.L + 400 * region + 10 * x, 200.L + 10 * y};
                    for (unsigned s = 0; s < 3; ++s)
                        for (unsigned t = s + 1; t < 3; ++t) {
                            const auto p = raw(s, region, world), q = raw(t, region, world);
                            observations.push_back(
                                {s, t, {double(p[0]), double(p[1])}, {double(q[0]), double(q[1])}});
                        }
                }
        const LocalProjectiveModel local(frames, observations, 0);
        long double local_error = 0, cycle_error = 0;
        for (unsigned region = 0; region < 2; ++region) {
            const P world{175.L + 400 * region, 225};
            for (unsigned s = 0; s < 3; ++s)
                for (unsigned t = 0; t < 3; ++t)
                    if (s != t) {
                        const auto p = raw(s, region, world), q = raw(t, region, world);
                        const auto result = local.map_pair(s, t, {double(p[0]), double(p[1])});
                        require(result.available,
                                "Locally varying multi-view query exhausted its numerical budget");
                        local_error = std::max(local_error, std::hypot(result.target_point.x - q[0],
                                                                       result.target_point.y - q[1]));
                        const auto back = local.map_pair(t, s, result.target_point);
                        require(back.available, "Reverse self-consistent local query did not converge");
                        cycle_error = std::max(
                            cycle_error, std::hypot(back.target_point.x - p[0], back.target_point.y - p[1]));
                    }
        }
        std::cout << "Local projective model independent unseen errors: global " << double(maximum)
                  << " local " << double(local_error) << " cycle " << double(cycle_error) << " native px\n";
        require(local_error < .5 && cycle_error < .01,
                "Local query geometry/cycle is inconsistent with independent two-plane truth");
        auto disconnected = observations;
        std::erase_if(disconnected, [](const auto &o) { return o.source == 2 || o.target == 2; });
        bool refused = false;
        try {
            (void)LocalProjectiveModel(frames, disconnected, 0);
        } catch (const std::invalid_argument &) {
            refused = true;
        }
        require(refused, "An unobserved camera escaped local projective support checks");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
