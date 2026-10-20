#include "panorama/radiometry.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
using namespace panorama::radiometry;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
std::vector<Sample> observations(double gain = .6, double bias = .04) {
    std::vector<Sample> result;
    for (std::size_t i = 0; i < 1024; ++i) {
        const double x = .02 + .95 * double((i * 127) % 1024) / 1023;
        result.push_back({x, gain * x + bias, i % 4 == 0});
    }
    return result;
}
template <class F> void rejects(F f) {
    bool rejected = false;
    try {
        f();
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "Invalid radiometric input accepted");
}
int main() {
    try {
        auto samples = observations();
        auto fit = fit_relation(samples);
        require(fit.supported && std::abs(fit.gain - .6) < 1e-12 && std::abs(fit.bias - .04) < 1e-12 &&
                    fit.validation_p95_source < 1e-12,
                "Known affine relation not recovered");
        for (auto &s : samples)
            std::swap(s.source, s.target);
        const auto inverse = fit_relation(samples);
        require(inverse.supported && std::abs(fit.gain * inverse.gain - 1) < 1e-12 &&
                    std::abs(fit.bias * inverse.gain + inverse.bias) < 1e-12,
                "Input reversal changed the canonical fit rather than inverting it");
        samples = observations(.03, .2328);
        fit = fit_relation(samples);
        require(fit.supported && std::abs(fit.gain - .03) < 1e-12 && fit.gain < .25,
                "A supported small gain was silently clamped to the old boundary");
        samples = observations(0, .25);
        require(!fit_relation(samples).supported, "Flat observation became a fitted relation");
        samples = observations(-.3, .5);
        fit = fit_relation(samples);
        require(!fit.supported && fit.candidate_available && fit.proposed_gain < 0,
                "Negative gain was accepted or erased from diagnostic evidence");
        fit = fit_relation(observations(.001, .25));
        require(!fit.supported && fit.candidate_available && fit.proposed_gain < 1. / 64,
                "An excessive inverse gain was applied or silently clamped");
        samples = observations();
        for (auto &s : samples)
            if (s.validation)
                s.target = .4;
        require(!fit_relation(samples).supported, "Training fit bypassed contradictory validation");
        samples = observations();
        for (auto &s : samples)
            if (s.validation)
                s.target += .15;
        fit = fit_relation(samples);
        require(!fit.supported && fit.validation_correlation > .999 &&
                    fit.reason == "contradictory_validation_residual",
                "Perfect held-out correlation hid the wrong held-out offset");
        samples = observations();
        for (auto &s : samples)
            s.validation = false;
        require(!fit_relation(samples).supported, "Missing validation became perfect evidence");
        samples = observations();
        samples[0].source = std::numeric_limits<double>::quiet_NaN();
        rejects([&] { (void)fit_relation(samples); });
        samples = observations();
        samples[0].target = 1.01;
        rejects([&] { (void)fit_relation(samples); });
        FitConfig config;
        config.maximum_gain = 0;
        rejects([&] { (void)fit_relation(observations(), config); });
        std::cout
            << "Radiometric relation prototype: affine, reciprocal, low contrast, flat, negative gain, "
               "held-out contradiction, missing data and invalid inputs passed. NOT integrated into composition.\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
