#include "panorama/detail/bounded_curve_qp.hpp"
#include "panorama/response_holdout.hpp"
#include "panorama/series_response_curve.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string_view>

namespace {
using namespace panorama;
using namespace panorama::response;
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
    bool rejected = false;
    try {
        f();
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "Invalid series response input was accepted");
}
double raw(std::size_t frame, std::size_t reference, double common) {
    return frame == reference ? common : (common - (.02 + .002 * frame)) / (.85 + .005 * frame);
}
std::vector<SeriesCurveObservation> fixture(std::size_t frames = 5, std::size_t reference = 2) {
    std::vector<SeriesCurveObservation> out;
    for (std::size_t a = 0; a < frames; ++a)
        for (std::size_t b = a + 1; b < frames; ++b) {
            if (a != reference && b != reference && b != a + 1)
                continue;
            for (std::size_t i = 0; i < 1024; ++i) {
                const auto common = .1 + .7 * ((17 * i) % 257) / 256.;
                out.push_back({a, b, response_basis(raw(a, reference, common), 9),
                               response_basis(raw(b, reference, common), 9), .0001, i % 4 == 0, true});
            }
        }
    return out;
}
void blocks() {
    const std::vector<double> truth{.7, .8, .9, .05, .15, .25, .35};
    std::vector<double> h(49), b(7);
    for (std::size_t i = 0; i < 7; ++i)
        for (std::size_t j = 0; j < 7; ++j) {
            h[7 * i + j] = i == j ? 2 : .1;
            b[i] += h[7 * i + j] * truth[j];
        }
    const std::array<detail::KnotQpBlock, 2> blocks{{{3, .1, 2}, {4, .1, 2}}};
    const auto fit = detail::solve_block_knot_qp(h, b, blocks);
    require(fit.converged, "Coupled independent-block QP did not converge");
    for (std::size_t i = 0; i < truth.size(); ++i)
        require(std::abs(fit.values[i] - truth[i]) < 1e-10, "QP connected the endpoints of different frame curves");
    rejects([&] { detail::solve_block_knot_qp(h, b, std::span(blocks).first(1)); });
}
void fit() {
    const auto result = fit_series_response(5, 2, fixture());
    require(result.available && result.latent_supported && result.data_rank_converged,
            "Known common-scale series response was not recovered");
    require(result.maximum_kkt_error <= 1e-8 && result.variables == 36, "Incorrect joint dimensions or KKT");
    for (std::size_t f = 0; f < 5; ++f)
        for (std::size_t i = 0; i < 100; ++i) {
            const double common = .15 + .6 * i / 99.;
            const auto predicted = measured_response(result.curves[f], raw(f, 2, common));
            require(predicted && std::abs(*predicted - common) < .0003,
                    "Common reference mapping is inaccurate or unknown");
        }
    for (std::size_t k = 0; k < 9; ++k)
        require(result.curves[2].values[k] == k / 8., "Identity reference was fitted instead of eliminated");
}
void heldout() {
    auto data = fixture();
    const auto before = fit_series_response(5, 2, data);
    for (auto &p : data)
        if (p.validation)
            p.second_basis = response_basis(.97, 9);
    // A new validation-only edge must not change training normalization.
    for (std::size_t i = 0; i < 64; ++i)
        data.push_back({0, 4, response_basis(.2, 9), response_basis(.9, 9), .0001, true, true});
    const auto after = fit_series_response(5, 2, data);
    require(before.available && after.available && before.latent_supported && !after.latent_supported,
            "Validation contradiction failed to reject the joint candidate");
    for (std::size_t f = 0; f < 5; ++f)
        for (std::size_t k = 0; k < 9; ++k)
            require(before.curves[f].values[k] == after.curves[f].values[k] &&
                        before.curves[f].measured[k] == after.curves[f].measured[k],
                    "Heldout values or edges leaked into global training/rank");
}
void chain() {
    auto data = fixture();
    std::erase_if(data, [](const auto &p) { return p.second != p.first + 1; });
    const auto fit = fit_series_response(5, 2, data);
    require(fit.available && fit.latent_supported && fit.pairs.size() == 4,
            "A connected measured chain required fabricated nonoverlapping pair observations");
    require(fit.data_rank_converged && fit.data_rank == fit.variables,
            "Sparse measured geometry manufactured joint colour rank");
    for (std::size_t frame = 0; frame < 5; ++frame)
        for (std::size_t i = 0; i < 50; ++i) {
            const double truth = .15 + .6 * i / 49.;
            const auto prediction = measured_response(fit.curves[frame], raw(frame, 2, truth));
            require(prediction && std::abs(*prediction - truth) < .0004,
                    "Measured-chain colour mapping failed its untouched control");
        }
}
void permutation() {
    auto data = fixture();
    const auto first = fit_series_response(5, 2, data);
    constexpr std::array<std::size_t, 5> map{3, 0, 4, 1, 2};
    for (auto &p : data) {
        p.first = map[p.first];
        p.second = map[p.second];
    }
    std::reverse(data.begin(), data.end());
    const auto second = fit_series_response(5, map[2], data);
    require(first.latent_supported && second.latent_supported, "Frame/row permutation changed joint decision");
    for (std::size_t f = 0; f < 5; ++f)
        for (std::size_t k = 0; k < 9; ++k)
            require(std::abs(first.curves[f].values[k] - second.curves[map[f]].values[k]) < 1e-9,
                    "Joint candidate depends on file order instead of selected reference");
}
void disconnected() {
    auto data = fixture();
    for (auto &p : data)
        if (p.first == 4 || p.second == 4)
            p.validation = true;
    const auto result = fit_series_response(5, 2, data);
    require(!result.available && !result.latent_supported && result.status == "disconnected_training_reference",
            "Validation alone anchored an untrained frame");
}
void rank() {
    auto data = fixture();
    const auto first = response_basis(.25, 9), second = response_basis(.75, 9);
    // Every coordinate occurs, but just two independent moments per frame.
    Basis a{}, b{};
    for (std::size_t k = 0; k < 9; ++k) {
        a[k] = (k + 1.) / 45;
        b[k] = (9. - k) / 45;
    }
    (void)first;
    (void)second;
    for (std::size_t i = 0; i < data.size(); ++i)
        data[i].first_basis = data[i].second_basis = i % 2 ? a : b;
    const auto result = fit_series_response(5, 2, data);
    require(result.available && !result.latent_supported && result.data_rank < result.variables,
            "Regularization manufactured missing joint curve evidence");
    require(
        std::any_of(result.pairs.begin(), result.pairs.end(), [](const auto &p) { return p.unknown_validation > 0; }),
        "Rank-deficient common-scale validation was not marked unknown");
}
ResponseCurve identity() {
    ResponseCurve out;
    out.knots = 9;
    out.minimum_slope = 1. / 64;
    out.maximum_slope = 64;
    out.measured.fill(true);
    for (std::size_t i = 0; i < 9; ++i)
        out.values[i] = i / 8.;
    return out;
}
void composition() {
    RgbImage image{16, 16, std::vector<std::uint8_t>(16 * 16 * 3)};
    for (std::size_t y = 0; y < 16; ++y)
        for (std::size_t x = 0; x < 16; ++x)
            for (std::size_t c = 0; c < 3; ++c)
                image.pixels[3 * (y * 16 + x) + c] = x % 2 ? 255 : 0;
    auto target = identity();
    for (std::size_t i = 0; i < 9; ++i)
        target.values[i] = std::pow(i / 8., 2);
    const auto curve = identity();
    const NativeCurveImage native(image);
    const auto prepared = native.prepare_composed({curve, curve, curve}, {target, target, target});
    const auto value = prepared.sample_supported_rgb({4.5, 6});
    const auto wrong = invert_measured_response(target, .5);
    require(value && std::abs((*value)[0] - .5) < 1e-13 && wrong && std::abs(*wrong - .5) > .15,
            "Inverse was applied after interpolation instead of at original native pixels");
    require(prepared.window(identity_homography, {6.5, 7}).has_value(), "Composed native window lost coverage");
    auto unknown = target;
    unknown.measured[8] = false;
    const auto masked = native.prepare_composed({curve, curve, curve}, {unknown, unknown, unknown});
    require(!masked.sample_supported_rgb({4.5, 6}), "Missing inverse-domain evidence was silently extrapolated");
    auto narrow = target;
    for (std::size_t i = 0; i < 9; ++i)
        narrow.values[i] = .1 + .8 * narrow.values[i];
    require(!native.prepare_composed({curve, curve, curve}, {narrow, narrow, narrow}).sample_supported_rgb({4.5, 6}),
            "Out-of-domain inverse was clamped or extrapolated");
}
void holdout_pixels() {
    const std::array<NativeResponseExtent, 3> frames{{{64, 64}, {64, 64}, {64, 64}}};
    Homography fractional = identity_homography;
    fractional[2] = -.5;
    const std::array<ResponseFootprint, 4> windows{{{0, 1, identity_homography, {20, 20}, 1, true},
                                                    {1, 2, identity_homography, {20, 20}, 7, false},
                                                    {1, 2, identity_homography, {40, 40}, 7, false},
                                                    {1, 2, fractional, {27, 20}, 7, false}}};
    const auto partition = protect_response_holdout(frames, windows);
    require(partition.training_channels == std::vector<std::uint8_t>{0, 6, 7, 6},
            "Shared-frame heldout pixels leaked through another pair or fractional bilinear tap");
    require(partition.removed_training[0] == 2 && partition.removed_training[1] == 0 &&
                partition.protected_native_pixels[0] == 98 && partition.protected_native_pixels[1] == 0,
            "Global native holdout channel counts are wrong");
    auto bad = windows;
    bad[0].target.x = 1;
    rejects([&] { protect_response_holdout(frames, bad); });
    bad = windows;
    bad[1].second = bad[1].first;
    rejects([&] { protect_response_holdout(frames, bad); });
}
void capacity() {
    const auto result = fit_series_response(15, 7, fixture(15, 7));
    std::cout << "capacity status=" << result.status << " available=" << result.available
              << " latent=" << result.latent_supported << " rank=" << result.data_rank << '/' << result.variables
              << " qp=" << result.qp_iterations << " kkt=" << result.maximum_kkt_error << '\n';
    for (const auto &p : result.pairs)
        if (!p.latent_supported)
            std::cout << p.first << '-' << p.second << " unknown=" << p.unknown_validation << " corr=" << p.correlation
                      << " median=" << p.median << " p95=" << p.p95 << '\n';
    require(result.available && result.latent_supported && result.curves.size() == 15 && result.variables == 126,
            "Full fifteen-frame common response budget failed");
}
void invalid() {
    const auto data = fixture();
    rejects([&] { fit_series_response(16, 2, data); });
    rejects([&] { fit_series_response(5, 5, data); });
    auto bad = data;
    bad.front().first_basis[0] = -1;
    rejects([&] { fit_series_response(5, 2, bad); });
    bad = data;
    bad.front().second = bad.front().first;
    rejects([&] { fit_series_response(5, 2, bad); });
    std::vector<double> gram{1, 0, 0, 1};
    require(detail::identify_curve_data(gram, 2).rank == 2, "Simple data-only rank failed");
    gram[1] = .1;
    rejects([&] { detail::identify_curve_data(gram, 2); });
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Supply one series response test group");
        const std::string_view name(argv[1]);
        if (name == "blocks")
            blocks();
        else if (name == "fit")
            fit();
        else if (name == "heldout")
            heldout();
        else if (name == "chain")
            chain();
        else if (name == "permutation")
            permutation();
        else if (name == "disconnected")
            disconnected();
        else if (name == "rank")
            rank();
        else if (name == "composition")
            composition();
        else if (name == "holdout_pixels")
            holdout_pixels();
        else if (name == "capacity")
            capacity();
        else if (name == "invalid")
            invalid();
        else
            throw std::invalid_argument("Unknown series response group");
        std::cout << "PASS " << name << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
