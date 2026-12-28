#include "run_named_case.hpp"
#include "test_assertions.hpp"
#include "panorama/blend_guard.hpp"
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace panorama;
using Colour = std::array<float, 3>;
using panorama::testing::require;
constexpr auto rejects =
    panorama::testing::expect_throw<std::invalid_argument>("Invalid blend guard input accepted");
const BlendNativeContrast flat = [](auto, auto) { return std::optional{std::array<double, 3>{0, 0, 0}}; };
void local() {
    std::vector<Colour> values(7, Colour{.2F, .2F, .2F});
    std::vector<std::uint8_t> active(7), observed(7, 1);
    for (const auto p : {0, 1}) {
        values[p] = {.21F, .21F, .21F};
        active[p] = 1;
    }
    values[4] = {.4F, .4F, .4F};
    active[4] = 1;
    const auto result =
        guard_blended_rgb(7, 1, observed, values, active, [](auto) { return Colour{.2F, .2F, .2F}; }, flat);
    require(result.restored_pixels == 1 && active[0] && active[1] && !active[4] && values[4][0] == .2F,
            "One unsafe edge discarded unrelated safe blends or left bad RGB");
    std::vector<Colour> boundary{{.06000005F, 0, 0}, {0, 0, 0}};
    std::vector<std::uint8_t> boundary_active{1, 0}, boundary_observed{1, 1};
    const auto original = boundary;
    const auto ordinary = guard_blended_rgb(
        2, 1, boundary_observed, boundary, boundary_active, [](auto) { return Colour{}; }, flat);
    require(!ordinary.restored_pixels, "Legacy numerical policy changed");
    boundary = original;
    boundary_active = {1, 0};
    BlendGuardConfig native;
    native.maximum_pixels = 32'000'000;
    native.numerical_slack = 0;
    const auto strict = guard_blended_rgb(
        2, 1, boundary_observed, boundary, boundary_active, [](auto) { return Colour{}; }, flat, .06, native);
    require(strict.restored_pixels == 1 && boundary[0] == Colour{},
            "Strict native guard inherited working numerical slack");
}
void cascade() {
    std::vector<Colour> values(10);
    std::vector<std::uint8_t> active(10), observed(10, 1);
    for (std::size_t p = 0; p < 5; ++p) {
        values[p] = {.1F, .1F, .1F};
        active[p] = 1;
    }
    for (const auto p : {7, 8}) {
        values[p] = {.01F, .01F, .01F};
        active[p] = 1;
    }
    const auto result =
        guard_blended_rgb(10, 1, observed, values, active, [](auto) { return Colour{}; }, flat);
    require(result.restored_pixels == 5 && active[7] && active[8],
            "Blend restoration did not reach a fixed point or erased an unrelated component");
    for (std::size_t p = 0; p < 5; ++p)
        require(!active[p] && values[p] == Colour{}, "Backward propagation left a newly unsafe edge");
}
void signed_values() {
    std::vector<Colour> values(4, Colour{-.09F, 1.11F, .2F});
    std::vector<std::uint8_t> active(4, 1), observed(4, 1);
    const auto result =
        guard_blended_rgb(2, 2, observed, values, active, [](auto) { return Colour{-.1F, 1.1F, .2F}; }, flat);
    require(result.restored_pixels == 0 && values[0][0] < 0 && values[0][1] > 1,
            "Blend guard clipped computed colours to a PNG interval");
}
void invalid() {
    std::vector<Colour> values(2);
    std::vector<std::uint8_t> active(2), observed(2, 1);
    rejects([&] {
        guard_blended_rgb(
            2, 1, observed, values, active, [](auto p) { return p ? Colour{1, 1, 1} : Colour{}; }, flat);
    });
    rejects([&] {
        guard_blended_rgb(
            2, 1, observed, values, active, [](auto) { return Colour{}; },
            [](auto, auto) -> std::optional<std::array<double, 3>> { return std::nullopt; });
    });
    values[0][0] = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { guard_blended_rgb(2, 1, observed, values, active, [](auto) { return Colour{}; }, flat); });
    values[0] = {.1F, .1F, .1F};
    rejects([&] { guard_blended_rgb(2, 1, observed, values, active, [](auto) { return Colour{}; }, flat); });
}
} // namespace
int main(int argc, char **argv) {
    return panorama::testing::run_named_case(argc, argv,
        {.usage = "Supply a blend guard test group",
         .unknown = "Unknown blend guard group",
         .prefix = "PASS ",
         .suffix = "\n"},
        {
            {"local", local},
            {"cascade", cascade},
            {"signed", signed_values},
            {"invalid", invalid},
        });
}
