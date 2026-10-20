#include "panorama/spatial_radiometry.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace panorama;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
    bool rejected = false;
    try {
        f();
    } catch (const std::exception &) {
        rejected = true;
    }
    require(rejected, "Invalid spatial colour input accepted");
}
struct Fixture {
    std::vector<SpatialColourField> truth = std::vector<SpatialColourField>(5);
    std::vector<SpatialColourObservation> observations;
    Fixture() {
        for (std::size_t s = 1; s < 5; ++s)
            for (std::size_t c = 0; c < 3; ++c)
                truth[s][c] = {.003 * s, .001 * s, -.0005 * (c + 1) * s, .0008 * s, -.0002 * s, .0003 * s};
        refresh();
    }
    void refresh() {
        observations.clear();
        for (std::size_t a = 0; a < 5; ++a)
            for (std::size_t b = a + 1; b < 5; ++b)
                for (std::size_t y = 0; y < 12; ++y)
                    for (std::size_t x = 0; x < 16; ++x) {
                        const auto u = -1 + 2 * (x + .25) / 16, v = -1 + 2 * (y + .25) / 12;
                        SpatialColourObservation o;
                        o.first = a;
                        o.second = b;
                        o.sample = y * 16 + x;
                        o.validation = ((x / 2 + y / 2) % 4) == 0;
                        o.first_basis = o.second_basis = spatial_colour_basis(u, v);
                        for (std::size_t c = 0; c < 3; ++c) {
                            const auto scene = .35 + .1 * std::sin(2 * u + 3 * v + c);
                            o.first_colour[c] = scene - spatial_colour_value(truth[a][c], o.first_basis);
                            o.second_colour[c] = scene - spatial_colour_value(truth[b][c], o.second_basis);
                        }
                        observations.push_back(o);
                    }
    }
};
void recovery() {
    Fixture f;
    const auto frozen = f.observations;
    const auto r = fit_spatial_colour(f.observations, 5, 0);
    require(r.supported && r.bounded && r.candidate_available && r.checks.size() == 30 &&
                r.rank == std::array<std::size_t, 3>{24, 24, 24},
            "Spatial field recovery did not pass all pair/channel gates");
    for (std::size_t s = 0; s < 5; ++s)
        for (std::size_t c = 0; c < 3; ++c)
            for (std::size_t k = 0; k < 6; ++k)
                require(std::abs(r.fields[s][c][k] - f.truth[s][c][k]) < 1e-11,
                        "Own pivoted QR did not recover quadratic truth");
    require(r.fields[0] == SpatialColourField{}, "Spatial anchor was not exactly zero");
    const auto reverse = fit_spatial_colour(f.observations, 5, 3);
    require(reverse.supported && reverse.fields[3] == SpatialColourField{},
            "Alternate spatial anchor failed");
    for (std::size_t s = 0; s < 5; ++s)
        for (std::size_t c = 0; c < 3; ++c)
            for (std::size_t k = 0; k < 6; ++k)
                require(std::abs(reverse.fields[s][c][k] - (f.truth[s][c][k] - f.truth[3][c][k])) < 1e-11,
                        "Spatial gauge changed relative colour fields");
    for (std::size_t i = 0; i < frozen.size(); ++i)
        require(frozen[i].first_colour == f.observations[i].first_colour &&
                    frozen[i].first_basis == f.observations[i].first_basis,
                "Spatial fit modified immutable observations");
}
void heldout() {
    Fixture f;
    const auto clean = fit_spatial_colour(f.observations, 5, 0);
    std::size_t corrupt = 0;
    for (auto &o : f.observations)
        if (o.validation) {
            o.second_colour[0] += .2;
            ++corrupt;
        }
    const auto bad = fit_spatial_colour(f.observations, 5, 0);
    require(corrupt > 0 && bad.candidate_available && !bad.supported && bad.fields == clean.fields &&
                bad.residuals.size() == f.observations.size(),
            "Held-out corruption leaked into fit or was filtered out");
    for (std::size_t i = 0; i < bad.checks.size(); ++i)
        require(bad.checks[i].validation == clean.checks[i].validation,
                "Spatial validation dropped inconvenient means");
    for (auto &o : f.observations)
        o.validation = false;
    require(!fit_spatial_colour(f.observations, 5, 0).supported,
            "No held-out data became validated photometry");
}
void rank() {
    Fixture f;
    for (auto &o : f.observations)
        o.first_basis = o.second_basis = spatial_colour_basis(0, 0);
    const auto r = fit_spatial_colour(f.observations, 5, 0);
    require(!r.candidate_available && !r.supported && r.rank[0] < 24 && r.training[0] > 1000,
            "A large sample count manufactured spatial rank");
}
void bounds() {
    Fixture f;
    f.truth[4][0][0] = .12;
    f.refresh();
    const auto r = fit_spatial_colour(f.observations, 5, 0);
    require(r.candidate_available && !r.bounded && !r.supported && r.fields[4][0][0] > .11,
            "Spatial field was clamped to a convenient correction bound");
}
void extrema() {
    require(std::abs(maximum_spatial_colour_correction({1, 0, 0, -1, 0, -1}) - 1) < 1e-15,
            "Quadratic interior maximum was missed");
    require(std::abs(maximum_spatial_colour_correction({0, 1, 0, 0, 0, -1}) - 2) < 1e-15,
            "Quadratic edge extremum was missed");
    const SpatialColourBasis c{.01, .02, -.01, -.03, .025, .04};
    const auto bound = maximum_spatial_colour_correction(c);
    for (std::size_t y = 0; y <= 400; ++y)
        for (std::size_t x = 0; x <= 400; ++x)
            require(std::abs(spatial_colour_value(c, spatial_colour_basis(-1 + x / 200., -1 + y / 200.))) <=
                        bound + 1e-15,
                    "Closed-square correction bound failed dense independent sampling");
    const auto basis_of_mean = spatial_colour_basis(0, 0);
    auto mean_basis = spatial_colour_basis(-1, -1);
    const auto other = spatial_colour_basis(1, 1);
    for (std::size_t k = 0; k < 6; ++k)
        mean_basis[k] = .5 * (mean_basis[k] + other[k]);
    require(mean_basis[3] == 1 && basis_of_mean[3] == 0, "Native basis(mean) negative control is vacuous");
}
void invalid() {
    Fixture f;
    rejects([&] { (void)fit_spatial_colour(f.observations, 1, 0); });
    rejects([&] { (void)fit_spatial_colour(f.observations, 5, 5); });
    f.observations[0].eligible_channels = 8;
    rejects([&] { (void)fit_spatial_colour(f.observations, 5, 0); });
    f.refresh();
    f.observations[0].first_basis[0] = .5;
    rejects([&] { (void)fit_spatial_colour(f.observations, 5, 0); });
    rejects([&] { (void)spatial_colour_basis(2, 0); });
    rejects([&] {
        (void)maximum_spatial_colour_correction({std::numeric_limits<double>::quiet_NaN(), 0, 0, 0, 0, 0});
    });
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2, "Expected spatial colour test name");
        const std::string_view name(argv[1]);
        if (name == "recovery")
            recovery();
        else if (name == "heldout")
            heldout();
        else if (name == "rank")
            rank();
        else if (name == "bounds")
            bounds();
        else if (name == "extrema")
            extrema();
        else if (name == "invalid")
            invalid();
        else
            throw std::invalid_argument("Unknown spatial colour test");
        std::cout << "spatial colour " << name << " passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
