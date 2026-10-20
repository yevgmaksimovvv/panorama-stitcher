#include "alignment_cli.hpp"
#include "panorama/registration.hpp"
#include "reference_geometry.hpp"
#include "reference_oriented.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace {
using namespace panorama;
void require(bool v, const char *message) {
    if (!v)
        throw std::runtime_error(message);
}
template <class F> void rejects(F function) {
    bool rejected = false;
    try {
        function();
    } catch (const std::exception &) {
        rejected = true;
    }
    require(rejected, "Invalid alignment input accepted");
}
FloatImage texture(std::size_t w = 96, std::size_t h = 96) {
    FloatImage p(w, h);
    for (std::size_t y = 0; y < h; ++y)
        for (std::size_t x = 0; x < w; ++x)
            p.at(x, y) = float(.5 + .2 * std::sin(.17 * x + .21 * y) + .15 * std::cos(.31 * x - .11 * y));
    return p;
}
RgbImage rgb(const FloatImage &f) {
    RgbImage r{f.width(), f.height(), std::vector<std::uint8_t>(3 * f.pixels().size())};
    for (std::size_t i = 0; i < f.pixels().size(); ++i)
        for (std::size_t c = 0; c < 3; ++c)
            r.pixels[3 * i + c] = static_cast<std::uint8_t>(std::lround(255 * linear_to_srgb(f.pixels()[i])));
    return r;
}
void qr_test() {
    const Homography known{1.01, .1, 35, -.05, .95, 21, .0003, -.0002, 1};
    std::vector<PointPair> pairs;
    std::vector<reference::PlanarPair> refs;
    for (int y = 0; y < 6; ++y)
        for (int x = 0; x < 8; ++x) {
            const Point2d p{40. + 75 * x, 40. + 65 * y};
            const auto q = *project(known, p);
            pairs.push_back({p, q});
            refs.push_back({p.x, p.y, q.x, q.y});
        }
    const auto actual = fit_homography(pairs), expected = reference::qr_homography(refs);
    require(actual.has_value() && expected.has_value(), "Independent QR oracle rejected exact model");
    for (const Point2d p : {Point2d{170, 211}, Point2d{600, 460}}) {
        const auto a = *project(*actual, p), b = *project(*expected, p);
        require(std::hypot(a.x - b.x, a.y - b.y) < 1e-8, "DLT differs from independent QR");
    }
}
void projective_test() {
    const auto image = texture();
    const Homography h{.95, .08, 1, -.04, 1.01, 2, .0003, -.0002, 1};
    const auto actual = sample_projective_patch(image, h, {40, 42}, {45, 46});
    const auto expected = reference::projective_patch_oracle(
        {image.width(), image.height(), std::vector<float>(image.pixels().begin(), image.pixels().end())}, h,
        40, 42, 45, 46);
    require(actual.has_value() && expected.has_value(), "Valid projective patch rejected");
    for (std::size_t k = 0; k < 81; ++k)
        require(std::abs(actual->values[k] - (*expected)[k]) <= 3e-7,
                "Projective patch differs from area-weight oracle");
    const auto canonical = sample_canonical_patch(image, 40, 42, 0),
               identity = sample_projective_patch(image, identity_homography, {40, 42}, {40, 42});
    require(canonical && identity && canonical->values == identity->values,
            "Identity projective sampler differs from canonical patch");
    require(!sample_projective_patch(image, h, {40, 42}, {2, 2}),
            "Projective boundary patch silently reflected");
    require(!sample_projective_patch(FloatImage(96, 96, .5F), h, {40, 42}, {45, 46}),
            "Flat projective patch accepted");
}
void subpixel_test() {
    const auto image = texture(128, 128);
    const auto translated = image;
    const std::array a{PhysicalFeature{40, 42, 1, 1}, PhysicalFeature{85, 75, 1, 1}},
        b{PhysicalFeature{41, 41, 1, 1}, PhysicalFeature{84, 76, 1, 1}};
    const auto matches = guided_patch_matches(image, translated, a, b, identity_homography);
    require(matches.size() == 2, "Guided subpixel correspondence lost");
    for (const auto &m : matches)
        require(std::hypot(m.points.left.x - m.points.right.x, m.points.left.y - m.points.right.y) <= .125,
                "Refinement did not recover image-derived alignment");
    GuidedConfig fixed;
    fixed.maximum_refinement = 0;
    const auto original = guided_patch_matches(image, translated, a, b, identity_homography, fixed);
    for (const auto &m : original)
        require(m.points.right.x == b[m.right_group].x && m.points.right.y == b[m.right_group].y,
                "Disabled subpixel mode still moved features");
    const std::array off_grid{PhysicalFeature{40.37, 42.41, 1, 1}, PhysicalFeature{85.31, 75.43, 1, 1}};
    const auto arbitrary =
        guided_patch_matches(image, image, a, off_grid, Homography{1, 0, 1.3, 0, 1, -.7, 0, 0, 1});
    require(arbitrary.size() == 2, "Non-lattice feature centres were lost");
    for (const auto &m : arbitrary)
        require(std::hypot(m.points.right.x - m.points.left.x, m.points.right.y - m.points.left.y) < 1e-5 &&
                    m.roundtrip < 1e-5,
                "Guided refinement remained quantized to an arbitrary observed-centre lattice");
}
void registration_test() {
    const RgbImage white{32, 32, std::vector<std::uint8_t>(32 * 32 * 3, 255)};
    for (auto u : {.11, .17, .21, .33, .37, .41, .67, .73})
        for (auto v : {.11, .17, .21, .33, .37, .41, .67, .73}) {
            const auto flat = registration_views_mapping(white, white,
                [=](Point2d) { return std::optional<Point2d>{{10 + u, 10 + v}}; });
            require(flat.overlay.pixels == white.pixels && flat.checkerboard.pixels == white.pixels,
                    "Bilinear registration changed a constant white field");
            require(std::all_of(flat.linear_luminance_difference.pixels().begin(),
                                  flat.linear_luminance_difference.pixels().end(), [](float x) { return x == 0; }),
                    "Bilinear registration manufactured contrast in a constant field");
        }
    const auto a = rgb(texture(96, 80));
    for (const Homography &h : {identity_homography, Homography{1, 0, 7.25, 0, 1, 3.5, 0, 0, 1},
                                Homography{1, .03, 3, -.02, 1, 5, .0002, -.0001, 1}}) {
        const auto actual = registration_views(a, a, h);
        const auto expected =
            reference::registration_oracle(a.pixels, a.width, a.height, a.pixels, a.width, a.height, h);
        require(actual.overlap_pixels == expected.overlap && actual.coverage.pixels == expected.coverage,
                "Registration coverage differs from independent inverse mapping");
        for (std::size_t i = 0; i < actual.overlay.pixels.size(); ++i) {
            require(std::abs(int(actual.overlay.pixels[i]) - expected.overlay[i]) <= 1,
                    "Registration overlay pixel mismatch");
            require(std::abs(int(actual.checkerboard.pixels[i]) - expected.checkerboard[i]) <= 1,
                    "Registration checkerboard pixel mismatch");
            require(std::abs(int(actual.difference.pixels[i]) - expected.difference[i]) <= 1,
                    "Registration difference pixel mismatch");
        }
        for (std::size_t i = 0; i < expected.luminance_error.pixels.size(); ++i)
            require(std::abs(actual.linear_luminance_difference.pixels()[i] -
                             expected.luminance_error.pixels[i]) <= 3e-7,
                    "Registration float error mismatch");
    }
    const auto same = registration_views(a, a, identity_homography);
    require(same.checkerboard.pixels == a.pixels && same.overlay.pixels == a.pixels &&
                same.overlap_pixels == a.width * a.height,
            "Identity registration changed RGB pixels");
}
void backward_test() {
    const auto image = texture(128, 128);
    auto target = image;
    for (auto &v : target.pixels())
        v = .8F * v + .1F;
    const Homography h{1.002, .001, 1.3, -.001, .999, -.7, .00001, -.00001, 1};
    // Independent adjugate inverse, not panorama::invert_homography.
    reference::Matrix3 inverse{
        h[4] * h[8] - h[5] * h[7], h[2] * h[7] - h[1] * h[8], h[1] * h[5] - h[2] * h[4],
        h[5] * h[6] - h[3] * h[8], h[0] * h[8] - h[2] * h[6], h[2] * h[3] - h[0] * h[5],
        h[3] * h[7] - h[4] * h[6], h[1] * h[6] - h[0] * h[7], h[0] * h[4] - h[1] * h[3]};
    const auto aa = gaussian_blur(image, 1), bb = gaussian_blur(target, 1);
    const reference::Plane a{128, 128, {aa.pixels().begin(), aa.pixels().end()}},
        b{128, 128, {bb.pixels().begin(), bb.pixels().end()}};
    const std::array source{PhysicalFeature{40, 42, 1, 1}, PhysicalFeature{85, 75, 1, 1}},
        observed{PhysicalFeature{41, 41, 1, 1}, PhysicalFeature{84, 76, 1, 1}};
    const auto matches = guided_patch_matches(image, target, source, observed, h);
    require(matches.size() == 2, "Valid backward photometric controls were refused");
    for (const auto &m : matches) {
        const auto canonical = reference::canonical_oracle(b, m.points.right.x, m.points.right.y, 0);
        const auto projected = reference::projective_patch_oracle(
            a, inverse, m.points.right.x, m.points.right.y, m.returned.x, m.returned.y);
        require(canonical && projected, "Exported reverse match lacks independent samples");
        double squared = 0;
        for (std::size_t k = 0; k < 81; ++k) {
            const double d = double(canonical->values[k]) - (*projected)[k];
            squared += d * d;
        }
        require(std::abs(std::sqrt(squared) - m.backward_distance) < 3e-6,
                "Reverse patch distance differs from independent projection/interpolation/normalization");
        require(std::abs(std::hypot(m.returned.x - m.points.left.x, m.returned.y - m.points.left.y) -
                         m.roundtrip) < 1e-12 &&
                    m.roundtrip <= .75 && std::abs(m.returned.x - m.points.left.x) <= 2 &&
                    std::abs(m.returned.y - m.points.left.y) <= 2,
                "Reverse search fabricated roundtrip distance or escaped the observed source bound");
    }
}
void refusal_test() {
    const RgbImage blank{128, 128, std::vector<std::uint8_t>(128 * 128 * 3, 128)};
    const auto result = align_pair(blank, blank);
    require(!result.accepted && result.stages.size() == 1 && !result.stages[0].geometry.accepted,
            "Textureless images claimed a supported alignment");
    rejects([&] { (void)accepted_alignment(result); });
    AlignmentConfig c;
    c.maximum_guided_rounds = 4;
    rejects([&] { (void)align_pair(blank, blank, c); });
    rejects([&] { (void)registration_views(blank, blank, Homography{}); });
    GuidedConfig g;
    g.ratio = 1;
    rejects([&] { (void)guided_patch_matches(texture(), texture(), {}, {}, identity_homography, g); });
}
void cli_test() {
    const auto call = [](std::vector<std::string_view> args) {
        std::ostringstream out, err;
        return run_align_pair(args, out, err);
    };
    require(call({"align", "--help"}) == 0 && call({"align"}) == 2, "Alignment CLI usage failed");
    for (const auto [option, value] :
         {std::pair{"--seed", "-1"}, {"--seed", "nan"}, {"--homography", "truth.txt"}, {"--unknown", "1"}})
        require(call({"align", "missing.png", "missing.png", "out", option, value}) == 2,
                "Invalid alignment CLI option accepted");
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc != 2)
            throw std::invalid_argument("Expected alignment test name");
        const std::string_view name = argv[1];
        if (name == "qr")
            qr_test();
        else if (name == "projective")
            projective_test();
        else if (name == "subpixel")
            subpixel_test();
        else if (name == "registration")
            registration_test();
        else if (name == "backward")
            backward_test();
        else if (name == "refusal")
            refusal_test();
        else if (name == "cli")
            cli_test();
        else
            throw std::invalid_argument("Unknown alignment test");
        std::cout << "alignment." << name << " passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
