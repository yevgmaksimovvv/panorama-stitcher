#include "native_probe_io.hpp"
#include "panorama/native_border_reconstruction.hpp"
#include "panorama/native_projective_source.hpp"
#include "panorama/series_area_borders.hpp"
#include "reference_complete_area.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
using namespace panorama;
namespace {
void require(bool v, const char *m) {
    if (!v)
        throw std::runtime_error(m);
}
template <class F> void rejects(F f) {
    bool caught = false;
    try {
        f();
    } catch (const std::exception &) {
        caught = true;
    }
    require(caught, "Stale or substituted projective area context accepted");
}
struct Fixture {
    std::vector<RgbImage> images;
    SeriesComposition base;
    SeriesPhotometry photo;
};
Fixture make(bool constant = false) {
    Fixture f;
    const Homography h{1.05, .17, 3, -.09, 1.12, -2, .012, -.004, 1};
    const std::size_t width = 41, height = 31;
    RgbImage image{width, height, std::vector<std::uint8_t>(3 * width * height)};
    for (std::size_t y = 0; y < height; ++y)
        for (std::size_t x = 0; x < width; ++x)
            for (unsigned c = 0; c < 3; ++c)
                image.pixels[3 * (y * width + x) + c] =
                    std::uint8_t(constant ? 127 : 35 + (x * 11 + y * 17 + c * 29) % 180);
    f.base.completed = true;
    f.base.native_geometry_review = true;
    f.base.origin_x = -3;
    f.base.origin_y = -8;
    f.base.panorama = {52, 48, std::vector<std::uint8_t>(3 * 52 * 48)};
    f.base.source_index.assign(52 * 48, 255);
    f.base.linear_rgb.resize(52 * 48);
    f.base.source_poses.assign(5, h);
    f.photo.supported = true;
    f.photo.reference = 0;
    f.photo.sampling_geometry = "series_poses";
    f.photo.sampling_poses = f.base.source_poses;
    for (unsigned i = 0; i < 5; ++i) {
        f.images.push_back(image);
        SeriesColourFrame frame;
        frame.native_measured = true;
        frame.measurements = 256;
        frame.canonical_quantization_sigma = .001;
        frame.stable_key = rgb8_fingerprint(image);
        f.photo.frames.push_back(frame);
    }
    std::array<double, 256> lookup{};
    for (unsigned i = 0; i < 256; ++i)
        lookup[i] = srgb_to_linear(i / 255.);
    // Independent inhomogeneous 2x2 solve, not production inverse or carrier UV.
    for (std::size_t py = 0; py < 48; ++py)
        for (std::size_t px = 0; px < 52; ++px) {
            const long double x = f.base.origin_x + static_cast<long long>(px),
                              y = f.base.origin_y + static_cast<long long>(py), a = h[0] - x * h[6],
                              b = h[1] - x * h[7], c = h[3] - y * h[6], d = h[4] - y * h[7],
                              r = x * h[8] - h[2], s = y * h[8] - h[5], det = a * d - b * c,
                              u = (r * d - b * s) / det, v = (a * s - r * c) / det;
            if (u < -.5L || v < -.5L || u > width - .5L || v > height - .5L)
                continue;
            const auto p = py * 52 + px;
            f.base.source_index[p] = 0;
            const auto rgb = reconstruct_native_border(image, double(u), double(v), lookup,
                                                       NativeBorderReconstruction::constant_edge)
                                 .linear_rgb;
            for (unsigned channel = 0; channel < 3; ++channel)
                f.base.linear_rgb[p][channel] = float(rgb[channel]);
        }
    return f;
}
void runtime() {
    const auto f = make();
    const auto r = review_series_area_borders(f.images, f.base, f.photo);
    require(r.completed && r.review_available && r.transitions_supported &&
                r.source_kind == SeriesAreaSourceKind::homography && r.source_meshes.empty() &&
                r.source_homographies == f.base.source_poses && r.area_only_pixels_added > 0,
            "Projective runtime substituted a mesh, dropped acquired area or refused known valid input");
    const auto reference = verification::complete_area_oracle::check(r, f.images, f.base);
    require(reference.changed_rgba_checks == r.reconstruction.changed_pixels &&
                reference.maximum_premultiplied_error < 1e-6,
            "Full projective runtime failed the independent rational/hull native-pixel reference");
    require(!f.base.native_geometry_supported && f.base.native_geometry_review,
            "Projective area renderer upgraded registration");
}
void stale() {
    auto f = make(true);
    f.base.source_poses[2][2] += .125;
    rejects([&] { (void)review_series_area_borders(f.images, f.base, f.photo); });
    f = make(true);
    f.base.source_poses.clear();
    const auto missing = review_series_area_borders(f.images, f.base, f.photo);
    require(!missing.completed && missing.status == "refused_area_missing_owned_source_model",
            "Colour parameters were used to invent absent actual source poses");
    f = make(true);
    for (const auto &h : f.base.source_poses)
        f.photo.source_meshes.push_back(NativeProjectiveSource(41, 31, h).coverage_only_footprint());
    rejects([&] { (void)review_series_area_borders(f.images, f.base, f.photo); });
}
void writer(const std::filesystem::path &parent) {
    namespace fs = std::filesystem;
    const auto root =
        parent / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const auto f = make();
    const auto r = review_series_area_borders(f.images, f.base, f.photo);
    write_series_area_border_review(root, r);
    require(fs::exists(root / "source-poses.csv") && !fs::exists(root / "source-mesh"),
            "Writer exported a geometric footprint carrier as a real bilinear source map");
    const auto rows = verification::native_io::csv(root / "source-poses.csv", 10);
    require(rows.size() == 5, "Owned H snapshot lost a source");
    for (std::size_t i = 0; i < 5; ++i)
        for (unsigned c = 0; c < 9; ++c)
            require(verification::native_io::number(rows[i][c + 1]) == f.base.source_poses[i][c],
                    "Writer changed the calibrated projective matrix gauge");
    std::ifstream in(root / "metrics.json");
    const std::string meta((std::istreambuf_iterator<char>(in)), {});
    require(meta.find("\"source_model_kind\":\"exact_homography\"") != std::string::npos,
            "Projective renderer omitted its actual source model tag");
    fs::remove_all(root);
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc >= 2, "Supply projective series-area test");
        const std::string_view name(argv[1]);
        if (name == "runtime")
            runtime();
        else if (name == "stale")
            stale();
        else if (name == "writer" && argc == 3)
            writer(argv[2]);
        else
            throw std::invalid_argument("Unknown projective series-area test");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
