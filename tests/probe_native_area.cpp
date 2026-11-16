#include "colour_render_contract.hpp"
#include "image_feature_fixture.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/native_area_raster.hpp"
#include <iomanip>
#include <iostream>
using namespace panorama;
using namespace verification::native_io;
namespace {
std::uint8_t encode(double x) {
    return std::uint8_t(std::lround(255 * linear_to_srgb(std::clamp(x, 0., 1.))));
}
long double boundary_area(const ForwardSourceMesh &m) {
    const auto d = m.domain();
    const auto p = m.vertices();
    std::vector<Point2d> boundary;
    for (std::size_t x = 0; x < d.columns; ++x)
        boundary.push_back(p[x]);
    for (std::size_t y = 1; y < d.rows; ++y)
        boundary.push_back(p[y * d.columns + d.columns - 1]);
    for (std::size_t x = d.columns - 1; x-- > 0;)
        boundary.push_back(p[(d.rows - 1) * d.columns + x]);
    for (std::size_t y = d.rows - 1; --y > 0;)
        boundary.push_back(p[y * d.columns]);
    long double sum = 0;
    const auto o = boundary[0];
    for (std::size_t i = 1; i + 1 < boundary.size(); ++i)
        sum += (static_cast<long double>(boundary[i].x) - o.x) *
                   (static_cast<long double>(boundary[i + 1].y) - o.y) -
               (static_cast<long double>(boundary[i].y) - o.y) *
                   (static_cast<long double>(boundary[i + 1].x) - o.x);
    return sum / 2;
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 5,
                "Usage: panorama_probe_native_area FEATURES SAVED_RENDER COLOUR_CONTRACT NEW_OUTPUT");
        const auto features = fs::canonical(argv[1]), render = fs::canonical(argv[2]),
                   contract = fs::canonical(argv[3]), root = fs::weakly_canonical(argv[4]);
        require(!fs::exists(root), "Native area probe output must be new");
        const auto data = verification::image_feature_fixture(features);
        const auto meshes = verification::source_mesh_fixture(render / "composition/source-mesh");
        std::vector<Homography> poses;
        for (const auto &f : data.frames)
            poses.push_back(f.pose);
        const auto colour =
            verification::colour_contract::read(contract, csv(features / "training-inputs.csv", 3),
                                                data.images, poses, {}, meshes)
                .photo;
        const auto coords = csv(render / "canvas.csv", 4);
        require(coords.size() == 1, "Native area probe needs saved chart");
        const auto ox = number(coords[0][0]), oy = number(coords[0][1]);
        const auto width = index(coords[0][2]), height = index(coords[0][3]);
        const auto old = read_rgb8(render / "composition/refused-candidate.png");
        require(old.width == width && old.height == height, "Native area old chart differs");
        const auto conflicts = csv(render / "composition/forced-native-border-conflicts.csv", 11);
        require(!conflicts.empty() && conflicts.size() <= 8,
                "Native area probe expects a bounded observed border-conflict ledger");
        fs::create_directories(root);
        std::ofstream proof(root / "area-proof.csv");
        proof << std::setprecision(17)
              << "case,source,complete_raster_area,independent_boundary_area,retained_area,pieces,"
                 "contributions\n";
        for (std::size_t k = 0; k < conflicts.size(); ++k) {
            const auto pixel = index(conflicts[k][0]);
            require(pixel < width * height, "Native border marker outside chart");
            const auto x0 = std::min(width - 64, pixel % width > 31 ? pixel % width - 31 : 0),
                       y0 = std::min(height - 64, pixel / width > 31 ? pixel / width - 31 : 0);
            const NativeAreaRegion roi{ox + x0, oy + y0, 64, 64};
            std::vector<NativeAreaRaster> rasters;
            for (std::size_t f = 0; f < data.images.size(); ++f) {
                std::cout << "Exact native pixel-box area case " << k << " / source " << f << std::endl;
                rasters.push_back(rasterize_native_pixel_areas(data.images[f], meshes[f], roi));
                const auto &r = rasters.back();
                const auto independent = boundary_area(meshes[f]);
                require(std::abs(r.complete_mapped_area - independent) < 1e-9 * std::abs(independent),
                        "Real source area does not match independent mesh boundary integral");
                proof << k << ',' << f << ',' << r.complete_mapped_area << ',' << double(independent) << ','
                      << r.retained_mapped_area << ',' << r.pieces << ',' << r.contributions << '\n';
            }
            RgbImage previous{64, 64, std::vector<std::uint8_t>(3 * 64 * 64)}, area_mean = previous,
                                                                               coverage = previous;
            for (std::size_t y = 0; y < 64; ++y)
                for (std::size_t x = 0; x < 64; ++x) {
                    const auto p = y * 64 + x;
                    std::copy_n(old.pixels.begin() + std::ptrdiff_t(3 * ((y0 + y) * width + x0 + x)), 3,
                                previous.pixels.begin() + std::ptrdiff_t(3 * p));
                    double mass = 0;
                    std::array<double, 3> values{};
                    std::size_t participating = 0;
                    for (std::size_t f = 0; f < rasters.size(); ++f) {
                        const auto &r = rasters[f];
                        mass += r.coverage[p];
                        participating += r.coverage[p] > 0;
                        for (unsigned c = 0; c < 3; ++c)
                            values[c] += colour.frames[f].map.gain[c] * r.linear_integral[p][c] +
                                         colour.frames[f].map.bias[c] * r.coverage[p];
                    }
                    for (unsigned c = 0; c < 3; ++c) {
                        area_mean.pixels[3 * p + c] =
                            mass ? encode(values[c] / mass) : std::uint8_t(((x / 4 + y / 4) % 2) ? 220 : 180);
                        coverage.pixels[3 * p + c] =
                            std::uint8_t(std::min<std::size_t>(255, 40 * participating));
                    }
                }
            const auto a = index(conflicts[k][2]), b = index(conflicts[k][3]);
            require(a < rasters.size() && b < rasters.size(), "Native border source marker invalid");
            const auto individual = [&](std::size_t f, bool alpha) {
                RgbImage im{64, 64, std::vector<std::uint8_t>(3 * 64 * 64)};
                for (std::size_t p = 0; p < 64 * 64; ++p)
                    for (unsigned c = 0; c < 3; ++c) {
                        const auto m = rasters[f].coverage[p];
                        im.pixels[3 * p + c] =
                            alpha ? std::uint8_t(std::lround(255 * std::clamp(m, 0., 1.)))
                            : m ? encode(colour.frames[f].map.gain[c] * rasters[f].linear_integral[p][c] / m +
                                         colour.frames[f].map.bias[c])
                                : std::uint8_t(190);
                    }
                return im;
            };
            detail::raster::Canvas sheet(1120, 910);
            sheet.text(20, 15, "NATIVE PIXEL-BOX AREA / DIAGNOSTIC ONLY", 2);
            sheet.text(20, 42, "ORIGINAL COLOUR MAPS AND MESHES / NO COLOUR FIT", 1);
            const std::array<RgbImage, 6> panels{
                previous,           area_mean, coverage, individual(a, false), individual(b, false),
                individual(b, true)};
            const std::array<std::string, 6> labels{"SAVED CENTRE RENDER",
                                                    "ALL-SOURCE AREA MEAN",
                                                    "AREA SOURCE COUNT",
                                                    "AREA SOURCE " + std::to_string(a),
                                                    "AREA SOURCE " + std::to_string(b),
                                                    "FRACTIONAL COVERAGE " + std::to_string(b)};
            for (std::size_t i = 0; i < 6; ++i) {
                const auto x = 20 + (i % 3) * 365, y = 80 + (i / 3) * 390;
                sheet.text(x, y, labels[i], 1);
                sheet.fit(panels[i], x, y + 20, 340, 340, true);
            }
            sheet.text(20, 870, "BOX RECONSTRUCTION AND AREA MEAN ARE NOT THE DEFAULT PANORAMA RENDERER.", 1);
            sheet.text(20, 888, "NO SEAM PASS OR GEOMETRIC CERTIFICATION IS CLAIMED BY THIS DIAGNOSTIC.", 1);
            write_rgb_png(root / ("case-" + std::to_string(k) + ".png"), sheet.image);
            std::ofstream pixels(root / ("case-" + std::to_string(k) + "-edge.csv"));
            pixels << std::setprecision(17) << "pixel,source,area_coverage,linear_r,linear_g,linear_b\n";
            for (auto global : {index(conflicts[k][0]), index(conflicts[k][1])}) {
                const auto p = (global / width - y0) * 64 + global % width - x0;
                require(p < 64 * 64, "Second native marker outside diagnostic ROI");
                for (std::size_t f = 0; f < rasters.size(); ++f) {
                    const auto &r = rasters[f];
                    pixels << global << ',' << f << ',' << r.coverage[p];
                    for (unsigned c = 0; c < 3; ++c)
                        pixels << ','
                               << (r.coverage[p] ? colour.frames[f].map.gain[c] * r.linear_integral[p][c] /
                                                           r.coverage[p] +
                                                       colour.frames[f].map.bias[c]
                                                 : 0);
                    pixels << '\n';
                }
            }
            finish(pixels);
        }
        finish(proof);
        std::ofstream meta(root / "result.json");
        meta << "{\"exact_native_pixel_box_reconstruction\":true,\"all_acquired_source_cells_processed\":"
                "true,\"area_conservation_checked_against_mesh_boundary\":true,\"default_renderer_changed\":"
                "false,\"area_mean_is_diagnostic_only\":true,\"seam_pass_claimed\":false,\"quality_"
                "thresholds_changed\":false}\n";
        finish(meta);
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
