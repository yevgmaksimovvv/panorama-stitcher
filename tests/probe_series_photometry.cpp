#include "pair_support.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/series_photometry.hpp"
#include "panorama/series_visualization.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
namespace fs = std::filesystem;
using namespace panorama;
int main(int argc, char **argv) {
    try {
        if (argc != 3 && !(argc == 4 && std::string_view(argv[3]) == "--direct-pairs"))
            throw std::invalid_argument(
                "Usage: panorama_probe_series_photometry SIX_PPM_FOLDER OUTPUT_ROOT [--direct-pairs]");
        const auto root =
            fs::path(argv[2]) / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        if (!fs::create_directories(root / "input"))
            throw std::invalid_argument("Probe output already exists");
        std::cout << root << std::endl;
        std::vector<RgbImage> images;
        std::vector<std::string> storage;
        std::vector<std::string_view> names;
        constexpr std::array<std::size_t, 6> order{3, 0, 5, 1, 4, 2};
        for (auto slot : order) {
            images.push_back(verification::read_ppm(fs::path(argv[1]) / ("img" + std::to_string(slot + 1) + ".ppm")));
            storage.push_back("img" + std::to_string(slot + 1));
            write_rgb_png(root / "input" / (storage.back() + ".png"), images.back());
        }
        for (const auto &name : storage)
            names.push_back(name);
        SeriesPipelineConfig config;
        const auto geometry = align_series(images, config, [](const auto &p) {
            std::cout << p.phase << ' ' << p.completed << '/' << p.total << ' ' << p.status << std::endl;
        });
        write_series_geometry(root / "geometry", images, names, geometry, config);
        SeriesPhotometryConfig photo_config;
        if (argc == 4)
            photo_config.sampling_geometry = SeriesPhotometryGeometry::direct_pairs;
        const auto result = estimate_series_photometry(images, geometry, photo_config);
        std::cout << "geometry=" << geometry.status << " photo=" << result.status << " supported=" << result.supported
                  << " reference=" << result.reference << std::endl;
        for (auto reason : result.reasons)
            std::cout << "refusal " << reason << std::endl;
        std::ofstream edges(root / "edges.csv");
        edges << std::setprecision(17)
              << "source,target,eligible,conflict,observations,status,reasons_r,reasons_g,reasons_b\n";
        for (const auto &edge : result.edges) {
            edges << edge.source << ',' << edge.target << ',' << edge.eligible << ',' << edge.critical_conflict << ','
                  << edge.observations.size() << ',' << edge.status;
            for (const auto &channel : edge.channels)
                edges << ',' << channel.reason;
            edges << '\n';
        }
        std::ofstream channels(root / "channels.csv"), observations(root / "observations.csv");
        channels << std::setprecision(17)
                 << "edge,source,target,channel,train,val,gain,bias,corr,median,p95,median_limit,p95_limit,status\n";
        observations << std::setprecision(17)
                     << "edge,validation,sx,sy,tx,ty,channel,source_mean,target_mean,source_raw,target_raw\n";
        for (std::size_t e = 0; e < result.edges.size(); ++e) {
            const auto &edge = result.edges[e];
            for (std::size_t c = 0; c < 3; ++c) {
                const auto &fit = edge.channels[c];
                channels << e << ',' << edge.source << ',' << edge.target << ',' << c << ',' << fit.training << ','
                         << fit.validation << ',' << fit.proposed_gain << ',' << fit.proposed_bias << ','
                         << fit.validation_correlation << ','
                         << (fit.fitted_source_to_target ? fit.validation_median_target : fit.validation_median_source)
                         << ',' << (fit.fitted_source_to_target ? fit.validation_p95_target : fit.validation_p95_source)
                         << ',' << fit.validation_median_limit << ',' << fit.validation_p95_limit << ',' << fit.reason
                         << '\n';
                for (const auto &s : edge.observations)
                    observations << e << ',' << s.validation << ',' << s.source.x << ',' << s.source.y << ','
                                 << s.target.x << ',' << s.target.y << ',' << c << ',' << s.source_mean[c] << ','
                                 << s.target_mean[c] << ',' << s.source_raw[c] << ',' << s.target_raw[c] << '\n';
            }
        }
        std::ofstream frames(root / "frames.csv");
        frames << std::setprecision(17)
               << "slot,physical,reference,gain_r,gain_g,gain_b,bias_r,bias_g,bias_b,native_clipped,introduced,"
                  "canonical_quantization,snr\n";
        for (std::size_t i = 0; i < result.frames.size(); ++i) {
            const auto &frame = result.frames[i];
            frames << i << ',' << order[i] + 1 << ',' << (result.supported && i == result.reference);
            for (auto value : frame.map.gain)
                frames << ',' << value;
            for (auto value : frame.map.bias)
                frames << ',' << value;
            frames << ',' << frame.native_clipped << ',' << frame.introduced_clipping << ','
                   << frame.canonical_quantization_sigma << ',' << frame.minimum_evidence_snr << '\n';
        }
        using namespace detail::raster;
        Canvas sheet(1800, 1880);
        sheet.rectangle(0, 0, 1800, 100, ink);
        sheet.text(24, 20, "SERIES PHOTOMETRY / OWN C++ / REAL RGB / NO FINAL PANORAMA", 3, white);
        sheet.text(24, 65,
                   result.supported ? "SUPPORTED COLOUR MAPS / GEOMETRY AND SEAMS REMAIN SEPARATE"
                                    : "REFUSED / NO ACCEPTED COLOUR MAPS",
                   2, white);
        sheet.text(24, 112, "ORIGINAL FRAMES / SHUFFLED INPUT", 2);
        sheet.text(24, 980, "CORRECTED NATIVE RGB / NOT A STITCHED PANORAMA", 2);
        for (std::size_t i = 0; i < images.size(); ++i) {
            const auto x = int(24 + (i % 3) * 592);
            const auto y = int(146 + (i / 3) * 410);
            sheet.text(x, y - 20, "F" + std::to_string(i) + " / " + storage[i], 2);
            sheet.fit(images[i], x, y, 568, 378, true);
            const auto after_y = int(1014 + (i / 3) * 410);
            if (result.supported) {
                auto corrected = images[i];
                for (std::size_t k = 0; k < corrected.pixels.size(); ++k) {
                    const auto channel = k % 3;
                    const double value =
                        result.frames[i].map.gain[channel] * srgb_to_linear(images[i].pixels[k] / 255.) +
                        result.frames[i].map.bias[channel];
                    corrected.pixels[k] = std::uint8_t(std::lround(255 * linear_to_srgb(std::clamp(value, 0., 1.))));
                }
                write_rgb_png(root / ("corrected-F" + std::to_string(i) + ".png"), corrected);
                sheet.text(
                    x, after_y - 20,
                    "F" + std::to_string(i) + (i == result.reference ? " / ORIGINAL REFERENCE" : " / SHARED GAUGE"), 2);
                sheet.fit(corrected, x, after_y, 568, 378, true);
            } else {
                sheet.rectangle(x, after_y, 568, 378, ink);
                sheet.text(x + 20, after_y + 170, "REFUSED / SEE EDGE EVIDENCE", 2, white);
            }
        }
        sheet.text(24, 1830, "PATCH-MEAN VALIDATION / ORIGINAL PIXELS / NO TRAINING / NO REFERENCE H INPUT", 2);
        sheet.save(root / "photometry-sheet.png");
        std::ofstream json(root / "metrics.json");
        json << "{\"geometry_supported\":" << (geometry.geometry_supported ? "true" : "false")
             << ",\"photometry_supported\":" << (result.supported ? "true" : "false") << ",\"status\":\""
             << result.status << "\",\"sampling_geometry\":\"" << result.sampling_geometry
             << "\",\"training_run\":false,\"reference_geometry_loaded\":false,"
                "\"final_panorama_written\":false,\"reference\":"
             << result.reference << "}\n";
        edges.flush();
        frames.flush();
        json.flush();
        channels.flush();
        observations.flush();
        if (!edges || !frames || !json || !channels || !observations)
            throw std::runtime_error("Cannot save series photometry probe");
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
