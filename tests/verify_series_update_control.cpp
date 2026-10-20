#include "panorama/codecs.hpp"
#include "series_update_evidence.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
int main(int argc, char **argv) {
    using namespace panorama;
    namespace fs = std::filesystem;
    try {
        if (argc != 3)
            throw std::invalid_argument("Usage: panorama_verify_series_update_control COFFEE_PNG OUTPUT");
        if (verification::file_sha256(argv[1]) != SERIES_CONTROL_COFFEE_SHA)
            throw std::runtime_error("Controlled real-photo fixture hash changed");
        const auto original = read_rgb8(argv[1]);
        if (original.width < 544 || original.height < 360)
            throw std::runtime_error("Controlled real-photo dimensions changed");
        const auto output =
            fs::path(argv[2]) / ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(output);
        std::vector<RgbImage> images;
        std::vector<SeriesFrame> frames;
        std::vector<Homography> before, after;
        for (std::size_t i = 0; i < 5; ++i) {
            RgbImage crop{384, 320, std::vector<std::uint8_t>(384 * 320 * 3)};
            for (std::size_t y = 0; y < crop.height; ++y)
                std::copy_n(original.pixels.begin() + 3 * ((y + 40) * original.width + 40 * i), 3 * crop.width,
                            crop.pixels.begin() + 3 * y * crop.width);
            images.push_back(std::move(crop));
            frames.push_back({384, 320});
            before.push_back({1, 0, 40. * i + .3 * i, 0, 1, 0, 0, 0, 1});
            after.push_back({1, 0, 40. * i, 0, 1, 0, 0, 0, 1});
            write_rgb_png(output / ("F" + std::to_string(i) + ".png"), images.back());
        }
        std::vector<SeriesEdge> edges;
        for (std::size_t a = 0; a < 5; ++a)
            for (std::size_t b = a + 1; b < 5; ++b) {
                SeriesEdge e;
                e.source = a;
                e.target = b;
                e.mandatory_pair_gates_passed = true;
                const double delta = 40 * (b - a);
                for (double y = 40; y <= 280; y += 48)
                    for (double x = delta + 24; x <= 360; x += 32)
                        e.claims.push_back({{{x, y}, {x - delta, y}}, 1});
                edges.push_back(std::move(e));
            }
        const std::vector<std::uint8_t> eligible(edges.size(), 1);
        SeriesGraph graph;
        graph.eligible_edges = eligible;
        SeriesPoseHypothesis a, b;
        a.to_reference = before;
        b.to_reference = after;
        graph.hypotheses = {a, b};
        const auto evidence = evaluate_series_images(images, edges, graph);
        const auto guard = assess_series_update(frames, edges, eligible, eligible, before, after, evidence);
        verification::save_series_update_evidence(output, images, edges, evidence, guard);
        std::ofstream report(output / "verification.json");
        report << "{\"kind\":\"controlled_crops_of_real_photo\",\"independent_captures\":false,\"estimator_recovery_"
                  "test\":false,\"guard_adoptable\":"
               << (guard.adoptable_update ? "true" : "false")
               << ",\"frames\":5,\"pairs\":10,\"known_maximum_pose_correction_px\":1.2,\"final_panorama_written\":"
                  "false,\"training_run\":false}\n";
        report.flush();
        if (!report)
            throw std::runtime_error("Cannot save real-photo controlled verification");
        std::cout << output << " " << guard.status << std::endl;
        if (!guard.adoptable_update || !guard.safe_update)
            throw std::runtime_error("Known beneficial real-photo correction was rejected");
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
