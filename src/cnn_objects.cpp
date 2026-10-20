#include "cnn_training.hpp"
#include "panorama/codecs.hpp"
#include "panorama/object_visualization.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <charconv>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
int main(int argc, char **argv) {
    try {
        using namespace panorama;
        namespace fs = std::filesystem;
        if (argc < 4)
            throw std::invalid_argument(
                "Usage: panorama_cnn_objects OWN_MODEL INPUT.png NEW_OUTPUT [--score VALUE] [--no-masks]");
        double threshold = .25;
        bool masks_enabled = true;
        for (int i = 4; i < argc; ++i) {
            const std::string_view option = argv[i];
            if (option == "--no-masks") {
                masks_enabled = false;
                continue;
            }
            if (option != "--score" || i + 1 >= argc)
                throw std::invalid_argument("Unknown own CNN inference option");
            const std::string_view value = argv[++i];
            const auto [p, e] = std::from_chars(value.data(), value.data() + value.size(), threshold);
            if (e != std::errc{} || p != value.data() + value.size())
                throw std::invalid_argument("Invalid own CNN threshold");
        }
        const fs::path output = argv[3];
        if (fs::exists(output) && !fs::is_empty(output))
            throw std::invalid_argument("Own CNN inference output must be new or empty");
        const auto model = read_cnn(argv[1]);
        const auto image = read_rgb8(argv[2], 8'000'000);
        GpuCompute gpu;
        CnnDetector network(gpu, model, 1);
        auto input = gpu.array(std::size_t(model.input_size) * model.input_size * 3);
        const auto sample = prepare_cnn_sample(image, {}, model.input_size);
        std::copy(sample.pixels.begin(), sample.pixels.end(), input.values().begin());
        const auto &head = network.forward(input);
        const auto detected = decode_cnn(head.values(), sample, model, threshold, 100);
        fs::create_directories(output);
        std::vector<ObjectMask> masks;
        std::ofstream csv(output / "objects.csv");
        csv << std::setprecision(10)
            << "id,class,score,left,top,right,bottom,mask_supported,mask_analysis_pixels,mask_step\n";
        std::size_t supported = 0;
        for (std::size_t i = 0; i < detected.size(); ++i) {
            const auto &d = detected[i];
            ObjectMask mask;
            if (masks_enabled && d.box.right - d.box.left >= 4 && d.box.bottom - d.box.top >= 4)
                mask = refine_object_mask(image, d.box);
            supported += mask.supported;
            if (mask.supported) {
                const auto coverage = object_mask_coverage(image, mask);
                write_rgb_png(output / ("mask-" + std::to_string(i + 1) + ".png"), coverage);
                write_coverage_png(output / ("object-" + std::to_string(i + 1) + ".png"), image, coverage);
            }
            csv << i + 1 << ',' << object_classes[d.category] << ',' << d.score << ',' << d.box.left << ',' << d.box.top
                << ',' << d.box.right << ',' << d.box.bottom << ',' << mask.supported << ',' << mask.foreground_pixels
                << ',' << mask.step << '\n';
            masks.push_back(std::move(mask));
            std::cout << i + 1 << ' ' << object_classes[d.category] << " score " << d.score << " mask "
                      << masks.back().supported << '\n';
        }
        csv.flush();
        if (!csv)
            throw std::runtime_error("Cannot export own CNN detections");
        write_rgb_png(output / "objects.png", object_overlay(image, detected, masks));
        std::ofstream json(output / "inference.json");
        json << std::setprecision(17)
             << "{\"implementation\":\"own C++ CNN kernels, own learned-colour mincut "
                "masks\",\"pretrained_weights\":false,\"ground_truth_input\":false,\"input_sha256\":\""
             << verification::file_sha256(argv[2]) << "\",\"model_sha256\":\"" << verification::file_sha256(argv[1])
             << "\",\"score_threshold\":" << threshold
             << ",\"score_is_calibrated_probability\":false,\"objects\":" << detected.size()
             << ",\"supported_masks\":" << supported << ",\"mask_is_ground_truth\":false}\n";
        json.flush();
        if (!json)
            throw std::runtime_error("Cannot export own CNN inference metadata");
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "panorama_cnn_objects: " << e.what() << '\n';
        return 2;
    }
}
