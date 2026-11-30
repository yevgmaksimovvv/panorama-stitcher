#include "panorama/codecs.hpp"
#include "panorama/resampling.hpp"
#include <algorithm>
#include <charconv>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {
std::string csv_quote(const std::string &value) {
    std::string out = "\"";
    for (const auto c : value) {
        out += c;
        if (c == '\"')
            out += c;
    }
    return out + '\"';
}
} // namespace
int main(int argc, char **argv) {
    namespace fs = std::filesystem;
    using namespace panorama;
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << "Usage: panorama_prepare_images NEW_OUTPUT MAX_WORK_PIXELS INPUT1 [up to 15 inputs]\n"
                      << "Working analysis copies only; originals are not overwritten. sources.csv records native "
                         "coordinate conversion.\n";
            return 0;
        }
        if (argc < 4 || argc > 18)
            throw std::invalid_argument(
                "Usage: panorama_prepare_images NEW_OUTPUT MAX_WORK_PIXELS INPUT1 [up to 15 inputs]");
        std::size_t maximum = 0;
        const std::string_view text(argv[2]);
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), maximum);
        if (error != std::errc{} || end != text.data() + text.size() || !maximum || maximum > 8000000)
            throw std::invalid_argument("Invalid working-image pixel budget");
        const auto output = fs::weakly_canonical(fs::path(argv[1]));
        if (fs::exists(output) && (!fs::is_directory(output) || !fs::is_empty(output)))
            throw std::invalid_argument("Preparation output must be new or empty");
        std::vector<fs::path> inputs;
        for (int i = 3; i < argc; ++i) {
            const auto input = fs::canonical(fs::path(argv[i]));
            if (input.parent_path() == output)
                throw std::invalid_argument("Working output cannot replace original images");
            if (std::find(inputs.begin(), inputs.end(), input) != inputs.end())
                throw std::invalid_argument("Duplicate original image path");
            inputs.push_back(input);
        }
        fs::create_directories(output);
        std::ofstream manifest(output / "sources.csv.pending");
        manifest << std::setprecision(17)
                 << "index,original_path,original_width,original_height,working_path,working_width,working_height,h0,"
                    "h1,h2,h3,h4,h5,h6,h7,h8\n";
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const auto original = read_rgb8(inputs[i], maximum_resampling_source_pixels);
            const auto prepared = prepare_working_rgb(original, maximum);
            const auto name = "F" + std::to_string(i) + ".png";
            write_rgb_png(output / name, prepared.image);
            manifest << i << ',' << csv_quote(inputs[i].string()) << ',' << prepared.original_width << ','
                     << prepared.original_height << ',' << name << ',' << prepared.image.width << ','
                     << prepared.image.height;
            for (const auto v : prepared.original_to_working)
                manifest << ',' << v;
            manifest << '\n';
            std::cout << i << " original " << prepared.original_width << 'x' << prepared.original_height << " working "
                      << prepared.image.width << 'x' << prepared.image.height << '\n';
        }
        manifest.close();
        if (!manifest)
            throw std::runtime_error("Cannot commit working-image coordinate metadata");
        fs::rename(output / "sources.csv.pending", output / "sources.csv");
    } catch (const std::exception &e) {
        std::cerr << "panorama_prepare_images: " << e.what() << '\n';
        return 2;
    }
}
