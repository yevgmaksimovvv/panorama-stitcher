#include "object_dataset.hpp"
#include "panorama/codecs.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
using namespace panorama;
namespace fs = std::filesystem;
std::size_t integer(std::string_view s) {
    std::size_t n = 0;
    const auto [p, e] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (e != std::errc{} || p != s.data() + s.size())
        throw std::invalid_argument("Invalid own-training integer");
    return n;
}
std::vector<ObjectExample> examples(const fs::path &root, std::string_view split, std::size_t limit,
                                    std::size_t negatives, bool augment, std::ofstream &manifest) {
    auto ids = read_object_split(root, split);
    if (limit && limit < ids.size())
        ids.resize(limit);
    std::vector<ObjectExample> out;
    out.reserve(ids.size() * 12);
    std::mt19937_64 rng(augment ? 7183 : 4911);
    const auto random = [&] { return double(rng() >> 11) / 9007199254740992.; };
    for (std::size_t index = 0; index < ids.size(); ++index) {
        const auto &id = ids[index];
        const auto xml = root / "Annotations" / (id + ".xml"), photo = root / "JPEGImages" / (id + ".jpg");
        const auto record = read_object_annotation(xml, id);
        const auto image = read_rgb8(photo, 8'000'000);
        if (image.width != record.width || image.height != record.height)
            throw std::invalid_argument("VOC annotation/image dimensions differ");
        manifest << split << ',' << id << ',' << verification::file_sha256(photo) << ','
                 << verification::file_sha256(xml) << '\n';
        for (const auto &object : record.objects) {
            const auto b = object.box;
            if (object.difficult || b.right - b.left < 12 || b.bottom - b.top < 12)
                continue;
            out.push_back({object_descriptor(image, b), object.category});
            if (augment) {
                out.push_back({object_descriptor(image, b, true, .8 + .4 * random()), object.category});
                const double dx = (random() - .5) * .08 * (b.right - b.left),
                             dy = (random() - .5) * .08 * (b.bottom - b.top);
                const ObjectBox shifted{std::clamp(b.left + dx, 0.0, double(image.width - 1)),
                                        std::clamp(b.top + dy, 0.0, double(image.height - 1)),
                                        std::clamp(b.right + dx, 1.0, double(image.width)),
                                        std::clamp(b.bottom + dy, 1.0, double(image.height))};
                out.push_back({object_descriptor(image, shifted, random() < .5, .8 + .4 * random()), object.category});
            }
        }
        std::size_t added = 0;
        for (std::size_t trial = 0; trial < negatives * 100 && added < negatives; ++trial) {
            const double width = std::exp(std::log(12.) + random() * std::log(image.width / 12.)),
                         height = std::exp(std::log(12.) + random() * std::log(image.height / 12.));
            const double x = random() * (image.width - width), y = random() * (image.height - height);
            const ObjectBox box{x, y, x + width, y + height};
            double overlap = 0;
            for (const auto &object : record.objects)
                overlap = std::max(overlap, object_iou(box, object.box));
            if (overlap > .2)
                continue;
            out.push_back({object_descriptor(image, box), 0});
            ++added;
        }
        if ((index + 1) % 100 == 0 || index + 1 == ids.size())
            std::cout << split << " features " << index + 1 << '/' << ids.size() << ", examples " << out.size()
                      << std::endl;
    }
    return out;
}
void write_cache(const fs::path &path, const std::vector<ObjectExample> &data) {
    std::ofstream out(path, std::ios::binary);
    const std::uint64_t n = data.size(), d = object_feature_count;
    out.write("PNFEA001", 8);
    out.write(reinterpret_cast<const char *>(&n), sizeof(n));
    out.write(reinterpret_cast<const char *>(&d), sizeof(d));
    for (const auto &e : data) {
        out.write(reinterpret_cast<const char *>(&e.category), sizeof(e.category));
        out.write(reinterpret_cast<const char *>(e.features.data()),
                  static_cast<std::streamsize>(e.features.size() * sizeof(float)));
    }
    out.flush();
    if (!out)
        throw std::runtime_error("Cannot save local own-training feature cache");
}
std::vector<ObjectExample> read_cache(const fs::path &path) {
    std::ifstream in(path, std::ios::binary);
    std::array<char, 8> magic{};
    std::uint64_t n = 0, d = 0;
    in.read(magic.data(), 8);
    in.read(reinterpret_cast<char *>(&n), 8);
    in.read(reinterpret_cast<char *>(&d), 8);
    if (!in || std::string_view(magic.data(), 8) != "PNFEA001" || !n || n > 200000 || d != object_feature_count ||
        fs::file_size(path) != 24 + n * (4 + 4 * d))
        throw std::invalid_argument("Invalid local own-feature cache");
    std::vector<ObjectExample> data;
    data.reserve(static_cast<std::size_t>(n));
    for (std::size_t i = 0; i < n; ++i) {
        ObjectExample e;
        e.features.resize(object_feature_count);
        in.read(reinterpret_cast<char *>(&e.category), 4);
        in.read(reinterpret_cast<char *>(e.features.data()), static_cast<std::streamsize>(4 * d));
        if (!in || e.category >= object_classes.size())
            throw std::invalid_argument("Truncated/invalid own-feature cache");
        data.push_back(std::move(e));
    }
    return data;
}
std::vector<ObjectExample> mine_negatives(const fs::path &root, const ObjectNetwork &network, std::size_t limit,
                                          std::ofstream &manifest) {
    auto ids = read_object_split(root, "train");
    if (limit && limit < ids.size())
        ids.resize(limit);
    std::vector<ObjectExample> out;
    std::mt19937_64 rng(718533);
    const auto random = [&] { return double(rng() >> 11) / 9007199254740992.; };
    for (std::size_t index = 0; index < ids.size(); ++index) {
        const auto &id = ids[index];
        const auto xml = root / "Annotations" / (id + ".xml"), photo = root / "JPEGImages" / (id + ".jpg");
        const auto record = read_object_annotation(xml, id);
        const auto image = read_rgb8(photo, 8'000'000);
        manifest << "hard-negative-train," << id << ',' << verification::file_sha256(photo) << ','
                 << verification::file_sha256(xml) << '\n';
        struct Candidate {
            float score;
            ObjectExample example;
        };
        std::vector<Candidate> candidates;
        for (int trial = 0; trial < 80; ++trial) {
            const double width = std::exp(std::log(12.) + random() * std::log(image.width / 12.)),
                         height = std::exp(std::log(12.) + random() * std::log(image.height / 12.));
            const double x = random() * (image.width - width), y = random() * (image.height - height);
            const ObjectBox b{x, y, x + width, y + height};
            double overlap = 0;
            for (const auto &o : record.objects)
                overlap = std::max(overlap, object_iou(b, o.box));
            if (overlap > .2)
                continue;
            auto features = object_descriptor(image, b);
            const auto p = object_probabilities(network, features);
            const float score = *std::max_element(p.begin() + 1, p.end());
            candidates.push_back({score, {std::move(features), 0}});
        }
        std::stable_sort(candidates.begin(), candidates.end(),
                         [](const auto &a, const auto &b) { return a.score > b.score; });
        for (std::size_t i = 0; i < std::min(std::size_t(8), candidates.size()); ++i)
            out.push_back(std::move(candidates[i].example));
        if ((index + 1) % 100 == 0 || index + 1 == ids.size())
            std::cout << "hard negatives " << index + 1 << '/' << ids.size() << ", selected " << out.size()
                      << std::endl;
    }
    return out;
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc < 3)
            throw std::invalid_argument("Usage: panorama_train_objects VOC2007 NEW_OUTPUT [--epochs N] [--hidden N] "
                                        "[--max-images N] [--negatives N]");
        const fs::path root = fs::canonical(argv[1]), output = fs::absolute(argv[2]);
        ObjectFitConfig config;
        std::size_t hidden = 96, limit = 0, negatives = 6;
        fs::path cache, warm_start;
        bool mine = false;
        for (int i = 3; i < argc; ++i) {
            const std::string_view option = argv[i];
            if (option == "--mine") {
                mine = true;
                continue;
            }
            if (i + 1 >= argc)
                throw std::invalid_argument("Missing own-training option value");
            const std::string_view value = argv[++i];
            if (option == "--cache") {
                cache = value;
                continue;
            }
            if (option == "--warm-start") {
                warm_start = value;
                continue;
            }
            if (option == "--rate" || option == "--decay") {
                double setting = 0;
                const auto [p, e] = std::from_chars(value.data(), value.data() + value.size(), setting);
                if (e != std::errc{} || p != value.data() + value.size())
                    throw std::invalid_argument("Invalid own-training float option");
                if (option == "--rate")
                    config.learning_rate = setting;
                else
                    config.weight_decay = setting;
                continue;
            }
            const auto n = integer(value);
            if (option == "--epochs")
                config.epochs = n;
            else if (option == "--hidden")
                hidden = n;
            else if (option == "--max-images")
                limit = n;
            else if (option == "--negatives")
                negatives = n;
            else
                throw std::invalid_argument("Unknown own-training option");
        }
        if (negatives > 30 || limit > 100000)
            throw std::invalid_argument("Own-training sample budget exceeded");
        if (mine && warm_start.empty())
            throw std::invalid_argument("Hard-negative mining requires an own warm-start model");
        if (fs::exists(output) && !fs::is_empty(output))
            throw std::invalid_argument("Own-training output must be new or empty");
        auto training_ids = read_object_split(root, "train"), validation_ids = read_object_split(root, "val");
        std::sort(training_ids.begin(), training_ids.end());
        std::sort(validation_ids.begin(), validation_ids.end());
        std::vector<std::string> overlap;
        std::set_intersection(training_ids.begin(), training_ids.end(), validation_ids.begin(), validation_ids.end(),
                              std::back_inserter(overlap));
        if (!overlap.empty())
            throw std::invalid_argument("Training and validation image identifiers overlap");
        fs::create_directories(output);
        std::ofstream manifest(output / "inputs.csv");
        manifest << "split,id,image_sha256,annotation_sha256\n";
        auto train = cache.empty() ? examples(root, "train", limit, negatives, true, manifest)
                                   : read_cache(cache / "train-features.bin");
        auto val = cache.empty() ? examples(root, "val", limit, negatives, false, manifest)
                                 : read_cache(cache / "val-features.bin");
        auto network = warm_start.empty()
                           ? initialize_object_network(object_feature_count, hidden, object_classes.size(), config.seed)
                           : read_object_network(warm_start);
        if (network.inputs != object_feature_count || network.classes != object_classes.size())
            throw std::invalid_argument("Own warm-start model is incompatible");
        hidden = network.hidden;
        if (!cache.empty()) {
            std::ifstream base(cache / "inputs.csv");
            if (!base)
                throw std::runtime_error("Cached training provenance missing");
            std::string line;
            std::getline(base, line);
            while (std::getline(base, line))
                manifest << line << '\n';
        }
        if (!warm_start.empty())
            config.fit_normalization = false;
        if (mine) {
            auto hard = mine_negatives(root, network, limit, manifest);
            train.insert(train.end(), std::make_move_iterator(hard.begin()), std::make_move_iterator(hard.end()));
        }
        manifest.flush();
        if (!manifest)
            throw std::runtime_error("Cannot save own-training provenance");
        write_cache(output / "train-features.bin", train);
        write_cache(output / "val-features.bin", val);
        std::ofstream csv(output / "epochs.csv");
        csv << "epoch,training_loss,training_accuracy,cropped_validation_accuracy,cropped_validation_macro_recall\n";
        double best = -1, best_accuracy = 0;
        const auto history = train_object_network(network, train, config, [&](const ObjectEpoch &epoch) {
            const auto evaluation = evaluate_object_network(network, val);
            const double accuracy = evaluation.accuracy;
            csv << std::setprecision(10) << epoch.epoch << ',' << epoch.loss << ',' << epoch.accuracy << ',' << accuracy
                << ',' << evaluation.macro_recall << '\n';
            csv.flush();
            std::cout << "epoch " << epoch.epoch << '/' << config.epochs << " loss " << epoch.loss << " train "
                      << epoch.accuracy << " crop-val " << accuracy << " macro-recall " << evaluation.macro_recall
                      << std::endl;
            write_object_network(output / "latest.bin", network);
            if (evaluation.macro_recall > best) {
                best = evaluation.macro_recall;
                best_accuracy = accuracy;
                write_object_network(output / "best.bin", network);
                std::ofstream by_class(output / "best-crop-validation.csv");
                by_class << "class,correct,total\n";
                for (std::size_t k = 0; k < evaluation.counts.size(); ++k)
                    by_class << object_classes[k] << ',' << evaluation.hits[k] << ',' << evaluation.counts[k] << '\n';
                std::ofstream confusion(output / "best-confusion.csv");
                confusion << "actual,predicted,count\n";
                for (std::size_t a = 0; a < network.classes; ++a)
                    for (std::size_t b = 0; b < network.classes; ++b)
                        confusion << object_classes[a] << ',' << object_classes[b] << ','
                                  << evaluation.confusion[a * network.classes + b] << '\n';
            }
        });
        std::ofstream json(output / "training.json");
        json << std::setprecision(17)
             << "{\"implementation\":\"own C++ HOG-colour MLP/backprop/momentum "
                "SGD\",\"pretrained_weights\":false,\"python_ml_frameworks\":false,\"train_split\":\"VOC2007 "
                "train\",\"validation_split\":\"VOC2007 val\",\"limited_images_per_split\":"
             << limit << ",\"training_examples\":" << train.size() << ",\"validation_examples\":" << val.size()
             << ",\"epochs\":" << history.size() << ",\"hidden\":" << hidden << ",\"seed\":" << config.seed
             << ",\"best_cropped_validation_accuracy\":" << best_accuracy
             << ",\"best_cropped_validation_macro_recall\":" << best
             << ",\"NOT_detection_average_precision\":true,\"input_manifest_sha256\":\""
             << verification::file_sha256(output / "inputs.csv") << "\",\"best_model_sha256\":\""
             << verification::file_sha256(output / "best.bin") << "\"}\n";
        json.flush();
        if (!json)
            throw std::runtime_error("Cannot save own-training report");
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "panorama_train_objects: " << e.what() << '\n';
        return 2;
    }
}
