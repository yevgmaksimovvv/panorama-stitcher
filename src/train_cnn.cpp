#include "cnn_training.hpp"
#include "object_metrics.hpp"
#include "panorama/codecs.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace {
using namespace panorama;
namespace fs = std::filesystem;
std::size_t integer(std::string_view s) {
    std::size_t n = 0;
    const auto [p, e] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (e != std::errc{} || p != s.data() + s.size())
        throw std::invalid_argument("Invalid own CNN integer option");
    return n;
}
std::vector<ObjectRecord> records(const fs::path &root, std::string_view split, std::size_t limit,
                                  std::ofstream &manifest) {
    auto ids = read_object_split(root, split);
    if (limit && limit < ids.size())
        ids.resize(limit);
    std::vector<ObjectRecord> out;
    out.reserve(ids.size());
    for (const auto &id : ids) {
        const auto xml = root / "Annotations" / (id + ".xml"), photo = root / "JPEGImages" / (id + ".jpg");
        out.push_back(read_object_annotation(xml, id));
        manifest << split << ',' << id << ',' << verification::file_sha256(photo) << ','
                 << verification::file_sha256(xml) << '\n';
    }
    return out;
}
std::vector<CnnSample> batch_samples(const fs::path &root, const std::vector<ObjectRecord> &records,
                                     const std::vector<std::size_t> &order, std::size_t begin, std::size_t count,
                                     std::uint32_t size, std::size_t epoch, std::uint64_t seed) {
    std::vector<CnnSample> samples(count);
    std::vector<std::future<void>> workers;
    for (std::size_t worker = 0; worker < std::min(std::size_t(4), count); ++worker)
        workers.push_back(std::async(std::launch::async, [&, worker] {
            for (std::size_t i = worker; i < count; i += 4) {
                const auto index = order[(begin + i) % order.size()];
                const auto &record = records[index];
                const auto image = read_rgb8(root / "JPEGImages" / (record.id + ".jpg"), 8'000'000);
                if (image.width != record.width || image.height != record.height)
                    throw std::invalid_argument("Own CNN annotation/image dimensions differ");
                std::mt19937_64 rng(seed ^ (epoch * 0x9e3779b97f4a7c15ULL) ^ (index * 0xbf58476d1ce4e5b9ULL));
                samples[i] = prepare_cnn_sample(image, record.objects, size, &rng);
            }
        }));
    for (auto &worker : workers)
        worker.get();
    return samples;
}
double validation(GpuCompute &gpu, const CnnWeights &weights, const fs::path &root,
                  const std::vector<ObjectRecord> &records, const fs::path &out, std::size_t epoch) {
    CnnDetector network(gpu, weights, 1);
    auto input = gpu.array(std::size_t(weights.input_size) * weights.input_size * 3);
    std::vector<object_reference::Truth> truth;
    std::vector<object_reference::Prediction> predictions;
    for (std::size_t i = 0; i < records.size(); ++i) {
        const auto &record = records[i];
        const auto image = read_rgb8(root / "JPEGImages" / (record.id + ".jpg"), 8'000'000);
        const auto sample = prepare_cnn_sample(image, {}, weights.input_size);
        std::copy(sample.pixels.begin(), sample.pixels.end(), input.values().begin());
        const auto &head = network.forward(input);
        const auto detections = decode_cnn(head.values(), sample, weights, .01, 100);
        for (const auto &o : record.objects)
            truth.push_back({i, o.category, {o.box.left, o.box.top, o.box.right, o.box.bottom}, o.difficult});
        for (const auto &d : detections)
            predictions.push_back({i, d.category, {d.box.left, d.box.top, d.box.right, d.box.bottom}, d.score});
    }
    const auto scores = object_reference::evaluate(truth, predictions, 21);
    double map = 0;
    std::size_t classes = 0;
    std::ofstream csv(out / ("validation-epoch-" + std::to_string(epoch) + ".csv"));
    csv << "class,positives,tp,fp,recall,ap50\n";
    for (std::size_t k = 1; k < scores.size(); ++k) {
        const auto &s = scores[k];
        if (s.positives) {
            map += s.ap;
            ++classes;
        }
        csv << object_classes[k] << ',' << s.positives << ',' << s.true_positives << ',' << s.false_positives << ','
            << s.recall << ',' << s.ap << '\n';
    }
    csv.flush();
    if (!csv)
        throw std::runtime_error("Cannot write own CNN validation");
    return classes ? map / classes : 0;
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc < 3)
            throw std::invalid_argument("Usage: panorama_train_cnn VOC2007 NEW_OUTPUT [--epochs N] [--batch N] [--size "
                                        "N] [--val-images N] [--max-images N] [--warm-start OWN_MODEL]");
        const fs::path root = fs::canonical(argv[1]), out = fs::absolute(argv[2]);
        std::size_t epochs = 100, batch = 8, size = 320, val_count = 200, limit = 0;
        fs::path resume;
        const std::uint64_t seed = 0x636e6e6f776eULL;
        for (int i = 3; i < argc; ++i) {
            const std::string_view option = argv[i];
            if (i + 1 >= argc)
                throw std::invalid_argument("Missing own CNN option");
            const std::string_view value = argv[++i];
            if (option == "--warm-start") {
                resume = value;
                continue;
            }
            const auto n = integer(value);
            if (option == "--epochs")
                epochs = n;
            else if (option == "--batch")
                batch = n;
            else if (option == "--size")
                size = n;
            else if (option == "--val-images")
                val_count = n;
            else if (option == "--max-images")
                limit = n;
            else
                throw std::invalid_argument("Unknown own CNN option");
        }
        if (!epochs || epochs > 1000 || !batch || batch > 16 || size < 64 || size > 640 || size % 16 ||
            val_count > 2510 || limit > 2501)
            throw std::invalid_argument("Own CNN training budget exceeded");
        if (fs::exists(out) && !fs::is_empty(out))
            throw std::invalid_argument("Own CNN output must be new or empty");
        auto train_ids = read_object_split(root, "train"), val_ids = read_object_split(root, "val");
        std::sort(train_ids.begin(), train_ids.end());
        std::sort(val_ids.begin(), val_ids.end());
        std::vector<std::string> overlap;
        std::set_intersection(train_ids.begin(), train_ids.end(), val_ids.begin(), val_ids.end(),
                              std::back_inserter(overlap));
        if (!overlap.empty())
            throw std::invalid_argument("Own CNN training/validation identifiers overlap");
        GpuCompute gpu;
        std::cout << "Own CNN training on " << gpu.device_name() << ", no pretrained weights or ML framework\n"
                  << std::flush;
        cnn_loss_self_test();
        fs::create_directories(out);
        std::ofstream manifest(out / "inputs.csv");
        manifest << "split,id,image_sha256,annotation_sha256\n";
        const auto train = records(root, "train", limit, manifest), val = records(root, "val", val_count, manifest);
        manifest.flush();
        if (!manifest)
            throw std::runtime_error("Cannot write own CNN input manifest");
        auto config = resume.empty() ? initialize_cnn(static_cast<std::uint32_t>(size), seed) : read_cnn(resume);
        size = config.input_size;
        write_cnn(out/"initial.bin",config);
        const auto training_binary_hash=verification::file_sha256(fs::canonical(argv[0]));
        CnnDetector network(gpu, config, static_cast<std::uint32_t>(batch));
        auto input = gpu.array(batch * size * size * 3), gradient = gpu.array(batch * (size / 16) * (size / 16) * 125);
        std::vector<std::size_t> order(train.size());
        std::iota(order.begin(), order.end(), 0);
        std::mt19937_64 rng(seed);
        std::size_t steps = 0;
        double best = -1;
        std::ofstream log(out / "epochs.csv");
        log << "epoch,total,geometry,objectness,classification,positive_assignments,target_collisions,validation_ap50,"
               "seconds\n";
        for (std::size_t epoch = 0; epoch < epochs; ++epoch) {
            const auto start = std::chrono::steady_clock::now();
            std::shuffle(order.begin(), order.end(), rng);
            CnnLoss total;
            std::size_t batches = 0;
            auto prepare = [&](std::size_t begin) {
                return std::async(std::launch::async, [&, begin] {
                    return batch_samples(root, train, order, begin, batch, static_cast<std::uint32_t>(size), epoch,
                                         seed);
                });
            };
            auto pending = prepare(0);
            for (std::size_t begin = 0; begin < order.size(); begin += batch) {
                auto samples = pending.get();
                if (begin + batch < order.size())
                    pending = prepare(begin + batch);
                for (std::size_t n = 0; n < batch; ++n)
                    std::copy(samples[n].pixels.begin(), samples[n].pixels.end(),
                              input.values().begin() + static_cast<std::ptrdiff_t>(n * size * size * 3));
                const auto &head = network.forward(input);
                const auto loss = cnn_detection_loss(head.values(), samples, config, gradient.values());
                network.backward(gradient);
                const double cosine = .1 + .9 * .5 * (1 + std::cos(std::acos(-1.) * epoch / epochs)),
                             warmup = std::min(1., (steps + 1) / 200.);
                network.step(static_cast<float>(.003 * cosine * warmup));
                ++steps;
                ++batches;
                total.total += loss.total;
                total.geometry += loss.geometry;
                total.objectness += loss.objectness;
                total.classification += loss.classification;
                total.positives += loss.positives;
                total.collisions += loss.collisions;
                if (batches % 100 == 0)
                    std::cout << "epoch " << epoch + 1 << '/' << epochs << " batch " << batches << " loss "
                              << total.total / batches << std::endl;
            }
            const auto snapshot = network.snapshot();
            write_cnn(out / "latest.bin", snapshot);
            double map = -1;
            if (epoch == 0 || (epoch + 1) % 5 == 0 || epoch + 1 == epochs) {
                map = validation(gpu, snapshot, root, val, out, epoch + 1);
                if (map > best) {
                    best = map;
                    write_cnn(out / "best.bin", snapshot);
                }
            }
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            log << std::setprecision(10) << epoch + 1 << ',' << total.total / batches << ',' << total.geometry / batches
                << ',' << total.objectness / batches << ',' << total.classification / batches << ',' << total.positives
                << ',' << total.collisions << ',' << map << ',' << seconds << '\n';
            log.flush();
            if (!log)
                throw std::runtime_error("Cannot write own CNN progress");
            std::cout << "epoch " << epoch + 1 << " loss " << total.total / batches << " validation AP50 " << map
                      << " seconds " << seconds << std::endl;
            std::ofstream status(out / "training.json");
            status << std::setprecision(17)
                   << "{\"implementation\":\"own C++ CNN and Metal forward/backward kernels, momentum SGD, group "
                      "normalization\",\"pretrained_weights\":false,\"ml_framework\":false,\"device\":\""
                   << gpu.device_name() << "\",\"input_size\":" << size << ",\"batch\":" << batch
                   << ",\"epochs_completed\":" << epoch + 1 << ",\"epochs_requested\":" << epochs
                   << ",\"training_images\":" << train.size() << ",\"validation_images\":" << val.size()
                   << ",\"seed\":" << seed << ",\"best_validation_ap50\":" << best << ",\"training_executable_sha256\":\""<<training_binary_hash
                   <<"\",\"warm_started_from_own_model\":"<<(resume.empty()?"false":"true")<<",\"input_manifest_sha256\":\""
                   << verification::file_sha256(out / "inputs.csv") << "\",\"latest_model_sha256\":\""
                   << verification::file_sha256(out / "latest.bin") << "\"}\n";
        }
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "panorama_train_cnn: " << e.what() << '\n';
        return 2;
    }
}
