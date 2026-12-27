#include "panorama/series_graph.hpp"
#include "panorama/spherical_view_manifest.hpp"
#include <stb_image.h>
#include <chrono>
#include <iostream>
#include <mutex>
#include <set>
#include <stdexcept>
#include <sys/resource.h>

using namespace panorama;
using Clock = std::chrono::steady_clock;
using Seconds = std::chrono::duration<double>;

struct Volume {
    std::size_t sets = 0, groups = 0, detections = 0, descriptors = 0, bytes = 0, reserved = 0;

    template <class T> void count(const std::vector<T> &v) {
        bytes += v.size() * sizeof(T);
        reserved += v.capacity() * sizeof(T);
    }
    void add(const OrientedFeatures &f) {
        ++sets;
        groups += f.groups.size();
        detections += f.detections.size();
        descriptors += f.descriptors.size();
        count(f.groups);
        count(f.detections);
        count(f.descriptors);
        count(f.rejected);
        count(f.pyramid);
    }
};

std::ostream &operator<<(std::ostream &out, const Volume &v) {
    return out << "{\"sets\":" << v.sets << ",\"groups\":" << v.groups
               << ",\"detections\":" << v.detections << ",\"descriptors\":" << v.descriptors
               << ",\"size_bytes\":" << v.bytes << ",\"capacity_bytes\":" << v.reserved << '}';
}

#ifdef COUNT_EXTRACTIONS
// Only the counter build links a separate copy of oriented_matching.cpp with
// the extractor renamed. Calls from the unmodified archive reach this wrapper.
namespace panorama {
OrientedFeatures original_extract(const FloatImage &, const OrientedConfig &);
static Volume base, richer;
static double extraction_seconds;
static std::mutex counters;

OrientedFeatures extract_oriented_features(const FloatImage &image, const OrientedConfig &config) {
    const auto start = Clock::now();
    auto features = original_extract(image, config);
    const auto duration = Seconds(Clock::now() - start).count();
    static const auto defaults = default_series_pair_config();
    const auto limit = config.maximum_detections;
    if (limit != defaults.base.features.maximum_detections && limit != defaults.richer_detections)
        throw std::runtime_error("Unrecognized feature profile");
    std::lock_guard lock(counters);
    (limit == defaults.richer_detections ? richer : base).add(features);
    extraction_seconds += duration;
    return features;
}
} // namespace panorama
#endif

// Overlapping windows on a reproducible synthetic texture. No image files.
std::vector<RgbImage> fixture(std::size_t frames) {
    constexpr std::size_t w = 96, h = 72;
    std::vector<RgbImage> images;
    for (std::size_t i = 0; i < frames; ++i) {
        RgbImage image{w, h, std::vector<std::uint8_t>(3 * w * h)};
        for (std::size_t y = 0; y < h; ++y)
            for (std::size_t x = 0; x < w; ++x) {
                std::uint32_t t = (x + 12 * i) + 769 * y;
                t = (t ^ (t >> 8)) * 0x9e3779b9u;
                t = (t ^ (t >> 16)) * 0x85ebca6bu;
                for (std::size_t c = 0; c < 3; ++c)
                    image.pixels[3 * (y * w + x) + c] = t >> 24;
            }
        images.push_back(std::move(image));
    }
    return images;
}

int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    const std::string_view arg(argv[1]);
    if (std::filesystem::is_directory(argv[1]) && arg != "5" && arg != "15") {
        try {
            const auto view = read_spherical_view_manifest(argv[1]);
            std::cout << view.inferred_mask.size() << ' ' << view.transition_mask.size();
            return 0;
        } catch (const std::exception &error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    if (arg != "5" && arg != "15") {
        int w, h, channels;
        auto *data = stbi_load(argv[1], &w, &h, &channels, 0);
        if (!data)
            return 1;
        std::cout.write(reinterpret_cast<const char *>(data), std::size_t(w) * h * channels);
        stbi_image_free(data);
        return !std::cout;
    }

    const auto images = fixture(arg == "5" ? 5 : 15);
    const auto start = Clock::now();
    auto pairs_done = start;
    const auto result = align_series_geometry(images, {}, default_series_pair_config(),
        [&](auto done, auto total, const SeriesEdge &) {
            if (done == total)
                pairs_done = Clock::now();
        });
    const auto finish = Clock::now();
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage))
        return 1;
#ifdef __APPLE__
    const auto peak = usage.ru_maxrss;
#elif defined(__linux__)
    const auto peak = usage.ru_maxrss * 1024L;
#else
#error "Define RSS units for this platform"
#endif
    // A logical occurrence need not own separate buffers. All five vectors
    // belong to the same immutable snapshot, alive throughout this traversal.
    Volume stored, unique;
    std::set<const OrientedFeatures *> seen;
    std::set<const void *> buffers;
    const auto retain = [&](const OrientedFeatures &features) {
        stored.add(features);
        if (!seen.insert(&features).second)
            return;
        const auto check = [&](const auto &v) {
            if (v.capacity() && !buffers.insert(v.data()).second)
                throw std::logic_error("Distinct snapshots share vector storage");
        };
        check(features.groups);
        check(features.detections);
        check(features.descriptors);
        check(features.rejected);
        check(features.pyramid);
        unique.add(features);
    };
    std::cout << "{\"pairs\":" << result.pairs.size() << ",\"graph\":\"" << result.graph.status
              << "\",\"model_samples\":" << result.total_model_samples << ",\"pair_decisions\":[";
    bool first = true;
    for (const auto &pair : result.pairs) {
        for (const auto &attempt : pair.attempts) {
            retain(attempt.alignment.left);
            retain(attempt.alignment.right);
        }
        std::cout << (first ? "" : ",") << "[\"" << pair.status << "\"," << pair.selected_attempt
                  << "," << pair.attempts.size() << ",\"" << pair.stop_reason << "\"]";
        first = false;
    }
    std::cout << "],\"stored\":" << stored << ",\"unique\":" << unique
              << ",\"unique_arrays\":" << buffers.size()
              << ",\"timings\":{\"pairs_s\":" << Seconds(pairs_done - start).count()
              << ",\"graph_s\":" << Seconds(finish - pairs_done).count()
              << ",\"total_s\":" << Seconds(finish - start).count() << ",\"rss_bytes\":" << peak;
#ifdef COUNT_EXTRACTIONS
    if (!base.sets)
        throw std::runtime_error("Extractor was not intercepted");
    std::cout << ",\"extraction_s\":" << extraction_seconds << "},\"base\":" << base
              << ",\"richer\":" << richer;
#else
    std::cout << "}";
#endif
    std::cout << "}\n";
    return 0;
}
