#include "object_dataset.hpp"
#include "object_metrics.hpp"
#include "panorama/codecs.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <charconv>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
namespace {
using namespace panorama;
namespace fs = std::filesystem;
std::array<double, 4> plain(ObjectBox b) { return {b.left, b.top, b.right, b.bottom}; }
} // namespace
int main(int argc, char **argv) {
    try {
        object_reference::self_test();
        if (argc == 2 && std::string_view(argv[1]) == "--self-test")
            return 0;
        if (argc != 5 && argc != 6)
            throw std::invalid_argument(
                "Usage: panorama_verify_objects OWN_MODEL VOC2007 SPLIT NEW_OUTPUT [MAX_IMAGES]");
        const fs::path model = argv[1], root = fs::canonical(argv[2]), out = argv[4];
        const std::string_view split = argv[3];
        std::size_t limit = 0;
        if (argc == 6) {
            const std::string_view s = argv[5];
            const auto [p, e] = std::from_chars(s.data(), s.data() + s.size(), limit);
            if (e != std::errc{} || p != s.data() + s.size())
                throw std::invalid_argument("Invalid evaluation image limit");
        }
        if (fs::exists(out) && !fs::is_empty(out))
            throw std::invalid_argument("Own object evaluation output must be new or empty");
        fs::create_directories(out);
        const auto network = read_object_network(model);
        auto ids = read_object_split(root, split);
        if (limit && limit < ids.size())
            ids.resize(limit);
        std::vector<object_reference::Truth> truth;
        std::vector<object_reference::Prediction> predictions;
        std::ofstream csv(out / "predictions.csv");
        csv << std::setprecision(10) << "image,class,score,left,top,right,bottom\n";
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const auto record = read_object_annotation(root / "Annotations" / (ids[i] + ".xml"), ids[i]);
            const auto image = read_rgb8(root / "JPEGImages" / (ids[i] + ".jpg"), 8'000'000);
            for (const auto &o : record.objects)
                truth.push_back({i, o.category, plain(o.box), o.difficult});
            // Reference annotations are never arguments to detection.
            const auto detected = detect_objects(image, network, .05, 100);
            for (const auto &d : detected) {
                predictions.push_back({i, d.category, plain(d.box), d.score});
                csv << ids[i] << ',' << object_classes[d.category] << ',' << d.score << ',' << d.box.left << ','
                    << d.box.top << ',' << d.box.right << ',' << d.box.bottom << '\n';
            }
            if ((i + 1) % 10 == 0 || i + 1 == ids.size()) {
                csv.flush();
                std::cout << "full-image evaluation " << i + 1 << '/' << ids.size() << ", predictions "
                          << predictions.size() << std::endl;
            }
        }
        const auto scores = object_reference::evaluate(truth, predictions, object_classes.size());
        double map = 0, map11 = 0;
        std::size_t classes = 0;
        std::ofstream report(out / "classes.csv");
        report << "class,positives,tp,fp,recall,ap50,ap50_11point\n" << std::setprecision(10);
        for (std::size_t k = 1; k < scores.size(); ++k) {
            const auto &s = scores[k];
            if (s.positives) {
                map += s.ap;
                map11 += s.ap_11point;
                ++classes;
            }
            report << object_classes[k] << ',' << s.positives << ',' << s.true_positives << ',' << s.false_positives
                   << ',' << s.recall << ',' << s.ap << ',' << s.ap_11point << '\n';
        }
        std::ofstream json(out / "evaluation.json");
        json << std::setprecision(17)
             << "{\"metric\":\"full-image detection, class-aware one-to-one IoU>=0.5\",\"split\":\"" << split
             << "\",\"images\":" << ids.size() << ",\"classes_present\":" << classes
             << ",\"mean_ap50\":" << (classes ? map / classes : 0)
             << ",\"mean_ap50_voc2007_11point\":" << (classes ? map11 / classes : 0)
             << ",\"ground_truth_used_in_detection\":false,\"pretrained_weights\":false,\"model_sha256\":\""
             << verification::file_sha256(model) << "\"}\n";
        json.flush();
        if (!json)
            throw std::runtime_error("Cannot save own detection evaluation");
        std::cout << "full-image mAP50=" << (classes ? map / classes : 0) << " (not crop classification accuracy)\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "panorama_verify_objects: " << e.what() << '\n';
        return 1;
    }
}
