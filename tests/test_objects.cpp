#include "object_dataset.hpp"
#include "panorama/objects.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>

namespace {
using namespace panorama;
void require(bool v, const char *message) {
    if (!v)
        throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
    bool caught = false;
    try {
        f();
    } catch (const std::exception &) {
        caught = true;
    }
    require(caught, "Invalid object input accepted");
}
RgbImage image() {
    RgbImage out{80, 64, std::vector<std::uint8_t>(80 * 64 * 3)};
    for (std::size_t y = 0; y < 64; ++y)
        for (std::size_t x = 0; x < 80; ++x)
            for (std::size_t k = 0; k < 3; ++k)
                out.pixels[3 * (y * 80 + x) + k] = static_cast<std::uint8_t>((x * 11 + y * 7 + k * 51) % 256);
    return out;
}
void descriptor_test() {
    const auto im = image();
    const auto f = object_descriptor(im, {0, 0, 80, 64});
    require(f.size() == object_feature_count, "Wrong own HOG dimension");
    for (auto v : f)
        require(std::isfinite(v), "Nonfinite own HOG feature");
    auto mirrored = im;
    for (std::size_t y = 0; y < 64; ++y)
        for (std::size_t x = 0; x < 80; ++x)
            for (std::size_t k = 0; k < 3; ++k)
                mirrored.pixels[3 * (y * 80 + x) + k] = im.pixels[3 * (y * 80 + 79 - x) + k];
    const auto flip = object_descriptor(im, {0, 0, 80, 64}, true),
               expected = object_descriptor(mirrored, {0, 0, 80, 64});
    for (std::size_t i = 0; i < f.size(); ++i)
        require(std::abs(flip[i] - expected[i]) < 1e-5, "Flipped descriptor inconsistent with actual mirror");
    const RgbImage flat{80, 64, std::vector<std::uint8_t>(80 * 64 * 3, 80)};
    const auto zero = object_descriptor(flat, {0, 0, 80, 64});
    for (std::size_t i = 0; i < 7 * 7 * 36; ++i)
        require(zero[i] == 0, "Flat patch has invented HOG shape");
    rejects([&] { object_descriptor(im, {-1, 0, 80, 64}); });
    rejects([&] { object_descriptor(im, {0, 0, 0, 64}); });
}
void gradient_test() {
    auto m = initialize_object_network(4, 5, 3, 61);
    const std::array<float, 4> x{.3f, -.7f, .8f, .2f};
    ObjectGradient g;
    const auto loss = object_loss_gradient(m, x, 2, &g);
    require(std::isfinite(loss), "Nonfinite cross entropy");
    const auto check = [&](auto &weights, const auto &grad) {
        for (std::size_t i = 0; i < weights.size(); ++i) {
            const float old = weights[i], epsilon = .001f;
            weights[i] = old + epsilon;
            const auto a = object_loss_gradient(m, x, 2, nullptr);
            weights[i] = old - epsilon;
            const auto b = object_loss_gradient(m, x, 2, nullptr);
            weights[i] = old;
            const auto finite_difference = (a - b) / (2 * epsilon);
            require(std::abs(finite_difference - grad[i]) < .0003 + std::abs(finite_difference) * .003,
                    "Own backprop fails central finite-difference gradient check");
        }
    };
    check(m.weights1, g.weights1);
    check(m.bias1, g.bias1);
    check(m.weights2, g.weights2);
    check(m.bias2, g.bias2);
    const auto p = object_probabilities(m, x);
    require(std::abs(std::accumulate(p.begin(), p.end(), 0.) - 1) < 1e-6, "Softmax does not sum to one");
}
void learning_test() {
    const std::vector<ObjectExample> examples{{{-1, -1}, 0}, {{-1, 1}, 1}, {{1, -1}, 1}, {{1, 1}, 0}};
    auto m = initialize_object_network(2, 12, 2, 73), n = m;
    ObjectFitConfig c;
    c.epochs = 300;
    c.batch_size = 4;
    c.learning_rate = .05;
    const auto history = train_object_network(m, examples, c);
    train_object_network(n, examples, c);
    require(history.back().accuracy == 1 && history.back().loss < .02,
            "Own model cannot learn XOR from random initialization");
    require(m.weights1 == n.weights1 && m.weights2 == n.weights2, "Seeded own training is not repeatable");
    for (const auto &e : examples) {
        const auto p = object_probabilities(m, e.features);
        require(p[e.category] > .99, "Own training did not learn every XOR example");
    }
    rejects([&] {
        auto invalid = examples;
        invalid[0].category = 9;
        train_object_network(m, invalid, c);
    });
}
void boxes_test() {
    require(std::abs(object_iou({0, 0, 10, 10}, {5, 0, 15, 10}) - 1. / 3) < 1e-12, "Box IoU incorrect");
    const std::vector<ObjectDetection> d{
        {{0, 0, 20, 20}, 7, .9f}, {{1, 1, 21, 21}, 7, .8f}, {{0, 0, 20, 20}, 15, .7f}, {{50, 50, 60, 60}, 7, .6f}};
    const auto n = suppress_object_overlaps(d);
    require(n.size() == 3 && n[0].score == .9f && n[1].category == 15,
            "Class-aware object NMS removed another class or kept a duplicate");
    rejects([&] { object_iou({0, 0, 0, 0}, {0, 0, 1, 1}); });
}
void io_test() {
    const auto root =
        std::filesystem::temp_directory_path() /
        ("panorama-own-objects-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directory(root);
    const auto m = initialize_object_network(4, 5, 3, 71);
    write_object_network(root / "model.bin", m);
    const auto n = read_object_network(root / "model.bin");
    require(m.mean == n.mean && m.scale == n.scale && m.weights1 == n.weights1 && m.weights2 == n.weights2 &&
                m.bias1 == n.bias1 && m.bias2 == n.bias2,
            "Own model serialization not exact");
    std::ofstream xml(root / "annotation.xml");
    xml << "<annotation><size><width>80</width><height>64</height></size><object><name>car</name><difficult>0</"
           "difficult><truncated>1</truncated><bndbox><xmin>1</xmin><ymin>2</ymin><xmax>70</xmax><ymax>60</ymax></"
           "bndbox></object></annotation>";
    xml.close();
    const auto record = read_object_annotation(root / "annotation.xml", "000001");
    require(record.objects.size() == 1 && record.objects[0].category == 7 && record.objects[0].box.left == 0 &&
                record.objects[0].box.top == 1 && record.objects[0].box.right == 70 && record.objects[0].truncated,
            "VOC annotation interpretation incorrect");
    rejects([&] { read_object_annotation(root / "annotation.xml", "../evil"); });
    std::ofstream extra(root / "model.bin", std::ios::binary | std::ios::app);
    extra.put('x');
    extra.close();
    rejects([&] { read_object_network(root / "model.bin"); });
}
void proposals_test() {
    const auto im = image();
    const auto boxes = propose_object_boxes(im);
    require(boxes.size() > 10, "Object proposal generator empty");
    for (const auto b : boxes)
        require(b.left >= 0 && b.top >= 0 && b.right <= 80 && b.bottom <= 64 && b.right > b.left && b.bottom > b.top,
                "Object proposal outside image");
}
void mask_test() {
    RgbImage im{96, 80, std::vector<std::uint8_t>(96 * 80 * 3)};
    std::vector<std::uint8_t> truth(96 * 80);
    for (std::size_t y = 0; y < 80; ++y)
        for (std::size_t x = 0; x < 96; ++x) {
            const double dx = (double(x) - 48) / 25, dy = (double(y) - 40) / 20;
            const bool foreground = dx * dx + dy * dy <= 1;
            truth[y * 96 + x] = foreground;
            im.pixels[3 * (y * 96 + x)] = foreground ? 220 : 30;
            im.pixels[3 * (y * 96 + x) + 1] = foreground ? 40 : 60;
            im.pixels[3 * (y * 96 + x) + 2] = foreground ? 50 : 210;
        }
    const auto mask = refine_object_mask(im, {18, 16, 79, 65});
    require(mask.supported && mask.step == 1, "Known foreground object has no supported mask");
    std::size_t intersection = 0, united = 0;
    for (std::size_t y = 0; y < 80; ++y)
        for (std::size_t x = 0; x < 96; ++x) {
            bool predicted = false;
            if (x >= mask.origin_x && y >= mask.origin_y && x < mask.origin_x + mask.width &&
                y < mask.origin_y + mask.height)
                predicted = mask.foreground[(y - mask.origin_y) * mask.width + x - mask.origin_x];
            intersection += predicted && truth[y * 96 + x];
            united += predicted || truth[y * 96 + x];
        }
    require(double(intersection) / united > .98, "Own learned-colour mincut failed known curved foreground mask");
    for (std::size_t i = 0; i < mask.energy_before.size(); ++i)
        require(mask.energy_after[i] <= mask.energy_before[i] + 1e-5, "Mask cut energy increased");
    const RgbImage flat{30, 30, std::vector<std::uint8_t>(2700, 80)};
    require(!refine_object_mask(flat, {0, 0, 30, 30}).supported,
            "Unsupported full-frame mask claimed reliable foreground");
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc != 2)
            throw std::invalid_argument("Expected own-object test name");
        const std::string name = argv[1];
        if (name == "descriptor")
            descriptor_test();
        else if (name == "gradient")
            gradient_test();
        else if (name == "learning")
            learning_test();
        else if (name == "boxes")
            boxes_test();
        else if (name == "io")
            io_test();
        else if (name == "proposals")
            proposals_test();
        else if (name == "mask")
            mask_test();
        else
            throw std::invalid_argument("Unknown own-object test");
        std::cout << name << " passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
