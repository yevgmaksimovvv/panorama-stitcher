#include "object_metrics.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace object_reference {
namespace {
double overlap(const std::array<double, 4> &a, const std::array<double, 4> &b) {
    const auto intersection = std::max(0., std::min(a[2], b[2]) - std::max(a[0], b[0])) *
                              std::max(0., std::min(a[3], b[3]) - std::max(a[1], b[1]));
    return intersection / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection);
}
void validate(const std::array<double, 4> &b) {
    for (auto v : b)
        if (!std::isfinite(v))
            throw std::invalid_argument("Nonfinite metric box");
    if (b[2] <= b[0] || b[3] <= b[1])
        throw std::invalid_argument("Invalid metric box");
}
} // namespace
std::vector<CategoryScore> evaluate(std::span<const Truth> truth, std::span<const Prediction> predictions,
                                    std::size_t classes, double threshold) {
    if (!classes || classes > 128 || truth.size() > 100000 || predictions.size() > 10000000 ||
        !std::isfinite(threshold) || threshold <= 0 || threshold > 1)
        throw std::invalid_argument("Invalid detection metric budget");
    for (const auto &t : truth) {
        validate(t.box);
        if (t.category >= classes)
            throw std::invalid_argument("Metric truth class outside range");
    }
    for (const auto &p : predictions) {
        validate(p.box);
        if (p.category >= classes || !std::isfinite(p.score))
            throw std::invalid_argument("Invalid metric prediction");
    }
    std::vector<CategoryScore> scores(classes);
    for (std::size_t category = 0; category < classes; ++category) {
        auto &out = scores[category];
        for (const auto &t : truth)
            out.positives += t.category == category && !t.difficult;
        std::vector<std::size_t> order;
        for (std::size_t i = 0; i < predictions.size(); ++i)
            if (predictions[i].category == category)
                order.push_back(i);
        std::stable_sort(order.begin(), order.end(),
                         [&](auto a, auto b) { return predictions[a].score > predictions[b].score; });
        std::vector<std::uint8_t> matched(truth.size());
        std::vector<double> precision, recall;
        for (auto i : order) {
            const auto &p = predictions[i];
            double best = -1;
            std::size_t at = truth.size();
            for (std::size_t j = 0; j < truth.size(); ++j)
                if (truth[j].category == category && truth[j].image == p.image) {
                    const double value = overlap(p.box, truth[j].box);
                    if (value > best) {
                        best = value;
                        at = j;
                    }
                }
            if (best >= threshold && truth[at].difficult)
                continue;
            if (best >= threshold && !matched[at]) {
                matched[at] = 1;
                ++out.true_positives;
            } else
                ++out.false_positives;
            precision.push_back(double(out.true_positives) / (out.true_positives + out.false_positives));
            recall.push_back(out.positives ? double(out.true_positives) / out.positives : 0);
        }
        out.recall = out.positives ? double(out.true_positives) / out.positives : 0;
        for (std::size_t i = precision.size(); i > 1; --i)
            precision[i - 2] = std::max(precision[i - 2], precision[i - 1]);
        double previous = 0;
        for (std::size_t i = 0; i < recall.size(); ++i) {
            out.ap += (recall[i] - previous) * precision[i];
            previous = recall[i];
        }
        for (int level = 0; level <= 10; ++level) {
            double best = 0;
            for (std::size_t i = 0; i < recall.size(); ++i)
                if (recall[i] >= level / 10.)
                    best = std::max(best, precision[i]);
            out.ap_11point += best / 11;
        }
    }
    return scores;
}
void self_test() {
    const std::vector<Truth> t{
        {0, 1, {0, 0, 10, 10}, false}, {1, 1, {0, 0, 10, 10}, false}, {2, 1, {0, 0, 10, 10}, true}};
    const std::vector<Prediction> p{{2, 1, {0, 0, 10, 10}, .99},
                                    {0, 1, {0, 0, 10, 10}, .9},
                                    {0, 1, {0, 0, 10, 10}, .8},
                                    {1, 1, {0, 0, 10, 10}, .7}};
    const auto s = evaluate(t, p, 2)[1];
    if (s.positives != 2 || s.true_positives != 2 || s.false_positives != 1 || std::abs(s.ap - 5. / 6) > 1e-12 ||
        s.recall != 1)
        throw std::runtime_error("Independent detection AP self-test failed");
}
} // namespace object_reference
