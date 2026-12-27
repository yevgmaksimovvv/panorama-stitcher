#pragma once
#include "panorama/oriented_matching.hpp"
#include <memory>
#include <utility>

namespace panorama {
// Keep the field syntax of OrientedFeatures, including on non-const results.
// Copying a side or even a single array keeps the snapshot alive. Only the
// complete side can be replaced, so its fields cannot disagree with get().
class AlignmentFeatures {
    using Owner = std::shared_ptr<const OrientedFeatures>;
    Owner owner_;

    template <class T> class Array {
        friend class AlignmentFeatures;
        std::shared_ptr<const std::vector<T>> values_;
        Array(const Owner &owner, const std::vector<T> &values) : values_(owner, &values) {}
        Array &operator=(const Array &) = default;

    public:
        using value_type = T;
        Array(const Array &) = default;
        operator const std::vector<T> &() const & { return *values_; }
        operator const std::vector<T> &() const && = delete;
        bool empty() const { return values_->empty(); }
        std::size_t size() const { return values_->size(); }
        std::size_t capacity() const { return values_->capacity(); }
        const T *data() const & { return values_->data(); }
        const T *data() const && = delete;
        auto begin() const & { return values_->begin(); }
        auto end() const & { return values_->end(); }
        auto begin() const && = delete;
        auto end() const && = delete;
        auto cbegin() const & { return values_->cbegin(); }
        auto cend() const & { return values_->cend(); }
        auto cbegin() const && = delete;
        auto cend() const && = delete;
        auto rbegin() const & { return values_->rbegin(); }
        auto rend() const & { return values_->rend(); }
        auto rbegin() const && = delete;
        auto rend() const && = delete;
        auto crbegin() const & { return values_->crbegin(); }
        auto crend() const & { return values_->crend(); }
        auto crbegin() const && = delete;
        auto crend() const && = delete;
        const T &operator[](std::size_t i) const & { return (*values_)[i]; }
        const T &at(std::size_t i) const & { return values_->at(i); }
        const T &front() const & { return values_->front(); }
        const T &back() const & { return values_->back(); }
        T operator[](std::size_t i) const && { return (*values_)[i]; }
        T at(std::size_t i) const && { return values_->at(i); }
        T front() const && { return values_->front(); }
        T back() const && { return values_->back(); }
    };
    template <class T> class Metadata {
        friend class AlignmentFeatures;
        T value_;
        Metadata(T value) : value_(value) {}
        Metadata &operator=(const Metadata &) = default;

    public:
        Metadata(const Metadata &) = default;
        operator T() const { return value_; }
    };

public:
    Array<PhysicalFeature> groups;
    Array<OrientedDetection> detections;
    Array<OrientedPatch> descriptors;
    Array<VariantRejection> rejected;
    Array<PyramidStats> pyramid;
    Metadata<OrientedDescriptor> descriptor;
    Metadata<OrientedSelection> selection;

private:
    explicit AlignmentFeatures(Owner owner)
        : owner_(std::move(owner)), groups(owner_, owner_->groups), detections(owner_, owner_->detections),
          descriptors(owner_, owner_->descriptors), rejected(owner_, owner_->rejected),
          pyramid(owner_, owner_->pyramid), descriptor(owner_->descriptor), selection(owner_->selection) {}
    static Owner snapshot(const OrientedFeatures &features) {
        auto result = std::make_shared<OrientedFeatures>(features);
        // Editable inputs may have rebound reason to an external string_view.
        for (auto &v : result->rejected)
            v = VariantRejection(v.detection, v.angle, v.reason);
        return result;
    }
    static const Owner &empty() {
        static const auto value = std::make_shared<const OrientedFeatures>();
        return value;
    }

public:
    AlignmentFeatures() : AlignmentFeatures(empty()) {}
    // An external vector may still have writable aliases, even after a move.
    // Only the fresh extractor result can safely transfer its buffers.
    AlignmentFeatures(const OrientedFeatures &features) : AlignmentFeatures(snapshot(features)) {}
    static AlignmentFeatures extract(const FloatImage &gray, const OrientedConfig &config) {
        return AlignmentFeatures(std::make_shared<const OrientedFeatures>(extract_oriented_features(gray, config)));
    }
    // Moving also shares ownership. No nullable fields or moved-from aliases.
    AlignmentFeatures(const AlignmentFeatures &) = default;
    AlignmentFeatures &operator=(const AlignmentFeatures &) = default;
    const OrientedFeatures &get() const & { return *owner_; }
    const OrientedFeatures &get() const && = delete;
    operator const OrientedFeatures &() const & { return get(); }
    operator const OrientedFeatures &() const && = delete;
    OrientedFeatures copy() const { return *owner_; }
};
} // namespace panorama
