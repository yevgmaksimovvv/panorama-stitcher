#include "panorama/spherical_direction_layer.hpp"
#include "panorama/native_blend.hpp"
#include "panorama/native_border_reconstruction.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace panorama {
namespace {
constexpr double colour_limit = NativeBlendConfig{}.maximum_colour_difference;
constexpr std::size_t maximum_pair_queries = 1536;
bool sampled(const RgbImage &image,Point2d p) {
    return inside_pixel_support(image.width,image.height,p.x,p.y,PixelSupport::sample_centres);
}
double density(const RotationCamera &camera,Direction3d ray) {
    const auto axis = camera.optical_axis();
    const auto &k = camera.intrinsics();
    return (axis.x*ray.x+axis.y*ray.y+axis.z*ray.z)*std::min(k.fx,k.fy);
}
} // namespace

SphericalDirectionLayer::SphericalDirectionLayer(SphericalDepthResult depth) : depth_(std::move(depth)) {
    const auto count = checked_area(depth_.rgb.width,depth_.rgb.height);
    if (depth_.rgb.width != 2*depth_.rgb.height || depth_.rgb.width > 2048 ||
        depth_.rgb.pixels.size() != 3*count || depth_.status.size() != count ||
        depth_.owner.size() != count || depth_.corroborating_sources.size() != count)
        throw std::invalid_argument("Invalid protected spherical depth layer");
    angular_.resize(count);
}

SphericalDirectionPairReport SphericalDirectionLayer::append(
    const RgbImage &first,const RgbImage &second,const RotationCamera &a,const RotationCamera &b,
    std::array<std::uint8_t,2> slots,const Homography &frozen_sampling,const NativeImageGeometryConfig &config,
    bool try_wider_context) {
    if (slots[0] >= 15 || slots[1] >= 15 || slots[0] == slots[1] ||
        first.width != a.intrinsics().width || first.height != a.intrinsics().height ||
        second.width != b.intrinsics().width || second.height != b.intrinsics().height ||
        first.pixels.size() != 3*checked_area(first.width,first.height) ||
        second.pixels.size() != 3*checked_area(second.width,second.height) ||
        config.sampling != NativePatchSampling::common_footprint ||
        config.descriptor != NativePatchDescriptor::gaussian_grid)
        throw std::invalid_argument("Invalid acquired spherical direction pair");
    auto sampler = config;
    sampler.query_placement = NativeQueryPlacement::grid_centres;
    validate_native_image_geometry_config(sampler);
    std::array<double,256> linear{};
    for (std::size_t i = 0; i < linear.size(); ++i)
        linear[i] = srgb_to_linear(i/255.);

    const auto colour = [&](const RgbImage &im,Point2d p) {
        return reconstruct_native_border(im,p.x,p.y,linear,NativeBorderReconstruction::constant_edge).linear_rgb;
    };
    const auto width = depth_.rgb.width, height = depth_.rgb.height;
    const auto ray = [&](std::size_t i) {
        return equirectangular_direction({double(i%width),double(i/width)},width,height);
    };
    struct Candidate { std::size_t pixel; Point2d first, second; };
    std::vector<Candidate> candidates;
    SphericalDirectionPairReport report;
    for (std::size_t i = 0; i < depth_.status.size(); ++i) {
        // A finite but unverified foreground also blocks this hypothesis.
        if (depth_.status[i] != SphericalDepthPixel::unobserved)
            continue;
        const auto d = ray(i);
        const auto p = a.original_coordinate(d), q = b.original_coordinate(d);
        if (!p || !q || !sampled(first,*p) || !sampled(second,*q))
            continue;
        ++report.coobserved;
        const auto l = colour(first,*p), r = colour(second,*q);
        if (std::abs(l[0]-r[0]) <= colour_limit && std::abs(l[1]-r[1]) <= colour_limit &&
            std::abs(l[2]-r[2]) <= colour_limit)
            candidates.push_back({i,*p,*q});
    }
    report.colour_consistent = candidates.size();
    const auto lattice = [width](std::size_t p,std::size_t stride) {
        // Retain both sides of the periodic cut at every allocated row.
        const auto x = p%width;
        return (p/width)%stride == 0 && (x%stride == 0 || x+1 == width);
    };
    while (std::size_t(std::ranges::count_if(candidates,[&](const auto &r){ return lattice(r.pixel,report.stride); }))
           > maximum_pair_queries)
        report.stride *= 2;
    std::erase_if(candidates,[&](const auto &r) { return !lattice(r.pixel,report.stride); });
    if (candidates.empty())
        return report;
    std::vector<Point2d> queries;
    queries.reserve(candidates.size());
    for (const auto &r : candidates)
        queries.push_back(r.first);
    const auto map = [](const RotationCamera &source,const RotationCamera &target,Point2d p) {
        const auto d = source.original_direction(p);
        return d ? target.original_coordinate(*d) : std::nullopt;
    };
    const NativeCoordinateMap forward = [&](Point2d p) { return map(a,b,p); };
    const NativeCoordinateMap backward = [&](Point2d p) { return map(b,a,p); };
    const auto measure = [&](std::span<const Point2d> centres,const NativeImageGeometryConfig &settings) {
        return measure_native_mapped_points(first,second,centres,forward,backward,settings,{},frozen_sampling);
    };
    auto measured = measure(queries,sampler);
    auto context = sampler;
    context.patch_radius = std::min(std::size_t{12},2*sampler.patch_radius);
    std::vector<std::size_t> context_indices;
    std::vector<Point2d> context_queries;
    if (try_wider_context && context.patch_radius > sampler.patch_radius)
        for (std::size_t i = 0; i < measured.size(); ++i)
            if (measured[i].status == "source_low_texture" || measured[i].status == "source_aperture") {
                context_indices.push_back(i);
                context_queries.push_back(queries[i]);
            }
    std::vector<std::optional<std::string_view>> fine_status(measured.size());
    if (!context_queries.empty()) {
        report.context_patch_radius = context.patch_radius;
        auto wider = measure(context_queries,context);
        for (std::size_t i = 0; i < wider.size(); ++i) {
            const auto original = context_indices[i];
            fine_status[original] = measured[original].status;
            wider[i].cell = original;
            measured[original] = std::move(wider[i]);
        }
    }
    report.audit.reserve(measured.size());
    for (std::size_t i = 0; i < measured.size(); ++i) {
        const auto &q = candidates[i];
        const bool supported = measured[i].match_valid && measured[i].symmetric_drift <= sampler.maximum_p95_drift;
        report.audit.push_back({q.pixel,std::move(measured[i]),fine_status[i],supported});
        if (!supported)
            continue;
        ++report.confirmed;
        auto &out = angular_[q.pixel];
        if (out.conflict)
            continue;
        const std::array colors{colour(first,q.first),colour(second,q.second)};
        const bool have = out.sources != 0;
        for (std::size_t c = 0; c < out.low.size(); ++c) {
            const auto lo = std::min(colors[0][c],colors[1][c]), hi = std::max(colors[0][c],colors[1][c]);
            out.low[c] = have ? std::min(out.low[c],lo) : lo;
            out.high[c] = have ? std::max(out.high[c],hi) : hi;
            out.conflict |= out.high[c]-out.low[c] > colour_limit;
        }
        if (out.conflict)
            continue;
        out.sources |= std::uint16_t((1u<<slots[0])|(1u<<slots[1]));
        const auto d = ray(q.pixel);
        const std::array resolution{density(a,d),density(b,d)};
        const std::size_t side = std::tuple{resolution[1],-int(slots[1])}>
                                 std::tuple{resolution[0],-int(slots[0])};
        if (!have || std::tuple{resolution[side],-int(slots[side])}>std::tuple{out.density,-int(out.owner)}) {
            out.owner = slots[side];
            out.peer = slots[1-side];
            out.density = resolution[side];
            out.primary = side ? q.second : q.first;
            out.peer_pixel = side ? q.first : q.second;
            for (std::size_t c = 0; c < out.rgb.size(); ++c)
                out.rgb[c] = std::uint8_t(std::lround(255*linear_to_srgb(std::clamp(colors[side][c],0.,1.))));
        }
    }
    return report;
}

SphericalDirectionResult SphericalDirectionLayer::finish() && {
    SphericalDirectionResult result{std::move(depth_),std::vector<std::uint8_t>(angular_.size()),0};
    auto &image = result.image;
    for (std::size_t i = 0; i < angular_.size(); ++i) {
        if (image.status[i] != SphericalDepthPixel::unobserved) {
            if (image.status[i] == SphericalDepthPixel::corroborated)
                result.sample_kind[i] = 1;
            continue;
        }
        const auto &p = angular_[i];
        if (p.conflict) {
            image.status[i] = SphericalDepthPixel::colour_disagreement;
            ++result.direction_conflicts;
        } else if (p.sources) {
            image.status[i] = SphericalDepthPixel::corroborated;
            image.owner[i] = p.owner;
            image.corroborating_sources[i] = p.sources;
            std::copy(p.rgb.begin(),p.rgb.end(),image.rgb.pixels.begin()+3*i);
            image.samples.push_back({i,p.primary,p.peer_pixel,p.peer});
            result.sample_kind[i] = 2;
        }
    }
    std::ranges::sort(image.samples,{},&SphericalDepthSample::pixel);
    return result;
}
} // namespace panorama
