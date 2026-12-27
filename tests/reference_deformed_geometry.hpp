#pragma once
#include "native_probe_io.hpp"
#include "reference_kernel_bound.hpp"
#include "reference_regularity_bound.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

// Independent long-double evaluator and inverse, with no production field,
// homography or inversion calls. CSV is a value-only interface to the oracle.
namespace verification::reference_deformation {
using Point = std::array<long double, 2>;
struct Field {
    long double radius = 0, contraction = 0;
    std::vector<Point> centres, coefficients;
    long double inverse_norm = 0;
    Point displacement(Point p) const {
        Point out{};
        for (std::size_t i = 0; i < centres.size(); ++i) {
            const auto r = std::hypot(p[0] - centres[i][0], p[1] - centres[i][1]) / radius;
            if (r < 1) {
                const auto weight = std::pow(1 - r, 4) * (1 + 4 * r);
                for (unsigned c = 0; c < 2; ++c)
                    out[c] += weight * coefficients[i][c];
            }
        }
        return out;
    }
    Point newton_inverse(Point q,long double tolerance,long double inverse_bound,Point p) const {
            if(!(inverse_bound>0) || !std::isfinite(inverse_bound))throw std::runtime_error("Independent regular inverse has no global proof");
            long double mass=0;for(auto c:coefficients)mass+=std::abs(c[0])+std::abs(c[1]);
            // ARM long double may have only double precision. Do not demand
            // a sub-ulp fixed-point update indefinitely; numerical resolution
            // follows epsilon, coefficient mass and the PROVED inverse norm.
            const auto roundoff=64*std::numeric_limits<long double>::epsilon()*(1+mass+std::hypot(q[0],q[1]))*inverse_bound;
            const auto attainable=std::max(tolerance,roundoff);
            for(unsigned iteration=0;iteration<256;++iteration) {
                const auto shift=displacement(p);
                const Point residual{p[0]+shift[0]-q[0],p[1]+shift[1]-q[1]};
                const auto norm=std::hypot(residual[0],residual[1]);
                if(norm*inverse_bound<=attainable)return p;
                std::array<long double,4> j{1,0,0,1};
                for(std::size_t i=0;i<centres.size();++i) {
                    const auto x=p[0]-centres[i][0],y=p[1]-centres[i][1],r=std::hypot(x,y)/radius;
                    if(r>=1)continue;
                    const auto s=1-r,g=-20*s*s*s/(radius*radius);
                    j[0]+=coefficients[i][0]*g*x;j[1]+=coefficients[i][0]*g*y;
                    j[2]+=coefficients[i][1]*g*x;j[3]+=coefficients[i][1]*g*y;
                }
                const auto determinant=j[0]*j[3]-j[1]*j[2];
                if(!(determinant>0))throw std::runtime_error("Independent regular inverse encountered a nonpositive Jacobian");
                const Point step{(j[3]*residual[0]-j[1]*residual[1])/determinant,
                                 (-j[2]*residual[0]+j[0]*residual[1])/determinant};
                bool moved=false;
                for(long double amount=1;amount>=1.L/65536;amount/=2) {
                    const Point next{p[0]-amount*step[0],p[1]-amount*step[1]};const auto d=displacement(next);
                    if(std::hypot(next[0]+d[0]-q[0],next[1]+d[1]-q[1])<norm) {p=next;moved=true;break;}
                }
                if(!moved)throw std::runtime_error("Independent regular inverse exhausted its line search");
            }
            throw std::runtime_error("Independent regular inverse did not converge");
    }
    Point inverse(Point q, long double tolerance) const {
        if(contraction>=1)return newton_inverse(q,tolerance,inverse_norm,q);
        Point x = q;
        Point previous{std::numeric_limits<long double>::infinity(),std::numeric_limits<long double>::infinity()};
        for (unsigned i = 0; i < 512; ++i) {
            const auto d = displacement(x);
            const Point next{q[0] - d[0], q[1] - d[1]};
            const auto error = contraction * std::hypot(next[0] - x[0], next[1] - x[1]) / (1 - contraction);
            if (error <= tolerance)
                return next;
            if(next==previous)return newton_inverse(q,tolerance,1/(1-contraction),next);
            previous=x;
            x = next;
        }
        return newton_inverse(q,tolerance,1/(1-contraction),x);
    }
};
inline std::vector<std::optional<Field>> read(const std::filesystem::path &folder, std::size_t count) {
    using namespace native_io;
    std::vector<std::optional<Field>> out(count);
    if (!fs::exists(folder / "deformation-frames.csv"))
        return out;
    const auto frames = csv(folder / "deformation-frames.csv", 6);
    const auto controls = csv(folder / "deformation-coefficients.csv", 6);
    require(frames.size() == count, "Independent warp frame count changed");
    for (const auto &row : controls)
        require(index(row[0]) < count, "Independent warp has unknown frame");
    for (std::size_t f = 0; f < count; ++f) {
        require(index(frames[f][0]) == f, "Independent warp frame order changed");
        Field field;
        field.radius = number(frames[f][2]);
        for (const auto &row : controls)
            if (index(row[0]) == f) {
                require(index(row[1]) == field.centres.size(), "Independent warp control order changed");
                field.centres.push_back({number(row[2]), number(row[3])});
                field.coefficients.push_back({number(row[4]), number(row[5])});
            }
        require(field.centres.size() == index(frames[f][1]) && field.centres.size() <= 128,
                "Independent warp controls changed");
        if (field.centres.empty())
            continue;
        require(field.radius > 0, "Independent warp radius is invalid");
        // Separate BFS of support-box overlap components, no production DSU
        // or cached bound. Zero coefficients have empty functional support.
        std::vector<bool> seen(field.centres.size());
        for (std::size_t i = 0; i < seen.size(); ++i) {
            if (seen[i] || field.coefficients[i] == Point{})
                continue;
            std::vector<std::size_t> queue{i};
            seen[i] = true;
            long double component = 0;
            for (std::size_t head = 0; head < queue.size(); ++head) {
                const auto a = queue[head];
                component +=
                    std::hypot(field.coefficients[a][0], field.coefficients[a][1]) * 2.109375L / field.radius;
                for (std::size_t b = 0; b < seen.size(); ++b)
                    if (!seen[b] && field.coefficients[b] != Point{} &&
                        std::abs(field.centres[a][0] - field.centres[b][0]) <= 2 * field.radius &&
                        std::abs(field.centres[a][1] - field.centres[b][1]) <= 2 * field.radius) {
                        seen[b] = true;
                        queue.push_back(b);
                    }
            }
            field.contraction = std::max(field.contraction, component);
        }
        if (field.contraction >= 1)
            field.contraction =
                std::min(field.contraction, reference_kernel::cancellation_bound(field.radius, field.centres,
                                                                                 field.coefficients));
        if (field.contraction >= 1)
            field.contraction = std::min(
                field.contraction, reference_kernel::spatial_bound(field.radius, field.centres,
                                                                   field.coefficients, number(frames[f][3])));
        // Outward allowance protects the independent long-double arithmetic.
        field.contraction += 128 * std::numeric_limits<long double>::epsilon() * (1 + field.contraction);
        require(field.contraction <= number(frames[f][3]) + 1e-13L,
                "Independent warp gradient bound exceeds its declared value");
        if(field.contraction<1)field.inverse_norm=1/(1-field.contraction);
        else {
            const auto minimum=reference_regularity::minimum_singular(field.radius,field.centres,field.coefficients);
            require(minimum>0,"Independent warp has no global regularity certificate");
            field.inverse_norm=1/minimum;
        }
        out[f] = std::move(field);
    }
    return out;
}
inline Point forward(const std::optional<Field> &field, std::size_t w, std::size_t h, Point p) {
    if (!field)
        return p;
    const Point q{(p[0] + .5L) / w, (p[1] + .5L) / h};
    const auto d = field->displacement(q);
    return {p[0] + w * d[0], p[1] + h * d[1]};
}
inline Point inverse(const std::optional<Field> &field, std::size_t w, std::size_t h, Point p) {
    if (!field)
        return p;
    const auto q = field->inverse({(p[0] + .5L) / w, (p[1] + .5L) / h}, 1e-12L / std::max(w, h));
    return {w * q[0] - .5L, h * q[1] - .5L};
}
inline float linear_channel(unsigned code) {
    static const auto lut = [] {
        std::array<float, 256> out{};
        for (unsigned i = 0; i < 256; ++i) {
            const auto x = i / 255.L;
            out[i] = float(x <= .04045L ? x / 12.92L : std::pow((x + .055L) / 1.055L, 2.4L));
        }
        return out;
    }();
    return lut[code];
}
inline std::optional<long double> normalized_distance(const std::array<long double, 121> &a,
                                                       const std::array<long double, 121> &b) {
    long double am = 0, bm = 0;
    for (std::size_t i = 0; i < 121; ++i) {
        am += a[i];
        bm += b[i];
    }
    am /= 121;
    bm /= 121;
    long double aa = 0, bb = 0;
    for (std::size_t i = 0; i < 121; ++i) {
        aa += (a[i] - am) * (a[i] - am);
        bb += (b[i] - bm) * (b[i] - bm);
    }
    // A shifted match may exist even when the predicted target has too little texture.
    if (aa <= 0 || bb < .005L * .005L * 121)
        return {};
    const auto sa = std::sqrt(aa), sb = std::sqrt(bb);
    long double error = 0;
    for (std::size_t i = 0; i < 121; ++i) {
        const auto d = (a[i] - am) / sa - (b[i] - bm) / sb;
        error += d * d;
    }
    return std::sqrt(error);
}
// Independent normalized 11x11 native-channel distance at the supplied warp.
// This verifies reported structural measurements, not search uniqueness or
// scene/camera truth. Production patch and interpolation code is not called.
template <class Mapper>
inline std::optional<long double> patch_distance(const panorama::RgbImage &source,
                                                 const panorama::RgbImage &target, Point centre,
                                                 std::size_t channel, const Mapper &map) {
    const auto sample = [&](const panorama::RgbImage &image, Point p) {
        const auto x = std::size_t(p[0]), y = std::size_t(p[1]);
        long double sum = 0;
        for (unsigned dy = 0; dy < 2; ++dy)
            for (unsigned dx = 0; dx < 2; ++dx)
                sum += (dx ? p[0] - x : 1 - (p[0] - x)) * (dy ? p[1] - y : 1 - (p[1] - y)) *
                       linear_channel(image.pixels[3 * (std::min(y + dy, image.height - 1) * image.width +
                                                         std::min(x + dx, image.width - 1)) +
                                                   channel]);
        return sum;
    };
    std::array<long double, 121> a{}, b{};
    std::size_t index = 0;
    for (int dy = -5; dy <= 5; ++dy)
        for (int dx = -5; dx <= 5; ++dx) {
            const Point p{centre[0] + dx, centre[1] + dy};
            if (p[0] < 1 || p[1] < 1 || p[0] > source.width - 2 || p[1] > source.height - 2)
                return {};
            const auto q = map(p);
            if (q[0] < 4 || q[1] < 4 || q[0] > target.width - 5 || q[1] > target.height - 5)
                return {};
            a[index] = sample(source, p);
            b[index] = sample(target, q);
            ++index;
        }
    return normalized_distance(a, b);
}
} // namespace verification::reference_deformation
