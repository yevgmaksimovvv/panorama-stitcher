#pragma once
#include "native_probe_io.hpp"
#include "panorama/inverse_mesh.hpp"
namespace verification {
inline std::vector<panorama::ForwardSourceMesh> source_mesh_fixture(const std::filesystem::path &root,
                                                                  std::uintmax_t maximum_vertex_bytes = 1'000'000) {
    using namespace native_io;
    const auto frames = csv(root / "frames.csv", 8), data = csv(root / "vertices.csv", 5, maximum_vertex_bytes);
    require(frames.size() >= 2 && frames.size() <= 15, "Source mesh frame budget differs");
    std::vector<std::vector<panorama::Point2d>> points(frames.size());
    std::vector<std::vector<bool>> seen(frames.size());
    std::size_t total = 0;
    for (std::size_t f = 0; f < frames.size(); ++f) {
        const auto columns = index(frames[f][3]), rows = index(frames[f][4]);
        require(index(frames[f][0]) == f && columns >= 2 && rows >= 2 && columns <= 1025 && rows <= 1025,
                "Source mesh frame/grid binding differs");
        require(columns * rows <= 1'000'000 && total + columns * rows <= 1'000'000,
                "Source mesh vertex budget exceeded");
        points[f].resize(columns * rows);
        seen[f].resize(columns * rows);
        total += columns * rows;
    }
    require(data.size() == total, "Source mesh vertex count differs");
    for (const auto &r : data) {
        const auto f = index(r[0]), x = index(r[1]), y = index(r[2]);
        require(f < frames.size() && x < index(frames[f][3]) && y < index(frames[f][4]),
                "Source mesh vertex index invalid");
        const auto i = y * index(frames[f][3]) + x;
        require(!seen[f][i], "Duplicated source mesh vertex");
        seen[f][i] = true;
        points[f][i] = {number(r[3]), number(r[4])};
    }
    std::vector<panorama::ForwardSourceMesh> result;
    for (std::size_t f = 0; f < frames.size(); ++f)
        result.emplace_back(index(frames[f][1]), index(frames[f][2]), index(frames[f][3]),
                            index(frames[f][4]), points[f]);
    return result;
}
} // namespace verification
