#include "panorama/mesh_io.hpp"
#include <fstream>
#include <iomanip>
#include <stdexcept>
namespace panorama {
void write_source_meshes(const std::filesystem::path &root, std::span<const ForwardSourceMesh> meshes) {
    if (meshes.empty() || meshes.size() > 15 ||
        (std::filesystem::exists(root) && !std::filesystem::is_empty(root)))
        throw std::invalid_argument("Mesh evidence output/slots invalid");
    std::filesystem::create_directories(root);
    std::ofstream frames(root / "frames.csv"), vertices(root / "vertices.csv");
    frames << "frame,width,height,columns,rows,injective,min_jacobian,status\n" << std::setprecision(17);
    vertices << "frame,column,row,reference_x,reference_y\n" << std::setprecision(17);
    for (std::size_t f = 0; f < meshes.size(); ++f) {
        const auto &m = meshes[f];
        const auto &d = m.domain();
        const auto &c = m.certificate();
        frames << f << ',' << m.width() << ',' << m.height() << ',' << d.columns << ',' << d.rows << ','
               << c.injective << ',' << c.minimum_jacobian << ',' << c.status << '\n';
        for (std::size_t y = 0; y < d.rows; ++y)
            for (std::size_t x = 0; x < d.columns; ++x) {
                const auto p = m.vertices()[y * d.columns + x];
                vertices << f << ',' << x << ',' << y << ',' << p.x << ',' << p.y << '\n';
            }
    }
    frames.flush();
    vertices.flush();
    if (!frames || !vertices)
        throw std::runtime_error("Cannot save source mesh geometry evidence");
}
} // namespace panorama
