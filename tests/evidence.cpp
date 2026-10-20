#include "evidence.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/raster_canvas.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace verification {
namespace {
using namespace panorama::detail::raster;
std::string scientific(double value) {
    std::ostringstream out;
    out << std::scientific << std::setprecision(2) << value;
    return out.str();
}
panorama::RgbImage crop(const panorama::RgbImage &source, std::size_t x, std::size_t y, std::size_t w, std::size_t h) {
    if (x + w > source.width || y + h > source.height)
        throw std::out_of_range("Invalid evidence crop");
    panorama::RgbImage result{w, h, std::vector<std::uint8_t>(3 * w * h)};
    for (std::size_t row = 0; row < h; ++row)
        std::copy_n(source.pixels.begin() + static_cast<std::ptrdiff_t>(3 * ((y + row) * source.width + x)), 3 * w,
                    result.pixels.begin() + static_cast<std::ptrdiff_t>(3 * row * w));
    return result;
}
panorama::RgbImage error_map(const reference::Plane &actual, const reference::Plane &expected) {
    (void)reference::maximum_error(actual, expected);
    panorama::RgbImage image{actual.width, actual.height, std::vector<std::uint8_t>(3 * actual.pixels.size())};
    for (std::size_t i = 0; i < actual.pixels.size(); ++i) {
        const double delta = std::abs(static_cast<double>(actual.pixels[i]) - expected.pixels[i]);
        const auto byte =
            static_cast<std::uint8_t>(std::lround(std::clamp(delta / reference::field_tolerance, 0.0, 1.0) * 255));
        image.pixels[3 * i] = image.pixels[3 * i + 1] = image.pixels[3 * i + 2] = byte;
    }
    return image;
}
} // namespace

void render_photo(const std::filesystem::path &output, std::string_view photo, const reference::Plane &actual,
                  const reference::Plane &expected, double error) {
    const auto folder = output / "reflect101" / photo;
    constexpr std::array<std::string_view, 8> files{
        "input", "gray", "gaussian", "sobel_x", "sobel_y", "sobel_magnitude", "sobel_direction", "laplacian"};
    constexpr std::array<std::string_view, 8> labels{"INPUT RGB",          "LINEAR LUMINANCE",  "GAUSSIAN / SIGMA 1.6",
                                                     "SOBEL DX / SIGNED",  "SOBEL DY / SIGNED", "SOBEL MAGNITUDE",
                                                     "GRADIENT DIRECTION", "LAPLACIAN / SIGNED"};
    Canvas sheet(1260, 1240);
    sheet.rectangle(0, 0, 1260, 116, ink);
    sheet.text(24, 20, "STAGE 01 / " + std::string(photo) + " / C++20", 3, white);
    sheet.text(24, 64, "INDEPENDENT DENSE 2D ORACLE / ALL PIXELS INCLUDING BORDERS", 2, white);
    const auto difference = error_map(actual, expected);
    panorama::write_rgb_png(folder / "gaussian_error.png", difference);
    for (std::size_t i = 0; i < 9; ++i) {
        const auto x = 24 + (i % 3) * 412, y = 136 + (i / 3) * 320;
        sheet.rectangle(x, y, 388, 300, white);
        sheet.text(x + 12, y + 12, i < 8 ? labels[i] : "GAUSSIAN ERROR / FIXED SCALE", 2);
        const auto image = i < 8 ? panorama::read_rgb8(folder / (std::string(files[i]) + ".png")) : difference;
        sheet.fit(image, x + 12, y + 44, 364, 240);
    }
    sheet.text(24, 1112, "SIGNED: BLUE - / WHITE 0 / RED +. MAGNITUDE: BLACK 0.", 2, muted);
    sheet.text(24, 1144, "ERROR: BLACK 0 / WHITE 3.00E-07. MAX GAUSSIAN ERROR: " + scientific(error), 2, muted);
    sheet.text(24, 1176, "DISPLAY SCALES DIFFER. RAW FLOAT32 VALUES ARE SAVED IN PFM.", 2, muted);
    sheet.save(output / (std::string(photo) + "-evidence.png"));

    Canvas detail(1680, 560);
    detail.rectangle(0, 0, 1680, 112, ink);
    detail.text(24, 20, std::string(photo) + " / SAME 128 X 128 CROP / 3X PIXEL ZOOM", 3, white);
    detail.text(24, 66, "NEAREST-NEIGHBOUR DISPLAY / NO GENERATED OR RETOUCHED CONTENT", 2, white);
    const std::array<std::string_view, 4> zoom_files{"gray", "gaussian", "sobel_magnitude", "gaussian_error"};
    const std::array<std::string_view, 4> zoom_labels{"LUMINANCE", "GAUSSIAN / SIGMA 1.6", "SOBEL MAGNITUDE",
                                                      "ERROR / WHITE = 3.00E-07"};
    for (std::size_t i = 0; i < 4; ++i) {
        const auto image = panorama::read_rgb8(folder / (std::string(zoom_files[i]) + ".png"));
        const auto cut = crop(image, image.width / 3, image.height / 3, 128, 128);
        const auto x = 24 + i * 414;
        detail.text(x, 128, zoom_labels[i], 2);
        detail.fit(cut, x, 160, 384, 384, true);
    }
    detail.save(output / (std::string(photo) + "-detail.png"));
}

void render_overview(const std::filesystem::path &output, std::span<const std::string> photos, double error) {
    Canvas sheet(1680, photos.size() * 282 + 234);
    sheet.rectangle(0, 0, 1680, 124, ink);
    sheet.text(24, 20, "STAGE 01 / REAL PHOTOGRAPHS / ENTIRELY C++20", 4, white);
    sheet.text(24, 74, "CUSTOM FILTERS + INDEPENDENT ORACLE + PNG RENDERER / NO SCRIPT RUNTIME", 2, white);
    constexpr std::array<std::string_view, 5> files{"input", "gray", "gaussian", "sobel_magnitude", "laplacian"};
    constexpr std::array<std::string_view, 5> labels{"RGB", "LUMINANCE", "GAUSSIAN", "SOBEL", "LAPLACIAN"};
    for (std::size_t row = 0; row < photos.size(); ++row)
        for (std::size_t col = 0; col < 5; ++col) {
            const auto x = 24 + col * 329, y = 144 + row * 282;
            sheet.rectangle(x, y, 304, 260, white);
            sheet.rectangle(x, y, 304, 4, blue);
            sheet.text(x + 10, y + 16, photos[row] + " / " + std::string(labels[col]), 2);
            const auto image =
                panorama::read_rgb8(output / "reflect101" / photos[row] / (std::string(files[col]) + ".png"));
            sheet.fit(image, x + 10, y + 46, 284, 202);
        }
    const auto y = 144 + photos.size() * 282;
    sheet.text(24, y + 4, "42 FULL-FIELD COMPARISONS / MAX ABSOLUTE ERROR " + scientific(error), 2, muted);
    sheet.text(24, y + 36, "SIGNED MAPS: BLUE NEGATIVE / WHITE ZERO / RED POSITIVE. EACH FIELD HAS ITS OWN SCALE.", 2,
               muted);
    sheet.save(output / "overview.png");
}

void evidence_self_test() {
    Canvas c(80, 40);
    c.rectangle(0, 0, 80, 40, white);
    c.text(0, 0, "A", 1, ink);
    if (c.image.pixels[3] != ink[0])
        throw std::runtime_error("Bitmap font self-test failed");
    c.text(0, 30, ",", 1, ink);
    panorama::RgbImage flat{1, 1, {19, 41, 73}};
    c.fit(flat, 10, 10, 20, 20);
    const auto at = 3 * (15 * c.image.width + 15);
    if (c.image.pixels[at] != 19 || c.image.pixels[at + 1] != 41 || c.image.pixels[at + 2] != 73)
        throw std::runtime_error("Evidence resize failed constant preservation");
    const auto cut = crop(flat, 0, 0, 1, 1);
    if (cut.pixels != flat.pixels)
        throw std::runtime_error("Evidence crop self-test failed");
    const reference::Plane zero{2, 1, {0, 0}}, changed{2, 1, {0, static_cast<float>(reference::field_tolerance)}};
    const auto error = error_map(changed, zero);
    if (error.pixels[0] != 0 || error.pixels[3] != 255)
        throw std::runtime_error("Error display scale self-test failed");
    bool caught = false;
    try {
        c.text(78, 0, "TOO LONG");
    } catch (const std::out_of_range &) {
        caught = true;
    }
    if (!caught)
        throw std::runtime_error("Evidence renderer silently clipped a label");
}

void render_quality_sheet(const std::filesystem::path &path, std::span<const QualityEvidenceRow> rows,
                          std::string_view title) {
    Canvas sheet(1980, rows.size() * 320 + 290);
    sheet.rectangle(0, 0, 1980, 120, ink);
    sheet.text(24, 20, title, 4, white);
    sheet.text(24, 76, "C++20 / 15 X 15 WINDOWS / FIXED DISPLAY SCALES / GRAY FOCUS = UNKNOWN", 2, white);
    constexpr std::array<std::string_view, 6> files{
        "input", "local_contrast", "focus_response", "high_frequency_rms", "shadow_fraction", "white_fraction"};
    constexpr std::array<std::string_view, 6> labels{"INPUT PHOTOGRAPH", "CONTRAST / 0-0.25",   "FOCUS / 0-2",
                                                     "HF RMS / 0-0.08",  "DARK FRACTION / 0-1", "WHITE FRACTION / 0-1"};
    for (std::size_t row = 0; row < rows.size(); ++row) {
        const auto y = 144 + row * 320;
        std::ostringstream annotation;
        annotation << rows[row].caption << " / MEAN SUPPORTED FOCUS " << std::fixed << std::setprecision(3)
                   << rows[row].mean_focus << " / HF RMS " << rows[row].mean_residual;
        sheet.text(24, y, annotation.str(), 2, ink);
        for (std::size_t col = 0; col < 6; ++col) {
            const auto x = 24 + col * 322;
            sheet.rectangle(x, y + 30, 300, 266, white);
            sheet.rectangle(x, y + 30, 300, 4, blue);
            sheet.text(x + 10, y + 44, labels[col], 2, ink);
            const auto image = panorama::read_rgb8(rows[row].folder / (std::string(files[col]) + ".png"));
            sheet.fit(image, x + 10, y + 76, 280, 206);
        }
    }
    const auto footer = 144 + rows.size() * 320;
    sheet.text(24, footer + 2, "COLOUR: DARK BLUE LOW / CYAN / YELLOW / RED HIGH. RAW VALUES ARE PRESERVED IN PFM.", 2,
               muted);
    sheet.text(24, footer + 34, "FOCUS IS A TEXTURE RESPONSE, NOT A BLUR PROBABILITY. GRAY IS NOT A LOW SCORE.", 2,
               muted);
    sheet.text(24, footer + 66,
               "HF RMS CONTAINS BOTH REAL DETAIL AND NOISE. HIGH FOCUS ALONE DOES NOT MEAN GOOD QUALITY.", 2, muted);
    sheet.text(24, footer + 98,
               "DARK / WHITE FRACTIONS USE RGB CODE THRESHOLDS: ALL CHANNELS <= 8 / ALL CHANNELS >= 247.", 2, muted);
    sheet.save(path);
}
void render_harris_sheet(const std::filesystem::path &path, std::span<const HarrisEvidenceRow> rows,
                         std::string_view title) {
    Canvas sheet(1920, rows.size() * 340 + 280);
    sheet.rectangle(0, 0, 1920, 120, ink);
    sheet.text(24, 20, title, 4, white);
    sheet.text(24, 76, "OWN C++20 HARRIS + NMS / YELLOW: CANDIDATE PIXELS / GREEN: SELECTED POINTS", 2, white);
    constexpr std::array<std::string_view, 4> files{"input", "positive_response", "candidate_overlay",
                                                    "selected_overlay"};
    constexpr std::array<std::string_view, 5> labels{"INPUT PHOTOGRAPH", "POSITIVE R / LOG SCALE",
                                                     "BEFORE NMS / THRESHOLD", "AFTER NMS / GREEN POINTS",
                                                     "128 X 128 PIXEL DETAIL"};
    for (std::size_t row = 0; row < rows.size(); ++row) {
        const auto y = 144 + row * 340;
        const auto &r = rows[row];
        sheet.text(24, y,
                   r.caption + " / CANDIDATES " + std::to_string(r.candidates) + " / LOCAL MAX " +
                       std::to_string(r.maxima) + " / KEPT " + std::to_string(r.selected),
                   2);
        for (std::size_t col = 0; col < 5; ++col) {
            const auto x = 24 + col * 374;
            sheet.rectangle(x, y + 30, 352, 286, white);
            sheet.rectangle(x, y + 30, 352, 4, blue);
            sheet.text(x + 10, y + 44, labels[col], 2);
            auto image = panorama::read_rgb8(r.folder / (std::string(files[std::min<std::size_t>(col, 3)]) + ".png"));
            if (col == 4) {
                const auto size = std::min<std::size_t>({128, image.width, image.height});
                const auto cx = std::min(r.zoom_x, image.width - 1), cy = std::min(r.zoom_y, image.height - 1);
                const auto x0 = std::min(cx > size / 2 ? cx - size / 2 : 0, image.width - size);
                const auto y0 = std::min(cy > size / 2 ? cy - size / 2 : 0, image.height - size);
                image = crop(image, x0, y0, size, size);
            }
            sheet.fit(image, x + 10, y + 78, 332, 224, col == 4);
        }
    }
    const auto y = 144 + rows.size() * 340;
    sheet.text(24, y + 2, "R = DET(M) - K TRACE(M) SQUARED. NEGATIVE RESPONSES ARE RETAINED IN RAW PFM.", 2, muted);
    sheet.text(24, y + 34, "SQUARE LOCAL NMS. EQUAL RESPONSES USE THE FIRST (Y,X) COORDINATE. BORDER EXCLUDED.", 2,
               muted);
    sheet.text(24, y + 66,
               "INTEGER SINGLE-SCALE KEYPOINTS: NOT DESCRIPTORS, MATCHES OR A PROOF OF SUCCESSFUL STITCHING.", 2,
               muted);
    sheet.save(path);
}
void render_match_sheet(const std::filesystem::path &path, std::span<const MatchEvidencePanel> panels,
                        std::string_view title, std::string_view subtitle, std::string_view method_note) {
    std::size_t width = 1680, height = 260;
    for (const auto &panel : panels) {
        const auto image = panorama::read_rgb8(panel.image);
        width = std::max(width, image.width + 48);
        height += image.height + 74;
    }
    Canvas sheet(width, height);
    sheet.rectangle(0, 0, width, 120, ink);
    sheet.text(24, 20, title, 3, white);
    sheet.text(24, 70, subtitle, 2, white);
    std::size_t y = 144;
    for (const auto &panel : panels) {
        const auto image = panorama::read_rgb8(panel.image);
        sheet.text(24, y, panel.caption, 2);
        sheet.fit(image, 24, y + 34, width - 48, image.height);
        y += image.height + 74;
    }
    sheet.text(24, y + 4, "REFERENCE ERROR: GREEN <= 3 PX / YELLOW 3-6 PX / RED > 6 PX. CYAN = NO REFERENCE.", 2,
               muted);
    sheet.text(24, y + 36,
               "ALL LINES ARE SHOWN. REFERENCE GEOMETRY COLOURS RESULTS ONLY: IT NEVER FILTERS THE MATCHES.", 2, muted);
    sheet.text(24, y + 68, method_note, 2, muted);
    sheet.save(path);
}
void render_region_sheet(const std::filesystem::path &path, std::span<const MatchEvidencePanel> panels,
                         std::string_view title, std::string_view subtitle, std::string_view note) {
    std::size_t width = 1680, height = 200;
    for (const auto &panel : panels) {
        const auto image = panorama::read_rgb8(panel.image);
        width = std::max(width, image.width + 48);
        height += image.height + 74;
    }
    Canvas sheet(width, height);
    sheet.rectangle(0, 0, width, 120, ink);
    sheet.text(24, 20, title, 3, white);
    sheet.text(24, 70, subtitle, 2, white);
    std::size_t y = 144;
    for (const auto &panel : panels) {
        const auto image = panorama::read_rgb8(panel.image);
        sheet.text(24, y, panel.caption, 2);
        sheet.fit(image, 24, y + 34, width - 48, image.height);
        y += image.height + 74;
    }
    sheet.text(24, y + 4, note, 2, muted);
    sheet.save(path);
}
void render_composition_comparison(const std::filesystem::path &output, const std::filesystem::path &before,
                                   const std::filesystem::path &after, std::string_view title,
                                   std::string_view subtitle, std::string_view before_caption,
                                   std::string_view after_caption) {
    const auto a = panorama::read_rgb8(before), b = panorama::read_rgb8(after);
    const std::size_t width = 1800, panel_width = 864, panel_height = 760, height = 1010;
    Canvas canvas(width, height);
    canvas.rectangle(0, 0, width, 120, ink);
    canvas.text(24, 20, title, 3, white);
    canvas.text(24, 70, subtitle, 2, white);
    canvas.text(24, 142, before_caption, 2);
    canvas.text(912, 142, after_caption, 2);
    canvas.fit(a, 24, 180, panel_width, panel_height);
    canvas.fit(b, 912, 180, panel_width, panel_height);
    canvas.text(24, 956, "SAME FULL UNION CANVAS / NO CROP / BLACK = UNOBSERVED / NO GENERATED CONTENT", 2, muted);
    canvas.save(output);
}
void render_series_graph(const std::filesystem::path &path, std::span<const std::filesystem::path> frames,
                         std::span<const SeriesEvidenceEdge> edges, std::size_t reference, std::string_view status) {
    if (frames.size() < 2 || frames.size() > 15 || reference >= frames.size())
        throw std::invalid_argument("Invalid series evidence layout");
    const auto rows = (frames.size() + 2) / 3;
    Canvas canvas(1800, rows * 300 + 800);
    canvas.rectangle(0, 0, 1800, 120, ink);
    canvas.text(24, 20, "UNORDERED SERIES / IMAGE LINKS AND CYCLE AUDIT", 3, white);
    std::string label(status);
    std::replace(label.begin(), label.end(), '_', ' ');
    canvas.text(24, 70, "STATUS / " + label, 2, white);
    for (std::size_t i = 0; i < frames.size(); ++i) {
        const auto x = 24 + (i % 3) * 588, y = 144 + (i / 3) * 300;
        canvas.text(x, y, "F" + std::to_string(i) + " / INPUT SLOT", 2);
        canvas.fit(panorama::read_rgb8(frames[i]), x, y + 28, 548, 250);
    }
    std::vector<std::pair<int, int>> centres;
    const auto cy = int(rows * 300 + 460);
    for (std::size_t i = 0; i < frames.size(); ++i) {
        const double angle = 2 * 3.14159265358979323846 * i / frames.size();
        centres.emplace_back(int(std::lround(900 + 700 * std::cos(angle))),
                             int(std::lround(cy + 180 * std::sin(angle))));
    }
    const auto line = [&](int x, int y, int xx, int yy, Colour colour, bool dashed, int thickness) {
        const int dx = std::abs(xx - x), sx = x < xx ? 1 : -1, dy = -std::abs(yy - y), sy = y < yy ? 1 : -1;
        int error = dx + dy, step = 0;
        for (;;) {
            if (!dashed || (step / 6) % 2 == 0)
                for (int a = -thickness; a <= thickness; ++a)
                    for (int b = -thickness; b <= thickness; ++b)
                        if (x + a >= 0 && y + b >= 0 && x + a < int(canvas.image.width) &&
                            y + b < int(canvas.image.height))
                            canvas.rectangle(std::size_t(x + a), std::size_t(y + b), 1, 1, colour);
            if (x == xx && y == yy)
                break;
            const int e = 2 * error;
            if (e >= dy) {
                error += dy;
                x += sx;
            }
            if (e <= dx) {
                error += dx;
                y += sy;
            }
            ++step;
        }
    };
    for (const auto &edge : edges) {
        if (edge.source >= centres.size() || edge.target >= centres.size())
            throw std::invalid_argument("Series evidence edge outside frames");
        const auto [x, y] = centres[edge.source];
        const auto [xx, yy] = centres[edge.target];
        const Colour colour = !edge.eligible     ? Colour{160, 165, 170}
                              : !edge.consistent ? Colour{225, 60, 60}
                              : edge.tree        ? blue
                                                 : Colour{45, 165, 80};
        line(x, y, xx, yy, colour, !edge.eligible, edge.tree ? 2 : 0);
    }
    for (std::size_t i = 0; i < centres.size(); ++i) {
        const auto [x, y] = centres[i];
        canvas.rectangle(std::size_t(x - 32), std::size_t(y - 22), 64, 44, i == reference ? blue : ink);
        canvas.text(std::size_t(x - 24), std::size_t(y - 10), "F" + std::to_string(i), 3, white);
    }
    const auto bottom = canvas.image.height - 104;
    canvas.text(24, bottom, "BLUE TREE / GREEN CONSISTENT CYCLE / RED CONFLICT / DASHED GREY NOT ELIGIBLE", 2, muted);
    canvas.text(24, bottom + 32, "COLOURS = GRAPH SELF-CONSISTENCY / NOT GROUND TRUTH OR QUALITY PROBABILITY", 2,
                muted);
    canvas.text(24, bottom + 64, "SCHEMATIC LAYOUT / NOT CAMERA TRAJECTORY / NOT A 360-DEGREE CAPTURE", 2, muted);
    canvas.save(path);
}
} // namespace verification
