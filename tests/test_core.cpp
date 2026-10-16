#include "panorama/codecs.hpp"
#include "panorama/filters.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <utility>

using namespace panorama;

namespace {
int checks = 0;
void require(bool condition, const char* message) {
    ++checks;
    if (!condition) throw std::runtime_error(message);
}
void near(double actual, double expected, double tolerance = 1e-6) {
    ++checks;
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
        throw std::runtime_error("Expected " + std::to_string(expected) + ", got " + std::to_string(actual));
    }
}
template<class E = std::exception, class F> void throws(F&& action) {
    ++checks;
    try { action(); } catch (const E&) { return; }
    throw std::runtime_error("Expected exception was not thrown");
}
void all_near(const FloatImage& image, double expected, double tolerance = 1e-6) {
    for (const auto value : image.pixels()) near(value, expected, tolerance);
}

void image_test() {
    FloatImage image(3, 2, -2.0F);
    require(image.pixels().size() == 6, "Wrong storage size");
    image.at(2, 1) = 4;
    near(image.pixels()[5], 4);
    throws<std::out_of_range>([&] { (void)image.at(3, 0); });
    throws<std::out_of_range>([&] { (void)std::as_const(image).at(0, 2); });
    const auto stats = statistics(image);
    near(stats.minimum, -2);
    near(stats.maximum, 4);
    near(stats.mean, -1);
    near(stats.standard_deviation, std::sqrt(5.0));
    throws<std::invalid_argument>([] { (void)FloatImage(0, 2); });
    throws<std::invalid_argument>([] { (void)checked_area(std::numeric_limits<std::size_t>::max(), 2); });
}

void grayscale_test() {
    RgbImage image{6, 1, {0,0,0, 255,255,255, 255,0,0, 0,255,0, 0,0,255, 128,128,128}};
    const auto gray = to_grayscale(image);
    const std::array<double, 6> expected{0, 1, 0.2126, 0.7152, 0.0722, 0.21586050011389926};
    for (std::size_t x = 0; x < expected.size(); ++x) near(gray.at(x, 0), expected[x], 1e-7);
    for (int value = 0; value <= 255; ++value) near(linear_to_srgb(srgb_to_linear(value / 255.0)), value / 255.0, 1e-12);
    throws<std::invalid_argument>([] { (void)to_grayscale(RgbImage{2,1,{1,2,3}}); });
    throws<std::invalid_argument>([] { (void)srgb_to_linear(-0.1); });
    throws<std::invalid_argument>([] { (void)linear_to_srgb(1.1); });
}

void borders_test() {
    for (auto mode : {BorderMode::Reflect101, BorderMode::Replicate}) {
        for (std::ptrdiff_t i : {-1000, -2, -1, 0, 1, 2, 1000}) near(border_index(i, 1, mode), 0);
    }
    const std::array<std::pair<std::ptrdiff_t, std::size_t>, 12> cases{{{-7,1},{-6,0},{-5,1},{-4,2},{-3,3},{-2,2},{-1,1},{0,0},{3,3},{4,2},{5,1},{6,0}}};
    for (const auto [input, expected] : cases) require(border_index(input, 4, BorderMode::Reflect101) == expected, "Reflect101 mismatch");
    require(border_index(-100, 4, BorderMode::Replicate) == 0, "Replicate left mismatch");
    require(border_index(100, 4, BorderMode::Replicate) == 3, "Replicate right mismatch");
    throws<std::invalid_argument>([] { (void)border_index(0, 0, BorderMode::Reflect101); });
    throws<std::invalid_argument>([] { (void)border_index(0, 2, static_cast<BorderMode>(99)); });
}

void correlation_test() {
    FloatImage ramp(5, 1);
    for (std::size_t x = 0; x < 5; ++x) ramp.at(x, 0) = static_cast<float>(x + 1);
    const Kernel asymmetric{3, 1, {1, 0, -1}};
    near(correlate_2d(ramp, asymmetric).at(2, 0), -2);
    near(convolve_2d(ramp, asymmetric).at(2, 0), 2);
    const auto identity = convolve_2d(ramp, Kernel{1,1,{1}});
    for (std::size_t i = 0; i < 5; ++i) near(identity.pixels()[i], ramp.pixels()[i], 0);
    near(correlate_2d(ramp, asymmetric, BorderMode::Reflect101).at(0,0), 0);
    near(correlate_2d(ramp, asymmetric, BorderMode::Replicate).at(0,0), -1);
    near(convolve_2d(FloatImage(1,1,2), Kernel{3,3,{1,1,1,1,1,1,1,1,1}}).at(0,0), 18);
}

void gaussian_test() {
    const auto kernel = gaussian_kernel_1d(1.0, 1);
    near(std::accumulate(kernel.begin(), kernel.end(), 0.0), 1, 1e-14);
    near(kernel[0], kernel[2], 0);
    near(kernel[1], 1 / (1 + 2 * std::exp(-0.5)), 1e-14);
    require(gaussian_kernel_1d(1.6).size() == 11, "Automatic radius mismatch");
    for (auto mode : {BorderMode::Reflect101, BorderMode::Replicate}) {
        all_near(gaussian_blur(FloatImage(7,5,0.37F),1.6,0,mode),0.37,1e-7);
        all_near(gaussian_blur(FloatImage(1,1,0.25F),1.6,0,mode),0.25,1e-7);
    }
    FloatImage impulse(17,17);
    impulse.at(8,8) = 1;
    const auto blurred = gaussian_blur(impulse,1,3);
    near(std::accumulate(blurred.pixels().begin(), blurred.pixels().end(), 0.0), 1, 1e-7);
    near(blurred.at(7,8),blurred.at(9,8),0);
    near(blurred.at(8,7),blurred.at(8,9),0);
    FloatImage input(8,7);
    for (std::size_t i=0;i<input.pixels().size();++i) input.pixels()[i] = static_cast<float>(std::sin(i * 0.37));
    Kernel dense{7,7,{}};
    double sum = 0;
    for (int y=-3;y<=3;++y) for (int x=-3;x<=3;++x) {
        const auto value = std::exp(-(x*x+y*y)/2.0);
        dense.coefficients.push_back(value);
        sum += value;
    }
    for (auto& v : dense.coefficients) v /= sum;
    const auto direct = correlate_2d(input,dense);
    const auto separable = gaussian_blur(input,1,3);
    for (std::size_t i=0;i<input.pixels().size();++i) near(separable.pixels()[i],direct.pixels()[i],1e-7);
}

void sobel_test() {
    FloatImage ramp(7,7);
    for (std::size_t y=0;y<7;++y) for (std::size_t x=0;x<7;++x) ramp.at(x,y) = static_cast<float>(2*x+3*y);
    const auto gradient = sobel(ramp);
    for (std::size_t y=1;y<6;++y) for (std::size_t x=1;x<6;++x) {
        near(gradient.x.at(x,y),2,0);
        near(gradient.y.at(x,y),3,0);
        near(gradient.magnitude.at(x,y),std::sqrt(13.0),1e-6);
        near(gradient.direction.at(x,y),std::atan2(3.0,2.0),1e-7);
    }
    near(gradient.x.at(0,3),0,0);
    near(gradient.y.at(3,0),0,0);
    near(sobel(ramp,BorderMode::Replicate).x.at(0,3),1,0);
    all_near(sobel(FloatImage(9,4,0.7F)).magnitude,0,0);
    all_near(sobel(FloatImage(1,1,0.7F)).magnitude,0,0);
}

void laplacian_test() {
    all_near(laplacian(FloatImage(8,9,0.5F)),0,0);
    all_near(laplacian(FloatImage(1,1,0.5F)),0,0);
    FloatImage quadratic(7,7);
    for (std::size_t y=0;y<7;++y) for (std::size_t x=0;x<7;++x) quadratic.at(x,y) = static_cast<float>(x*x+y*y);
    const auto lap = laplacian(quadratic);
    for (std::size_t y=1;y<6;++y) for (std::size_t x=1;x<6;++x) near(lap.at(x,y),4,0);
    FloatImage impulse(7,7);
    impulse.at(3,3) = 1;
    const auto response = laplacian(impulse);
    near(response.at(3,3),-4,0);
    near(response.at(4,3),1,0);
    near(response.at(3,4),1,0);
    near(response.at(4,4),0,0);
}

void invalid_test() {
    const FloatImage input(3,3);
    for (auto k : {Kernel{2,1,{1,1}}, Kernel{3,3,{1}}, Kernel{1,1,{std::numeric_limits<double>::quiet_NaN()}}}) {
        throws<std::invalid_argument>([&] { (void)convolve_2d(input,k); });
    }
    for (double sigma : {0.0,-1.0,std::numeric_limits<double>::infinity(),std::numeric_limits<double>::quiet_NaN()}) {
        throws<std::invalid_argument>([&] { (void)gaussian_blur(input,sigma); });
    }
    throws<std::invalid_argument>([] { (void)gaussian_kernel_1d(1,4097); });
    FloatImage invalid(3,3);
    invalid.at(1,1) = std::numeric_limits<float>::infinity();
    throws<std::invalid_argument>([&] { (void)sobel(invalid); });
    throws<std::invalid_argument>([&] { (void)statistics(invalid); });
    FloatImage extreme(3,3);
    const float high = std::numeric_limits<float>::max() * 0.99F;
    const std::array<float,9> pattern{-high,-high,0,-high,0,high,0,high,high};
    std::copy(pattern.begin(),pattern.end(),extreme.pixels().begin());
    throws<std::invalid_argument>([&] { (void)sobel(extreme,BorderMode::Replicate); });
    throws<std::invalid_argument>([&] { (void)display_signed(input,-1); });
    throws<std::invalid_argument>([&] { (void)display_unsigned(input,std::numeric_limits<double>::quiet_NaN()); });
}

void io_test() {
    const auto path = std::filesystem::temp_directory_path() /
        ("panorama-step01-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    require(std::filesystem::create_directory(path),"Could not create unique test directory");
    struct Cleanup { std::filesystem::path p; ~Cleanup() { std::error_code ec; std::filesystem::remove_all(p,ec); } } cleanup{path};
    const RgbImage source{2,1,{255,0,0,0,255,0}};
    write_rgb_png(path/"rgb.png",source);
    const auto roundtrip = read_rgb8(path/"rgb.png");
    require(roundtrip.pixels == source.pixels,"PNG round-trip changed pixels");
    throws<std::runtime_error>([&] { (void)read_rgb8(path/"rgb.png",1); });
    throws<std::runtime_error>([&] { (void)read_rgb8(path/"missing.png"); });
    { std::ofstream bad(path/"bad.png"); bad << "not an image"; }
    throws<std::runtime_error>([&] { (void)read_rgb8(path/"bad.png"); });
    throws<std::invalid_argument>([&] { write_rgb_png(path/"bad.png",RgbImage{2,1,{0}}); });
    FloatImage raw(2,2);
    raw.at(0,0) = -1; raw.at(1,0) = 2; raw.at(0,1) = 3; raw.at(1,1) = 4;
    write_pfm(path/"raw.pfm",raw);
    std::ifstream stream(path/"raw.pfm",std::ios::binary);
    std::string magic,dimensions,endian;
    std::getline(stream,magic); std::getline(stream,dimensions); std::getline(stream,endian);
    require(magic=="Pf" && dimensions=="2 2","PFM header mismatch");
    require(endian == (std::endian::native==std::endian::little ? "-1.0" : "1.0"),"PFM endian mismatch");
    std::array<float,4> values{};
    stream.read(reinterpret_cast<char*>(values.data()),sizeof(values));
    require(values==std::array<float,4>{3,4,-1,2},"PFM signs or bottom-up row order lost");
    const auto colours = display_signed(raw,4);
    require(colours.pixels[2] > colours.pixels[0],"Negative derivative must be blue");
    require(colours.pixels[3] > colours.pixels[5],"Positive derivative must be red");
}
}  // namespace

int main(int argc,char** argv) {
    if (argc!=2) return 2;
    try {
        const std::string_view name = argv[1];
        if (name=="image") image_test();
        else if (name=="grayscale") grayscale_test();
        else if (name=="borders") borders_test();
        else if (name=="correlation") correlation_test();
        else if (name=="gaussian") gaussian_test();
        else if (name=="sobel") sobel_test();
        else if (name=="laplacian") laplacian_test();
        else if (name=="invalid") invalid_test();
        else if (name=="io") io_test();
        else throw std::invalid_argument("Unknown test");
        std::cout << name << ": " << checks << " checks passed\n";
        return 0;
    } catch(const std::exception& e) {
        std::cerr << argv[1] << ": " << e.what() << '\n';
        return 1;
    }
}
