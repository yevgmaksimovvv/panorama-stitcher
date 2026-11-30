#include "panorama/spherical_view.hpp"
#include "panorama/spherical_view_manifest.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace {
using namespace panorama;
using Pixel=std::array<std::uint8_t,4>;
constexpr auto pi=std::numbers::pi;
constexpr std::size_t w=8,h=4;
constexpr SphericalViewConfig point{1,1};

void require(bool pass,const char *message) {
    if (!pass)
        throw std::runtime_error(message);
}

std::vector<std::uint8_t> source(auto sample) {
    std::vector<std::uint8_t> result(4*w*h);
    for (std::size_t y=0;y<h;++y)
        for (std::size_t x=0;x<w;++x) {
            const auto v=sample(x,y);
            std::copy(v.begin(),v.end(),result.begin()+4*(w*y+x));
        }
    return result;
}

void heading() {
    const auto rgba=source([](auto x,auto) {return x<4 ? Pixel{255,0,0,255} : Pixel{0,255,0,255};});
    auto config=point;
    config.yaw=-pi/2;
    require(render_spherical_view(w,h,rgba,config).rgb.pixels==std::vector<std::uint8_t>{255,0,0},
            "Negative yaw did not look towards the left half of the sphere");
    config.yaw=pi/2;
    require(render_spherical_view(w,h,rgba,config).rgb.pixels==std::vector<std::uint8_t>{0,255,0},
            "Positive yaw did not look towards the right half of the sphere");
}

void wrap() {
    const auto rgba=source([](auto x,auto) {
        const auto v=std::uint8_t(x==0 ? 255 : 0);
        return Pixel{v,v,v,255};
    });
    auto config=point;
    config.yaw=pi;
    const auto seam=render_spherical_view(w,h,rgba,config);
    require(seam.rgb.pixels==std::vector<std::uint8_t>{188,188,188} && seam.coverage.front()==1.,
            "Longitude wrap did not combine both edge columns in linear light");
    config.width=81;
    config.height=39;
    const auto positive=render_spherical_view(w,h,rgba,config);
    config.yaw=-pi;
    const auto negative=render_spherical_view(w,h,rgba,config);
    require(positive.rgb.pixels==negative.rgb.pixels && positive.coverage==negative.coverage,
            "The opposite representations of the same longitude rendered differently");
}

void poles() {
    const auto rgba=source([](auto x,auto y) {
        return y==0 ? Pixel{std::uint8_t(x%2 ? 255 : 0),0,0,255}
                    : Pixel{0,0,255,255};
    });
    auto config=point;
    config.pitch=pi/2;
    const auto north=render_spherical_view(w,h,rgba,config);
    require(north.rgb.pixels==std::vector<std::uint8_t>{188,0,0},
            "The north pole did not converge to a common colour");
    config.yaw=pi/3;
    require(render_spherical_view(w,h,rgba,config).rgb.pixels==north.rgb.pixels,
            "Changing yaw altered the colour at the exact pole");
    config.pitch=-pi/2;
    require(render_spherical_view(w,h,rgba,config).rgb.pixels==std::vector<std::uint8_t>{0,0,255},
            "The south pole was sampled from the wrong row");
}

void alpha() {
    const auto rgba=source([](auto x,auto) {
        return x==w-1 ? Pixel{40,110,210,128} : Pixel{250,0,220,0};
    });
    auto config=point;
    config.yaw=pi;
    const auto partly=render_spherical_view(w,h,rgba,config);
    require(std::abs(partly.coverage.front()-64./255.)<1e-12 &&
                partly.rgb.pixels==std::vector<std::uint8_t>{40,110,210},
            "Transparent foreground colour affected a partially covered view");
    config.yaw=0;
    const auto empty=render_spherical_view(w,h,rgba,config);
    require(empty.coverage.front()==0 && empty.rgb.pixels==std::vector<std::uint8_t>{0,0,0},
            "An unobserved direction gained colour or coverage");
}

void provenance() {
    const auto rgba=source([](auto x,auto) {
        return x==w-1 ? Pixel{40,110,210,128} : Pixel{110,150,20,255};
    });
    std::vector<std::uint8_t> mask(w*h);
    for (std::size_t y=0;y<h;++y) {
        mask[y*w]=32;
        mask[y*w+w-1]=96;
    }
    auto config=point;
    config.yaw=pi;
    const auto legacy=render_spherical_view(w,h,rgba,config);
    const auto seam=render_spherical_view(w,h,rgba,config,mask);
    require(seam.rgb.pixels==legacy.rgb.pixels && seam.coverage==legacy.coverage &&
                legacy.inferred_coverage.empty(),
            "Tracking inference changed the RGB or total coverage");
    require(std::abs(seam.inferred_coverage.front()-64./255.)<1e-12 &&
                std::abs(seam.coverage.front()-383./510.)<1e-12,
            "Inferred and total coverage did not interpolate independently across longitude wrap");
    config.yaw=-pi;
    require(render_spherical_view(w,h,rgba,config,mask).inferred_coverage==seam.inferred_coverage,
            "Inference disagreed between the two representations of the longitude seam");
    config.pitch=-pi/2;
    const auto south=render_spherical_view(w,h,rgba,config,mask);
    config.yaw=pi/4;
    require(std::abs(south.inferred_coverage.front()-16./255.)<1e-12 &&
                render_spherical_view(w,h,rgba,config,mask).inferred_coverage==south.inferred_coverage,
            "Inference did not converge to a common value at the south pole");

    std::vector<std::uint8_t> restoration(w*h),transition(w*h);
    for (std::size_t y=0;y<h;++y) {
        restoration[y*w+w-1]=128;
        transition[y*w]=255;
    }
    config=point;
    config.yaw=pi;
    const auto combined=render_spherical_view(w,h,rgba,config,restoration,transition);
    require(combined.rgb.pixels==legacy.rgb.pixels && combined.coverage==legacy.coverage &&
                std::abs(combined.inferred_coverage.front()-64./255.)<1e-12 &&
                std::abs(combined.transition_coverage.front()-.5)<1e-12,
            "The longitude seam mixed the two provenance layers or changed RGB");
    restoration[0]=1;
    bool rejects_overlap=false;
    try {
        (void)render_spherical_view(w,h,rgba,config,restoration,transition);
    } catch (const std::invalid_argument &) {
        rejects_overlap=true;
    }
    require(rejects_overlap,"A display transition overwrote reconstructed pixels");

    const auto rejects=[&](std::span<const std::uint8_t> supplied) {
        try {
            (void)render_spherical_view(w,h,rgba,point,supplied);
        } catch (const std::invalid_argument &) {
            return true;
        }
        return false;
    };
    require(rejects(std::span(mask).first(mask.size()-1)), "An incomplete inference mask was accepted");
    mask[w-1]=129;
    require(rejects(mask), "Inference exceeding source alpha was accepted");
}

void manifest() {
    namespace fs=std::filesystem;
    const auto name="spherical-view-test-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    struct Temporary {
        fs::path path;
        ~Temporary() {std::error_code ignored;fs::remove_all(path,ignored);}
    };
    const auto path=fs::temp_directory_path()/name;
    require(fs::create_directory(path),"Could not create spherical manifest fixture");
    const Temporary root{path};
    const auto write=[](const fs::path &p,std::string_view data) {
        std::ofstream stream(p,std::ios::binary);
        stream.write(data.data(),std::streamsize(data.size()));
        require(bool(stream),"Could not write spherical manifest fixture");
    };
    const auto rejects=[](auto &&run) {
        try {
            run();
        } catch (const std::exception &) {
            return true;
        }
        return false;
    };
    write(path/"panorama.png","abc");
    write_spherical_view_manifest(path,"panorama");
    const auto observed=read_spherical_view_manifest(path);
    require(observed.image==std::vector<std::uint8_t>{'a','b','c'} && observed.inferred_mask.empty(),
            "Observed-only view gained an inferred mask");

    write(path/"floor-preview-rim.png","def");
    write(path/"floor-preview-rim-inferred.png","xyz");
    write_spherical_view_manifest(path,"floor-preview-rim");
    const auto recovered=read_spherical_view_manifest(path);
    require(recovered.image==std::vector<std::uint8_t>{'d','e','f'} &&
                recovered.inferred_mask==std::vector<std::uint8_t>{'x','y','z'},
            "Selected floor preview was not bound to its matching mask");
    write(path/"floor-preview-rim-inferred.png","xy1");
    require(rejects([&] { (void)read_spherical_view_manifest(path); }),
            "A different mask of the same size was accepted");
    write(path/"floor-preview-rim-inferred.png","xyz");
    write(path/"floor-preview-rim.png","de1");
    require(rejects([&] { (void)read_spherical_view_manifest(path); }),
            "A different image of the same size was accepted");
    write(path/"floor-preview-rim.png","def");
    write(path/"observed-transition-mask.png","rgb");
    write_spherical_view_manifest(path,"floor-preview-rim");
    const auto recoloured=read_spherical_view_manifest(path);
    require(recoloured.inferred_mask==recovered.inferred_mask &&
                recoloured.transition_mask==std::vector<std::uint8_t>{'r','g','b'},
            "Observed floor colour lost its separate mask");
    write(path/"observed-transition-mask.png","rGb");
    require(rejects([&] { (void)read_spherical_view_manifest(path); }),
            "A changed floor colour mask was accepted");
    write(path/"floor-transition-preview.png","mix");
    write(path/"floor-transition-preview-inferred.png","inf");
    write(path/"observed-transition-mask.png","src");
    write_spherical_view_manifest(path,"floor-transition-preview");
    const auto mixed=read_spherical_view_manifest(path);
    require(mixed.image==std::vector<std::uint8_t>{'m','i','x'} &&
                mixed.inferred_mask==std::vector<std::uint8_t>{'i','n','f'} &&
                mixed.transition_mask==std::vector<std::uint8_t>{'s','r','c'},
            "An observed colour transition lost its separately bound provenance");
    write(path/"observed-transition-mask.png","sRc");
    require(rejects([&] { (void)read_spherical_view_manifest(path); }),
            "A different measured transition of the same size was accepted");
    write(path/"transition-preview.png","sky");
    write(path/"observed-transition-mask.png","mix");
    write_spherical_view_manifest(path,"transition-preview");
    const auto without_floor=read_spherical_view_manifest(path);
    require(without_floor.inferred_mask.empty() && without_floor.transition_mask.size()==3,
            "A measured transition unexpectedly required a reconstructed floor");
    write(path/"spherical-view.txt","panorama-spherical-view-v1\n../alternate 3 5 0 0\n");
    require(rejects([&] { (void)read_spherical_view_manifest(path); }),
            "Unrecognized selected image escaped the result directory");
}

void invalid() {
    const auto rgba=source([](auto,auto){return Pixel{100,100,100,255};});
    const auto rejects=[&](std::size_t width,std::span<const std::uint8_t> pixels,SphericalViewConfig config) {
        try {
            (void)render_spherical_view(width,h,pixels,config);
            return false;
        } catch (const std::invalid_argument &) {
            return true;
        }
    };
    require(rejects(w-1,rgba,point) && rejects(w,std::span(rgba).first(rgba.size()-1),point),
            "Invalid source dimensions or a truncated raster were accepted");
    auto config=point;
    config.horizontal_fov=pi;
    require(rejects(w,rgba,config),"A perspective field of view of 180 degrees was accepted");
    config=point;
    config.pitch=std::numeric_limits<double>::quiet_NaN();
    require(rejects(w,rgba,config),"A nonfinite camera pitch was accepted");
    config=point;
    config.height=0;
    require(rejects(w,rgba,config),"An empty viewport was accepted");
}
} // namespace

int main(int argc,char **argv) try {
    if (argc!=2)
        return 2;
    const std::string_view test(argv[1]);
    if (test=="heading")
        heading();
    else if (test=="wrap")
        wrap();
    else if (test=="poles")
        poles();
    else if (test=="alpha")
        alpha();
    else if (test=="provenance")
        provenance();
    else if (test=="manifest")
        manifest();
    else if (test=="invalid")
        invalid();
    else
        return 2;
} catch (const std::exception &error) {
    std::cerr<<error.what()<<'\n';
    return 1;
}
