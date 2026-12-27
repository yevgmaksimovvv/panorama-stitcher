// Extracted from tests/verify_fisheye_render.cpp and its includes.
// Original implementation by MyWurger (687efbb), selection checks by
// YevgMaksimov (2655b71). Keep the original-image replay independent of
// the renderer and the fixed regression cases in the standalone tool.
#include "fisheye_commands.hpp"
#include "fisheye_factory.hpp"
#include "verification/render_detail.hpp"
#include "support/fisheye_profile_io.hpp"
#include "panorama/detail/fisheye_native_matching.hpp"

#include <chrono>
#include <iostream>
#include <string_view>
#ifdef PANORAMA_HAVE_OPENCV_BLENDING
#include "blenders.hpp"
#include <opencv2/imgproc.hpp>
#endif

namespace {
using namespace panorama;
using namespace panorama::fisheye_cli;
using namespace verification::native_io;
using namespace verification::render_detail;

void verify_radial_profile_replay() {
    const Grid g{1200,1000,600,500};
    Lens lens{FisheyeProjection::equidistant,.2,0};
    lens.shift={.002,-.003};
    lens.profile=read_radial_profile(R"({"radial_profile":[1.8,0.31,-0.04,0.05,-0.08]})");
    require(lens.profile.has_value(),"Missing replay fixture profile");
    auto work=*lens.profile;
    for (auto &v:work.coefficients)
        v*=g.work_h;
    const FisheyeSensor render({600,500},work,{lens.shift.x*g.work_h,lens.shift.y*g.work_h});
    for (double theta:{0.,.23,.85,1.49,1.795}) {
        const Vector u{.8*std::sin(theta),-.6*std::sin(theta),std::cos(theta)};
        const auto reference=render.coordinate({u[0],u[1],u[2]});
        const auto projected=project_ray(u,g,lens);
        require(reference && projected && std::hypot(projected->x-(2*reference->x+.5),
                                                     projected->y-(2*reference->y+.5))<1e-10,
                "Profile replay did not follow the native projection");
        const auto back=unproject(*projected,g,lens);
        require(back && std::hypot((*back)[0]-u[0],(*back)[1]-u[1],(*back)[2]-u[2])<1e-12,
                "Profile replay could not invert a diagnostic ray");
    }
    const Vector edge{std::sin(1.795),0,std::cos(1.795)};
    const auto center=project_ray(edge,g,lens);
    const SensorAperture aperture{{},0,0,0,0,g.width,g.height,true};
    require(center && optical_cell(aperture,*center,g,lens,edge,.001) &&
                !optical_cell(aperture,*center,g,lens,edge,.01),
            "A partially outside profile cell was certified by its center");
    require(!project_ray({std::sin(1.81),0,std::cos(1.81)},g,lens),
            "Independent replay extrapolated past certified angle");

    const Lens pinhole{FisheyeProjection::rectilinear,2.,0.};
    const auto p=project_ray({.2,.1,1.},g,pinhole);
    require(p && std::hypot(p->x-999.5,p->y-699.5)<1e-10 &&
                !project_ray({.2,.1,-1.},g,pinhole),
            "Independent pinhole replay accepts only front-facing projective coordinates");
    const auto front=unproject(*p,g,pinhole);
    require(front && std::abs((*front)[0]/(*front)[2]-.2)<1e-12 &&
                std::abs((*front)[1]/(*front)[2]-.1)<1e-12 &&
                optical_cell(aperture,*p,g,pinhole,*front,.02) &&
                !optical_cell(aperture,*p,g,pinhole,*front,.15),
            "Independent pinhole replay did not bound an acquired cell");
}

void verify_seam_segment_support() {
    const Vector source_a{.28,.30,.32},source_b{.34,.36,.38};
    const Vector split_a{.30,.32,.34},split_b{.31,.33,.35};
    require(split_seam_excess(source_a,source_b,source_a,source_b,split_a,split_b)<.06,
            "Measured coverage was rejected on the original seam");
    require(split_seam_excess(source_a,Vector{.49,.51,.53},source_a,source_b,split_a,split_b)>.06,
            "A source witness certified a different jump in the encoded raster");
    RgbImage image{101,101,std::vector<std::uint8_t>(3*101*101,110)};
    const Grid grid{101,101,101,101};
    const Lens lens{FisheyeProjection::equidistant,.45,0};
    const Axes front{{{1,0,0},{0,1,0},{0,0,1}}};
    const SensorAperture circle{{50,50},32,5,1,0,101,101,false};
    require(witnessed_seam_segment(image,circle,front,grid,lens,17.5,7.5,false,32,16),
            "The seam proof lost a continuously observed optical rim");
    const auto centre=project_ray(rim_direction(17.5,7.5,32,16),grid,lens);
    require(centre.has_value(),"The seam control does not project");
    const auto p=std::size_t(std::lround(centre->y))*image.width+std::size_t(std::lround(centre->x));
    std::fill_n(image.pixels.begin()+3*p,3,0);
    for (const auto y:{7.,8.}) {
        const auto end=project_ray(rim_direction(17.5,y,32,16),grid,lens);
        require(end && exposed_rim_sample(image,circle,*end),"The dark gap touched a seam endpoint");
    }
    require(!witnessed_seam_segment(image,circle,front,grid,lens,17.5,7.5,false,32,16),
            "Two exposed endpoints certified a dark interval between them");
    const Axes rear{{{-1,0,0},{0,1,0},{0,0,-1}}};
    const SensorAperture whole{{50,50},0,0,1,0,101,101,true};
    require(witnessed_seam_segment(image,whole,rear,grid,lens,31.5,7,true,32,16),
            "A verified rectangular edge lost the longitude wrap");
}

void verify_reference_edge_agreement() {
    const Vector a{.18,.25,.3},b{.62,.50,.43};
    const Vector same_a{.19,.24,.31},same_b{.60,.51,.42};
    require(reference_edge_agreement(a,b,same_a,same_b).has_value(),
            "The same observed step did not receive its third-camera witness");
    require(!reference_edge_agreement(a,b,same_b,same_a),
            "The witness authorized the reversed gradient of another feature");
    const Vector left{.22,.25,.3},right{.58,.50,.43};
    require(!reference_edge_agreement(a,b,left,right),
            "Two separate RGB matches hid a larger gradient error");
}

void verify_floor_geometry_protection() {
    constexpr std::size_t w=8,h=4;
    std::array<std::uint8_t,3*w*h> donors{};
    std::array<std::uint8_t,w*h> pinned{},proposal{};
    const std::size_t centre=w,diagonal=3*w-1,safe=w+4,encoding_failure=3*w+4;
    donors[3*centre]=255;
    protect_floor_donor_windows(w,h,donors,pinned);
    require(std::ranges::count(pinned,std::uint8_t{1})==9 && pinned[diagonal],
            "An original floor donor lost a diagonal sample across the longitude wrap");
    pinned[encoding_failure]=1;
    proposal[diagonal]=proposal[safe]=proposal[encoding_failure]=1;
    const auto selected=select_isolated_spherical_patch(w,h,pinned,proposal);
    require(!selected[diagonal] && selected[safe] && !selected[encoding_failure],
            "Local geometry ignored a certified floor donor or an encoded edge exclusion");
}

void verify_rim_area_weights() {
    constexpr std::size_t height=512;
    for (const auto y : {std::size_t{0},height/2,height-1}) {
        require(rim_solid_angle_fraction(0,y,height)==0 && rim_solid_angle_fraction(0xffff,y,height)==1,
                "Empty or full solid angle did not retain its opacity");
        require(std::abs(rim_solid_angle_fraction(0x3333,y,height)-.5)<1e-12,
                "Two longitude lanes must occupy half the parent area");
        const auto portion=rim_solid_angle_fraction(0x7531,y,height);
        const auto rest=rim_solid_angle_fraction(0x8ace,y,height);
        require(std::abs(portion+rest-1)<1e-12,"Disjoint complementary subcells lost area");
    }
    const auto polar=rim_solid_angle_fraction(0x000f,0,height);
    require(polar<.1 && std::abs(polar-rim_solid_angle_fraction(0xf000,height-1,height))<1e-12,
            "The solid angle at a pole must follow latitude and reflect across the equator");
}

void verify_colour_rim_protection() {
    constexpr std::size_t w=8,h=4;
    const std::array rim{panorama::fisheye_cli::RimCell{2*w,0,128}};
    const auto locked=colour_locks(w,h,{},rim);
    require(std::ranges::count(locked,true)==5 && locked[w] && locked[2*w] &&
                locked[2*w+1] && locked[3*w-1] && locked[3*w],
            "Colour protection missed an edge incident to an accepted rim cell");
    const std::array observed{panorama::fisheye_cli::SubpixelSeamWitness{
        {w+w-1,w,0,1,.5,.02,.03},{},{},{},{},.01}};
    const auto around_seam=colour_locks(w,h,{},{},observed);
    require(around_seam[w-1] && around_seam[w] && around_seam[w+1] && around_seam[2*w-1] && around_seam[3*w-1],
            "Colour adjustment escaped into a subpixel-verified longitude seam");
}

void verify_spherical_colour_patch() {
    constexpr std::size_t w=64,h=32;
    constexpr std::ptrdiff_t radius=4;
    const auto limit=radius*std::numbers::pi/h;
    const auto ray=[](std::size_t pixel) {
        return panorama::equirectangular_direction({double(pixel%w),double(pixel/w)},w,h);
    };
    for (const auto row:{std::size_t(1),h/2,h-2}) {
        const auto centre=row*w;
        const auto origin=ray(centre);
        const auto angle=[&](std::size_t p) {
            const auto sample=ray(p);
            const auto dot=origin.x*sample.x+origin.y*sample.y+origin.z*sample.z;
            return std::acos(std::clamp(dot,-1.,1.));
        };
        std::array<bool,w*h> present{};
        each_angular_colour_sample(w,h,centre,radius,[&](const ColourPatchSample &sample) {
            require(sample.pixel<present.size() && !present[sample.pixel],
                    "A spherical colour patch repeated a longitude");
            present[sample.pixel]=true;
            const auto distance=sample.pixel==centre ? 0. : angle(sample.pixel);
            require(std::abs(std::hypot(sample.u,sample.v)-distance/limit)<1e-10 &&
                        std::abs(sample.weight-(1-distance/limit))<1e-10 && sample.weight>=0.,
                    "Spherical colour coordinates do not have the reported angular radius");
        });
        require(present[centre] && present[centre+w-1] && present[centre+1],
                "A spherical colour patch lost its centre or the longitude wrap");
        for (std::size_t p=0;p<present.size();++p) {
            const auto distance=angle(p);
            if (std::abs(distance-limit)>1e-10)
                require(present[p]==(distance<limit),"Spherical colour patch omitted an observable ray");
        }
    }
}

void verify_minimum_colour_correction() {
    constexpr Vector original{.27,0.,1.},peer{.39,0.,1.};
    const auto table=panorama::detail::native_fisheye::linear_table();
    const auto peer_code=encode(peer)[0];
    LocalColourCorrection model;
    model.offset[0]=.14;
    const auto fits=[&](double step) {
        const auto corrected=scale_unbalanced_colour(model,step).apply(original,1.,0.,0.);
        require(corrected[1]==original[1] && corrected[2]==original[2],
                "Scaling one colour channel modified a protected component");
        return std::abs(corrected[0]-peer[0])<=local_rgb_limit &&
               std::abs(table[encode(corrected)[0]]-table[peer_code])<=local_rgb_limit;
    };
    const auto strength=minimum_colour_strength(fits);
    require(strength && *strength>0. && *strength<1. && fits(*strength) && !fits(*strength-1e-8),
            "The minimum preserved both the linear measurement and the final PNG code");
    require(!minimum_colour_strength([](double){return false;}) &&
                minimum_colour_strength([](double){return true;})==0.,
            "A missing or unnecessary colour correction was assigned a strength");
}

void verify_local_colour_models() {
    verify_spherical_colour_patch();
    verify_minimum_colour_correction();
    const auto table=panorama::detail::native_fisheye::linear_table();
    const Color a{100,100,100},b{101,101,101};
    const auto one_code=table[101]-table[100];
    require(resolved_colour_excess(table,a,b,one_code)==0 &&
                resolved_colour_excess(table,a,b,2*one_code)>0,
            "Encoded rounding was mistaken for a resolvable tonal seam");
    std::vector<LocalColourObservation> gain_data,plane_data;
    std::vector<std::uint8_t> validation;
    for (int y=-6;y<=6;++y)
        for (int x=-6;x<=6;++x) {
            const auto u=x/6.,v=y/6.;
            const auto sector=unsigned(x>=0)+2U*unsigned(y>=0);
            const double signal=.33+.15*u+.08*v;
            const Vector rgb{signal,signal,signal};
            const double transformed=.82*signal+.09;
            const double spatial=signal+.066+.026*u-.019*v;
            gain_data.push_back({rgb,{transformed,transformed,transformed},{},1,u,v,sector});
            plane_data.push_back({rgb,{spatial,spatial,spatial},{},1,u,v,sector});
            validation.push_back(!colour_training_sector(sector));
        }
    const auto affine=fit_local_colour(LocalColourModel::affine,gain_data,validation);
    const auto plane=fit_local_colour(LocalColourModel::plane,plane_data,validation);
    require(measured_rgb_channels({0.,.5,.99999})==2U &&
                measured_rgb_channels({.25,.5,.75})==all_rgb_channels,
            "Quantized black and white entered the channel-wise colour fit");
    const auto red_only=fit_local_colour(LocalColourModel::plane,plane_data,validation,1U);
    require(red_only && plane && red_only->offset[0]==plane->offset[0] &&
                red_only->horizontal[0]==plane->horizontal[0] && red_only->vertical[0]==plane->vertical[0],
            "Selecting one channel changed the supported colour relation");
    const Vector clipped{.5,0.,1.};
    const auto corrected=red_only->apply(clipped,1.,.2,-.4);
    require(corrected[0]!=clipped[0] && corrected[1]==clipped[1] && corrected[2]==clipped[2],
            "A channel-wise model changed a clipped channel outside its measured support");
    require(affine && std::abs(affine->gain[0]-.82)<1e-10 && std::abs(affine->offset[0]-.09)<1e-10,
            "Local affine colour did not recover the independent camera response");
    require(plane && std::abs(plane->offset[0]-.066)<1e-10 &&
                std::abs(plane->horizontal[0]-.026)<1e-10 && std::abs(plane->vertical[0]+.019)<1e-10,
            "Local colour slope missed the separately observed colour field");
    require(std::abs(plane->apply({.3,.3,.3},.5,.2,-.4)[0]-(.3+.5*(.066+.026*.2+.019*.4)))<1e-10,
            "The colour field ignored the spatial falloff at the patch boundary");
    const auto left=affine->apply({.3,.3,.3},.5,.2,-.4);
    const auto right=affine->apply_inverse({.336,.336,.336},.5,.2,-.4);
    require(std::abs(left[0]-.318)<1e-10 && std::abs(right[0]-left[0])<1e-10,
            "Balanced colour failed to meet at the midpoint of equivalent original RGB");
    const auto fixed=plane->apply_inverse({.3,.3,.3},0.,.2,-.4);
    require(fixed==Vector{.3,.3,.3},"The inverse colour correction changed the fixed boundary");
}

#ifdef PANORAMA_HAVE_OPENCV_BLENDING
void verify_full_multiband_precision() {
    constexpr int width=256,height=128;
    cv::Mat rgb(height,width,CV_16SC3);
    for (int y=0;y<height;++y)
        for (int x=0;x<width;++x) {
            const auto code=std::uint8_t(32+(3*x+7*y)%180);
            rgb.at<cv::Vec3s>(y,x)={full_band_input(code),full_band_input(code),full_band_input(code)};
        }
    panorama::ported_cv_blend::MultiBandBlender blender(0,5,CV_32F);
    blender.prepare(cv::Rect(0,0,width,height));
    for (int input=0;input<2;++input) {
        cv::Mat mask(height,width,CV_8UC1,cv::Scalar::all(0));
        mask(cv::Rect(input*width/2,0,width/2,height)).setTo(255);
        blender.feed(rgb,mask,{});
    }
    cv::Mat result,mask;
    blender.blend(result,mask);
    require(cv::countNonZero(mask)==width*height,"Multiband identity changed coverage");
    for (int y=0;y<height;++y)
        for (int x=0;x<width;++x) {
            const auto a=rgb.at<cv::Vec3s>(y,x),b=result.at<cv::Vec3s>(y,x);
            for (int c=0;c<3;++c)
                require(std::abs(full_band_output(a[c])-full_band_output(b[c]))<=1,
                        "Multiband changed the brightness of identical source samples");
        }
}
#endif
} // namespace

int panorama::fisheye_cli::verify_tool(int argc, char **argv) try {
    if (argc==2 && std::string_view(argv[1])=="--verify-local-colour-models") {
        verify_local_colour_models();
        return 0;
    }
    if (argc==2 && std::string_view(argv[1])=="--verify-reference-edge") {
        verify_reference_edge_agreement();
        return 0;
    }
    if (argc==2 && std::string_view(argv[1])=="--verify-colour-rim-protection") {
        verify_colour_rim_protection();
        return 0;
    }
    if (argc==2 && std::string_view(argv[1])=="--verify-seam-segment-support") {
        verify_seam_segment_support();
        return 0;
    }
    if (argc==2 && std::string_view(argv[1])=="--verify-radial-profile-replay") {
        verify_radial_profile_replay();
        return 0;
    }
    if (argc==2 && std::string_view(argv[1])=="--verify-floor-geometry-protection") {
        verify_floor_geometry_protection();
        return 0;
    }
#ifdef PANORAMA_HAVE_OPENCV_BLENDING
    if (argc==2 && std::string_view(argv[1])=="--verify-full-multiband-precision") {
        verify_full_multiband_precision();
        return 0;
    }
    if (argc==2 && std::string_view(argv[1])=="--verify-factory-direct-fallback") {
        constexpr std::size_t w=128, h=64;
        const auto stamp=std::chrono::steady_clock::now().time_since_epoch().count();
        const auto work=fs::temp_directory_path()/("panorama-factory-fallback-"+std::to_string(stamp));
        require(fs::create_directory(work),"Could not create isolated factory test directory");
        struct TemporaryDirectory {
            fs::path path;
            ~TemporaryDirectory() {
                std::error_code error;
                fs::remove_all(path,error);
            }
        } temporary{work};

        const RgbImage rgb{w,h,std::vector<std::uint8_t>(3*w*h,96)};
        const RgbImage alpha{w,h,std::vector<std::uint8_t>(3*w*h,255)};
        RgbImage owner{w,h,std::vector<std::uint8_t>(3*w*h)};
        SphericalComposition basis;
        basis.owner.resize(w*h);
        basis.covered=w*h;
        basis.applied_gains={{1.,1.,1.},{1.,1.,1.}};
        for (std::size_t p=0;p<w*h;++p) {
            basis.owner[p]=(p%w)>=w/2;
            owner.pixels[3*p+1]=basis.owner[p]+1;
        }
        const auto colour=srgb_to_linear(96./255.);
        const SphericalSourceSampler sample=[&](std::size_t,std::size_t,std::size_t) {
            return SphericalSourceSample{{colour,colour,colour},0.};
        };
        const auto direct=work/"direct.png";
        const auto blend=work/"blend";
        write_coverage_png(direct,rgb,alpha);
        const auto selected=blend_factory_capture(std::cerr,direct,blend,owner,basis,sample);
        require(!selected.used_multiband && !selected.initial_blend_conflicts &&
                !fs::exists(blend/"transition-preview.png") && fs::is_regular_file(direct) &&
                selected.selected.safe && selected.selected.conflicts_after==0 &&
                selected.selected.measured_cross_edges==2*h,
                "A withheld multiband candidate must preserve the audited direct factory export");
        return 0;
    }
#endif
    if (argc==2 && std::string_view(argv[1])=="--verify-rim-area-weights") {
        verify_rim_area_weights();
        return 0;
    }
    return panorama::fisheye_cli::verify(argc,argv);
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
