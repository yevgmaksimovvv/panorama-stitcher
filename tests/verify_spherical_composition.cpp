#include "native_probe_io.hpp"
#include "json_root_flag.hpp"
#include "panorama/rotation_camera.hpp"
#include <algorithm>
#include <bit>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <numbers>
#include <stb_image.h>

namespace {
using namespace panorama;
using namespace verification::native_io;
using Vector = std::array<long double, 3>;
using Point = std::array<long double, 2>;

std::optional<Point> sensor(const RotationCamera &camera, Vector ray) {
    const auto &r = camera.camera_to_world();
    const auto &k = camera.intrinsics();
    Vector q{};
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            q[i] += r[3*j+i] * ray[j];
    if (!(q[2] > 0))
        return {};
    auto u = k.fx*q[0]/q[2], v = k.fy*q[1]/q[2];
    const long double beta = camera.division_coefficient();
    if (beta != 0) {
        const auto x = std::max(k.cx+.5L,k.width-.5L-k.cx);
        const auto y = std::max(k.cy+.5L,k.height-.5L-k.cy);
        const auto square = x*x+y*y;
        const auto radius = std::sqrt(square), length = std::hypot(u,v);
        if (length > radius/(1+beta))
            return {};
        if (length > 0) {
            long double lo=0,hi=radius;
            for (unsigned j=0;j<75;++j) {
                const auto mid=(lo+hi)/2;
                if (mid/(1+beta*mid*mid/square)<length)
                    lo=mid;
                else
                    hi=mid;
            }
            u *= (lo+hi)/(2*length);
            v *= (lo+hi)/(2*length);
        }
    }
    u += k.cx;
    v += k.cy;
    if (u<-.5L || v<-.5L || u>k.width-.5L || v>k.height-.5L)
        return {};
    return Point{u,v};
}

Vector sample(const RgbImage &image, Point p, const Vector &gain, const std::array<long double,256> &lookup) {
    const auto x=std::clamp(p[0],0.L,static_cast<long double>(image.width-1));
    const auto y=std::clamp(p[1],0.L,static_cast<long double>(image.height-1));
    const auto i=std::size_t(x),j=std::size_t(y);
    Vector colour{};
    for (std::size_t c=0;c<3;++c) {
        for (unsigned dy=0;dy<2;++dy)
            for (unsigned dx=0;dx<2;++dx) {
                const auto offset=3*(std::min(j+dy,image.height-1)*image.width+std::min(i+dx,image.width-1))+c;
                colour[c]+=(dx?x-i:1-(x-i))*(dy?y-j:1-(y-j))*lookup[image.pixels[offset]];
            }
        colour[c]*=gain[c];
    }
    return colour;
}
} // namespace

int main(int argc,char **argv) try {
    require(argc>=5,"Supply SPHERICAL_REVIEW CAMERA_REVIEW ORIGINAL1 ORIGINAL2 ...");
    const fs::path review=argv[1],camera_root=argv[2];
    const bool compare_before=argc>=7 && std::string_view(argv[3])=="--before";
    const int first_input=compare_before?5:3;
    const auto table=camera_csv(camera_root/"cameras.csv",17);
    const auto gains_rows=csv(review/"applied-gains.csv",4);
    require(table.rows.size()==std::size_t(argc-first_input) && gains_rows.size()==table.rows.size(),
            "Original photo/camera/gain counts differ");
    std::vector<RotationCamera> cameras;
    std::vector<RgbImage> originals;
    std::vector<Vector> gains;
    for (std::size_t f=0;f<table.rows.size();++f) {
        const auto &r=table.rows[f],&g=gains_rows[f];
        originals.push_back(read_rgb8(argv[f+first_input]));
        require(index(r[0])==f && index(g[0])==f && std::stoull(r[1])==rgb8_fingerprint(originals.back()),
                "Original RGB changed");
        Homography pose{};
        for (std::size_t i=0;i<pose.size();++i)
            pose[i]=number(r[8+i]);
        cameras.emplace_back(PinholeIntrinsics{index(r[2]),index(r[3]),number(r[4]),number(r[5]),
                                              number(r[6]),number(r[7])},pose,table.division?number(r[17]):0);
        gains.push_back({std::stold(g[1]),std::stold(g[2]),std::stold(g[3])});
    }
    const auto mask=read_rgb8(review/"coverage-bits.png");
    const auto owners=read_rgb8(review/"source-index.png");
    const auto risk=read_rgb8(review/"seam-risk.png");
    int width=0,height=0,channels=0;
    std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> rgba(
        stbi_load((review/"candidate-rgba.png").string().c_str(),&width,&height,&channels,4),stbi_image_free);
    require(rgba && channels==4 && width>0 && height>0 && width==2*height &&
                mask.width==std::size_t(width) && mask.height==std::size_t(height) &&
                owners.width==mask.width && owners.height==mask.height && risk.width==mask.width && risk.height==mask.height,
            "Recorded spherical outputs differ in shape");
    const auto read_metrics=[](const fs::path &path) {
        std::ifstream metrics(path);
        require(bool(metrics),"Missing spherical review metrics");
        return std::string{std::istreambuf_iterator<char>(metrics),{}};
    };
    const auto metrics_value=[](const std::string &json,const std::string &key) {
        const auto name="\""+key+"\":";
        const auto p=json.find(name);
        require(p!=std::string::npos,"Missing metric");
        return std::stold(json.substr(p+name.size()));
    };
    const auto json=read_metrics(review/"metrics.json");
    const auto metric=[&](const auto &key) { return metrics_value(json,key); };
    const auto offset=metric("longitude_offset_radians");
    std::optional<RgbImage> previous_owners;
    if (compare_before) {
        const fs::path before=argv[4];
        const auto previous_mask=read_rgb8(before/"coverage-bits.png");
        previous_owners=read_rgb8(before/"source-index.png");
        require(previous_mask.width==mask.width && previous_mask.height==mask.height &&
                    previous_mask.pixels==mask.pixels &&
                    previous_owners->width==mask.width && previous_owners->height==mask.height &&
                    csv(before/"applied-gains.csv",4)==gains_rows &&
                    camera_csv(before.parent_path()/"cameras/cameras.csv",17).rows==table.rows &&
                    metrics_value(read_metrics(before/"metrics.json"),"longitude_offset_radians")==offset,
                "Repair changed cameras, colour, output chart or observed coverage");
    }
    std::array<long double,256> lookup{};
    for (std::size_t i=0;i<lookup.size();++i) {
        const auto s=i/255.L;
        lookup[i]=s<=.04045L?s/12.92L:std::pow((s+.055L)/1.055L,2.4L);
    }
    const auto pi=std::numbers::pi_v<long double>;
    const auto ray=[&](std::size_t p) -> Vector {
        const auto lon=((p%width+.5L)/width-.5L)*2*pi+offset;
        const auto lat=(.5L-(p/width+.5L)/height)*pi;
        return {std::cos(lat)*std::sin(lon),-std::sin(lat),std::cos(lat)*std::cos(lon)};
    };
    std::size_t covered=0, wrap_edges=0, wrap_switches=0;
    std::size_t reassignments=0;
    unsigned maximum_code_error=0;
    for (std::size_t p=0;p<mask.width*mask.height;++p) {
        std::uint16_t expected_mask=0;
        Vector expected_colour{};
        const auto owner=owners.pixels[3*p];
        const auto direction=ray(p);
        for (std::size_t f=0;f<cameras.size();++f)
            if (const auto point=sensor(cameras[f],direction)) {
                expected_mask|=std::uint16_t(1U<<f);
                if (owner==f+1)
                    expected_colour=sample(originals[f],*point,gains[f],lookup);
            }
        const auto encoded_mask=mask.pixels[3*p]+256*mask.pixels[3*p+1];
        const bool owner_visible=owner>0 && owner<=cameras.size() && (expected_mask&(1U<<(owner-1)));
        require(expected_mask==encoded_mask && rgba.get()[4*p+3]==(expected_mask?255:0) &&
                    (expected_mask?owner_visible:owner==0),
                "Independent source ray coverage or selected aperture differs");
        covered+=expected_mask!=0;
        if (previous_owners) {
            const auto previous=previous_owners->pixels[3*p];
            const bool was_visible=previous>0 && previous<=cameras.size() && (expected_mask&(1U<<(previous-1)));
            require(expected_mask?was_visible:previous==0,"Previous owner disagrees with fixed footprint");
            reassignments+=previous!=owner;
        }
        for (std::size_t c=0;c<3;++c) {
            const auto value=expected_colour[c];
            const auto encoded=value<=.0031308L?12.92L*value:1.055L*std::pow(value,1/2.4L)-.055L;
            const auto code=std::lround(255*std::clamp(encoded,0.L,1.L));
            maximum_code_error=std::max(maximum_code_error,unsigned(std::abs(code-rgba.get()[4*p+c])));
        }
        if (p%width==width-1 && owner && owners.pixels[3*(p-(width-1))]) {
            ++wrap_edges;
            if (owner!=owners.pixels[3*(p-(width-1))])
                ++wrap_switches;
        }
    }
    require(maximum_code_error<=1 && metric("covered_centres")==covered &&
                metric("wrap_neighbour_edges")==wrap_edges && metric("wrap_seam_edges")==wrap_switches,
            "Decoded RGB, coverage or periodic seam counts disagree");
    std::size_t measured_seams=0, conflicts=0, unknown=0;
    std::size_t before_conflicts=0,before_unknown=0,edges_compared=0;
    std::vector<unsigned> evidence(mask.width*mask.height);
    struct Transition {unsigned risk;long double excess;};
    const auto observe=[&](std::size_t p,std::size_t q,const RgbImage &slots)->Transition {
        const auto a=slots.pixels[3*p], b=slots.pixels[3*q];
        if (!a || !b || a==b)
            return {0,0};
        const auto sample_ray=[&](std::size_t f,std::size_t pixel)->std::optional<Vector> {
            const auto point=sensor(cameras[f],ray(pixel));
            if (!point) return {};
            return sample(originals[f],*point,gains[f],lookup);
        };
        const auto left=sample_ray(a-1,p), right=sample_ray(b-1,q);
        require(left && right,"Seam owner outside decoded RGB");
        const auto left_peer=sample_ray(a-1,q), right_peer=sample_ray(b-1,p);
        const bool known=left_peer || right_peer;
        long double excess=0;
        if (known)
            for (std::size_t c=0;c<3;++c) {
                const auto natural=std::max(left_peer?std::abs((*left)[c]-(*left_peer)[c]):0.L,
                    right_peer?std::abs((*right)[c]-(*right_peer)[c]):0.L);
                excess=std::max(excess,std::abs((*left)[c]-(*right)[c])-natural);
            }
        return {!known?3U:excess>.06L?2U:1U,excess};
    };
    const auto check_edge=[&](std::size_t p,std::size_t q) {
        const auto after=observe(p,q,owners);
        measured_seams+=after.risk!=0;
        conflicts+=after.risk==2;
        unknown+=after.risk==3;
        evidence[p]=std::max(evidence[p],after.risk);
        evidence[q]=std::max(evidence[q],after.risk);
        if (previous_owners) {
            const auto before=observe(p,q,*previous_owners);
            require(after.risk<2 || (before.risk==after.risk && after.excess<=before.excess+1e-12L),
                    "Repair created an unmeasured edge or worsened a conflict");
            before_conflicts+=before.risk==2;
            before_unknown+=before.risk==3;
            ++edges_compared;
        }
    };
    for (std::size_t y=0;y<mask.height;++y)
        for (std::size_t x=0;x<mask.width;++x) {
            const auto p=y*mask.width+x;
            check_edge(p,y*mask.width+(x+1)%mask.width);
            if (y+1<mask.height)
                check_edge(p,p+mask.width);
        }
    require(metric("seam_edges")==measured_seams && metric("conflicting_seams")==conflicts &&
                metric("unmeasured_seams")==unknown,"Independent periodic transition evidence differs");
    if (previous_owners)
        require(metric("initial_conflicting_seams")==before_conflicts &&
                    metric("initial_unmeasured_seams")==before_unknown && metric("repaired_source_pixels")==reassignments,
                "Initial failures or repaired pixels disagree");
    constexpr std::array<std::array<std::uint8_t,3>,4> colours{{{0,0,0},{80,220,120},{255,64,32},{240,65,255}}};
    for (std::size_t p=0;p<evidence.size();++p)
        require(std::equal(colours[evidence[p]].begin(),colours[evidence[p]].end(),risk.pixels.begin()+3*p),
                "Saved risk mask suppresses an audited transition");
    const auto cube_path=review/"continuous-coverage.png";
    const bool has_cube=json.find("\"cube_coverage_face_side\":")!=std::string::npos;
    require(has_cube==fs::exists(cube_path),"Continuous coverage data is incomplete");
    std::size_t cube_probes=0;
    std::size_t horizon_probes=0;
    if (has_cube) {
        const auto cube=read_rgb8(cube_path);
        const auto side=std::size_t(metric("cube_coverage_face_side"));
        require(side>=2 && side<=128 && std::has_single_bit(side) &&
                    cube.width==3*side && cube.height==2*side,"Cube map shape differs");
        constexpr std::array<std::array<std::uint8_t,3>,4> palette{
            {{25,31,40},{66,202,147},{228,133,44},{169,100,217}}};
        std::array<std::size_t,4> counts{};
        std::array<long double,2> solid_angle{};
        const auto area_primitive=[](long double u,long double v) {
            return std::atan2(u*v,std::sqrt(1+u*u+v*v));
        };
        for (std::size_t face=0;face<6;++face)
            for (std::size_t y=0;y<side;++y)
                for (std::size_t x=0;x<side;++x) {
                    const auto i=3*((face/3*side+y)*cube.width+face%3*side+x);
                    const auto colour=std::array{cube.pixels[i],cube.pixels[i+1],cube.pixels[i+2]};
                    const auto it=std::find(palette.begin(),palette.end(),colour);
                    require(it!=palette.end(),"Unknown cube coverage tile colour");
                    const auto type=std::size_t(it-palette.begin());
                    ++counts[type];
                    if (type>1)
                        continue;
                    const auto u0=2.L*x/side-1,u1=2.L*(x+1)/side-1;
                    const auto v0=2.L*y/side-1,v1=2.L*(y+1)/side-1;
                    solid_angle[type]+=area_primitive(u1,v1)-area_primitive(u0,v1)-
                                       area_primitive(u1,v0)+area_primitive(u0,v0);
                    for (auto dx : {0.L,.5L,1.L})
                        for (auto dy : {0.L,.5L,1.L}) {
                            const auto u=2*(x+dx)/side-1,v=2*(y+dy)/side-1;
                            const auto a=face%2?-1.L:1.L;
                            const Vector direction=face<2?Vector{a,u,v}:face<4?Vector{u,a,v}:Vector{u,v,a};
                            const bool present=std::ranges::any_of(cameras,[&](const RotationCamera &c) {
                                return sensor(c,direction).has_value();
                            });
                            require(present==(type==1),"Independent cube probe contradicts fully classified tile");
                            ++cube_probes;
                        }
                }
        require(counts[0]==metric("cube_coverage_empty_tiles") && counts[1]==metric("cube_coverage_covered_tiles") &&
                    counts[2]==metric("cube_coverage_mixed_tiles") && counts[3]==metric("cube_coverage_unproved_tiles"),
                "Cube map counts disagree");
        const bool full=counts[1]==6*side*side;
        require(full==verification::json_root_flag(json,"continuous_nominal_coverage_certified") &&
                    (full && verification::json_root_flag(json,"ordered_ring_geometry_supported"))==
                    verification::json_root_flag(json,"continuous_spherical_coverage_certified"),
                "Nominal coverage or geometry gate silently changed");
        const auto lower=metric("nominal_solid_angle_fraction_lower"),upper=metric("nominal_solid_angle_fraction_upper");
        require(lower>=0 && upper<=1 && lower<=upper && upper+1e-9L>=solid_angle[1]/(4*pi) &&
                    lower<=1-solid_angle[0]/(4*pi)+1e-9L,
                "Coverage bounds contradict independent area of completed cube tiles");
    }
    if (json.find("\"nominal_horizon_reference\":")!=std::string::npos &&
        verification::json_root_flag(json,"nominal_horizon_continuously_covered")) {
        const auto ref=std::size_t(metric("nominal_horizon_reference"));
        require(ref<cameras.size(),"Missing horizon reference camera");
        const auto &r=cameras[ref].camera_to_world();
        constexpr std::size_t samples=16384;
        for (std::size_t i=0;i<samples;++i) {
            const long double phase=2*pi*(i+.375L)/samples;
            const auto x=std::sin(phase),z=std::cos(phase);
            const Vector direction{r[0]*x+r[2]*z,r[3]*x+r[5]*z,r[6]*x+r[8]*z};
            require(std::ranges::any_of(cameras,[&](const auto &c){return sensor(c,direction).has_value();}),
                    "Independent denser horizon scan refutes certified coverage");
            ++horizon_probes;
        }
    }
    std::cout<<"{\"all_rgba_pixels_checked\":"<<mask.width*mask.height
             <<",\"covered_centres\":"<<covered<<",\"measured_wrap_neighbours\":"<<wrap_edges
             <<",\"cross_source_wrap_edges\":"<<wrap_switches
             <<",\"seam_edges_checked\":"<<measured_seams<<",\"conflicts\":"<<conflicts<<",\"unmeasured\":"<<unknown
             <<",\"maximum_rgb8_error\":"<<maximum_code_error;
    if (previous_owners)
        std::cout<<",\"initial_conflicts\":"<<before_conflicts<<",\"initial_unmeasured\":"<<before_unknown
                 <<",\"changed_sources\":"<<reassignments<<",\"periodic_edges_compared_before_after\":"<<edges_compared;
    if (has_cube)
        std::cout<<",\"independent_cube_face_rays_checked\":"<<cube_probes;
    if (horizon_probes)
        std::cout<<",\"independent_horizon_probes\":"<<horizon_probes;
    std::cout<<"}\n";
} catch(const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
