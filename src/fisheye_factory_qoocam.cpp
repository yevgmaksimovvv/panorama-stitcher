#include "fisheye_factory_qoocam.hpp"
#include "fisheye_factory_orientation.hpp"
#include "fisheye_verification_error.hpp"

#include <opencv2/imgproc.hpp>

#include <bit>
#include <fstream>
#include <iomanip>
#include <numbers>
#include <set>

namespace panorama::fisheye_cli {
namespace {

using capture_calibration::Ray;
using capture_calibration::Rotation;
using capture_calibration::detail::expect;
using Bytes=std::span<const std::uint8_t>;

std::vector<std::uint8_t> read_exif(const std::filesystem::path &file) {
    std::ifstream in(file,std::ios::binary);
    if(in.get()!=0xff || in.get()!=0xd8)
        return {};
    constexpr std::size_t limit=1024*1024;
    std::size_t inspected=2;
    while(inspected<limit && in.get()==0xff) {
        int marker=in.get();
        ++inspected;
        while(marker==0xff && inspected<limit) {
            marker=in.get();
            ++inspected;
        }
        if(marker<0xc0 || marker==0xda || marker==0xd9)
            break;
        const auto a=in.get(),b=in.get();
        if(a<0 || b<0)
            break;
        const std::size_t size=(a<<8)|b;
        if(size<2 || size>limit-inspected)
            break;
        inspected+=size;
        if(marker!=0xe1) {
            in.ignore(size-2);
            continue;
        }
        std::vector<std::uint8_t> data(size-2);
        if(!in.read(reinterpret_cast<char *>(data.data()),data.size()))
            break;
        constexpr std::string_view signature("Exif\0\0",6);
        if(std::string_view(reinterpret_cast<const char *>(data.data()),data.size()).starts_with(signature))
            return {data.begin()+signature.size(),data.end()};
    }
    return {};
}

std::string_view maker_note(Bytes data) {
    if(data.size()<8 || !((data[0]=='I' && data[1]=='I') || (data[0]=='M' && data[1]=='M')))
        return {};
    const bool little=data[0]=='I';
    const auto number=[&](std::size_t offset,std::size_t bytes) {
        std::uint32_t value=0;
        for(std::size_t i=0;i<bytes;++i)
            value=(value<<8)|data[offset+(little?bytes-1-i:i)];
        return value;
    };
    const auto find=[&](std::size_t dir,unsigned tag)->std::optional<std::size_t> {
        if(dir<8 || dir>data.size()-2)
            return {};
        const auto count=number(dir,2);
        if(count>(data.size()-dir-2)/12)
            return {};
        for(std::size_t n=0;n<count;++n) {
            const auto entry=dir+2+12*n;
            if(number(entry,2)==tag)
                return entry;
        }
        return {};
    };
    if(number(2,2)!=42)
        return {};
    const auto exif=find(number(4,4),0x8769);
    if(!exif || number(*exif+2,2)!=4 || number(*exif+4,4)!=1)
        return {};
    const auto entry=find(number(*exif+8,4),0x927c);
    if(!entry || number(*entry+2,2)!=7)
        return {};
    const auto length=number(*entry+4,4), offset=number(*entry+8,4);
    if(length<=4 || offset>data.size() || length>data.size()-offset)
        return {};
    return {reinterpret_cast<const char *>(data.data()+offset),length};
}

struct Record {
    capture_calibration::Lens lens;
    Rotation rotation;
    std::uint32_t width,height;
};

Record decode(std::string_view encoded,std::size_t expected) {
    constexpr std::size_t bytes=113;
    expect(encoded.size()==1+2*bytes && encoded.front()==char('1'+expected),"Invalid QooCam lens record size or ID");
    std::array<std::uint8_t,bytes> raw{};
    for(std::size_t i=0;i<raw.size();++i) {
        unsigned value=0;
        const auto *at=encoded.data()+1+2*i;
        const auto converted=std::from_chars(at,at+2,value,16);
        expect(converted.ec==std::errc{} && converted.ptr==at+2,"Invalid QooCam lens record hex");
        raw[i]=std::uint8_t(value);
    }
    expect(std::string_view(reinterpret_cast<const char *>(raw.data()),12)=="KaNDaOC@mERa" &&
           raw[12]==0xe0 && raw[13]==0x31 && raw[14]==0x32 && raw[15]==expected,
           "Unsupported QooCam lens record version");
    const auto u32=[&](std::size_t at){return capture_calibration::detail::le32(raw.data()+at);};
    const auto real=[&](std::size_t at) {
        const auto value=std::bit_cast<float>(u32(at));
        expect(std::isfinite(value),"Non-finite QooCam lens coefficient");
        return double(value);
    };

    Record record{};
    record.width=u32(16);
    record.height=u32(20);
    auto &lens=record.lens;
    lens.fx=lens.fy=real(24);
    lens.cx=real(28);
    lens.cy=real(32);
    lens.radial={real(36),real(40),real(44)};
    lens.angular_limit=u32(100)*std::numbers::pi/360.;
    lens.type=2100;
    expect(record.width>=2 && record.width<=std::uint32_t(std::numeric_limits<int>::max()) &&
           record.width%2==0 && record.height==record.width/2 &&
           lens.cx>=0. && lens.cx<record.width && lens.cy>=0. && lens.cy<record.height &&
           lens.fx>0. && lens.angular_limit>std::numbers::pi/2. && lens.angular_limit<2.*std::numbers::pi/3.,
           "Unsupported QooCam lens dimensions or field of view");
    // This record layout has a fifth-order angular polynomial. Its derivative
    // is quadratic in theta squared and must stay positive over the aperture.
    const auto [k3,k5,k7]=lens.radial;
    expect(k7==0.,"Unsupported higher-order QooCam radial polynomial");
    const auto end=lens.angular_limit*lens.angular_limit;
    const auto derivative=[&](double t){return 1.+t*(3.*k3+5.*k5*t);};
    const double vertex=k5>0.?std::clamp(-3.*k3/(10.*k5),0.,end):end;
    expect(std::min(derivative(end),derivative(vertex))>0.,"Non-monotone QooCam radial polynomial");
    for(std::size_t i=0;i<9;++i)
        record.rotation.val[i]=real(52+4*i);
    expect(cv::norm(record.rotation*record.rotation.t()-Rotation::eye())<1.e-4 &&
           std::abs(cv::determinant(record.rotation)-1.)<1.e-4,"Invalid QooCam rotation matrix");
    return record;
}

constexpr int chart_width=1024,chart_height=512;
constexpr int half=12,radius=18,fold_size=96;
constexpr double tolerance=4.*std::numbers::pi/chart_width;

struct Layer {
    cv::Mat grey,valid,features;
};

struct Match {
    cv::Point a,b;
    Ray first,second;
    int tile;
    bool held_out;
};

Ray chart_ray(cv::Point p) {
    const auto ray=equirectangular_direction({double(p.x),double(p.y)},chart_width,chart_height);
    return {ray.x,ray.y,ray.z};
}

Layer project_layer(const FactoryCapture &capture,std::size_t f,const Rotation &rotation) {
    const auto &source=capture.image[f];
    cv::Mat map(chart_height,chart_width,CV_32FC2,cv::Scalar(-1.,-1.));
    cv::Mat valid(chart_height,chart_width,CV_8UC1,cv::Scalar(0));
    for(int y=0;y<chart_height;++y)
        for(int x=0;x<chart_width;++x) {
            const auto at=capture_calibration::project(capture.calibration.lenses[f],rotation*chart_ray({x,y}));
            if(!at || !capture.aperture[f].contains_interpolation_taps({at->x,at->y}))
                continue;
            map.at<cv::Vec2f>(y,x)={float(at->x),float(at->y)};
            valid.at<std::uint8_t>(y,x)=255;
        }
    const cv::Mat rgb(int(source.height),int(source.width),CV_8UC3,const_cast<std::uint8_t*>(source.pixels.data()));
    cv::Mat original,grey;
    cv::cvtColor(rgb,original,cv::COLOR_RGB2GRAY);
    cv::remap(original,grey,map,{},cv::INTER_LINEAR);
    Layer layer{grey,{},{}};
    cv::erode(valid,layer.valid,cv::getStructuringElement(cv::MORPH_RECT,{2*half+1,2*half+1}),
              {},1,cv::BORDER_CONSTANT,cv::Scalar(0));
    cv::Mat f32,low,x,y;
    grey.convertTo(f32,CV_32F);
    cv::GaussianBlur(f32,low,{0,0},3.);
    f32-=low;
    cv::Sobel(f32,x,CV_32F,1,0,3,.125);
    cv::Sobel(f32,y,CV_32F,0,1,3,.125);
    cv::merge(std::vector<cv::Mat>{f32,x,y},layer.features);
    return layer;
}

std::optional<cv::Point> locate(const Layer &first,const Layer &second,cv::Point target,cv::Point hint) {
    const auto patch=cv::Rect(target-cv::Point(half,half),cv::Size(2*half+1,2*half+1));
    const auto region=cv::Rect(hint-cv::Point(half+radius,half+radius),
                               cv::Size(2*(half+radius)+1,2*(half+radius)+1));
    const cv::Rect bounds(0,0,chart_width,chart_height);
    if((region&bounds)!=region || (patch&bounds)!=patch || !first.valid.at<std::uint8_t>(target))
        return {};
    cv::Mat scores;
    cv::matchTemplate(second.features(region),first.features(patch),scores,cv::TM_CCOEFF_NORMED);
    const auto base=region.tl()+cv::Point(half,half);
    scores.setTo(-1,second.valid(cv::Rect(base,scores.size()))==0);
    cv::Point best;
    double peak,alternative;
    cv::minMaxLoc(scores,nullptr,&peak,nullptr,&best);
    scores(cv::Rect(best-cv::Point(4,4),cv::Size(9,9))&cv::Rect(0,0,scores.cols,scores.rows)).setTo(-1);
    cv::minMaxLoc(scores,nullptr,&alternative);
    if(peak<.63 || peak-alternative<.04)
        return {};
    return base+best;
}

enum class MatchPartition { independent_tiles,whole_overlap };

std::vector<Match> find_matches(const Layer &first,const Layer &second,
                               MatchPartition partition=MatchPartition::independent_tiles) {
    std::vector<cv::Point2f> corners;
    cv::goodFeaturesToTrack(first.grey,corners,1200,.005,10,first.valid&second.valid);
    std::vector<Match> matches;
    const bool tiled=partition==MatchPartition::independent_tiles;
    for(const cv::Point a:corners) {
        // Search and reverse windows stay in the same spatial fold. Fits
        // use the checkerboard's even tiles and verify the other tiles.
        constexpr int margin=radius+half;
        if(tiled && (a.x%fold_size<margin || a.x%fold_size>=fold_size-margin ||
                     a.y%fold_size<margin || a.y%fold_size>=fold_size-margin))
            continue;
        const auto b=locate(first,second,a,a);
        if(!b || (tiled && (a.x/fold_size!=b->x/fold_size || a.y/fold_size!=b->y/fold_size)))
            continue;
        const auto back=locate(second,first,*b,a);
        if(!back || cv::norm(*back-a)>2.)
            continue;
        const int x=a.x/fold_size,y=a.y/fold_size;
        matches.push_back({a,*b,chart_ray(a),chart_ray(*b),y*((chart_width+fold_size-1)/fold_size)+x,(x+y)%2!=0});
    }
    return matches;
}

Rotation fit_rotation(std::span<const Match> matches) {
    Rotation covariance=Rotation::zeros();
    for(const auto &m:matches)
        if(!m.held_out)
            covariance+=m.second*m.first.t();
    Rotation left,right,proper=Rotation::eye();
    cv::Vec3d singular;
    cv::SVD::compute(covariance,singular,left,right);
    proper(2,2)=cv::determinant(left*right)<0.?-1.:1.;
    return left*proper*right;
}

struct Support {
    std::size_t windows=0,aligned=0,tiles=0;
    double p95=-1.;
    bool verified() const {return windows>=8 && aligned*5>=windows*4 && tiles>=3;}
};
double angular_error(const Match &m,const Rotation &rotation) {
    const auto ray=rotation*m.first;
    return std::atan2(cv::norm(ray.cross(m.second)),ray.dot(m.second));
}

Support check(std::span<const Match> matches,const Rotation &rotation,bool held_out) {
    std::vector<double> errors;
    std::set<int> tiles;
    for(const auto &m:matches)
        if(m.held_out==held_out) {
            const auto residual=angular_error(m,rotation);
            errors.push_back(residual);
            if(residual<=tolerance)
                tiles.insert(m.tile);
        }
    std::ranges::sort(errors);
    return {errors.size(),std::size_t(std::ranges::upper_bound(errors,tolerance)-errors.begin()),tiles.size(),
            errors.empty()?-1.:errors[(errors.size()-1)*95/100]*180./std::numbers::pi};
}

struct Candidate {
    std::array<Rotation,2> cameras{};
    std::vector<Match> windows,replay;
    Support initial,training,validation,rechecked;
    Rotation adjustment=Rotation::eye();
    bool accepted=false;
};

Candidate examine(const FactoryCapture &capture,std::array<Rotation,2> cameras) {
    Candidate candidate;
    candidate.cameras=cameras;
    const auto first=project_layer(capture,0,cameras[0]);
    candidate.windows=find_matches(first,project_layer(capture,1,cameras[1]));
    const auto identity=Rotation::eye();
    candidate.initial=check(candidate.windows,identity,true);
    const auto nominal_training=check(candidate.windows,identity,false);
    if(nominal_training.windows<8)
        return candidate;
    if(!nominal_training.verified())
        candidate.adjustment=fit_rotation(candidate.windows);
    candidate.training=check(candidate.windows,candidate.adjustment,false);
    candidate.validation=check(candidate.windows,candidate.adjustment,true);
    if(!candidate.training.verified() || !candidate.validation.verified() ||
       candidate.validation.aligned<candidate.initial.aligned ||
       (candidate.initial.p95>=0. && candidate.validation.p95>candidate.initial.p95+1.e-10))
        return candidate;
    candidate.cameras[1]=cameras[1]*candidate.adjustment;
    candidate.replay=find_matches(first,project_layer(capture,1,candidate.cameras[1]));
    candidate.rechecked=check(candidate.replay,identity,true);
    candidate.accepted=candidate.rechecked.verified();
    return candidate;
}

void write_support(std::ostream &out,std::string_view name,const Support &score) {
    out<<'"'<<name<<"\":{\"windows\":"<<score.windows<<",\"within_two_pixels\":"<<score.aligned
       <<",\"supported_tiles\":"<<score.tiles<<",\"p95_degrees\":"<<score.p95<<'}';
}

bool diagnose_v6_parallax(const FactoryCapture &capture,const std::filesystem::path &logs) {
    const Ray baseline=Ray(capture.calibration.lenses[1].translation.data())-
                       Ray(capture.calibration.lenses[0].translation.data());
    const auto separation=cv::norm(baseline);
    if(!(separation>0.) || !std::isfinite(separation))
        return false;
    const auto matches=find_matches(project_layer(capture,0,capture.camera[0]),
                                    project_layer(capture,1,capture.camera[1]),MatchPartition::whole_overlap);
    struct OverlapSupport {
        std::size_t observations=0,rotation_aligned=0,stereo_aligned=0;
        std::set<int> tiles;
    };
    std::array<OverlapSupport,2> sides;
    std::ofstream windows(logs/"factory-v6-parallax-windows.csv");
    windows<<"chart_x0,chart_y0,chart_x1,chart_y1,native_x0,native_y0,native_x1,native_y1,"
             "rotation_error_degrees,epipolar_error_degrees,"
             "positive_depth_both,stereo_within_two_pixels\n"<<std::setprecision(17);
    for(const auto &m:matches) {
        auto &side=sides[m.a.x>=chart_width/2];
        ++side.observations;
        const auto rotation_error=angular_error(m,Rotation::eye());
        side.rotation_aligned+=rotation_error<=tolerance;
        const auto normal=baseline.cross(m.first);
        const auto normal_length=cv::norm(normal);
        if(!(normal_length>1.e-9))
            continue;
        const auto transverse=std::asin(std::clamp(std::abs(m.second.dot(normal))/normal_length,0.,1.));
        const auto dot=m.first.dot(m.second);
        const auto first=m.first.dot(baseline),second=m.second.dot(baseline);
        // Solve first_ray * depth0 - second_ray * depth1 = baseline.
        // Both depths must be positive in the same physical interpretation.
        const bool positive=1.-dot*dot>1.e-9 && first-dot*second>0. && dot*first-second>0.;
        const bool consistent=positive && transverse<=tolerance;
        if(consistent) {
            ++side.stereo_aligned;
            side.tiles.insert(m.tile);
        }
        const auto a=capture_calibration::project(capture.calibration.lenses[0],capture.camera[0]*m.first);
        const auto b=capture_calibration::project(capture.calibration.lenses[1],capture.camera[1]*m.second);
        expect(a && b,"V6 source diagnostic lost a native ray");
        windows<<m.a.x<<','<<m.a.y<<','<<m.b.x<<','<<m.b.y<<','
               <<a->x<<','<<a->y<<','<<b->x<<','<<b->y<<','
               <<rotation_error*180./std::numbers::pi<<','<<transverse*180./std::numbers::pi<<','
               <<positive<<','<<consistent<<'\n';
    }
    const bool supported=std::ranges::all_of(sides,[](const OverlapSupport &s) {
        return Support{s.observations,s.stereo_aligned,s.tiles.size()}.verified() &&
               s.rotation_aligned*5<s.observations*4;
    });
    std::ofstream proof(logs/"factory-v6-parallax.json");
    proof<<"{\"status\":\""<<(supported?"depth_dependent_displacement":"inconclusive")<<"\",\"chart_width\":"
         <<chart_width<<",\"chart_height\":"<<chart_height<<",\"tolerance_degrees\":"<<std::setprecision(17)
         <<tolerance*180./std::numbers::pi<<",\"factory_translation\":["<<baseline[0]<<','<<baseline[1]
         <<','<<baseline[2]<<"],\"sides\":[";
    for(std::size_t i=0;i<sides.size();++i) {
        const auto &s=sides[i];
        if(i)proof<<',';
        proof<<"{\"windows\":"<<s.observations<<",\"rotation_within_two_pixels\":"<<s.rotation_aligned
             <<",\"positive_depth_and_epipolar_within_two_pixels\":"<<s.stereo_aligned
             <<",\"supported_tiles\":"<<s.tiles.size()<<'}';
    }
    proof<<"],\"coordinates\":\"factory-v6-parallax-windows.csv\"}\n";
    proof.close();
    windows.close();
    expect(proof && windows,"Could not save V6 parallax evidence");
    return supported;
}
}

std::optional<QooCamCalibration> read_qoocam_calibration(const std::filesystem::path &file) {
    const auto exif=read_exif(file);
    const auto note=maker_note(exif);
    if(note.find("PRODUCT=QOOCAM ")==note.npos)
        return {};
    const auto mode=note.find(" MODE=");
    expect(mode!=note.npos,"QooCam JPEG lacks its capture mode");
    const auto mode_value=note.substr(mode+6);
    expect(mode_value.starts_with("1") && (mode_value.size()==1 || mode_value[1]==' ' || mode_value[1]=='\0'),
           "QooCam JPEG is outside the supported spherical capture mode");
    const auto field=note.find(" LENS=");
    expect(field!=note.npos,"QooCam JPEG lacks the factory LENS field");
    auto values=note.substr(field+6);
    values=values.substr(0,values.find_first_not_of("0123456789abcdefABCDEF_"));
    std::array<Record,3> records;
    for(std::size_t i=0;i<records.size();++i) {
        const auto separator=values.find('_');
        expect((separator==values.npos)==(i+1==records.size()),"QooCam lens record count is not three");
        records[i]=decode(values.substr(0,separator),i);
        if(separator!=values.npos)
            values.remove_prefix(separator+1);
    }
    const auto width=records[0].width,height=records[0].height;
    QooCamCalibration calibration{};
    calibration.optics.width=int(width);
    calibration.optics.height=int(height);
    std::optional<std::size_t> left;
    for(std::size_t i=0;i<records.size();++i) {
        expect(records[i].width==width && records[i].height==height,"QooCam lens dimensions disagree");
        if(records[i].lens.cx<width/2.) {
            expect(!left,"QooCam metadata has multiple left sensors");
            left=i;
        }
    }
    expect(left.has_value(),"QooCam metadata lacks the left sensor");
    std::optional<std::size_t> right;
    for(std::size_t i=0;i<records.size();++i) {
        if(i==*left || records[i].rotation.row(2).dot(records[*left].rotation.row(2))>-.98)
            continue;
        expect(!right,"QooCam metadata has multiple opposing right sensors");
        right=i;
    }
    expect(right.has_value(),"QooCam metadata lacks a unique opposing right sensor");
    for(std::size_t f=0;f<2;++f) {
        const auto &record=records[f==0?*left:*right];
        calibration.optics.lenses[f]=record.lens;
        calibration.optics.lenses[f].cx-=f*(width/2.);
        calibration.camera[f]=record.rotation;
    }
    return calibration;
}

void verify_qoocam_alignment(FactoryCapture &capture,const std::filesystem::path &logs) {
    const auto ordinary=examine(capture,capture.camera);
    auto mirrored_cameras=capture.camera;
    mirrored_cameras[0]=mirrored_cameras[0]*Rotation(-1.,0.,0.,0.,1.,0.,0.,0.,1.);
    const auto reflected=examine(capture,mirrored_cameras);
    const bool unique=ordinary.accepted!=reflected.accepted;
    std::ofstream proof(logs/"qoocam-alignment.json"),windows(logs/"qoocam-alignment-windows.csv");
    proof<<std::boolalpha<<std::setprecision(17)<<"{\"status\":\""
         <<(unique?"selected":ordinary.accepted?"ambiguous_parity":"insufficient_source_alignment")
         <<"\",\"chart_width\":"<<chart_width<<",\"selected_reflected_left\":";
    if(unique)proof<<reflected.accepted;
    else proof<<"null";
    windows<<"hypothesis,stage,split,x0,y0,x1,y1,error_degrees\n"<<std::setprecision(17);
    const auto write=[&](std::string_view name,const Candidate &c) {
        proof<<",\""<<name<<"\":{\"accepted\":"<<c.accepted<<',';
        write_support(proof,"initial_heldout",c.initial);
        proof<<',';
        write_support(proof,"training",c.training);
        proof<<',';
        write_support(proof,"heldout",c.validation);
        proof<<',';
        write_support(proof,"remeasured_heldout",c.rechecked);
        proof<<'}';
        const auto list=[&](std::span<const Match> list,std::string_view stage,const Rotation &fit) {
            for(const auto &m:list)
                windows<<name<<','<<stage<<','<<(m.held_out?"heldout":"training")<<','<<m.a.x<<','<<m.a.y
                       <<','<<m.b.x<<','<<m.b.y<<','<<angular_error(m,fit)*180./std::numbers::pi<<'\n';
        };
        list(c.windows,"fitted",c.adjustment);
        list(c.replay,"remeasured",Rotation::eye());
    };
    write("ordinary",ordinary);
    write("reflected_left",reflected);
    proof<<"}\n";
    proof.close();
    windows.close();
    expect(proof && windows,"Could not save QooCam source proof");
    if(!unique)
        throw GeometryNotVerified("QooCam sensor alignment or parity not confirmed. See logs/qoocam-alignment.json");
    capture.camera=reflected.accepted?reflected.cameras:ordinary.cameras;
}

void verify_v6_alignment(FactoryCapture &capture,const std::filesystem::path &logs) {
    const auto candidate=examine(capture,capture.camera);
    std::ofstream proof(logs/"factory-v6-alignment.json"),windows(logs/"factory-v6-alignment-windows.csv");
    proof<<std::boolalpha<<std::setprecision(17)
         <<"{\"status\":\""<<(candidate.accepted?"selected":"insufficient_source_alignment")
         <<"\",\"chart_width\":"<<chart_width<<',';
    write_support(proof,"initial_heldout",candidate.initial);
    proof<<',';
    write_support(proof,"training",candidate.training);
    proof<<',';
    write_support(proof,"heldout",candidate.validation);
    proof<<',';
    write_support(proof,"remeasured_heldout",candidate.rechecked);
    proof<<"}\n";
    windows<<"stage,split,x0,y0,x1,y1,error_degrees\n"<<std::setprecision(17);
    const auto list=[&](std::span<const Match> rows,std::string_view stage,const Rotation &fit) {
        for(const auto &m:rows)
            windows<<stage<<','<<(m.held_out?"heldout":"training")<<','<<m.a.x<<','<<m.a.y<<','
                   <<m.b.x<<','<<m.b.y<<','<<angular_error(m,fit)*180./std::numbers::pi<<'\n';
    };
    list(candidate.windows,"fitted",candidate.adjustment);
    list(candidate.replay,"remeasured",Rotation::eye());
    proof.close();
    windows.close();
    expect(proof && windows,"Could not save V6 source proof");
    if(!candidate.accepted && diagnose_v6_parallax(capture,logs))
        throw std::runtime_error("V6 overlap shows depth-dependent displacement. See logs/factory-v6-parallax.json");
    expect(candidate.accepted,"V6 sensor alignment not confirmed. See logs/factory-v6-alignment.json");
    capture.camera=candidate.cameras;
}

}
