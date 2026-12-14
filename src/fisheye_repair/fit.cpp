#include "input.hpp"
#include "features.hpp"
#include "panorama/detail/fisheye_native_matching.hpp"
#include "panorama/spherical_composition.hpp"
#include <opencv2/calib3d.hpp>
#include <set>

namespace {
namespace sift = panorama::vendor::opencv_features;
constexpr auto degrees=std::numbers::pi/180.;

struct Chart {
    Ray centre,right,down;
    double step;
    int half;
    Ray ray(cv::Point2d p) const {
        return cv::normalize(centre+step*((p.x-half)*right+(p.y-half)*down));
    }
    cv::Point2d pixels(Ray p) const {
        const auto scale=step*centre.dot(p);
        if (scale<=0.) throw std::runtime_error("Tangent chart does not contain selected evidence");
        return {half+right.dot(p)/scale,half+down.dot(p)/scale};
    }
};

struct FeatureSet {
    std::vector<cv::KeyPoint> keys;
    cv::Mat descriptors;
};

FeatureSet extract(const Rig &rig,std::size_t source,std::size_t peer,const Chart &chart,std::string_view mode,
                   const cv::Mat &allowed={}) {
    const auto side=2*chart.half+1;
    cv::Mat map(side,side,CV_32FC2,cv::Scalar(-1,-1)),mask(side,side,CV_8U,cv::Scalar(0)),projected;
    for (int y=0;y<side;++y) for (int x=0;x<side;++x) {
        if (!allowed.empty() && !allowed.at<std::uint8_t>(y,x)) continue;
        const auto ray=chart.ray({double(x),double(y)});
        const auto q=rig.project(source,ray);
        if (!q) continue;
        map.at<cv::Vec2f>(y,x)={float(q->x),float(q->y)};
        if (mode=="--full-apertures" || rig.project(peer,ray)) mask.at<std::uint8_t>(y,x)=255;
    }
    cv::remap(rig.gray.at(source),projected,map,{},cv::INTER_LINEAR,cv::BORDER_CONSTANT);
    if (mode=="--normalize" || mode=="--strict-normalize") cv::createCLAHE()->apply(projected,projected);
    cv::Mat border;
    cv::copyMakeBorder(mask,border,1,1,1,1,cv::BORDER_CONSTANT,cv::Scalar(0));
    const auto safe=sift::precise_mask_distance(border);
    FeatureSet raw,out;
    const auto feature_limit=(mode=="--all-features" || mode=="--normalize" || mode=="--strict-normalize")?0:450;
    sift::detect_sift(projected,mask,feature_limit,raw.keys,raw.descriptors);
    for (std::size_t i=0;i<raw.keys.size();++i) {
        const auto &k=raw.keys[i];
        const auto scale=std::ldexp(1.,static_cast<std::int8_t>(k.octave&255));
        const auto descriptor_radius=(std::ceil(3.*k.size/(2.*scale)*std::numbers::sqrt2*2.5)+2.)*scale;
        const auto required=mode=="--strict-normalize"?descriptor_radius:2*k.size;
        if (safe.at<float>(cvRound(k.pt.y)+1,cvRound(k.pt.x)+1)<required) continue;
        out.keys.push_back(k);
        out.descriptors.push_back(raw.descriptors.row(int(i)));
    }
    return out;
}

struct Track {
    cv::KeyPoint from,to;
    double ambiguity;
};

std::vector<Track> match(const FeatureSet &a,const FeatureSet &b,const Chart &chart) {
    using Neighbours=std::array<sift::Neighbour,2>;
    const Neighbours empty{{{-1,0},{-1,0}}};
    std::vector<Neighbours> forward(a.keys.size(),empty),backward(b.keys.size(),empty);
    const auto offer=[](Neighbours &row,int index,float d) {
        if (row[0].index<0 || d<row[0].distance) {
            row[1]=row[0];
            row[0]={index,d};
        } else if (row[1].index<0 || d<row[1].distance) {
            row[1]={index,d};
        }
    };
    const auto overlap=std::cos(5*degrees);
    std::vector<Ray> first,second;
    for (const auto &k:a.keys) first.push_back(chart.ray(k.pt));
    for (const auto &k:b.keys) second.push_back(chart.ray(k.pt));
    for (std::size_t i=0;i<a.keys.size();++i)
        for (std::size_t j=0;j<b.keys.size();++j) {
            if (first[i].dot(second[j])<overlap) continue;
            const auto distance=float(cv::norm(a.descriptors.row(int(i)),b.descriptors.row(int(j)),cv::NORM_L2));
            offer(forward[i],int(j),distance);
            offer(backward[j],int(i),distance);
        }
    const auto ratio=[](const Neighbours &row) {
        return row[1].index>=0 && row[1].distance>0 ? row[0].distance/row[1].distance : 1.f;
    };
    std::vector<Track> out;
    for (std::size_t i=0;i<forward.size();++i) {
        const auto j=forward[i][0].index;
        if (j<0 || backward[j][0].index!=int(i)) continue;
        const auto score=std::max(ratio(forward[i]),ratio(backward[j]));
        if (score<.8) out.push_back({a.keys[i],b.keys[j],score});
    }
    std::ranges::stable_sort(out,{},&Track::ambiguity);
    std::vector<Track> unique;
    const auto duplicate=[](const Track &a,const Track &b) {
        return cv::norm(a.from.pt-b.from.pt)<3. || cv::norm(a.to.pt-b.to.pt)<3.;
    };
    for (const auto &candidate:out)
        if (std::ranges::none_of(unique,[&](const auto &used){return duplicate(candidate,used);}))
            unique.push_back(candidate);
    return unique;
}

double angle(Ray a,Ray b) { return std::atan2(cv::norm(a.cross(b)),a.dot(b)); }

bool affine_model(std::string_view kind) {return kind=="similarity";}

struct Model {
    cv::Matx33d mapping;
    std::vector<cv::Point2f> hull;
    std::size_t inliers;
};

std::optional<Model> estimate(std::span<const Track> tracks,const Chart &chart,std::string_view kind) {
    if (tracks.size()<4) return {};
    std::vector<cv::Point2f> origin,dest;
    for (const auto &t:tracks) {
        origin.push_back(t.from.pt);
        dest.push_back(t.to.pt);
    }
    cv::Mat inliers;
    const auto limit=2*chart_step/chart.step;
    const auto fit=affine_model(kind) ?
        cv::estimateAffinePartial2D(origin,dest,inliers,cv::RANSAC,limit,2000,.99,10)
        : cv::findHomography(origin,dest,cv::RANSAC,limit,inliers,2000,.99);
    if (fit.empty()) return {};
    Model model{cv::Matx33d::eye(),{},0};
    for (int y=0;y<fit.rows;++y) for (int x=0;x<fit.cols;++x) model.mapping(y,x)=fit.at<double>(y,x);
    std::vector<cv::Point2f> accepted;
    for (std::size_t i=0;i<origin.size();++i)
        if (inliers.at<std::uint8_t>(int(i))) accepted.push_back(origin[i]);
    if (accepted.size()<4) return {};
    model.inliers=accepted.size();
    cv::convexHull(accepted,model.hull);
    return model;
}

std::optional<Ray> mapped(const Chart &chart,const Model &model,cv::Point2d p) {
    if (cv::pointPolygonTest(model.hull,p,false)<0.) return {};
    const auto q=model.mapping*cv::Vec3d(p.x,p.y,1.);
    if (!std::isfinite(q[2]) || std::abs(q[2])<1e-10) return {};
    return chart.ray({q[0]/q[2],q[1]/q[2]});
}

void save_projection(std::ostream &out,const Chart &chart,const Model &model) {
    out<<std::setprecision(17)<<chart.half<<','<<chart.step;
    for (const auto &axis:{chart.centre,chart.right,chart.down})
        for (const auto entry:axis.val) out<<','<<entry;
    for (const auto entry:model.mapping.val) out<<','<<entry;
    out<<'\n';
    for (const auto &point:model.hull) out<<point.x<<','<<point.y<<'\n';
}
}

#include "ground_projection.hpp"
#include "local_closure.hpp"

int panorama_repair_inspect(int argc,char **argv) try {
    const std::string_view operation=argc>=5?argv[4]:"";
    const bool closure=argc==8 && operation=="--closure-hull-cross-strict";
    if (!closure && (argc!=5 || operation!="--normalize"))
        throw std::invalid_argument("Invalid local inspection stage");
    const std::string_view mode="--normalize";
    const Rig rig(argv[1]);
    const auto width=rig.owners.width,height=rig.owners.height;
    const auto proofs=evidence(fs::path(argv[1])/"result");
    std::ifstream input(argv[2]);
    std::string line;
    if (!std::getline(input,line)) throw std::runtime_error("Need remaining colour transitions");
    std::vector<Ray> selected;
    std::vector<Edge> residuals;
    Ray average{};
    std::optional<std::pair<std::size_t,std::size_t>> pair;
    while (std::getline(input,line)) {
        const auto row=split(line);
        const Edge edge{std::stoull(row.at(0)),std::stoull(row.at(1))};
        const auto owners=proofs.at(edge).pair;
        const std::pair ordered{std::min(owners.first,owners.second),std::max(owners.first,owners.second)};
        if (pair && *pair!=ordered) throw std::runtime_error("One camera pair is required");
        pair=ordered;
        average+=selected.emplace_back(edge_ray(width,height,edge));
        residuals.push_back(edge);
    }
    if (!pair || cv::norm(average)<1.e-6) throw std::runtime_error("No tangent chart is supported");
    Chart chart{cv::normalize(average),{}, {},2*std::numbers::pi/width,0};
    const auto yaw=std::atan2(chart.centre[0],chart.centre[2]);
    chart.right={std::cos(yaw),0.,-std::sin(yaw)};
    chart.down=chart.centre.cross(chart.right);
    double extent=0;
    for (const auto &p:selected) {
        const auto q=chart.pixels(p);
        extent=std::max({extent,std::abs(q.x),std::abs(q.y)});
    }
    const auto radius=mixed_seam_chart_radius();
    chart.half=int(std::ceil(extent+std::tan(2*radius)/chart.step));
    const auto a=extract(rig,pair->first,pair->second,chart,closure?"--normalize":mode);
    const auto b=extract(rig,pair->second,pair->first,chart,closure?"--normalize":mode);
    const auto matched=match(a,b,chart);
    const fs::path out(argv[3]);
    fs::create_directories(out);
    std::ofstream metrics(out/"features.json");
    metrics<<"{\"side\":"<<2*chart.half+1<<",\"first_features\":"<<a.keys.size()
           <<",\"second_features\":"<<b.keys.size()<<",\"reciprocal_matches\":"<<matched.size()<<"}\n";
    metrics.close();
    if (!closure) {
        const auto model=estimate(matched,chart,"homography");
        if (!model) throw std::runtime_error("No optically supported local homography");
        std::ofstream output(out/"homography.model.csv");
        save_projection(output,chart,*model);
        output.close();
        if (!output) throw std::runtime_error("Cannot record fitted ground projection");
        return 0;
    }
    using detail::native_fisheye::native_rgb;
    const auto lut=detail::native_fisheye::linear_table();
    const SphericalSourceSampler source=[&](std::size_t f,std::size_t p,std::size_t w)->std::optional<SphericalSourceSample> {
        const auto ray=raster_ray(w,w/2,p);
        const auto xy=rig.project(f,ray);
        if (!xy) return {};
        const auto &m=*rig.cameras[f].model.optical_to_reference;
        return SphericalSourceSample{native_rgb(rig.decoded[f],{xy->x,xy->y},lut),
            1.-(m[2]*ray[0]+m[5]*ray[1]+m[8]*ray[2])};
    };
    SphericalCompositionConfig config;
    config.width=width;
    const auto composition=compose_spherical_samples(rig.cameras.size(),source,config);
    const GroundProjection deployed(rig,argv[5],argv[2],evidence(argv[6]),argv[7],
                                     out/"protected-ground-transitions.csv",true,false,true,true);
    if (deployed.moving()!=pair->first)
        throw std::runtime_error("Expected the recorded inverse projection");
    validate_local_closure(out,rig,chart,deployed,composition,matched,residuals,selected,*pair,true);
    return 0;
} catch (const std::exception &error) {
    std::cerr<<error.what()<<'\n';
    return 2;
}
