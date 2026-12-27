#include "fisheye_commands.hpp"
#include "fisheye_floor_selection.hpp"
#include "native_probe_io.hpp"
#include "fisheye_profile_io.hpp"
#include "panorama/detail/fisheye_native_matching.hpp"
#include "panorama/detail/jacobi9.hpp"
#include "panorama/detail/native_harris_queries.hpp"
#include "panorama/detail/raster_canvas.hpp"
#include "panorama/fisheye_aperture.hpp"
#include "panorama/spherical_capacity.hpp"
#include "panorama/detail/match_groups.hpp"
#include "panorama/fisheye_device_aperture.hpp"
#include "panorama/fisheye_floor_gain.hpp"
#include "panorama/fisheye_plane.hpp"
#include "panorama/native_blend.hpp"
#include "panorama/resampling.hpp"

#include <opencv2/core.hpp>
#include "features.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <numbers>
#include <set>
#include <queue>
#include <regex>
#include <memory>
#include <tuple>
#include <stb_image.h>

using namespace panorama;
using namespace verification::native_io;

constexpr int optical_black_code = 8;
constexpr double ground_chart_extent = 2;

Direction3d transform(const Homography &m,Direction3d d,bool transpose=false) {
    const std::array v{d.x,d.y,d.z};
    std::array<double,3> o{};
    for (int j=0;j<3;++j) for (int k=0;k<3;++k)
        o[j]+=m[transpose? k*3+j:j*3+k]*v[k];
    return {o[0],o[1],o[2]};
}

struct SampledFrame {
    cv::Mat gray,valid;
    FisheyeSensor lens;
};
struct Chart {
    cv::Mat gray,mask;
    std::optional<double> pixels_per_unit;
    Point2d center;
};
struct Features {
    std::vector<Point2d> positions;
    cv::Mat descriptors;
};

bool acquired_ground_taps(const RgbImage &image,const std::optional<FisheyeAcquiredAperture> &aperture,
                          Point2d p,Direction3d ray) {
    if (aperture)
        return aperture->contains_interpolation_taps(p);
    // Local evidence feeds matching and verification. It cannot certify the
    // full aperture or allow composition from an otherwise uncertified frame.
    return ray.z > 0 && std::max(std::abs(ray.x),std::abs(ray.y)) <= ground_chart_extent*ray.z &&
           illuminated_fisheye_taps(image,p);
}

void verify_acquired_ground_taps() {
    RgbImage image{19,19,std::vector<std::uint8_t>(3*19*19,100)};
    const Direction3d near_axis{.2,.4,1};
    const Point2d fractional{8.25,8.25};
    require(acquired_ground_taps(image,{},fractional,near_axis),"Observed central RGB taps were rejected");
    image.pixels[3*(8*19+9)+1] = optical_black_code;
    require(!acquired_ground_taps(image,{},fractional,near_axis) &&
                acquired_ground_taps(image,{},{8,8},near_axis),
            "The attached floor accepted a black tap or rejected an exact acquired sample");
    require(!acquired_ground_taps(image,{},{8,8},{2.01,0,1}) &&
                !acquired_ground_taps(image,{},{-.01,8},near_axis) &&
                !acquired_ground_taps(image,{},{8,8},{0,0,-1}),
            "The diagnostic escaped the acquired sensor or central chart");
    const FisheyeAcquiredAperture rectangle{image.width,image.height,{}};
    require(acquired_ground_taps(image,rectangle,fractional,near_axis),
            "Local matching changed the optical authority of a certified dark scene");
    require(illuminated_fisheye_footprint(image,{8,8},0) &&
                !illuminated_fisheye_footprint(image,{8,8},.01) &&
                illuminated_fisheye_footprint(image,{14.25,8.25},2) &&
                !illuminated_fisheye_footprint(image,{17,8},2),
            "A whole angular footprint accepted a black or out-of-sensor tap");
}

cv::Mat support(const cv::Mat &gray) {
    // Same detector mask in both arms. Only low-code pixels linked to the
    // image exterior are suppressed. This is not a physical aperture proof.
    cv::Mat dark,border,mask;
    cv::compare(gray,optical_black_code,dark,cv::CMP_LE);
    cv::copyMakeBorder(dark,border,1,1,1,1,cv::BORDER_CONSTANT,cv::Scalar(255));
    panorama::vendor::opencv_features::fill_equal_region_8(border,{0,0},128);
    cv::compare(border(cv::Rect(1,1,gray.cols,gray.rows)),128,mask,cv::CMP_NE);
    return mask;
}
Direction3d stereo_ray(Point2d p) {
    const auto v = .25*(p.x*p.x+p.y*p.y);
    return {p.x/(1+v),p.y/(1+v),(1-v)/(1+v)};
}
Chart stereo_chart(const SampledFrame &source) {
    constexpr double limit = std::numbers::pi*125/180.;
    const double edge=std::cos(limit);
    double wx=0,wy=0;
    for (int y=0;y<source.gray.rows;y+=2)
        for(int x=0;x<source.gray.cols;x+=2) {
            if (!source.valid.at<std::uint8_t>(y,x)) continue;
            const auto d=source.lens.direction({double(x),double(y)});
            if (!d || d->z<edge) continue;
            wx=std::max(wx,std::abs(2*d->x/(1+d->z)));
            wy=std::max(wy,std::abs(2*d->y/(1+d->z)));
        }
    require(wx>0 && wy>0,"No acquired stereographic footprint");
    const auto focal=std::min({std::sqrt(990000./(4*wx*wy)),2046./wx,2046./wy});
    const int w=2*int(std::ceil(wx*focal))+1,h=2*int(std::ceil(wy*focal))+1;
    const Point2d center{.5*(w-1),.5*(h-1)};
    cv::Mat mapx(h,w,CV_32FC1,cv::Scalar(-1)),mapy=mapx.clone(),mask(h,w,CV_8UC1,cv::Scalar(0)),gray;
    for(int y=0;y<h;++y) for(int x=0;x<w;++x){
        const auto d=stereo_ray({(x-center.x)/focal,(y-center.y)/focal});
        if(d.z<edge) continue;
        const auto p=source.lens.coordinate(d);
        if(!p || p->x<0 || p->y<0 || p->x>=source.gray.cols-1 || p->y>=source.gray.rows-1) continue;
        const int a=int(p->x),b=int(p->y);
        if(!source.valid.at<std::uint8_t>(b,a) || !source.valid.at<std::uint8_t>(b+1,a) ||
           !source.valid.at<std::uint8_t>(b,a+1) || !source.valid.at<std::uint8_t>(b+1,a+1)) continue;
        mapx.at<float>(y,x)=float(p->x);
        mapy.at<float>(y,x)=float(p->y);
        mask.at<std::uint8_t>(y,x)=255;
    }
    cv::remap(source.gray,gray,mapx,mapy,cv::INTER_LINEAR);
    return {gray,mask,focal,center};
}
Features detect(const Chart &image,const FisheyeSensor *lens=nullptr) {
    std::vector<cv::KeyPoint> detected;
    cv::Mat descriptors,padded;
    panorama::vendor::opencv_features::detect_sift(image.gray,image.mask,1600,detected,descriptors);
    cv::copyMakeBorder(image.mask,padded,1,1,1,1,cv::BORDER_CONSTANT,cv::Scalar(0));
    const auto distance=panorama::vendor::opencv_features::precise_mask_distance(padded);
    Features out;
    for(std::size_t i=0;i<detected.size();++i){
        const auto &k=detected[i];
        if(distance.at<float>(cvRound(k.pt.y)+1,cvRound(k.pt.x)+1)<2*k.size) continue;
        Point2d p{k.pt.x,k.pt.y};
        if(lens){
            const auto q=lens->coordinate(stereo_ray({(p.x-image.center.x)/(*image.pixels_per_unit),
                                                           (p.y-image.center.y)/(*image.pixels_per_unit)}));
            if(!q) continue;
            p=*q;
        }
        out.positions.push_back(p);
        out.descriptors.push_back(descriptors.row(int(i)));
    }
    return out;
}
Features detect(const SampledFrame &source,bool stereo) {
    return stereo ? detect(stereo_chart(source),&source.lens)
                  : detect(Chart{source.gray,source.valid,{},{}});
}
using SiftNeighbours=std::array<panorama::vendor::opencv_features::Neighbour,2>;

std::vector<std::pair<int,int>> reciprocal_sift_matches(std::span<const SiftNeighbours> ab,
                                                        std::span<const SiftNeighbours> ba) {
    const auto unique=[](const SiftNeighbours &x){ return x[1].index>=0 && x[0].distance < .8*x[1].distance; };
    std::vector<std::pair<int,int>> out;
    for(std::size_t i=0;i<ab.size();++i) if(unique(ab[i])){
        const auto j=ab[i][0].index;
        if(unique(ba[j]) && ba[j][0].index==int(i)) out.emplace_back(i,j);
    }
    return out;
}

std::vector<std::pair<int,int>> match(const Features &a,const Features &b) {
    if(a.descriptors.rows<2 || b.descriptors.rows<2) return {};
    using panorama::vendor::opencv_features::two_neighbours;
    return reciprocal_sift_matches(two_neighbours(a.descriptors,b.descriptors),two_neighbours(b.descriptors,a.descriptors));
}

double circular_chart_distance(Point2d a,Point2d b,double period) {
    return std::hypot(std::remainder(a.x-b.x,period),a.y-b.y);
}

std::vector<std::pair<int,int>> match_in_circular_neighbourhood(const Features &a,const Features &b,
                                                               double period,double radius) {
    constexpr SiftNeighbours empty{{{-1,0.f},{-1,0.f}}};
    std::vector<SiftNeighbours> ab(a.positions.size(),empty),ba(b.positions.size(),empty);
    const auto offer=[](SiftNeighbours &nearest,int index,float distance) {
        if(nearest[0].index<0 || distance<nearest[0].distance) {
            nearest[1]=nearest[0];
            nearest[0]={index,distance};
        } else if(nearest[1].index<0 || distance<nearest[1].distance) {
            nearest[1]={index,distance};
        }
    };
    for(std::size_t i=0;i<a.positions.size();++i)
        for(std::size_t j=0;j<b.positions.size();++j) {
            if(circular_chart_distance(a.positions[i],b.positions[j],period)>radius) continue;
            const auto distance=float(cv::norm(a.descriptors.row(int(i)),b.descriptors.row(int(j)),cv::NORM_L2));
            offer(ab[i],int(j),distance);
            offer(ba[j],int(i),distance);
        }
    return reciprocal_sift_matches(ab,ba);
}

struct PairClaims {
    std::size_t first,second;
    std::vector<std::pair<int,int>> matches;
    std::size_t quota=0;
};

std::vector<SeriesFitMatch> allocate_wide_claims(std::span<const Features> features,
                                                std::span<const RgbImage> images,bool reserve_cycles) {
    constexpr std::size_t budget=4096,maximum_per_pair=128;
    const auto forest_reserve=std::min<std::size_t>(32,budget/(2*(images.size()-1)));
    std::vector<PairClaims> pairs;
    constexpr unsigned long long comparison_budget=8'000'000'000ULL;
    unsigned long long comparisons=0,prior_keys=0;
    for (const auto &frame:features) {
        comparisons+=prior_keys*frame.positions.size();
        prior_keys+=frame.positions.size();
    }
    if (comparisons>comparison_budget)
        throw std::runtime_error("Descriptor matching would require "+std::to_string(comparisons)+
            " pair comparisons, exceeding the workload budget of "+std::to_string(comparison_budget));
    std::vector<std::size_t> active;
    for (std::size_t i=0;i<features.size();++i)
        if (features[i].descriptors.rows>=2)
            active.push_back(i);
    for (std::size_t i=0;i<active.size();++i)
        for (std::size_t j=i+1;j<active.size();++j) {
            const auto a=active[i],b=active[j];
            if (auto candidates=match(features[a],features[b]);!candidates.empty())
                pairs.push_back({a,b,std::move(candidates),0});
        }
    std::vector<std::size_t> ranked(pairs.size());
    std::iota(ranked.begin(),ranked.end(),0);
    std::ranges::stable_sort(ranked,[&](auto a,auto b){return pairs[a].matches.size()>pairs[b].matches.size();});
    std::size_t used=0;
    const auto reserve_forest=[&] {
        panorama::detail::DisjointSets graph(images.size());
        for (const auto index:ranked) {
            auto &pair=pairs[index];
            if (pair.matches.size()<2*GeometryConfig{}.minimum_inliers)
                break;
            if (!pair.quota && graph.join(pair.first,pair.second)) {
                pair.quota=std::min(forest_reserve,pair.matches.size());
                used+=pair.quota;
            }
        }
    };
    reserve_forest();
    // Reserve links from a second, edge-disjoint forest before filling
    // textured pairs. Both forests draw from the same observation budget.
    if (reserve_cycles && forest_reserve)
        reserve_forest();
    const auto priority=[&](std::size_t id) {
        const auto &pair=pairs[id];
        return std::pair{double(pair.matches.size())/double(pair.quota+1),pairs.size()-id};
    };
    const auto later=[&](std::size_t a,std::size_t b){return priority(a)<priority(b);};
    std::priority_queue<std::size_t,std::vector<std::size_t>,decltype(later)> pending(later);
    for (std::size_t i=0;i<pairs.size();++i)
        if (pairs[i].quota<std::min(maximum_per_pair,pairs[i].matches.size()))
            pending.push(i);
    while (used<budget && !pending.empty()) {
        const auto i=pending.top();
        pending.pop();
        auto &pair=pairs[i];
        ++pair.quota;
        ++used;
        if (pair.quota<std::min(maximum_per_pair,pair.matches.size()))
            pending.push(i);
    }
    std::vector<SeriesFitMatch> claims;
    claims.reserve(used);
    for (const auto &pair:pairs) {
        const auto &a=features[pair.first],&b=features[pair.second];
        const auto append=[&](auto point) {
            claims.push_back({pair.first,pair.second,{a.positions[point.first],b.positions[point.second]},1.});
        };
        if (pair.quota==pair.matches.size()) {
            for (auto point:pair.matches) append(point);
            continue;
        }
        const auto &grid=images[pair.first];
        std::array<std::vector<std::pair<int,int>>,16> cells;
        for (auto point:pair.matches) {
            const auto p=a.positions[point.first];
            const auto x=std::min(3,std::max(0,int(4*p.x/grid.width)));
            const auto y=std::min(3,std::max(0,int(4*p.y/grid.height)));
            cells[4*y+x].push_back(point);
        }
        auto left=pair.quota;
        for (std::size_t round=0;left;++round)
            for (const auto &cell:cells)
                if (left && round<cell.size()) {
                    append(cell[round]);
                    --left;
                }
    }
    return claims;
}

Features detect_spatial_sift(const Chart &image) {
    // Keep the original descriptor and matching limits. A larger feature
    // pool supplies the same 1600 retained descriptors across the image.
    constexpr int cells=4,keypoint_limit=1600;
    std::vector<cv::KeyPoint> detected;
    cv::Mat descriptors,padded;
    panorama::vendor::opencv_features::detect_sift(image.gray,image.mask,4*keypoint_limit,detected,descriptors);
    cv::copyMakeBorder(image.mask,padded,1,1,1,1,cv::BORDER_CONSTANT,cv::Scalar(0));
    const auto distance=panorama::vendor::opencv_features::precise_mask_distance(padded);
    std::array<std::vector<std::size_t>,cells*cells> buckets;
    for(std::size_t i=0;i<detected.size();++i) {
        const auto &key=detected[i];
        if(distance.at<float>(cvRound(key.pt.y)+1,cvRound(key.pt.x)+1)<2*key.size)
            continue;
        const auto column=std::clamp(int(cells*key.pt.x/image.gray.cols),0,cells-1);
        const auto row=std::clamp(int(cells*key.pt.y/image.gray.rows),0,cells-1);
        buckets[cells*row+column].push_back(i);
    }
    for(auto &bucket:buckets)
        std::stable_sort(bucket.begin(),bucket.end(),[&](std::size_t a,std::size_t b) {
            return detected[a].response>detected[b].response;
        });
    Features features;
    for(std::size_t rank=0;features.positions.size()<keypoint_limit;++rank) {
        bool found=false;
        for(const auto &bucket:buckets) {
            if(rank>=bucket.size() || features.positions.size()==keypoint_limit)
                continue;
            const auto index=bucket[rank];
            const auto &point=detected[index].pt;
            features.positions.push_back({point.x,point.y});
            features.descriptors.push_back(descriptors.row(int(index)));
            found=true;
        }
        if(!found)break;
    }
    return features;
}


static std::vector<SeriesFitMatch> sift_claims(std::span<const RgbImage> images,bool reserve_cycles,bool spatial=false) {
    require(images.size()>=2,"SIFT requires at least two prepared images");
    std::vector<Features> features;
    features.reserve(images.size());
    for (const auto &image:images) {
        cv::Mat gray;
        // OpenCV receives the RGB pixels through a read-only image input.
        cv::cvtColor(cv::Mat(int(image.height),int(image.width),CV_8UC3,
                            const_cast<std::uint8_t *>(image.pixels.data())),gray,cv::COLOR_RGB2GRAY);
        const Chart chart{gray,support(gray),{},{}};
        features.push_back(spatial?detect_spatial_sift(chart):detect(chart));
    }
    if (images.size()>default_fisheye_source_limit)
        return allocate_wide_claims(features,images,reserve_cycles);
    const auto pair_count=images.size()*(images.size()-1)/2;
    // Share the rotation fitter's observation budget across all image pairs.
    constexpr std::size_t observation_budget=4096;
    const auto per_pair=observation_budget/pair_count;
    const auto remainder=observation_budget%pair_count;
    std::vector<SeriesFitMatch> claims;
    std::size_t pair_index=0;
    for (std::size_t a=0;a<features.size();++a)
        for (std::size_t b=a+1;b<features.size();++b) {
            const auto candidates=match(features[a],features[b]);
            const auto count=std::min(candidates.size(),per_pair+(pair_index<remainder));
            ++pair_index;
            for (const auto &[i,j]:std::span(candidates).first(count))
                claims.push_back({a,b,{features[a].positions[i],features[b].positions[j]},1.});
        }
    return claims;
}

std::vector<SeriesFitMatch> panorama::fisheye_cli::match_opencv_sift(std::span<const RgbImage> images) {
    return sift_claims(images,false);
}

namespace panorama::fisheye_cli {
std::vector<SeriesFitMatch> match_opencv_sift_spatial(std::span<const RgbImage> images) {
    return sift_claims(images,false,true);
}
} // namespace panorama::fisheye_cli

std::vector<SeriesFitMatch> panorama::fisheye_cli::match_opencv_sift_with_cycles(std::span<const RgbImage> images) {
    return sift_claims(images,true);
}

enum class OverlapRanking { full_ring, nearby, recover_unsupported_ring };

static std::vector<SeriesFitMatch> match_dual_overlap(std::span<const RgbImage> images,OverlapRanking ranking) {
    require(images.size()==2,"Projected overlap requires one simultaneous pair of fisheye views");
    // Use the opposing optical axes as a search seed. Nothing from this
    // projection is used as calibration or accepted source coverage.
    constexpr int longitudes=2048,rows=256,margin=64;
    constexpr double step=2.*std::numbers::pi/longitudes;
    constexpr double search_half_angle=95.*std::numbers::pi/180.;
    const auto ray=[&](Point2d p,std::size_t frame) -> Direction3d {
        const double longitude=step*(p.x-margin+.5);
        const double latitude=step*(p.y-(rows-1)*.5);
        const double sign=frame==0 ? 1. : -1.;
        return {sign*std::cos(latitude)*std::cos(longitude),
                std::cos(latitude)*std::sin(longitude),
                sign*std::sin(latitude)};
    };
    const auto lens=[&](const RgbImage &image) {
        const double focal=double(std::min(image.width,image.height))/(4.*std::sin(search_half_angle/2.));
        return FisheyeSensor({image.width,image.height},focal,FisheyeProjection::equisolid);
    };
    const auto project=[&](std::size_t n) {
        const auto &source=images[n];
        const auto seed=lens(source);
        cv::Mat gray;
        cv::cvtColor(cv::Mat(int(source.height),int(source.width),CV_8UC3,
                            const_cast<std::uint8_t *>(source.pixels.data())),gray,cv::COLOR_RGB2GRAY);
        const auto valid=support(gray);
        cv::Mat map(rows,longitudes+2*margin,CV_32FC2,cv::Scalar(-1,-1));
        cv::Mat mask(map.size(),CV_8UC1,cv::Scalar(0)),image;
        for (int y=0;y<map.rows;++y) for (int x=0;x<map.cols;++x) {
            const auto p=seed.coordinate(ray({double(x),double(y)},n));
            if (!p || p->x<0 || p->y<0 || p->x>=gray.cols-1 || p->y>=gray.rows-1)
                continue;
            const int a=int(p->x),b=int(p->y);
            if (!valid.at<std::uint8_t>(b,a) || !valid.at<std::uint8_t>(b,a+1) ||
                !valid.at<std::uint8_t>(b+1,a) || !valid.at<std::uint8_t>(b+1,a+1))
                continue;
            map.at<cv::Vec2f>(y,x)={float(p->x),float(p->y)};
            mask.at<std::uint8_t>(y,x)=255;
        }
        cv::remap(gray,image,map,{},cv::INTER_LINEAR);
        const auto periodic=detect(Chart{image,mask,{},{}});
        Features features;
        for (std::size_t i=0;i<periodic.positions.size();++i) {
            // Padding gives the descriptor real neighboring pixels across
            // the wrap, while emitting each feature only once.
            const auto p=periodic.positions[i];
            if (p.x>=margin && p.x<margin+longitudes) {
                features.positions.push_back(p);
                features.descriptors.push_back(periodic.descriptors.row(int(i)));
            }
        }
        return features;
    };
    const auto left=project(0),right=project(1);
    const auto a=lens(images[0]),b=lens(images[1]);
    constexpr double maximum_distance=rows/4.;
    const auto lift=[&](std::span<const std::pair<int,int>> matches) {
        std::vector<SeriesFitMatch> claims;
        for (const auto &[i,j]:matches) {
            const auto p=left.positions[i],q=right.positions[j];
            if (circular_chart_distance(p,q,longitudes)>maximum_distance)
                continue;
            const auto first=a.coordinate(ray(p,0)),second=b.coordinate(ray(q,1));
            if (first && second)
                claims.push_back({0,1,{*first,*second},1.});
        }
        return claims;
    };
    const auto nearby=[&] {
        return lift(match_in_circular_neighbourhood(left,right,longitudes,maximum_distance));
    };
    if (ranking==OverlapRanking::nearby)
        return nearby();
    auto primary=lift(match(left,right));
    if (ranking==OverlapRanking::full_ring)
        return primary;
    const std::array frames{SeriesFrame{images[0].width,images[0].height},
                            SeriesFrame{images[1].width,images[1].height}};
    // Method selection reads only training support. The ordinary review
    // still checks the chosen claims on its held-out tracks and original RGB.
    const auto train_supported=[&](std::span<const SeriesFitMatch> claims) {
        return review_fisheye_rotations(frames,claims).training_graph_connected;
    };
    if (train_supported(primary)) {
        std::cout<<"Dual overlap: full ring has training support\n";
        return primary;
    }
    auto recovered=nearby();
    if (train_supported(recovered)) {
        std::cout<<"Dual overlap: angular neighbourhood recovered training support\n";
        return recovered;
    }
    std::cout<<"Dual overlap: angular neighbourhood did not recover training support\n";
    return primary;
}

std::vector<SeriesFitMatch> panorama::fisheye_cli::match_opencv_sift_dual_overlap(std::span<const RgbImage> images) {
    return match_dual_overlap(images,OverlapRanking::full_ring);
}

std::vector<SeriesFitMatch> panorama::fisheye_cli::match_opencv_sift_dual_neighbourhood(std::span<const RgbImage> images) {
    return match_dual_overlap(images,OverlapRanking::nearby);
}

std::vector<SeriesFitMatch> panorama::fisheye_cli::match_opencv_sift_dual_recovery(std::span<const RgbImage> images) {
    return match_dual_overlap(images,OverlapRanking::recover_unsupported_ring);
}

void verify_local_features() {
    using namespace panorama::vendor::opencv_features;
    const cv::Mat training=(cv::Mat_<float>(4,2)<<0,0,0,0,1,0,-1,0);
    const cv::Mat queries=(cv::Mat_<float>(2,2)<<0,0,1,0);
    const auto neighbours=two_neighbours(queries,training);
    require(neighbours.size()==2 && neighbours[0][0].index==0 && neighbours[0][1].index==1 &&
                neighbours[1][0].index==2 && neighbours[1][1].index==0 && neighbours[1][1].distance==1,
            "Local L2 matching did not retain the original order of equal distances");
    const Features west{{{1,100},{20,100}},(cv::Mat_<float>(2,1)<<0,100)};
    const Features east{{{1024,100},{2046,100},{2030,100}},(cv::Mat_<float>(3,1)<<0,4,20)};
    require(match_in_circular_neighbourhood(west,east,2048,64)==std::vector<std::pair<int,int>>{{0,1}},
            "Circular SIFT ranking accepted a distant distractor or lost a match across the wrap");
    cv::Mat gray(144,144,CV_8UC1);
    for (int y=0;y<gray.rows;++y)
        for (int x=0;x<gray.cols;++x)
            gray.at<std::uint8_t>(y,x)=std::uint8_t(18+(17*x+53*y+3*x*y)%220);
    std::vector<cv::KeyPoint> points;
    cv::Mat descriptors;
    detect_sift(gray,{},128,points,descriptors);
    require(!points.empty() && descriptors.rows==int(points.size()) && descriptors.cols==128 &&
                descriptors.type()==CV_32F,"Local SIFT did not emit matching keypoint and descriptor rows");
    cv::Mat components(5,5,CV_8UC1,cv::Scalar(0));
    components.at<std::uint8_t>(0,0)=components.at<std::uint8_t>(1,1)=255;
    components.at<std::uint8_t>(2,2)=components.at<std::uint8_t>(0,4)=255;
    fill_equal_region_8(components,{0,0},128);
    require(components.at<std::uint8_t>(0,0)==128 && components.at<std::uint8_t>(2,2)==128 &&
                components.at<std::uint8_t>(0,4)==255 && components.at<std::uint8_t>(1,2)==0,
            "Local flood fill did not preserve eight-neighbour connectivity");
    cv::Mat mask(5,5,CV_8UC1,cv::Scalar(255));
    mask.at<std::uint8_t>(0,0)=mask.at<std::uint8_t>(4,4)=0;
    const auto distance=precise_mask_distance(mask);
    require(distance.at<float>(0,0)==0 && distance.at<float>(4,4)==0 &&
                distance.at<float>(2,2)==std::sqrt(8.f) &&
                distance.at<float>(1,3)==std::sqrt(10.f),
            "Local exact transform did not compute Euclidean mask distances");
}
void append_distinct(std::vector<PointPair> &matches,PointPair incoming) {
    constexpr double alias_radius = 3;
    const auto same = [&](const PointPair &old) {
        return std::hypot(old.left.x-incoming.left.x,old.left.y-incoming.left.y) <= alias_radius &&
               std::hypot(old.right.x-incoming.right.x,old.right.y-incoming.right.y) <= alias_radius;
    };
    if (!std::ranges::any_of(matches,same))
        matches.push_back(incoming);
}

struct RingPlane {
    Direction3d centre,normal;
};
std::optional<RingPlane> fit_ring_plane(std::span<const Direction3d> axes) {
    Direction3d mean{0,0,0};
    for (const auto &a : axes)
        mean = {mean.x+a.x,mean.y+a.y,mean.z+a.z};
    mean = {mean.x/axes.size(),mean.y/axes.size(),mean.z/axes.size()};
    cv::Mat offsets(int(axes.size()),3,CV_64F);
    for (int i = 0; i < offsets.rows; ++i) {
        offsets.at<double>(i,0) = axes[i].x-mean.x;
        offsets.at<double>(i,1) = axes[i].y-mean.y;
        offsets.at<double>(i,2) = axes[i].z-mean.z;
    }
    cv::Mat singular,left,right;
    cv::SVD::compute(offsets,singular,left,right);
    if (singular.at<double>(1) <= 1e-8)
        return {};
    return RingPlane{mean,{right.at<double>(2,0),right.at<double>(2,1),right.at<double>(2,2)}};
}

std::optional<RingPlane> estimate_ring_plane(std::span<const Direction3d> axes) {
    const auto count = axes.size(),kept = std::min(count,(count+4)/2);
    if (kept == count)
        return fit_ring_plane(axes);
    // A full capture can contain photographs looking up or down. Estimate
    // the horizontal ring from a majority of the located optical axes.
    std::optional<RingPlane> best;
    double best_loss = std::numeric_limits<double>::infinity();
    for (std::size_t a = 0; a < count; ++a)
        for (std::size_t b = a+1; b < count; ++b)
            for (std::size_t c = b+1; c < count; ++c) {
                const std::array seed{axes[a],axes[b],axes[c]};
                auto plane = fit_ring_plane(seed);
                for (int step = 0; step < 3 && plane; ++step) {
                    std::vector<std::pair<double,std::size_t>> residuals;
                    const auto n = plane->normal,m = plane->centre;
                    for (std::size_t i = 0; i < count; ++i) {
                        const auto x = axes[i];
                        const double r = n.x*(x.x-m.x)+n.y*(x.y-m.y)+n.z*(x.z-m.z);
                        residuals.emplace_back(r*r,i);
                    }
                    std::ranges::sort(residuals);
                    std::vector<Direction3d> subset;
                    double loss = 0;
                    for (std::size_t i = 0; i < kept; ++i) {
                        loss += residuals[i].first;
                        subset.push_back(axes[residuals[i].second]);
                    }
                    if (loss < best_loss) {
                        best = plane;
                        best_loss = loss;
                    }
                    plane = fit_ring_plane(subset);
                }
            }
    return best;
}

std::optional<Direction3d> estimate_ground_direction(std::span<const std::optional<Homography>> poses) {
    std::vector<Direction3d> axes;
    Direction3d image_down{0,0,0};
    for (const auto &pose:poses)
        if (pose) {
            axes.push_back(transform(*pose,{0,0,1}));
            const auto down=transform(*pose,{0,1,0});
            image_down={image_down.x+down.x,image_down.y+down.y,image_down.z+down.z};
        }
    if (axes.size()<3)
        return {};
    const auto ring=estimate_ring_plane(axes);
    if (!ring)
        return {};
    const auto n=ring->normal;
    return n.x*image_down.x+n.y*image_down.y+n.z*image_down.z<0 ? Direction3d{-n.x,-n.y,-n.z} : n;
}

std::optional<panorama::fisheye_cli::RingOrientationEstimate> measure_ring_orientation(
        const fs::path &aperture_dir,const Table &records,const FisheyeOriginalRig &rig,
        std::span<char *> originals,int side=512,int half_field_degrees=33,bool use_exposure_witness=false) {
    const auto reference=aperture_dir/"device-aperture-reference.txt";
    if (records.size()!=rig.poses.size() || rig.lens!=FisheyeProjection::equisolid)
        return {};
    std::vector<std::size_t> ring_slots;
    for (std::size_t i=0;i<rig.poses.size();++i)
        if (rig.poses[i])
            ring_slots.push_back(i);
    if (ring_slots.size()!=6)
        return {};
    const auto calibration=fs::is_regular_file(reference) ? std::optional(replay_device_aperture(reference))
                                                         : std::nullopt;
    std::vector<std::optional<std::size_t>> rectangles(records.size());
    if (!calibration) {
        const std::vector<fs::path> paths(originals.begin(),originals.end());
        if (!is_single_pro2_capture(paths))
            return {};
        if (const auto path=aperture_dir/"rectangular-apertures.csv";fs::is_regular_file(path))
            for (const auto &row:csv(path,5)) {
                const auto slot=index(row[0]);
                if (slot>=rectangles.size() || rectangles[slot]) return {};
                rectangles[slot]=0;
            }
        if (const auto path=aperture_dir/"rectangular-insets.csv";fs::is_regular_file(path))
            for (const auto &row:csv(path,2)) {
                const auto slot=index(row[0]),inset=index(row[1]);
                if (slot>=rectangles.size() || rectangles[slot] || !inset) return {};
                rectangles[slot]=inset;
            }
    }
    const auto circles=csv(aperture_dir/"circles.csv",13);
    if (std::ranges::any_of(ring_slots,[&](auto slot){return slot>=circles.size();}))
        return {};
    const auto bracket_witnesses=read_bracket_apertures(aperture_dir/"bracket-apertures.txt",circles.size());

    const auto as_cv=[](Direction3d d){return cv::Vec3d{d.x,d.y,d.z};};
    std::vector<Direction3d> forward;
    cv::Vec3d native_right{0.,0.,0.};
    for (auto slot:ring_slots) {
        const auto &pose=rig.poses[slot];
        forward.push_back(transform(*pose,{0,0,1}));
        native_right+=as_cv(transform(*pose,{1,0,0}));
    }
    const auto plane=fit_ring_plane(forward);
    if (!plane)
        return {};
    auto axis=as_cv(plane->normal);
    constexpr auto rad=std::numbers::pi/180.;
    if (std::abs(axis[1])>std::cos(45*rad) || std::abs(axis[2])>.95 ||
        std::ranges::any_of(forward,[&](Direction3d f){
            return std::abs(axis.dot(as_cv(f)-as_cv(plane->centre)))>std::sin(2*rad);
        }))
        return {};
    if (axis.dot(native_right)<0)
        axis=-axis;
    const cv::Vec3d z{0.,0.,1.};
    const auto x_axis=cv::normalize(z-axis.dot(z)*axis),y_axis=axis.cross(x_axis);
    std::vector<cv::Vec3d> virtual_centres;
    for (auto direction:forward) {
        const auto f=as_cv(direction);
        virtual_centres.push_back(cv::normalize(f-axis.dot(f)*axis));
    }
    // This metric is in units of the physical ring radius. We need the
    // ordering of near and far polar structures, not absolute distances.
    const auto extent=std::tan(half_field_degrees*rad);
    const auto bearing=[&](double x,double y,int sign) {
        return cv::normalize(sign*axis+(2*(x+.5)/side-1)*extent*x_axis+
                                       (2*(y+.5)/side-1)*extent*y_axis);
    };
    const auto table=panorama::detail::native_fisheye::linear_table();
    const auto normalize=cv::createCLAHE(2.);
    const auto margin=2*int(std::lround(5.*side/512.))+1;
    const auto safety=cv::getStructuringElement(cv::MORPH_RECT,{margin,margin});
    std::array<std::array<Features,6>,2> features;
    bool used_exposure_witness=false;
    for (std::size_t i=0;i<ring_slots.size();++i) {
        const auto slot=ring_slots[i];
        const auto original=read_rgb8(originals[slot],maximum_resampling_source_pixels);
        if (calibration && !device_aperture_for(*calibration,originals[slot],original))
            return {};
        const auto &r=circles[slot];
        FisheyeAcquiredAperture aperture{original.width,original.height,{}};
        if (bracket_witnesses[slot]) {
            const auto reproduced=replay_bracket_aperture(originals[slot],original,*bracket_witnesses[slot]);
            if (!reproduced)
                return {};
            aperture=*reproduced;
        } else if (r[2]=="1")
            aperture.circle=CircularFisheyeAperture{{number(r[3]),number(r[4])},number(r[5]),number(r[6])};
        else if (rectangles[slot]) {
            aperture.rectangular_inset=*rectangles[slot];
            if (aperture.rectangular_inset>0 &&
                measure_rectangular_aperture_inset(original)!=aperture.rectangular_inset)
                return {};
            if (aperture.rectangular_inset==0 && !measure_fisheye_aperture(original).rectangular_corners)
                return {};
        } else
            return {};
        const auto alternate=use_exposure_witness && bracket_witnesses[slot]
            ? std::optional(read_rgb8(bracket_witnesses[slot]->original,maximum_resampling_source_pixels))
            : std::nullopt;
        if (alternate && rgb8_fingerprint(*alternate,maximum_resampling_source_pixels)!=bracket_witnesses[slot]->fingerprint)
            return {};
        const auto &texture=alternate ? *alternate : original;
        used_exposure_witness|=alternate.has_value();
        const SeriesFrame work{index(records[slot][3]),index(records[slot][4])};
        const auto sensor=rig.sensor(work);
        for (int direction=0;direction<2;++direction) {
            cv::Mat raw(side,side,CV_8U,cv::Scalar(0)),mask(side,side,CV_8U,cv::Scalar(0));
            const auto sign=2*direction-1;
            for (int y=0;y<side;++y)
                for (int x=0;x<side;++x) {
                    const auto d=bearing(x,y,sign);
                    const auto p=sensor.coordinate(transform(*rig.poses[slot],{d[0],d[1],d[2]},true));
                    if (!p)
                        continue;
                    const Point2d source{(p->x+.5)*original.width/work.width-.5,
                                         (p->y+.5)*original.height/work.height-.5};
                    if (!aperture.contains_interpolation_taps(source) ||
                        !panorama::detail::native_fisheye::sample_centre(original,source))
                        continue;
                    const auto rgb=panorama::detail::native_fisheye::native_rgb(texture,source,table);
                    const auto luminance=.2126*rgb[0]+.7152*rgb[1]+.0722*rgb[2];
                    raw.at<std::uint8_t>(y,x)=std::uint8_t(std::lround(255*linear_to_srgb(std::clamp(luminance,0.,1.))));
                    mask.at<std::uint8_t>(y,x)=255;
                }
            cv::Mat enhanced;
            normalize->apply(raw,enhanced);
            cv::erode(mask,mask,safety);
            features[direction][i]=detect(Chart{enhanced,mask,{},{}});
        }
    }

    struct PoleEvidence {
        std::array<std::vector<double>,2> heights;
        std::array<std::set<std::pair<int,int>>,2> camera_pairs,spatial_cells;
    };
    std::array<PoleEvidence,2> evidence;
    for (int direction=0;direction<2;++direction) {
        using Key=std::array<int,4>;
        std::map<Key,std::pair<double,double>> by_pair_and_cell;
        const int sign=2*direction-1;
        const auto &views=features[direction];
        for (int i=0;i<int(views.size());++i)
            for (int j=i+1;j<int(views.size());++j) {
                const auto baseline=virtual_centres[i]-virtual_centres[j];
                for (const auto &[a,b]:match(views[i],views[j])) {
                    const auto p=views[i].positions[a],q=views[j].positions[b];
                    const auto u=bearing(p.x,p.y,sign),v=bearing(q.x,q.y,sign);
                    const auto dot=u.dot(v),denominator=1-dot*dot;
                    if (denominator<1e-8 || dot<.9)
                        continue;
                    const auto s=(dot*v.dot(baseline)-u.dot(baseline))/denominator;
                    const auto t=(v.dot(baseline)-dot*u.dot(baseline))/denominator;
                    if (!(s>0 && t>0))
                        continue;
                    const auto x=virtual_centres[i]+s*u,y=virtual_centres[j]+t*v;
                    const auto skew=cv::norm(x-y);
                    if (skew>=.25)
                        continue;
                    const Key key{i,j,int(p.x*512/side)/20,int(p.y*512/side)/20};
                    const auto candidate=std::pair{skew,std::abs(axis.dot((x+y)*.5))};
                    const auto [slot,first]=by_pair_and_cell.emplace(key,candidate);
                    if (!first && candidate.first<slot->second.first)
                        slot->second=candidate;
                }
            }
        auto &pole=evidence[direction];
        for (const auto &[key,value]:by_pair_and_cell) {
            const auto fold=(key[2]+key[3])%2;
            pole.heights[fold].push_back(value.second);
            pole.camera_pairs[fold].emplace(key[0],key[1]);
            pole.spatial_cells[fold].emplace(key[2],key[3]);
        }
        for (auto &fold:pole.heights)
            std::ranges::sort(fold);
    }
    for (int side_index=0;side_index<2;++side_index) {
        const auto &near=evidence[side_index],&far=evidence[1-side_index];
        panorama::fisheye_cli::RingOrientationEstimate estimate{};
        const auto candidate=(2*side_index-1)*axis;
        estimate.down={candidate[0],candidate[1],candidate[2]};
        estimate.chart_width=std::size_t(side);
        estimate.chart_half_field_degrees=half_field_degrees;
        estimate.used_exposure_witness=used_exposure_witness;
        bool agreed=true;
        for (std::size_t f=0;f<2;++f) {
            const auto &n=near.heights[f],&z_values=far.heights[f];
            if (n.size()<6 || z_values.size()<2 || near.camera_pairs[f].size()<3 ||
                near.spatial_cells[f].size()<4 || far.spatial_cells[f].size()<2) {
                agreed=false;
                break;
            }
            estimate.near_samples[f]=n.size();
            estimate.far_samples[f]=z_values.size();
            estimate.near_height[f]=n[(n.size()-1)/2];
            estimate.far_height[f]=z_values[(z_values.size()-1)/2];
            if (estimate.near_height[f]>=.75*estimate.far_height[f])
                agreed=false;
        }
        if (agreed && (!use_exposure_witness || used_exposure_witness))
            return estimate;
    }
    return {};
}

void verify_ring_with_polar_views() {
    std::vector<Direction3d> axes;
    for (const double angle : {0.,.8,1.9,3.,4.2,5.3})
        axes.push_back({std::sin(angle),0,std::cos(angle)});
    axes.insert(axes.end(),{{0,-1,0},{0,1,0},{0,1,0}});
    for (int order = 0; order < 2; ++order) {
        const auto ring = estimate_ring_plane(axes);
        require(ring && std::abs(ring->normal.y) > 1-1e-8,
                "Ceiling and floor views rotated the estimated horizontal ring out of its plane");
        std::ranges::reverse(axes);
    }
}

double orientation(Point2d a,Point2d b,Point2d p) {
    return (b.x-a.x)*(p.y-a.y)-(b.y-a.y)*(p.x-a.x);
}

std::vector<Point2d> support_hull(std::vector<Point2d> points) {
    std::ranges::sort(points,{},[](Point2d p){return std::pair{p.x,p.y};});
    points.erase(std::unique(points.begin(),points.end(),[](Point2d a,Point2d b) {
        return a.x == b.x && a.y == b.y;
    }),points.end());
    if (points.size() < 3)
        return {};
    std::vector<Point2d> hull;
    const auto append = [&](Point2d p,std::size_t first) {
        while (hull.size() >= first+2 && orientation(hull[hull.size()-2],hull.back(),p) <= 0)
            hull.pop_back();
        hull.push_back(p);
    };
    for (const auto p : points)
        append(p,0);
    const auto first = hull.size()-1;
    for (std::size_t i = points.size()-1; i > 0; --i)
        append(points[i-1],first);
    hull.pop_back();
    return hull;
}

void write_floor_plane_map(const fs::path &path,const FisheyePlaneMap &plane) {
    std::ofstream matrices(path);
    matrices << std::setprecision(17) << "kind,v0,v1,v2,v3,v4,v5,v6,v7,v8\n";
    const auto write = [&](std::string_view key,const Homography &m) {
        matrices << key;
        for (const auto value : m)
            matrices << ',' << value;
        matrices << '\n';
    };
    write("source_to_world",plane.source_to_world);
    write("world_to_source",plane.world_to_source);
    write("hemisphere_axes",{plane.source_axis.x,plane.source_axis.y,plane.source_axis.z,
                            plane.world_axis.x,plane.world_axis.y,plane.world_axis.z,0,0,0});
    finish(matrices);
}

void write_spherical_floor_patch(const fs::path &out,const fs::path &base,std::size_t attached,
        std::span<const FisheyeImageGrid> grids,const FisheyeOriginalRig &rig,const FisheyePlaneMap &plane,
        const Homography &chart,const RgbImage &original,const std::array<double,256> &table,
        std::span<const Point2d> hull,Point2d nadir,double enclosing_radius,
        const auto &read,const auto &coordinate) {
    using namespace panorama::detail::native_fisheye;
    const auto owners = read_rgb8(base/"seam-source-map.png");
    const auto width = owners.width,height = owners.height,area = checked_area(width,height);
    require(width == 2*height && height >= 2 && area <= 8'000'000,"Invalid frozen spherical source map");
    const auto n = grids.size();
    int w = 0,h = 0,channels = 0;
    const std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> previous(
        stbi_load((base/"spherical-seam.png").string().c_str(),&w,&h,&channels,4),stbi_image_free);
    require(previous && channels == 4 && std::size_t(w) == width && std::size_t(h) == height,
            "Frozen panorama does not match its source map");
    std::vector<std::optional<FloorRgb>> gains(n),fixed(area),moved(area);
    for (const auto &row : csv(base/"gains.csv",4)) {
        const auto f = index(row[0]);
        require(f < n && rig.poses[f] && !gains[f],"Invalid frozen floor reference gain");
        gains[f] = FloorRgb{number(row[1]),number(row[2]),number(row[3])};
        require(std::ranges::all_of(*gains[f],[](double x){return x > 0;}),"Nonpositive frozen gain");
    }
    std::vector<Direction3d> rays;
    rays.reserve(area);
    for (std::size_t p = 0; p < area; ++p) {
        rays.push_back(equirectangular_direction({double(p%width),double(p/width)},width,height));
        const auto owner = owners.pixels[3*p+1];
        require((owner == 0 || (owner <= n && gains[owner-1])) &&
                    previous.get()[4*p+3] == (owner ? 255 : 0),"Frozen panorama changed its acquired support");
    }
    const auto encode = [](double v) {
        return std::uint8_t(std::lround(255*linear_to_srgb(std::clamp(v,0.,1.))));
    };
    int base_rgb_error = 0;
    for (std::size_t j = 0; j < n; ++j) {
        if (!gains[j])
            continue;
        const auto target = read(j);
        for (std::size_t p = 0; p < area; ++p) {
            if (owners.pixels[3*p+1] != j+1)
                continue;
            const auto q = coordinate(j,transform(*rig.poses[j],rays[p],true));
            require(q.has_value(),"Frozen owner fell outside the acquired photograph");
            auto rgb = native_rgb(target,*q,table);
            for (std::size_t c = 0; c < rgb.size(); ++c) {
                rgb[c] *= (*gains[j])[c];
                base_rgb_error = std::max(base_rgb_error,std::abs(int(encode(rgb[c]))-previous.get()[4*p+c]));
            }
            fixed[p] = rgb;
        }
    }
    require(base_rgb_error <= 1,"Frozen panorama disagrees with its original photos");
    constexpr double limit = NativeBlendConfig{}.maximum_colour_difference;
    std::vector<std::uint8_t> support(area);
    std::size_t seed = area;
    double closest = std::numeric_limits<double>::infinity();
    const auto gap=locate_fisheye_floor_gap(owners,chart);
    std::optional<FisheyeAcquiredAperture> hole_aperture;
    bool local_aperture=false;
    if (gap) {
        const auto measured=measure_fisheye_aperture(original);
        local_aperture=!measured.aperture && !measured.rectangular_corners;
        hole_aperture=FisheyeAcquiredAperture{original.width,original.height,measured.aperture};
    }
    const auto supported_cell=[&](std::size_t p)->std::optional<FisheyeFloorCell> {
        const auto cell=project_fisheye_floor_cell(plane,rig,grids[attached],*hole_aperture,p,width,height);
        if (!cell || (local_aperture &&
                !illuminated_fisheye_footprint(original,cell->native_centre,cell->native_radius)))
            return {};
        for (std::size_t i=0;i<hull.size();++i) {
            const auto a=hull[i],b=hull[(i+1)%hull.size()];
            if (orientation(a,b,cell->native_centre)<cell->native_radius*std::hypot(b.x-a.x,b.y-a.y))
                return {};
        }
        return cell;
    };
    for (std::size_t p = 0; p < area; ++p) {
        const auto d = transform(chart,rays[p],true);
        if (d.z <= 0 || std::max(std::abs(d.x),std::abs(d.y)) > d.z)
            continue;
        const auto local = plane.source(rays[p]);
        const auto q = local ? coordinate(attached,*local) : std::nullopt;
        if (!q)
            continue;
        moved[p] = native_rgb(original,*q,table);
        if (hole_aperture) {
            support[p]=supported_cell(p).has_value();
            continue;
        }
        if (!fixed[p])
            continue;
        bool inside = true;
        for (std::size_t i = 0; i < hull.size() && inside; ++i)
            inside = orientation(hull[i],hull[(i+1)%hull.size()],*q) >= 0;
        support[p] = inside;
        const auto distance = std::hypot(q->x-nadir.x,q->y-nadir.y);
        if (!inside || distance > enclosing_radius || distance >= closest)
            continue;
        double darker = 0,brighter = 0;
        for (std::size_t c = 0; c < 3; ++c) {
            const auto delta = (*moved[p])[c]-(*fixed[p])[c];
            darker = std::max(darker,delta);
            brighter = std::max(brighter,-delta);
        }
        if (darker > limit && brighter <= limit) {
            closest = distance;
            seed = p;
        }
    }
    if (gap)
        seed=gap->seed;
    auto patch = seed < area ? select_fisheye_floor_patch(width,height,fixed,moved,support,seed) : FisheyeFloorPatch{};
    std::optional<FisheyeFloorGain> applied_gain;
    std::vector<std::optional<FloorRgb>> adjusted;
    if (gap && !patch.replaced_centres &&
        std::ranges::all_of(gap->cells,[&](std::size_t p){return support[p] && moved[p];})) {
        std::vector<FloorGainSample> samples;
        for (const auto p:fisheye_floor_gain_overlap(owners,seed)) {
            const auto cell=supported_cell(p);
            if (!cell)
                continue;
            const auto f=owners.pixels[3*p+1]-1;
            const auto q=coordinate(f,transform(*rig.poses[f],rays[p],true));
            if (q && fixed[p])
                samples.push_back({*q,cell->native_centre,*fixed[p],native_rgb(original,cell->native_centre,table)});
        }
        if (const auto fit=fit_fisheye_floor_gain(samples)) {
            adjusted.resize(area);
            for (std::size_t p=0;p<area;++p)
                if (moved[p])
                    adjusted[p]=apply_fisheye_floor_gain(*moved[p],fit->multiplier);
            auto proposed=select_fisheye_floor_patch(width,height,fixed,adjusted,support,seed);
            if (proposed.replaced_centres) {
                patch=std::move(proposed);
                applied_gain=fit;
            }
        }
    }
    std::vector<std::uint8_t> donors;
    if (patch.replaced_centres)
        donors=select_fisheye_floor_donors(owners,fixed,moved,support,patch.mask);
    std::ofstream summary(out/"spherical-floor-patch.json");
    summary << std::setprecision(17) << "{\"status\":\"" << patch.status << "\",\"foreground_centres\":"
            << patch.foreground_centres << ",\"replaced_centres\":" << patch.replaced_centres
            << ",\"filled_centres\":" << patch.filled_centres
            << ",\"seam_edges\":" << patch.seam_edges << ",\"maximum_seam_excess\":" << patch.maximum_seam_excess
            << ",\"base_rgb_max_code_error\":" << base_rgb_error
            << ",\"floor_composited\":" << std::boolalpha << bool(patch.replaced_centres);
    if (local_aperture && patch.filled_centres)
        summary<<",\"local_aperture_proof\":true";
    if (!donors.empty())
        summary<<",\"floor_donor_centres\":"<<std::ranges::count(donors,std::uint8_t{255});
    if (applied_gain)
        summary<<",\"floor_gain_applied\":true,\"floor_gain_model\":\"opencv_channels\"";
    summary<<",\"panorama_permitted\":false}\n";
    finish(summary);
    if (!patch.replaced_centres)
        return;
    if (applied_gain) {
        const auto &fit=*applied_gain;
        std::ofstream ledger(out/"spherical-floor-gain.csv");
        ledger<<std::setprecision(17)<<"red,green,blue,training,validation,prior_pass,corrected_pass\n"
              <<fit.multiplier[0]<<','<<fit.multiplier[1]<<','<<fit.multiplier[2]<<','<<fit.training<<','
              <<fit.validation<<','<<fit.prior_pass<<','<<fit.corrected_pass<<'\n';
        finish(ledger);
    }

    RgbImage image{width,height,std::vector<std::uint8_t>(3*area)};
    RgbImage coverage = image,mask = image;
    const auto &rendered_colours=applied_gain ? adjusted : moved;
    for (std::size_t p = 0; p < area; ++p)
        for (std::size_t c = 0; c < 3; ++c) {
            image.pixels[3*p+c] = patch.mask[p] ? encode((*rendered_colours[p])[c]) : previous.get()[4*p+c];
            coverage.pixels[3*p+c] = patch.mask[p] ? 255 : previous.get()[4*p+3];
            mask.pixels[3*p+c] = patch.mask[p] ? 255 : 0;
        }
    write_coverage_png(out/"spherical-floor-patch.png",image,coverage);
    write_rgb_png(out/"spherical-floor-mask.png",mask);
    for (std::size_t p=0;p<area;++p)
        std::fill_n(mask.pixels.begin()+3*p,3,donors[p]);
    write_rgb_png(out/"spherical-floor-donors.png",mask);
    write_floor_plane_map(out/"spherical-floor-plane.csv",plane);
    std::ofstream source(out/"spherical-floor-source.csv");
    const auto &g = grids[attached];
    source << "width,height,working_width,working_height,rgb_fingerprint\n"
           << g.original.width << ',' << g.original.height << ',' << g.working.width << ',' << g.working.height
           << ',' << rgb8_fingerprint(original,maximum_resampling_source_pixels) << '\n';
    finish(source);
}

#include "fisheye_ground_lines.inc"
#include "fisheye_ground_gap.inc"

void review_ground_originals(const fs::path &out,std::size_t attached,const Table &records,
                             const FisheyeOriginalRig &rig,std::span<const SeriesFrame> frames,
                             std::span<const std::optional<FisheyeAcquiredAperture>> apertures,
                             std::span<char *> paths,std::vector<FisheyePlaneClaim> claims,
                             const Homography &chart_basis,const std::optional<fs::path> &base_seams,
                             bool compare_references,bool line_audit,bool gap_audit,
                             std::optional<FloorPreviewGuide> *preview_guide) {
    using namespace panorama::detail::native_fisheye;
    const auto read = [&](std::size_t frame) {
        auto image = read_rgb8(paths[frame],maximum_resampling_source_pixels);
        require(rgb8_fingerprint(image,maximum_resampling_source_pixels) == std::stoull(records[frame][5]),
                "Original JPEG changed between chart generation and floor verification");
        return image;
    };
    std::vector<FisheyeImageGrid> grids;
    std::vector<FisheyeSensor> sensors;
    for (std::size_t i = 0; i < frames.size(); ++i) {
        grids.push_back({frames[i],{index(records[i][1]),index(records[i][2])}});
        sensors.push_back(rig.sensor(frames[i]));
    }
    const auto original = read(attached);
    const bool certified_attachment = apertures[attached].has_value();
    const auto observed_in_attachment = [&](Point2d p,Direction3d d) {
        return acquired_ground_taps(original,apertures[attached],p,d);
    };
    const auto resize = [](Point2d p,SeriesFrame from,SeriesFrame to) {
        return Point2d{(p.x+.5)*to.width/from.width-.5,(p.y+.5)*to.height/from.height-.5};
    };
    const auto attachment_lens=[&](std::optional<FisheyeAttachmentOptics> optics) -> std::optional<FisheyeSensor> {
        return optics ? std::optional(optics->sensor(grids[attached].working,rig)) : std::nullopt;
    };
    const auto ray = [&](std::size_t frame,Point2d p,const FisheyeSensor *optics=nullptr) {
        const auto &g = grids[frame];
        const auto &sensor=optics ? *optics : sensors[frame];
        const auto d = sensor.direction(resize(p,g.original,g.working));
        if (frame == attached && !certified_attachment && d && !observed_in_attachment(p,*d))
            return std::optional<Direction3d>{};
        return d;
    };
    const auto raw_coordinate = [&](std::size_t frame,Direction3d d,const FisheyeSensor *optics=nullptr) -> std::optional<Point2d> {
        const auto &sensor=optics ? *optics : sensors[frame];
        const auto p = sensor.coordinate(d);
        if (!p)
            return {};
        const auto &g = grids[frame];
        return resize(*p,g.working,g.original);
    };
    const auto coordinate = [&](std::size_t frame,Direction3d d,const FisheyeSensor *optics=nullptr) -> std::optional<Point2d> {
        const auto q = raw_coordinate(frame,d,optics);
        if (!q)
            return {};
        const bool seen = frame == attached ? observed_in_attachment(*q,d)
            : apertures[frame] && apertures[frame]->contains_interpolation_taps(*q);
        return seen ? q : std::nullopt;
    };
    const auto maps = [&](FisheyePlaneMap model,std::size_t peer,std::optional<FisheyeAttachmentOptics> optics={}) {
        const auto lens=attachment_lens(optics);
        return std::array<NativeCoordinateMap,2>{
            [&,model,peer,lens](Point2d p) -> std::optional<Point2d> {
                const auto local = ray(attached,p,lens ? &*lens : nullptr);
                const auto world = local ? model.direction(*local) : std::nullopt;
                return world ? coordinate(peer,transform(*rig.poses[peer],*world,true)) : std::nullopt;
            },
            [&,model,peer,lens](Point2d p) -> std::optional<Point2d> {
                const auto local = ray(peer,p);
                const auto source = local ? model.source(transform(*rig.poses[peer],*local)) : std::nullopt;
                return source ? coordinate(attached,*source,lens ? &*lens : nullptr) : std::nullopt;
            }
        };
    };
    // The feature pool is used for training. A separate native-coordinate
    // lattice tests the plane with crop-level isolation on both photographs.
    for (auto &row : claims)
        row.held_out = false;
    const auto working = fit_fisheye_plane(frames[attached],frames,rig,claims);
    std::ofstream report(out/"native-floor.json");
    if (!working.plane) {
        report << "{\"status\":\"floor_reference_insufficient\",\"panorama_permitted\":false}\n";
        finish(report);
        return;
    }
    const auto colours = linear_table();
    std::vector<PointPair> endpoints;
    std::vector<Point2d> used_source;
    std::vector<std::vector<Point2d>> used_target(frames.size());
    for (const auto &row : claims) {
        const auto &a = grids[attached],&b = grids[row.reference];
        const auto p = resize(row.attached,a.working,a.original),q = resize(row.reference_pixel,b.working,b.original);
        endpoints.push_back({p,q});
        used_source.push_back(p);
        used_target[row.reference].push_back(q);
    }
    std::vector<FisheyePlaneClaim> measured,confirmed_training;
    std::vector<std::vector<Point2d>> confirmed_targets(frames.size());
    const auto acquired=[&](Point2d p) {
        const auto d=ray(attached,p);
        return d && observed_in_attachment(p,*d);
    };
    const auto native_gate=patch_config();
    for (std::size_t j = 0; j < frames.size(); ++j) {
        if (!rig.poses[j] || !apertures[j])
            continue;
        const auto target = read(j);
        const auto transfer = maps(*working.plane,j);
        for (std::size_t i = 0; i < claims.size(); ++i) {
            if (claims[i].reference != j || working.errors[i] < 0 ||
                working.errors[i] > GeometryConfig{}.inlier_threshold)
                continue;
            const auto trial = remeasure_anchor(original,target,endpoints[i],transfer[0],transfer[1],colours);
            if (trial.matched && apertures[j]->contains_interpolation_taps(*trial.matched)) {
                measured.push_back({j,endpoints[i].left,*trial.matched,false});
                used_target[j].push_back(*trial.matched);
                if (gap_audit && acquired(endpoints[i].left) && trial.drift<=native_gate.maximum_p95_drift) {
                    const auto proof=remeasure_anchor(original,target,{endpoints[i].left,*trial.matched},
                                                       transfer[0],transfer[1],colours);
                    if (proof.pass && proof.matched && apertures[j]->contains_interpolation_taps(*proof.matched)) {
                        confirmed_training.push_back({j,endpoints[i].left,*proof.matched,false});
                        confirmed_targets[j].push_back(*proof.matched);
                    }
                }
            }
        }
    }
    const auto refined = refine_fisheye_original_plane(grids[attached],grids,rig,*working.plane,measured);
    constexpr std::array<std::string_view,10> plane_labels{
        "horizontal","rim_anchors","horizontal_and_rim","rgb_verified","rgb_verified_horizontal","rgb_and_rim",
        "attachment_centre","attachment_centre_rgb","attachment_scale","attachment_scale_rgb"};
    std::array<std::optional<FisheyePlaneRefit>,plane_labels.size()> rim_planes;
    std::vector<Point2d> rim_source;
    std::vector<std::vector<Point2d>> rim_target(frames.size()),surface_targets(frames.size());
    struct Surface {
        std::optional<FisheyePlaneRefit> fit;
        std::vector<Point2d> hull,independent_support;
        std::size_t tested=0,inside=0,available=0,prior_pass=0,pass=0,gained=0,lost=0;
    };
    std::vector<Surface> surfaces;
    const auto inside_hull=[](std::span<const Point2d> hull,Point2d p) {
        if (hull.size()<3)
            return false;
        for (std::size_t i=0;i<hull.size();++i)
            if (orientation(hull[i],hull[(i+1)%hull.size()],p)<0)
                return false;
        return true;
    };
    const auto overlaps = [](Point2d p,std::span<const Point2d> points) {
        return std::ranges::any_of(points,[&](Point2d q) {
            return chip_distance(p,q)<=disjoint_crop_centres;
        });
    };
    if (gap_audit) {
        write_floor_plane_map(out/"working-floor-map.csv",*working.plane);
        write_floor_plane_map(out/"refined-floor-map.csv",refined.map);
        const auto controls=audit_ground_gap(out,*base_seams,attached,rig,refined.map,chart_basis,original,colours,
                                             read,coordinate,maps,acquired,used_source,used_target);
        std::ofstream heldout(out/"floor-gap-excluded-window.csv");
        heldout<<std::setprecision(17)<<"reference,reference_x,reference_y,floor_x,floor_y,"
                 "working_training,native_training,model_drift,model_rgb,model_pass,"
                 "remeasured_drift,remeasured_rgb,remeasured_pass,model_error_at_match,status\n";
        for (const auto &control:controls) {
            const auto separate=[](Point2d p,Point2d q){return chip_distance(p,q)>disjoint_crop_centres;};
            std::vector<FisheyePlaneClaim> kept;
            std::vector<std::size_t> kept_ids;
            for (std::size_t i=0;i<claims.size();++i)
                if (separate(endpoints[i].left,control.native.right) &&
                    (claims[i].reference!=control.reference || separate(endpoints[i].right,control.native.left))) {
                    kept.push_back(claims[i]);
                    kept_ids.push_back(i);
                }
            const auto seed=fit_fisheye_plane(frames[attached],frames,rig,kept);
            std::vector<FisheyePlaneClaim> clean;
            NativeTrial model_check,point_check;
            double model_error=-1;
            point_check.status="excluded_window_training_insufficient";
            if (seed.plane) {
                for (std::size_t j=0;j<frames.size();++j) {
                    if (!rig.poses[j] || !apertures[j])
                        continue;
                    const auto target=read(j);
                    const auto transfer=maps(*seed.plane,j);
                    for (std::size_t k=0;k<kept_ids.size();++k) {
                        const auto i=kept_ids[k];
                        if (claims[i].reference!=j || seed.errors[k]<0 ||
                            seed.errors[k]>GeometryConfig{}.inlier_threshold)
                            continue;
                        const auto trial=remeasure_anchor(original,target,endpoints[i],transfer[0],transfer[1],colours);
                        if (trial.matched && apertures[j]->contains_interpolation_taps(*trial.matched) &&
                            (j!=control.reference || separate(*trial.matched,control.native.left)))
                            clean.push_back({j,endpoints[i].left,*trial.matched,false});
                    }
                }
                const auto fit=refine_fisheye_original_plane(grids[attached],grids,rig,*seed.plane,clean);
                const auto transfer=maps(fit.map,control.reference);
                const auto target=read(control.reference);
                model_check=audit_patch(target,original,control.native.left,transfer[1],transfer[0],colours,patch_config());
                point_check=remeasure_anchor(target,original,control.native,transfer[1],transfer[0],colours);
                if (point_check.pass)
                    if (const auto predicted=transfer[1](control.native.left))
                        model_error=std::hypot(predicted->x-point_check.matched->x,
                                               predicted->y-point_check.matched->y);
            }
            heldout<<control.reference<<','<<control.native.left.x<<','<<control.native.left.y<<','
                   <<control.native.right.x<<','<<control.native.right.y<<','<<kept.size()<<','<<clean.size()<<','
                   <<model_check.drift<<','<<model_check.colour_gap<<','<<model_check.pass<<','
                   <<point_check.drift<<','<<point_check.colour_gap<<','<<point_check.pass<<','
                   <<model_error<<','<<point_check.status<<'\n';
        }
        finish(heldout);
        auto augmented=measured;
        const auto normal=transform(chart_basis,{0,0,1});
        for (const auto &control:controls) {
            const auto p=control.native.right,q=control.native.left;
            if (!acquired(p) || overlaps(p,used_source) || overlaps(q,used_target[control.reference]) ||
                overlaps(p,rim_source) || overlaps(q,rim_target[control.reference]))
                continue;
            rim_source.push_back(p);
            rim_target[control.reference].push_back(q);
            augmented.push_back({control.reference,p,q,false});
        }
        rim_planes[0]=refine_fisheye_horizontal_plane(grids[attached],grids,rig,*working.plane,measured,normal);
        rim_planes[6]=refine_fisheye_attachment_optics(grids[attached],grids,rig,*working.plane,
                                                       measured,FisheyeAttachmentFit::centre);
        rim_planes[8]=refine_fisheye_attachment_optics(grids[attached],grids,rig,*working.plane,
                                                       measured,FisheyeAttachmentFit::centre_and_scale);
        if (!rim_source.empty()) {
            rim_planes[1]=refine_fisheye_original_plane(grids[attached],grids,rig,*working.plane,augmented);
            rim_planes[2]=refine_fisheye_horizontal_plane(grids[attached],grids,rig,*working.plane,augmented,normal);
        }
        if (confirmed_training.size()>=GeometryConfig{}.minimum_inliers) {
            rim_planes[3]=refine_fisheye_original_plane(grids[attached],grids,rig,*working.plane,confirmed_training);
            rim_planes[4]=refine_fisheye_horizontal_plane(grids[attached],grids,rig,*working.plane,confirmed_training,normal);
            rim_planes[7]=refine_fisheye_attachment_optics(grids[attached],grids,rig,*working.plane,
                                                           confirmed_training,FisheyeAttachmentFit::centre);
            rim_planes[9]=refine_fisheye_attachment_optics(grids[attached],grids,rig,*working.plane,
                                                           confirmed_training,FisheyeAttachmentFit::centre_and_scale);
            if (!rim_source.empty()) {
                confirmed_training.insert(confirmed_training.end(),augmented.begin()+measured.size(),augmented.end());
                rim_planes[5]=refine_fisheye_original_plane(grids[attached],grids,rig,*working.plane,confirmed_training);
            }
        }
        const auto grouping=discover_fisheye_plane_groups(grids[attached],frames,rig,claims);
        surfaces.resize(grouping.groups.size());
        std::ofstream groups(out/"floor-surface-groups.csv");
        groups<<std::setprecision(17)<<"surface,frame,floor_x,floor_y,reference_x,reference_y,original_confirmed\n";
        struct ConfirmedSurfaceWindow {
            FisheyePlaneClaim claim;
            double drift,rgb;
        };
        std::vector<std::vector<ConfirmedSurfaceWindow>> observations(grouping.groups.size());
        for (std::size_t j=0;j<frames.size();++j) {
            if (!rig.poses[j] || !apertures[j])
                continue;
            const auto target=read(j);
            for (std::size_t i=0;i<grouping.groups.size();++i) {
                const auto &group=grouping.groups[i];
                const auto transfer=maps(group.plane,j);
                for (const auto row:group.members) {
                    if (claims[row].reference!=j)
                        continue;
                    const auto [p,q]=endpoints[row];
                    Point2d measured_q=q;
                    bool confirmed=false;
                    if (acquired(p)) {
                        const auto trial=remeasure_anchor(original,target,{p,q},transfer[0],transfer[1],colours);
                        if (trial.matched)
                            surface_targets[j].push_back(*trial.matched);
                        if (trial.matched && trial.drift<=native_gate.maximum_p95_drift &&
                            apertures[j]->contains_interpolation_taps(*trial.matched)) {
                            const auto proof=remeasure_anchor(original,target,{p,*trial.matched},
                                                              transfer[0],transfer[1],colours);
                            if (proof.matched)
                                surface_targets[j].push_back(*proof.matched);
                            if (proof.pass && proof.matched &&
                                apertures[j]->contains_interpolation_taps(*proof.matched)) {
                                measured_q=*proof.matched;
                                confirmed=true;
                                observations[i].push_back({{j,p,measured_q,false},proof.drift,proof.colour_gap});
                            }
                        }
                    }
                    groups<<i+1<<','<<j<<','<<p.x<<','<<p.y<<','<<measured_q.x<<','<<measured_q.y<<','<<confirmed<<'\n';
                }
            }
        }
        finish(groups);
        std::ofstream run(out/"floor-surface-run.json");
        run<<"{\"eligible\":"<<grouping.eligible<<",\"hypotheses\":"<<grouping.hypotheses
           <<",\"groups\":"<<grouping.groups.size()<<",\"budget_limited\":"
           <<std::boolalpha<<grouping.budget_limited<<"}\n";
        finish(run);
        std::ofstream summary(out/"floor-surface-discovery.csv");
        summary<<"surface,working_members,confirmed,disjoint_source_windows,reference_views,native_fit\n";
        for (std::size_t i=0;i<surfaces.size();++i) {
            auto &surface=surfaces[i];
            std::ranges::stable_sort(observations[i],{},[](const ConfirmedSurfaceWindow &window) {
                return std::pair{window.drift,window.rgb};
            });
            std::vector<Point2d> distinct;
            std::vector<FisheyePlaneClaim> fitting_windows;
            std::vector<bool> view_support(frames.size());
            for (const auto &window:observations[i]) {
                const auto &claim=window.claim;
                if (overlaps(claim.attached,distinct))
                    continue;
                distinct.push_back(claim.attached);
                fitting_windows.push_back(claim);
                view_support[claim.reference]=true;
            }
            const auto views=std::ranges::count(view_support,true);
            surface.hull=support_hull(std::move(distinct));
            if (fitting_windows.size()>=GeometryConfig{}.minimum_inliers && views>=2 && surface.hull.size()>=3) {
                const auto &seed=grouping.groups[i].plane;
                auto model=refine_fisheye_original_plane(grids[attached],grids,rig,seed,fitting_windows);
                if (model.training==fitting_windows.size())
                    surface.fit=std::move(model);
            }
            summary<<i+1<<','<<grouping.groups[i].members.size()<<','<<observations[i].size()<<','
                   <<fitting_windows.size()<<','<<views<<','<<bool(surface.fit)<<'\n';
        }
        finish(summary);
        std::ofstream surface_boundary(out/"floor-surface-rim.csv");
        surface_boundary<<std::setprecision(17)<<"surface,frame,floor_x,floor_y,inside_training_hull,transfer_error_px\n";
        for (const auto &control:controls) {
            const auto j=control.reference;
            const auto p=control.native.right,q=control.native.left;
            if (overlaps(p,used_source) || overlaps(q,used_target[j]) || overlaps(q,surface_targets[j]))
                continue;
            for (std::size_t i=0;i<surfaces.size();++i) {
                if (!surfaces[i].fit)
                    continue;
                const auto transfer=maps(surfaces[i].fit->map,j);
                const auto a=transfer[0](p),b=transfer[1](q);
                const auto error=a && b ? std::max(std::hypot(a->x-q.x,a->y-q.y),std::hypot(b->x-p.x,b->y-p.y)) : -1.;
                surface_boundary<<i+1<<','<<j<<','<<p.x<<','<<p.y<<','<<inside_hull(surfaces[i].hull,p)<<','<<error<<'\n';
            }
        }
        finish(surface_boundary);
        std::ofstream boundary(out/"floor-plane-heldout-rim.csv");
        boundary<<std::setprecision(17)<<"model,frame,floor_x,floor_y,reference_x,reference_y,transfer_error_px\n";
        for (const auto &control:controls) {
            const auto j=control.reference;
            const auto p=control.native.right,q=control.native.left;
            if (overlaps(p,used_source) || overlaps(q,used_target[j]) || overlaps(q,confirmed_targets[j]))
                continue;
            const auto check=[&](std::string_view label,const FisheyePlaneMap &map,std::optional<FisheyeAttachmentOptics> optics={}) {
                const auto transfer=maps(map,j,optics);
                const auto a=transfer[0](p),b=transfer[1](q);
                const auto error=a && b ? std::max(std::hypot(a->x-q.x,a->y-q.y),std::hypot(b->x-p.x,b->y-p.y)) : -1.;
                boundary<<label<<','<<j<<','<<p.x<<','<<p.y<<','<<q.x<<','<<q.y<<','<<error<<'\n';
            };
            check("baseline",refined.map);
            for (const auto i:{0U,3U,4U,6U,7U,8U,9U})
                if (rim_planes[i])
                    check(plane_labels[i],rim_planes[i]->map,rim_planes[i]->attachment_optics);
        }
        finish(boundary);
        std::ofstream support(out/"floor-plane-training.csv");
        support<<"frame,total_reciprocal,rgb_and_geometry_confirmed\n";
        for (std::size_t j=0;j<frames.size();++j)
            if (rig.poses[j])
                support<<j<<','<<std::ranges::count(measured,j,&FisheyePlaneClaim::reference)<<','
                       <<confirmed_targets[j].size()<<'\n';
        finish(support);
    }
    const auto line_study=line_audit
        ? audit_ground_lines(out,attached,rig,refined.map,chart_basis,original,read,coordinate,raw_coordinate)
        : GroundLineStudy{};
    const auto patch = patch_config();
    const double step = 4*patch.patch_radius*double(std::min(original.width,original.height))/512;
    std::vector<Point2d> lattice;
    for (double y = step/2; y < original.height; y += step)
        for (double x = step/2; x < original.width; x += step) {
            const Point2d p{x,y};
            const auto d = ray(attached,p);
            if (d && d->z > 0 && std::max(std::abs(d->x),std::abs(d->y)) <= ground_chart_extent*d->z &&
                observed_in_attachment(p,*d) && !overlaps(p,used_source))
                lattice.push_back(p);
        }
    struct FloorScaleQuery {
        Point2d point;
        double distance_to_rim;
        bool corner;
    };
    std::vector<FloorScaleQuery> scale_queries;
    std::ofstream scale_checks;
    const std::array<std::size_t,3> scale_radii{patch.patch_radius,8,12};
    if (gap_audit) {
        const auto ownership=read_rgb8(*base_seams/"seam-source-map.png");
        const auto gap=locate_fisheye_floor_gap(ownership,chart_basis);
        std::vector<Point2d> native_rim;
        if (gap)
            for (const auto p:gap->observed_boundary) {
                const auto world=equirectangular_direction(
                    {double(p%ownership.width),double(p/ownership.width)},ownership.width,ownership.height);
                const auto local=refined.map.source(world);
                if (const auto q=local ? coordinate(attached,*local) : std::nullopt)
                    native_rim.push_back(*q);
            }
        scale_checks.open(out/"floor-native-patch-scales.csv");
        scale_checks<<std::setprecision(17)<<"reference,query,source_x,source_y,rim_distance_px,model,radius_px,"
                     "projected_x,projected_y,matched_x,matched_y,drift_px,rgb_difference,pass,status\n";
        if (!native_rim.empty()) {
            const auto xx=std::ranges::minmax_element(native_rim,{},&Point2d::x);
            const auto yy=std::ranges::minmax_element(native_rim,{},&Point2d::y);
            const auto rim_distance=[&](Point2d p) {
                double nearest=std::numeric_limits<double>::infinity();
                if (p.x<xx.min->x-step || p.x>xx.max->x+step ||
                    p.y<yy.min->y-step || p.y>yy.max->y+step)
                    return nearest;
                for (const auto q:native_rim)
                    nearest=std::min(nearest,(p.x-q.x)*(p.x-q.x)+(p.y-q.y)*(p.y-q.y));
                return std::sqrt(nearest);
            };
            for (const auto p:lattice)
                if (const auto distance=rim_distance(p);distance<=step)
                    scale_queries.push_back({p,distance,false});
            auto corners=patch;
            corners.query_placement=NativeQueryPlacement::source_harris_positive;
            const auto eligible=[&](Point2d p) {
                return rim_distance(p)<=step && acquired(p) && !overlaps(p,used_source);
            };
            const std::array<std::function<bool(Point2d)>,1> masks{eligible};
            const auto selected=panorama::detail::native_overlap_harris_queries(original,corners,masks);
            for (const auto p:selected.front())
                if (p)
                    scale_queries.push_back({*p,rim_distance(*p),true});
        }
    }
    std::ofstream proof(out/"native-floor-checks.csv");
    proof << std::setprecision(17)
          << "frame,source_x,source_y,before_drift,before_rgb,before_pass,after_drift,after_rgb,after_pass\n";
    std::vector<Point2d> supported;
    const auto status = [&](const NativeTrial &trial) -> std::string_view {
        if (trial.pass)
            return "passed";
        if (trial.status == "patch_mismatch_or_low_target_texture")
            return trial.descriptor_distance < 0 ? "target_low_texture" : "descriptor_distance_exceeded";
        if (!trial.matched)
            return trial.status;
        const bool drift = trial.drift > patch.maximum_p95_drift;
        const bool colour = trial.colour_gap > NativeBlendConfig{}.maximum_colour_difference;
        return drift && colour ? "excessive_drift_and_rgb"
             : drift ? "excessive_drift" : "excessive_rgb";
    };
    std::map<std::string_view,std::array<std::size_t,2>> outcomes;
    struct FloorPlaneChecks {
        std::size_t tested=0,available=0,prior_pass=0,pass=0,gained=0,lost=0;
    };
    std::array<FloorPlaneChecks,plane_labels.size()> rim_checks;
    std::ofstream rim_details,surface_details;
    if (gap_audit) {
        surface_details.open(out/"floor-surface-heldout.csv");
        surface_details<<std::setprecision(17)<<"surface,frame,floor_x,floor_y,prior_pass,pass,drift_px,rgb_difference,status\n";
        rim_details.open(out/"floor-plane-heldout.csv");
        rim_details<<std::setprecision(17)<<"model,frame,source_x,source_y,prior_pass,prior_drift,prior_rgb,"
                       "candidate_pass,candidate_drift,candidate_rgb,status\n";
    }
    std::size_t tested = 0,before = 0,after = 0,lost = 0,views = 0;
    struct LineNativeChecks {std::size_t compared=0,before=0,after=0,lost=0,unavailable=0,blocked=0;};
    std::vector<LineNativeChecks> line_checks(line_study.models.size());
    std::vector<LineNativeChecks> corner_checks(line_study.models.size());
    std::ofstream line_details;
    if (line_audit) {
        line_details.open(out/"ground-line-native-crops.csv");
        line_details<<std::setprecision(17)<<"query_type,parameters,frame,source_x,source_y,prior_drift,after_drift,prior_rgb,after_rgb,prior_pass,after_pass,prior_status,after_status\n";
    }
    const auto raw_windows_touch=[&](std::size_t f,Point2d p) {
        return std::ranges::any_of(line_study.training[f],[&](const RawLineWindow &r) {
            return r.touches(p,original_crop_radius+1);
        });
    };
    constexpr std::size_t preview_side = 385,preview_area = preview_side*preview_side;
    constexpr double preview_half = (preview_side-1)/2.;
    RgbImage reference{preview_side,preview_side,std::vector<std::uint8_t>(3*preview_area)};
    RgbImage attachment = reference;
    std::vector<double> strength(preview_area,-2);
    const auto nadir_ray = transform(chart_basis,{0,0,1});
    const auto project_nadir = [&](const FisheyePlaneMap &map,std::optional<FisheyeAttachmentOptics> optics={}) -> std::optional<Point2d> {
        const auto local = map.source(nadir_ray);
        const auto lens=attachment_lens(optics);
        return local ? coordinate(attached,*local,lens ? &*lens : nullptr) : std::nullopt;
    };
    const auto nadir = project_nadir(refined.map);
    const auto preview_ray = [&](std::size_t p) {
        return transform(chart_basis,{(p%preview_side-preview_half)/preview_half,
                                      (p/preview_side-preview_half)/preview_half,1});
    };
    const auto paint = [&](RgbImage &canvas,std::size_t p,const RgbImage &image,Point2d q) {
        const auto rgb = native_rgb(image,q,colours);
        for (std::size_t c = 0; c < rgb.size(); ++c)
            canvas.pixels[3*p+c] = std::uint8_t(std::lround(255*linear_to_srgb(std::clamp(rgb[c],0.,1.))));
    };
    std::ofstream reference_audit;
    if (compare_references) {
        reference_audit.open(out/"native-floor-references.csv");
        reference_audit << std::setprecision(17)
            << "frame,training,steps,shared_checks,comparable_checks,unavailable_checks,"
               "shared_pass,local_pass,gained,lost,nadir_source_delta_px\n";
    }
    for (std::size_t j = 0; j < frames.size(); ++j) {
        if (!rig.poses[j] || !apertures[j])
            continue;
        const auto target = read(j);
        const auto prior = maps(*working.plane,j),candidate = maps(refined.map,j);
        std::array<std::optional<std::array<NativeCoordinateMap,2>>,plane_labels.size()> rim_maps;
        for (std::size_t i=0;i<rim_planes.size();++i)
            if (rim_planes[i])
                rim_maps[i]=maps(rim_planes[i]->map,j,rim_planes[i]->attachment_optics);
        std::vector<std::optional<std::array<NativeCoordinateMap,2>>> surface_maps(surfaces.size());
        for (std::size_t i=0;i<surfaces.size();++i)
            if (surfaces[i].fit)
                surface_maps[i]=maps(surfaces[i].fit->map,j);
        std::vector<std::array<NativeCoordinateMap,2>> line_maps;
        for (const auto &m:line_study.models)
            line_maps.push_back(maps(m.plane,j));
        std::optional<FisheyePlaneRefit> local_fit;
        std::optional<std::array<NativeCoordinateMap,2>> local_maps;
        std::size_t peer_checks = 0,peer_common = 0,peer_shared = 0,peer_local = 0,peer_gained = 0,peer_lost = 0;
        if (compare_references) {
            std::vector<FisheyePlaneClaim> one_reference;
            for (const auto &m : measured)
                if (m.reference == j)
                    one_reference.push_back(m);
            local_fit = refine_fisheye_original_plane(grids[attached],grids,rig,*working.plane,one_reference);
            if (local_fit->steps)
                local_maps = maps(local_fit->map,j);
        }
        for (const auto &query:scale_queries) {
            const auto &p=query.point;
            const auto working_pixel=prior[0](p),refined_pixel=candidate[0](p);
            if ((working_pixel && overlaps(*working_pixel,used_target[j])) ||
                (refined_pixel && overlaps(*refined_pixel,used_target[j])))
                continue;
            for (const auto &[model,transfer]:{std::pair{"working",&prior},std::pair{"refined",&candidate}}) {
                const auto projected=(*transfer)[0](p);
                if (!projected)
                    continue;
                for (const auto radius:scale_radii) {
                    auto config=patch;
                    config.patch_radius=radius;
                    const auto trial=audit_patch(original,target,p,(*transfer)[0],(*transfer)[1],colours,config);
                    const auto matched=trial.matched.value_or(Point2d{-1,-1});
                    scale_checks<<j<<','<<(query.corner ? "harris" : "grid")<<','<<p.x<<','<<p.y<<','
                                <<query.distance_to_rim<<','<<model<<','<<radius<<','<<projected->x<<','<<projected->y
                                <<','<<matched.x<<','<<matched.y<<','<<trial.drift<<','<<trial.colour_gap
                                <<','<<trial.pass<<','<<trial.status<<'\n';
                }
            }
        }
        for (std::size_t p = 0; p < preview_area; ++p) {
            const auto local = transform(*rig.poses[j],preview_ray(p),true);
            if (local.z <= strength[p])
                continue;
            if (const auto q = coordinate(j,local)) {
                strength[p] = local.z;
                paint(reference,p,target,*q);
            }
        }
        bool contributes = false;
        for (const auto p : lattice) {
            const auto a = prior[0](p),b = candidate[0](p);
            if (!a || !b || overlaps(*a,used_target[j]) || overlaps(*b,used_target[j]))
                continue;
            const auto old = audit_patch(original,target,p,prior[0],prior[1],colours,patch);
            const auto next = audit_patch(original,target,p,candidate[0],candidate[1],colours,patch);
            if (gap_audit && !overlaps(p,rim_source) && !overlaps(*a,rim_target[j]) && !overlaps(*b,rim_target[j]) &&
                !overlaps(*a,confirmed_targets[j]) && !overlaps(*b,confirmed_targets[j])) {
                for (std::size_t i=0;i<rim_maps.size();++i) {
                    if (!rim_maps[i])
                        continue;
                    auto &check=rim_checks[i];
                    const auto &alternate=*rim_maps[i];
                    const auto q=alternate[0](p);
                    NativeTrial verified;
                    verified.status="out_of_acquired_area";
                    if (q) {
                        if (overlaps(*q,used_target[j]) || overlaps(*q,rim_target[j]) || overlaps(*q,confirmed_targets[j]))
                            verified.status="overlaps_training";
                        else {
                            ++check.available;
                            verified=audit_patch(original,target,p,alternate[0],alternate[1],colours,patch);
                        }
                    }
                    ++check.tested;
                    check.prior_pass+=next.pass;
                    check.pass+=verified.pass;
                    check.gained+=!next.pass && verified.pass;
                    check.lost+=next.pass && !verified.pass;
                    rim_details<<plane_labels[i]<<','<<j<<','<<p.x<<','<<p.y<<','<<next.pass<<','<<next.drift<<','
                               <<next.colour_gap<<','<<verified.pass<<','<<verified.drift<<','<<verified.colour_gap<<','
                               <<verified.status<<'\n';
                }
            }
            if (!surfaces.empty() && !overlaps(*a,surface_targets[j]) && !overlaps(*b,surface_targets[j])) {
                for (std::size_t i=0;i<surface_maps.size();++i) {
                    if (!surface_maps[i])
                        continue;
                    auto &view=surfaces[i];
                    ++view.tested;
                    if (!inside_hull(view.hull,p))
                        continue;
                    ++view.inside;
                    const auto &transfer=*surface_maps[i];
                    const auto q=transfer[0](p);
                    NativeTrial trial;
                    trial.status="out_of_acquired_area";
                    if (q) {
                        if (overlaps(*q,used_target[j]) || overlaps(*q,surface_targets[j]))
                            trial.status="overlaps_training";
                        else {
                            ++view.available;
                            trial=audit_patch(original,target,p,transfer[0],transfer[1],colours,patch);
                        }
                    }
                    view.prior_pass+=next.pass;
                    view.pass+=trial.pass;
                    view.gained+=trial.pass && !next.pass;
                    view.lost+=next.pass && !trial.pass;
                    if (trial.pass)
                        view.independent_support.push_back(p);
                    surface_details<<i+1<<','<<j<<','<<p.x<<','<<p.y<<','<<next.pass<<','<<trial.pass<<','
                                   <<trial.drift<<','<<trial.colour_gap<<','<<trial.status<<'\n';
                }
            }
            if (!line_maps.empty()) {
                const auto d=ray(attached,p);
                const auto world=d ? refined.map.direction(*d) : std::nullopt;
                if (world && ground_line_control_position(*world,chart_basis))
                    for (std::size_t i=0;i<line_maps.size();++i) {
                        auto &check=line_checks[i];
                        const auto q=line_maps[i][0](p);
                        if (!q) {++check.unavailable;continue;}
                        if (overlaps(*q,used_target[j]) || raw_windows_touch(attached,p) || raw_windows_touch(j,*b) ||
                            raw_windows_touch(j,*q)) {++check.blocked;continue;}
                        const auto alternative=audit_patch(original,target,p,line_maps[i][0],line_maps[i][1],colours,patch);
                        ++check.compared;
                        check.before+=next.pass;
                        check.after+=alternative.pass;
                        check.lost+=next.pass && !alternative.pass;
                        line_details<<"lattice,"<<line_study.models[i].parameters<<","<<j<<","<<p.x<<","<<p.y<<","<<next.drift<<","
                            <<alternative.drift<<","<<next.colour_gap<<","<<alternative.colour_gap<<","
                            <<next.pass<<","<<alternative.pass<<","<<next.status<<","<<alternative.status<<"\n";
                    }
            }
            ++tested;
            before += old.pass;
            after += next.pass;
            ++outcomes[status(old)][0];
            ++outcomes[status(next)][1];
            if (local_fit) {
                ++peer_checks;
                peer_shared += next.pass;
            }
            if (local_maps) {
                const auto alternate = (*local_maps)[0](p);
                bool local_pass = false;
                if (alternate && !overlaps(*alternate,used_target[j])) {
                    ++peer_common;
                    local_pass = audit_patch(original,target,p,(*local_maps)[0],(*local_maps)[1],colours,patch).pass;
                }
                peer_local += local_pass;
                peer_gained += local_pass && !next.pass;
                peer_lost += next.pass && !local_pass;
            }
            lost += old.pass && !next.pass;
            if (next.pass) {
                contributes = true;
                supported.push_back(p);
            }
            proof << j << ',' << p.x << ',' << p.y << ',' << old.drift << ',' << old.colour_gap << ',' << old.pass
                  << ',' << next.drift << ',' << next.colour_gap << ',' << next.pass << '\n';
        }
        std::vector<Point2d> selected_corners;
        for (const auto p:line_study.corner_queries) {
            if (overlaps(p,used_source) || overlaps(p,selected_corners))
                continue;
            const auto base=candidate[0](p);
            if (!base || overlaps(*base,used_target[j]) || raw_windows_touch(j,*base))
                continue;
            selected_corners.push_back(p);
            const auto previous=audit_patch(original,target,p,candidate[0],candidate[1],colours,patch);
            for (std::size_t i=0;i<line_maps.size();++i) {
                auto &check=corner_checks[i];
                const auto q=line_maps[i][0](p);
                if (!q) {++check.unavailable;continue;}
                if (overlaps(*q,used_target[j]) || raw_windows_touch(j,*q)) {++check.blocked;continue;}
                const auto alternative=audit_patch(original,target,p,line_maps[i][0],line_maps[i][1],colours,patch);
                ++check.compared;
                check.before+=previous.pass;
                check.after+=alternative.pass;
                check.lost+=previous.pass && !alternative.pass;
                line_details<<"corner,"<<line_study.models[i].parameters<<","<<j<<","<<p.x<<","<<p.y<<","<<previous.drift<<","
                    <<alternative.drift<<","<<previous.colour_gap<<","<<alternative.colour_gap<<","<<previous.pass<<","<<alternative.pass<<","<<previous.status<<","<<alternative.status<<"\n";
            }
        }
        views += contributes;
        if (local_fit) {
            const auto projected = local_maps ? project_nadir(local_fit->map) : std::nullopt;
            const auto displacement = nadir && projected ? std::hypot(nadir->x-projected->x,nadir->y-projected->y) : -1.;
            reference_audit << j << ',' << local_fit->training << ',' << local_fit->steps << ',' << peer_checks << ','
                            << peer_common << ',' << peer_checks-peer_common << ',' << peer_shared << ',' << peer_local
                            << ',' << peer_gained << ',' << peer_lost << ',' << displacement << '\n';
        }
    }
    if (gap_audit) {
        finish(scale_checks);
        finish(surface_details);
        std::ofstream support(out/"floor-surface-validation.csv");
        support<<"surface,tested,inside_training_hull,comparable,prior_pass,pass,gained,lost,"
                 "nadir_inside_training_hull,nadir_inside_independent_hull\n";
        for (std::size_t i=0;i<surfaces.size();++i) {
            auto &surface=surfaces[i];
            const auto pole=surface.fit ? project_nadir(surface.fit->map) : std::nullopt;
            const auto independent_hull=support_hull(std::move(surface.independent_support));
            support<<i+1<<','<<surface.tested<<','<<surface.inside<<','<<surface.available<<','
                   <<surface.prior_pass<<','<<surface.pass<<','<<surface.gained<<','<<surface.lost<<','
                   <<(pole && inside_hull(surface.hull,*pole))<<','
                   <<(pole && inside_hull(independent_hull,*pole))<<'\n';
        }
        finish(support);
        finish(rim_details);
        std::ofstream comparison(out/"floor-plane-variants.csv");
        comparison<<std::setprecision(17)<<"model,available,added_anchors,training,steps,training_loss,"
                     "tested,observed,prior_pass,candidate_pass,gained,lost,nadir_shift_px,attachment_centre_dx_px,attachment_centre_dy_px,attachment_radial_scale\n";
        for (std::size_t i=0;i<rim_planes.size();++i) {
            const auto &model=rim_planes[i];
            const auto &check=rim_checks[i];
            const auto projected=model ? project_nadir(model->map,model->attachment_optics) : std::nullopt;
            const auto displacement=nadir && projected ? std::hypot(nadir->x-projected->x,nadir->y-projected->y) : -1.;
            const auto shared=rig.centre_shift_per_short_side;
            const auto optics=model ? model->attachment_optics.value_or(FisheyeAttachmentOptics{shared})
                                    : FisheyeAttachmentOptics{shared};
            const auto offset=optics.centre_shift_per_short_side;
            const auto size=std::min(grids[attached].original.width,grids[attached].original.height);
            const auto added=(i==1 || i==2 || i==5) ? rim_source.size() : 0;
            comparison<<plane_labels[i]<<','<<bool(model)<<','<<added<<','
                      <<(model ? model->training : 0)<<','<<(model ? model->steps : 0)<<','
                      <<(model ? model->final_loss : -1.)<<','<<check.tested<<','<<check.available<<','
                      <<check.prior_pass<<','<<check.pass<<','<<check.gained<<','<<check.lost<<','<<displacement<<','
                      <<size*(offset.x-shared.x)<<','<<size*(offset.y-shared.y)<<','<<optics.radial_scale<<'\n';
        }
        finish(comparison);
    }
    if (line_audit) {
        finish(line_details);
        std::ofstream line_summary(out/"ground-line-native-summary.csv");
        line_summary<<"query_type,parameters,compared,prior_pass,candidate_pass,lost,unavailable,training_window_overlap\n";
        for (std::size_t i=0;i<line_checks.size();++i) {
            for (const auto &[type,entry]:{std::pair{"lattice",line_checks[i]},std::pair{"corner",corner_checks[i]}})
                line_summary<<type<<","<<line_study.models[i].parameters<<","<<entry.compared<<","<<entry.before<<","<<entry.after<<","
                    <<entry.lost<<","<<entry.unavailable<<","<<entry.blocked<<"\n";
        }
        finish(line_summary);
    }
    if (compare_references)
        finish(reference_audit);
    if (compare_references) {
        std::ofstream ring(out/"native-floor-ring-overlap.csv");
        ring << "first,second,both_acquired,matched,passed,drift_over_limit,rgb_over_limit\n";
        for (std::size_t a = 0; a < frames.size(); ++a) {
            if (!rig.poses[a] || !apertures[a])
                continue;
            std::optional<RgbImage> first;
            for (std::size_t b = a+1; b < frames.size(); ++b) {
                if (!rig.poses[b] || !apertures[b])
                    continue;
                const auto transfer = [&](std::size_t from,std::size_t to,Point2d p) {
                    if (!apertures[from]->contains_interpolation_taps(p))
                        return std::optional<Point2d>{};
                    const auto r = ray(from,p);
                    return r ? coordinate(to,transform(*rig.poses[to],transform(*rig.poses[from],*r),true))
                             : std::nullopt;
                };
                const NativeCoordinateMap forward = [&](Point2d p) {return transfer(a,b,p);};
                const NativeCoordinateMap reverse = [&](Point2d p) {return transfer(b,a,p);};
                std::vector<Point2d> observed;
                for (std::size_t y = 0; y < patch.rows; ++y)
                    for (std::size_t x = 0; x < patch.columns; ++x) {
                        const auto world = transform(chart_basis,{(x+.5)*2/patch.columns-1,(y+.5)*2/patch.rows-1,1});
                        const auto local = transform(*rig.poses[a],world,true);
                        const auto q = coordinate(a,local);
                        if (q && forward(*q))
                            observed.push_back(*q);
                    }
                std::size_t matched = 0,passed = 0,drift = 0,rgb = 0;
                if (!observed.empty()) {
                    if (!first)
                        first = read(a);
                    const auto second = read(b);
                    for (const auto p : observed) {
                        const auto trial = audit_patch(*first,second,p,forward,reverse,colours,patch);
                        matched += trial.matched.has_value();
                        passed += trial.pass;
                        drift += trial.matched && trial.drift > patch.maximum_p95_drift;
                        rgb += trial.matched && trial.colour_gap > NativeBlendConfig{}.maximum_colour_difference;
                    }
                }
                ring << a << ',' << b << ',' << observed.size() << ',' << matched << ',' << passed << ','
                     << drift << ',' << rgb << '\n';
            }
        }
        finish(ring);
    }
    finish(proof);
    std::ofstream breakdown(out/"native-floor-outcomes.csv");
    breakdown << "reason,before,after\n";
    for (const auto &[name,counts] : outcomes)
        breakdown << name << ',' << counts[0] << ',' << counts[1] << '\n';
    finish(breakdown);
    double nearest = std::numeric_limits<double>::infinity();
    double enclosing_radius = -1,nadir_shift = -1;
    std::size_t nadir_refits = 0,requested_refits = 0;
    if (nadir) {
        std::vector<std::pair<double,double>> polar;
        for (const auto p : supported) {
            const auto dx = p.x-nadir->x,dy = p.y-nadir->y;
            polar.emplace_back(std::hypot(dx,dy),std::atan2(dy,dx));
        }
        std::ranges::sort(polar);
        if (!polar.empty())
            nearest = polar.front().first;
        std::vector<double> directions;
        for (const auto &[radius,angle] : polar) {
            if (radius == 0)
                continue;
            directions.insert(std::ranges::lower_bound(directions,angle),angle);
            double largest_gap = directions.front()+2*std::numbers::pi-directions.back();
            for (std::size_t i = 1; i < directions.size(); ++i)
                largest_gap = std::max(largest_gap,directions[i]-directions[i-1]);
            if (directions.size() >= 3 && largest_gap < std::numbers::pi) {
                enclosing_radius = radius;
                break;
            }
        }
        for (std::size_t omitted = 0; omitted < frames.size(); ++omitted) {
            std::vector<FisheyePlaneClaim> subset;
            for (const auto &row : measured)
                if (row.reference != omitted)
                    subset.push_back(row);
            if (subset.size() == measured.size())
                continue;
            ++requested_refits;
            const auto fit = refine_fisheye_original_plane(grids[attached],grids,rig,*working.plane,subset);
            if (!fit.steps)
                continue;
            const auto local = fit.map.source(nadir_ray);
            const auto p = local ? coordinate(attached,*local) : std::nullopt;
            if (!p)
                continue;
            ++nadir_refits;
            nadir_shift = std::max(nadir_shift,std::hypot(p->x-nadir->x,p->y-nadir->y));
        }
    }
    report << std::setprecision(17) << "{\"status\":\"native_floor_candidate_tested\",\"attachment_aperture_certified\":"
           << std::boolalpha << certified_attachment << ",\"training\":" << refined.training
           << ",\"steps\":" << refined.steps << ",\"initial_training_loss\":" << refined.initial_loss
           << ",\"final_training_loss\":" << refined.final_loss << ",\"independent_trials\":" << tested
           << ",\"rgb_pass_before\":" << before << ",\"rgb_pass_after\":" << after
           << ",\"rgb_pass_lost\":" << lost << ",\"reference_views_with_passes\":" << views
           << ",\"nadir_original\":[" << (nadir ? nadir->x : -1) << ',' << (nadir ? nadir->y : -1) << ']'
           << ",\"nearest_nadir_support_px\":" << (std::isfinite(nearest) ? nearest : -1)
           << ",\"nadir_enclosing_support_radius_px\":" << enclosing_radius
           << ",\"nadir_leave_one_reference_out_fits\":" << nadir_refits
           << ",\"nadir_leave_one_reference_out_attempts\":" << requested_refits
           << ",\"nadir_maximum_refit_shift_px\":" << nadir_shift
           << ",\"floor_composited\":false,\"panorama_permitted\":false}\n";
    finish(report);
    if (base_seams && !gap_audit) {
        const auto hull = support_hull(supported);
        const bool can_check_aperture=certified_attachment ||
            locate_fisheye_floor_gap(read_rgb8(*base_seams/"seam-source-map.png"),chart_basis).has_value();
        if (can_check_aperture && nadir && enclosing_radius > 0 && hull.size() >= 3 && nadir_refits >= 2 &&
            nadir_refits == requested_refits && nadir_shift <= patch.maximum_p95_drift) {
            write_spherical_floor_patch(out,*base_seams,attached,grids,rig,refined.map,chart_basis,
                                        original,colours,hull,*nadir,enclosing_radius,read,coordinate);
        } else {
            std::ofstream refused(out/"spherical-floor-patch.json");
            refused << "{\"status\":\"floor_patch_geometry_not_supported\",\"floor_composited\":false,"
                       "\"panorama_permitted\":false}\n";
            finish(refused);
        }
    }
    if (preview_guide && base_seams && !fs::exists(out/"spherical-floor-patch.png")) {
        const auto ownership=read_rgb8(*base_seams/"seam-source-map.png");
        const auto w=ownership.width,h=ownership.height;
        bool complete=true;
        for (std::size_t p=0;p<w*h && complete;++p)
            complete=ownership.pixels[3*p+1]!=0;
        const bool supported=views>=2 && locate_fisheye_floor_gap(ownership,chart_basis).has_value();
        if (supported || (complete && refined.steps)) {
            FloorPreviewGuide guide{w,h,0,std::vector<std::uint8_t>(4*w*h),!supported};
            guide.original=FloorPreviewOriginal{paths[attached],std::stoull(records[attached][5]),
                [map=refined.map,sensor=sensors[attached],g=grids[attached],aperture=apertures[attached],resize]
                (const RgbImage &photo,Direction3d world)->std::optional<Point2d> {
                    const auto direction=map.source(world);
                    if (!direction)
                        return {};
                    const auto point=sensor.coordinate(*direction);
                    if (!point)
                        return {};
                    const auto native=resize(*point,g.working,g.original);
                    return acquired_ground_taps(photo,aperture,native,*direction) ? std::optional(native) : std::nullopt;
                }};
            const auto encode=[](double channel) {
                return std::uint8_t(std::lround(255*linear_to_srgb(std::clamp(channel,0.,1.))));
            };
            for (std::size_t p=0;p<w*h;++p) {
                const auto world=equirectangular_direction({double(p%w),double(p/w)},w,h);
                const auto chart=transform(chart_basis,world,true);
                // Include the observed band outside the floor chart for the
                // Dirichlet boundary and the withheld neighbouring controls.
                if (std::max(std::abs(chart.x),std::abs(chart.y))>1.25*chart.z)
                    continue;
                const auto direction=refined.map.source(world);
                const auto q=direction ? coordinate(attached,*direction) : std::nullopt;
                if (!q)
                    continue;
                const auto rgb=native_rgb(original,*q,colours);
                for (std::size_t channel=0;channel<3;++channel)
                    guide.rgba[4*p+channel]=encode(rgb[channel]);
                guide.rgba[4*p+3]=255;
            }
            *preview_guide=std::move(guide);
        }
    }
    for (std::size_t p = 0; p < preview_area; ++p) {
        const auto local = refined.map.source(preview_ray(p));
        if (local)
            if (const auto q = coordinate(attached,*local))
                paint(attachment,p,original,*q);
    }
    using namespace panorama::detail::raster;
    constexpr std::size_t left = 16,right = left+preview_side+16,top = 44;
    Canvas sheet(right+preview_side+16,top+preview_side+36);
    sheet.text(left,16,"FIXED CAMERAS / NADIR",2);
    sheet.text(right,16,"MOVED PHOTO / PLANE PROJECTION",2);
    sheet.fit(reference,left,top,preview_side,preview_side);
    sheet.fit(attachment,right,top,preview_side,preview_side);
    for (const auto p : supported) {
        const auto local = ray(attached,p);
        const auto w = local ? refined.map.direction(*local) : std::nullopt;
        if (!w)
            continue;
        const auto d = transform(chart_basis,*w,true);
        if (d.z > 0 && std::max(std::abs(d.x),std::abs(d.y)) < d.z)
            sheet.rectangle(right+std::size_t(preview_half*(1+d.x/d.z)),
                            top+std::size_t(preview_half*(1+d.y/d.z)),2,2,{119,234,115});
    }
    sheet.text(left,top+preview_side+13,"GREEN PASSED ORIGINAL-PHOTO CHECK / CANDIDATE PROJECTION",1);
    sheet.save(out/"native-floor-comparison.png");
}

int review_ground_charts(const fs::path &run,const fs::path &out,std::size_t attached,
                         const Table &records,const FisheyeOriginalRig &rig,std::span<char *> paths,bool native,
                         const std::optional<fs::path> &base_seams,bool compare_references,bool line_audit,
                         bool gap_audit=false,bool external_attachment=false,
                         std::optional<FloorPreviewGuide> *preview_guide=nullptr) {
    require(paths.size() == records.size() && attached < records.size() && !rig.poses[attached],
            "Ground chart requires all original frames and an unlocated attachment");
    const auto circles = csv(run/"aperture/circles.csv",13);
    require(circles.size()==records.size() ||
                (external_attachment && circles.size()+1==records.size()),
            "Apertures do not match the frozen camera count");
    std::vector<std::optional<std::array<std::size_t,4>>> rectangles(records.size());
    const auto rectangle_path = run/"aperture/rectangular-apertures.csv";
    if (fs::exists(rectangle_path))
        for (const auto &row : csv(rectangle_path,5)) {
            const auto frame=index(row[0]);
            require(frame<circles.size(),"Rectangular aperture has no retained source");
            auto &bound=rectangles[frame];
            require(!bound,"Duplicate rectangular aperture");
            bound = std::array{index(row[1]),index(row[2]),index(row[3]),index(row[4])};
        }
    std::vector<std::size_t> insets(records.size());
    if (const auto inset_path=run/"aperture/rectangular-insets.csv";fs::exists(inset_path))
        for (const auto &row:csv(inset_path,2)) {
            const auto frame=index(row[0]),inset=index(row[1]);
            require(frame<circles.size() && rig.poses[frame] && inset && !insets[frame] && !rectangles[frame],
                    "Invalid inset rectangular aperture in ground chart");
            insets[frame]=inset;
        }
    const auto regions=read_aperture_regions(run/"aperture/rectangular-regions.csv",records.size());
    const auto bracket_witnesses=read_bracket_apertures(run/"aperture/bracket-apertures.txt",records.size());
    std::vector<SeriesFrame> frames;
    for (std::size_t i = 0; i < records.size(); ++i)
        frames.push_back({index(records[i][3]),index(records[i][4])});
    const auto down=estimate_ground_direction(rig.poses);
    require(down.has_value(),"Optical axes do not define a ring plane");
    const auto normal=*down;
    const auto cross = [](Direction3d a,Direction3d b) {
        return Direction3d{a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
    };
    const auto u = cross(normal,std::abs(normal.z) < .9 ? Direction3d{0,0,1} : Direction3d{1,0,0});
    const auto length = std::hypot(u.x,u.y,u.z);
    const Direction3d x_axis{u.x/length,u.y/length,u.z/length}, y_axis = cross(normal,x_axis);
    const Homography chart_basis{x_axis.x,y_axis.x,normal.x,x_axis.y,y_axis.y,normal.y,x_axis.z,y_axis.z,normal.z};

    constexpr int side = 1201, half = (side-1)/2;
    constexpr double focal = half/ground_chart_extent;
    constexpr int tile = 256, spacing = tile+14, columns = 3;
    constexpr double feature_fold_cell = 32;
    const auto count = std::ranges::count_if(rig.poses,[](const auto &p){return p.has_value();})+1;
    using namespace panorama::detail::raster;
    Canvas gallery(2*14+columns*spacing,50+((count+columns-1)/columns)*(spacing+20));
    gallery.text(14,15,"GROUND PLANE / RECTILINEAR FEATURE INPUTS",2);
    std::vector<Features> features(records.size());
    std::vector<std::optional<FisheyeAcquiredAperture>> apertures(records.size());
    std::size_t shown = 0;
    cv::setNumThreads(4);
    for (std::size_t i = 0; i < records.size(); ++i) {
        if (!rig.poses[i] && i != attached)
            continue;
        const auto image = read_rgb8(paths[i],maximum_resampling_source_pixels);
        const auto &row = records[i];
        require(index(row[0]) == i && image.width == index(row[1]) && image.height == index(row[2]) &&
                    rgb8_fingerprint(image,maximum_resampling_source_pixels) == std::stoull(row[5]),
                "Ground chart was given a different original JPEG");
        const auto sensor = rig.sensor(frames[i]);
        const auto local = [&](Point2d p) {
            Direction3d ray{(p.x-half)/focal,(p.y-half)/focal,1};
            const auto norm = std::hypot(ray.x,ray.y,ray.z);
            ray = {ray.x/norm,ray.y/norm,ray.z/norm};
            if (rig.poses[i])
                ray = transform(*rig.poses[i],transform(chart_basis,ray),true);
            return sensor.coordinate(ray);
        };
        const auto *circle=i<circles.size() ? &circles[i] : nullptr;
        const bool circular=circle && (*circle)[2]=="1";
        const auto &bracket=bracket_witnesses[i];
        require((!circle || index((*circle)[0])==i) && (!rig.poses[i] || circular || rectangles[i] ||
                    insets[i] || bracket || !regions[i].empty()),
                "Ground chart requires an independently measured aperture for each reference");
        if (rig.poses[i] && rectangles[i])
            require(!circular && measure_fisheye_aperture(image).rectangular_corners == rectangles[i],
                    "Ground chart rectangular support differs from the original JPEG");
        if (insets[i])
            require(!circular && measure_rectangular_aperture_inset(image)==insets[i],
                    "Ground chart inset support differs from the original JPEG");
        if (!regions[i].empty())
            require(!circular && !rectangles[i] && !insets[i] && !bracket &&
                        measure_rectangular_aperture_regions(image)==regions[i],
                    "Ground chart local support differs from the original JPEG");
        Point2d centre{};
        double radius=0;
        if (bracket) {
            apertures[i]=replay_bracket_aperture(paths[i],image,*bracket);
            require(apertures[i].has_value(),"Ground chart exposure aperture differs from the original JPEG");
        } else if (circular) {
            centre={number((*circle)[3]),number((*circle)[4])};
            radius=number((*circle)[6]);
            apertures[i] = FisheyeAcquiredAperture{image.width,image.height,
                CircularFisheyeAperture{centre,number((*circle)[5]),radius}};
        } else if (rectangles[i] || insets[i] || !regions[i].empty())
            apertures[i] = FisheyeAcquiredAperture{image.width,image.height,{},insets[i],regions[i]};
        else if (i == attached && native) {
            const auto result = measure_fisheye_aperture(image);
            if (result.aperture || result.rectangular_corners)
                apertures[i] = FisheyeAcquiredAperture{image.width,image.height,result.aperture};
        }
        cv::Mat raw,xmap(side,side,CV_32FC1,cv::Scalar(-1)),ymap=xmap.clone(),
            valid(side,side,CV_8UC1,cv::Scalar(0)),warped;
        cv::cvtColor(cv::Mat(int(image.height),int(image.width),CV_8UC3,
                             const_cast<std::uint8_t *>(image.pixels.data())),raw,cv::COLOR_RGB2GRAY);
        for (int y = 0; y < side; ++y)
            for (int x = 0; x < side; ++x) {
                const auto p = local({double(x),double(y)});
                if (!p)
                    continue;
                const auto xx = (p->x+.5)*image.width/frames[i].width-.5;
                const auto yy = (p->y+.5)*image.height/frames[i].height-.5;
                if (xx < 0 || yy < 0 || xx >= image.width-1 || yy >= image.height-1 ||
                    (!bracket && rig.poses[i] && circular && std::hypot(xx-centre.x,yy-centre.y)+std::numbers::sqrt2 > radius) ||
                    ((insets[i] || bracket || !regions[i].empty()) &&
                        !apertures[i]->contains_interpolation_taps({xx,yy})))
                    continue;
                xmap.at<float>(y,x) = float(xx);
                ymap.at<float>(y,x) = float(yy);
                valid.at<std::uint8_t>(y,x) = 255;
            }
        cv::remap(raw,warped,xmap,ymap,cv::INTER_LINEAR);
        auto found = detect({warped,valid,sensor},false);
        for (auto &p : found.positions)
            p = local(p).value();
        features[i] = std::move(found);
        cv::Mat small;
        cv::resize(warped,small,{tile,tile},0,0,cv::INTER_AREA);
        RgbImage preview{tile,tile,std::vector<std::uint8_t>(3*tile*tile)};
        for (int y = 0; y < tile; ++y)
            for (int x = 0; x < tile; ++x)
                std::fill_n(preview.pixels.data()+3*(y*tile+x),3,small.at<std::uint8_t>(y,x));
        const auto column = shown%columns,row_index = shown/columns;
        const auto x = 14+column*spacing,y = 43+row_index*(spacing+20);
        gallery.text(x,y,"F"+std::to_string(i)+(i == attached ? " / ATTACHMENT" : " / REFERENCE"),1);
        gallery.fit(preview,x,y+14,tile,tile);
        ++shown;
    }
    gallery.save(out/"ground-charts.png");

    std::vector<FisheyePlaneClaim> claims;
    for (std::size_t j = 0; j < records.size(); ++j)
        if (rig.poses[j])
            for (const auto &[a,b] : match(features[attached],features[j])) {
                const auto p = features[attached].positions[a],q = features[j].positions[b];
                const auto column = std::floor(p.x/feature_fold_cell),row = std::floor(p.y/feature_fold_cell);
                const bool holdout = (int(column)+2*int(row))%3 == 1;
                claims.push_back({j,p,q,holdout});
            }
    const auto candidate = fit_fisheye_plane(frames[attached],frames,rig,claims);
    const auto to_original = [&](std::size_t frame,Point2d p) {
        const auto &record = records[frame];
        return Point2d{(p.x+.5)*index(record[1])/frames[frame].width-.5,
                       (p.y+.5)*index(record[2])/frames[frame].height-.5};
    };
    struct NativeEndpoints {
        Point2d source,target;
        std::size_t reference;
    };
    std::vector<NativeEndpoints> reserved;
    for (const auto &p : claims)
        if (p.held_out)
            reserved.push_back({to_original(attached,p.attached),to_original(p.reference,p.reference_pixel),p.reference});
    const auto overlap = [](Point2d p,Point2d q) {
        constexpr auto disjoint = 2*fisheye_original_crop_radius+1;
        return std::max(std::abs(p.x-q.x),std::abs(p.y-q.y)) <= disjoint;
    };
    std::vector<FisheyePlaneClaim> isolated;
    for (const auto &p : claims) {
        const auto a = to_original(attached,p.attached),b = to_original(p.reference,p.reference_pixel);
        if (p.held_out || std::ranges::none_of(reserved,[&](const auto &r) {
                return overlap(a,r.source) || (p.reference == r.reference && overlap(b,r.target));
            }))
            isolated.push_back(p);
    }
    const auto strict = fit_fisheye_plane(frames[attached],frames,rig,isolated);
    std::ofstream pairs(out/"ground-pairs.csv"),verdict(out/"metrics.json");
    pairs << std::setprecision(17) << "reference,attached_x,attached_y,reference_x,reference_y,held_out\n";
    for (const auto &p : claims)
        pairs << p.reference << ',' << p.attached.x << ',' << p.attached.y << ',' << p.reference_pixel.x << ','
              << p.reference_pixel.y << ',' << p.held_out << '\n';
    verdict << std::setprecision(17) << "{\"attached_frame\":" << attached
            << ",\"training\":" << candidate.training << ",\"training_inliers\":" << candidate.training_inliers
            << ",\"training_views\":" << candidate.training_views
            << ",\"held_out\":" << candidate.held_out << ",\"heldout_inliers\":" << candidate.heldout_inliers
            << ",\"heldout_views\":" << candidate.heldout_views
            << ",\"crop_isolation\":{\"training\":" << strict.training
            << ",\"training_inliers\":" << strict.training_inliers
            << ",\"heldout_inliers\":" << strict.heldout_inliers << ",\"heldout_views\":" << strict.heldout_views << '}'
            << ",\"normal\":[" << normal.x << ',' << normal.y << ',' << normal.z << ']'
            << ",\"plane_accepted\":false,\"panorama_permitted\":false}\n";
    finish(pairs);
    finish(verdict);
    if (native)
        review_ground_originals(out,attached,records,rig,frames,apertures,paths,std::move(claims),chart_basis,base_seams,
                               compare_references,line_audit,gap_audit,preview_guide);
    return 0;
}

std::size_t append_isolated_ground_source(const fs::path &run,Table &retained) {
    const auto ledger=run/"view-consistency";
    const auto full=csv(run/"sources.csv",6);
    const auto membership=csv(ledger/"retained-frames.csv",2);
    const auto decision=ledger/"metrics.json";
    require(fs::file_size(decision)<4096,"Oversize frozen isolation summary");
    std::ifstream stream(decision);
    std::string metadata;
    std::smatch fields;
    const std::regex outlier(R"re("training_outlier":([0-9]+),"confirmed_outlier":([0-9]+))re");
    require(bool(std::getline(stream,metadata)) && std::regex_search(metadata,fields,outlier),
            "Missing confirmed isolation in the frozen rotation review");
    const auto isolated=index(fields[2].str());
    require(full.size()==retained.size()+1 && membership.size()==retained.size() && isolated<full.size() &&
                full.size()<=maximum_spherical_sources && index(fields[1].str())==isolated,
            "Frozen isolation must identify one original outside the retained camera set");
    for (std::size_t i=0;i<retained.size();++i) {
        const auto original=i+(i>=isolated);
        require(index(membership[i][0])==i && index(membership[i][1])==original &&
                    index(retained[i][0])==i && index(full[original][0])==original &&
                    std::equal(retained[i].begin()+1,retained[i].end(),full[original].begin()+1),
                "Retained support changed its original bindings");
    }
    auto attachment=full[isolated];
    require(index(attachment[0])==isolated,"Isolated source does not match its frozen original slot");
    attachment[0]=std::to_string(retained.size());
    retained.push_back(std::move(attachment));
    return isolated;
}

int review_ground_attachments(const fs::path &run,const fs::path &out,const Table &records,
                              const FisheyeOriginalRig &rig,const fs::path &base_seams,
                              std::span<char *> paths,std::optional<std::size_t> isolated,
                              panorama::fisheye_cli::FloorSelection *result,bool request_preview_guide,
                              bool measure_orientation) {
    require(paths.size()==records.size(),"Automatic floor selection requires the complete frozen image set");
    using ImageKey=std::tuple<std::size_t,std::size_t,std::uint64_t>;
    std::map<ImageKey,std::size_t> slots;
    for (std::size_t i=0;i<records.size();++i) {
        const auto &r=records[i];
        require(index(r[0])==i &&
                slots.emplace(ImageKey{index(r[1]),index(r[2]),std::stoull(r[5])},i).second,
                "Automatic floor selection requires unique frozen originals");
    }
    std::vector<char *> ordered(records.size());
    for (auto path:paths) {
        const auto image=read_rgb8(path,maximum_resampling_source_pixels);
        const auto key=ImageKey{image.width,image.height,rgb8_fingerprint(image,maximum_resampling_source_pixels)};
        const auto found=slots.find(key);
        require(found!=slots.end() && !ordered[found->second],"Original image is unexpected or supplied twice");
        ordered[found->second]=path;
    }
    auto orientation=measure_orientation
        ? measure_ring_orientation(run/"aperture",records,rig,ordered) : std::nullopt;
    if (measure_orientation && !orientation && fs::is_regular_file(run/"aperture/bracket-apertures.txt")) {
        constexpr int cubemap_face_half_field=45;
        orientation=measure_ring_orientation(run/"aperture",records,rig,ordered,768);
        // A feature-poor pole may still have reliable depths at the
        // periphery of a standard cubemap face.
        if (!orientation)
            orientation=measure_ring_orientation(run/"aperture",records,rig,ordered,512,cubemap_face_half_field);
        if (!orientation)
            orientation=measure_ring_orientation(run/"aperture",records,rig,ordered,768,cubemap_face_half_field);
        // A registered exposure from this same shutter event can reveal more
        // texture while leaving the export sources and their geometry intact.
        if (!orientation)
            orientation=measure_ring_orientation(run/"aperture",records,rig,ordered,512,33,true);
    }

    std::size_t attempts=0,preview_guides=0;
    std::vector<std::size_t> passed;
    std::optional<FloorPreviewGuide> guide;
    for (std::size_t i=0;i<rig.poses.size();++i) {
        if (rig.poses[i])
            continue;
        ++attempts;
        auto id=i;
        if (isolated)
            id=i+1==records.size() ? *isolated : i+(i>=*isolated);
        const auto candidate=out/("frame-"+std::to_string(id));
        fs::create_directory(candidate);
        std::optional<FloorPreviewGuide> candidate_guide;
        const auto status=review_ground_charts(run,candidate,i,records,rig,ordered,true,base_seams,false,false,
                                               false,isolated.has_value(),
                                               request_preview_guide && preview_guides<2 ? &candidate_guide : nullptr);
        require(status==0,"Automatic floor candidate did not finish its native checks");
        if (candidate_guide) {
            ++preview_guides;
            if (preview_guides==1) {
                candidate_guide->original_frame=id;
                guide=std::move(candidate_guide);
            } else {
                guide.reset();
            }
        }
        if (fs::exists(candidate/"spherical-floor-patch.png"))
            passed.push_back(id);
    }
    std::ofstream report(out/"auto-floor.json");
    report<<"{\"status\":\""<<(attempts==0 ? "no_unlocated_frame" : passed.empty() ? "floor_not_supported" :
                                 passed.size()==1 ? "floor_selected" : "multiple_verified_floor_candidates")
          <<"\",\"attempts\":"<<attempts<<",\"proven_candidates\":"<<passed.size()<<",\"selected_frame\":";
    if (passed.size()==1)
        report<<passed.front()<<",\"selected_output\":\"frame-"<<passed.front()<<"\"";
    else
        report<<"null,\"selected_output\":null";
    if (isolated)
        report<<",\"isolated_original_frame\":"<<*isolated<<",\"retained_sources\":"<<records.size()-1;
    if (measure_orientation) {
        report<<",\"ring_orientation\":";
        if (orientation) {
            const auto &vote=*orientation;
            report<<std::setprecision(17)<<"{\"status\":\"polar_depth_order_confirmed\",\"down\":["
                  <<vote.down.x<<','<<vote.down.y<<','<<vote.down.z<<"],\"near_samples\":["
                  <<vote.near_samples[0]<<','<<vote.near_samples[1]<<"],\"far_samples\":["
                  <<vote.far_samples[0]<<','<<vote.far_samples[1]<<"],\"near_height\":["
                  <<vote.near_height[0]<<','<<vote.near_height[1]<<"],\"far_height\":["
                  <<vote.far_height[0]<<','<<vote.far_height[1]<<']';
            if (vote.chart_width!=512)
                report<<",\"chart_width\":"<<vote.chart_width;
            if (vote.chart_half_field_degrees!=33)
                report<<",\"chart_half_field_degrees\":"<<vote.chart_half_field_degrees;
            if (vote.used_exposure_witness)
                report<<",\"feature_exposure\":\"verified_exposure_witness\"";
            report<<'}';
        } else
            report<<"{\"status\":\"unverified_polar_depth_order\"}";
    }
    report<<",\"panorama_permitted\":false}\n";
    finish(report);
    if (result)
        *result = {attempts,passed.size(),passed.size()==1 ? std::optional(passed.front()) : std::nullopt,
                   estimate_ground_direction(rig.poses),passed.empty() ? std::move(guide) : std::nullopt,orientation};
    return 0;
}

int panorama::fisheye_cli::ground(int argc,char **argv,FloorSelection *result,bool request_preview_guide,
                                  const fs::path *chosen_rig) try {
    const auto mode = argc >= 2 ? std::string_view(argv[1]) : std::string_view{};
    if (argc == 2 && mode == "--verify-acquired-ground-taps") {
        verify_acquired_ground_taps();
        return 0;
    }
    if (argc == 2 && mode == "--verify-ring-with-poles") {
        verify_ring_with_polar_views();
        return 0;
    }
    if (argc == 2 && mode == "--verify-ground-lines") {
        verify_ground_line_profiles();
        verify_ground_line_warp_model();
        verify_floor_gap_matching();
        return 0;
    }
    if (argc == 2 && mode == "--verify-local-features") {
        verify_local_features();
        return 0;
    }
    const bool gap_audit = argc >= 8 && mode == "--ground-gap-controls";
    const bool patch = argc >= 8 && (mode == "--ground-patch" || gap_audit);
    const bool measure_orientation=mode=="--ground-auto-patch-orientation";
    const bool auto_patch = argc >= 7 && (mode == "--ground-auto-patch" || measure_orientation);
    const bool compare_references = mode == "--ground-references";
    const bool line_audit = mode == "--ground-lines";
    const bool ground = patch || auto_patch || (argc >= 7 &&
        (mode == "--ground" || mode == "--ground-native" || compare_references || line_audit));
    require(argc == 4 || ground,
            "Use --ground[-native|-patch|-references|-lines] FISHEYE_RUN OUTPUT_DIR ATTACHED_FRAME "
            "[BASE_SEAMS for patch] ORIGINALS. For --ground-gap-controls pass the same arguments as --ground-patch. "
            "For automatic selection, use --ground-auto-patch FISHEYE_RUN OUTPUT_DIR BASE_SEAMS|--auto-seams ORIGINALS");
    const fs::path run(argv[ground ? 2 : 1]),images(ground ? "" : argv[2]),out(argv[3]);
    require(!fs::exists(out) || (fs::is_directory(out) && fs::is_empty(out)),
            "Comparison output must be new or empty");
    fs::create_directories(out);
    const auto retained_seams=run/"retained/aperture/seams";
    fs::path floor_seams;
    bool isolated_floor=false;
    if (auto_patch) {
        const bool have_retained=fs::is_directory(retained_seams);
        floor_seams=argv[4];
        if (floor_seams=="--auto-seams")
            floor_seams=have_retained ? retained_seams : run/"aperture/seams";
        require(fs::is_directory(floor_seams),"No frozen seam output for automatic floor selection");
        isolated_floor=have_retained && fs::equivalent(retained_seams,floor_seams);
    }
    const auto reference_run=isolated_floor ? run/"retained" : run;
    const auto rig=ground ? selected_rig(reference_run, chosen_rig) :
        fs::exists(reference_run/"refit/poses.csv") ? reference_run/"refit" : reference_run;
    auto records=csv(rig/"sources.csv",6);
    require(records.size() >= 2 && records.size() <= maximum_spherical_sources,"Wrong frozen rig size");
    require(fs::file_size(rig/"metrics.json") < 4096,"Oversize frozen optics summary");
    std::ifstream summary(rig/"metrics.json");
    std::string line;
    require(bool(std::getline(summary,line)),"Missing frozen optics summary");
    const std::regex model(R"re("projection":"(equidistant|equisolid|rectilinear)","focal_per_short_side":([-+0-9.eE]+))re");
    std::smatch fields;
    require(std::regex_search(line,fields,model),"Missing fitted lens in frozen optics summary");
    const auto lens=fields[1]=="rectilinear" ? FisheyeProjection::rectilinear :
                    fields[1]=="equisolid" ? FisheyeProjection::equisolid : FisheyeProjection::equidistant;
    const auto focal = number(fields[2]);
    const std::regex radial(R"re("radial_bend":([-+0-9.eE]+))re");
    const auto bend = std::regex_search(line,fields,radial) ? number(fields[1]) : 0.;
    const std::regex outer_pattern(R"re("outer_radial_bend":([-+0-9.eE]+))re");
    const auto outer = std::regex_search(line,fields,outer_pattern) ? number(fields[1]) : 0.;
    std::vector<std::optional<Homography>> pose(records.size());
    for(const auto &r:csv(rig/"poses.csv",10)){
        Homography m;
        for(int k=0;k<9;++k) m[k]=number(r[k+1]);
        pose.at(index(r[0]))=m;
    }
    if (ground) {
        const std::regex shift(R"re("optical_shift_x_per_short_side":([-+0-9.eE]+),"optical_shift_y_per_short_side":([-+0-9.eE]+))re");
        const auto centre = std::regex_search(line,fields,shift) ? Point2d{number(fields[1]),number(fields[2])} : Point2d{};
        std::optional<std::size_t> isolated;
        if (isolated_floor) {
            isolated=append_isolated_ground_source(run,records);
            pose.emplace_back();
        }
        const FisheyeOriginalRig geometry{lens,focal,bend,pose,centre,outer,read_radial_profile(line)};
        if (auto_patch)
            return review_ground_attachments(reference_run,out,records,geometry,floor_seams,
                                             std::span(argv+5,std::size_t(argc-5)),isolated,result,
                                             request_preview_guide,measure_orientation);
        const auto originals = patch ? 6 : 5;
        const auto base_seams = patch ? std::optional(fs::path(argv[5])) : std::nullopt;
        return review_ground_charts(run,out,index(argv[4]),records,geometry,
                                    std::span(argv+originals,std::size_t(argc-originals)),mode != "--ground",base_seams,
                                    compare_references,line_audit,gap_audit);
    }
    std::vector<std::optional<FisheyePlaneMap>> planes(records.size());
    for (std::size_t i = 0; i < records.size(); ++i) {
        if (pose[i])
            continue;
        const auto folder = run/("plane-F"+std::to_string(i));
        const auto file = fs::exists(folder/"native-refit-map.csv") ? folder/"native-refit-map.csv" : folder/"plane-map.csv";
        if (!fs::exists(file))
            continue;
        const auto data = csv(file,10);
        require(data.size() == 3,"Wrong frozen plane map");
        FisheyePlaneMap plane;
        for (std::size_t k = 0; k < 9; ++k) {
            plane.source_to_world[k] = number(data[0][k+1]);
            plane.world_to_source[k] = number(data[1][k+1]);
        }
        plane.source_axis = {number(data[2][1]),number(data[2][2]),number(data[2][3])};
        plane.world_axis = {number(data[2][4]),number(data[2][5]),number(data[2][6])};
        planes[i] = plane;
    }
    std::vector<SampledFrame> inputs;
    std::vector<SeriesFrame> frames;
    std::vector<std::uint64_t> work_fingerprints;
    cv::setNumThreads(4);
    for(std::size_t i=0;i<records.size();++i){
        auto rgb=read_rgb8(images/("F"+std::to_string(i)+".png"));
        require(rgb.width==index(records[i][3]) && rgb.height==index(records[i][4]),"Wrong prepared grid");
        cv::Mat gray;
        cv::cvtColor(cv::Mat(int(rgb.height),int(rgb.width),CV_8UC3,rgb.pixels.data()),gray,cv::COLOR_RGB2GRAY);
        frames.push_back({rgb.width,rgb.height});
        work_fingerprints.push_back(rgb8_fingerprint(rgb));
        inputs.push_back({gray,support(gray),FisheyeSensor({rgb.width,rgb.height},focal*std::min(rgb.width,rgb.height),
                                                         lens,bend,{},outer)});
    }
    const auto project=[&](std::size_t a,std::size_t b,Point2d p)->std::optional<Point2d>{
        const auto u=inputs[a].lens.direction(p);
        if(!u) return {};
        if (!pose[a] && !pose[b])
            return {};
        const auto d=pose[a] ? std::optional(transform(*pose[a],*u))
                              : planes[a] ? planes[a]->direction(*u) : std::nullopt;
        if(!d) return {};
        const auto q=pose[b] ? std::optional(transform(*pose[b],*d,true))
                              : planes[b] ? planes[b]->source(*d) : std::nullopt;
        return q ? inputs[b].lens.coordinate(*q) : std::nullopt;
    };
    std::ofstream stats(out/"pairs.csv"),rows(out/"matches.csv"),united(out/"union.csv"),fresh(out/"refitted-graphs.csv");
    stats << "chart,first,second,keys_first,keys_second,mutual,projectable,within_2_5px,distinct_within_2_5px\n";
    rows << std::setprecision(17) << "chart,first,second,ax,ay,bx,by,error_px\n";
    std::vector<std::vector<PointPair>> verified(records.size()*records.size());
    std::vector<std::vector<PointPair>> proposals(records.size()*records.size());
    std::array<std::vector<SeriesFitMatch>,2> per_chart;
    united << "first,second,distinct_within_2_5px\n";
    for(bool stereo:{false,true}){
        const std::string_view name=stereo?"stereo":"fisheye";
        std::vector<Features> all;
        for(const auto &i:inputs) all.push_back(detect(i,stereo));
        for(std::size_t a=0;a<all.size();++a) for(std::size_t b=a+1;b<all.size();++b){
            const auto pairs=match(all[a],all[b]);
            std::size_t observable=0,pass=0;
            std::vector<PointPair> distinct;
            for(const auto &[i,j]:pairs){
                const auto p=all[a].positions[i],q=all[b].positions[j];
                per_chart[stereo].push_back({a,b,{p,q},1});
                append_distinct(proposals[a*records.size()+b],{p,q});
                const auto v=project(a,b,p),u=project(b,a,q);
                const auto d=u&&v?std::max(std::hypot(u->x-p.x,u->y-p.y),std::hypot(v->x-q.x,v->y-q.y)):-1;
                observable+=d>=0;
                pass+=d>=0 && d<=2.5;
                if (d >= 0 && d <= 2.5) {
                    append_distinct(distinct,{p,q});
                    append_distinct(verified[a*records.size()+b],{p,q});
                }
                rows<<name<<','<<a<<','<<b<<','<<p.x<<','<<p.y<<','<<q.x<<','<<q.y<<','<<d<<'\n';
            }
            stats << name << ',' << a << ',' << b << ',' << all[a].positions.size() << ','
                  << all[b].positions.size() << ',' << pairs.size() << ',' << observable << ',' << pass
                  << ',' << distinct.size() << '\n';
        }
    }
    std::vector<SeriesFitMatch> merged;
    for (std::size_t a = 0; a < records.size(); ++a)
        for (std::size_t b = a+1; b < records.size(); ++b) {
            united << a << ',' << b << ',' << verified[a*records.size()+b].size() << '\n';
            for (const auto &p : proposals[a*records.size()+b])
                merged.push_back({a,b,p,1});
        }
    fresh << "chart,claims,located_frames,source,target,training,working_holdout,working_holdout_inliers,supported\n";
    const auto fit = [&](std::string_view name,std::span<const SeriesFitMatch> candidates) {
        // Fitting receives every mutual proposal. Frozen-rig scores above
        // never filter or weight the inputs to this separate experiment.
        const auto result = review_fisheye_rotations(frames,candidates);
        const auto located = std::ranges::count_if(result.optical_to_reference,[](const auto &p){return p.has_value();});
        for (const auto &p : result.pairs)
            fresh << name << ',' << candidates.size() << ',' << located << ',' << p.first << ',' << p.second << ','
                  << p.training << ',' << p.held_out << ',' << p.global_holdout_inliers << ','
                  << p.global_holdout_supported << '\n';
    };
    fit("fisheye",per_chart[0]);
    fit("stereo",per_chart[1]);
    fit("union",merged);
    std::vector<SeriesFitMatch> existing;
    std::vector<std::vector<PointPair>> extra(records.size()*records.size());
    for (const auto &r : csv(rig/"claims.csv",10)) {
        const auto a = index(r[1]),b = index(r[2]);
        require(a < b && b < records.size(),"Archived descriptor claim has invalid frames");
        const PointPair p{{number(r[3]),number(r[4])},{number(r[5]),number(r[6])}};
        existing.push_back({a,b,p,1});
        extra[a*records.size()+b].push_back(p);
    }
    fit("existing",existing);
    auto augmented = existing;
    for (const auto &c : merged) {
        auto &pair = extra[c.source*records.size()+c.target];
        const auto previous = pair.size();
        append_distinct(pair,c.points);
        if (pair.size() > previous)
            augmented.push_back(c);
    }
    fit("existing_plus_opencv",augmented);
    std::ofstream seeds(out/"native-anchor-seeds.txt");
    seeds << std::setprecision(17) << "PANO_FISHEYE_ANCHOR_SEEDS_V1 " << frames.size()
          << ' ' << merged.size() << '\n';
    for (std::size_t i = 0; i < frames.size(); ++i)
        seeds << frames[i].width << ' ' << frames[i].height << ' ' << work_fingerprints[i] << '\n';
    for (const auto &c : merged)
        seeds << c.source << ' ' << c.target << ' ' << c.points.left.x << ' ' << c.points.left.y
              << ' ' << c.points.right.x << ' ' << c.points.right.y << '\n';
    finish(stats);
    finish(rows);
    finish(united);
    finish(fresh);
    finish(seeds);
    return 0;
} catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
