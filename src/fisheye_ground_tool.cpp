// Extracted from tests/probe_fisheye_feature_charts.cpp and its includes.
// Original implementation by MyWurger (687efbb), chosen rig handling by
// YevgMaksimov (2655b71).
#include "fisheye_commands.hpp"
#include "ground/ground_detail.hpp"
#include "features.hpp"
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>

namespace {
using namespace panorama;
using namespace panorama::fisheye_cli::ground_detail;
using namespace verification::native_io;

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

void verify_ground_line_profiles() {
    using namespace panorama::detail::native_fisheye;
    constexpr std::size_t width=65;
    constexpr double translation=2.25;
    constexpr Point2d centre{32,32},normal{1,0};
    std::vector<float> original(width*width),target(width*width),flat(width*width,.3f);
    const auto ridge=[](double x) {return .42-.23*std::exp(-x*x/3);};
    for (std::size_t p=0;p<original.size();++p) {
        original[p]=float(ridge(double(p%width)-centre.x));
        target[p]=float(.08+.8*ridge(double(p%width)-centre.x-translation));
    }
    const auto config=patch_config();
    const auto strip=ground_line_profile(original,width,centre,normal,config.minimum_stddev);
    require(strip.has_value(),"Synthetic floor joint has no profile");
    const auto shift=ground_line_offset(*strip,target,width,centre,normal,config);
    require(shift && std::abs(*shift-translation)<.15,"Floor line failed subpixel translation");
    require(!ground_line_profile(flat,width,centre,normal,config.minimum_stddev),
            "Flat patch was accepted as a floor line");
    target[32*width+34]=-1;
    require(!ground_line_profile(target,width,{34,32},normal,config.minimum_stddev),
            "The line profile interpolated across unavailable source pixels");
}

void verify_ground_line_warp_model() {
    constexpr Homography known{1.004,-.003,1.8/384,.003,1.004,-.7/384,0,0,1};
    std::vector<GroundLineObservation> measurements;
    for (int y=160;y<=608;y+=64)
        for (int x=160;x<=608;x+=64)
            for (const auto n : {Point2d{1,0},Point2d{0,1}}) {
                const Point2d at{double(x),double(y)};
                const auto before=ground_line_coordinates(at);
                const auto after=project(known,before).value();
                const double offset=384*(n.x*(after.x-before.x)+n.y*(after.y-before.y));
                measurements.push_back({0,at,n,offset,3.,0,(x+y)%3==0});
            }
    const auto config=panorama::detail::native_fisheye::patch_config();
    const auto fit=fit_ground_line_warp(measurements,4,ground_line_half,{},config);
    require(fit.available && fit.rank==4,"Two independent line directions failed to locate a plane");
    for (const auto &m:measurements)
        require(std::abs(ground_line_native_error(m,fit.warp))<1e-9,"Line warp lost a known point");
    for (auto &m:measurements)
        if (m.heldout) m.normal_displacement+=200;
    require(fit_ground_line_warp(measurements,4,ground_line_half,{},config).warp==fit.warp,
            "The line model used a spatial control block as training");
    std::erase_if(measurements,[](const auto &m) {return m.normal.y!=0;});
    require(!fit_ground_line_warp(measurements,4,ground_line_half,{},config).available,
            "A single normal direction cannot establish a two-dimensional warp");
}

void verify_floor_gap_matching() {
    const auto config=panorama::detail::native_fisheye::patch_config();
    const auto w=gap_chart_width;
    std::vector<float> source(w*w),target(w*w,-1),stripe(w*w);
    for (std::size_t y=0;y<w;++y)
        for (std::size_t x=0;x<w;++x) {
            const auto code=(x*71+y*131+x*y*29)%509;
            source[y*w+x]=.1f+.65f*float(code)/509;
            stripe[y*w+x]=.1f+.65f*float((y*131)%509)/509;
        }
    for (std::size_t y=2;y<w;++y)
        for (std::size_t x=0;x+3<w;++x)
            target[(y-2)*w+x+3]=.1f+.8f*source[y*w+x];
    const Point2d centre{int(w/2),int(w/2)};
    const auto a=gap_descriptor(source,centre,config.minimum_stddev);
    require(a.has_value(),"Floor fixture has no source descriptor");
    const auto found=search_gap_chart(*a,target,centre,config);
    require(found && found->x==centre.x+3 && found->y==centre.y-2,
            "Floor matching lost a reference translation under a gain and offset");
    const auto b=gap_descriptor(stripe,centre,config.minimum_stddev);
    require(b && !search_gap_chart(*b,stripe,centre,config),
            "Parallel stripes cannot provide an independent second direction");
    target[std::size_t(found->y)*w+std::size_t(found->x)]=-1;
    require(!gap_descriptor(target,*found,config.minimum_stddev),
            "A template accepted an unobserved original sample");
    require(smooth_ground_chart(target)[std::size_t(found->y)*w+std::size_t(found->x)]<0,
            "Coarse smoothing extended a chart across an unobserved original tap");

    GapScores bowl;
    for (std::size_t i=0;i<bowl.size();++i) {
        const auto v=gap_displacement(i);
        const auto x=v.x-2.2,y=v.y+.7;
        bowl[i]=x*x+y*y+.25*x*y;
    }
    const auto polished=refine_gap_minimum(bowl,{2,-1});
    require(std::hypot(polished.x-2.2,polished.y+.7)<1e-12,
            "The two-dimensional score minimum lost a known subpixel translation");
    std::array<GapScores,3> ambiguous;
    constexpr auto cell=[](int x,int y) {
        return (y+gap_search_radius)*gap_search_side+x+gap_search_radius;
    };
    std::array<const GapScores *,3> votes;
    for (int i=0;i<3;++i) {
        ambiguous[i].fill(4);
        ambiguous[i][cell(3,-2)]=.01;
        ambiguous[i][cell(-5,i*3)]=.01;
        votes[i]=&ambiguous[i];
        require(!best_gap_displacement(ambiguous[i],config),"One ambiguous chip supplied a floor translation");
    }
    std::string_view status;
    const auto joint=agree_gap_windows(votes,config,&status);
    require(joint && joint->x==3 && joint->y==-2,"Disjoint chips did not resolve an ambiguous floor translation");
    votes.fill(&ambiguous[0]);
    require(!agree_gap_windows(votes,config,&status),"Coherent periodic aliases were accepted at the floor gap");

    constexpr int dx=19,dy=-14;
    auto masked_source=source;
    std::fill(target.begin(),target.end(),-1.f);
    for (std::size_t y=-dy;y<w;++y)
        for (std::size_t x=0;x+dx<w;++x) {
            if ((x+2*y)%11<=1)
                masked_source[y*w+x]=-1;
            if ((3*x+y)%13>2)
                target[(y+dy)*w+x+dx]=.08f+.72f*source[y*w+x];
        }
    const auto masked=correlate_masked_floor(masked_source,target,centre,config);
    require(masked && std::hypot(masked->shift.x-dx,masked->shift.y-dy)<.1 &&
                masked->common_samples<(2*floor_correlation_radius+1)*(2*floor_correlation_radius+1),
            "Masked floor correlation missed the larger translation with missing observations");
    require(!correlate_masked_floor(stripe,stripe,centre,config),
            "Masked floor correlation accepted indistinguishable parallel stripes");
}

int compare_charts(const fs::path &run,const fs::path &images,const fs::path &out) {
    prepare_output(out);
    const auto rig=fs::exists(run/"refit/poses.csv") ? run/"refit" : run;
    const auto [records,geometry]=read_ground_rig(rig,true);
    const auto &pose=geometry.poses;
    const auto lens=geometry.lens;
    const auto focal=geometry.focal,bend=geometry.radial_bend,outer=geometry.outer_radial_bend;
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
}
} // namespace

int panorama::fisheye_cli::ground_tool(int argc,char **argv) try {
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
    if (argc==4)
        return compare_charts(argv[1],argv[2],argv[3]);
    const bool gap_audit = argc >= 8 && mode == "--ground-gap-controls";
    const bool patch = argc >= 8 && (mode == "--ground-patch" || gap_audit);
    const bool compare_references = mode == "--ground-references";
    const bool line_audit = mode == "--ground-lines";
    const bool manual = patch || (argc >= 7 &&
        (mode == "--ground" || mode == "--ground-native" || compare_references || line_audit));
    if (manual) {
        const fs::path run(argv[2]),out(argv[3]);
        ground_detail::prepare_output(out);
        const auto rig=ground_detail::read_ground_rig(selected_rig(run));
        const std::vector<fs::path> originals(argv+(patch ? 6 : 5),argv+argc);
        const auto base_seams=patch ? std::optional(fs::path(argv[5])) : std::nullopt;
        ground_detail::review_ground_charts(run,out,index(argv[4]),rig.records,rig.geometry,originals,
                                            mode!="--ground",base_seams,compare_references,line_audit,gap_audit);
        return 0;
    }
    return ground(argc,argv);
} catch (const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
