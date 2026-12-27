
constexpr int contour_chart_side=720;
constexpr double contour_chart_fov=112.*std::numbers::pi/180.;
constexpr double contour_chart_centre=(contour_chart_side-1)*.5;
const double contour_chart_step=2*std::tan(contour_chart_fov/2)/contour_chart_side;

struct FloorContourChart {
    cv::Mat srgb,acquired,edge_distance;
};

cv::Mat bounded_floor_gap(const cv::Mat &acquired) {
    cv::Mat labels,stats,centres;
    const auto components=cv::connectedComponentsWithStats(acquired==0,labels,stats,centres,4);
    int chosen=0;
    for (int i=1;i<components;++i) {
        const auto &box=stats.ptr<int>(i);
        if (box[cv::CC_STAT_LEFT]>0 && box[cv::CC_STAT_TOP]>0 &&
            box[cv::CC_STAT_LEFT]+box[cv::CC_STAT_WIDTH]<acquired.cols &&
            box[cv::CC_STAT_TOP]+box[cv::CC_STAT_HEIGHT]<acquired.rows &&
            box[cv::CC_STAT_AREA]>stats.at<int>(chosen,cv::CC_STAT_AREA)*(chosen!=0))
            chosen=i;
    }
    return chosen ? cv::Mat(labels==chosen) : cv::Mat{};
}

FloorContourChart make_floor_contour_chart(std::span<const std::uint8_t> rgba,std::size_t w,std::size_t h) {
    constexpr int side=contour_chart_side;
    const auto chart=render_spherical_view(w,h,rgba,{side,side,0.,-std::numbers::pi/2,contour_chart_fov});
    cv::Mat rgb(side,side,CV_8UC3,const_cast<std::uint8_t *>(chart.rgb.pixels.data()));
    cv::Mat acquired(side,side,CV_8UC1);
    for(int y=0;y<side;++y)
        for(int x=0;x<side;++x)
            acquired.at<std::uint8_t>(y,x)=255*(chart.coverage[std::size_t(y)*side+x]>=1.-1e-12);
    cv::Mat distance;
    cv::distanceTransform(acquired,distance,cv::DIST_L2,cv::DIST_MASK_PRECISE);
    return {rgb.clone(),std::move(acquired),std::move(distance)};
}

struct ContourOwnership {
    cv::Mat selected;
    std::size_t splits_before=0,splits_after=0;
};

ContourOwnership keep_observed_contours(
        const std::array<const FloorContourChart*,2> images,const std::array<cv::Mat,2> &masks,
        const cv::Mat &old_labels,std::uint8_t first,std::uint8_t second) {
    constexpr int side=contour_chart_side;
    cv::Mat band(side,side,CV_8UC1,cv::Scalar(0));
    const auto detector=cv::createLineSegmentDetector(cv::LSD_REFINE_STD);
    for (int s=0;s<2;++s) {
        cv::Mat gray,support;
        cv::cvtColor(images[s]->srgb,gray,cv::COLOR_RGB2GRAY);
        cv::erode(masks[s],support,cv::getStructuringElement(cv::MORPH_RECT,{5,5}));
        std::vector<cv::Vec4f> segments;
        detector->detect(gray,segments);
        for (const auto &line:segments) {
            const cv::Point u{int(std::lround(line[0])),int(std::lround(line[1]))};
            const cv::Point v{int(std::lround(line[2])),int(std::lround(line[3]))};
            if (cv::norm(u-v)<16.)
                continue;
            cv::LineIterator ray(support,u,v,8);
            bool measured=true;
            for(int j=0;j<ray.count;++j,++ray)
                measured &= (*ray)[0]!=0;
            if (measured)
                cv::line(band,u,v,cv::Scalar(255),3);
        }
    }
    cv::Mat labels;
    const int count=cv::connectedComponents(band,labels,8,CV_32S);
    std::vector<std::uint8_t> common(count,3),before(count),after(count);
    cv::Mat nodes(side,side,CV_32SC1,cv::Scalar(-1));
    std::vector<cv::Point> region;
    const auto allowed=[&](cv::Point p) {
        return (masks[0].at<std::uint8_t>(p)?1:0)|(masks[1].at<std::uint8_t>(p)?2:0);
    };
    for (int y=0;y<side;++y)
        for (int x=0;x<side;++x) {
            const cv::Point p(x,y);
            const auto access=allowed(p),label=labels.at<int>(p);
            if (label && access) {
                common[label]&=access;
                const auto original=old_labels.at<std::uint8_t>(p);
                before[label]|=original==first ? 1 : original==second ? 2:0;
                if (access!=3)
                    after[label]|=access;
            }
            if (access==3) {
                nodes.at<int>(p)=int(region.size());
                region.push_back(p);
            }
        }
    if (region.empty() || region.size()>300000 ||
        std::ranges::none_of(before,[](auto b){return b==3;}))
        return {};
    const auto penalty=[&](cv::Point p) {
        const auto a=images[0]->srgb.at<cv::Vec3b>(p),b=images[1]->srgb.at<cv::Vec3b>(p);
        double result=0.;
        for (int c=0;c<3;++c) {
            const auto gap=double(a[c])-b[c];
            result+=gap*gap;
        }
        return result;
    };
    std::vector<std::uint32_t> groups;
    std::vector<std::uint8_t> access;
    std::vector<double> a(region.size()),b(region.size());
    std::vector<SeamEdge> edges;
    edges.reserve(2*region.size());
    for (std::size_t i=0;i<region.size();++i) {
        const auto p=region[i];
        const auto label=labels.at<int>(p);
        groups.push_back(label && common[label] ? std::uint32_t(label) : 0);
        access.push_back(label && common[label] ? common[label] : 3);
        for (const auto delta:{cv::Point(0,1),cv::Point(1,0),cv::Point(0,-1),cv::Point(-1,0)}) {
            const auto q=p+delta;
            if (!cv::Rect(0,0,side,side).contains(q))
                continue;
            const auto other=nodes.at<int>(q),known=allowed(q);
            const auto cost=1.+penalty(p)+penalty(q)+1000.*(known!=3);
            if (other>=0 && std::size_t(other)>i)
                edges.push_back({i,std::size_t(other),cost});
            if (other<0 && known==1)
                b[i]+=cost;
            if (other<0 && known==2)
                a[i]+=cost;
        }
    }
    const auto chosen=grouped_binary_cut(a,b,edges,groups,access);
    if (!chosen.constraints_satisfied)
        return {};
    cv::Mat output=masks[1].clone();
    for (std::size_t i=0;i<region.size();++i) {
        const auto p=region[i];
        const auto label=labels.at<int>(p);
        output.at<std::uint8_t>(p)=chosen.labels[i]==2 ? 255:0;
        if (label)
            after[label]|=chosen.labels[i];
    }
    return {std::move(output),std::size_t(std::ranges::count(before,std::uint8_t{3})),
            std::size_t(std::ranges::count(after,std::uint8_t{3}))};
}

void render_floor_contour_base(const fs::path &output,const fs::path &original,
        const SeamProjectionEvidence &seam,const SeamSamples &samples,std::size_t w,std::size_t h,
        panorama::fisheye_cli::FloorContourSources *exported) try {
    constexpr int side=contour_chart_side;
    constexpr double rgb_limit=NativeBlendConfig{}.maximum_colour_difference;
    const auto area=w*h;
    const auto source_chart=make_floor_contour_chart(std::span(seam.rgba.get(),4*area),w,h);
    const auto hole=bounded_floor_gap(source_chart.acquired);
    if (hole.empty())
        return;
    cv::Mat distance;
    cv::distanceTransform(255-hole,distance,cv::DIST_L2,cv::DIST_MASK_PRECISE);
    const auto bounds=cv::boundingRect(hole);
    const auto collar=std::max(bounds.width,bounds.height);
    cv::Mat labels(side,side,CV_8UC1);
    for (int y=0;y<side;++y)
        for (int x=0;x<side;++x) {
            const auto p=equirectangular_coordinate({(x-contour_chart_centre)*contour_chart_step,1.,
                -(y-contour_chart_centre)*contour_chart_step},w,h);
            const auto col=std::size_t((std::lround(p.x)+long(w))%long(w));
            const auto row=std::size_t(std::clamp(std::lround(p.y),0L,long(h)-1));
            labels.at<std::uint8_t>(y,x)=seam.sources.pixels[3*(row*w+col)+1];
        }
    std::map<std::pair<std::uint8_t,std::uint8_t>,std::size_t> pairs;
    for(int y=0;y<side-1;++y)
        for(int x=0;x<side-1;++x) {
            const cv::Point p(x,y);
            if(distance.at<float>(p)>=collar)
                continue;
            const auto first=labels.at<std::uint8_t>(p);
            for (const auto q:{p+cv::Point(1,0),p+cv::Point(0,1)}) {
                const auto second=labels.at<std::uint8_t>(q);
                if (first && second && first!=second)
                    ++pairs[std::minmax(first,second)];
            }
        }
    std::map<std::uint8_t,FloorContourChart> charts;
    const auto colour=[&](std::uint8_t label,std::size_t p) {
        auto rgb=samples[(label-1)*area+p].linear;
        for(std::size_t c=0;c<3;++c)
            rgb[c]*=(*seam.gains[label-1])[c];
        return encode(rgb);
    };
    const auto chart_for=[&](std::uint8_t label)->const FloorContourChart& {
        const auto found=charts.find(label);
        if(found!=charts.end())
            return found->second;
        std::vector<std::uint8_t> rgba(4*area);
        for(std::size_t p=0;p<area;++p)
            if(samples[(label-1)*area+p].validity==1) {
                const auto rgb=colour(label,p);
                std::copy(rgb.begin(),rgb.end(),rgba.data()+4*p);
                rgba[4*p+3]=255;
            }
        return charts.emplace(label,make_floor_contour_chart(rgba,w,h)).first->second;
    };
    std::optional<std::pair<std::uint8_t,std::uint8_t>> best_pair;
    ContourOwnership best;
    std::array<cv::Mat,2> best_masks;
    const auto chroma_error=[](const cv::Vec3b &a,const cv::Vec3b &b) {
        std::array<double,3> delta{};
        for(int c=0;c<3;++c)
            delta[c]=srgb_to_linear(a[c]/255.)-srgb_to_linear(b[c]/255.);
        const auto [lo,hi]=std::minmax_element(delta.begin(),delta.end());
        return *hi-*lo;
    };
    for (const auto &[pair,edge_count]:pairs) {
        const auto [first,second]=pair;
        if (edge_count<16 || first>seam.gains.size() || second>seam.gains.size() ||
            !seam.gains[first-1] || !seam.gains[second-1])
            continue;
        const std::array views{&chart_for(first),&chart_for(second)};
        std::array masks{cv::Mat(side,side,CV_8UC1,cv::Scalar(0)),cv::Mat(side,side,CV_8UC1,cv::Scalar(0))};
        for (int y=0;y<side;++y)
            for(int x=0;x<side;++x) {
                const cv::Point p(x,y);
                const auto label=labels.at<std::uint8_t>(p);
                if (label!=first && label!=second)
                    continue;
                const int owner=label==first?0:1,alternate=1-owner;
                masks[owner].at<std::uint8_t>(p)=255;
                if (distance.at<float>(p)>=collar || !views[alternate]->acquired.at<std::uint8_t>(p))
                    continue;
                if (views[owner]->acquired.at<std::uint8_t>(p) &&
                    views[alternate]->edge_distance.at<float>(p)<views[owner]->edge_distance.at<float>(p) &&
                    chroma_error(views[alternate]->srgb.at<cv::Vec3b>(p),
                                 views[owner]->srgb.at<cv::Vec3b>(p))>rgb_limit)
                    continue;
                masks[alternate].at<std::uint8_t>(p)=255;
            }
        auto candidate=keep_observed_contours(views,masks,labels,first,second);
        if (candidate.selected.empty() || candidate.splits_before<=candidate.splits_after)
            continue;
        if (!best_pair || candidate.splits_before-candidate.splits_after>best.splits_before-best.splits_after) {
            best=std::move(candidate);
            best_pair=pair;
            best_masks=std::move(masks);
        }
    }
    if (!best_pair)
        return;
    int width=0,height=0,channels=0;
    const std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> base(
        stbi_load(original.string().c_str(),&width,&height,&channels,4),stbi_image_free);
    if(!base || channels!=4 || width!=int(w) || height!=int(h))
        return;
    RgbImage rgb{w,h,std::vector<std::uint8_t>(3*area)};
    std::vector<double> alpha(area);
    std::size_t changes=0;
    if (exported) {
        exported->original_owner.assign(area,0);
        exported->selected_owner.assign(area,0);
    }
    for (std::size_t p=0;p<area;++p) {
        const auto before=base.get()+4*p;
        std::copy_n(before,3,rgb.pixels.data()+3*p);
        alpha[p]=before[3]/255.;
        const auto owner=seam.sources.pixels[3*p+1];
        if (before[3]!=255 || (owner!=best_pair->first && owner!=best_pair->second))
            continue;
        if (exported) {
            const auto relative=owner==best_pair->first ? 1:2;
            exported->original_owner[p]=std::uint8_t(relative);
            exported->selected_owner[p]=std::uint8_t(relative);
        }
        const auto ray=equirectangular_direction({double(p%w),double(p/w)},w,h);
        if (ray.y<=0.)
            continue;
        const auto x=int(std::lround(ray.x/(ray.y*contour_chart_step)+contour_chart_centre)),
                   y=int(std::lround(-ray.z/(ray.y*contour_chart_step)+contour_chart_centre));
        const cv::Point loc(x,y);
        if (!cv::Rect(0,0,side,side).contains(loc) || distance.at<float>(loc)>=collar)
            continue;
        const auto desired=best.selected.at<std::uint8_t>(loc) ? 1:0;
        const auto label=desired ? best_pair->second : best_pair->first;
        if (owner==label || !best_masks[desired].at<std::uint8_t>(loc) ||
            samples[(label-1)*area+p].validity!=1)
            continue;
        const auto proposed=colour(label,p);
        std::copy(proposed.begin(),proposed.end(),rgb.pixels.data()+3*p);
        if (exported) exported->selected_owner[p]=std::uint8_t(desired+1);
        ++changes;
    }
    if (!changes)
        return;
    if (exported) {
        const std::array pair{best_pair->first,best_pair->second};
        for (std::size_t s=0;s<pair.size();++s) {
            const auto label=pair[s];
            auto &layer=exported->rgba[s];
            layer.assign(4*area,0);
            for (std::size_t p=0;p<area;++p)
                if (samples[(label-1)*area+p].validity==1) {
                    const auto rgb=colour(label,p);
                    std::copy(rgb.begin(),rgb.end(),layer.data()+4*p);
                    layer[4*p+3]=255;
                }
        }
    }
    write_fractional_coverage_png(output/"floor-contour-base.png",rgb,alpha);
    std::ofstream report(output/"floor-contour.json");
    report<<"{\"source_indices\":["<<unsigned(best_pair->first)-1<<','<<unsigned(best_pair->second)-1
          <<"],\"split_contours_before\":"<<best.splits_before<<",\"split_contours_after\":"<<best.splits_after
          <<",\"changed_owner_pixels\":"<<changes<<",\"coverage_unchanged\":true}\n";
    finish(report);
} catch (const cv::Exception &) {
    // The previously verified display and floor route remain usable.
}
