struct ConnectedChartMatcher {
    static constexpr int radius=window/2;
    static constexpr int range=16; // Eight angular pixels at 2048 px on the 4096 px chart.
    std::array<cv::Mat,2> gray,valid;

    explicit ConnectedChartMatcher(const FactoryRingCharts& charts) {
        for(int lens=0;lens<2;++lens){
            cv::copyMakeBorder(charts.gray[lens],gray[lens],0,0,pad,pad,cv::BORDER_WRAP);
            cv::Mat mask;
            cv::copyMakeBorder(charts.mask[lens],mask,0,0,pad,pad,cv::BORDER_WRAP);
            cv::erode(mask,valid[lens],cv::Mat::ones(window+2,window+2,CV_8U),{-1,-1},1,cv::BORDER_CONSTANT,cv::Scalar(0));
        }
    }

    std::optional<cv::Point2f> locate(int source,cv::Point center) const {
        const auto target=1-source;
        const cv::Rect extent(0,0,gray[source].cols,gray[source].rows);
        const cv::Rect marker(center.x-radius,center.y-radius,window,window);
        const cv::Rect region(center.x-radius-range,center.y-radius-range,window+2*range,window+2*range);
        if(!extent.contains(center)||(region&extent)!=region||!valid[source].at<uchar>(center))return {};
        const auto reference=gray[source](marker);
        cv::Scalar mean,sigma;
        cv::meanStdDev(reference,mean,sigma);
        if(sigma[0]<3.||mean[0]<5.||mean[0]>250.)return {};
        cv::Mat scores;
        cv::matchTemplate(gray[target](region),reference,scores,cv::TM_CCOEFF_NORMED);
        for(int y=0;y<scores.rows;++y)for(int x=0;x<scores.cols;++x){
            const auto mapped=center+cv::Point(x-range,y-range);
            if(!valid[target].at<uchar>(mapped))scores.at<float>(y,x)=-1;
        }
        double maximum;
        cv::Point best;
        cv::minMaxLoc(scores,nullptr,&maximum,nullptr,&best);
        if(maximum<.85||best.x==0||best.y==0||best.x==2*range||best.y==2*range)return {};
        double runner=-1.;
        for(int y=0;y<scores.rows;++y)for(int x=0;x<scores.cols;++x)
            if(std::max(std::abs(x-best.x),std::abs(y-best.y))>2)runner=std::max(runner,double(scores.at<float>(y,x)));
        if(maximum-runner<.03)return {};
        const auto offset=[&](cv::Point axis){
            const auto a=double(scores.at<float>(best-axis)),b=double(scores.at<float>(best+axis));
            const auto denominator=2.*(a+b-2.*maximum);
            return denominator<0.?std::clamp((a-b)/denominator,-.5,.5):0.;
        };
        return cv::Point2f(center+best-cv::Point(range,range))+cv::Point2f(float(offset({1,0})),float(offset({0,1})));
    }
};

std::vector<PhysicalPair> independent_connected_template_points(const FactoryCapture& capture,Ray baseline,
        std::span<const Ray> axes,double radius,Json& evidence) {
    const auto charts=project_factory_overlap(capture);
    const auto width=charts.gray[0].cols,height=charts.gray[0].rows;
    const auto scale=tau/width;
    const auto chart_ray=[&](cv::Point2f pixel){
        const auto azimuth=(pixel.x+.5)*scale,latitude=(pixel.y+.5-height*.5)*scale;
        return Ray(std::cos(azimuth)*std::cos(latitude),std::sin(azimuth)*std::cos(latitude),std::sin(latitude));
    };
    const ConnectedChartMatcher search(charts);
    const auto visibility=std::cos(2.*radius);
    std::vector<FlowMatch> matches;
    constexpr int stride=window/2;
    for(int y=0;y<height;y+=stride)for(int x=0;x<width;x+=stride){
        const cv::Point a(x+pad,y);
        if(!search.valid[0].at<uchar>(a)||!search.valid[1].at<uchar>(a))continue;
        const auto ray=chart_ray(cv::Point2f(x,y));
        if(std::ranges::none_of(axes,[&](Ray axis){return ray.dot(axis)>=visibility;}))continue;
        const auto b=search.locate(0,a);
        if(!b)continue;
        const auto returned=search.locate(1,{cvRound(b->x),cvRound(b->y)});
        if(!returned||cv::norm(cv::Point2f(a)-*returned)>1.)continue;
        if(raw_correlation(search.gray[0],search.gray[1],a,*b)<.85)continue;
        matches.push_back({ray,chart_ray(*b-cv::Point2f(pad,0))});
    }
    auto points=triangulate(matches,baseline,axes,2.*radius);
    std::ranges::stable_sort(points,{},&PhysicalPair::angular_offset);
    evidence["reciprocal_matches"]=matches.size();
    evidence["physical_windows"]=points.size();
    if(points.empty())return {};
    const auto overlaps=[&](Ray a,Ray b){
        const auto azimuth=std::remainder(std::atan2(a[1],a[0])-std::atan2(b[1],b[0]),tau);
        const auto latitude=std::asin(std::clamp(a[2],-1.,1.))-std::asin(std::clamp(b[2],-1.,1.));
        return std::abs(azimuth)<window*scale&&std::abs(latitude)<window*scale;
    };
    std::vector<std::size_t> connected{0};
    std::vector<bool> visited(points.size(),false);
    visited.front()=true;
    for(std::size_t head=0;head<connected.size();++head){
        const auto& seed=points[connected[head]].match;
        for(std::size_t i=0;i<points.size();++i){
            if(visited[i])continue;
            const auto& next=points[i].match;
            if(!overlaps(seed.first,next.first)||!overlaps(seed.second,next.second))continue;
            visited[i]=true;
            connected.push_back(i);
        }
    }
    evidence["connected_windows"]=connected.size();
    const auto minimum=std::cos(window*std::numbers::sqrt2*scale);
    std::vector<PhysicalPair> independent;
    for(std::size_t i=0;i<points.size();++i){
        if(!visited[i])continue;
        const auto& point=points[i];
        if(std::ranges::none_of(independent,[&](const auto& kept){
            return kept.match.first.dot(point.match.first)>=minimum||kept.match.second.dot(point.match.second)>=minimum;
        }))independent.push_back(point);
    }
    return independent;
}
