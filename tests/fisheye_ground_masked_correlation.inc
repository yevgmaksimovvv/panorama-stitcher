constexpr int floor_correlation_radius=2*gap_patch_radius;
constexpr int floor_correlation_search=3*gap_search_radius;
constexpr int floor_correlation_side=2*floor_correlation_search+1;

struct MaskedFloorOffset {
    Point2d shift;
    double coefficient;
    int common_samples;
};

std::optional<MaskedFloorOffset> correlate_masked_floor(
    std::span<const float> source,std::span<const float> target,Point2d centre,
    const NativeImageGeometryConfig &config) {
    // Padfield's masked normalized cross-correlation. Each lag has its own
    // overlap count, means and variances. Padding makes the lags linear.
    constexpr int radius=floor_correlation_radius,search=floor_correlation_search;
    constexpr int source_side=2*radius+1,target_side=source_side+2*search;
    constexpr int minimum_samples=std::tuple_size_v<GapDescriptor>;
    const int fft_side=cv::getOptimalDFTSize(source_side+target_side-1);
    const int cx=cvRound(centre.x),cy=cvRound(centre.y),width=int(gap_chart_width);
    const auto spectrum=[&](std::span<const float> input,int r) {
        std::array<cv::Mat,3> channels;
        for (auto &channel:channels)
            channel=cv::Mat::zeros(fft_side,fft_side,CV_64F);
        for (int y=std::max(0,cy-r);y<=std::min(width-1,cy+r);++y)
            for (int x=std::max(0,cx-r);x<=std::min(width-1,cx+r);++x) {
                const double sample=input[y*width+x];
                if (sample<0)
                    continue;
                const int row=y-(cy-r),column=x-(cx-r);
                channels[0].at<double>(row,column)=1;
                channels[1].at<double>(row,column)=sample;
                channels[2].at<double>(row,column)=sample*sample;
            }
        for (auto &channel:channels)
            cv::dft(channel,channel,cv::DFT_COMPLEX_OUTPUT);
        return channels;
    };
    const auto a=spectrum(source,radius),b=spectrum(target,radius+search);
    const auto correlate=[&](int left,int right) {
        cv::Mat product,result;
        cv::mulSpectrums(b[right],a[left],product,0,true);
        cv::idft(product,result,cv::DFT_SCALE|cv::DFT_REAL_OUTPUT);
        return result(cv::Rect(0,0,floor_correlation_side,floor_correlation_side)).clone();
    };
    const auto count=correlate(0,0),sum_a=correlate(1,0),sum_b=correlate(0,1);
    const auto square_a=correlate(2,0),square_b=correlate(0,2),cross=correlate(1,1);
    double max_count=0;
    cv::minMaxLoc(count,nullptr,&max_count);
    const double overlap=std::max<double>(minimum_samples,std::ceil(.5*std::round(max_count)));
    const auto invalid=-std::numeric_limits<double>::infinity();
    std::array<double,floor_correlation_side*floor_correlation_side> scores;
    scores.fill(invalid);
    const auto index=[](int x,int y) {return y*floor_correlation_side+x;};
    constexpr auto side=floor_correlation_side;
    for (int y=0;y<side;++y)
        for (int x=0;x<side;++x) {
            const double n=std::round(count.at<double>(y,x));
            if (n<overlap)
                continue;
            const auto s=sum_a.at<double>(y,x),t=sum_b.at<double>(y,x);
            const auto u=square_a.at<double>(y,x)-s*s/n,v=square_b.at<double>(y,x)-t*t/n;
            const auto variance_limit=n*config.minimum_stddev*config.minimum_stddev;
            if (u<=variance_limit || v<=variance_limit)
                continue;
            scores[index(x,y)]=std::clamp((cross.at<double>(y,x)-s*t/n)/std::sqrt(u*v),-1.,1.);
        }
    const auto best=std::ranges::max_element(scores);
    const int x=int(best-scores.begin())%side,y=int(best-scores.begin())/side;
    if (*best<=0 || x<1 || y<1 || x+1==side || y+1==side)
        return {};
    double alternate=invalid;
    for (int j=0;j<side;++j)
        for (int i=0;i<side;++i)
            if (std::max(std::abs(x-i),std::abs(y-j))>=3)
                alternate=std::max(alternate,scores[index(i,j)]);
    const auto ratio=config.uniqueness_ratio*config.uniqueness_ratio;
    if (!std::isfinite(alternate) || 1-*best >= ratio*(1-alternate))
        return {};
    const auto at=[&](int u,int v) {return scores[index(x+u,y+v)];};
    const auto dx=.5*(at(1,0)-at(-1,0)),dy=.5*(at(0,1)-at(0,-1));
    const auto xx=at(1,0)+at(-1,0)-2*(*best),yy=at(0,1)+at(0,-1)-2*(*best);
    const auto xy=.25*(at(1,1)-at(1,-1)-at(-1,1)+at(-1,-1));
    const auto det=xx*yy-xy*xy;
    Point2d correction{};
    if (std::isfinite(det) && det>0 && xx<0) {
        const Point2d step{(xy*dy-yy*dx)/det,(xy*dx-xx*dy)/det};
        if (chip_distance(step,{})<=1)
            correction=step;
    }
    return MaskedFloorOffset{{x-search+correction.x,y-search+correction.y},*best,
                             cvRound(count.at<double>(y,x))};
}
