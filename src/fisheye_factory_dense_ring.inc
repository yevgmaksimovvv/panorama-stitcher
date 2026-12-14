namespace dense_ring {
constexpr int sectors=16;
constexpr int patch=21;
constexpr int maximum_shift=40;
constexpr int margin=maximum_shift+patch;
constexpr double tau=2.*std::numbers::pi;

Ray chart_ray(cv::Point2f p,cv::Size size) {
    const auto azimuth=(p.x+.5)*tau/size.width;
    const auto latitude=(p.y+.5-size.height*.5)*tau/size.width;
    return {std::cos(azimuth)*std::cos(latitude),std::sin(azimuth)*std::cos(latitude),std::sin(latitude)};
}

bool covered(const cv::Mat& mask,cv::Point2f pt) {
    if(!std::isfinite(pt.x)||!std::isfinite(pt.y))return false;
    const cv::Point cell{int(std::floor(pt.x)),int(std::floor(pt.y))};
    const cv::Rect valid(cv::Point(),mask.size()-cv::Size(1,1));
    return valid.contains(cell)&&cv::countNonZero(mask(cv::Rect(cell,cv::Size(2,2))))==4;
}

cv::Point2f interpolate(const cv::Mat& field,cv::Point2f pt) {
    const int x=int(std::floor(pt.x)),y=int(std::floor(pt.y));
    const auto dx=pt.x-x,dy=pt.y-y;
    return (1.f-dy)*((1.f-dx)*field.at<cv::Point2f>(y,x)+dx*field.at<cv::Point2f>(y,x+1))
        +dy*((1.f-dx)*field.at<cv::Point2f>(y+1,x)+dx*field.at<cv::Point2f>(y+1,x+1));
}

double correlation(const std::array<cv::Mat,2>& images,cv::Point2f a,cv::Point2f b) {
    std::array<cv::Mat,2> samples;
    cv::getRectSubPix(images[0],{patch,patch},a,samples[0],CV_32F);
    cv::getRectSubPix(images[1],{patch,patch},b,samples[1],CV_32F);
    std::array<cv::Scalar,2> means,spread;
    for(int k:{0,1}) {
        cv::meanStdDev(samples[k],means[k],spread[k]);
        if(spread[k][0]<3.||means[k][0]<=5.||means[k][0]>=250.)return -1.;
        samples[k]-=means[k][0];
    }
    return samples[0].dot(samples[1])/(patch*patch*spread[0][0]*spread[1][0]);
}

bool checked(const std::array<cv::Mat,2>& images,const std::array<cv::Mat,2>& valid,
        cv::Point2f a,cv::Point2f b,cv::Point2f back) {
    if(!covered(valid[0],a)||!covered(valid[1],b)||cv::norm(a-back)>1.||cv::norm(a-b)>=maximum_shift)
        return false;
    return correlation(images,a,b)>=.85;
}


std::vector<FactoryRingMatch> match(const FactoryRingCharts& charts) {
    const auto size=charts.gray[0].size();
    const auto sector_width=size.width/sectors;
    std::vector<FactoryRingMatch> pairs;
    for(int sector=0;sector<sectors;++sector) {
        const cv::Rect strip(sector*sector_width,0,sector_width,size.height);
        const cv::Mat common=charts.mask[0](strip)&charts.mask[1](strip);
        const auto bounds=cv::boundingRect(common);
        if(bounds.width<=2*margin||bounds.height<=patch)continue;

        std::array<cv::Mat,2> images,valid;
        for(int lens:{0,1}) {
            images[lens]=charts.gray[lens](strip)(bounds).clone();
            cv::erode(charts.mask[lens](strip)(bounds),valid[lens],
                       cv::Mat::ones(patch+2,patch+2,CV_8U),{-1,-1},1,cv::BORDER_CONSTANT,cv::Scalar(0));
        }

        cv::Mat mask=valid[0]&valid[1];
        mask.colRange(0,margin).setTo(0);
        mask.colRange(mask.cols-margin,mask.cols).setTo(0);
        std::vector<cv::Point2f> seeds;
        cv::goodFeaturesToTrack(images[0],seeds,4096/sectors,.01,8.,mask);
        if(seeds.empty())continue;

        cv::Mat forward,backward;
        cv::createPanoramaDisCpu(cv::DISOpticalFlow::PRESET_MEDIUM)->calc(images[0],images[1],forward);
        cv::createPanoramaDisCpu(cv::DISOpticalFlow::PRESET_MEDIUM)->calc(images[1],images[0],backward);

        const cv::Point2f origin(strip.tl()+bounds.tl());
        for(const auto a:seeds) {
            const auto b=a+interpolate(forward,a);
            if(!covered(valid[1],b))continue;
            if(checked(images,valid,a,b,b+interpolate(backward,b)))
                pairs.push_back({chart_ray(a+origin,size),chart_ray(b+origin,size),sector});
        }
    }
    return pairs;
}
}
