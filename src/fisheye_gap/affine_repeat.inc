// Refine a supported planar analogy, not a camera or a physical donor.
// The second view is sampled from actually recorded pixels only. Sampling
// through a pole changes longitude by pi rather than wrapping onto the
// opposite pole. Interpolation support is checked again for every fill ray.
struct EvidencePlane {
    cv::Mat gray,valid,region;
};
EvidencePlane sampleRepeatPlane(const cv::Mat& strict,const cv::Mat& observed,
        const cv::Mat& region,const Transform& tr,bool mirrored) {
    cv::Mat map(atlasSize,atlasSize,CV_32FC2),valid(atlasSize,atlasSize,CV_8U),target(valid.size(),CV_8U);
    for(int y=0;y<atlasSize;++y)for(int x=0;x<atlasSize;++x){
        cv::Point2d uv(x,y);
        if(mirrored)uv=tr.shift.apply(uv);
        const auto ray=lift(uv,tr.frame,atlasFocal,atlasSize);
        const double xx=(.5+std::atan2(ray[0],ray[2])/(2*pi))*strict.cols-.5;
        const double yy=(.5+std::asin(std::clamp(ray[1],-1.,1.))/pi)*strict.rows-.5;
        map.at<cv::Vec2f>(y,x)={float(xx),float(yy+1)};
        const auto a=int(std::floor(xx)),b=int(std::floor(yy));
        bool seen=true;
        for(int j=0;j<2;++j)for(int i=0;i<2;++i)
            seen&=observed.at<uchar>(neighbour({a+i,b+j},strict.size()))!=0;
        valid.at<uchar>(y,x)=seen?255:0;
        target.at<uchar>(y,x)=region.at<uchar>(spherePixel(ray,strict.size()));
    }
    cv::Mat extended(strict.rows+2,strict.cols,strict.type()),image,gray;
    strict.copyTo(extended.rowRange(1,strict.rows+1));
    for(int y:{-1,strict.rows})for(int x=0;x<strict.cols;++x)
        extended.at<cv::Vec4b>(y+1,x)=strict.at<cv::Vec4b>(neighbour({x,y},strict.size()));
    cv::remap(extended,image,map,cv::noArray(),cv::INTER_LINEAR,cv::BORDER_WRAP);
    cv::cvtColor(image,gray,cv::COLOR_BGRA2GRAY);
    gray.setTo(0,~valid);
    return {gray,valid,target};
}

// Compare both alignments on exactly the same samples. The confidence
// diagnostic is deliberately independent of the hidden original.
Json repeatAgreement(const cv::Mat& image,const cv::Mat& other,const cv::Mat& mask,
                     const cv::Mat& map) {
    cv::Mat left,right,warped,permitted;
    cv::GaussianBlur(image,left,{5,5},0.);
    cv::GaussianBlur(other,right,{5,5},0.);
    constexpr int flags=cv::INTER_LINEAR|cv::WARP_INVERSE_MAP;
    cv::warpAffine(right,warped,map,mask.size(),flags);
    cv::warpAffine(mask,permitted,map,mask.size(),flags);
    const cv::Mat common=mask&(permitted==255);
    const int count=cv::countNonZero(common);
    if(!count)return {{"samples",0},{"improved",false}};
    const auto corr=[&](const cv::Mat& a,const cv::Mat& b){
        cv::Scalar am,as,bm,bs;
        cv::meanStdDev(a,am,as,common);cv::meanStdDev(b,bm,bs,common);
        if(!(as[0]>0 && bs[0]>0))return 0.;
        cv::Mat u,v;a.convertTo(u,CV_32F,1.,-am[0]);b.convertTo(v,CV_32F,1.,-bm[0]);
        return cv::mean(u.mul(v),common)[0]/(as[0]*bs[0]);
    };
    const auto grad=[](const cv::Mat& v){
        cv::Mat x,y,m;cv::Sobel(v,x,CV_32F,1,0);cv::Sobel(v,y,CV_32F,0,1);
        cv::magnitude(x,y,m);return m;
    };
    const double prior=corr(left,right),proposed=corr(left,warped);
    const auto edges=grad(left);
    const double beforeEdges=corr(edges,grad(right)),afterEdges=corr(edges,grad(warped));
    const auto before=cv::norm(left,right,cv::NORM_L1,common)/count;
    const auto after=cv::norm(left,warped,cv::NORM_L1,common)/count;
    return {{"samples",count},{"correlation",{prior,proposed}},{"gradient_correlation",{beforeEdges,afterEdges}},
            {"mean_absolute_luma",{before,after}},{"improved",proposed>prior && after<before},
            {"gradients_preserved",afterEdges>=beforeEdges}};
}

using Tap=cv::Vec<std::uint16_t,4>;
Json alignRepeat(const cv::Mat& strict,const cv::Mat& observed,cv::Mat& region,const SphereHole& hole,
                 const Transform& tr,RepeatPreview& out){
    Json report={{"rays",hole.pixels.size()},{"is_observation",false},{"recommended",false}};
    const auto stop=[&](const char* reason){report["status"]=reason;return report;};
    if(strict.cols>=65535)return stop("source_map_not_representable");
    for(auto p:hole.pixels)region.at<uchar>(p)=255;
    const auto a=sampleRepeatPlane(strict,observed,region,tr,false);
    const auto b=sampleRepeatPlane(strict,observed,region,tr,true);
    for(auto p:hole.pixels)region.at<uchar>(p)=0;
    const cv::Mat paired=a.valid&b.valid;
    const auto kernel=cv::Mat::ones(13,13,CV_8U);
    const auto fit=[&](const cv::Mat& x,const cv::Mat& y,const cv::Mat& allowed){
        cv::Mat warp=cv::Mat::eye(2,3,CV_32F);
        const auto rho=panorama::vendor::opencv_ecc::align_affine(x,y,warp,
            {cv::TermCriteria::COUNT|cv::TermCriteria::EPS,100,1.e-6},allowed);
        if(!std::isfinite(rho)||!cv::checkRange(warp)||!(cv::determinant(warp.colRange(0,2))>0.))
            return cv::Mat{};
        return warp;
    };
    cv::Mat active;cv::erode(paired,active,kernel);
    if(!cv::countNonZero(active))return stop("insufficient_paired_context");
    auto warp=fit(a.gray,b.gray,active);
    if(warp.empty())return stop("invalid_affine");
    report["atlas_size"]=atlasSize;
    report["atlas_focal"]=atlasFocal;
    report["atlas_correction"]=std::vector<float>(warp.ptr<float>(),warp.ptr<float>()+6);
    report["overlap"]=repeatAgreement(a.gray,b.gray,active,warp);
    if(!report.at("overlap").at("improved").get<bool>())return stop("no_measured_improvement");

    // A second independent solve hides both copies of the collar. An
    // unstable transform may be kept for comparison only. Never promote it.
    cv::Mat distance,train,hold;
    cv::distanceTransform(~(a.region|b.region),distance,cv::DIST_L2,cv::DIST_MASK_PRECISE);
    const auto strip=atlasFocal*std::tan(repeatBlendDegrees*pi/180.);
    cv::erode(paired&(distance>strip),train,kernel);
    cv::erode(paired&(distance<=strip),hold,cv::Mat::ones(7,7,CV_8U));
    if(cv::countNonZero(hold) && cv::countNonZero(train))try{
        auto x=a.gray.clone(),y=b.gray.clone();
        x.setTo(0,hold);y.setTo(0,hold);
        const auto check=fit(x,y,train);
        if(!check.empty())report["collar"]=repeatAgreement(a.gray,b.gray,hold,check);
    }catch(const cv::Exception&){report["collar"]={{"improved",false},{"status","not_converged"}};}
    const auto collar=report.value("collar",Json::object());
    const bool stable=collar.value("improved",false) && collar.value("gradients_preserved",false);

    struct Transfer {Tap taps;cv::Vec4b colour;};
    std::vector<Transfer> samples;
    samples.reserve(hole.pixels.size());
    const cv::Matx23d adjustment(warp);
    double maximum=0.;
    for(auto p:hole.pixels){
        const auto ray=tr.frame*sphereRay(p,strict.size());
        if(!(ray[2]>.12))return stop("outside_front_plane");
        const auto center=.5*(atlasSize-1);
        cv::Point2d loc{center+atlasFocal*ray[0]/ray[2],center+atlasFocal*ray[1]/ray[2]};
        const auto update=adjustment*Ray(loc.x,loc.y,1.);
        const cv::Point2d adjusted{update[0],update[1]};
        maximum=std::max(maximum,cv::norm(adjusted-loc));
        // A refinement cannot jump beyond half the independent cell
        // width used by inspectContext to discriminate different repeats.
        if(maximum>atlasSize/32.)return stop("leaves_supported_repeat_cell");
        const auto mapped=lift(tr.shift.apply(adjusted),tr.frame,atlasFocal,atlasSize);
        const auto x=(.5+std::atan2(mapped[0],mapped[2])/(2*pi))*strict.cols-.5;
        const auto y=(.5+std::asin(std::clamp(mapped[1],-1.,1.))/pi)*strict.rows-.5;
        const auto i=int(std::floor(x)),j=int(std::floor(y));
        const auto u=cv::saturate_cast<std::uint16_t>((x-i)*65535.);
        const auto v=cv::saturate_cast<std::uint16_t>((y-j)*65535.);
        cv::Vec4d sum{};
        for(int dy=0;dy<2;++dy)for(int dx=0;dx<2;++dx){
            const auto q=neighbour({i+dx,j+dy},strict.size());
            if(!observed.at<uchar>(q)||strict.at<cv::Vec4b>(q)[3]!=255)
                return stop("no_bilinear_source");
            sum+=cv::Vec4d(strict.at<cv::Vec4b>(q))*
                ((dx?u:65535.-u)*(dy?v:65535.-v)/(65535.*65535.));
        }
        // OpenCV stores BGRA; on disk RGBA is x0+1, y0+1, u, v.
        samples.push_back({{u,std::uint16_t(j+1),std::uint16_t(i+1),v},cv::Vec4b(sum)});
    }
    if(out.aligned.empty()){
        out.aligned=strict.clone();
        out.alignedMask=cv::Mat::zeros(strict.size(),CV_8U);
        out.taps=cv::Mat::zeros(strict.size(),CV_16UC4);
    }
    for(std::size_t n=0;n<samples.size();++n){
        const auto p=hole.pixels[n];
        out.aligned.at<cv::Vec4b>(p)=samples[n].colour;
        out.taps.at<Tap>(p)=samples[n].taps;
        out.alignedMask.at<uchar>(p)=255;
    }
    report["max_displacement_atlas_px"]=maximum;
    report["recommended"]=stable;
    return stop(stable?"supported_synthetic_preview":"comparison_only_unstable_collar");
}
