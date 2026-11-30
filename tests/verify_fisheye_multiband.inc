#ifdef PANORAMA_HAVE_OPENCV_BLENDING
// The upstream blender stores intermediate pyramid values in signed 16-bit
// channels. Carry fractional sRGB codes through those operations and round
// once after blending. Ownership masks partition the input weights.
constexpr int multiband_colour_scale=32;
short full_band_input(std::uint8_t code) {
    return short(multiband_colour_scale*int(code));
}
int full_band_output(short value) {
    return int(std::lround(double(value)/multiband_colour_scale));
}

void verify_full_multiband_precision() {
    constexpr int width=256,height=128;
    cv::Mat rgb(height,width,CV_16SC3);
    for (int y=0;y<height;++y)
        for (int x=0;x<width;++x) {
            const auto code=std::uint8_t(32+(3*x+7*y)%180);
            rgb.at<cv::Vec3s>(y,x)={full_band_input(code),full_band_input(code),full_band_input(code)};
        }
    panorama::ported_cv_blend::MultiBandBlender blender(0,5,CV_32F);
    blender.prepare(cv::Rect(0,0,width,height));
    for (int input=0;input<2;++input) {
        cv::Mat mask(height,width,CV_8UC1,cv::Scalar::all(0));
        mask(cv::Rect(input*width/2,0,width/2,height)).setTo(255);
        blender.feed(rgb,mask,{});
    }
    cv::Mat result,mask;
    blender.blend(result,mask);
    require(cv::countNonZero(mask)==width*height,"Multiband identity changed coverage");
    for (int y=0;y<height;++y)
        for (int x=0;x<width;++x) {
            const auto a=rgb.at<cv::Vec3s>(y,x),b=result.at<cv::Vec3s>(y,x);
            for (int c=0;c<3;++c)
                require(std::abs(full_band_output(a[c])-full_band_output(b[c]))<=1,
                        "Multiband changed the brightness of identical source samples");
        }
}

// Multiband filtering needs RGB just beyond each aperture. Extend the colour
// of the nearest acquired pixel there, while leaving the source mask intact.
void extend_spherical_layer(cv::Mat &rgb,const cv::Mat &acquired) {
    cv::Mat missing,distance,labels;
    cv::compare(acquired,0,missing,cv::CMP_EQ);
    cv::distanceTransform(missing,distance,labels,cv::DIST_L2,5,cv::DIST_LABEL_PIXEL);
    double last=0.;
    cv::minMaxLoc(labels,nullptr,&last);
    std::vector<cv::Vec3s> colours(std::size_t(last)+1);
    for (int y=0;y<rgb.rows;++y)
        for (int x=0;x<rgb.cols;++x)
            if (acquired.at<std::uint8_t>(y,x))
                colours[labels.at<int>(y,x)]=rgb.at<cv::Vec3s>(y,x);
    for (int y=0;y<rgb.rows;++y)
        for (int x=0;x<rgb.cols;++x)
            if (missing.at<std::uint8_t>(y,x))
                rgb.at<cv::Vec3s>(y,x)=colours[labels.at<int>(y,x)];
}

int sphere_blend_bands(std::size_t area) {
    // OpenCV's detailed stitching sample uses a blend strength of five
    // percent of the square root of the result area.
    return int(std::ceil(std::log2(std::sqrt(double(area))*.05)))-1;
}

cv::Mat acquired_blend_distance(std::span<const std::uint8_t> prior,
        const SeamProjectionEvidence &seam,std::size_t w,std::size_t h) {
    cv::Mat acquired(int(h),int(w),CV_8UC1);
    for (std::size_t p=0;p<w*h;++p)
        acquired.ptr<std::uint8_t>(int(p/w))[p%w]=
            255*(prior[4*p+3]==255 && seam.rgba.get()[4*p+3]==255);
    const int border=2<<sphere_blend_bands(w*h);
    cv::Mat repeated,distance;
    cv::copyMakeBorder(acquired,repeated,0,0,border,border,cv::BORDER_WRAP);
    cv::distanceTransform(repeated,distance,cv::DIST_L2,cv::DIST_MASK_PRECISE);
    return distance(cv::Rect(border,0,int(w),int(h)));
}

RgbImage blend_full_multiband(std::span<const std::uint8_t> prior,const SeamProjectionEvidence &seam,
                             const SeamSamples &samples,std::size_t w,std::size_t h,
                             std::span<const cv::Mat> gain_maps={},const cv::Mat &boundary_distance={}) {
    const auto size=w*h;
    for (std::size_t p=0;boundary_distance.empty() && p<size;++p)
        require(seam.rgba.get()[4*p+3]==255 && prior[4*p+3]==255,
                "A full multiband view requires acquired coverage everywhere");
    const auto owner=[&](std::size_t p){return int(seam.sources.pixels[3*p+1])-1;};
    const auto original=[&](std::size_t f,std::size_t p) {
        auto value=samples[f*size+p].linear;
        for (std::size_t c=0;c<value.size();++c)
            value[c]*=(*seam.gains[f])[c];
        return value;
    };
    const int bands=sphere_blend_bands(size);
    const int padding=2<<bands;
    panorama::ported_cv_blend::MultiBandBlender blender(0,bands,CV_32F);
    blender.prepare(cv::Rect(0,0,int(w)+2*padding,int(h)));
    for (std::size_t f=0;f<seam.gains.size();++f) {
        if (!seam.gains[f])
            continue;
        cv::Mat layer(int(h),int(w),CV_16SC3,cv::Scalar::all(0));
        cv::Mat acquired(int(h),int(w),CV_8UC1,cv::Scalar::all(0));
        cv::Mat ownership(int(h),int(w),CV_8UC1,cv::Scalar::all(0));
        cv::Mat gain;
        if (!gain_maps.empty())
            cv::resize(gain_maps[f],gain,{int(w),int(h)},0.,0.,cv::INTER_LINEAR);
        for (std::size_t p=0;p<size;++p)
            if (samples[f*size+p].validity==1) {
                const int y=int(p/w),x=int(p%w);
                auto colour=encode(original(f,p));
                if (owner(p)==int(f))
                    std::copy_n(prior.data()+4*p,3,colour.begin());
                auto &pixel=layer.at<cv::Vec3s>(y,x);
                pixel={full_band_input(colour[0]),full_band_input(colour[1]),full_band_input(colour[2])};
                if (!gain.empty() && owner(p)!=int(f)) {
                    const auto scale=gain.at<cv::Vec3f>(y,x);
                    for (std::size_t c=0;c<3;++c) {
                        const auto adjusted=double(pixel[int(c)])*scale[int(c)];
                        if (colour[c]>0 && colour[c]<255 && adjusted>=multiband_colour_scale && adjusted<255*multiband_colour_scale)
                            pixel[int(c)]=short(std::lround(adjusted));
                    }
                }
                acquired.at<std::uint8_t>(y,x)=255;
                ownership.at<std::uint8_t>(y,x)=owner(p)==int(f) &&
                    (boundary_distance.empty() || boundary_distance.at<float>(y,x)>0.f) ? 255:0;
            }
        if (!cv::countNonZero(ownership))
            continue;
        cv::Mat padded,padded_acquired,padded_owner;
        cv::copyMakeBorder(layer,padded,0,0,padding,padding,cv::BORDER_WRAP);
        cv::copyMakeBorder(acquired,padded_acquired,0,0,padding,padding,cv::BORDER_WRAP);
        cv::copyMakeBorder(ownership,padded_owner,0,0,padding,padding,cv::BORDER_WRAP);
        extend_spherical_layer(padded,padded_acquired);
        blender.feed(padded,padded_owner,{});
    }
    cv::Mat mixed,valid;
    blender.blend(mixed,valid);
    const cv::Rect region(padding,0,int(w),int(h));
    if (boundary_distance.empty())
        require(std::size_t(cv::countNonZero(valid(region)))==size,"Multiband changed acquired coverage");
    else
        require(cv::countNonZero(valid(region))==cv::countNonZero(boundary_distance),
                "Partial multiband changed its observed support");

    RgbImage rgb{w,h,std::vector<std::uint8_t>(3*size)};
    for (std::size_t p=0;p<size;++p) {
        const auto a=prior.data()+4*p;
        auto out=rgb.pixels.begin()+3*p;
        const auto shade=mixed.at<cv::Vec3s>(int(p/w),int(p%w)+padding);
        std::copy_n(a,3,out);
        const double weight=boundary_distance.empty() ? 1. :
            std::clamp(double(boundary_distance.at<float>(int(p/w),int(p%w)))/(padding*.5)-1.,0.,1.);
        if (weight==0.)
            continue;
        const auto smooth=weight*weight*(3.-2.*weight);
        for (std::size_t c=0;c<3;++c) {
            const int code=int(std::lround(std::lerp(double(a[c]),double(full_band_output(shade[c])),smooth)));
            if (a[c]>0 && a[c]<255 && code>0 && code<255)
                out[c]=std::uint8_t(code);
        }
    }
    return rgb;
}

#ifdef PANORAMA_HAVE_OPENCV_EXPOSURE
std::vector<cv::Mat> fit_block_exposure(const SeamProjectionEvidence &seam,
        const SeamSamples &samples,std::size_t w,std::size_t h) {
    // Match OpenCV's detailed stitching seam-resolution default of 0.1 MP.
    // Only witness samples from the fixed, calibrated original projections are used.
    const auto reduction=std::min(1.,std::sqrt(100000./(w*h)));
    const auto width=int(std::lround(w*reduction)),height=int(std::lround(h*reduction));
    const auto frames=seam.gains.size(),area=w*h;
    std::vector<cv::UMat> images(frames);
    std::vector<std::pair<cv::UMat,uchar>> masks(frames);
    for (std::size_t f=0;f<frames;++f) {
        cv::Mat image(height,width,CV_8UC3,cv::Scalar::all(0));
        cv::Mat mask(height,width,CV_8UC1,cv::Scalar::all(0));
        if (seam.gains[f])
            for (int y=0;y<height;++y)
                for (int x=0;x<width;++x) {
                    const auto p=(std::size_t(2*y+1)*h/(2*height))*w+std::size_t(2*x+1)*w/(2*width);
                    const auto &sample=samples[f*area+p];
                    if (sample.validity!=1)
                        continue;
                    auto linear=sample.linear;
                    for (std::size_t c=0;c<3;++c)
                        linear[c]*=(*seam.gains[f])[c];
                    const auto rgb=encode(linear);
                    if (std::ranges::any_of(rgb,[](auto c){return c==0 || c==255;}))
                        continue;
                    image.at<cv::Vec3b>(y,x)={rgb[0],rgb[1],rgb[2]};
                    mask.at<uchar>(y,x)=255;
                }
        image.copyTo(images[f]);
        mask.copyTo(masks[f].first);
        masks[f].second=255;
    }
    vendor::opencv_exposure::BlocksChannelsCompensator compensation;
    compensation.feed(std::vector<cv::Point>(frames),images,masks);
    std::vector<cv::Mat> maps;
    compensation.getMatGains(maps);
    require(maps.size()==frames,"OpenCV block exposure map count");
    for (const auto &map:maps)
        require(map.type()==CV_32FC3 && cv::checkRange(map),"Invalid OpenCV block exposure map");
    return maps;
}

std::size_t altered_neighbourhoods(const RgbImage &baseline,const RgbImage &trial,
                                  const SeamProjectionEvidence &seam) {
    const auto w=baseline.width,size=w*baseline.height;
    const auto table=panorama::detail::native_fisheye::linear_table();
    constexpr double limit=NativeBlendConfig{}.maximum_colour_difference;
    std::size_t affected=0;
    for (std::size_t p=0;p<size;++p) {
        const std::array next{p-p%w+(p%w+1)%w,p+w};
        for (const auto q:next)
            if (q<size && seam.sources.pixels[3*p+1]==seam.sources.pixels[3*q+1]) {
                bool increased=false;
                for (std::size_t c=0;c<3;++c) {
                    const auto old=std::abs(table[baseline.pixels[3*p+c]]-table[baseline.pixels[3*q+c]]);
                    const auto changed=std::abs(table[trial.pixels[3*p+c]]-table[trial.pixels[3*q+c]]);
                    increased|=changed>old+limit;
                }
                affected+=increased;
            }
    }
    return affected;
}
#endif

void restore_conflicting_blend_neighbourhoods(RgbImage &trial,std::span<const std::uint8_t> prior,
        std::span<const std::size_t> regressions,std::span<std::uint8_t> pinned) {
    const auto w=trial.width,h=trial.height,area=w*h;
    const int radius=2<<sphere_blend_bands(area);
    cv::Mat keep(int(h),int(w),CV_8UC1,cv::Scalar(255));
    for (const auto p:regressions)
        keep.ptr<std::uint8_t>(int(p/w))[p%w]=0;
    cv::Mat repeated,distance;
    cv::copyMakeBorder(keep,repeated,0,0,radius,radius,cv::BORDER_WRAP);
    cv::distanceTransform(repeated,distance,cv::DIST_L2,cv::DIST_MASK_PRECISE);
    for (std::size_t p=0;p<area;++p) {
        const auto value=distance.ptr<float>(int(p/w))[p%w+radius];
        if (value>=radius)
            continue;
        const auto t=double(value)/radius;
        const auto weight=t*t*(3.-2.*t);
        for (std::size_t c=0;c<3;++c)
            trial.pixels[3*p+c]=std::uint8_t(std::lround(
                std::lerp(double(prior[4*p+c]),double(trial.pixels[3*p+c]),weight)));
        if (value==0.)
            pinned[p]=1;
    }
}

DisplaySeamAudit render_full_multiband_view(const fs::path &output,const fs::path &comparison,const SeamProjectionEvidence &seam,
                               const SeamSamples &samples,std::size_t w,std::size_t h,bool experiment,bool partial,bool coupled=false,
                               const VerifyDisplayBoundary &verify_boundary={},bool private_proposal=false) {
    int vw=0,vh=0,channels=0;
    const std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> source(
        stbi_load(comparison.string().c_str(),&vw,&vh,&channels,4),stbi_image_free);
    require(source && channels==4 && vw==int(w) && vh==int(h),
            "Multiband comparison uses a different spherical raster");
    const std::span<const std::uint8_t> prior(source.get(),4*w*h);
    const auto boundary=partial ? acquired_blend_distance(prior,seam,w,h) : cv::Mat{};
    auto baseline=blend_full_multiband(prior,seam,samples,w,h,{},boundary);
    std::vector<std::uint8_t> pinned;
    if (partial) {
        pinned.resize(w*h);
        const auto margin=1<<sphere_blend_bands(w*h);
        for (std::size_t p=0;p<w*h;++p)
            pinned[p]=boundary.ptr<float>(int(p/w))[p%w]<=margin;
    }
    std::vector<std::size_t> regressions;
    auto audit=repair_display_seams(baseline,prior,seam,samples,{},pinned,{},partial ? &regressions : nullptr);
    if (!regressions.empty()) {
        restore_conflicting_blend_neighbourhoods(baseline,prior,regressions,pinned);
        audit=repair_display_seams(baseline,prior,seam,samples,{},pinned);
    }
    if (!experiment || partial) {
        std::ostringstream decision;
        if (coupled) {
            if (audit.measured && !audit.worsened && audit.after<audit.before) {
                const auto size=w*h;
                std::vector<std::uint8_t> usual(4*size);
                for (std::size_t p=0;p<size;++p) {
                    std::copy_n(baseline.pixels.data()+3*p,3,usual.data()+4*p);
                    usual[4*p+3]=prior[4*p+3];
                }
                auto trial=baseline;
                const auto compared=repair_display_seams(trial,usual,seam,samples,{},pinned,{},nullptr,true);
                const bool adopted=compared.steps && !compared.worsened && !compared.new_conflicts &&
                                   compared.after<compared.before && compared.conflicts_after<audit.conflicts_after;
                decision<<std::setprecision(17)<<"{\"decision\":\""
                        <<(adopted ? "adopted":"retained_baseline")
                        <<"\",\"measured_edges\":"<<compared.measured
                        <<",\"baseline_conflicts\":"<<compared.conflicts_before
                        <<",\"trial_conflicts\":"<<compared.conflicts_after
                        <<",\"worsened_vs_baseline\":"<<compared.worsened
                        <<",\"candidate_steps\":"<<compared.steps<<"}\n";
                if (adopted) {
                    baseline=std::move(trial);
                    audit.after=compared.after;
                    audit.conflicts_after=compared.conflicts_after;
                    audit.protected_conflicts_after=compared.protected_conflicts_after;
                    audit.steps+=compared.steps;
                }
            } else
                decision<<"{\"decision\":\"no_verified_baseline\"}\n";
        }
        std::ostringstream boundary_decision;
        if (verify_boundary) {
            const auto area=w*h;
            std::vector<std::uint8_t> reference(4*area),locked(area,1);
            for (std::size_t p=0;p<area;++p) {
                std::copy_n(baseline.pixels.data()+3*p,3,reference.data()+4*p);
                reference[4*p+3]=prior[4*p+3];
            }
            std::vector<DisplaySeamEdge> pending,remaining;
            (void)repair_display_seams(baseline,reference,seam,samples,{},locked,{},nullptr,false,&pending);
            const auto unlocked=verify_boundary(pending);
            require(unlocked.size()==area,"Boundary verification changed the panorama grid");
            auto trial=baseline;
            const auto replay=repair_display_seams(trial,reference,seam,samples,{},unlocked,{},nullptr,true,&remaining);
            const bool adopted=replay.steps && !replay.worsened && !replay.new_conflicts &&
                               replay.after<replay.before && replay.conflicts_after<replay.conflicts_before;
            boundary_decision<<"{\"decision\":\""<<(adopted ? "adopted" : "retained_baseline")<<"\","
                <<"\"verified_pixels\":"<<std::ranges::count(unlocked,std::uint8_t(0))
                <<",\"measured_edges\":"<<replay.measured<<",\"before\":"<<replay.conflicts_before
                <<",\"trial_after\":"<<replay.conflicts_after
                <<",\"new_conflicts\":"<<replay.new_conflicts<<",\"worsened\":"<<replay.worsened<<"}\n";
            if (adopted) {
                baseline=std::move(trial);
                audit.after=replay.after;
                audit.conflicts_after=replay.conflicts_after;
                audit.protected_conflicts_after=std::ranges::count_if(remaining,[&](auto edge) {
                    return pinned[edge.first] && pinned[edge.second];
                });
                audit.steps+=replay.steps;
            }
        }
        write_display_seam_view(output,"full-multiband.json",baseline,prior,audit,partial,private_proposal);
        if (verify_boundary) {
            std::ofstream diagnostic(output/"verified-boundary-seams.json");
            diagnostic<<boundary_decision.str();
            finish(diagnostic);
        }
        if (coupled) {
            std::ofstream diagnostic(output/"coupled-seams.json");
            diagnostic<<decision.str();
            finish(diagnostic);
        }
        return audit;
    }
    std::ostringstream decision;
    decision<<std::boolalpha<<std::setprecision(17);
#ifdef PANORAMA_HAVE_OPENCV_EXPOSURE
    try {
        auto trial=blend_full_multiband(prior,seam,samples,w,h,fit_block_exposure(seam,samples,w,h));
        const auto trial_audit=repair_display_seams(trial,prior,seam,samples);
        std::vector<std::uint8_t> baseline_rgba(4*w*h,255);
        for (std::size_t p=0;p<w*h;++p)
            std::copy_n(baseline.pixels.data()+3*p,3,baseline_rgba.data()+4*p);
        // Recheck against the usual blend after its own repairs. No trial may worsen a checked seam.
        auto relative=trial;
        const auto guard=repair_display_seams(relative,baseline_rgba,seam,samples);
        const auto altered=altered_neighbourhoods(baseline,trial,seam);
        const bool adopted=guard.steps==0 && guard.worsened==0 && altered==0 &&
                           trial_audit.worsened==0 && trial_audit.conflicts_after<=audit.conflicts_after &&
                           trial_audit.after<audit.after && trial_audit.after<trial_audit.before;
        decision<<"{\"decision\":\""<<(adopted?"adopted":"retained_baseline")<<"\",\"input_pixels\":"<<w*h
                <<",\"measured_edges\":"<<trial_audit.measured<<",\"baseline_seam_excess\":"<<audit.after
                <<",\"trial_seam_excess\":"<<trial_audit.after<<",\"baseline_conflicts\":"<<audit.conflicts_after
                <<",\"trial_conflicts\":"<<trial_audit.conflicts_after<<",\"worsened_vs_baseline\":"<<guard.worsened
                <<",\"additional_repairs_required\":"<<guard.steps<<",\"altered_neighbourhoods\":"<<altered<<"}\n";
        if (adopted) {
            baseline=std::move(trial);
            audit=trial_audit;
        }
    } catch (const cv::Exception &) {
        decision<<"{\"decision\":\"opencv_error_retained_baseline\"}\n";
    }
#else
    decision<<"{\"decision\":\"unavailable_retained_baseline\"}\n";
#endif
    write_display_seam_view(output,"full-multiband.json",baseline,prior,audit);
    std::ofstream diagnostic(output/"opencv-block-exposure.json");
    diagnostic<<decision.str();
    finish(diagnostic);
    return audit;
}
#endif
