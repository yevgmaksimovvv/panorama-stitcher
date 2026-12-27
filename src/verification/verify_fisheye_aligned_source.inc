namespace aligned_seam_geometry {
using namespace panorama;
using namespace panorama::fisheye_cli;
using Vec=cv::Vec3d;
namespace fs=std::filesystem;
constexpr int chart_side=65,radius=10,shift_range=8;
constexpr double angular_step=2.*std::numbers::pi/2048.;

struct Photo {
    DuplicateAuditCamera camera;
    FisheyeAcquiredAperture aperture;
    cv::Mat gray;
};

std::optional<Photo> original(const fs::path &path, const DuplicateAuditCamera &camera) {
    auto rgb=read_rgb8(path,maximum_resampling_source_pixels);
    if(rgb.width!=camera.width || rgb.height!=camera.height ||
       rgb8_fingerprint(rgb,maximum_resampling_source_pixels)!=camera.fingerprint)
        throw std::runtime_error("Image differs from the calibrated original");
    const auto evidence=measure_fisheye_aperture(rgb,true,false);
    if(!evidence.aperture && !evidence.rectangular_corners)
        return {};
    const cv::Mat image(int(rgb.height),int(rgb.width),CV_8UC3,rgb.pixels.data());
    cv::Mat gray;
    cv::cvtColor(image,gray,cv::COLOR_RGB2GRAY);
    return Photo{camera,{rgb.width,rgb.height,evidence.aperture},std::move(gray)};
}

struct Tangent { cv::Mat gray,valid; };
Tangent tangent_image(Vec center,const Photo &photo) {
    const auto lon=std::atan2(center[0],center[2]);
    const Vec right(std::cos(lon),0.,-std::sin(lon)),down=center.cross(right);
    cv::Mat map(chart_side,chart_side,CV_32FC2,cv::Scalar(-1,-1));
    cv::Mat valid(chart_side,chart_side,CV_8UC1,cv::Scalar(0));
    const auto &camera=photo.camera;
    const cv::Matx33d inverse(camera.world_to_camera.data());
    for(int y=0;y<chart_side;++y)for(int x=0;x<chart_side;++x) {
        const auto d=inverse*(center+angular_step*((x-chart_side/2)*right+(y-chart_side/2)*down));
        const auto q=camera.sensor.coordinate({d[0],d[1],d[2]});
        if(!q)continue;
        const Point2d p{(q->x+.5)*camera.width/camera.working_grid.width-.5,
                        (q->y+.5)*camera.height/camera.working_grid.height-.5};
        if(!photo.aperture.contains_interpolation_taps(p))continue;
        valid.at<std::uint8_t>(y,x)=255;
        map.at<cv::Vec2f>(y,x)={float(p.x),float(p.y)};
    }
    cv::Mat image;
    cv::remap(photo.gray,image,map,{},cv::INTER_LINEAR);
    return {std::move(image),std::move(valid)};
}

struct Peak {
    cv::Point shift;
    double score,separation;
};

std::optional<Peak> compare_masked(const Tangent &a,const Tangent &b,int offset) {
    const int y=chart_side/2-radius+offset,size=2*radius+1;
    const auto enough=[](const cv::Mat &valid,const cv::Rect &r) {
        return cv::countNonZero(valid(r))==r.area();
    };
    // Select the nearest complete template. This choice sees only the
    // measured sensor masks. It cannot prefer a photometric fit.
    for(const int shift:{0,-4,4,-8,8,-12,12}) {
        const int x=chart_side/2-radius+shift;
        const cv::Rect source(x,y,size,size),search(x-shift_range,y-shift_range,
            size+2*shift_range,size+2*shift_range);
        std::size_t options=0;
        if(!enough(a.valid,source))continue;
        for(int dy=-shift_range;dy<=shift_range;++dy)
            for(int dx=-shift_range;dx<=shift_range;++dx)
                options+=enough(b.valid,{x+dx,y+dy,size,size});
        if(options<(2*shift_range+1)*(2*shift_range+1)/2)continue;
        const auto crop=a.gray(source);
        cv::Scalar mean,noise;
        cv::meanStdDev(crop,mean,noise);
        if(noise[0]<3. || mean[0]<5. || mean[0]>250.)return {};
        cv::Mat map;
        cv::matchTemplate(b.gray(search),crop,map,cv::TM_CCOEFF_NORMED);
        double best=-2.,alternative=-2.;
        cv::Point peak;
        for(int dy=-shift_range;dy<=shift_range;++dy)
            for(int dx=-shift_range;dx<=shift_range;++dx) {
                if(!enough(b.valid,{x+dx,y+dy,size,size}))continue;
                const auto value=map.at<float>(dy+shift_range,dx+shift_range);
                if(value>best) {
                    best=value;
                    peak={dx,dy};
                }
            }
        for(int dy=-shift_range;dy<=shift_range;++dy)
            for(int dx=-shift_range;dx<=shift_range;++dx)
                if(std::max(std::abs(dy-peak.y),std::abs(dx-peak.x))>2 &&
                   enough(b.valid,{x+dx,y+dy,size,size}))
                    alternative=std::max(alternative,double(map.at<float>(dy+shift_range,dx+shift_range)));
        return Peak{peak,best,best-alternative};
    }
    return {};
}

std::vector<RepairEdge> automatic_windows(const fs::path &root, std::span<const fs::path> inputs,
        const panorama::fisheye_cli::ColourAudit &prior,std::size_t w,std::size_t h,const fs::path &ledger) {
    const auto cameras=read_duplicate_audit_cameras(root);
    require(cameras.size()==inputs.size(),"Source window rig differs from inputs");

    // At most the two images of the current calibrated pair are decoded
    // at once, even for a sphere assembled from many JPEGs.
    std::map<std::pair<std::size_t,std::size_t>,std::vector<const EncodedSeamConflict *>> pairs;
    for (const auto &edge:prior.residuals)
        if (!edge.subpixel_witness)
            pairs[{edge.first_frame,edge.second_frame}].push_back(&edge);
    std::ofstream log(ledger);
    log<<"from,to,first_source,second_source,raw_match\n";
    std::vector<RepairEdge> aligned;
    const auto direction=[&](std::size_t p) {
        const auto d=equirectangular_direction({double(p%w),double(p/w)},w,h);
        return Vec(d.x,d.y,d.z);
    };
    for (const auto &[pair,edges]:pairs) {
        const auto &first_camera=cameras.at(pair.first),&second_camera=cameras.at(pair.second);
        const auto a=first_camera ? original(inputs[pair.first],*first_camera) : std::nullopt;
        const auto b=second_camera ? original(inputs[pair.second],*second_camera) : std::nullopt;
        for (const auto *entry:edges) {
            const auto &edge=*entry;
            if (!a || !b) {
                log<<edge.from<<','<<edge.to<<','<<edge.first_frame<<','<<edge.second_frame
                   <<",original_aperture_unavailable\n";
                continue;
            }
            const auto centre=cv::normalize(direction(edge.from)+direction(edge.to));
            const auto first=tangent_image(centre,*a),second=tangent_image(centre,*b);
            const auto middle=chart_side/2;
            std::string_view status="no_common_ray_at_edge";
            if(first.valid.at<std::uint8_t>(middle,middle) && second.valid.at<std::uint8_t>(middle,middle)){
                status="insufficient_original_texture";
                const auto top=compare_masked(first,second,-12),bottom=compare_masked(first,second,12),
                             back=compare_masked(second,first,0);
                if(top && bottom && back) {
                    status="unconfirmed_original_geometry";
                    const auto reliable=[](const Peak &peak) {
                        return peak.score>=.85 && peak.separation>=.03 && cv::norm(peak.shift)<=2.;
                    };
                    if(reliable(*top) && reliable(*bottom) && reliable(*back) &&
                       cv::norm(top->shift-bottom->shift)<=1. && cv::norm(top->shift+back->shift)<=1.){
                        status="original_alignment_within_two";
                        aligned.emplace_back(edge.from,edge.to);
                    }
                }
            }
            log<<edge.from<<','<<edge.to<<','<<edge.first_frame<<','<<edge.second_frame<<','<<status<<'\n';
        }
    }
    finish(log);
    std::ranges::sort(aligned);
    return aligned;
}
}
