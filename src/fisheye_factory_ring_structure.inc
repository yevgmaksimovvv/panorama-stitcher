// Line profiles prove displacement across a board only; this stage does not infer a 2D match.

double measured_aperture_clearance(const FisheyeAcquiredAperture& aperture,Point2d pixel) {
    const auto inset=double(aperture.rectangular_inset);
    auto clearance=std::min({pixel.x-inset,pixel.y-inset,double(aperture.width-1)-inset-pixel.x,
                                                  double(aperture.height-1)-inset-pixel.y});
    if(aperture.circle) {
        const auto& circle=*aperture.circle;
        clearance=std::min(clearance,circle.usable_radius-
            std::hypot(pixel.x-circle.centre.x,pixel.y-circle.centre.y)-std::numbers::sqrt2);
    }
    return clearance;
}

struct LineCrossing {
    cv::Point2d crossing,direction;
    double along;
};

Json line_structure_profile(std::span<const DisputedRay> group,const RgbImage& owners,
        const FactoryCapture& capture,const FactoryRayMap& prior,const cv::Mat& encoded) {
    Ray sum{};
    for(const auto& item:group)sum+=item.ray;
    if(group.size()<2||cv::norm(sum)<1.e-9)return Json::object();
    const auto center=cv::normalize(sum);
    const Chart coordinates(center);
    std::vector<cv::Point2d> points;
    for(const auto& item:group)points.push_back(coordinates.coordinate(item.ray));
    cv::Point2d mean{};
    for(const auto& p:points)mean+=p;
    mean*=1./points.size();
    cv::Matx22d covariance=cv::Matx22d::zeros();
    for(const auto& p:points){
        const auto d=p-mean;
        covariance+=cv::Matx21d(d.x,d.y)*cv::Matx12d(d.x,d.y);
    }
    cv::Mat spectrum,eigenvector;
    cv::eigen(cv::Mat(covariance),spectrum,eigenvector);
    const cv::Point2d seam(eigenvector.at<double>(0,0),eigenvector.at<double>(0,1));
    auto bounds=std::minmax_element(points.begin(),points.end(),[&](auto a,auto b){return seam.dot(a)<seam.dot(b);});
    const auto low=seam.dot(*bounds.first-mean),high=seam.dot(*bounds.second-mean);
    constexpr double rad=std::numbers::pi/180.;
    constexpr int side=1200;
    const auto yaw=std::atan2(center[0],center[2]);
    const Ray right(std::cos(yaw),0.,-std::sin(yaw));
    const LocalChart view{center,right,center.cross(right),side,2.*std::tan(34.*rad)/side};
    const auto gray=native_gray(capture);
    const auto project=project_native(capture,prior);
    const auto sample=[&](std::size_t lens,cv::Point2d p)->std::optional<double>{
        const auto q=project(lens,coordinates.ray(p));
        if(!q||q->x<0.||q->y<0.||q->x>=gray[lens].cols-1||q->y>=gray[lens].rows-1)return {};
        const auto x=int(q->x),y=int(q->y);
        const auto fx=q->x-x,fy=q->y-y;
        const auto* top=gray[lens].ptr<std::uint8_t>(y);
        const auto* bottom=gray[lens].ptr<std::uint8_t>(y+1);
        return (1.-fy)*((1.-fx)*top[x]+fx*top[x+1])+fy*((1.-fx)*bottom[x]+fx*bottom[x+1]);
    };
    const auto lines=[&](std::size_t lens) {
        std::vector<LineCrossing> result;
        for(const auto& arc:native_arcs(capture,view,lens,prior)){
            if(std::min(arc.a.dot(center),arc.b.dot(center))<=0.)continue;
            const auto a=coordinates.coordinate(arc.a),b=coordinates.coordinate(arc.b),d=b-a;
            const auto chord=cv::norm(d);
            if(chord<21.)continue;
            const auto determinant=d.cross(seam);
            if(std::abs(determinant)<.5*chord)continue;
            const auto t=(mean-a).cross(seam)/determinant;
            if(t<0.||t>1.)continue;  // A line crossing must lie on observed pixels.
            const auto crossing=a+t*d;
            const auto location=(crossing-mean).dot(seam);
            if(location<low-10.||location>high+10.)continue;
            const auto direction=(d.cross(seam)<0.?-1.:1.)*d/chord;
            const cv::Point2d normal(-direction.y,direction.x);
            std::vector<double> contrast;
            for(const auto offset:{-10.,-5.,0.,5.,10.}){
                const auto point=crossing+offset*direction;
                const auto a=sample(lens,point+2.*normal),b=sample(lens,point-2.*normal);
                if(a&&b)contrast.push_back(*a-*b);
            }
            if(contrast.size()<3)continue;
            std::ranges::sort(contrast);
            const auto response=contrast[contrast.size()/2];
            if(std::abs(response)<3.)continue;
            result.push_back({crossing,direction,location});
        }
        std::ranges::sort(result,{},&LineCrossing::along);
        return result;
    };
    const auto first=lines(0);
    const auto ray_at=[&](cv::Point2d p){
        const auto ray=coordinates.ray(p);
        const auto q=equirectangular_coordinate({ray[0],ray[1],ray[2]},owners.width,owners.height);
        return std::array{q.x,q.y};
    };
    // Estimate translation only across the boards. Differentiating the
    // profile removes constant exposure offsets and never claims motion along a board.
    constexpr int half_window=10, search=8, profile_extent=half_window+2*search+1;
    const auto one_profile=[&](const auto& sample_at,cv::Point2d center,cv::Point2d tangent,
                               cv::Point2d normal,std::array<double,3> offsets)
                               ->std::optional<std::array<double,2*profile_extent-1>>{
        std::array<double,2*profile_extent+1> lum{};
        for(int p=-profile_extent;p<=profile_extent;++p){
            std::array<double,3> vals;
            for(std::size_t k=0;k<offsets.size();++k) {
                const auto color=sample_at(center+offsets[k]*tangent+double(p)*normal);
                if(!color)return {};
                vals[k]=*color;
            }
            std::ranges::sort(vals);
            lum[std::size_t(p+profile_extent)]=vals[1];
        }
        std::array<double,2*profile_extent-1> out{};
        for(std::size_t k=0;k<out.size();++k)out[k]=lum[k+2]-lum[k];
        return out;
    };
    const auto normal_peak=[&](const auto& a,const auto& b,int origin)->std::optional<std::pair<int,double>>{
        const int center=profile_extent-1+origin;
        const auto corr=[&](int offset){
            double s1=0.,s2=0.,ss1=0.,ss2=0.,cross=0.;
            for(int i=-half_window;i<=half_window;++i){
                const auto x=a.at(std::size_t(center+i)),y=b.at(std::size_t(center+i+offset));
                s1+=x;s2+=y;ss1+=x*x;ss2+=y*y;cross+=x*y;
            }
            const auto count=2.*half_window+1.;
            const auto v1=ss1-s1*s1/count,v2=ss2-s2*s2/count;
            if(v1<=0.||v2<=0.)return -1.;
            return (cross-s1*s2/count)/std::sqrt(v1*v2);
        };
        std::array<double,2*search+1> values;
        for(int i=-search;i<=search;++i)values[std::size_t(i+search)]=corr(i);
        const auto at=std::ranges::max_element(values);
        const auto index=int(at-values.begin());
        if(*at<.85||index==0||index==2*search)return {};
        double runner=-1.;
        for(int i=0;i<2*search+1;++i)if(std::abs(i-index)>2)
            runner=std::max(runner,values[std::size_t(i)]);
        if(*at-runner<.03)return {};
        const auto lower=values[std::size_t(index-1)],upper=values[std::size_t(index+1)];
        const auto denominator=2.*(lower+upper-2.*(*at));
        const auto refine=denominator<0.?std::clamp((lower-upper)/denominator,-.5,.5):0.;
        return std::pair{index-search,index-search+refine};
    };
    const auto compare_strips=[&](const auto& a,const auto& b)->std::optional<double>{
        if(!a||!b)return {};
        const auto forward=normal_peak(*a,*b,0);
        if(!forward)return {};
        const auto back=normal_peak(*b,*a,forward->first);
        if(!back||std::abs(forward->first+back->first)>1)return {};
        return forward->second;
    };
    const auto reciprocal_strip=[&](cv::Point2d p,cv::Point2d tangent,cv::Point2d normal,std::array<double,3> offsets){
        const auto left=[&](cv::Point2d q){return sample(0,q);};
        const auto right=[&](cv::Point2d q){return sample(1,q);};
        return compare_strips(one_profile(left,p,tangent,normal,offsets),one_profile(right,p,tangent,normal,offsets));
    };
    const auto owner_at=[&](cv::Point2d p)->int {
        const auto q=ray_at(p);
        const auto x=(cvRound(q[0])+encoded.cols)%encoded.cols;
        const auto y=std::clamp(cvRound(q[1]),0,encoded.rows-1);
        return owners.pixels[3*(std::size_t(y)*encoded.cols+x)+1];
    };
    const auto encoded_sample=[&](cv::Point2d p,int owner)->std::optional<double>{
        const auto q=ray_at(p);
        const auto xf=std::floor(q[0]),yf=std::floor(q[1]);
        const int x=(int(xf)+encoded.cols)%encoded.cols,y=std::clamp(int(yf),0,encoded.rows-1);
        const auto xx=(x+1)%encoded.cols,yy=std::min(y+1,encoded.rows-1);
        for(const auto r:{y,yy})for(const auto c:{x,xx})
            if(owners.pixels[3*(std::size_t(r)*encoded.cols+c)+1]!=owner)return {};
        const auto fx=q[0]-xf,fy=q[1]-yf;
        const auto* top=encoded.ptr<std::uint8_t>(y);
        const auto* bottom=encoded.ptr<std::uint8_t>(yy);
        return (1.-fy)*((1.-fx)*top[x]+fx*top[xx])+fy*((1.-fx)*bottom[x]+fx*bottom[xx]);
    };
    Json strips=Json::array();
    for(std::size_t begin=0;begin<first.size();){
        auto end=begin+1;
        while(end<first.size()&&first[end].along-first[end-1].along<=10.)++end;
        cv::Point2d p,tangent;
        for(std::size_t n=begin;n<end;++n){p+=first[n].crossing;tangent+=first[n].direction;}
        p*=1./(end-begin);
        tangent/=cv::norm(tangent);
        const cv::Point2d normal(-tangent.y,tangent.x);
        const auto a=reciprocal_strip(p,tangent,normal,{-12.,-8.,-4.});
        const auto b=reciprocal_strip(p,tangent,normal,{4.,8.,12.});
        const int left_owner=owner_at(p-8.*tangent),right_owner=owner_at(p+8.*tangent);
        std::optional<double> encoded_gap;
        std::array<int,2> offsets{0,0};
        std::array<bool,2> valid_flank{false,false};
        if(left_owner&&right_owner&&left_owner!=right_owner){
            const auto left=[&](cv::Point2d q){return encoded_sample(q,left_owner);};
            const auto right=[&](cv::Point2d q){return encoded_sample(q,right_owner);};
            const auto flank=[&](const auto& sampler,int sign,std::size_t side){
                auto profile=one_profile(sampler,p,tangent,normal,{4.*sign,8.*sign,12.*sign});
                for(int shift=1;!profile&&shift<=half_window;++shift){
                    const auto k=4.+shift;
                    profile=one_profile(sampler,p,tangent,normal,{k*sign,(k+4.)*sign,(k+8.)*sign});
                    offsets[side]=shift;
                }
                valid_flank[side]=bool(profile);
                return profile;
            };
            const auto a=flank(left,-1,0),b=flank(right,1,1);
            const auto gap=left_owner==1?compare_strips(a,b):compare_strips(b,a);
            if(gap)encoded_gap=*gap;
        }
        strips.push_back({{"at",ray_at(p)},{"chart",{p.x,p.y}},{"tangent",{tangent.x,tangent.y}},
            {"along",(p-mean).dot(seam)},{"negative_flank",a?Json(*a):Json()},
            {"positive_flank",b?Json(*b):Json()},{"png_gap",encoded_gap?Json(*encoded_gap):Json()},
            {"ordered_owners",{left_owner,right_owner}},{"flank_valid",valid_flank},{"flank_offsets",offsets},
            {"same_step",bool(a&&b&&std::abs(*a-*b)<=1.)}});
        begin=end;
    }
    return {{"center",{center[0],center[1],center[2]}},{"normal_strip_profiles",strips}};
}

struct EncodedBandAnchor {
    cv::Point2d center,tangent;
    double shift;
};

Ray normal_band_pullback(Ray ray,const FactoryCapture& capture,const FactoryRayMap& prior,
        const RgbImage& nadir,const Chart& chart,cv::Point2d tangent,cv::Point2d normal,
        double low,double high,double first,double rise,double model,std::size_t moved) {
    const auto w=nadir.width,h=nadir.height;
    if(ray.dot(chart.front)<=0.)return ray;
    const auto p=chart.coordinate(ray);
    const auto y=p.dot(normal),x=p.dot(tangent);
    const auto range=std::clamp(y,low,high);
    const auto along=std::abs(range-y);
    const auto measured_x=first+rise*(range-low);
    const auto across=std::abs(x-measured_x);
    // The verified flank span stays flat. Outside the observed band,
    // join the old output over one full native observation window.
    const auto a=std::clamp(1.-along/21.,0.,1.);
    const auto b=std::clamp((33.-across)/21.,0.,1.);
    if(a<=0.||b<=0.)return ray;
    const auto eq=equirectangular_coordinate({ray[0],ray[1],ray[2]},w,h);
    const auto col=(std::lround(eq.x)+long(w))%long(w);
    const auto row=std::clamp(std::lround(eq.y),0L,long(h-1));
    if(nadir.pixels[3*(std::size_t(row)*w+std::size_t(col))])return ray;
    const auto finish=p+(moved==0?-model:model)*normal;
    const auto& lens=capture.calibration.lenses[moved];
    const auto& aperture=capture.aperture[moved];
    const auto source=capture_calibration::project(lens,prior(moved,ray));
    if(!source)return ray;
    const auto clearance=measured_aperture_clearance(aperture,{source->x,source->y});
    if(clearance<=0.)return ray;
    const auto target=capture_calibration::project(lens,prior(moved,chart.ray(finish)));
    if(!target)return ray;
    const auto distance=std::hypot(target->x-source->x,target->y-source->y);
    const auto c=std::clamp(clearance/(2.*distance+std::numbers::sqrt2),0.,1.);
    const auto smooth=[](double t){return t*t*(3.-2.*t);};
    const auto revised=chart.ray(p+smooth(a)*smooth(b)*smooth(c)*(finish-p));
    const auto check=capture_calibration::project(lens,prior(moved,revised));
    return check&&aperture.contains_interpolation_taps({check->x,check->y})?revised:ray;
}

#include "fisheye_factory_ring_ridges.inc"

Json refine_normal_band(const fs::path& output,const fs::path& current,const fs::path& work,
    const FactoryCapture& capture,const FactoryRayMap& prior,std::span<const std::array<double,3>> gains,
    const Ledger& ledger,const RgbImage& owners,const RgbImage& nadir,std::span<const DisputedRay> group,
    const Json& observed_lines) {
    std::vector<EncodedBandAnchor> anchors;
    for(const auto& item:observed_lines.at("normal_strip_profiles")){
        if(!item.at("same_step").get<bool>())continue;
        const auto center=item.at("chart").get<std::array<double,2>>();
        const auto tangent=item.at("tangent").get<std::array<double,2>>();
        const auto a=item.at("negative_flank").get<double>(),b=item.at("positive_flank").get<double>();
        anchors.push_back({{center[0],center[1]},{tangent[0],tangent[1]},.5*(a+b)});
    }
    const auto& png_probes=observed_lines.at("normal_strip_profiles");
    const auto measurable=std::ranges::count_if(png_probes,[](const auto& probe){return probe.at("png_gap").is_number();});
    if(anchors.size()<3||measurable<3)
        return {{"status","insufficient_native_and_png_line_support"},{"native_anchors",anchors.size()},{"png_anchors",measurable}};

    auto result=Json{{"status","basis_retained"},{"native_holdouts",Json::array()},{"directions",Json::array()}};
    bool agrees=true;
    for(std::size_t n=0;n<anchors.size();++n){
        double estimate=0.;
        for(std::size_t i=0;i<anchors.size();++i)if(i!=n)estimate+=anchors[i].shift;
        estimate/=anchors.size()-1;
        const auto old=std::abs(anchors[n].shift),residual=std::abs(anchors[n].shift-estimate);
        result["native_holdouts"].push_back({{"before_px",old},{"after_px",residual}});
        agrees=agrees&&residual<=tolerance&&residual<old;
    }
    if(!agrees){result["status"]="independent_grooves_disagree";return result;}
    const auto basis=observed_lines.at("center").get<std::array<double,3>>();
    const Chart chart(Ray(basis.data()));
    cv::Point2d tangent{},mean{};
    double model=0.;
    for(const auto& site:anchors){tangent+=site.tangent;mean+=site.center;model+=site.shift;}
    tangent/=cv::norm(tangent);
    mean/=double(anchors.size());
    model/=double(anchors.size());
    const cv::Point2d normal(-tangent.y,tangent.x);
    const auto ends=std::ranges::minmax_element(anchors,{},[&](const auto& p){return p.center.dot(normal);});
    const auto low=ends.min->center.dot(normal),high=ends.max->center.dot(normal);
    const auto first=ends.min->center.dot(tangent),last=ends.max->center.dot(tangent);
    const auto rise=(last-first)/(high-low);
    const auto w=owners.width,h=owners.height;
    for(std::size_t moved=0;moved<2;++moved){
        auto& attempt=result["directions"].emplace_back(Json{{"moving_lens",moved},{"status","not_selected"}});
        try {
            const std::function<Ray(Ray)> domain=[&](Ray ray){
                return normal_band_pullback(ray,capture,prior,nadir,chart,tangent,normal,
                                            low,high,first,rise,model,moved);
            };
            const FactoryRayMap projected=[&](std::size_t lens,Ray ray){
                return prior(lens,lens==moved?domain(ray):ray);
            };
            const auto checked=measure_direction(capture,owners,chart.front,projected,moved,&prior,&domain);
            attempt["lines"]={{"touched",checked.visited},{"verified",checked.measured},
                {"opened",checked.opened},{"worst_px",checked.worst}};
            require(!checked.opened&&checked.worst<=tolerance,"Previously visible line would lose support or bend");
            attempt["topology"]=mapping_topology(owners,domain);
            const auto support=[&](Ray ray){return cv::norm(domain(ray)-ray)>1.e-12;};
            const auto scratch=work/("normal-band-lens-"+std::to_string(moved));
            const auto trial=render_trial(scratch,current,capture,owners,gains,prior,projected,{},support,true);
            const auto rendered=read_rgba(trial.directory/"panorama.png",w,h);
            cv::Mat matrix;
            cv::cvtColor(cv::Mat(int(h),int(w),CV_8UC4,rendered.get()),matrix,cv::COLOR_RGBA2GRAY);
            const auto updated=line_structure_profile(group,owners,capture,prior,matrix);
            const auto& png=updated.at("normal_strip_profiles");
            require(png_probes.size()==png.size(),"The same board profiles are not available after the correction");
            auto comparisons=Json::array();
            bool all_steps_reduce=true;
            for(std::size_t i=0;i<png_probes.size();++i){
                if(!png_probes.at(i).at("png_gap").is_number())continue;
                const auto& before=png_probes.at(i).at("png_gap");
                const auto& after=png.at(i).at("png_gap");
                all_steps_reduce=all_steps_reduce&&after.is_number()&&std::abs(after.get<double>())<std::abs(before.get<double>());
                comparisons.push_back({{"at",png_probes.at(i).at("at")},{"before",before},{"after",after}});
            }
            attempt["encoded_normal_steps"]=comparisons;
            require(all_steps_reduce,"An independently observed encoded board did not improve");
            std::size_t lost=0,added=0;
            for(const auto& [edge,old]:ledger){
                const auto now=trial.claims.at(edge).status;
                lost+=old.status==State::aligned&&now!=State::aligned;
                added+=old.status!=State::displaced&&now==State::displaced;
            }
            attempt["lost_primary_alignment"]=lost;
            attempt["added_measured_displacements"]=added;
            require(!lost&&!added,"Previously measured 2D geometry regressed");
            const auto preserved=verify_fixed_windows(scratch,current,trial.directory,owners,capture,prior,projected);
            attempt["fixed_wide_confirmations"]=preserved;
            attempt["status"]="selected";
            result["status"]="selected";
            Json proof={
                {"status","selected"},{"scope","verified_ring_normal_seam"},
                {"basis_sha256",file_sha256(current/"panorama.png")},
                {"selected_sha256",file_sha256(trial.directory/"panorama.png")},
                {"measured_before",ledger.size()},{"previous_optics","factory-ring-selection.json"},
                {"signed_normal_displacement_px_at_2048",model},{"fixed_confirmations",preserved},
                {"native_holdouts",result.at("native_holdouts")},{"direction",attempt},
                {"tangential_alignment","unverified_by_line_profiles"},{"changed_rgb",trial.changed}
            };
            publish(output,current,trial,std::move(proof),"factory-ring-basis");
            try {
                result["residual_ridges"]=refine_residual_ridges(output,work,capture,projected,gains);
            }catch(const std::exception& e){
                result["residual_ridges"]={{"status","basis_retained"},{"reason",e.what()}};
            }
            return result;
        }catch(const std::exception& e){attempt["reason"]=e.what();}
    }
    return result;
}


void refine_factory_ring_structure_impl(const fs::path& output,const FactoryCapture& capture,
        std::span<const std::array<double,3>> gains,const FactoryRayMap& prior) {
    const auto current=output/"result";
    const auto work=output/".verified-ring-structure";
    if(!fs::create_directory(work))return;
    const Temporary cleanup{work};
    const auto owner=read_rgb8(current/"source-map.png");
    const auto nadir=read_rgb8(current/"nadir-review.png");
    const auto ledger=read_ledger(current);
    const auto rgba=read_rgba(current/"panorama.png",owner.width,owner.height);
    cv::Mat encoded;
    cv::cvtColor(cv::Mat(int(owner.height),int(owner.width),CV_8UC4,rgba.get()),encoded,cv::COLOR_RGBA2GRAY);
    const auto groups=disputed_components(ledger,owner,mixed_seam_chart_radius());
    Json attempts=Json::array();
    for(const auto& group:groups) {
        const auto observed=line_structure_profile(group,owner,capture,prior,encoded);
        if(!observed.contains("normal_strip_profiles"))continue;
        auto& attempt=attempts.emplace_back(Json{
            {"displaced_before",group.size()},{"observed_profiles",observed.at("normal_strip_profiles")}
        });
        auto& decision=attempt["normal_band"];
        const auto stage=work/("cluster-"+std::to_string(attempts.size()));
        fs::create_directory(stage);
        decision=refine_normal_band(output,current,stage,capture,prior,gains,ledger,owner,nadir,group,observed);
        if(decision.at("status")=="selected")break;
    }
    write_json(output/"logs/factory-ring-structure.json",{{"attempts",attempts}});
}
