// Corroborate normal-only structure in the native sources and the selected encoded raster.
enum class RidgeInput { native_continuous, native_raster, written_png };

double ridge_luma(const std::array<double,3>& v) {
    return .2126*v[0]+.7152*v[1]+.0722*v[2];
}

struct RidgePhase {
    double offset, strength;
};

std::optional<RidgePhase> measure_phase(const std::function<std::optional<double>(double)>& sample,int sign) {
    constexpr double stride=.25;
    constexpr int half_width=24;
    std::array<double,2*half_width+1> response{};
    for(int i=-half_width;i<=half_width;++i){
        const auto low=sample(i*stride-.75),high=sample(i*stride+.75);
        if(!low||!high)return {};
        response.at(i+half_width)=sign*(*high-*low);
    }
    const auto peak=std::max_element(response.begin(),response.end());
    if(peak==response.begin()||peak+1==response.end()||*peak<3.)return {};
    for(auto at=response.begin()+1;at<response.end()-1;++at){
        if(std::abs(at-peak)>8&&*at>=*(at-1)&&*at>=*(at+1)&&*at>=.85 * (*peak))return {};
    }
    const double a=*(peak-1),b=*peak,c=*(peak+1),curvature=a-2*b+c;
    const auto sub=curvature<0.?std::clamp(.5*(a-c)/curvature,-.5,.5):0.;
    return RidgePhase{stride*(peak-response.begin()-half_width+sub),b};
}

Json observe_ridges(const FactoryCapture& capture,const FactoryRayMap& map,const fs::path& chosen,
        const RgbImage& owners,std::span<const std::array<double,3>> gains,
        const Json& recorded) {
    const auto w=owners.width,h=owners.height;
    const auto png=read_rgba(chosen,w,h);
    const auto mapping=project_native(capture,map);
    const auto source_colour=[&](std::size_t lens,Ray ray,bool quantize)->std::optional<std::array<double,3>>{
        const auto point=mapping(lens,ray);
        if(!point)return {};
        auto colour=source_rgb(capture,lens,*point);
        for(std::size_t c=0;c<3;++c){
            const auto v=std::clamp(colour[c]*gains[lens][c],0.,1.);
            colour[c]=quantize?code(v):255.*linear_to_srgb(v);
        }
        return colour;
    };
    Json reply=Json::array();
    for(const auto& group:recorded.at("groups")){
        const auto& profile=group.at("profile");
        const auto front=profile.at("center").get<std::array<double,3>>();
        const Chart sample_chart(Ray(front.data()));
        for(const auto& s:profile.at("normal_strip_profiles")){
            const auto xy=s.at("chart").get<std::array<double,2>>();
            const auto axis=s.at("tangent").get<std::array<double,2>>();
            const auto order=s.at("ordered_owners").get<std::array<int,2>>();
            if(order[0]<1||order[0]>2||order[1]<1||order[1]>2||order[0]==order[1])continue;
            const cv::Point2d center(xy[0],xy[1]),along(axis[0],axis[1]),across(-axis[1],axis[0]);
            Json entry={{"at",s.at("at")},{"samples",Json::array()}};
            std::set<std::size_t> footprints;
            const auto colour_at=[&](cv::Point2d chart,int owner,RidgeInput mode)->std::optional<double>{
                const auto ray=sample_chart.ray(chart);
                if(mode==RidgeInput::native_continuous){
                    const auto v=source_colour(std::size_t(owner-1),ray,false);
                    return v?std::optional<double>(ridge_luma(*v)):std::nullopt;
                }
                const auto px=equirectangular_coordinate({ray[0],ray[1],ray[2]},w,h);
                const auto xf=std::floor(px.x),yf=std::floor(px.y);
                if(yf<0.||yf+1.>=h)return {};
                const auto col=(long(xf)+long(w))%long(w);
                const auto fx=px.x-xf,fy=px.y-yf;
                double sum=0.;
                for(int dy=0;dy<2;++dy)for(int dx=0;dx<2;++dx){
                    const auto at=(std::size_t(yf)+dy)*w+std::size_t((col+dx)%long(w));
                    if(owners.pixels[3*at+1]!=owner||png.get()[4*at+3]!=255)return {};
                    footprints.insert(at);
                    std::array<double,3> rgb;
                    if(mode==RidgeInput::written_png){
                        const auto* c=png.get()+4*at;
                        rgb={double(c[0]),double(c[1]),double(c[2])};
                    }else{
                        const auto src=source_colour(std::size_t(owner-1),direction(at,w,h),true);
                        if(!src)return {};
                        rgb=*src;
                    }
                    sum+=ridge_luma(rgb)*(dx?fx:1-fx)*(dy?fy:1-fy);
                }
                return sum;
            };
            for(const auto t:{-24,-22,-20,-18,-16,-14,-12,-10,-8,-6,-4,4,6,8,10,12,14,16,18,20,22,24}){
                const int owner=order[t<0?0:1];
                for(int sign:{-1,1}){
                    Json phases;
                    for(const auto& [label,mode]:std::array{
                            std::pair{"native_continuous",RidgeInput::native_continuous},
                            std::pair{"hard_raster",RidgeInput::native_raster},
                            std::pair{"png",RidgeInput::written_png}}){
                        const auto peak=measure_phase([&](double v){return colour_at(center+t*along+v*across,owner,mode);},sign);
                        phases[label]=peak?Json{{"offset",peak->offset},{"strength",peak->strength}}:Json();
                    }
                    entry["samples"].push_back({{"tangent",t},{"sign",sign},{"phase",phases}});
                }
            }
            std::size_t supported=0;
            double maximum=0.;
            for(const auto at:footprints){
                const auto owner=owners.pixels[3*at+1];
                const auto v=source_colour(std::size_t(owner-1),direction(at,w,h),true);
                if(!v)continue;
                const auto* c=png.get()+4*at;
                double worst=0.;
                for(std::size_t k=0;k<3;++k)worst=std::max(worst,std::abs((*v)[k]-c[k]));
                ++supported;
                maximum=std::max(maximum,worst);
            }
            entry["footprint"]={{"taps",footprints.size()},{"supported",supported},
                {"max_abs_difference",maximum}};
            reply.push_back(std::move(entry));
        }
    }
    return reply;
}


enum class FlankSet { near, far };

std::optional<double> ridge_gap(const Json& row,int sign,FlankSet set,const char* channel){
    const auto& samples=row.at("samples");
    const auto locate=[&](int position)->std::optional<double>{
        const auto hit=std::ranges::find_if(samples,[&](const auto& s){
            return s.at("tangent")==position&&s.at("sign")==sign;
        });
        if(hit==samples.end())return {};
        const auto& measurement=hit->at("phase").at(channel);
        if(measurement.is_null())return {};
        return measurement.at("offset").get<double>();
    };
    const int first=set==FlankSet::near?4:14,last=set==FlankSet::near?12:24;
    std::vector<double> gaps;
    for(int t=first;t<=last;t+=2){
        const auto left=locate(-t),right=locate(t);
        if(left&&right)gaps.push_back(*right-*left);
    }
    const auto slots=std::size_t((last-first)/2+1);
    if(gaps.size()*2<=slots)return {};
    std::ranges::sort(gaps);
    return .5*(gaps[gaps.size()/2]+gaps[(gaps.size()-1)/2]);
}

struct CoherentBand {
    const Json* profile;
    std::vector<EncodedBandAnchor> anchors;
    Json proposed=Json::array();
};

std::optional<CoherentBand> corroborated_band(const Json& group,const Json& attribution) {
    const auto& profile=group.at("profile");
    CoherentBand result{&profile,{}};
    for(const auto& item:profile.at("normal_strip_profiles")){
        const auto at=std::ranges::find_if(attribution,[&](const auto& row){return row.at("at")==item.at("at");});
        if(at==attribution.end())continue;
        // Dark leading ridges train the normal; opposite-polarity and far flanks
        // are independent checks on the final raster.
        constexpr int leading=-1;
        const auto optical=ridge_gap(*at,leading,FlankSet::near,"native_continuous");
        const auto hard=ridge_gap(*at,leading,FlankSet::near,"hard_raster");
        const auto written=ridge_gap(*at,leading,FlankSet::near,"png");
        if(!optical||!hard||!written||(*optical) * (*written)<=0.||(*hard) * (*written)<=0.||
            std::abs(*optical)>tolerance||std::abs(*written)>tolerance)continue;
        const auto& span=at->at("footprint");
        if(span.at("taps")!=span.at("supported")||span.at("max_abs_difference")>1.)continue;
        const auto center=item.at("chart").get<std::array<double,2>>();
        const auto axis=item.at("tangent").get<std::array<double,2>>();
        const auto who=item.at("ordered_owners").get<std::array<int,2>>();
        const auto model=(who[0]==1?1.:-1.) * (*written);
        result.anchors.push_back({{center[0],center[1]},{axis[0],axis[1]},model});
        result.proposed.push_back({{"at",item.at("at")},{"native",*optical},{"raster",*written},{"training",model}});
    }
    if(result.anchors.size()<3||result.anchors.size()!=profile.at("normal_strip_profiles").size())return {};
    for(std::size_t omit=0;omit<result.anchors.size();++omit){
        double estimate=0.;
        for(std::size_t j=0;j<result.anchors.size();++j)if(j!=omit)estimate+=result.anchors[j].shift;
        estimate/=result.anchors.size()-1;
        const auto observed=result.anchors[omit].shift;
        const auto residual=std::abs(observed-estimate);
        result.proposed[omit]["leave_one_out_residual"]=residual;
        if(residual>=std::abs(observed))return {};
    }
    return result;
}

Json observe_normal_band(const fs::path& output,const fs::path& current,const fs::path& work,
       const FactoryCapture& capture,const FactoryRayMap& prior,std::span<const std::array<double,3>> gains,
       const Ledger& baseline,const RgbImage& owners,const RgbImage& nadir,const Json& recorded,
       const Json& attribution,const CoherentBand& band) {
    const auto xyz=band.profile->at("center").get<std::array<double,3>>();
    const Chart chart(Ray(xyz.data()));
    const auto& anchors=band.anchors;
    cv::Point2d tangent{};
    double model=0.;
    for(const auto& site:anchors){tangent+=site.tangent;model+=site.shift;}
    tangent/=cv::norm(tangent);
    model/=double(anchors.size());
    const cv::Point2d normal(-tangent.y,tangent.x);
    const auto ends=std::ranges::minmax_element(anchors,{},[&](const auto& p){return p.center.dot(normal);});
    const auto low=ends.min->center.dot(normal),high=ends.max->center.dot(normal);
    const auto first=ends.min->center.dot(tangent),last=ends.max->center.dot(tangent);
    require(high>low,"Recorded anchors collapse to one ridge");
    const auto rise=(last-first)/(high-low);
    Json result={{"status","basis_retained"},{"anchor_holdouts",band.proposed},{"model_px_at_2048",model},{"directions",Json::array()}};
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
            const auto preview=trial.directory/"panorama.png";
            attempt["sha256"]=file_sha256(preview);
            attempt["changed_rgb"]=trial.changed;
            std::size_t lost=0,added=0,remaining=0,unknown=0;
            for(const auto& [edge,state]:baseline){
                const auto now=trial.claims.at(edge).status;
                lost+=state.status==State::aligned&&now!=State::aligned;
                added+=state.status!=State::displaced&&now==State::displaced;
                remaining+=now==State::displaced;
                unknown+=now==State::unmeasured;
            }
            attempt["lost_primary_alignment"]=lost;
            attempt["added_measured_displacements"]=added;
            attempt["remaining_displaced"]=remaining;
            attempt["unmeasured"]=unknown;
            const auto after=observe_ridges(capture,projected,preview,owners,gains,recorded);
            double improvement=0.;
            bool held_out_ready=true;
            for(const auto& anchor:band.proposed) {
                const auto before=std::ranges::find_if(attribution,[&](const auto& row){return row.at("at")==anchor.at("at");});
                const auto now=std::ranges::find_if(after,[&](const auto& row){return row.at("at")==anchor.at("at");});
                require(before!=attribution.end()&&now!=after.end(),"Fixed ridge identity is absent");
                for(int sign:{-1,1})for(auto set:{FlankSet::near,FlankSet::far}){
                    const auto old=ridge_gap(*before,sign,set,"png");
                    const auto observed=ridge_gap(*now,sign,set,"png");
                    const bool fixed=bool(old&&observed);
                    const bool improved=fixed&&std::abs(*observed)<std::abs(*old);
                    attempt["encoded_ridges"].push_back({{"at",anchor.at("at")},{"sign",sign},
                        {"zone",set==FlankSet::near?"near":"far"},{"before",old?Json(*old):Json()},
                        {"after",observed?Json(*observed):Json()},{"improved",improved}});
                    held_out_ready&=improved;
                    if(improved)improvement+=std::abs(*old)-std::abs(*observed);
                }
            }
            attempt["total_encoded_improvement"]=improvement;
            require(!lost&&!added,"Previously measured 2D geometry regressed");
            const auto stable=verify_fixed_windows(scratch,current,trial.directory,owners,capture,prior,projected);
            attempt["wide_confirmations"]=stable;
            require(held_out_ready,"At least one fixed encoded ridge failed to improve");
            const auto count=[&](State expected){return std::ranges::count_if(baseline,[&](const auto& pair){return pair.second.status==expected;});};
            require(remaining<std::size_t(count(State::displaced))&&unknown<=std::size_t(count(State::unmeasured)),
                    "Ridge correction must reduce measured conflicts without adding unknowns");
            attempt["status"]="selected";
            Json proof={{"status","selected"},{"scope","verified_ring_ridge_seam"},
                {"basis_sha256",file_sha256(current/"panorama.png")},{"selected_sha256",attempt.at("sha256")},
                {"signed_normal_displacement_px_at_2048",model},{"fixed_confirmations",stable},
                {"ridge_holdouts",band.proposed},{"direction",attempt},
                {"tangential_alignment","unverified_by_line_profiles"},{"changed_rgb",trial.changed}};
            publish(output,current,trial,std::move(proof),"factory-ridge-basis");
            result["status"]="selected";
            return result;
        }catch(const std::exception& e){attempt["reason"]=e.what();}
    }
    return result;
}

Json refine_residual_ridges(const fs::path& output,const fs::path& work,const FactoryCapture& capture,
        const FactoryRayMap& prior,std::span<const std::array<double,3>> gains) {
    const auto current=output/"result";
    const auto owners=read_rgb8(current/"source-map.png");
    const auto nadir=read_rgb8(current/"nadir-review.png");
    const auto ledger=read_ledger(current);
    const auto groups=disputed_components(ledger,owners,mixed_seam_chart_radius());
    if(groups.empty())return {{"status","no_measured_residual_geometry"}};
    const auto rgba=read_rgba(current/"panorama.png",owners.width,owners.height);
    cv::Mat luma;
    cv::cvtColor(cv::Mat(int(owners.height),int(owners.width),CV_8UC4,rgba.get()),luma,cv::COLOR_RGBA2GRAY);
    Json attempts=Json::array();
    for(const auto& group:groups) {
        const auto profile=line_structure_profile(group,owners,capture,prior,luma);
        if(!profile.contains("normal_strip_profiles")||profile.at("normal_strip_profiles").size()<3)continue;
        const Json descriptor={{"profile",profile}};
        const Json inputs={{"groups",Json::array({descriptor})}};
        const auto before=observe_ridges(capture,prior,current/"panorama.png",owners,gains,inputs);
        const auto proposal=corroborated_band(descriptor,before);
        if(!proposal)continue;
        const auto scratch=work/("ridge-band-"+std::to_string(attempts.size()));
        if(!fs::create_directory(scratch))continue;
        attempts.push_back(observe_normal_band(output,current,scratch,capture,prior,gains,ledger,owners,nadir,inputs,before,*proposal));
        if(attempts.back().value("status","")=="selected")return {{"status","selected"},{"attempts",attempts}};
    }
    return {{"status","basis_retained"},{"attempts",attempts}};
}
