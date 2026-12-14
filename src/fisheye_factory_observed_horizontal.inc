#include "fisheye_factory_connected_evidence.inc"

struct DisputedRay {
    Edge edge;
    Ray ray;
};

std::vector<std::vector<DisputedRay>> disputed_components(const Ledger& ledger,const RgbImage& owners,double radius) {
    std::vector<DisputedRay> pending;
    for(const auto& [edge,state]:ledger)
        if(state.status==State::displaced)pending.push_back({edge,centre(edge,owners)});
    std::vector<std::vector<DisputedRay>> components;
    const auto limit=std::cos(radius);
    while(!pending.empty()) {
        auto& current=components.emplace_back(1,pending.back());
        pending.pop_back();
        for(std::size_t i=0;i<current.size();++i) {
            const auto ray=current[i].ray;
            const auto near=std::ranges::partition(pending,[&](const DisputedRay& probe){return ray.dot(probe.ray)<limit;});
            current.insert(current.end(),near.begin(),near.end());
            pending.erase(near.begin(),near.end());
        }
    }
    std::ranges::stable_sort(components,std::greater{},[](const auto& group){return group.size();});
    return components;
}

double horizontal_coefficient(std::span<const PhysicalPair> samples,Ray down,std::size_t omit) {
    double sum=0.,weight=0.;
    for(std::size_t i=0;i<samples.size();++i) {
        if(i==omit)continue;
        const auto axis=down.dot(samples[i].match.first);
        sum+=axis/samples[i].depth;
        weight+=axis*axis;
    }
    require(weight>0.,"Horizontal plane has no independent depth support");
    return sum/weight;
}

std::vector<std::array<Ray,2>> certified_plane_support(std::span<const DisputedRay> group,const Ledger& ledger,
        const std::array<cv::Mat,2>& gray,const SeamSourceProjection& previous,const std::function<Ray(Ray)>& project_other) {
    std::vector<std::array<Ray,2>> support;
    for(const auto& probe:group) {
        const auto& claim=ledger.at(probe.edge);
        for(const auto& native:recover_factory_windows(gray,probe.ray,previous,claim.kind,claim.status)) {
            const Chart chart(probe.ray,native.angle);
            std::array<std::array<Ray,2>,2> endpoints;
            bool verified=true;
            const std::array shifts{native.first_shift,native.second_shift};
            for(std::size_t i=0;i<shifts.size();++i) {
                const cv::Point2d at(0.,i==0?-window_offset:window_offset);
                const auto a=chart.ray(at),b=chart.ray(at+shifts[i]);
                const auto predicted=project_other(a);
                verified=verified&&cv::norm(predicted)>0.&&angular_error(predicted,b)<=tolerance;
                endpoints[i]={a,b};
            }
            if(!verified)continue;
            support.insert(support.end(),endpoints.begin(),endpoints.end());
            break;
        }
    }
    return support;
}

using NeighbourhoodRows=std::map<std::array<std::string,5>,std::string>;

NeighbourhoodRows read_neighbourhood_rows(const fs::path& path) {
    std::ifstream content(path);
    std::string line;
    require(bool(std::getline(content,line))&&line.starts_with("yaw,pitch,chart_x,chart_y,png_x,png_y,first,second,status,"),
        "Missing wide validation row header");
    NeighbourhoodRows rows;
    while(std::getline(content,line)){
        std::istringstream input(line);
        std::array<std::string,9> fields;
        for(auto& field:fields)require(bool(std::getline(input,field,',')),"Malformed wide validation row");
        require(rows.emplace(std::array{fields[0],fields[1],fields[2],fields[3],fields[6]},fields[8]).second,
                "Repeated wide validation observation");
    }
    require(!content.bad(),"Could not read all wide validation rows");
    return rows;
}

struct PairedNeighbourhood {
    std::size_t confirmed_improvements=0;
    std::size_t newly_observed_unconfirmed=0;
    std::size_t new_unresolved=0;
};

PairedNeighbourhood compare_wide_observations(const fs::path& before,const fs::path& after) {
    const auto old=read_neighbourhood_rows(before/"seam-neighbourhood.csv");
    const auto revised=read_neighbourhood_rows(after/"seam-neighbourhood.csv");
    PairedNeighbourhood proof;
    for(const auto& [key,status]:revised) {
        const auto found=old.find(key);
        const auto previous=found==old.end()?std::string_view{}:std::string_view(found->second);
        if(status=="confirmed"&&previous.starts_with("native_displacement"))
            ++proof.confirmed_improvements;
        if(!status.starts_with("unconfirmed")||previous.starts_with("unconfirmed"))continue;
        if(previous=="native_unmeasured"&&status=="unconfirmed_export")
            ++proof.newly_observed_unconfirmed;
        else
            ++proof.new_unresolved;
    }
    return proof;
}

void refine_factory_observed_horizontal(const fs::path& output,const FactoryCapture& capture,
        std::span<const std::array<double,3>> gains,const FactoryRayMap& prior_map,Ray down,Ray baseline,bool connected_pass=false) {
    const auto current=output/"result";
    const auto work=output/(connected_pass?".connected-horizontal-reprojection":".observed-horizontal-reprojection");
    if(!fs::create_directory(work))return;
    const Temporary cleanup{work};
    Json attempts=Json::array();
    const auto record=[&]{write_json(output/"logs"/(connected_pass?"factory-connected-horizontal.json":"factory-observed-horizontal.json"),{{"attempts",attempts}});};
    try {
        const auto owners=read_rgb8(current/"source-map.png");
        const auto nadir=read_rgb8(current/"nadir-review.png");
        const auto w=owners.width,h=owners.height;
        const auto ledger=read_ledger(current);
        const auto gray=native_gray(capture);
        const auto previous=project_native(capture,prior_map);
        const auto radius=mixed_seam_chart_radius(),inner=std::cos(.5*radius),outer=std::cos(radius);
        const auto groupings=disputed_components(ledger,owners,radius);
        std::vector<Ray> preserve;
        const auto same=std::cos(.25*radius);
        for(const auto& [edge,state]:ledger)if(state.status==State::aligned) {
            const auto ray=centre(edge,owners);
            if(std::ranges::none_of(preserve,[&](Ray old){return old.dot(ray)>=same;}))preserve.push_back(ray);
        }
        for(const auto& group:groupings) {
            auto& attempt=attempts.emplace_back(Json{{"displaced",group.size()},{"status","basis_retained"}});
            std::vector<Ray> axes;
            for(const auto& item:group)axes.push_back(item.ray);
            const auto samples=connected_pass?independent_connected_template_points(capture,baseline,axes,radius,attempt):
                independent_wall_points(capture,baseline,axes,radius);
            attempt["independent_windows"]=samples.size();
            if(samples.size()<3) {
                attempt["reason"]="insufficient_independent_windows";
                continue;
            }
            try {
                const Chart tangent(group.front().ray);
                const auto translation=[&](std::size_t omit){
                    cv::Point2d result;
                    std::size_t used=0;
                    for(std::size_t n=0;n<samples.size();++n){
                        if(n==omit)continue;
                        const auto& pair=samples[n].match;
                        result+=tangent.coordinate(pair.second)-tangent.coordinate(pair.first);
                        ++used;
                    }
                    return result*(1./used);
                };
                const auto moved=[&](Ray ray,cv::Point2d delta){
                    return tangent.ray(tangent.coordinate(ray)+delta);
                };
                attempt["type"]=connected_pass?"connected_tangent":"gravity_plane";
                auto& holdouts=attempt["holdouts"]=Json::array();
                bool consistent=true;
                for(std::size_t i=0;i<samples.size();++i) {
                    const auto& sample=samples[i];
                    const auto depth=horizontal_coefficient(samples,down,i)*down.dot(sample.match.first);
                    const auto expected=connected_pass?moved(sample.match.first,translation(i)):
                        cv::normalize(sample.match.first-baseline*depth);
                    const auto before=angular_error(sample.match.first,sample.match.second);
                    const auto after=angular_error(expected,sample.match.second);
                    consistent=consistent&&(connected_pass||depth>0.)&&after<=tolerance&&after<before;
                    holdouts.push_back({{"before_px",before},{"after_px",after}});
                }
                require(consistent,"Independent windows reject the horizontal plane");
                const auto normal=horizontal_coefficient(samples,down,samples.size())*down;
                const auto shift=connected_pass?translation(samples.size()):cv::Point2d();
                const auto project_other=[&](Ray ray)->Ray{
                    if(connected_pass)return moved(ray,shift);
                    if(normal.dot(ray)<=0.)return {};
                    return cv::normalize(ray-baseline*normal.dot(ray));
                };
                const auto support=certified_plane_support(group,ledger,gray,previous,project_other);
                attempt["native_support_windows"]=support.size();
                require(!support.empty(),"No existing disputed boundary confirms this plane");
                const auto inverse_plane=(cv::Matx33d::eye()-cv::Matx31d(baseline[0],baseline[1],baseline[2])*
                    cv::Matx13d(normal[0],normal[1],normal[2])).inv();
                auto make=[&](std::size_t moving)->FactoryRayMap {
                    return [&,moving](std::size_t lens,Ray ray)->Ray {
                        const auto before=prior_map(lens,ray);
                        if(lens!=moving)return before;
                        double near=-1.;
                        for(const auto& sample:support)near=std::max(near,ray.dot(sample[1-moving]));
                        const auto depth=normal.dot(ray);
                        if(near<=outer||(!connected_pass&&depth<=0.))return before;
                        if(std::ranges::any_of(preserve,[&](Ray axis){return ray.dot(axis)>outer;}))return before;
                        if(cv::norm(prior_map(0,ray)-capture.camera[0]*ray)>1.e-12||
                           cv::norm(prior_map(1,ray)-capture.camera[1]*ray)>1.e-12)return before;
                        const auto pos=equirectangular_coordinate({ray[0],ray[1],ray[2]},w,h);
                        const auto x=(std::lround(pos.x)+long(w))%long(w);
                        const auto y=std::clamp(std::lround(pos.y),0L,long(h-1));
                        if(nadir.pixels[3*(std::size_t(y)*w+std::size_t(x))])return before;
                        const auto t=std::clamp((near-outer)/(inner-outer),0.,1.);
                        const auto weight=t*t*(3.-2.*t);
                        const auto target=connected_pass?moved(ray,moving==0?-shift:shift):
                            (moving==0?cv::normalize(inverse_plane*ray):ray-baseline*depth);
                        const auto after=capture.camera[lens]*cv::normalize((1.-weight)*ray+weight*target);
                        const auto tap=capture_calibration::project(capture.calibration.lenses[lens],after);
                        return tap&&capture.aperture[lens].contains_interpolation_taps({tap->x,tap->y})?after:before;
                    };
                };
                const auto first=make(0),second=make(1);
                const auto line1=measure_direction(capture,owners,group.front().ray,first,0);
                const auto line2=measure_direction(capture,owners,group.front().ray,second,1);
                const auto cost=[](const LineDeflection& proof){
                    return proof.opened?std::numeric_limits<double>::infinity():proof.worst;
                };
                const auto moves_first=cost(line1)<cost(line2);
                std::vector<std::pair<double,std::size_t>> directions{{cost(line1),0},{cost(line2),1}};
                std::ranges::sort(directions,[&](const auto& a,const auto& b) {
                    if(a.first!=b.first)return a.first<b.first;
                    return moves_first?a.second<b.second:a.second>b.second;
                });
                auto& trials=attempt["directions"]=Json::array();
                for(const auto& [line_error,moving]:directions) {
                    auto& trial=trials.emplace_back(Json{{"moving_lens",moving},{"status","basis_retained"}});
                    try {
                        require(line_error<=tolerance,"Horizontal correction bends an observed line");
                        const auto& map=moving==0?first:second;
                        const auto changed=[&](Ray ray){return cv::norm(map(moving,ray)-prior_map(moving,ray))>1.e-12;};
                        const auto pullback=[&](Ray ray){return capture.camera[moving].t()*map(moving,ray);};
                        const auto topology=mapping_topology(owners,pullback);
                        const auto stage=work/("cluster-"+std::to_string(attempts.size())+"-lens-"+std::to_string(moving));
                        const auto candidate=render_trial(stage,current,capture,owners,gains,prior_map,map,{},changed,true);
                        require(candidate.claims.size()==ledger.size(),"Horizontal correction changed the ownership graph");
                        for(const auto& [edge,old]:ledger) {
                            const auto now=candidate.claims.at(edge).status;
                            require(old.status!=State::aligned||now==State::aligned,"An established transition lost alignment");
                            require(now!=State::displaced||old.status==State::displaced,"Horizontal correction added a measured displacement");
                        }
                        const auto rgba=read_rgba(candidate.directory/"panorama.png",w,h);
                        cv::Mat encoded;
                        cv::cvtColor(cv::Mat(int(h),int(w),CV_8UC4,rgba.get()),encoded,cv::COLOR_RGBA2GRAY);
                        const auto selected=project_native(capture,map);
                        Json proofs=Json::array();
                        std::size_t unknown=0;
                        for(const auto& probe:group) {
                            const auto& claim=ledger.at(probe.edge);
                            const auto now=candidate.claims.at(probe.edge).status;
                            if(now==State::displaced)continue;
                            unknown+=now==State::unmeasured;
                            auto proof=moving==0?replay_reversed(probe.edge,claim,owners,gray,encoded,previous,selected,pullback)
                                                :replay_anchor(probe.edge,claim,owners,gray,encoded,previous,selected,pullback);
                            if(proof.is_null())continue;
                            proof["postwarp_detector"]=direction_state(now);
                            proofs.push_back(std::move(proof));
                        }
                        trial["encoded_replayed"]=proofs.size();
                        if(connected_pass)trial["trial_sha256"]=file_sha256(candidate.directory/"panorama.png");
                        trial["detector_unmeasured"]=unknown;
                        require(proofs.size()>group.size()-proofs.size(),"Most disputed original windows did not replay on the selected PNG");
                        const auto fixed=verify_fixed_windows(stage,current,candidate.directory,owners,capture,prior_map,map);
                        const auto original_png=png_bytes(current/"panorama.png"),new_png=png_bytes(candidate.directory/"panorama.png");
                        const std::array<const RgbImage*,2> images={&capture.image[0],&capture.image[1]};
                        constexpr std::array<std::array<double,2>,4> grids{{{-33.,17.},{17.,-33.},{0.,0.},{33.,-17.}}};
                        Json wide=Json::array();
                        std::size_t before_crossings=0,after_crossings=0,paired_improvement=0;
                        for(std::size_t i=0;i<grids.size();++i) {
                            const SeamNeighbourhoodGrid grid{grids[i][0],grids[i][1],{}};
                            const auto pre=stage/("wide-"+std::to_string(i)+"-prior");
                            const auto post=stage/("wide-"+std::to_string(i)+"-selected");
                            fs::create_directory(pre);
                            fs::create_directory(post);
                            const auto a=review_wide_factory_seams(pre,original_png,owners,images,previous,grid,nullptr);
                            const auto b=review_wide_factory_seams(post,new_png,owners,images,selected,grid,nullptr);
                            wide.push_back({{"before",a.crossing_displaced},{"after",b.crossing_displaced},
                                {"export_unconfirmed_before",a.export_unconfirmed},{"export_unconfirmed_after",b.export_unconfirmed}});
                            trial["wide"]=wide;
                            require(b.crossing_displaced<=a.crossing_displaced&&b.export_displaced<=a.export_displaced,
                                "A held-out encoded neighbourhood added measured displacements");
                            if(connected_pass) {
                                const auto paired=compare_wide_observations(pre,post);
                                paired_improvement+=paired.confirmed_improvements;
                                wide.back()["paired_new_confirmed"]=paired.confirmed_improvements;
                                wide.back()["newly_observed_still_unconfirmed"]=paired.newly_observed_unconfirmed;
                                wide.back()["new_unresolved"]=paired.new_unresolved;
                                trial["wide"]=wide;
                                require(!paired.new_unresolved,"A registered held-out query lost export evidence");
                            } else {
                                require(b.export_unconfirmed<=a.export_unconfirmed,"A held-out encoded neighbourhood regressed");
                            }
                            before_crossings+=a.crossing_displaced;
                            after_crossings+=b.crossing_displaced;
                        }
                        require(connected_pass?paired_improvement>0:after_crossings<before_crossings,
                            "No improvement on independently checked broad windows");
                        Json decision={{"status","selected"},{"scope",connected_pass?"observed_connected_fixed_owners":"observed_horizontal_fixed_owners"},
                            {"basis_sha256",file_sha256(current/"panorama.png")},
                            {"selected_sha256",file_sha256(candidate.directory/"panorama.png")},
                            {"previous_stage",read_json(current/"factory-local-reprojection.json")},
                            {"minimum_oriented_cell_area_ratio",topology},{"changed_rgb",candidate.changed},
                            {"fixed_confirmations",fixed},{"holdouts",holdouts},{"wide",wide},
                            {"supported_transitions",group.size()},{"encoded_replayed",proofs.size()},
                            {"anchors",std::move(proofs)}};
                        publish(output,current,candidate,std::move(decision),connected_pass?"factory-horizontal-basis":"factory-observed-wall-basis");
                        trial["status"]="selected";
                        attempt["status"]="selected";
                        record();
                        if(!connected_pass)refine_factory_observed_horizontal(output,capture,gains,map,down,baseline,true);
                        return;
                    } catch(const std::exception& e){trial["reason"]=e.what();}
                }
                attempt["reason"]="no_direction_passed_export_checks";
            } catch(const std::exception& e){attempt["reason"]=e.what();}
        }
    } catch(const std::exception& e){attempts.push_back({{"status","basis_retained"},{"reason",e.what()}});}
    record();
}
