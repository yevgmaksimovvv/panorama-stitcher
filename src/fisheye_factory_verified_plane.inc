struct PlaneObservation {
    Ray first,second;
    bool displaced;
};

struct PlaneCorrespondences {
    std::vector<PlaneObservation> usable;
    std::size_t ambiguous_observations=0,ambiguous_pairs=0;
};

PlaneCorrespondences reject_ambiguous_plane_observations(std::span<const PlaneObservation> observations) {
    // The existing reciprocal match permits one angular pixel of round-trip
    // uncertainty. A target separation above twice the alignment tolerance
    // cannot describe one correspondence at the required accuracy.
    const auto near=std::pow(2.*std::sin(step*.5),2.);
    const auto incompatible=std::pow(2.*std::sin(tolerance*step),2.);
    std::vector<bool> rejected(observations.size());
    PlaneCorrespondences result;
    for(std::size_t i=0;i<observations.size();++i)for(std::size_t j=i+1;j<observations.size();++j) {
        const auto first=observations[i].first-observations[j].first;
        const auto second=observations[i].second-observations[j].second;
        const auto a=first.dot(first),b=second.dot(second);
        if((a<=near&&b>incompatible)||(b<=near&&a>incompatible)) {
            rejected[i]=true;
            rejected[j]=true;
            ++result.ambiguous_pairs;
        }
    }
    result.usable.reserve(observations.size());
    for(std::size_t i=0;i<observations.size();++i) {
        if(rejected[i])++result.ambiguous_observations;
        else result.usable.push_back(observations[i]);
    }
    return result;
}

using FeaturePair=std::pair<cv::Point,cv::Point>;

bool confirm_feature_halves(std::span<const FeaturePair> matches,int divider) {
    for(const bool lower:{false,true}) {
        std::vector<cv::Point2f> first,second;
        std::vector<FeaturePair> heldout;
        for(const auto& [a,b]:matches) {
            if((a.y>=divider)==lower) {first.emplace_back(a);second.emplace_back(b);}
            else heldout.emplace_back(a,b);
        }
        if(first.size()<3||heldout.size()<3)return false;
        cv::Mat inliers;
        const auto matrix=cv::estimateAffinePartial2D(first,second,inliers,cv::RANSAC,tolerance);
        if(matrix.empty()||cv::countNonZero(inliers)<3)return false;
        const cv::Matx23d model(matrix.ptr<double>());
        std::vector<double> errors;
        for(const auto& [a,b]:heldout) {
            const auto v=model*Ray(a.x,a.y,1.);
            errors.push_back(cv::norm(cv::Point2d(v[0],v[1])-cv::Point2d(b)));
        }
        std::ranges::sort(errors);
        if(errors[std::min(errors.size()-1,errors.size()*95/100)]>tolerance)return false;
    }
    return true;
}

std::vector<PlaneObservation> collect_plane_observations(const Ledger& before,const RgbImage& owners,
        const std::array<cv::Mat,2>& gray,const cv::Mat& encoded,const SeamSourceProjection& project) {
    constexpr int side=97,half=side/2;
    constexpr export_review::CorrelationWindow standard{10,8,.85,.03},wider{15,8,.85,.03};
    const cv::Point offset(half,half);
    std::set<std::array<int,4>> unique;
    std::vector<PlaneObservation> result;
    std::size_t controls=0;
    for(const auto& [edge,state]:before) {
        if(state.status==State::unmeasured)continue;
        if(state.status==State::aligned&&(controls++%7)!=0)continue;
        const auto origin=centre(edge,owners);
        const auto witnesses=recover_factory_windows(gray,origin,project,state.kind,state.status);
        if(witnesses.empty())continue;
        const Chart chart(origin,witnesses.front().angle);
        const auto images=project_anchor(chart,gray,encoded,project,side);
        cv::Mat wide_support;
        cv::erode(images.safe,wide_support,cv::Mat::ones(11,11,CV_8U),{},1,cv::BORDER_CONSTANT,cv::Scalar(0));
        std::vector<FeaturePair> points;
        for(std::size_t f=0;f<2;++f) {
            std::vector<cv::Point2f> corners;
            cv::goodFeaturesToTrack(images.gray[f],corners,24,.01,8.,wide_support,5,false);
            for(const auto& corner:corners) {
                const cv::Point at(cvRound(corner.x),cvRound(corner.y));
                const auto a=export_review::reciprocal_match(images.gray[f],images.gray[1-f],images.safe,at,standard);
                const auto b=export_review::reciprocal_match(images.gray[f],images.gray[1-f],wide_support,at,wider);
                if(!a||!b||cv::norm(*a-*b)>1.)continue;
                const FeaturePair found=f?FeaturePair{*b,at}:FeaturePair{at,*b};
                if(std::ranges::any_of(points,[&](const auto& old){return cv::norm(old.first-found.first)<2.;}))continue;
                points.push_back(found);
            }
        }
        if(!confirm_feature_halves(points,half))continue;
        for(const auto& [a,b]:points) {
            const auto first=chart.ray(cv::Point2d(a-offset)),second=chart.ray(cv::Point2d(b-offset));
            const auto pa=project(0,first),pb=project(1,second);
            if(!pa||!pb)continue;
            const std::array key{cvRound(10.*pa->x),cvRound(10.*pa->y),cvRound(10.*pb->x),cvRound(10.*pb->y)};
            if(unique.insert(key).second)result.push_back({first,second,state.status==State::displaced});
        }
    }
    return result;
}

struct VerifiedPlane {
    Chart chart;
    cv::Matx23d motion;
    std::vector<Ray> sites;

    Ray map(Ray at) const {
        const auto point=chart.coordinate(at);
        const auto p=motion*Ray(point.x,point.y,1.);
        return chart.ray({p[0],p[1]});
    }
};

constexpr double plane_support=(radius+window_offset)*step;

std::optional<VerifiedPlane> estimate_verified_plane(std::span<const PlaneObservation* const> group,int excluded) {
    Ray centre{};
    for(const auto* item:group)if(excluded<0)centre+=item->first;
    const auto fold=[](Ray a) {
        const auto longitude=std::atan2(a[1],a[0]),latitude=std::asin(std::clamp(a[2],-1.,1.));
        const int tile=int(std::floor((longitude+std::numbers::pi)/plane_support))+
                       int(std::floor((latitude+std::numbers::pi/2.)/plane_support));
        return tile%2;
    };
    if(excluded>=0)for(const auto* item:group)if(fold(item->first)!=excluded)centre+=item->first;
    if(cv::norm(centre)<=0.)return {};
    const Chart chart(cv::normalize(centre));
    std::vector<cv::Point2d> from,to;
    std::vector<Ray> sites;
    for(const auto* item:group) {
        if(excluded>=0&&fold(item->first)==excluded)continue;
        if(item->first.dot(chart.front)<.6||item->second.dot(chart.front)<.6)return {};
        from.push_back(chart.coordinate(item->first));
        to.push_back(chart.coordinate(item->second));
        sites.push_back(item->first);
    }
    if(from.size()<8)return {};
    cv::Mat inliers;
    const auto matrix=cv::estimateAffinePartial2D(from,to,inliers,cv::RANSAC,tolerance);
    if(matrix.empty()||cv::countNonZero(inliers)!=int(from.size()))return {};
    VerifiedPlane result{chart,cv::Matx23d(matrix.ptr<double>()),std::move(sites)};
    if(excluded<0)return result;
    std::size_t checked=0;
    for(const auto* item:group)if(fold(item->first)==excluded) {
        if(item->first.dot(chart.front)<.6||angular_error(result.map(item->first),item->second)>tolerance)return {};
        ++checked;
    }
    return checked>=8?std::optional(std::move(result)):std::nullopt;
}

std::vector<VerifiedPlane> split_verified_planes(std::span<const PlaneObservation> data) {
    std::vector<std::uint8_t> seen(data.size());
    std::vector<VerifiedPlane> planes;
    const auto minimum_dot=std::cos(2.*plane_support);
    for(std::size_t start=0;start<data.size();++start) {
        if(seen[start])continue;
        seen[start]=1;
        std::vector<const PlaneObservation*> group{&data[start]};
        for(std::size_t j=0;j<group.size();++j)for(std::size_t k=0;k<data.size();++k) {
            if(seen[k]||group[j]->first.dot(data[k].first)<minimum_dot)continue;
            seen[k]=1;
            group.push_back(&data[k]);
        }
        if(group.size()<16||!std::ranges::all_of(group,[](const auto* row){return row->displaced;}))continue;
        if(!estimate_verified_plane(group,0)||!estimate_verified_plane(group,1))continue;
        if(auto accepted=estimate_verified_plane(group,-1))planes.push_back(std::move(*accepted));
    }
    return planes;
}

struct MeridianField {
    static constexpr int columns=256,rows=129;
    static constexpr double spacing=2.*std::numbers::pi/columns;
    std::array<std::array<double,rows>,columns> delta{};
    static std::array<double,2> grid(Ray r) {
        const auto longitude=std::atan2(r[1],r[0]),latitude=std::asin(std::clamp(r[2],-1.,1.));
        return {(longitude+std::numbers::pi)/spacing,(latitude+std::numbers::pi/2.)/spacing};
    }
    Ray apply(Ray r) const {
        const auto [x,y]=grid(r);
        const int col=int(std::floor(x)),row=std::clamp(int(y),0,rows-2);
        const auto interpolate=[&](int i){return std::lerp(delta[i%columns][row],delta[i%columns][row+1],y-row);};
        const auto move=std::lerp(interpolate(col),interpolate(col+1),x-col);
        if(move==0.)return r;
        const auto latitude=move+std::asin(std::clamp(r[2],-1.,1.)),longitude=std::atan2(r[1],r[0]);
        return {std::cos(latitude)*std::cos(longitude),std::cos(latitude)*std::sin(longitude),std::sin(latitude)};
    }
    Json evidence() const {
        auto nodes=Json::array();
        for(int x=0;x<columns;++x)for(int y=1;y<rows-1;++y) {
            if(delta[x][y]!=0.)nodes.push_back({x,y,delta[x][y]});
        }
        return {{"columns",columns},{"rows",rows},{"latitude_deltas_rad",nodes}};
    }
    double slope() const {
        double smallest=1.;
        for(const auto& col:delta)for(int y=1;y<rows;++y)
            smallest=std::min(smallest,1.+(col[y]-col[y-1])/spacing);
        return smallest;
    }
    void discard(Ray r) {
        const auto [x,y]=grid(r);
        const int col=int(std::floor(x)),row=std::clamp(int(y),0,rows-2);
        for(const int c:{col%columns,(col+1)%columns})for(const int r:{row,row+1})delta[c][r]=0.;
    }
};

MeridianField plane_field(std::span<const VerifiedPlane> planes) {
    MeridianField field;
    constexpr auto spacing=MeridianField::spacing;
    for(int col=0;col<MeridianField::columns;++col) {
        const auto longitude=col*spacing-std::numbers::pi;
        for(int row=1;row<MeridianField::rows-1;++row) {
            const auto latitude=row*spacing-std::numbers::pi/2.;
            const Ray ray{std::cos(longitude)*std::cos(latitude),std::sin(longitude)*std::cos(latitude),std::sin(latitude)};
            for(const auto& plane:planes) {
                double nearest=-1.;
                for(const auto& site:plane.sites)nearest=std::max(nearest,site.dot(ray));
                if(nearest<std::cos(plane_support)||ray.dot(plane.chart.front)<.6)continue;
                const auto t=std::clamp(2.*std::acos(std::clamp(nearest,-1.,1.))/plane_support-1.,0.,1.);
                const auto lift=std::asin(std::clamp(plane.map(ray)[2],-1.,1.))-latitude;
                field.delta[col][row]+=(1.-t*t*(3.-2.*t))*lift;
            }
        }
    }
    return field;
}

Json verify_reprojection_samples(const Ledger& before,const Ledger& selected,const RgbImage& owners,
        const std::array<cv::Mat,2>& gray,const SeamSourceProjection& prior,const SeamSourceProjection& after,
        const MeridianField& field) {
    const auto move=[&](Ray r){return field.apply(r);};
    require(before.size()==selected.size(),"Meridian correction changed source ownership");
    auto evidence=Json::array();
    std::size_t improved=0;
    for(const auto& [edge,state]:before) {
        const auto next=selected.at(edge);
        require(state.status!=State::aligned||next.status==State::aligned,"Meridian correction lost measured alignment");
        const auto revised=state.status==State::unmeasured;
        if(revised&&next.status!=State::displaced)continue;
        if(!revised&&state.status!=State::displaced)continue;
        const auto mid=centre(edge,owners);
        if(state.status==next.status) {
            const Chart chart(mid);
            constexpr auto margin=radius+window_offset+8.;
            bool relevant=false;
            for(const auto x:{-margin,0.,margin})for(const auto y:{-margin,0.,margin}) {
                const auto ray=chart.ray({x,y});
                relevant|=ray!=move(ray);
            }
            if(!relevant)continue;
        }
        const auto proof=revised?next:state;
        const auto candidates=recover_factory_windows(gray,mid,revised?after:prior,proof.kind,proof.status);
        require(!candidates.empty(),"Meridian correction cannot reproduce a native reference");
        auto windows=Json::array();
        for(const auto& source:candidates) {
            const Chart chart(mid,source.angle);
            const std::array shifts{source.first_shift,source.second_shift};
            for(std::size_t i=0;i<shifts.size();++i) {
                const cv::Point2d at{0.,i==0?-window_offset:window_offset};
                const auto a=chart.ray(at),measured=chart.ray(at+shifts[i]);
                const auto other=revised?std::optional<Ray>(move(measured)):inverse(measured,move);
                require(other.has_value(),"Meridian correction failed to invert a native reference");
                const auto old2=revised?*other:measured,new2=revised?measured:*other;
                const auto x=prior(1,old2),y=after(1,new2);
                require(x&&y&&cv::norm(*x-*y)<.01,"Meridian control did not retain the same native measurement");
                const auto original=angular_error(a,old2),candidate=angular_error(a,new2);
                require(candidate<=original+.001,"Meridian correction worsened a fixed native match");
                improved+=candidate+.001<original;
                windows.push_back({{"before_px",original},{"after_px",candidate},{"native_pixel_difference",cv::norm(*x-*y)}});
            }
        }
        evidence.push_back({{"edge",{edge.first,edge.second}},{"previous",direction_state(state.status)},
            {"selected",direction_state(next.status)},{"windows",windows}});
    }
    require(improved>0,"Meridian correction did not improve a measurable native match");
    return {{"improved_windows",improved},{"edges",evidence}};
}

struct VerifiedMeridian {
    Rendered rendered;
    MeridianField field;
    Json evidence;
};

VerifiedMeridian refine_verified_meridians(const fs::path& work,const fs::path& original,const FactoryCapture& capture,
        const FactoryRingAlignment& alignment,std::span<const std::array<double,3>> gains) {
    const auto owners=read_rgb8(original/"source-map.png");
    const auto before=read_ledger(original);
    const auto gray=native_gray(capture);
    const auto rgba=read_rgba(original/"panorama.png",owners.width,owners.height);
    cv::Mat encoded;
    cv::cvtColor(cv::Mat(int(owners.height),int(owners.width),CV_8UC4,rgba.get()),encoded,cv::COLOR_RGBA2GRAY);
    const FactoryRayMap base=[&](std::size_t f,Ray ray){return alignment.camera_ray(capture,f,ray);};
    const auto prior=project_native(capture,base);
    const auto observations=collect_plane_observations(before,owners,gray,encoded,prior);
    const auto consistent=reject_ambiguous_plane_observations(observations);
    const auto planes=split_verified_planes(consistent.usable);
    Json match_identity={{"observations",observations.size()},{"usable",consistent.usable.size()},
        {"ambiguous_observations",consistent.ambiguous_observations},{"ambiguous_pairs",consistent.ambiguous_pairs}};
    write_json(work/"native-match-identity.json",match_identity);
    require(!planes.empty(),"No independently confirmed local plane");
    auto field=plane_field(planes);
    std::vector<std::size_t> plane_supports;
    for(const auto& plane:planes)plane_supports.push_back(plane.sites.size());
    Json attempts=Json::array();
    const FactoryRayMap selected=[&](std::size_t f,Ray ray){return base(f,f?field.apply(ray):ray);};
    const auto support=[&](Ray ray){return field.apply(ray)!=ray;};
    for(int attempt=0;attempt<2;++attempt) {
        const auto minimum=field.slope();
        require(minimum>0.,"Local meridian would fold the sphere");
        const auto directory=work/(attempt?"verified-plane-trimmed":"verified-plane");
        std::optional<Rendered> candidate;
        try {
            candidate=render_trial(directory,original,capture,owners,gains,base,selected,{},support);
        } catch(const std::exception&) {
            const auto refused=directory/"colour-refusal.json";
            if(attempt||!fs::is_regular_file(refused))throw;
            const auto report=read_json(refused);
            attempts.push_back(report);
            for(const auto& entry:report.at("refused_edges")) {
                const auto endpoints=entry.at("edge").get<std::array<std::size_t,2>>();
                for(const auto at:endpoints)field.discard(direction(at,owners.width,owners.height));
            }
            continue;
        }
        const auto final=project_native(capture,selected);
        auto geometry=verify_reprojection_samples(before,candidate->claims,owners,gray,prior,final,field);
        const auto confirmed=verify_fixed_windows(work,original,candidate->directory,owners,capture,base,selected);
        return {std::move(*candidate),std::move(field),{{"status","selected"},{"scope","verified_local_meridian"},
            {"plane_observation_counts",plane_supports},{"minimum_meridian_slope",minimum},{"fixed_confirmations",confirmed},
            {"geometry_replay",std::move(geometry)},{"first_colour_refusals",attempts},
            {"native_match_identity",match_identity}}};
    }
    throw std::runtime_error("Meridian colour correction did not converge");
}
