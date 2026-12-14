// Run on a completed measured layer before any donor search or synthesis.
// This second fit never substitutes the result of a viewer-side image warp.
if (!loop_matcher.empty() && stage_visibility && selected.geometry && !fit.rectilinear &&
    !pair_profile && !spatial_recovery && fit.rectilinear_candidate.empty() &&
    inputs.size()>=3 && selected.covered<selected.mask.size() &&
    std::ranges::all_of(cameras,[](const auto& c){return c.aperture_measured && c.aperture.circle;})) {
    using Json=nlohmann::json;
    const auto evidence=logs/"loop-closure";
    fs::create_directory(evidence);
    Json audit={{"schema","panorama-cycle-v1"},{"selected",false},{"new_verified_edge",false},
                {"model_sha256",file_sha256(loop_matcher)},{"pairs",Json::array()}};
    const auto match=[&](std::size_t a,std::size_t b) {
        using namespace profile_pair;
        std::array<Photo,2> pair;
        PairFit seed{};
        Matrix pose[2];
        const std::array<std::size_t,2> ids{a,b};
        for (std::size_t j=0;j<2;++j) {
            const auto i=ids[j];
            const auto& m=fit.cameras[i];
            const auto& w=frames[i];
            const auto& source=inputs[i];
            const auto nx=double(source.shape.width)/w.width,ny=double(source.shape.height)/w.height;
            const auto scale=std::min(w.width,w.height);
            pose[j]=Matrix(m.optical_to_reference->data());
            seed.lenses[j]={.5*source.shape.width-.5+m.centre.x*scale*nx,
                            .5*source.shape.height-.5+m.centre.y*scale*ny,
                            m.focal*scale*nx,m.focal*scale*ny,m.cubic,m.quintic};
            pair[j].source={source.file,source.sha256,source.shape,w,*cameras[i].aperture.circle};
            const auto buffer=streamed?read_bound(i):RgbImage{};
            const auto& image=streamed?buffer:source.resident;
            cv::Mat rgb(int(image.height),int(image.width),CV_8UC3,
                        const_cast<std::uint8_t*>(image.pixels.data()));
            cv::cvtColor(rgb,pair[j].bgr,cv::COLOR_RGB2BGR);
        }
        seed.rotation=pose[1].t()*pose[0];
        Json record;
        const auto pts=rectified_matches(loop_matcher,pair,seed,record);
        std::ofstream store(evidence/(std::to_string(a)+"-"+std::to_string(b)+".json"));
        store<<record;finish(store);
        const auto working=[&](cv::Point2d p,std::size_t i){
            return Point2d{(p.x+.5)*frames[i].width/inputs[i].shape.width-.5,
                           (p.y+.5)*frames[i].height/inputs[i].shape.height-.5};
        };
        std::vector<loop_guard::Match> extra;
        for (const auto& q:pts) {
            if (!cameras[a].aperture.contains_interpolation_taps({q.a.x,q.a.y}) ||
                !cameras[b].aperture.contains_interpolation_taps({q.b.x,q.b.y})) continue;
            // profile_pair::rectified_matches marks classical SIFT as 2, learned as 1.
            extra.push_back({{a,b,{working(q.a,a),working(q.b,b)},1.},q.score==2.});
        }
        return extra;
    };
    const auto stats=[&](const Rendered& view){
        loop_guard::Observations value;
        value.opaque=view.covered;
        value.horizon=view.verified_horizon;
        value.conflicts=view.colour;
        value.displaced=view.geometry->displaced+view.extra_displaced;
        value.unmeasured=view.geometry->unmeasured-view.extra_measured;
        const auto h=sphere_width/2;
        for (std::size_t y=0;y<h;++y) {
            const auto row=view.mask.begin()+y*sphere_width;
            value.solid_angle+=std::count(row,row+sphere_width,255)*
                std::sin((y+.5)*std::numbers::pi/h);
        }
        value.solid_angle*=std::sin(std::numbers::pi/(2*h))/sphere_width;
        return value;
    };
    const auto describe=[](const loop_guard::Observations& x){
        return Json{{"opaque",x.opaque},{"solid_angle_pct",100.*x.solid_angle},
                    {"colour_conflicts",x.conflicts},{"displaced",x.displaced},
                    {"unmeasured",x.unmeasured},{"measured_horizon",x.horizon}};
    };
    audit["baseline"]=describe(stats(selected));
    std::optional<Rendered> candidate;
    std::vector<MixedOpticsCamera> revised;
    std::vector<FisheyeSensor> sensors;
    bool promote=false;
    try {
        revised=loop_guard::proposal(evidence/"candidate",frames,primary_claims,fit.cameras,match,audit);
        if (!revised.empty()) {
            for (const auto& model:revised) sensors.push_back(model.sensor());
            const auto project=[&](std::size_t i,Direction3d ray){
                return nominal(i,ray,revised[i],sensors[i]);
            };
            candidate.emplace(render(work_directory.directory/"cycle",project,revised,false,nullptr,CameraRecovery::none,true));
            const auto& view=*candidate;
            const auto w=sphere_width,h=w/2;
            std::size_t lost=0,unprojectable=0,rim=0;
            const auto owners=read_rgb8(selected.output/"source-map.png");
            auto disagreement=owners;
            std::ranges::fill(disagreement.pixels,0);
            // Factor out one common rotation. A changed global heading by
            // itself must never be reported as a calibration disagreement.
            cv::Matx33d sum=cv::Matx33d::zeros();
            for (std::size_t i=0;i<revised.size();++i)
                sum+=cv::Matx33d(revised[i].optical_to_reference->data())*
                     cv::Matx33d(fit.cameras[i].optical_to_reference->data()).t();
            const cv::SVD svd{cv::Mat(sum)};
            cv::Matx33d u(svd.u.ptr<double>()),vt(svd.vt.ptr<double>());
            auto sign=cv::Matx33d::eye();
            if (cv::determinant(u*vt)<0.) sign(2,2)=-1.;
            const auto gauge=u*sign*vt;
            const double tolerance=4.*std::numbers::pi/w;
            std::size_t disputed=0;
            // Compare the same physical sensor coordinates, not two pixels
            // sharing an ERP address in different calibration frames.
            for (std::size_t p=0;p<selected.mask.size();++p) {
                if (!selected.mask[p]) continue;
                const auto f=std::size_t(owners.pixels[3*p+1])-1;
                if (f>=revised.size()) {++unprojectable;continue;}
                const auto world=equirectangular_direction({double(p%w),double(p/w)},w,h);
                const auto sample=baseline(f,world);
                if (!sample) {++unprojectable;continue;}
                const auto& grid=frames[f];
                const auto& original=inputs[f].shape;
                const auto local=sensors[f].direction({(sample->native.x+.5)*grid.width/original.width-.5,
                                                       (sample->native.y+.5)*grid.height/original.height-.5});
                if (!local) {++unprojectable;continue;}
                const auto& m=*revised[f].optical_to_reference;
                const Direction3d ray{m[0]*local->x+m[1]*local->y+m[2]*local->z,
                                      m[3]*local->x+m[4]*local->y+m[5]*local->z,
                                      m[6]*local->x+m[7]*local->y+m[8]*local->z};
                const auto aligned=gauge*cv::Vec3d(world.x,world.y,world.z);
                if (aligned.dot(cv::Vec3d(ray.x,ray.y,ray.z))<std::cos(tolerance)) {
                    std::fill_n(disagreement.pixels.data()+3*p,3,255);
                    ++disputed;
                }
                const auto uv=equirectangular_coordinate(ray,w,h);
                const auto x=long(std::floor(uv.x+.5)),y=std::clamp(long(std::floor(uv.y+.5)),0L,long(h)-1);
                const auto valid=[&](long xx,long yy){
                    if (yy<0 || yy>=long(h)) {
                        xx+=long(w/2);
                        yy=std::clamp(yy,0L,long(h)-1);
                    }
                    return view.mask[yy*long(w)+(xx+long(w))%long(w)]==255;
                };
                if (valid(x,y)) continue;
                bool adjacent=false;
                for (int dy=-1;dy<=1;++dy)
                    for (int dx=-1;dx<=1;++dx) adjacent|=valid(x+dx,y+dy);
                if (adjacent) ++rim;
                else ++lost;
            }
            auto now=stats(view);
            audit["candidate"]=describe(now);
            audit["within_one_cell_of_coverage"]=rim;
            audit["lost_beyond_one_cell"]=lost;
            audit["unprojectable"]=unprojectable;
            const char* rejection=loop_guard::rejection(stats(selected),now,lost,unprojectable);
            if (projection_retry_requested && rejection &&
                (std::string_view(rejection)=="increased_colour_conflicts" ||
                 std::string_view(rejection)=="additional_unmeasured_seams")) {
                // A failed colour/seam test is not a camera failure. Freeze
                // the proposed rays and retry only their source selection.
                audit["first_composition"]={{"measurements",describe(now)},{"status",rejection}};
                try {
                    auto protected_view=render(work_directory.directory/"cycle-guarded",project,revised,
                                               false,nullptr,CameraRecovery::none,true,true);
                    const auto proposed=stats(protected_view);
                    const auto blocked=loop_guard::rejection(stats(selected),proposed,lost,unprojectable);
                    audit["guarded_composition"]={{"measurements",describe(proposed)},
                        {"status",blocked?blocked:"accepted"},{"same_mask",protected_view.mask==view.mask}};
                    if(!blocked && protected_view.mask==view.mask) {
                        now=proposed;
                        candidate=std::move(protected_view);
                        rejection=nullptr;
                        audit["candidate"]=describe(now);
                    }
                } catch(const std::exception& e) {
                    audit["guarded_composition"]={{"status","retry_failed"},{"reason",e.what()}};
                }
            }
            audit["status"]=rejection?rejection:"accepted";
            promote=!rejection;
            if (!promote && disputed) {
                const auto path=selected.output/"loop-disagreement.png";
                write_rgb_png(path,disagreement);
                audit["disagreement"]={{"mask","loop-disagreement.png"},{"sha256",file_sha256(path)},
                    {"pixels",disputed},{"angular_threshold_deg",720./w},
                    {"meaning","different bearings for the same measured source sample; not missing or synthetic"}};
            }
        }
    } catch (const std::exception& error) {
        audit["status"]="loop_check_failed";
        audit["error"]=error.what();
    }
    if (promote) {
        fs::rename(logs/"calibration",evidence/"baseline");
        fs::rename(evidence/"candidate",logs/"calibration");
        selected=std::move(*candidate);
        fit.cameras=std::move(revised);
        fit.individual_centres=true;
        for (std::size_t i=0;i<cameras.size();++i) cameras[i].rays=sensors[i];
        audit["selected"]=true;
    }
    audit["ambiguous"]=!promote && audit.at("new_verified_edge").get<bool>();
    audit["image_sha256"]=file_sha256(selected.output/"panorama.png");
    audit["cameras_sha256"]=file_sha256(logs/"calibration/cameras.csv");
    audit["source_legend_sha256"]=file_sha256(logs/"sources.csv");
    std::ofstream record(selected.output/"loop-closure.json");
    record<<audit.dump(2)<<'\n';finish(record);
    auto path=selected.output/"export-report.json";
    std::ifstream in(path);
    auto native=Json::parse(in);in.close();
    native["loop_closure"]={{"report","loop-closure.json"},
                           {"sha256",file_sha256(selected.output/"loop-closure.json")}};
    std::ofstream receipt(path);receipt<<native.dump()<<'\n';finish(receipt);
}
