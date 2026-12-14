// An incomplete baseline is kept unless all previously bound sensor
// coordinates remain usable and the original seam checks survive refitting.
if (projection_enabled && spatial_recovery && available==baseline_available &&
    selected.geometry && selected.covered<selected.mask.size() && !adopted) {
    const auto evidence=logs/"projection-retry";
    fs::create_directories(evidence);
    try {
        auto candidate=recover_equal_area(evidence,frames,fit.cameras,primary_claims,spatial_points);
        const auto assess=[&](bool levelled) {
            std::vector<FisheyeSensor> sensors;
            for (const auto& model:candidate)sensors.push_back(model.sensor());
            const auto project=[&](std::size_t i,Direction3d direction) {
                return nominal(i,direction,candidate[i],sensors[i]);
            };
            auto next=render(work_directory.directory/(levelled?"levelled":"equal-area"),project,candidate,false,nullptr,
                             levelled?CameraRecovery::levelled:CameraRecovery::equal_area);
            const auto owners=read_rgb8(selected.output/"source-map.png");
            const auto w=owners.width,h=owners.height;
            const auto centre=[&](std::size_t p) {
                return equirectangular_direction({double(p%w),double(p/w)},w,h);
            };
            const auto transfer=[&](std::size_t i,Direction3d old)->std::optional<Direction3d> {
                const auto point=baseline(i,old);
                if (!point) return {};
                const auto& camera=candidate[i];
                const auto& image=inputs[i].shape;
                const Point2d working{(point->native.x+.5)*camera.working.width/image.width-.5,
                                      (point->native.y+.5)*camera.working.height/image.height-.5};
                const auto ray=sensors[i].direction(working);
                if (!ray) return {};
                const auto& m=*camera.optical_to_reference;
                const Direction3d world{m[0]*ray->x+m[1]*ray->y+m[2]*ray->z,
                                        m[3]*ray->x+m[4]*ray->y+m[5]*ray->z,
                                        m[6]*ray->x+m[7]*ray->y+m[8]*ray->z};
                if (!project(i,world)) return {};
                return world;
            };
            const auto covered=[&](Direction3d ray){
                const auto point=equirectangular_coordinate(ray,w,h);
                const auto left=std::ptrdiff_t(std::floor(point.x)),top=std::ptrdiff_t(std::floor(point.y));
                for (auto y:{top,top+1})for (auto x:{left,left+1}) {
                    const auto row=std::clamp(y,std::ptrdiff_t(0),std::ptrdiff_t(h-1));
                    const auto col=(x+std::ptrdiff_t(w))%std::ptrdiff_t(w);
                    if(next.mask[std::size_t(row)*w+std::size_t(col)])return true;
                }
                return false;
            };
            std::size_t missing=0,unprojectable=0;
            for(std::size_t p=0;p<selected.mask.size();++p)if(selected.mask[p]){
                const auto owner=owners.pixels[3*p+1];
                const auto direction=owner?transfer(owner-1,centre(p)):std::nullopt;
                if(!direction)++unprojectable;
                else if(!covered(*direction))++missing;
            }
            std::size_t checks=0,failed=0;
            double worst=0.;
            for(const auto& edge:selected.geometry->edges){
                if(edge.measured!=FactoryEdgeStatus::aligned)continue;
                ++checks;
                const auto l=centre(edge.from),r=centre(edge.to);
                const double length=std::hypot(l.x+r.x,l.y+r.y,l.z+r.z);
                const Direction3d mid{(l.x+r.x)/length,(l.y+r.y)/length,(l.z+r.z)/length};
                if(!owners.pixels[3*edge.from+1] || !owners.pixels[3*edge.to+1]){++failed;continue;}
                const auto a=transfer(owners.pixels[3*edge.from+1]-1,mid);
                const auto b=transfer(owners.pixels[3*edge.to+1]-1,mid);
                if(!a||!b){++failed;continue;}
                const auto distance=std::acos(std::clamp(a->x*b->x+a->y*b->y+a->z*b->z,-1.,1.))*2048./(2.*std::numbers::pi);
                worst=std::max(worst,distance);
                failed+=!(distance<=2.); // fixed 2048-grid seam acceptance
            }
            const auto describe=[&](const Rendered& img,std::size_t count) {
                double sum=0.;
                for (std::size_t j=0;j<h;++j) {
                    const auto begin=img.mask.data()+j*w;
                    sum+=std::count(begin,begin+w,255)*
                        (std::cos(j*std::numbers::pi/h)-std::cos((j+1)*std::numbers::pi/h));
                }
                return projection_retry::Raster{count,img.covered,img.geometry->displaced+img.extra_displaced,
                    img.geometry->aligned,img.colour,sum/(2.*w),img.verified_horizon};
            };
            const auto before=describe(selected,available);
            const auto after=describe(next,acquired_count(candidate));
            const auto reason=projection_retry::rejection(before,after,inputs.size(),missing+unprojectable,failed);
            std::ofstream record(evidence/(levelled?"levelled-selection.csv":"selection.csv"));
            record<<std::setprecision(17)
                  <<"status,old_sources,new_sources,old_coverage,new_coverage,unprojectable,uncovered,old_checks,failed,worst_px2048,"
                    "old_displaced,new_displaced,old_conflicts,new_conflicts\n"
                  <<(reason?reason:"selected")<<','<<before.cameras<<','<<after.cameras<<','
                  <<before.solid_angle<<','<<after.solid_angle<<','<<unprojectable<<','<<missing<<','
                  <<checks<<','<<failed<<','<<worst<<','<<before.displaced<<','<<after.displaced
                  <<','<<before.colour<<','<<after.colour<<'\n';
            finish(record);
            if(!reason){
                fs::rename(selected.output,evidence/"before");
                selected=std::move(next);
                available=after.cameras;
                if(source_problems)source_problems->clear();
            }
            return reason && std::string_view(reason)=="colour_regression";
        };
        // One independent retry when the lens and the observations are
        // supported but sampling at the poles increased colour jumps.
        // Use the cameras' consensus down as the raster axis; do not
        // search angles, change thresholds or claim a verified horizon.
        if(!candidate.empty() && assess(false)) {
            if(const auto direction=camera_down_hint(candidate)){
                const cv::Vec3d down{direction->x,direction->y,direction->z};
                const auto axis=down.cross(cv::Vec3d{0,1,0});
                if(cv::norm(axis)>1.e-10) {
                    const auto angle=std::atan2(cv::norm(axis),down[1]);
                    cv::Matx33d level;cv::Rodrigues(cv::normalize(axis)*angle,level);
                    for(auto& camera:candidate) {
                        auto& pose=*camera.optical_to_reference;
                        const cv::Matx33d rotated=level*cv::Matx33d(pose.data());
                        std::copy_n(rotated.val,9,pose.begin());
                    }
                    write_render_poses(evidence/"levelled-cameras.csv",candidate);
                    assess(true);
                }
            }
        }
    } catch (const std::exception& e) {
        std::ofstream refusal(evidence/"failure.txt");
        refusal<<e.what()<<'\n';
        finish(refusal);
    }
}
