// Probe the measured rim of a real gap before proposing any new floor fit.
constexpr std::size_t gap_chart_width=769;
constexpr double gap_chart_span=(gap_chart_width-1)*.5;
constexpr int gap_patch_radius=8,gap_search_radius=8;
constexpr int gap_search_side=2*gap_search_radius+1;
using GapDescriptor=std::array<double,81>;
using GapScores=std::array<double,gap_search_side*gap_search_side>;

std::vector<float> smooth_ground_chart(std::span<const float> chart) {
    constexpr int side=gap_chart_width;
    const auto filter=[](std::span<const float> input,int stride) {
        std::vector<float> result(input.size(),-1);
        for (int y=2;y<side-2;++y)
            for (int x=2;x<side-2;++x) {
                const auto p=y*side+x;
                const std::array a{input[p-2*stride],input[p-stride],input[p],input[p+stride],input[p+2*stride]};
                if (*std::ranges::min_element(a)>=0)
                    result[p]=(a[0]+4*a[1]+6*a[2]+4*a[3]+a[4])/16;
            }
        return result;
    };
    return filter(filter(chart,1),side);
}

std::optional<GapDescriptor> gap_descriptor(std::span<const float> chart,Point2d p,double minimum_stddev,
                                             std::string_view *reason=nullptr) {
    const int x=int(p.x),y=int(p.y),w=int(gap_chart_width);
    if (x<gap_patch_radius || y<gap_patch_radius || x+gap_patch_radius>=w || y+gap_patch_radius>=w) {
        if (reason) *reason="source_chart_window_outside";
        return {};
    }
    GapDescriptor descriptor{};
    std::size_t i=0;
    double sum=0,square=0;
    for (int dy=-gap_patch_radius;dy<=gap_patch_radius;dy+=2)
        for (int dx=-gap_patch_radius;dx<=gap_patch_radius;dx+=2) {
            const auto sample=chart[(y+dy)*w+x+dx];
            if (sample<0) {
                if (reason) *reason="incomplete_source_window";
                return {};
            }
            descriptor[i++]=sample;
            sum+=sample;
            square+=double(sample)*sample;
        }
    const auto variance=square-sum*sum/i;
    if (variance<=i*minimum_stddev*minimum_stddev) {
        if (reason) *reason="low_texture_source_window";
        return {};
    }
    const auto norm=std::sqrt(variance),mean=sum/i;
    for (auto &v:descriptor)
        v=(v-mean)/norm;
    return descriptor;
}

GapScores score_gap_chart(const GapDescriptor &source,std::span<const float> target,
                          Point2d predicted,const NativeImageGeometryConfig &config) {
    GapScores scores{};
    std::size_t i=0;
    for (int y=-gap_search_radius;y<=gap_search_radius;++y)
        for (int x=-gap_search_radius;x<=gap_search_radius;++x) {
            double error=std::numeric_limits<double>::infinity();
            if (const auto descriptor=gap_descriptor(target,{predicted.x+x,predicted.y+y},config.minimum_stddev)) {
                error=0;
                for (std::size_t j=0;j<source.size();++j) {
                    const auto delta=source[j]-(*descriptor)[j];
                    error+=delta*delta;
                }
            }
            scores[i++]=error;
        }
    return scores;
}
Point2d gap_displacement(std::size_t candidate) {
    return {double(int(candidate%gap_search_side)-gap_search_radius),
            double(int(candidate/gap_search_side)-gap_search_radius)};
}
double chip_distance(Point2d a,Point2d b) {
    return std::max(std::abs(a.x-b.x),std::abs(a.y-b.y));
}
Point2d refine_gap_minimum(const GapScores &scores,Point2d integer) {
    const auto ix=int(integer.x)+gap_search_radius,iy=int(integer.y)+gap_search_radius;
    if (ix<=0 || iy<=0 || ix+1>=gap_search_side || iy+1>=gap_search_side)
        return integer;
    const auto p=iy*gap_search_side+ix;
    const auto at=[&](int x,int y){return scores[p+y*gap_search_side+x];};
    const auto dx=.5*(at(1,0)-at(-1,0)),dy=.5*(at(0,1)-at(0,-1));
    const auto xx=at(1,0)+at(-1,0)-2*at(0,0),yy=at(0,1)+at(0,-1)-2*at(0,0);
    const auto xy=.25*(at(1,1)-at(1,-1)-at(-1,1)+at(-1,-1));
    const auto det=xx*yy-xy*xy;
    if (!(std::isfinite(det) && det>0 && xx>0))
        return integer;
    const Point2d correction{(xy*dy-yy*dx)/det,(xy*dx-xx*dy)/det};
    return chip_distance(correction,{})<=1 ? Point2d{integer.x+correction.x,integer.y+correction.y}:integer;
}
template<class Projection>
RawLineWindow gap_original_window(Point2d centre,int radius,const Projection &projection) {
    RawLineWindow window;
    for (int y=-radius;y<=radius;++y)
        for (int x=-radius;x<=radius;++x)
            if (const auto p=projection({centre.x+x,centre.y+y}))
                window.add(*p);
    return window;
}
std::optional<Point2d> best_gap_displacement(const GapScores &scores,const NativeImageGeometryConfig &config,
                                             std::string_view *reason=nullptr) {
    const auto best=std::ranges::min_element(scores);
    const auto shift=gap_displacement(best-scores.begin());
    if (!std::isfinite(*best)) {if(reason)*reason="no_complete_target_window";return {};}
    if (*best>config.maximum_patch_distance*config.maximum_patch_distance) {if(reason)*reason="patch_distance_exceeded";return {};}
    if (chip_distance(shift,{})==gap_search_radius) {if(reason)*reason="at_search_limit";return {};}
    double other=std::numeric_limits<double>::infinity();
    for (std::size_t i=0;i<scores.size();++i)
        if (chip_distance(gap_displacement(i),shift)>=3)
            other=std::min(other,scores[i]);
    if (!std::isfinite(other) || *best>=other*config.uniqueness_ratio*config.uniqueness_ratio) {
        if(reason)*reason="ambiguous_or_unmeasured_alternative";return {};
    }
    return shift;
}
std::optional<Point2d> search_gap_chart(const GapDescriptor &source,std::span<const float> target,
                                       Point2d p,const NativeImageGeometryConfig &config) {
    const auto d=best_gap_displacement(score_gap_chart(source,target,p,config),config);
    return d ? std::optional(Point2d{p.x+d->x,p.y+d->y}) : std::nullopt;
}
std::optional<Point2d> agree_gap_windows(std::span<const GapScores *const> evidence,
                                        const NativeImageGeometryConfig &config,std::string_view *reason) {
    // A majority must support the same two-dimensional displacement.
    if (evidence.size()<3) {
        *reason="insufficient_disjoint_windows";
        return {};
    }
    std::vector<double> column(evidence.size());
    std::vector<double> minimum;
    for (const auto *vote:evidence)
        minimum.push_back(*std::ranges::min_element(*vote));
    GapScores combined;
    for (std::size_t i=0;i<combined.size();++i) {
        for (std::size_t j=0;j<evidence.size();++j)
            column[j]=std::isfinite(minimum[j]) ? (*evidence[j])[i]-minimum[j]
                                               : std::numeric_limits<double>::infinity();
        const auto median=column.begin()+column.size()/2;
        std::nth_element(column.begin(),median,column.end());
        combined[i]=*median;
    }
    return best_gap_displacement(combined,config,reason);
}

struct GroundRimMatch {
    std::size_t reference;
    PointPair native; // Reference photograph -> floor photograph.
};

#include "fisheye_ground_masked_correlation.inc"

template<class Read,class Coordinate,class Maps,class Acquired>
std::vector<GroundRimMatch> audit_ground_gap(const fs::path &out,const fs::path &base,std::size_t attached,
                      const FisheyeOriginalRig &rig,
                      const FisheyePlaneMap &plane,const Homography &basis,const RgbImage &original,
                      const std::array<double,256> &colours,Read read,Coordinate coordinate,Maps maps,Acquired acquired,
                      std::span<const Point2d> training_floor,
                      std::span<const std::vector<Point2d>> training_references) {
    using namespace panorama::detail::native_fisheye;
    const auto ownership=read_rgb8(base/"seam-source-map.png");
    const auto gap=locate_fisheye_floor_gap(ownership,basis);
    std::ofstream report(out/"floor-gap-controls.json");
    if (!gap) {
        report<<"{\"status\":\"no_lower_gap\",\"tested\":0}\n";
        finish(report);
        return {};
    }
    const auto w=ownership.width,h=ownership.height;
    const auto to_ray=[&](Point2d p) {
        return transform(basis,{p.x/gap_chart_span-1,p.y/gap_chart_span-1,1});
    };
    const auto floor_coordinate=[&](Point2d p) {
        const auto d=plane.source(to_ray(p));
        return d ? coordinate(attached,*d) : std::nullopt;
    };
    std::vector<Point2d> boundary;
    for (const auto p:gap->observed_boundary) {
        const auto q=transform(basis,equirectangular_direction({double(p%w),double(p/w)},w,h),true);
        if (q.z>0 && std::max(std::abs(q.x),std::abs(q.y))<=q.z)
            boundary.push_back({gap_chart_span*(q.x/q.z+1),gap_chart_span*(q.y/q.z+1)});
    }
    const auto mark_near=[&](Point2d p) {
        double d=std::numeric_limits<double>::infinity();
        for (const auto q:boundary)
            d=std::min(d,(p.x-q.x)*(p.x-q.x)+(p.y-q.y)*(p.y-q.y));
        return d;
    };
    constexpr int side=gap_chart_width,guard=gap_patch_radius+gap_search_radius,region_radius=4*gap_patch_radius;
    const auto rgb_chart=[&](const RgbImage &image,const auto &projection) {
        std::vector<float> chart(side*side,-1);
        for (int y=0;y<side;++y)
            for (int x=0;x<side;++x)
                if (const auto n=projection({double(x),double(y)})) {
                    const auto colour=native_rgb(image,*n,colours);
                    chart[y*side+x]=float(.2126*colour[0]+.7152*colour[1]+.0722*colour[2]);
                }
        return chart;
    };
    const auto floor=rgb_chart(original,floor_coordinate);
    const auto coarse_floor=smooth_ground_chart(floor);
    const auto config=patch_config();
    std::map<std::string_view,std::size_t> refused;
    std::size_t tested=0,prior=0,coarse=0,reciprocal=0,native=0,proposal_rgb=0;
    std::size_t consensus_candidates=0,consensus_native=0,consensus_pass=0;
    std::size_t smoothed_candidates=0,smoothed_reciprocal=0,smoothed_native=0,smoothed_pass=0,
        smoothed_independent_pass=0;
    std::size_t masked_candidates=0,masked_reciprocal=0,masked_measured=0,masked_pass=0,masked_independent=0;
    double closest_masked_witness=std::numeric_limits<double>::infinity();
    std::vector<GroundRimMatch> matches;
    const auto separate=[](Point2d p,std::span<const Point2d> training) {
        return std::ranges::none_of(training,[&](Point2d q){return chip_distance(p,q)<=disjoint_crop_centres;});
    };
    double nearest_witness=std::numeric_limits<double>::infinity();
    std::ofstream checks(out/"floor-gap-controls.csv");
    std::ofstream consensus(out/"floor-gap-consensus.csv");
    std::ofstream smoothed(out/"floor-gap-smoothed.csv");
    std::ofstream masked(out/"floor-gap-masked-correlation.csv");
    masked<<std::setprecision(17)
          <<"frame,chart_x,chart_y,edge_distance,offset_x,offset_y,coefficient,common_samples,reverse_error,"
            "reference_x,reference_y,proposed_x,proposed_y,measured_x,measured_y,raw_drift,raw_rgb,"
            "recentered_drift,recentered_rgb,pass,independent,status\n";
    checks<<std::setprecision(17)<<"frame,chart_x,chart_y,edge_distance,reference_x,reference_y,"
                                  "floor_x,floor_y,prior_pass,proposed_x,proposed_y,proposal_measured,proposal_pass,proposal_status\n";
    consensus<<std::setprecision(17)
             <<"frame,chart_x,chart_y,edge_distance,independent_windows,offset_x,offset_y,drift_px,rgb_gap,pass,status\n";
    smoothed<<std::setprecision(17)
             <<"frame,chart_x,chart_y,offset_x,offset_y,reference_x,reference_y,proposed_x,proposed_y,"
               "matched_x,matched_y,native_drift,native_rgb,pass,independent,status\n";
    struct ReviewMark {Point2d centre; bool pass; bool consensus=false;};
    std::vector<ReviewMark> marks;
    for (std::size_t frame=0;frame<rig.poses.size();++frame) {
        if (!rig.poses[frame])
            continue;
        const auto target=read(frame);
        const auto ref_coordinate=[&](Point2d p) {
            return coordinate(frame,transform(*rig.poses[frame],to_ray(p),true));
        };
        const auto ref=rgb_chart(target,ref_coordinate);
        const auto coarse_ref=smooth_ground_chart(ref);
        const auto predicted=maps(plane,frame);
        struct Query {
            Point2d point,reference,floor;
            std::optional<GapScores> votes;
            std::optional<std::size_t> mark;
            RawLineWindow reference_window,floor_window;
        };
        std::vector<Query> queries;
        constexpr int step=16;
        for (int top=guard;top+step<side-guard;top+=step)
            for (int left=guard;left+step<side-guard;left+=step) {
                const Point2d middle{double(left+step/2),double(top+step/2)};
                const auto middle_distance=mark_near(middle);
                constexpr int context_radius=2*region_radius;
                if (middle_distance>(context_radius+step)*(context_radius+step))
                    continue;
                const bool near_boundary=middle_distance<=(region_radius+step)*(region_radius+step);
                std::optional<Point2d> point;
                std::optional<Point2d> context_point;
                double strength=0;
                double context_strength=0;
                for (int y=top;y<top+step;y+=2)
                    for (int x=left;x<left+step;x+=2) {
                        const auto idx=y*side+x;
                        if (ref[idx]<0 || floor[idx]<0)
                            continue;
                        double xx=0,xy=0,yy=0;
                        bool visible=true;
                        for (int dy=-2;dy<=2 && visible;++dy)
                            for (int dx=-2;dx<=2;++dx) {
                                const auto u=idx+dy*side+dx;
                                const auto a=ref[u-1],b=ref[u+1],c=ref[u-side],d=ref[u+side];
                                if (std::min({a,b,c,d})<0) {visible=false;break;}
                                const double gx=b-a,gy=d-c;
                                xx+=gx*gx;xy+=gx*gy;yy+=gy*gy;
                            }
                        const auto minimum=.5*(xx+yy-std::hypot(xx-yy,2*xy));
                        if (visible && minimum>std::min(strength,context_strength)) {
                            const Point2d p{double(x),double(y)};
                            const double edge=mark_near(p);
                            if (near_boundary && edge<=region_radius*region_radius && minimum>strength) {
                                strength=minimum;
                                point=p;
                            }
                            if (edge<=context_radius*context_radius && minimum>context_strength) {
                                context_strength=minimum;
                                context_point=p;
                            }
                        }
                    }
                const auto sample=point ? point : context_point;
                if (!sample)
                    continue;
                const auto a=ref_coordinate(*sample),b=floor_coordinate(*sample);
                if (!a || !b)
                    continue;
                NativeTrial trial;
                const auto descriptor=gap_descriptor(ref,*sample,config.minimum_stddev,&trial.status);
                std::optional<GapScores> votes;
                if (descriptor)
                    votes=score_gap_chart(*descriptor,floor,*sample,config);
                RawLineWindow source_window,target_window;
                if (votes) {
                    source_window=gap_original_window(*sample,gap_patch_radius,ref_coordinate);
                    target_window=gap_original_window(*sample,guard,floor_coordinate);
                }
                if (!point) {
                    if (votes)
                        queries.push_back({*sample,*a,*b,std::move(votes),{},source_window,target_window});
                    continue;
                }
                ++tested;
                const auto old=audit_patch(target,original,*a,predicted[1],predicted[0],colours,config);
                prior+=old.pass;
                const auto offset=votes ? best_gap_displacement(*votes,config,&trial.status) : std::nullopt;
                if (!offset) ++refused[trial.status];
                std::optional<Point2d> proposed;
                if (offset) {
                    ++coarse;
                    const Point2d candidate{point->x+offset->x,point->y+offset->y};
                    const auto reverse=gap_descriptor(floor,candidate,config.minimum_stddev);
                    const auto back=reverse ? search_gap_chart(*reverse,ref,candidate,config) : std::nullopt;
                    trial.status="chart_reverse_disagrees";
                    if (back && std::hypot(back->x-point->x,back->y-point->y)<=config.maximum_roundtrip) {
                        ++reciprocal;
                        proposed=floor_coordinate(candidate);
                        if (proposed) {
                            trial=remeasure_anchor(target,original,{*a,*proposed},predicted[1],predicted[0],colours);
                            native+=trial.matched.has_value();
                            proposal_rgb+=trial.pass;
                        }
                    }
                }
                const auto edge=std::sqrt(mark_near(*point));
                if (trial.pass)
                    nearest_witness=std::min(nearest_witness,edge);
                queries.push_back({*point,*a,*b,std::move(votes),marks.size(),source_window,target_window});
                marks.push_back({*point,trial.pass || old.pass});
                checks<<frame<<','<<point->x<<','<<point->y<<','<<edge<<','<<a->x<<','<<a->y<<','<<b->x<<','<<b->y<<','
                      <<old.pass<<','<<(proposed?proposed->x:-1.)<<','<<(proposed?proposed->y:-1.)<<','
                      <<bool(trial.matched)<<','<<trial.pass<<','<<trial.status<<'\n';
            }
        for (const auto &query:queries) {
            if (!query.mark || marks[*query.mark].pass)
                continue;
            constexpr double crop=original_crop_radius+1;
            std::vector<const Query *> neighbours;
            for (const auto &near:queries) {
                const auto distance=chip_distance(near.point,query.point);
                if (near.votes && distance>2*guard && distance<=2*region_radius &&
                    !near.reference_window.touches(query.reference,crop) &&
                    !near.floor_window.touches(query.floor,crop))
                    neighbours.push_back(&near);
            }
            std::ranges::stable_sort(neighbours,[&](const Query *a,const Query *b){
                return chip_distance(a->point,query.point)<chip_distance(b->point,query.point);
            });
            std::vector<const Query *> selected;
            std::vector<const GapScores *> votes;
            for (const auto *near:neighbours)
                if (std::ranges::none_of(selected,[&](const Query *other) {
                        return chip_distance(near->point,other->point)<=2*gap_patch_radius;
                    })) {
                    selected.push_back(near);
                    votes.push_back(&*near->votes);
                }
            NativeTrial trial;
            const auto shift=agree_gap_windows(votes,config,&trial.status);
            if (shift) {
                ++consensus_candidates;
                const auto candidate=floor_coordinate({query.point.x+shift->x,query.point.y+shift->y});
                trial.status="consensus_target_unobserved";
                if (candidate) {
                    trial.status="consensus_target_overlaps_vote";
                    if (std::ranges::none_of(selected,[&](const Query *near) {
                            return near->floor_window.touches(*candidate,crop);
                        }))
                        trial=remeasure_anchor(target,original,{query.reference,*candidate},predicted[1],predicted[0],colours);
                }
            }
            consensus_native+=trial.matched.has_value();
            consensus_pass+=trial.pass;
            const auto edge=std::sqrt(mark_near(query.point));
            if (trial.pass) {
                marks[*query.mark].consensus=true;
                nearest_witness=std::min(nearest_witness,edge);
            }
            consensus<<frame<<','<<query.point.x<<','<<query.point.y<<','<<edge<<','<<selected.size()<<','
                     <<(shift?shift->x:0.)<<','<<(shift?shift->y:0.)<<','<<trial.drift<<','<<trial.colour_gap<<','
                     <<trial.pass<<','<<trial.status<<'\n';
        }
        for (const auto &query:queries) {
            if (!query.mark || marks[*query.mark].pass || marks[*query.mark].consensus)
                continue;
            const auto &p=query.point;
            const auto a=gap_descriptor(coarse_ref,p,config.minimum_stddev);
            if (!a)
                continue;
            const auto forward=score_gap_chart(*a,coarse_floor,p,config);
            const auto d=best_gap_displacement(forward,config);
            if (!d)
                continue;
            ++smoothed_candidates;
            const Point2d integer{p.x+d->x,p.y+d->y};
            const auto b=gap_descriptor(coarse_floor,integer,config.minimum_stddev);
            NativeTrial trial;
            std::optional<Point2d> proposal;
            bool independent=false;
            trial.status="smoothed_reverse_unavailable";
            const auto shift=refine_gap_minimum(forward,*d);
            if (b) {
                const auto reverse=score_gap_chart(*b,coarse_ref,integer,config);
                const auto q=best_gap_displacement(reverse,config);
                if (q && std::hypot(q->x+d->x,q->y+d->y)<=config.maximum_roundtrip) {
                    ++smoothed_reciprocal;
                    trial.status="smoothed_target_unobserved";
                    proposal=floor_coordinate({p.x+shift.x,p.y+shift.y});
                    if (proposal) {
                        independent=separate(query.reference,training_references[frame]) &&
                                    separate(*proposal,training_floor);
                        trial=remeasure_anchor(target,original,{query.reference,*proposal},predicted[1],predicted[0],colours);
                    }
                }
            }
            smoothed_native+=trial.matched.has_value();
            smoothed_pass+=trial.pass;
            if (trial.pass)
                matches.push_back({frame,{query.reference,*trial.matched}});
            if (trial.pass && independent) {
                ++smoothed_independent_pass;
                marks[*query.mark].consensus=true;
                nearest_witness=std::min(nearest_witness,std::sqrt(mark_near(p)));
            }
            const auto q=proposal.value_or(Point2d{-1,-1}),m=trial.matched.value_or(Point2d{-1,-1});
            smoothed<<frame<<','<<p.x<<','<<p.y<<','<<shift.x<<','<<shift.y<<','
                    <<query.reference.x<<','<<query.reference.y<<','<<q.x<<','<<q.y<<','<<m.x<<','<<m.y<<','
                    <<trial.drift<<','<<trial.colour_gap<<','<<trial.pass<<','<<independent<<','<<trial.status<<'\n';
        }
        for (const auto &query:queries) {
            if (!query.mark)
                continue;
            const auto &p=query.point;
            const auto offset=correlate_masked_floor(ref,floor,p,config);
            if (!offset)
                continue;
            ++masked_candidates;
            const Point2d candidate{p.x+offset->shift.x,p.y+offset->shift.y};
            const Point2d reverse_centre{double(cvRound(candidate.x)),double(cvRound(candidate.y))};
            const auto reverse=correlate_masked_floor(floor,ref,reverse_centre,config);
            const auto error=reverse ? std::hypot(reverse_centre.x+reverse->shift.x-p.x,
                                                 reverse_centre.y+reverse->shift.y-p.y) : -1.;
            const auto edge=std::sqrt(mark_near(p));
            std::optional<Point2d> proposal;
            NativeTrial trial,recentered;
            trial.status="masked_reverse_disagrees";
            bool independent=false;
            bool pass=false;
            if (error>=0 && error<=config.maximum_roundtrip) {
                ++masked_reciprocal;
                proposal=floor_coordinate(candidate);
                trial.status="masked_target_unobserved";
                if (proposal) {
                    trial=remeasure_anchor(target,original,{query.reference,*proposal},predicted[1],predicted[0],colours);
                    masked_measured+=trial.matched.has_value();
                    // Recheck geometry and color at the measured coordinate
                    // if the reciprocal match found a different acquired tap.
                    const bool first_acquired=trial.matched && acquired(*trial.matched);
                    if (!trial.pass && first_acquired && trial.drift<=config.maximum_p95_drift)
                        recentered=remeasure_anchor(target,original,{query.reference,*trial.matched},
                                                   predicted[1],predicted[0],colours);
                    const auto &validated=recentered.pass ? recentered : trial;
                    pass=validated.pass && validated.matched && acquired(*validated.matched);
                    masked_pass+=pass;
                    if (pass) {
                        const auto &q=*validated.matched;
                        independent=separate(query.reference,training_references[frame]) &&
                                    separate(q,training_floor);
                        if (independent) {
                            ++masked_independent;
                            closest_masked_witness=std::min(closest_masked_witness,edge);
                            marks[*query.mark].consensus=true;
                            if (std::ranges::none_of(matches,[&](const auto &match) {
                                    return match.reference==frame &&
                                           chip_distance(match.native.left,query.reference)<=config.maximum_p95_drift;
                                }))
                                matches.push_back({frame,{query.reference,q}});
                        }
                    }
                }
            }
            const auto q=proposal.value_or(Point2d{-1,-1}),m=trial.matched.value_or(Point2d{-1,-1});
            masked<<frame<<','<<p.x<<','<<p.y<<','<<edge<<','<<offset->shift.x<<','<<offset->shift.y<<','
                  <<offset->coefficient<<','<<offset->common_samples<<','<<error<<','
                  <<query.reference.x<<','<<query.reference.y<<','<<q.x<<','<<q.y<<','<<m.x<<','<<m.y<<','
                  <<trial.drift<<','<<trial.colour_gap<<','<<recentered.drift<<','<<recentered.colour_gap<<','
                  <<pass<<','<<independent<<','
                  <<(pass && recentered.pass ? recentered.status
                      : !pass && (trial.pass || recentered.pass) ? "measured_taps_outside_acquired_area"
                      : trial.status)<<'\n';
        }
    }
    finish(checks);
    finish(consensus);
    finish(smoothed);
    finish(masked);
    std::ofstream failures(out/"floor-gap-reasons.csv");
    failures<<"reason,count\n";
    for (const auto &[reason,count]:refused) failures<<reason<<","<<count<<"\n";
    finish(failures);
    using namespace panorama::detail::raster;
    constexpr std::size_t image_size=560;
    RgbImage rgb{image_size,image_size,std::vector<std::uint8_t>(image_size*image_size*3)};
    for (std::size_t y=0;y<image_size;++y)
        for (std::size_t x=0;x<image_size;++x) {
            const auto a=x*(side-1)/(image_size-1),b=y*(side-1)/(image_size-1);
            const auto shade=std::uint8_t(std::lround(255*linear_to_srgb(std::clamp(double(floor[b*side+a]),0.,1.))));
            std::fill_n(rgb.pixels.begin()+3*(y*image_size+x),3,shade);
        }
    Canvas sheet(image_size+32,image_size+104);
    sheet.rectangle(0,0,image_size+32,62,{24,37,50});
    sheet.text(16,12,"FLOOR GAP / OVERLAP CHECK",2,white);
    sheet.text(16,38,"REAL SEAM MAP AND ORIGINAL JPEG WITNESSES",1,{166,183,200});
    sheet.fit(rgb,16,77,image_size,image_size,true);
    const auto show=[&](Point2d p,Colour label,unsigned size) {
        const auto x=16+std::size_t(p.x*(image_size-1)/(side-1));
        const auto y=77+std::size_t(p.y*(image_size-1)/(side-1));
        sheet.rectangle(x,y,size,size,label);
    };
    for (const auto p:boundary)
        show(p,{251,183,55},1);
    for (const auto &p:marks)
        show(p.centre,p.consensus ? Colour{62,224,238} : p.pass ? Colour{66,245,146}:Colour{230,62,75},2);
    sheet.text(16,image_size+87,"AMBER / EDGE   GREEN / SINGLE   CYAN / ALTERNATIVE   RED / REFUSED",1);
    sheet.save(out/"floor-gap-controls.png");
    report<<std::setprecision(17)<<"{\"status\":\"gap_overlap_checked\",\"gap_cells\":"<<gap->cells.size()
          <<",\"observed_boundary_cells\":"<<gap->observed_boundary.size()<<",\"projected_boundary_centres\":"<<boundary.size()
          <<",\"tested\":"<<tested<<",\"prior_pass\":"<<prior<<",\"chart_matches\":"<<coarse<<",\"chart_reciprocal\":"<<reciprocal
          <<",\"native_measured\":"<<native<<",\"proposal_pass\":"<<proposal_rgb
          <<",\"consensus_candidates\":"<<consensus_candidates<<",\"consensus_native_measured\":"<<consensus_native
          <<",\"consensus_pass\":"<<consensus_pass
          <<",\"smoothed_candidates\":"<<smoothed_candidates<<",\"smoothed_reciprocal\":"<<smoothed_reciprocal
          <<",\"smoothed_native_measured\":"<<smoothed_native<<",\"smoothed_pass\":"<<smoothed_pass
          <<",\"smoothed_independent_pass\":"<<smoothed_independent_pass
          <<",\"masked_candidates\":"<<masked_candidates<<",\"masked_reciprocal\":"<<masked_reciprocal
          <<",\"masked_native_measured\":"<<masked_measured<<",\"masked_pass\":"<<masked_pass
          <<",\"masked_independent_pass\":"<<masked_independent
          <<",\"closest_masked_witness_in_chart_pixels\":"
          <<(std::isfinite(closest_masked_witness)?closest_masked_witness:-1.)
          <<",\"closest_proposal_in_chart_pixels\":"<<(std::isfinite(nearest_witness)?nearest_witness:-1.)
          <<",\"floor_composited\":false}\n";
    finish(report);
    return matches;
}

void verify_floor_gap_matching() {
    const auto config=panorama::detail::native_fisheye::patch_config();
    const auto w=gap_chart_width;
    std::vector<float> source(w*w),target(w*w,-1),stripe(w*w);
    for (std::size_t y=0;y<w;++y)
        for (std::size_t x=0;x<w;++x) {
            const auto code=(x*71+y*131+x*y*29)%509;
            source[y*w+x]=.1f+.65f*float(code)/509;
            stripe[y*w+x]=.1f+.65f*float((y*131)%509)/509;
        }
    for (std::size_t y=2;y<w;++y)
        for (std::size_t x=0;x+3<w;++x)
            target[(y-2)*w+x+3]=.1f+.8f*source[y*w+x];
    const Point2d centre{int(w/2),int(w/2)};
    const auto a=gap_descriptor(source,centre,config.minimum_stddev);
    require(a.has_value(),"Floor fixture has no source descriptor");
    const auto found=search_gap_chart(*a,target,centre,config);
    require(found && found->x==centre.x+3 && found->y==centre.y-2,
            "Floor matching lost a reference translation under a gain and offset");
    const auto b=gap_descriptor(stripe,centre,config.minimum_stddev);
    require(b && !search_gap_chart(*b,stripe,centre,config),
            "Parallel stripes cannot provide an independent second direction");
    target[std::size_t(found->y)*w+std::size_t(found->x)]=-1;
    require(!gap_descriptor(target,*found,config.minimum_stddev),
            "A template accepted an unobserved original sample");
    require(smooth_ground_chart(target)[std::size_t(found->y)*w+std::size_t(found->x)]<0,
            "Coarse smoothing extended a chart across an unobserved original tap");

    GapScores bowl;
    for (std::size_t i=0;i<bowl.size();++i) {
        const auto v=gap_displacement(i);
        const auto x=v.x-2.2,y=v.y+.7;
        bowl[i]=x*x+y*y+.25*x*y;
    }
    const auto polished=refine_gap_minimum(bowl,{2,-1});
    require(std::hypot(polished.x-2.2,polished.y+.7)<1e-12,
            "The two-dimensional score minimum lost a known subpixel translation");
    std::array<GapScores,3> ambiguous;
    constexpr auto cell=[](int x,int y) {
        return (y+gap_search_radius)*gap_search_side+x+gap_search_radius;
    };
    std::array<const GapScores *,3> votes;
    for (int i=0;i<3;++i) {
        ambiguous[i].fill(4);
        ambiguous[i][cell(3,-2)]=.01;
        ambiguous[i][cell(-5,i*3)]=.01;
        votes[i]=&ambiguous[i];
        require(!best_gap_displacement(ambiguous[i],config),"One ambiguous chip supplied a floor translation");
    }
    std::string_view status;
    const auto joint=agree_gap_windows(votes,config,&status);
    require(joint && joint->x==3 && joint->y==-2,"Disjoint chips did not resolve an ambiguous floor translation");
    votes.fill(&ambiguous[0]);
    require(!agree_gap_windows(votes,config,&status),"Coherent periodic aliases were accepted at the floor gap");

    constexpr int dx=19,dy=-14;
    auto masked_source=source;
    std::fill(target.begin(),target.end(),-1.f);
    for (std::size_t y=-dy;y<w;++y)
        for (std::size_t x=0;x+dx<w;++x) {
            if ((x+2*y)%11<=1)
                masked_source[y*w+x]=-1;
            if ((3*x+y)%13>2)
                target[(y+dy)*w+x+dx]=.08f+.72f*source[y*w+x];
        }
    const auto masked=correlate_masked_floor(masked_source,target,centre,config);
    require(masked && std::hypot(masked->shift.x-dx,masked->shift.y-dy)<.1 &&
                masked->common_samples<(2*floor_correlation_radius+1)*(2*floor_correlation_radius+1),
            "Masked floor correlation missed the larger translation with missing observations");
    require(!correlate_masked_floor(stripe,stripe,centre,config),
            "Masked floor correlation accepted indistinguishable parallel stripes");
}
