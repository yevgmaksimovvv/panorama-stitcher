// Included by the native fisheye probe. The charts only guide measurement.
// Neither the optical aperture nor the sphere is modified by these functions.
struct LineProfile {
    std::array<double,9> values{};
};
struct GroundLineObservation {
    std::size_t frame;
    Point2d at,normal;
    double normal_displacement,original_pixels_per_chart_unit;
    std::size_t tile;
    bool heldout;
};

std::optional<double> interpolate_line_chart(std::span<const float> chart,std::size_t width,Point2d p) {
    if (p.x<0 || p.y<0 || p.x>=width-1 || p.y>=width-1)
        return {};
    const auto x=std::size_t(p.x),y=std::size_t(p.y),q=y*width+x;
    const float a=chart[q],b=chart[q+1],c=chart[q+width],d=chart[q+width+1];
    if (std::min({a,b,c,d})<0)
        return {};
    return std::lerp(std::lerp(a,b,p.x-x),std::lerp(c,d,p.x-x),p.y-y);
}

std::optional<LineProfile> ground_line_profile(std::span<const float> chart,std::size_t width,Point2d p,
                                             Point2d normal,double minimum_stddev) {
    LineProfile result;
    double sum=0,squared=0;
    std::size_t i=0;
    for (int cross=-4;cross<=4;++cross) {
        double stripe=0;
        for (int along=-6;along<=6;++along) {
            const auto value=interpolate_line_chart(chart,width,{p.x+cross*normal.x-along*normal.y,
                                                                p.y+cross*normal.y+along*normal.x});
            if (!value)
                return {};
            stripe+=*value;
        }
        stripe/=13;
        result.values[i++]=stripe;
        sum+=stripe;
        squared+=stripe*stripe;
    }
    const auto variance=squared-sum*sum/i;
    if (variance<=i*minimum_stddev*minimum_stddev)
        return {};
    const auto mean=sum/i,norm=std::sqrt(variance);
    for (auto &v:result.values)
        v=(v-mean)/norm;
    return result;
}

std::optional<double> ground_line_offset(const LineProfile &source,std::span<const float> target,
                                        std::size_t width,Point2d centre,Point2d normal,
                                        const NativeImageGeometryConfig &config) {
    constexpr int span=8,steps=2*span+1;
    std::array<double,steps> errors;
    errors.fill(std::numeric_limits<double>::infinity());
    for (int i=-span;i<=span;++i) {
        const auto p=Point2d{centre.x+i*normal.x,centre.y+i*normal.y};
        if (const auto strip=ground_line_profile(target,width,p,normal,config.minimum_stddev)) {
            double distance=0;
            for (std::size_t c=0;c<strip->values.size();++c) {
                const auto delta=strip->values[c]-source.values[c];
                distance+=delta*delta;
            }
            errors[i+span]=distance;
        }
    }
    const auto best=std::min_element(errors.begin(),errors.end());
    const auto index=best-errors.begin();
    if (!index || index==steps-1 || !std::isfinite(*best) ||
        std::sqrt(*best)>config.maximum_patch_distance)
        return {};
    double alternative=std::numeric_limits<double>::infinity();
    for (int i=0;i<steps;++i)
        if (std::abs(i-index)>2)
            alternative=std::min(alternative,errors[i]);
    if (!std::isfinite(alternative) || *best>alternative*config.uniqueness_ratio*config.uniqueness_ratio)
        return {};
    const auto a=errors[index-1],b=*best,c=errors[index+1];
    if (!std::isfinite(a) || !std::isfinite(c) || a+c<=2*b)
        return {};
    return index-span+.5*(a-c)/(a+c-2*b);
}

std::optional<Point2d> fit_line_displacement(std::span<const GroundLineObservation> observations,
                                            const NativeImageGeometryConfig &config) {
    Point2d shift{};
    for (int round=0;round<8;++round) {
        double xx=0,xy=0,yy=0,dx=0,dy=0;
        std::size_t count=0;
        for (const auto &o:observations) {
            if (o.heldout)
                continue;
            const auto x=o.normal.x,y=o.normal.y,b=o.normal_displacement;
            const auto residual=std::abs(b-x*shift.x-y*shift.y)*o.original_pixels_per_chart_unit;
            const auto weight=residual<=config.maximum_p95_drift ? 1 : config.maximum_p95_drift/residual;
            xx+=weight*x*x;xy+=weight*x*y;yy+=weight*y*y;
            dx+=weight*x*b;dy+=weight*y*b;
            ++count;
        }
        const auto determinant=xx*yy-xy*xy;
        if (count<config.minimum_matches || determinant<=.05*(xx+yy)*(xx+yy))
            return {};
        shift={(dx*yy-dy*xy)/determinant,(dy*xx-dx*xy)/determinant};
    }
    return shift;
}

#include "fisheye_ground_line_models.inc"

template <class Read,class Coordinate,class RawCoordinate>
GroundLineStudy audit_ground_lines(const fs::path &out,std::size_t attached,const FisheyeOriginalRig &rig,
                        const FisheyePlaneMap &plane,const Homography &chart_basis,const RgbImage &original,
                        Read read,Coordinate coordinate,RawCoordinate raw_coordinate) {
    using namespace panorama::detail::native_fisheye;
    constexpr std::size_t width=769,tile_side=96,guard=20;
    constexpr double half=(width-1)/2.;
    const auto config=patch_config();
    const auto lin=linear_table();
    const auto wray=[&](Point2d p){return transform(chart_basis,{(p.x-half)/half,(p.y-half)/half,1});};
    const auto moved_point=[&](Point2d p)->std::optional<Point2d>{
        const auto d=plane.source(wray(p));
        return d ? coordinate(attached,*d) : std::nullopt;
    };
    const auto make_chart=[&](const RgbImage &image,const auto &at) {
        std::vector<float> result(width*width,-1);
        for (std::size_t p=0;p<result.size();++p) {
            if (const auto source=at({double(p%width),double(p/width)})) {
                const auto rgb=native_rgb(image,*source,lin);
                result[p]=float(.2126*rgb[0]+.7152*rgb[1]+.0722*rgb[2]);
            }
        }
        return result;
    };
    const auto moved=make_chart(original,moved_point);
    std::vector<std::vector<float>> reference_charts(rig.poses.size());
    std::vector<std::uint8_t> acquired(width*width);
    std::vector<std::uint8_t> projected(width*width),illuminated(width*width);
    std::vector<GroundLineObservation> observations;
    std::size_t detected=0,matched=0;
    std::map<std::pair<std::size_t,std::size_t>,std::array<std::size_t,4>> radial;
    for (std::size_t f=0;f<rig.poses.size();++f) {
        if (!rig.poses[f])
            continue;
        const auto image=read(f);
        const auto at=[&](Point2d p){return coordinate(f,transform(*rig.poses[f],wray(p),true));};
        auto &reference=reference_charts[f];
        reference=make_chart(image,at);
        for (std::size_t p=0;p<acquired.size();++p) {
            if (reference[p]>=0) {
                ++acquired[p];
                continue;
            }
            if (moved[p]<0)
                continue;
            const auto ray=transform(*rig.poses[f],wray({double(p%width),double(p/width)}),true);
            if (const auto src=raw_coordinate(f,ray);src && sample_centre(image,*src)) {
                projected[p]=1;
                illuminated[p]|=illuminated_fisheye_taps(image,*src);
            }
        }
        for (std::size_t ty=0;ty+tile_side<width;ty+=tile_side)
            for (std::size_t tx=0;tx+tile_side<width;tx+=tile_side) {
                const auto withheld=(tx/tile_side+2*ty/tile_side)%3==0;
                const auto tile=ty/tile_side*(width/tile_side)+tx/tile_side;
                constexpr std::size_t stride=12;
                for (std::size_t y0=ty+guard;y0+stride<=ty+tile_side-guard;y0+=stride)
                    for (std::size_t x0=tx+guard;x0+stride<=tx+tile_side-guard;x0+=stride) {
                        double strongest=0;
                        Point2d centre{},normal{};
                        for (std::size_t y=y0;y<y0+stride;++y)
                            for (std::size_t x=x0;x<x0+stride;++x) {
                                const auto p=y*width+x;
                                const auto a=moved[p-1],b=moved[p+1],c=moved[p-width],d=moved[p+width];
                                if (std::min({a,b,c,d,reference[p]})<0)
                                    continue;
                                const auto gx=b-a,gy=d-c;
                                const auto norm=std::hypot(gx,gy);
                                if (norm>strongest) {
                                    strongest=norm;
                                    centre={double(x),double(y)};
                                    normal={gx/norm,gy/norm};
                                }
                            }
                        if (!(strongest>0))
                            continue;
                        const auto strip=ground_line_profile(moved,width,centre,normal,config.minimum_stddev);
                        if (!strip)
                            continue;
                        ++detected;
                        auto &counts=radial[{f,std::size_t(std::hypot(centre.x-half,centre.y-half)/64)}];
                        ++counts[0];
                        const auto shift=ground_line_offset(*strip,reference,width,centre,normal,config);
                        if (!shift)
                            continue;
                        ++counts[1];
                        const Point2d target{centre.x+*shift*normal.x,centre.y+*shift*normal.y};
                        const auto reverse=ground_line_profile(reference,width,target,normal,config.minimum_stddev);
                        const auto back=reverse ? ground_line_offset(*reverse,moved,width,target,normal,config) : std::nullopt;
                        if (!back || std::abs(*back+*shift)>config.maximum_roundtrip)
                            continue;
                        const auto a=at(centre),b=at({centre.x+normal.x,centre.y+normal.y});
                        if (!a || !b)
                            continue;
                        const auto scale=std::hypot(b->x-a->x,b->y-a->y);
                        if (!(scale>0) || !std::isfinite(scale))
                            continue;
                        ++matched;
                        ++counts[2];
                        counts[3]+=withheld;
                        observations.push_back({f,centre,normal,*shift,scale,tile,withheld});
                    }
            }
    }

    std::map<std::size_t,std::vector<const GroundLineObservation *>> by_centre;
    for (const auto &o:observations)
        by_centre[std::size_t(o.at.y)*width+std::size_t(o.at.x)].push_back(&o);
    std::ofstream cross(out/"ground-line-cycles.csv");
    cross<<std::setprecision(17)
         <<"first,second,x,y,first_offset,second_offset,closed,consensus_possible,reference_disagreement_px\n";
    std::size_t cycles=0,closed=0,conflicting=0,heldout_conflicting=0;
    std::set<std::size_t> contradicted;
    double nearest_conflicting=std::numeric_limits<double>::infinity();
    for (const auto &[centre,group]:by_centre)
        for (std::size_t i=0;i<group.size();++i)
            for (std::size_t j=i+1;j<group.size();++j) {
                const auto &a=*group[i],&b=*group[j];
                ++cycles;
                const auto n=a.normal;
                const Point2d qa{a.at.x+a.normal_displacement*n.x,a.at.y+a.normal_displacement*n.y};
                const auto p=ground_line_profile(reference_charts[a.frame],width,qa,n,config.minimum_stddev);
                const auto delta=p ? ground_line_offset(*p,reference_charts[b.frame],width,qa,n,config) : std::nullopt;
                bool verified=false,can_agree=true;
                double drift=-1;
                if (delta) {
                    const Point2d qb{qa.x+*delta*n.x,qa.y+*delta*n.y};
                    const auto q=ground_line_profile(reference_charts[b.frame],width,qb,n,config.minimum_stddev);
                    const auto back=q ? ground_line_offset(*q,reference_charts[a.frame],width,qb,n,config) : std::nullopt;
                    const auto expected=b.normal_displacement-a.normal_displacement;
                    verified=back && std::abs(*back+*delta)<=config.maximum_roundtrip &&
                                      std::abs(expected-*delta)<=config.maximum_roundtrip;
                    if (verified) {
                        ++closed;
                        // Compare the overlap of the two local, line-normal tolerances.
                        const auto threshold=config.maximum_p95_drift/a.original_pixels_per_chart_unit+
                                             config.maximum_p95_drift/b.original_pixels_per_chart_unit;
                        const auto bound=std::max(0.,std::abs(*delta)-config.maximum_roundtrip);
                        drift=bound*std::min(a.original_pixels_per_chart_unit,b.original_pixels_per_chart_unit);
                        can_agree=bound<=threshold;
                        conflicting+=!can_agree;
                        heldout_conflicting+=!can_agree && a.heldout;
                        if (!can_agree) {
                            contradicted.insert(centre);
                            nearest_conflicting=std::min(nearest_conflicting,std::hypot(a.at.x-half,a.at.y-half));
                        }
                    }
                }
                cross<<a.frame<<','<<b.frame<<','<<a.at.x<<','<<a.at.y<<','<<a.normal_displacement<<','
                     <<b.normal_displacement<<','<<verified<<','<<(verified ? (can_agree?1:0) : -1)<<','<<drift<<'\n';
            }
    finish(cross);
    std::size_t centre_hole=0;
    const auto pole=std::size_t(half)*width+std::size_t(half);
    std::vector<std::uint8_t> hole_mask(width*width);
    if (!acquired[pole] && moved[pole]>=0) {
        std::vector<std::size_t> queue{pole};
        hole_mask[pole]=1;
        const auto add=[&](std::size_t p) {
            if (!acquired[p] && moved[p]>=0 && !hole_mask[p]) {
                hole_mask[p]=1;
                queue.push_back(p);
            }
        };
        for (std::size_t i=0;i<queue.size();++i) {
            const auto p=queue[i];
            if (p%width) add(p-1);
            if (p%width+1<width) add(p+1);
            if (p>=width) add(p-width);
            if (p+width<width*width) add(p+width);
        }
        centre_hole=queue.size();
    }
    std::array<std::size_t,3> hole_evidence{};
    for (std::size_t p=0;p<hole_mask.size();++p)
        if (hole_mask[p]) ++hole_evidence[illuminated[p]?2:projected[p]?1:0];
    const auto to_attached=moved_point({half,half});
    double nearest_confirmed=std::numeric_limits<double>::infinity();
    std::size_t local_control=0;
    for (const auto &o:observations) {
        if (!o.heldout || std::abs(o.normal_displacement)*o.original_pixels_per_chart_unit>config.maximum_p95_drift)
            continue;
        const auto target=moved_point(o.at);
        if (to_attached && target) {
            nearest_confirmed=std::min(nearest_confirmed,std::hypot(target->x-to_attached->x,target->y-to_attached->y));
            ++local_control;
        }
    }
    using namespace panorama::detail::raster;
    constexpr Colour no_projection{39,100,253},no_light{165,56,230},outside_aperture{255,177,37};
    RgbImage diagnostic{width,width,std::vector<std::uint8_t>(3*width*width)};
    for (std::size_t p=0;p<width*width;++p) {
        if (moved[p]<0)
            continue;
        const auto grey=std::uint8_t(std::lround(255*linear_to_srgb(std::clamp(double(moved[p]),0.,1.))));
        if (hole_mask[p]) {
            const auto &tint=illuminated[p] ? outside_aperture : projected[p] ? no_light : no_projection;
            for (std::size_t c=0;c<3;++c)
                diagnostic.pixels[3*p+c]=std::uint8_t((grey+tint[c])/2);
        } else
            std::fill_n(diagnostic.pixels.begin()+3*p,3,grey);
    }
    Canvas review(width+36,width+157);
    review.rectangle(0,0,width+36,77,{23,33,45});
    review.text(18,17,"FLOOR JPEG / LINE GEOMETRY AUDIT",2,white);
    review.text(18,47,"FIXED CAMERA POSES / NADIR TANGENT CHART",2,{167,183,198});
    review.fit(diagnostic,18,86,width,width,true);
    for (const auto &o:observations) {
        if (!o.heldout)
            continue;
        const bool pass=std::abs(o.normal_displacement)*o.original_pixels_per_chart_unit<=config.maximum_p95_drift;
        review.rectangle(16+std::size_t(o.at.x),84+std::size_t(o.at.y),5,5,
                         pass ? Colour{107,243,141}:Colour{250,80,82});
    }
    review.text(18,width+98,"GREEN <= 2 PX / RED > 2 PX",2);
    review.text(18,width+122,"BLUE OUTSIDE / PURPLE DARK / OCHRE OUTSIDE VERIFIED APERTURE",2);
    review.save(out/"ground-line-review.png");

    std::ofstream bands(out/"ground-line-radial.csv");
    bands<<"reference,chart_radius_start,profiles,forward,reciprocal,held_out\n";
    for (const auto &[key,count]:radial)
        bands<<key.first<<","<<64*key.second<<","<<count[0]<<","<<count[1]<<","<<count[2]<<","<<count[3]<<"\n";
    finish(bands);
    const auto fit=fit_line_displacement(observations,config);
    std::ofstream csv(out/"ground-line-observations.csv");
    csv<<std::setprecision(17)<<"frame,x,y,nx,ny,offset,sensor_pixels_per_chart_step,tile,held_out,before,after\n";
    std::vector<double> before,after;
    std::size_t prior_inliers=0,next_inliers=0,losses=0;
    for (const auto &o:observations) {
        const auto a=std::abs(o.normal_displacement)*o.original_pixels_per_chart_unit;
        const auto b=fit ? std::abs(o.normal_displacement-o.normal.x*fit->x-o.normal.y*fit->y)*
                           o.original_pixels_per_chart_unit : a;
        csv<<o.frame<<','<<o.at.x<<','<<o.at.y<<','<<o.normal.x<<','<<o.normal.y<<','<<o.normal_displacement<<','
           <<o.original_pixels_per_chart_unit<<','<<o.tile<<','<<o.heldout<<','<<a<<','<<b<<'\n';
        if (!o.heldout)
            continue;
        before.push_back(a);
        after.push_back(b);
        prior_inliers+=a<=config.maximum_p95_drift;
        next_inliers+=b<=config.maximum_p95_drift;
        losses+=a<=config.maximum_p95_drift && b>config.maximum_p95_drift;
    }
    finish(csv);
    std::ranges::sort(before);
    std::ranges::sort(after);
    const auto p95=[](std::span<const double> values){return values.empty() ? -1. : values[(values.size()-1)*95/100];};
    std::ofstream json(out/"ground-line-audit.json");
    json<<std::setprecision(17)<<"{\"profiles\":"<<detected<<",\"matched\":"<<matched
        <<",\"training\":"<<matched-before.size()<<",\"heldout\":"<<before.size()
        <<",\"fit\":"<<std::boolalpha<<bool(fit)<<",\"shift_x\":"<<(fit?fit->x:0)
        <<",\"shift_y\":"<<(fit?fit->y:0)<<",\"before_p95\":"<<p95(before)<<",\"after_p95\":"<<p95(after)
        <<",\"before_inliers\":"<<prior_inliers<<",\"after_inliers\":"<<next_inliers<<",\"lost_inliers\":"<<losses
        <<",\"cycles\":"<<cycles<<",\"closed_cycles\":"<<closed<<",\"conflicting_cycles\":"<<conflicting
        <<",\"heldout_conflicting_cycles\":"<<heldout_conflicting
        <<",\"nearest_conflicting_chart_pixels\":"<<(std::isfinite(nearest_conflicting)?nearest_conflicting:-1.)
        <<",\"tangent_hole_centres\":"<<centre_hole
        <<",\"hole_outside_all_fixed_images\":"<<hole_evidence[0]
        <<",\"hole_fixed_projection_without_illuminated_taps\":"<<hole_evidence[1]
        <<",\"hole_raw_taps_outside_verified_aperture\":"<<hole_evidence[2]
       <<",\"heldout_within_native_limit\":"<<local_control
        <<",\"nearest_heldout_to_nadir_native_pixels\":"<<(std::isfinite(nearest_confirmed)?nearest_confirmed:-1.)
        <<",\"panorama_permitted\":false}\n";
    finish(json);
    return evaluate_ground_line_models(out,observations,contradicted,rig,plane,chart_basis,attached,config,
                                       coordinate,moved_point,wray,moved);
}
void verify_ground_line_profiles() {
    using namespace panorama::detail::native_fisheye;
    constexpr std::size_t width=65;
    constexpr double translation=2.25;
    constexpr Point2d centre{32,32},normal{1,0};
    std::vector<float> original(width*width),target(width*width),flat(width*width,.3f);
    const auto ridge=[](double x) {return .42-.23*std::exp(-x*x/3);};
    for (std::size_t p=0;p<original.size();++p) {
        original[p]=float(ridge(double(p%width)-centre.x));
        target[p]=float(.08+.8*ridge(double(p%width)-centre.x-translation));
    }
    const auto config=patch_config();
    const auto strip=ground_line_profile(original,width,centre,normal,config.minimum_stddev);
    require(strip.has_value(),"Synthetic floor joint has no profile");
    const auto shift=ground_line_offset(*strip,target,width,centre,normal,config);
    require(shift && std::abs(*shift-translation)<.15,"Floor line failed subpixel translation");
    require(!ground_line_profile(flat,width,centre,normal,config.minimum_stddev),
            "Flat patch was accepted as a floor line");
    target[32*width+34]=-1;
    require(!ground_line_profile(target,width,{34,32},normal,config.minimum_stddev),
            "The line profile interpolated across unavailable source pixels");
}
