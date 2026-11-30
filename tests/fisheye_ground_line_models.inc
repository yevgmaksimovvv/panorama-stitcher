// A line profile supplies one normal constraint in the fixed tangent chart.
// Fit on independent spatial blocks and retain the original projection by default.
struct GroundLineWarp {
    Homography warp=identity_homography;
    std::size_t count=0,rank=0;
    bool available=false;
};
constexpr double ground_line_half=384;

Point2d ground_line_coordinates(Point2d p) {
    return {p.x/ground_line_half-1,p.y/ground_line_half-1};
}

double ground_line_native_error(const GroundLineObservation &o,const Homography &warp) {
    const auto p=ground_line_coordinates(o.at);
    const auto q=project(warp,p);
    if (!q)
        return std::numeric_limits<double>::infinity();
    const auto shift=ground_line_half*(o.normal.x*(q->x-p.x)+o.normal.y*(q->y-p.y));
    return (shift-o.normal_displacement)*o.original_pixels_per_chart_unit;
}

GroundLineWarp fit_ground_line_warp(std::span<const GroundLineObservation> input,std::size_t parameters,
                                   double radius,const std::set<std::size_t> &contradicted,
                                   const NativeImageGeometryConfig &config) {
    using Model=std::array<double,8>;
    constexpr std::size_t stride=769;
    std::vector<const GroundLineObservation *> usable;
    for (const auto &o:input) {
        if (!o.heldout && std::hypot(o.at.x-ground_line_half,o.at.y-ground_line_half)<=radius &&
            !contradicted.contains(std::size_t(o.at.y)*stride+std::size_t(o.at.x)))
            usable.push_back(&o);
    }
    GroundLineWarp out;
    out.count=usable.size();
    if (usable.size()<config.minimum_matches)
        return out;
    const auto encode=[&](const Model &c) -> Homography {
        const auto z=ground_line_half;
        if (parameters==4)
            return {1+c[2]/z,-c[3]/z,c[0]/z,c[3]/z,1+c[2]/z,c[1]/z,0,0,1};
        return {1+c[2]/z,c[3]/z,c[0]/z,c[4]/z,1+c[5]/z,c[1]/z,c[6]/z,c[7]/z,1};
    };
    const auto penalty=[&](double error) {
        const auto magnitude=std::abs(error),limit=config.maximum_p95_drift;
        return magnitude<=limit ? .5*magnitude*magnitude : limit*(magnitude-.5*limit);
    };
    const auto score=[&](const Homography &warp) {
        double sum=0;
        for (const auto *o:usable)
            sum+=penalty(ground_line_native_error(*o,warp));
        return sum;
    };
    auto training_loss=score(out.warp);
    for (int step=0;step<12;++step) {
        std::array<Model,8> normal{};
        Model rhs{},scale{};
        for (const auto *o:usable) {
            const auto [u,v]=ground_line_coordinates(o->at);
            const auto [nx,ny]=o->normal;
            const auto measured=o->normal_displacement;
            const auto k=nx*u+ny*v+measured/ground_line_half;
            const auto row=parameters==4
                ? Model{nx,ny,nx*u+ny*v,ny*u-nx*v}
                : Model{nx,ny,nx*u,nx*v,ny*u,ny*v,-k*u,-k*v};
            const auto error=std::abs(ground_line_native_error(*o,out.warp));
            const auto factor=o->original_pixels_per_chart_unit*o->original_pixels_per_chart_unit;
            const auto weight=factor*config.maximum_p95_drift/std::max(error,config.maximum_p95_drift);
            for (std::size_t i=0;i<parameters;++i) {
                rhs[i]+=weight*row[i]*measured;
                for (std::size_t j=0;j<=i;++j)
                    normal[i][j]+=weight*row[i]*row[j];
            }
        }
        for (std::size_t i=0;i<parameters;++i) {
            if (!(normal[i][i]>0))
                return out;
            scale[i]=std::sqrt(normal[i][i]);
        }
        for (std::size_t i=0;i<parameters;++i) {
            rhs[i]/=scale[i];
            for (std::size_t j=0;j<=i;++j)
                normal[i][j]=normal[j][i]=normal[i][j]/(scale[i]*scale[j]);
        }
        const auto eig=panorama::detail::jacobi_symmetric(normal,parameters);
        const auto maximum=*std::max_element(eig.values.begin(),eig.values.begin()+parameters);
        out.rank=std::count_if(eig.values.begin(),eig.values.begin()+parameters,
                              [&](double e){return e>=maximum*1e-6;});
        if (out.rank!=parameters)
            return out;
        Model values{};
        for (std::size_t i=0;i<parameters;++i) {
            double component=0;
            for (std::size_t j=0;j<parameters;++j)
                component+=eig.vectors[j][i]*rhs[j];
            for (std::size_t j=0;j<parameters;++j)
                values[j]+=eig.vectors[j][i]*component/(eig.values[i]*scale[j]);
        }
        const auto proposal=encode(values);
        const auto new_cost=score(proposal);
        if (!(new_cost<training_loss))
            break;
        out.warp=proposal;
        training_loss=new_cost;
        out.available=true;
    }
    const auto extent=std::min(radius/ground_line_half,1.);
    const auto denominator_delta=extent*(std::abs(out.warp[6])+std::abs(out.warp[7]));
    double linear_bound=0;
    for (double x:{-extent,extent})
        for (double y:{-extent,extent})
            linear_bound=std::max(linear_bound,std::hypot((out.warp[0]-1)*x+out.warp[1]*y+out.warp[2],
                                                        out.warp[3]*x+(out.warp[4]-1)*y+out.warp[5]));
    const auto numerator=linear_bound+std::numbers::sqrt2*extent*denominator_delta;
    out.available=out.available && denominator_delta<1 && numerator*ground_line_half<=8*(1-denominator_delta);
    return out;
}

struct GroundLineCandidate {
    std::size_t parameters=0;
    FisheyePlaneMap plane;
};
struct RawLineWindow {
    double left=std::numeric_limits<double>::infinity(),top=left,right=-left,bottom=-left;
    void add(Point2d p) {
        left=std::min(left,std::floor(p.x));
        top=std::min(top,std::floor(p.y));
        right=std::max(right,std::ceil(p.x));
        bottom=std::max(bottom,std::ceil(p.y));
    }
    bool touches(Point2d p,double radius) const {
        return p.x+radius>=left && p.y+radius>=top && p.x-radius<=right && p.y-radius<=bottom;
    }
};
struct GroundLineStudy {
    std::vector<GroundLineCandidate> models;
    std::vector<Point2d> corner_queries;
    std::vector<std::vector<RawLineWindow>> training;
};
Homography ground_matrix_product(const Homography &a,const Homography &b) {
    Homography c{};
    for (std::size_t i=0;i<3;++i)
        for (std::size_t j=0;j<3;++j)
            for (std::size_t k=0;k<3;++k)
                c[3*i+j]+=a[3*i+k]*b[3*k+j];
    return c;
}
std::optional<FisheyePlaneMap> compose_ground_line_warp(const FisheyePlaneMap &base,
                                                         const Homography &basis,const Homography &warp) {
    const auto inv=invert_homography(warp);
    if (!inv)
        return {};
    const Homography inverse_basis{basis[0],basis[3],basis[6],basis[1],basis[4],basis[7],basis[2],basis[5],basis[8]};
    const auto change=[&](const Homography &chart) {
        return ground_matrix_product(ground_matrix_product(basis,chart),inverse_basis);
    };
    const auto forward=change(warp),backward=change(*inv);
    const auto source=ground_matrix_product(forward,base.source_to_world);
    const auto world=ground_matrix_product(base.world_to_source,backward);
    auto corrected=FisheyePlaneMap{source,world,base.source_axis,base.world_axis};
    if (const auto provisional=corrected.direction(base.source_axis);provisional && !corrected.source(*provisional)) {
        for (auto &c:corrected.world_to_source)
            c=-c;
    }
    return corrected;
}

bool ground_line_control_position(Direction3d world,const Homography &basis) {
    const auto d=transform(basis,world,true);
    if (d.z<=0)
        return false;
    const Point2d p{ground_line_half*(1+d.x/d.z),ground_line_half*(1+d.y/d.z)};
    if (std::hypot(p.x-ground_line_half,p.y-ground_line_half)>ground_line_half || p.x<0 || p.y<0)
        return false;
    constexpr std::size_t tile_side=96;
    const auto x=std::size_t(p.x)/tile_side,y=std::size_t(p.y)/tile_side;
    return (x+2*y)%3==0;
}

template<class Coordinate,class Moved,class Ray>
GroundLineStudy evaluate_ground_line_models(const fs::path &out,std::span<const GroundLineObservation> observations,
                                            const std::set<std::size_t> &contradicted,const FisheyeOriginalRig &rig,
                                            const FisheyePlaneMap &base,const Homography &basis,std::size_t attached,
                                            const NativeImageGeometryConfig &cfg,Coordinate coordinate,
                                            Moved moved_point,Ray wray,std::span<const float> moved) {
    constexpr std::size_t width=769;
    GroundLineStudy result;
    result.training.resize(rig.poses.size());
    std::ofstream report(out/"ground-line-models.csv");
    report<<std::setprecision(17)<<"parameters,training,rank,bounded,holdout,before,after,lost,"
                                  "before_p95,after_p95,horizontal_normal_pass,vertical_normal_pass\n";
    for (const auto parameters:{4U,6U,8U}) {
        const auto fit=fit_ground_line_warp(observations,parameters,ground_line_half,contradicted,cfg);
        std::vector<double> prior,after;
        std::size_t passes=0,earlier=0,lost=0;
        std::array<std::size_t,2> directions{};
        for (const auto &o:observations) {
            if (!o.heldout || std::hypot(o.at.x-ground_line_half,o.at.y-ground_line_half)>ground_line_half)
                continue;
            const auto a=std::abs(ground_line_native_error(o,identity_homography));
            const auto b=fit.available ? std::abs(ground_line_native_error(o,fit.warp)) : a;
            prior.push_back(a);
            after.push_back(b);
            earlier+=a<=cfg.maximum_p95_drift;
            passes+=b<=cfg.maximum_p95_drift;
            lost+=a<=cfg.maximum_p95_drift && b>cfg.maximum_p95_drift;
            if (b<=cfg.maximum_p95_drift)
                ++directions[std::abs(o.normal.x)<std::abs(o.normal.y)];
        }
        const auto p95=[](std::vector<double> a) {
            std::ranges::sort(a);
            return a.empty()?-1:a[(a.size()-1)*95/100];
        };
        report<<parameters<<','<<fit.count<<','<<fit.rank<<','<<fit.available<<','<<prior.size()<<','<<earlier<<','
              <<passes<<','<<lost<<','<<p95(prior)<<','<<p95(after)<<','<<directions[0]<<','<<directions[1]<<'\n';
        if (fit.available)
            if (const auto map=compose_ground_line_warp(base,basis,fit.warp))
                result.models.push_back({parameters,*map});
    }
    finish(report);
    if (result.models.empty())
        return result;

    // Enclose every original tap consulted by a training profile and the
    // reciprocal or cyclical search around it. All tested offsets fit in this
    // box, including bilinear chart interpolation and the central gradient.
    constexpr int guard=36;
    for (const auto &o:observations) {
        if (o.heldout || std::hypot(o.at.x-ground_line_half,o.at.y-ground_line_half)>ground_line_half ||
            contradicted.contains(std::size_t(o.at.y)*width+std::size_t(o.at.x)))
            continue;
        const auto x=int(o.at.x),y=int(o.at.y);
        RawLineWindow left;
        std::vector<RawLineWindow> other(rig.poses.size());
        for (int j=std::max(0,y-guard);j<=std::min(int(width)-1,y+guard);++j)
            for (int i=std::max(0,x-guard);i<=std::min(int(width)-1,x+guard);++i) {
                const Point2d chart{double(i),double(j)};
                if (const auto p=moved_point(chart))
                    left.add(*p);
                const auto ray=wray(chart);
                for (std::size_t f=0;f<rig.poses.size();++f)
                    if (rig.poses[f])
                        if (const auto q=coordinate(f,transform(*rig.poses[f],ray,true)))
                            other[f].add(*q);
            }
        result.training[attached].push_back(left);
        for (std::size_t f=0;f<rig.poses.size();++f)
            if (rig.poses[f])
                result.training[f].push_back(other[f]);
    }

    // Pick chart corners from the moving original alone. The chosen query
    // positions are frozen before any reference image is matched.
    constexpr std::size_t step=24,edge=5;
    for (std::size_t ty=0;ty+step<width;ty+=step)
        for (std::size_t tx=0;tx+step<width;tx+=step) {
            double strongest=0;
            std::optional<Point2d> point;
            for (std::size_t y=ty+edge;y<ty+step-edge;y+=2)
                for (std::size_t x=tx+edge;x<tx+step-edge;x+=2) {
                    if (std::hypot(x-ground_line_half,y-ground_line_half)>ground_line_half ||
                        ((x/96+2*(y/96))%3)!=0)
                        continue;
                    double xx=0,xy=0,yy=0;
                    bool defined=true;
                    for (int dy=-2;dy<=2 && defined;++dy)
                        for (int dx=-2;dx<=2;++dx) {
                            const auto centre=(y+dy)*width+(x+dx);
                            const auto a=moved[centre-1],b=moved[centre+1],c=moved[centre-width],d=moved[centre+width];
                            if (std::min({a,b,c,d})<0) {defined=false;break;}
                            const double gx=(b-a)*.5,gy=(d-c)*.5;
                            xx+=gx*gx;xy+=gx*gy;yy+=gy*gy;
                        }
                    if (!defined)
                        continue;
                    const auto strength=.5*(xx+yy-std::hypot(xx-yy,2*xy));
                    if (strength>strongest) {
                        strongest=strength;
                        point=Point2d{double(x),double(y)};
                    }
                }
            if (point)
                if (const auto raw=moved_point(*point))
                    if (std::ranges::none_of(result.training[attached],[&](const auto &window){
                            return window.touches(*raw,panorama::detail::native_fisheye::original_crop_radius+1);
                        }))
                        result.corner_queries.push_back(*raw);
        }

    return result;
}

void verify_ground_line_warp_model() {
    constexpr Homography known{1.004,-.003,1.8/384,.003,1.004,-.7/384,0,0,1};
    std::vector<GroundLineObservation> measurements;
    for (int y=160;y<=608;y+=64)
        for (int x=160;x<=608;x+=64)
            for (const auto n : {Point2d{1,0},Point2d{0,1}}) {
                const Point2d at{double(x),double(y)};
                const auto before=ground_line_coordinates(at);
                const auto after=project(known,before).value();
                const double offset=384*(n.x*(after.x-before.x)+n.y*(after.y-before.y));
                measurements.push_back({0,at,n,offset,3.,0,(x+y)%3==0});
            }
    const auto config=panorama::detail::native_fisheye::patch_config();
    const auto fit=fit_ground_line_warp(measurements,4,ground_line_half,{},config);
    require(fit.available && fit.rank==4,"Two independent line directions failed to locate a plane");
    for (const auto &m:measurements)
        require(std::abs(ground_line_native_error(m,fit.warp))<1e-9,"Line warp lost a known point");
    for (auto &m:measurements)
        if (m.heldout) m.normal_displacement+=200;
    require(fit_ground_line_warp(measurements,4,ground_line_half,{},config).warp==fit.warp,
            "The line model used a spatial control block as training");
    std::erase_if(measurements,[](const auto &m) {return m.normal.y!=0;});
    require(!fit_ground_line_warp(measurements,4,ground_line_half,{},config).available,
            "A single normal direction cannot establish a two-dimensional warp");
}
