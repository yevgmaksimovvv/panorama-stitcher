#include "panorama/fisheye_rotation.hpp"
#include "panorama/fisheye_refinement.hpp"
#include "panorama/fisheye_plane.hpp"
#include "panorama/fisheye_aperture.hpp"
#include "panorama/fisheye_floor_preview.hpp"
#include "panorama/fisheye_floor_gain.hpp"
#include "panorama/image.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numbers>
#include <stdexcept>

namespace {
using namespace panorama;
void require(bool yes,const char *message) {
    if (!yes)
        throw std::runtime_error(message);
}
void centre_model_selection() {
    const auto supported = [](std::size_t first,std::size_t second) {
        FisheyePairEvidence pair;
        pair.first=first;
        pair.second=second;
        pair.global_holdout_supported=true;
        return pair;
    };
    const auto edge01=supported(0,1),edge12=supported(1,2);
    const std::array shared{edge01,edge12};
    const std::array equivalent{supported(2,1),edge01,edge01};
    const auto tie=compare_fisheye_centre_models(shared,equivalent);
    require(tie.retained==2 && tie.lost==0 && tie.added==0 && !tie.use_individual_centres(),
            "Equivalent support should keep the common centre");

    const std::array additional{edge01,edge12,supported(2,3)};
    const auto gain=compare_fisheye_centre_models(shared,additional);
    require(gain.retained==2 && gain.lost==0 && gain.added==1 && gain.use_individual_centres(),
            "Separate centres should be accepted when they add a supported link and preserve the old links");

    auto unsupported=edge12;
    unsupported.global_holdout_supported=false;
    const std::array replaced{edge01,unsupported,supported(2,3),supported(0,3)};
    const auto loss=compare_fisheye_centre_models(shared,replaced);
    require(loss.retained==1 && loss.lost==1 && loss.added==2 && !loss.use_individual_centres(),
            "Additional links must not conceal a lost confirmed seam");
}
void lens_roundtrip() {
    constexpr SeriesFrame frame{1201,1001};
    constexpr double f = 250;
    for (const auto kind : {FisheyeProjection::equidistant,FisheyeProjection::equisolid}) {
        const FisheyeSensor lens(frame,f,kind);
        for (double theta : {0.,.63,1.5707963267948966,1.86,2.06}) {
            const double radius = f*(kind == FisheyeProjection::equidistant ? theta : 2*std::sin(theta/2));
            const Point2d expected{600+.8*radius,500-.6*radius};
            const Direction3d ray{.8*std::sin(theta),-.6*std::sin(theta),std::cos(theta)};
            const auto p = lens.coordinate(ray);
            const auto back = lens.direction(expected);
            require(p && back && std::hypot(p->x-expected.x,p->y-expected.y) < 1e-10 &&
                        std::hypot(ray.x-back->x,ray.y-back->y,ray.z-back->z) < 1e-12,
                    "Fisheye sensor failed the analytic front or back hemisphere oracle");
        }
        require(!lens.coordinate({0,0,-1}) && !lens.direction({-1,20}) &&
                    !lens.coordinate({0,0,0}),
                "Fisheye camera accepted an antipodal, undefined or unacquired ray");
    }
    const auto calibrated=FisheyeSensor::calibrated_equidistant(frame,200,{3,-4},-.035,.005);
    for(double angle : {.2,1.3,1.98}) {
        const Direction3d ray{std::sin(angle),0,std::cos(angle)};
        const auto radius=200*angle*(1-.035*angle*angle+.005*std::pow(angle,4));
        const auto pixel=calibrated.coordinate(ray);
        const auto inverse=calibrated.direction({603+radius,496});
        require(pixel && inverse && std::hypot(pixel->x-603-radius,pixel->y-496)<1e-8 &&
                std::hypot(inverse->x-ray.x,inverse->z-ray.z)<1e-10,
                "Calibrated angular quintic failed its independent forward/inverse test");
    }
    bool folded_quintic_rejected=false;
    try {
        (void)FisheyeSensor::calibrated_equidistant(frame,200,{},-1,.2);
    } catch (const std::invalid_argument&) {
        folded_quintic_rejected=true;
    }
    require(folded_quintic_rejected,"Calibrated quintic folded between two positive endpoint slopes");
    const FisheyeSensor pinhole(frame,800,FisheyeProjection::rectilinear,0.,{5,-7});
    const auto front=pinhole.coordinate({.6,-.45,2});
    const auto inverted=pinhole.direction({845,313});
    const auto norm=std::hypot(.6,.45,2.);
    require(front && inverted && std::hypot(front->x-845,front->y-313)<1e-10 &&
                std::hypot(inverted->x-.6/norm,inverted->y+.45/norm,inverted->z-2./norm)<1e-12,
            "Rectilinear sensor failed exact projection and inversion");
    require(!pinhole.model_coordinate({.1,0,0}) && !pinhole.model_coordinate({.1,0,-1}) &&
                pinhole.model_coordinate({1,0,1}) && !pinhole.coordinate({1,0,1}),
            "Pinhole accepted a back-facing or an unacquired ray");
    const auto derivative=rectilinear_derivative_scale(std::numbers::pi/3);
    require(derivative && std::abs(*derivative-4.)<1e-12 &&
                !rectilinear_derivative_scale(std::numbers::pi/2),
            "Rectilinear cell bound missed the projection singularity");
    const FisheyeRadialProfile profile{1.75,{300,-40,50,-80}};
    const FisheyeSensor measured(frame,profile,{2,-4});
    for (const double u:{0.,.08,.37,.75,.98}) {
        const auto theta=u*profile.angle_limit;
        const auto radius=300*u-40*u*u+50*u*u*u-80*u*u*u*u;
        const Direction3d ray{.8*std::sin(theta),-.6*std::sin(theta),std::cos(theta)};
        const Point2d expected{602+.8*radius,496-.6*radius};
        const auto p=measured.coordinate(ray);
        const auto q=measured.direction(expected);
        require(p && q && std::hypot(p->x-expected.x,p->y-expected.y)<1e-10 &&
                    std::hypot(q->x-ray.x,q->y-ray.y,q->z-ray.z)<1e-12,
                "Measured fisheye profile lost its analytic native ray");
    }
    require(!measured.model_coordinate({std::sin(1.76),0,std::cos(1.76)}) &&
                !measured.direction({833,496}),"Measured fisheye extrapolated outside calibrated coverage");
    bool rejected=false;
    try {
        // Both endpoint slopes are positive, but the interior folds.
        const FisheyeSensor folded(frame,FisheyeRadialProfile{1.75,{220,-500,1000./3,0}});
    } catch (const std::invalid_argument &) {
        rejected=true;
    }
    require(rejected,"An interior radial fold passed calibration validation");

    const auto angle=.33,s=std::sin(angle),c=std::cos(angle);
    const Homography rotation{c,0,s,0,1,0,-s,0,c};
    const FisheyeOriginalRig seed{FisheyeProjection::equidistant,300./(1.75*frame.height),0,
                                  {identity_homography,rotation},{2./frame.height,-4./frame.height}};
    const std::array<FisheyeImageGrid,2> images{{{frame,frame},{frame,frame}}};
    std::vector<SeriesFitMatch> train,held;
    for (int y=-7;y<=7;++y)
        for (int x=-16;x<=16;++x) {
            const auto ray=angles_direction({x*.08,y*.09});
            const auto a=measured.coordinate(ray);
            const auto b=measured.coordinate({c*ray.x-s*ray.z,ray.y,s*ray.x+c*ray.z});
            if (a && b)
                ((x+y)%4==0 ? held : train).push_back({0,1,{*a,*b},1.});
        }
    const auto fitted=refine_fisheye_profile(images,seed,profile.angle_limit,train);
    require(fitted.profile && fitted.seed_profile && fitted.rank==4 &&
                fitted.final_loss<fitted.initial_loss && held.size()>20,
            "Fixed-camera calibration did not estimate an observable radial profile");
    auto with_unlocated=seed;
    with_unlocated.poses.insert(with_unlocated.poses.begin(),std::nullopt);
    const std::array<FisheyeImageGrid,3> mixed_images{FisheyeImageGrid{{800,600},{7350,9180}},images[0],images[1]};
    auto shifted_train=train;
    for (auto &match:shifted_train) {
        ++match.source;
        ++match.target;
    }
    const auto mixed=refine_fisheye_profile(mixed_images,with_unlocated,profile.angle_limit,shifted_train);
    require(mixed.profile && mixed.profile->coefficients==fitted.profile->coefficients &&
                mixed.final_loss==fitted.final_loss && mixed.steps==fitted.steps,
            "An unlocated original changed the step size of the radial fit");
    for (const auto &p:held)
        require(fisheye_original_error(images,seed,*fitted.profile,p)<.05,
                "Calibrated profile missed an independent analytic correspondence");
}
void rigid_ring() {
    constexpr SeriesFrame frame{641,901};
    constexpr double focal = .43*frame.width;
    constexpr double pi = std::numbers::pi;
    const FisheyeSensor lens(frame,focal,FisheyeProjection::equisolid);
    const std::array<SeriesFrame,4> frames{frame,frame,frame,frame};
    std::vector<SeriesFitMatch> points;
    for (int x = 0; x < 40; ++x)
        for (int y = 0; y < 13; ++y) {
            const auto u = angles_direction({pi*(x*.05-1),y*.16-.96});
            std::array<std::optional<Point2d>,4> projected;
            for (std::size_t i = 0; i < projected.size(); ++i) {
                const auto t = -double(i)*pi/2;
                projected[i] = lens.coordinate({std::cos(t)*u.x+std::sin(t)*u.z,u.y,
                                               -std::sin(t)*u.x+std::cos(t)*u.z});
            }
            for (std::size_t a = 0; a < projected.size(); ++a)
                for (std::size_t b = a+1; b < projected.size(); ++b)
                    if (projected[a] && projected[b]) {
                        auto q = *projected[b];
                        if ((x+3*y)%7 == 0)
                            q.x = std::fmod(q.x+175,frame.width-2);
                        points.push_back({a,b,{*projected[a],q},1});
                    }
        }
    require(points.size() > 200,"Ring test contains too few known intersections");
    // Near-duplicate matches from distinct descriptor levels cannot leak.
    auto alias = points.front();
    alias.points.left.x += .5;
    alias.points.right.y += .5;
    points.push_back(alias);
    const auto review = review_fisheye_rotations(frames,points);
    require(review.projection == FisheyeProjection::equisolid &&
                std::abs(review.focal_per_short_side-.43) < .001 &&
                review.training_graph_connected && review.heldout_graph_connected,
            "Known spherical ring was not recovered with its correct lens or complete graph");
    require(review.claims.front().held_out == review.claims.back().held_out,
            "Two spatially aliased measurements entered different fitting splits");
    const auto closing = std::ranges::find_if(review.pairs,[](const auto &p){return p.first == 0 && p.second == 3;});
    require(closing != review.pairs.end() && closing->global_holdout_supported &&
                closing->global_holdout_inlier_p95 >= 0 && closing->global_holdout_inlier_p95 < .7,
            "Closure on held-out spherical rays differs from the analytic ring");
}
void disconnected() {
    constexpr SeriesFrame frame{641,901};
    const std::array<SeriesFrame,3> frames{frame,frame,frame};
    std::vector<SeriesFitMatch> points;
    for (std::size_t y = 1; y <= 6; ++y)
        for (std::size_t x = 1; x <= 6; ++x) {
            const Point2d p{70.*x,90.*y};
            points.push_back({0,1,{p,p},1});
        }
    const auto review = review_fisheye_rotations(frames,points);
    require(review.optical_to_reference[0] && review.optical_to_reference[1] &&
                !review.optical_to_reference[2] && !review.training_graph_connected && !review.heldout_graph_connected,
            "An isolated frame received a pose or certified the whole scene");
    std::vector<SeriesFitMatch> narrow;
    for (std::size_t i=1;i<=44;++i) {
        const Point2d p{180.,18.*i};
        narrow.push_back({0,1,{p,p},1});
    }
    const auto strip=review_fisheye_rotations(std::span(frames).first<2>(),narrow);
    const auto &support=strip.pairs.front();
    require(!strip.training_graph_connected && !strip.heldout_graph_connected &&
                support.training_support.inliers==support.training &&
                support.local_holdout_support.inliers==support.held_out &&
                support.training_support.status=="insufficient_spatial_extent" &&
                support.local_holdout_support.status=="insufficient_spatial_extent" &&
                support.training_support.first_hull_fraction==0 &&
                support.local_holdout_support.second_hull_fraction==0,
            "A narrow exact overlap lost its rejection reason or passed the unchanged support gate");
    const auto reference=review_fisheye_rotations(std::span(frames).first<2>(),points);
    for (const std::size_t unlocated:{0,1,2}) {
        const std::size_t first=unlocated==0 ? 1 : 0,second=unlocated==2 ? 1 : 2;
        auto mixed=points;
        for (auto &p:mixed) {
            p.source=first;
            p.target=second;
        }
        // Unconfirmed claims fall between existing endpoint groups and one
        // aliases a verified coordinate. The entire frame lacks pair support.
        for (std::size_t i=0;i<6;++i) {
            const Point2d a{i==0 ? 70. : 32.+17*i,90.+21*i},b{207.+41*i,310.-17*i};
            if (first<unlocated)
                mixed.push_back({first,unlocated,{a,b},1});
            else
                mixed.push_back({unlocated,first,{b,a},1});
        }
        const auto with_attachment=review_fisheye_rotations(frames,mixed);
        require(with_attachment.reference_component_refit &&
                    with_attachment.reference_sensor==first &&
                    !with_attachment.optical_to_reference[unlocated] &&
                    with_attachment.optical_to_reference[first]==identity_homography &&
                    with_attachment.optical_to_reference[second]==reference.optical_to_reference[1] &&
                    with_attachment.projection==reference.projection &&
                    with_attachment.focal_per_short_side==reference.focal_per_short_side,
                "Unconfirmed matches changed the solved reference component");
        for (std::size_t i=0;i<points.size();++i) {
            const auto &a=reference.claims[i],&b=with_attachment.claims[i];
            require(a.held_out==b.held_out && a.training_inlier==b.training_inlier &&
                        a.pair_error==b.pair_error && a.global_error==b.global_error,
                    "A rejected attachment changed the reference evidence split");
        }
        const auto pair=[&](std::size_t i,std::size_t j)->const FisheyePairEvidence & {
            return *std::ranges::find_if(with_attachment.pairs,[&](const auto &p) {
                return p.first==std::min(i,j) && p.second==std::max(i,j);
            });
        };
        const auto &a=pair(first,second),&b=pair(first,unlocated);
        require(a.global_holdout_inliers==reference.pairs[0].global_holdout_inliers &&
                    b.training+b.held_out==6 &&
                    b.global_holdout_inliers==0 && !b.used_for_initialization,
                "Reference evidence was not mapped back to the original frame slots");
    }
}
void native_refit(bool shifted = false,bool outside_seed = false,
                  FisheyeRadialPolicy radial = FisheyeRadialPolicy::cubic,bool bounded_profile = false) {
    constexpr SeriesFrame working{641,901},original{3846,5406};
    constexpr double f = .43,bend = .036;
    const bool extended = radial == FisheyeRadialPolicy::quintic;
    const double outer_bend = extended ? -.054 : 0.;
    const Point2d shift = shifted ? Point2d{.008,-.004} : Point2d{};
    const FisheyeRadialProfile exact{1.82,{.77,-.024,-.065,.012}};
    const Point2d native_shift{shift.x*working.width,shift.y*working.width};
    const auto truth=[&] {
        if (!bounded_profile)
            return FisheyeSensor(working,f*working.width,FisheyeProjection::equisolid,bend,native_shift,outer_bend);
        auto optical=exact;
        for (auto &v:optical.coefficients)
            v*=working.width;
        return FisheyeSensor(working,optical,native_shift);
    }();
    const auto yaw = [](double t) {
        return Homography{std::cos(t),0,std::sin(t),0,1,0,-std::sin(t),0,std::cos(t)};
    };
    const std::array<FisheyeImageGrid,3> grids{{{working,original},{working,original},{working,original}}};
    std::vector<SeriesFitMatch> train,check;
    for (int y = -6; y <= 6; ++y)
        for (int x = -10; x <= 10; ++x) {
            const auto d = angles_direction({x*.10,y*.11});
            std::array<std::optional<Point2d>,3> samples;
            for (std::size_t i = 0; i < samples.size(); ++i) {
                const auto t = -.55*i;
                const auto q = truth.coordinate({std::cos(t)*d.x+std::sin(t)*d.z,d.y,-std::sin(t)*d.x+std::cos(t)*d.z});
                if (q && q->x > 10 && q->x < working.width-10 && q->y > 10 && q->y < working.height-10)
                    samples[i] = Point2d{(q->x+.5)*6-.5,(q->y+.5)*6-.5};
            }
            for (std::size_t j = 1; j < samples.size(); ++j)
                if (samples[0] && samples[j])
                    (((x+10)+5*(y+6))%7 == 0 ? check : train).push_back({0,j,{*samples[0],*samples[j]},1});
        }
    FisheyeOriginalRig seed{FisheyeProjection::equisolid,.427,0,
                                 {identity_homography,yaw(outside_seed ? .62 : .56),yaw(1.09)}};
    if (bounded_profile)
        seed.radial_profile=FisheyeRadialProfile{exact.angle_limit,{.765,-.02,-.061,.010}};
    if (outside_seed) {
        const Point2d edge{.25,450};
        const auto r = *truth.direction(edge);
        const auto interior = truth.coordinate({std::cos(.55)*r.x+std::sin(.55)*r.z,r.y,
                                                -std::sin(.55)*r.x+std::cos(.55)*r.z});
        require(interior.has_value(),"Boundary regression lacks an acquired source correspondence");
        const auto native = [](Point2d p){return Point2d{(p.x+.5)*6-.5,(p.y+.5)*6-.5};};
        train.push_back({0,1,{native(*interior),native(edge)},1});
        require(!std::isfinite(fisheye_original_error(grids,seed,train.back())),
                "Boundary regression did not put the initial prediction off the sensor");
    }
    const auto policy = shifted ? FisheyeCentrePolicy::shared : FisheyeCentrePolicy::fixed;
    const auto refined = refine_fisheye_originals(grids,seed,train,policy,radial);
    require(refined.rank == std::size_t(shifted ? 10 : 8)+extended+2*bounded_profile && refined.steps > 0 &&
                refined.rig.poses.front() == seed.poses.front(),
            "Joint native calibration failed to recover the analytic model with a fixed gauge");
    if (bounded_profile) {
        require(refined.rig.radial_profile && refined.rig.radial_profile->angle_limit==exact.angle_limit,
                "Joint refinement changed the measured profile interval");
        for (std::size_t c=0;c<exact.coefficients.size();++c)
            require(std::abs(refined.rig.radial_profile->coefficients[c]-exact.coefficients[c])<1e-6,
                    "Joint refinement did not recover the bounded optical profile");
    } else {
        require(std::abs(refined.rig.focal-f) < 1e-6 && std::abs(refined.rig.radial_bend-bend) < 1e-6,
                "Joint refinement did not recover focal length and radial bend");
    }
    require(std::abs(refined.rig.outer_radial_bend-outer_bend) < 1e-6 &&
                !valid_fisheye_radial_shape(-.15,.15),
            "The estimated outer radial term does not match the analytic or monotonic lens");
    require(std::hypot(refined.rig.centre_shift_per_short_side.x-shift.x,
                       refined.rig.centre_shift_per_short_side.y-shift.y) < 1e-6,
            "Native calibration confused principal-point shift with rotation");
    for (const auto &m : check)
        require(fisheye_original_error(grids,refined.rig,m) < 1e-5,"Native refinement failed on an unseen point");
    if (outside_seed)
        require(fisheye_original_error(grids,refined.rig,train.back()) < 1e-5,
                "A previously off-sensor prediction did not converge to its original observation");

    std::erase_if(train,[](const auto &m){return m.target == 2;});
    const auto unobservable = refine_fisheye_originals(grids,seed,train,policy,radial);
    require(!unobservable.steps && unobservable.rank < unobservable.parameters &&
                unobservable.rig.poses == seed.poses && unobservable.rig.radial_bend == 0,
            "Underconstrained native fit moved a camera or changed the optical model");
}
void separate_dual_optical_centres() {
    constexpr SeriesFrame working{1000,1000},original{3456,3456};
    const FisheyeImageGrid grid{working,original};
    const std::array grids{grid,grid};
    constexpr double focal=.338,bend=-.06,heading=std::numbers::pi-.027;
    const double c=std::cos(heading),s=std::sin(heading);
    const Homography pose{c,0,s,0,1,0,-s,0,c};
    const std::array<Point2d,2> centres{{{.008,-.004},{-.005,.012}}};
    const std::array lens{
        FisheyeSensor(working,focal*working.width,FisheyeProjection::equisolid,bend,{8.,-4.}),
        FisheyeSensor(working,focal*working.width,FisheyeProjection::equisolid,bend,{-5.,12.})
    };
    const auto native=[&](Point2d p) {
        return Point2d{(p.x+.5)*original.width/working.width-.5,(p.y+.5)*original.height/working.height-.5};
    };
    std::vector<SeriesFitMatch> training,holdout;
    for (int ring=-3;ring<=3;++ring) {
        const double z=ring*.048,r=std::sqrt(1.-z*z);
        for (int step=0;step<48;++step) {
            const double angle=step*2.*std::numbers::pi/48.;
            const Direction3d d{r*std::cos(angle),r*std::sin(angle),z};
            const auto a=lens[0].coordinate(d),b=lens[1].coordinate({c*d.x-s*d.z,d.y,s*d.x+c*d.z});
            if (a && b)
                ((step+2*(ring+3))%5 ? training : holdout).push_back({0,1,{native(*a),native(*b)},1.});
        }
    }
    require(training.size()>50 && holdout.size()>10,"Dual optics test lacks observations");
    const FisheyeOriginalRig initial{FisheyeProjection::equisolid,.334,0.,{identity_homography,pose}};
    const auto fit=refine_fisheye_originals(grids,initial,training,FisheyeCentrePolicy::two_views);
    require(fit.steps && fit.rank==9 && fit.parameters==9 && fit.rig.view_centres &&
                fit.rig.poses[0]==initial.poses[0],"Separate centres failed to fit with the original world gauge");
    for (std::size_t i=0;i<centres.size();++i) {
        const auto centre=fit.rig.view_centres->at(i);
        require(std::hypot(centre.x-centres[i].x,centre.y-centres[i].y)<1e-6,
                "Separate optical centres were exchanged or tied together");
    }
    for (const auto &m:holdout)
        require(fisheye_original_error(grids,fit.rig,m)<1e-5,"Separate centres fail on an unseen ray");
    const std::vector<SeriesFitMatch> repeated(12,training.front());
    const auto refused=refine_fisheye_originals(grids,initial,repeated,FisheyeCentrePolicy::two_views);
    require(!refused.steps && !refused.rig.view_centres && refused.rig.poses==initial.poses,
            "Separate centres accepted a rank-deficient set of repeated rays");
}
void displaced_view() {
    constexpr SeriesFrame frame{640,820};
    constexpr double focal = .48;
    const FisheyeSensor sensor(frame,focal*frame.width,FisheyeProjection::equisolid);
    const auto yaw = [](double t) {
        return Homography{std::cos(t),0,std::sin(t),0,1,0,-std::sin(t),0,std::cos(t)};
    };
    const std::array headings{0.,.24,-.29,.39};
    const std::array<FisheyeImageGrid,4> grids{{{frame,frame},{frame,frame},{frame,frame},{frame,frame}}};
    FisheyeOriginalRig rig{FisheyeProjection::equisolid,focal,0,{}};
    for (const auto h : headings)
        rig.poses.push_back(yaw(h));
    // Frame zero deliberately moves so no rule based on input order passes.
    const auto samples = [&](bool displaced) {
        std::array<std::vector<SeriesFitMatch>,2> split;
        for (int j = 0; j < 9; ++j)
            for (int i = 0; i < 11; ++i) {
                const double depth = 1.3+.16*((i+3*j)%9);
                const auto x = (i-5)*.12,y = (j-4)*.12;
                std::array<Point2d,4> points;
                for (std::size_t f = 0; f < points.size(); ++f) {
                    const auto angle = headings[f],offset = f == 0 && displaced ? .24 : 0.;
                    const auto p = sensor.coordinate({std::cos(angle)*(x-offset)-std::sin(angle)*depth,
                                                       y,std::sin(angle)*(x-offset)+std::cos(angle)*depth});
                    require(p.has_value(),"Synthetic displacement observation escaped the acquired frame");
                    points[f] = *p;
                }
                auto &rows = split[(i+2*j)%3 == 0];
                for (std::size_t a = 0; a < points.size(); ++a)
                    for (std::size_t b = a+1; b < points.size(); ++b)
                        rows.push_back({a,b,{points[a],points[b]},1});
            }
        return split;
    };
    const auto moved = samples(true),fixed = samples(false);
    const auto result = audit_fisheye_view_consistency(grids,rig,moved[0],moved[1]);
    require(result.training_outlier == 0 && result.confirmed_outlier == 0,
            "Independent original observations did not isolate the translated view");
    const auto exposure = audit_fisheye_view_consistency(grids,rig,moved[0],fixed[1]);
    require(exposure.training_outlier == 0 && !exposure.confirmed_outlier,
            "The training outlier was confirmed without held-out agreement");
    require(!audit_fisheye_view_consistency(grids,rig,fixed[0],fixed[1]).training_outlier,
            "A valid pure-rotation set acquired a spurious incompatible view");
}
void translated_plane() {
    constexpr SeriesFrame frame{700,900};
    constexpr double f = .47;
    constexpr double shift = .21;
    const FisheyeSensor sensor(frame,f*frame.width,FisheyeProjection::equidistant);
    const auto yaw = [](double t) {
        return Homography{std::cos(t),0,std::sin(t),0,1,0,-std::sin(t),0,std::cos(t)};
    };
    const std::array frames{frame,frame,frame};
    const FisheyeOriginalRig rig{FisheyeProjection::equidistant,f,0,
                                  {identity_homography,yaw(.68),yaw(-.68)}};
    std::vector<FisheyePlaneClaim> claims;
    std::vector<FisheyePlaneClaim> native;
    std::vector<std::size_t> test_inliers,test_outliers;
    for (int y = -4; y <= 4; ++y)
        for (int x = -4; x <= 4; ++x) {
            const Direction3d source{.11*x,.12*y,1};
            // Moving the camera changes the third column of the ray map
            // for the z=1 plane. Point-dependent depths simulate non-plane data.
            const bool outlier = (x+3*y+40)%7 == 0;
            const bool held_out = (x+2*y+20)%3 == 0;
            const auto a = sensor.coordinate(source);
            const Direction3d world{source.x+shift*(outlier ? .25 : 1.),source.y-.06,source.z};
            for (std::size_t j = 0; j < frames.size(); ++j) {
                const auto k = j == 0 ? 0 : j == 1 ? -.68 : .68;
                const auto b = sensor.coordinate({std::cos(k)*world.x+std::sin(k)*world.z,world.y,
                                                  -std::sin(k)*world.x+std::cos(k)*world.z});
                if (!a || !b)
                    continue;
                if (held_out)
                    (outlier ? test_outliers : test_inliers).push_back(claims.size());
                claims.push_back({j,*a,*b,held_out});
                if (!outlier)
                    native.push_back({j,{(a->x+.5)*6-.5,(a->y+.5)*6-.5},
                        {(b->x+.5)*6-.5,(b->y+.5)*6-.5},held_out});
            }
        }
    require(!test_inliers.empty() && !test_outliers.empty(),"Plane oracle lacks independent observations");
    const auto result = fit_fisheye_plane(frame,frames,rig,claims);
    require(result.plane && result.heldout_views == 3 && result.training_views == 3,
            "Translated plane was not recovered across its known views");
    for (const auto i : test_inliers)
        require(result.errors[i] >= 0 && result.errors[i] < 1e-7,"A planar held-out point failed the exact ray oracle");
    for (const auto i : test_outliers)
        require(result.errors[i] < 0 || result.errors[i] > GeometryConfig{}.inlier_threshold,
                "Non-planar points leaked through the unchanged pixel gate");
    for (auto &r : claims)
        if (r.held_out)
            r.reference_pixel = {0,0};
    const auto changed = fit_fisheye_plane(frame,frames,rig,claims);
    require(changed.plane && changed.plane->source_to_world == result.plane->source_to_world,
            "Held-out measurements influenced the plane selection");
    const auto n = result.plane->source_axis;
    require(!result.plane->direction({-n.x,-n.y,-n.z}),"Opposite spherical branch was accepted as observed");

    auto perturbed = *result.plane;
    perturbed.source_to_world[2] += .012*perturbed.source_to_world[8];
    const auto inv = invert_homography(perturbed.source_to_world);
    require(inv.has_value(),"Independent perturbed plane lost invertibility");
    perturbed.world_to_source = *inv;
    // Fix sign from the known, forward-looking planar chart.
    if (perturbed.source_to_world[8]*perturbed.world_to_source[8] < 0)
        for (auto &v : perturbed.world_to_source)
            v = -v;
    constexpr FisheyeImageGrid g{frame,{frame.width*6,frame.height*6}};
    const std::array grids{g,g,g};
    const auto refit = refine_fisheye_original_plane(g,grids,rig,perturbed,native);
    require(refit.steps && refit.final_loss < refit.initial_loss &&
                refit.map.source_axis.x == perturbed.source_axis.x &&
                refit.map.world_axis.y == perturbed.world_axis.y,
            "Native plane fit failed to reduce raw reprojection with fixed hemispheres");
    for (std::size_t i = 0; i < native.size(); ++i)
        if (native[i].held_out)
            require(refit.after[i] >= 0 && refit.after[i] < 1e-5,
                    "Native plane fit missed its exact held-out transfer");

    auto sheared=perturbed;
    sheared.source_to_world[1]+=.06*sheared.source_to_world[8];
    const auto inverse=invert_homography(sheared.source_to_world);
    require(inverse.has_value(),"Metric floor oracle needs a finite seed");
    sheared.world_to_source=*inverse;
    if (sheared.source_to_world[8]*sheared.world_to_source[8]<0)
        for (auto &v:sheared.world_to_source)
            v=-v;
    const auto horizontal=refine_fisheye_horizontal_plane(g,grids,rig,sheared,native,{0,0,1});
    require(horizontal && horizontal->steps && horizontal->final_loss<horizontal->initial_loss,
            "Metric floor did not recover rotation and translation from the sheared seed");
    const auto &h=horizontal->map.world_to_source;
    require(std::abs(h[0]*h[1]+h[3]*h[4]+h[6]*h[7])<1e-12 &&
                std::abs(std::hypot(h[0],h[3],h[6])-std::hypot(h[1],h[4],h[7]))<1e-12,
            "Metric floor emitted a sheared or anisotropic tangent plane");
    for (std::size_t i=0;i<native.size();++i)
        if (native[i].held_out)
            require(horizontal->after[i]>=0 && horizontal->after[i]<1e-5,
                    "Metric floor missed the independent original-pixel oracle");

    const auto world_rotation=yaw(.41);
    const Homography inverse_world{world_rotation[0],world_rotation[3],world_rotation[6],
        world_rotation[1],world_rotation[4],world_rotation[7],world_rotation[2],world_rotation[5],world_rotation[8]};
    auto rotated_rig=rig;
    for (auto &pose:rotated_rig.poses) {
        pose=multiply_homographies(world_rotation,*pose);
        require(pose.has_value(),"Metric floor oracle lost a rotated reference pose");
    }
    const auto rotation_of=[&](Direction3d d) {
        return Direction3d{world_rotation[0]*d.x+world_rotation[2]*d.z,d.y,
                           world_rotation[6]*d.x+world_rotation[8]*d.z};
    };
    const auto forward=multiply_homographies(world_rotation,sheared.source_to_world);
    const auto reverse=multiply_homographies(sheared.world_to_source,inverse_world);
    require(forward && reverse,"Metric floor oracle lost a rotated seed");
    const FisheyePlaneMap rotated{*forward,*reverse,sheared.source_axis,rotation_of(sheared.world_axis)};
    const auto inclined=refine_fisheye_horizontal_plane(g,grids,rotated_rig,rotated,native,rotation_of({0,0,1}));
    require(inclined.has_value(),"Metric floor rejected an arbitrary world reference orientation");
    for (std::size_t i=0;i<native.size();++i)
        if (native[i].held_out)
            require(inclined->after[i]>=0 && inclined->after[i]<1e-5,
                    "World rotation changed the independent pixel geometry of the floor");

    require(!refine_fisheye_horizontal_plane(g,grids,rig,sheared,native,{0,0,0}),
            "Metric floor accepted an undefined normal");
}
void separate_floor_surfaces() {
    constexpr SeriesFrame frame{960,1280};
    constexpr double focal=.63,shift=.32;
    const std::array frames{frame,frame};
    const FisheyeOriginalRig rig{FisheyeProjection::equidistant,focal,0,{identity_homography,identity_homography}};
    const auto sensor=rig.sensor(frame);
    std::vector<FisheyePlaneClaim> rows;
    std::vector<std::size_t> level;
    for (int y=0;y<6;++y)
        for (int x=0;x<8;++x) {
            const std::size_t depth=(x+2*y)%3==0;
            const double z=depth ? 1. : 2.;
            const Direction3d ray{(.10*x-.38)*z,(.14*y-.4)*z,z};
            const auto p=sensor.coordinate(ray);
            const auto q=sensor.coordinate({ray.x+shift,ray.y-.07,ray.z});
            require(p && q,"Surface oracle projected outside its fixture");
            rows.push_back({std::size_t(y%2),*p,*q,(x+3*y)%5==0});
            level.push_back(depth);
        }
    // Isolated arbitrary mismatches are present in both views.
    for (int i=0;i<5;++i) {
        rows.push_back({std::size_t(i%2),{210.+27*i,340.+15*i},{540.-11*i,770.+14*i},false});
        level.push_back(2);
    }
    constexpr FisheyeImageGrid grid{frame,{frame.width*4,frame.height*4}};
    const auto split=discover_fisheye_plane_groups(grid,frames,rig,rows);
    require(!split.budget_limited && split.groups.size()==2,"Two plane structures were not recovered");
    std::array<bool,2> recovered{};
    for (const auto &group:split.groups) {
        const auto side=level[group.members.front()];
        require(side<2 && !recovered[side],"Unexpected or repeated surface in the split");
        recovered[side]=true;
        for (const auto index:group.members)
            require(level[index]==side && !rows[index].held_out,
                    "A wrong level or validation point entered a training group");
        for (std::size_t i=0;i<rows.size();++i) {
            if (!rows[i].held_out || level[i]!=side)
                continue;
            const auto ray=sensor.direction(rows[i].attached);
            const auto mapped=ray ? group.plane.direction(*ray) : std::nullopt;
            const auto q=mapped ? sensor.coordinate(*mapped) : std::nullopt;
            require(q && std::hypot(q->x-rows[i].reference_pixel.x,q->y-rows[i].reference_pixel.y)<1e-6,
                    "A discovered plane failed the independent calibrated ray fixture");
        }
    }
    std::vector<FisheyePlaneClaim> repeated;
    for (const auto &row:std::span(rows).first(6))
        for (int i=0;i<10;++i)
            repeated.push_back({row.reference,row.attached,row.reference_pixel,false});
    const auto aliases=discover_fisheye_plane_groups(grid,frames,rig,repeated);
    require(aliases.hypotheses==0 && aliases.groups.empty(),
            "Repeated descriptors were counted as independent plane support");
}
void attachment_principal_point() {
    constexpr SeriesFrame working{800,1000};
    constexpr FisheyeImageGrid grid{working,{3200,4000}};
    constexpr Point2d offset{.014,-.019};
    constexpr double focal=.52;
    const FisheyeOriginalRig rig{FisheyeProjection::equidistant,focal,0,
                                 {identity_homography,identity_homography}};
    constexpr double radial_scale=.973;
    const auto reference=rig.sensor(working);
    const auto attachment=FisheyeAttachmentOptics{offset,radial_scale}.sensor(working,rig);
    const std::array frames{grid,grid};
    const auto native=[](Point2d p){return Point2d{(p.x+.5)*4-.5,(p.y+.5)*4-.5};};
    std::vector<FisheyePlaneClaim> observations;
    for (int y=-4;y<=4;++y)
        for (int x=-4;x<=4;++x) {
            const auto a=attachment.coordinate({.19*x,.21*y,1.});
            const auto b=reference.coordinate({.19*x+.15,.21*y-.055,1.});
            require(a && b,"Attachment centre oracle left an acquired image");
            observations.push_back({std::size_t((x+y+8)%2),native(*a),native(*b),(x+2*y+20)%3==0});
        }
    const Homography forward{1,0,.15,0,1,-.055,0,0,1};
    const Homography inverse{1,0,-.15,0,1,.055,0,0,1};
    const FisheyePlaneMap seed{forward,inverse,{0,0,1},{0,0,1}};
    constexpr auto policy=FisheyeAttachmentFit::centre_and_scale;
    const auto fit=refine_fisheye_attachment_optics(grid,frames,rig,seed,observations,policy);
    require(fit && fit->attachment_optics && fit->steps,"Attachment-only optical model did not converge");
    const auto centre=fit->attachment_optics->centre_shift_per_short_side;
    require(std::hypot(centre.x-offset.x,centre.y-offset.y)<1e-7 &&
                std::abs(fit->attachment_optics->radial_scale-radial_scale)<1e-7,
            "Attachment-only principal point and scale were not recovered");
    for (std::size_t i=0;i<observations.size();++i)
        if (observations[i].held_out)
            require(fit->after[i]>=0 && fit->after[i]<1e-4,"Attachment principal point missed independent pixels");
    auto repeated=observations[1];
    repeated.held_out=false;
    const std::vector<FisheyePlaneClaim> deficient(10,repeated);
    require(!refine_fisheye_attachment_optics(grid,frames,rig,seed,deficient,policy),
            "A single repeated ray fixed an unobservable attachment optical centre");
}
void floor_raster_orientation() {
    constexpr SeriesFrame frame{641,901};
    constexpr double f = .43;
    constexpr Point2d shift{.012,.007};
    const auto reference = FisheyeSensor(frame,f*frame.width,FisheyeProjection::equisolid,0,
                                         {shift.x*frame.width,shift.y*frame.width});
    const auto attached = FisheyeSensor(frame,f*frame.width,FisheyeProjection::equisolid,0,
                                        {-shift.x*frame.width,-shift.y*frame.width});
    const std::array<SeriesFrame,2> frames{frame,frame};
    const FisheyeOriginalRig rig{FisheyeProjection::equisolid,f,0,
                                 {identity_homography,identity_homography},shift};
    const FisheyeImageGrid g{frame,{frame.width*5,frame.height*5}};
    const std::array grids{g,g};
    std::vector<FisheyePlaneClaim> work,native;
    for (int y = -4; y <= 4; ++y)
        for (int x = -4; x <= 4; ++x) {
            const auto a = attached.coordinate({.14*x,.13*y,1});
            const auto b = reference.coordinate({.14*x+.21,.13*y-.07,1});
            if (!a || !b)
                continue;
            const auto held = (x+2*y+30)%4 == 0;
            const std::size_t slot = (x+y+10)%2;
            work.push_back({slot,*a,*b,held});
            native.push_back({slot,{(a->x+.5)*5-.5,(a->y+.5)*5-.5},
                                   {(b->x+.5)*5-.5,(b->y+.5)*5-.5},held});
        }
    const auto fit = review_fisheye_plane_orientation(g,grids,rig,work,native);
    require(fit.selected == 2 && fit.trials[2].original.has_value(),
            "Ground plane did not recover the actual raster rotation");
    for (std::size_t i = 0; i < native.size(); ++i)
        if (native[i].held_out)
            require(std::abs(fit.trials[2].original->after[i]) < 1e-6 &&
                        fit.trials[2].original->after[i] >= 0,
                    "Shifted attachment missed independent pixel transfer");
    for (auto &r : work)
        if (r.held_out)
            r.reference_pixel = {0,0};
    for (auto &r : native)
        if (r.held_out)
            r.reference_pixel = {0,0};
    const auto changed = review_fisheye_plane_orientation(g,grids,rig,work,native);
    require(changed.selected == fit.selected &&
                changed.trials[2].original->final_loss == fit.trials[2].original->final_loss &&
                changed.trials[2].original->map.source_to_world == fit.trials[2].original->map.source_to_world,
            "Changing held-out matches influenced the selected raster orientation");
}
void optical_aperture() {
    constexpr std::size_t w = 311,h = 277;
    constexpr Point2d centre{148,142};
    constexpr double radius = 113;
    RgbImage image{w,h,std::vector<std::uint8_t>(3*w*h)};
    for (std::size_t y = 0; y < h; ++y)
        for (std::size_t x = 0; x < w; ++x) {
            const auto distance = std::hypot(x-centre.x,y-centre.y);
            if (distance < radius && distance > 38)
                std::fill_n(image.pixels.begin()+3*(y*w+x),3,160);
        }
    const auto measured = measure_fisheye_aperture(image);
    require(measured.aperture.has_value(),"Known circular crop was not recovered");
    const auto &a = *measured.aperture;
    require(std::hypot(a.centre.x-centre.x,a.centre.y-centre.y) < 1.5 &&
                std::abs(a.measured_radius-radius) < 1.5 && a.usable_radius < radius && a.usable_radius > 108,
            "Fisheye crop calibration disagrees with known native geometry");
    require(a.contains_interpolation_taps(centre),"Dark scene detail inside a circle was interpreted as missing");
    require(!a.contains_interpolation_taps({centre.x+radius,centre.y}),"An exterior pixel escaped the circle");
    for (std::size_t y=130;y<154;++y)
        for (std::size_t x=246;x<259;++x)
            std::fill_n(image.pixels.begin()+3*(y*w+x),3,std::uint8_t(9));
    require(measured_fisheye_falloff(image,a,measured.step,0)==0,
            "A dark scene detail at the optical rim was mistaken for radial falloff");
    for (std::size_t y=0;y<h;++y)
        for (std::size_t x=0;x<w;++x) {
            const auto depth=a.usable_radius-std::hypot(x-a.centre.x,y-a.centre.y);
            const auto light=.4*std::clamp((depth+6.)/30.,0.,1.);
            const auto code=std::uint8_t(std::lround(255*linear_to_srgb(light)));
            std::fill_n(image.pixels.begin()+3*(y*w+x),3,code);
        }
    const auto dim=measured_fisheye_falloff(image,a,measured.step,0);
    require(dim>=7 && dim<=10,"The independently measured half-light band missed the known optical falloff");
    std::ranges::fill(image.pixels,35);
    const auto flat = measure_fisheye_aperture(image);
    require(!flat.aperture && !flat.rectangular_corners,"A flat bright frame produced false aperture evidence");
    std::ranges::fill(image.pixels,0);
    require(!measure_fisheye_aperture(image).aperture,"A fully dark image produced a fake rim");
    constexpr CircularFisheyeAperture cropped{{125.5,159.5},149,141};
    constexpr std::size_t wide=252,tall=320;
    RgbImage hooded{wide,tall,std::vector<std::uint8_t>(3*wide*tall,16)};
    for (std::size_t y=0;y<tall;++y)
        for (std::size_t x=0;x<wide;++x) {
            const double distance=std::hypot(x-cropped.centre.x,y-cropped.centre.y);
            if (distance<cropped.measured_radius)
                std::fill_n(hooded.pixels.begin()+3*(y*wide+x),3,std::uint8_t{150});
        }
    require(supports_relative_fisheye_disk(hooded,cropped,1),
            "Clipped optical arcs lost the contrast evidence for their inner disk");
    require(!supports_relative_fisheye_disk(hooded,{{125.5,159.5},149,120},1),
            "A small circle used truncated-optics evidence");
    require(!measure_fisheye_aperture(hooded,true).aperture,
            "A crop without near-black pixels unexpectedly supplied a hard-rim candidate");
    const auto relative=measure_fisheye_aperture(hooded,true,true);
    require(relative.aperture && relative.used_relative_profile &&
                relative.aperture->contains_interpolation_taps(cropped.centre) &&
                !relative.aperture->contains_interpolation_taps({cropped.centre.x,0.}),
            "Relative search lost the clipped disk or admitted the exterior");
    std::ranges::fill(hooded.pixels,150);
    require(!supports_relative_fisheye_disk(hooded,cropped,1),
            "The relative proof accepted a flat raster");
    require(!measure_fisheye_aperture(hooded,true,true).aperture,
            "Relative search inferred a lens disk on a flat raster");

    constexpr std::size_t sensor_width=512,sensor_height=400;
    constexpr CircularFisheyeAperture centre_disk{{255.5,199.5},244.,197.5};
    RgbImage halo{sensor_width,sensor_height,std::vector<std::uint8_t>(3*sensor_width*sensor_height)};
    for (std::size_t y=0;y<sensor_height;++y)
        for (std::size_t x=0;x<sensor_width;++x) {
            const auto r=std::hypot(x-centre_disk.centre.x,y-centre_disk.centre.y);
            const std::uint8_t value=r<244. ? 130 : r<265. ? 70 : 12;
            std::fill_n(halo.pixels.begin()+3*(y*sensor_width+x),3,value);
        }
    require(supports_sensor_border_fisheye_disk(halo,centre_disk,1.),
            "The reflected annulus masked the independent dark sensor border");
    auto too_wide=centre_disk;
    too_wide.usable_radius+=1.;
    require(!supports_sensor_border_fisheye_disk(halo,too_wide,1.),
            "The border proof admitted pixels beyond its conservative central disk");
    std::ranges::fill(halo.pixels,16);
    require(!supports_sensor_border_fisheye_disk(halo,centre_disk,1.),
            "A flat sensor border invented a central disk");

}
void rectangular_aperture() {
    constexpr std::size_t w = 311,h = 277;
    RgbImage image{w,h,std::vector<std::uint8_t>(3*w*h)};
    for (std::size_t y = 0; y < h; ++y)
        for (std::size_t x = 0; x < w; ++x)
            std::fill_n(image.pixels.begin()+3*(y*w+x),3,std::uint8_t(40+x/4+y/5));
    const auto rectangle = measure_fisheye_aperture(image);
    require(!rectangle.aperture && rectangle.rectangular_corners == std::array<std::size_t,4>{9,9,9,9},
            "Original border observations did not confirm a sensor-filled rectangle");
    const FisheyeAcquiredAperture support{w,h,{}};
    require(support.contains_interpolation_taps({310,276}) &&
                !support.contains_interpolation_taps({310.01,276}) &&
                support.covers_cell({305,271},100,.02,1.2,.005) &&
                !support.covers_cell({309.9,275.9},100,.02,1.2,.005),
            "Rectangular support extends beyond acquired taps or a whole safe angular cell");
    for (std::size_t y = 0; y < 12; ++y)
        std::fill_n(image.pixels.begin()+3*(y*w),3*12,std::uint8_t(0));
    require(!measure_fisheye_aperture(image).rectangular_corners,
            "A dark corner was extrapolated into the sensor rectangle");
    const auto inset=measure_rectangular_aperture_inset(image);
    require(inset && *inset>=12,"A local dark corner discarded the verified sensor interior");
    const auto edge=double(*inset);
    const FisheyeAcquiredAperture interior{w,h,{},*inset};
    require(interior.contains_interpolation_taps({edge,edge}) &&
                !interior.contains_interpolation_taps({edge-.01,edge}) &&
                !interior.covers_cell({edge,edge},100,0,.2,.01),
            "An optically unresolved fringe was admitted by the inset rectangle");
    const auto regions=measure_rectangular_aperture_regions(image);
    const FisheyeAcquiredAperture local{w,h,{},0,regions};
    require(!regions.empty() && local.contains_interpolation_taps({155,138}) &&
                !local.contains_interpolation_taps({2,2}),
            "Local rectangles lost the lit interior or admitted the unresolved corner");
    const FisheyeAcquiredAperture adjacent{16,16,{},0,{{0,0,4,4},{5,0,9,4}}};
    require(adjacent.contains_interpolation_taps({4,2}) && adjacent.contains_interpolation_taps({5,2}) &&
                !adjacent.contains_interpolation_taps({4.5,2}) &&
                !adjacent.covers_cell({4,2},100,0,.2,.001),
            "A footprint crossed between two independently measured regions");
    std::ranges::fill(image.pixels,0);
    require(!measure_rectangular_aperture_inset(image) && measure_rectangular_aperture_regions(image).empty(),
            "Rectangular support certified a blank source");
}
void reflected_optical_aperture(bool lifted_black = false) {
    constexpr std::size_t w = 337,h = 325;
    constexpr Point2d centre{166,163};
    constexpr double radius = 113;
    RgbImage image{w,h,std::vector<std::uint8_t>(3*w*h,lifted_black ? 6 : 0)};
    for (std::size_t y = 0; y < h; ++y)
        for (std::size_t x = 0; x < w; ++x) {
            const auto dx = x-centre.x, dy = y-centre.y;
            const auto distance = std::hypot(dx,dy);
            const auto variation = std::cos(4*std::atan2(dy,dx));
            const auto reflection = 141+10*variation;
            const auto offset = 3*(y*w+x);
            if (distance < radius)
                std::fill_n(image.pixels.begin()+offset,3,150);
            else if (std::abs(distance-reflection) < 4)
                image.pixels[offset] = 39;
            else if (lifted_black && distance < radius+8+5*variation)
                std::fill_n(image.pixels.begin()+offset,3,12);
        }
    const auto measured = measure_fisheye_aperture(image);
    require(measured.used_inner_rim && measured.aperture.has_value(),
            "An irregular external reflection hid the independent aperture boundary");
    require(measured.border_black_level == (lifted_black ? 6 : 0),
            "The black point was not measured on the original border");
    const auto &a = *measured.aperture;
    require(std::hypot(a.centre.x-centre.x,a.centre.y-centre.y) < 1.5 &&
                std::abs(a.measured_radius-radius) < 1.5 && a.usable_radius < radius && a.usable_radius > 108,
            "The exterior reflection was included in the inferred optical opening");
}
void optical_cell_bound() {
    constexpr CircularFisheyeAperture a{{100,100},90,88};
    require(a.contains_interpolation_taps({188,100}) && !a.contains_interpolation_taps({187.99,100.05}),
            "Bilinear support used the centre instead of all nonzero original taps");
    require(fisheye_aperture_covers_cell(a,201,201,{100,100},90,.05,0,.006),
            "An interior cell was left uncertified");
    require(!fisheye_aperture_covers_cell(a,201,201,{187,100},90,.05,1,.006),
            "A near-boundary cell crossed the certified optical circle");
    require(!fisheye_aperture_covers_cell(a,112,201,{110.99,100},90,0,.4,.006),
            "A cell crossed the acquired sensor edge");
    const FisheyeAcquiredAperture rectangle{201,201,{}};
    require(rectangle.covers_cell({199.2,100},100,0,0,.006) &&
                !rectangle.covers_cell({199.2,100},100,0,0,.006,.08),
            "Cell coverage ignored the outer radial derivative near an acquired edge");

    constexpr CircularFisheyeAperture rim{{8.5,8.5},7.4,3};
    RgbImage original{17,17,std::vector<std::uint8_t>(3*17*17,100)};
    constexpr Point2d near_rim{13.2,8.25};
    require(!rim.contains_interpolation_taps(near_rim) &&
                rim.observed_rim_contains_taps(original,near_rim,.2,6),
            "An illuminated connection to the verified optical interior was lost");
    original.pixels[3*(8*17+12)+1] = 14;
    require(!rim.observed_rim_contains_taps(original,near_rim,.2,6),
            "A black channel between the sample taps and the optical interior was ignored");
    original.pixels[3*(8*17+8)] = 0;
    require(rim.observed_rim_contains_taps(original,{8,8},0,6) &&
                !rim.observed_rim_contains_taps(original,{15.8,8},0,6) &&
                !rim.observed_rim_contains_taps(original,{16,8},.5,6),
            "Native rim proof ignored the sensor or measured optical radius");
    original.pixels[3*(8*17+12)+1] = 8;
    require(illuminated_fisheye_taps(original,{11,8}) && !illuminated_fisheye_taps(original,{11.5,8}) &&
                !illuminated_fisheye_taps(original,{-0.1,8}),
            "Local illumination lost an acquired sample or admitted a dark or unobserved tap");
}
void spherical_floor_patch() {
    constexpr std::size_t w = 32,h = 16;
    const FloorRgb wood{.30,.24,.18},dark{.02,.02,.02},reflection{.60,.55,.50};
    std::vector<std::optional<FloorRgb>> fixed(w*h,wood),moved(w*h,wood);
    std::vector<std::uint8_t> hull(w*h,1);
    for (std::size_t y = 9; y <= 13; ++y)
        for (const auto x : {0U,1U,2U,30U,31U})
            fixed[y*w+x] = dark;
    fixed[11*w] = reflection;
    moved[11*w+15] = dark;
    const auto seed = 12*w;
    const auto clear = select_fisheye_floor_patch(w,h,fixed,moved,hull,seed);
    require(clear.status == "floor_patch_seam_closed" && clear.replaced_centres == 25 &&
                clear.mask[11*w] && clear.mask[12*w+31] && !clear.mask[11*w+15] &&
                clear.maximum_seam_excess <= .06,
            "Floor patch lost a wrap span, left an enclosed reflection or selected the shifted object");
    moved[seed+1].reset();
    const auto missing = select_fisheye_floor_patch(w,h,fixed,moved,hull,seed);
    require(!missing.replaced_centres && missing.status == "floor_seed_not_supported",
            "Floor patch escaped an unsupported neighbour to create an unmeasured boundary");
    moved[seed+1] = wood;
    moved[seed] = FloorRgb{1,1,1};
    require(!select_fisheye_floor_patch(w,h,fixed,moved,hull,seed).replaced_centres,
            "Floor patch selected a newly saturated source at its seed");

    // The two-cell hole crosses the horizontal wrap, but the separate hole
    // elsewhere must stay untouched.
    std::ranges::fill(fixed,wood);
    std::ranges::fill(moved,wood);
    fixed[seed].reset();
    fixed[seed+w-1].reset();
    fixed[3*w+10].reset();
    const auto filled=select_fisheye_floor_patch(w,h,fixed,moved,hull,seed);
    require(filled.status=="floor_hole_seam_closed" && filled.filled_centres==2 &&
                filled.replaced_centres==2 && filled.seam_edges==6 && filled.mask[seed+w-1] &&
                !filled.mask[3*w+10],"Floor fill changed connectivity or an unrelated hole");
    hull[seed+w-1]=0;
    require(!select_fisheye_floor_patch(w,h,fixed,moved,hull,seed).filled_centres,
            "Floor fill truncated an incompletely observed hole");
    hull[seed+w-1]=1;
    moved[seed+1].reset();
    require(!select_fisheye_floor_patch(w,h,fixed,moved,hull,seed).filled_centres,
            "Floor fill crossed an unmeasured original boundary");
    moved[seed+1]=dark;
    require(!select_fisheye_floor_patch(w,h,fixed,moved,hull,seed).filled_centres,
            "Floor fill accepted conflicting overlap colour");
    moved[seed+1]=wood;
    fixed[seed+1]=dark;
    const auto extended=select_fisheye_floor_patch(w,h,fixed,moved,hull,seed);
    require(extended.status=="floor_hole_seam_closed_with_overlap" && extended.filled_centres==2 &&
                extended.replaced_centres==3 && extended.seam_edges==8 && extended.mask[seed+1] &&
                !extended.mask[seed+2] && !extended.mask[3*w+10],
            "Floor fill did not select the least verified overlap around the hole");
    hull[seed+1]=0;
    require(!select_fisheye_floor_patch(w,h,fixed,moved,hull,seed).filled_centres,
            "Floor overlap escaped its verified footprint");
    hull[seed+1]=1;
    fixed[seed+2].reset();
    require(!select_fisheye_floor_patch(w,h,fixed,moved,hull,seed).filled_centres,
            "Floor overlap joined a separate transparent component");

    const FisheyePlaneMap forward{identity_homography,identity_homography,{0,0,1},{0,0,1}};
    const FisheyeOriginalRig optics{FisheyeProjection::equidistant,.45,0,{},{}};
    const FisheyeImageGrid grid{{640,480},{640,480}};
    constexpr std::size_t sphere_w=1024,sphere_h=512,axis_pixel=256*sphere_w+512;
    const auto cell=project_fisheye_floor_cell(forward,optics,grid,{640,480,{}},axis_pixel,sphere_w,sphere_h);
    require(cell && cell->native_radius>0,"An interior angular cell has no original support");
    const FisheyeAcquiredAperture narrow{640,480,CircularFisheyeAperture{{319.5,239.5},3,3}};
    require(narrow.contains_interpolation_taps(cell->native_centre) &&
            !project_fisheye_floor_cell(forward,optics,grid,narrow,axis_pixel,sphere_w,sphere_h),
            "A valid centre was treated as a complete optical cell");
    require(!project_fisheye_floor_cell(forward,optics,grid,{640,480,{}},256*sphere_w,sphere_w,sphere_h),
            "Floor coverage escaped the signed plane hemisphere");

    const Homography down_chart{1,0,0,0,0,1,0,-1,0};
    RgbImage owners{w,h,std::vector<std::uint8_t>(3*w*h,1)};
    require(!locate_fisheye_floor_gap(owners,down_chart),"A covered floor has no missing component");
    owners.pixels[3*seed+1]=0;
    owners.pixels[3*(seed+w-1)+1]=0;
    owners.pixels[3*(3*w+10)+1]=0;
    const auto gap=locate_fisheye_floor_gap(owners,down_chart);
    require(gap && gap->cells.size()==2 && gap->observed_boundary.size()==6 &&
                std::ranges::find(gap->cells,seed+w-1)!=gap->cells.end(),
            "The physical floor gap lost a wrapped neighbour or included a separate component");

    std::ranges::fill(owners.pixels,1);
    std::ranges::fill(fixed,wood);
    std::ranges::fill(moved,wood);
    fixed[6*w+6]=reflection;
    fixed[6*w+11]=dark;
    owners.pixels[3*(4*w+w-1)+1]=2;
    auto replaced=std::vector<std::uint8_t>(w*h);
    replaced[6*w+17]=1;
    const auto donors=select_fisheye_floor_donors(owners,fixed,moved,hull,replaced);
    require(donors[2*w+4]==255 && !donors[6*w+5] && !donors[6*w+10] && !donors[4*w] && !donors[6*w+18],
            "A floor donor reused a bright or dark discrepancy, a wrapped seam or a replaced pixel");
}

void floor_preview() {
    constexpr std::size_t w=128,h=64;
    std::vector<std::uint8_t> rgba(4*w*h);
    for (std::size_t p=0;p<w*h;++p) {
        rgba[4*p]=80;
        rgba[4*p+1]=120;
        rgba[4*p+2]=180;
        rgba[4*p+3]=255;
    }
    const auto down=equirectangular_direction({-.5,52},w,h);
    const auto p=52*w,q=p+w-1;
    const auto sky=11*w+63;
    rgba[4*p+3]=0;
    rgba[4*q]=200;
    rgba[4*q+3]=64;
    rgba[4*sky+3]=0;
    const auto snapshot=rgba;
    const auto preview=infer_floor_preview(w,h,rgba,down);
    require(rgba==snapshot && preview.floor_components==1 && preview.accepted_components==1 &&
                preview.control_masks>=3 && preview.pixels.size()==2,
            "The wrapped preview lost the floor component or edited the source");
    const auto expected=std::lround(255*linear_to_srgb(
        std::lerp(srgb_to_linear(80./255),srgb_to_linear(200./255),64./255)));
    require(preview.pixels[0].index==p && preview.pixels[0].rgb==std::array<std::uint8_t,3>{80,120,180} &&
                preview.pixels[0].inferred_alpha==255 && preview.pixels[1].index==q &&
                preview.pixels[1].rgb[0]==expected && preview.pixels[1].inferred_alpha==191,
            "The preview lost measured partial colour or attributed values outside the requested mask");

    for (std::size_t i=0;i<w*h;++i) {
        const std::uint8_t value=((i/w+i%w)%2) ? 230 : 16;
        std::fill_n(rgba.begin()+4*i,3,value);
        rgba[4*i+3]=255;
    }
    const auto centred=equirectangular_direction({64,50},w,h);
    rgba[4*(50*w+64)+3]=0;
    const auto rough=infer_floor_preview(w,h,rgba,centred);
    require(rough.pixels.empty() && rough.failed_control_components==1 && rough.control_masks>=3,
            "Local interpolation accepted a floor whose hidden controls cannot be predicted");
    for (std::size_t y=42;y<59;++y)
        for (std::size_t x=56;x<73;++x)
            rgba[4*(y*w+x)+3]=0;
    const auto large=infer_floor_preview(w,h,rgba,centred);
    require(large.pixels.empty() && large.oversized_components==1 && !large.control_masks,
            "The local solver accepted a large unobserved region");
}

void guided_floor_preview() {
    constexpr std::size_t w=128,h=64;
    const auto down=equirectangular_direction({-.5,50},w,h);
    std::vector<std::uint8_t> truth(4*w*h);
    FloorPreviewGuide guide{w,h,4,truth};
    const auto wrap=[](int x){return std::size_t((x+int(w))%int(w));};
    for (std::size_t y=0;y<h;++y)
        for (std::size_t x=0;x<w;++x) {
            const auto p=x+y*w;
            const auto code=std::uint8_t(((x/3+y/3)%2) ? 90:163);
            for (std::size_t c=0;c<3;++c) {
                truth[4*p+c]=code+3*c;
                const auto linear=srgb_to_linear(truth[4*p+c]/255.);
                guide.rgba[4*p+c]=std::uint8_t(std::lround(255*linear_to_srgb(linear*.97)));
            }
            truth[4*p+3]=guide.rgba[4*p+3]=255;
        }
    auto observed=truth;
    std::vector<std::size_t> hole;
    for (std::size_t y=42;y<59;++y)
        for (int x=-8;x<=8;++x) {
            const auto p=y*w+wrap(x);
            observed[4*p+3]=x==0 && y==50 ? 64:0;
            hole.push_back(p);
        }
    const auto immutable=observed;
    const auto solved=infer_floor_preview(w,h,observed,down,&guide);
    require(solved.pixels.size()==hole.size() && solved.guided_components==1 &&
                solved.guided_control_masks>=3 && solved.guided_control_passes==solved.guided_control_masks &&
                solved.candidate_pixels.empty() && immutable==observed,
            "Guided preview did not restore a bracketed, textured floor across the longitude seam");
    for (const auto &p:solved.pixels)
        for (std::size_t c=0;c<3;++c)
            require(std::abs(int(p.rgb[c])-int(truth[4*p.index+c]))<=3 &&
                        p.inferred_alpha==255-immutable[4*p.index+3],
                    "Guided preview copied the wrong RGB or inferred fraction");
    for (std::size_t p=0;p<w*h;++p)
        std::fill_n(guide.rgba.begin()+4*p,3,std::uint8_t(121));
    const auto disputed=infer_floor_preview(w,h,observed,down,&guide);
    require(disputed.pixels.empty() && disputed.candidate_pixels.size()==hole.size() &&
                disputed.guided_control_masks>=3 && disputed.guided_control_passes<disputed.guided_control_masks &&
                disputed.failed_control_components==1 && immutable==observed,
            "A guide that fails real hidden controls escaped the candidate output");
    auto fringe=observed;
    for (std::size_t p=0;p<w*h;++p) {
        std::fill_n(fringe.begin()+4*p,3,std::uint8_t(148));
        std::fill_n(guide.rgba.begin()+4*p,3,std::uint8_t(148));
    }
    std::vector<std::size_t> dark_border;
    for (int y=41;y<=59;++y)
        for (int x=-9;x<=9;++x)
            if (y==41 || y==59 || x==-9 || x==9) {
                const auto p=std::size_t(y)*w+wrap(x);
                dark_border.push_back(p);
                std::fill_n(fringe.begin()+4*p,3,std::uint8_t(45));
            }
    constexpr auto dark_partial=std::size_t(50)*w;
    std::fill_n(fringe.begin()+4*dark_partial,3,std::uint8_t(45));
    const auto far=std::size_t(50)*w+40;
    std::fill_n(fringe.begin()+4*far,3,std::uint8_t(45));
    const auto fringe_before=fringe;
    const auto moved=infer_floor_preview(w,h,fringe,down,&guide);
    require(moved.seam_shifted_components==1 && moved.seam_replaced_observed==dark_border.size() &&
                moved.seam_pixels.size()==hole.size()+dark_border.size() && fringe==fringe_before &&
                moved.seam_guide_registration.size()==1 && !moved.seam_guide_registration.front().supported,
            "The optional seam moved outside the connected dark outline or modified original RGB");
    for (const auto p:dark_border) {
        const auto q=std::ranges::find(moved.seam_pixels,p,&FloorPreviewPixel::index);
        require(q!=moved.seam_pixels.end() && q->inferred_alpha==255 && q->rgb[0]==148,
                "A replaced opaque sample was missing from the seam provenance mask");
    }
    const auto partial=std::ranges::find(moved.seam_pixels,dark_partial,&FloorPreviewPixel::index);
    require(moved.seam_replaced_partial==1 && partial!=moved.seam_pixels.end() &&
                partial->inferred_alpha==255 && partial->rgb[0]==148,
            "The old dark fractional border leaked into the moved seam preview");
    require(std::ranges::find(moved.seam_pixels,far,&FloorPreviewPixel::index)==moved.seam_pixels.end(),
            "A disconnected dark detail was replaced along with the floor boundary");
    std::fill_n(fringe.begin()+4*(std::size_t(41)*w),3,std::uint8_t(240));
    const auto blocked=infer_floor_preview(w,h,fringe,down,&guide);
    require(blocked.seam_pixels.empty(),
            "The shifted seam darkened a brighter observed feature");

    auto shadow=observed;
    for (std::size_t i=0;i<w*h;++i) {
        std::fill_n(guide.rgba.begin()+4*i,3,std::uint8_t(155));
        if (shadow[4*i+3]==255)
            std::fill_n(shadow.begin()+4*i,3,std::uint8_t(25));
    }
    const auto screened=infer_floor_preview(w,h,shadow,down,&guide);
    const auto &rendered=screened.pixels.empty() ? screened.candidate_pixels : screened.pixels;
    constexpr auto centre=49*w;
    const auto inside=std::ranges::find(rendered,centre,&FloorPreviewPixel::index);
    require(inside!=rendered.end() && inside->rgb[0]>45,
            "A dark boundary overrode the donor deep inside the gap");

    guide.rgba[4*hole.front()+3]=0;
    const auto missing=infer_floor_preview(w,h,observed,down,&guide);
    require(missing.pixels.empty() && missing.candidate_pixels.empty() && missing.unsupported_components==1,
            "Guided reconstruction inferred pixels where its source had no observations");
}

void floor_seam_crossing() {
    constexpr std::size_t w=192,h=96;
    const auto down=equirectangular_direction({96,54},w,h);
    const auto encode=[](double value) {
        return std::uint8_t(std::lround(255*linear_to_srgb(value)));
    };
    std::vector<std::uint8_t> observed(4*w*h);
    FloorPreviewGuide guide{w,h,4,observed};
    for (std::size_t p=0;p<w*h;++p) {
        const int x=int(p%w)-96,y=int(p/w)-54;
        const auto distance=std::remainder(x-.34*y,12.);
        const auto joints=.115*std::exp(-.5*distance*distance);
        const auto floor=.31-joints+.011*std::sin(.35*x+.52*y);
        const auto donor=floor+.045+.035*std::sin(.76*x+.16*y);
        const auto border=std::max(std::abs(x),std::abs(y));
        for (std::size_t c=0;c<3;++c) {
            observed[4*p+c]=encode(border==12 ? floor*.2 : floor+.004*c);
            guide.rgba[4*p+c]=encode(donor+.004*c);
        }
        observed[4*p+3]=border<=11 ? 0 : 255;
        guide.rgba[4*p+3]=255;
    }
    const auto original=observed;
    const auto result=infer_floor_preview(w,h,observed,down,&guide);
    require(result.seam_crossing_components==1 && result.seam_control_masks>=3 &&
                result.seam_control_passes==result.seam_control_masks &&
                result.maximum_crossing_rmse_after<result.maximum_crossing_rmse_before,
            "Shared floor joints did not survive the seam transition in independent controls");
    require(result.seam_pixels.empty() && !result.seam_candidate_pixels.empty() && observed==original,
            "Lower gradient error promoted an unverified change to observed coverage");
}

void floor_seam_angular_reach() {
    constexpr std::size_t w=256,h=128;
    constexpr int tip_x=165,tip_y=119;
    const auto down=equirectangular_direction({127.5,114},w,h);
    std::vector<std::uint8_t> observed(4*w*h,148);
    for (std::size_t p=0;p<w*h;++p)
        observed[4*p+3]=255;
    const FloorPreviewGuide guide{w,h,4,observed};
    for (int row=106;row<=122;++row)
        for (int col=120;col<=136;++col)
            observed[4*(std::size_t(row)*w+col)+3]=0;
    for (int row=118;row<=120;++row)
        for (int col=137;col<=168;++col)
            std::fill_n(observed.begin()+4*(std::size_t(row)*w+col),3,std::uint8_t(40));
    const auto original=observed;
    const auto proof=infer_floor_preview(w,h,observed,down,&guide);
    const auto tip=std::ranges::find(proof.seam_pixels,std::size_t(tip_y)*w+tip_x,&FloorPreviewPixel::index);
    require(tip!=proof.seam_pixels.end() && tip->rgb[0]==148 && tip->inferred_alpha==255 &&
                proof.seam_shifted_components==1 && observed==original,
            "The floor seam used longitude pixels as distances near the pole");
}

void floor_guide_registration() {
    constexpr std::size_t w=256,h=128;
    constexpr Direction3d down{0,0,1};
    constexpr double dx=.75,dy=-.5;
    std::vector<std::uint8_t> observed(4*w*h);
    FloorPreviewGuide guide{w,h,4,observed};
    const auto texture=[](double u,double v) {
        return .26+.035*std::sin(.52*u+.18*v)+.028*std::cos(.27*u-.62*v)+.017*std::sin(.81*u+.73*v);
    };
    for (std::size_t p=0;p<w*h;++p) {
        const auto r=equirectangular_direction({double(p%w),double(p/w)},w,h);
        const auto u=r.z>.1 ? h*r.y/(std::numbers::pi*r.z) : 0.;
        const auto v=r.z>.1 ? -double(h)*r.x/(std::numbers::pi*r.z) : 0.;
        for (std::size_t c=0;c<3;++c) {
            observed[4*p+c]=std::uint8_t(std::lround(255*linear_to_srgb(texture(u,v)+.006*c)));
            guide.rgba[4*p+c]=std::uint8_t(std::lround(255*linear_to_srgb(texture(u-dx,v-dy)+.006*c)));
        }
        observed[4*p+3]=guide.rgba[4*p+3]=255;
    }
    for (int y=50;y<=77;++y)
        for (int x=114;x<=141;++x) {
            const auto p=std::size_t(y)*w+x;
            if (x==114 || x==141 || y==50 || y==77)
                std::fill_n(observed.begin()+4*p,3,std::uint8_t(44));
            else
                observed[4*p+3]=0;
        }
    const auto snapshot=observed;
    const auto result=infer_floor_preview(w,h,observed,down,&guide);
    require(result.seam_guide_registration.size()==1 && observed==snapshot,
            "Floor guide registration failed to test the seam or touched observed RGB");
    const auto &trial=result.seam_guide_registration.front();
    require(trial.training>=3 && trial.held_out>=3 && trial.supported && !trial.lost &&
                std::abs(trial.shift.x-dx)<=.25 && std::abs(trial.shift.y-dy)<=.25,
            "The guide shift did not reproduce the independent textured controls");
    require(trial.applied,"The tested and photo-supported floor guide shift was not used in the preview");

    for (std::size_t p=0;p<w*h;++p) {
        const auto r=equirectangular_direction({double(p%w),double(p/w)},w,h);
        const auto u=r.z>.1 ? h*r.y/(std::numbers::pi*r.z) : 0.;
        const auto v=r.z>.1 ? -double(h)*r.x/(std::numbers::pi*r.z) : 0.;
        const auto offset=std::clamp(u/15.,-1.,1.);
        for (std::size_t c=0;c<3;++c)
            guide.rgba[4*p+c]=std::uint8_t(std::lround(255*linear_to_srgb(texture(u,v-offset)+.006*c)));
    }
    const auto varying=infer_floor_preview(w,h,observed,down,&guide);
    require(varying.seam_guide_registration.size()==1,"The variable guide shift was not checked");
    const auto &warp=varying.seam_guide_registration.front();
    require(warp.axis==FloorGuideAxis::x && warp.span_delta.y>1 && warp.supported && !warp.lost && warp.applied,
            "The varying floor guide did not recover its independent camera shift");
}

#ifdef PANORAMA_HAVE_OPENCV_EXPOSURE
void floor_gain() {
    constexpr std::size_t w=128,h=64,p=56*w,q=p+w-1;
    RgbImage owners{w,h,std::vector<std::uint8_t>(3*w*h,1)};
    owners.pixels[3*p+1]=owners.pixels[3*q+1]=0;
    const auto neighbourhood=fisheye_floor_gain_overlap(owners,p);
    require(neighbourhood==fisheye_floor_gain_overlap(owners,q) &&
                std::ranges::find(neighbourhood,p)==neighbourhood.end() &&
                std::ranges::find(neighbourhood,p+1)!=neighbourhood.end() &&
                std::ranges::find(neighbourhood,0)==neighbourhood.end(),
            "The floor exposure neighbourhood depends on the wrapped seed or uses a distant sample");
    const FloorRgb expected{1.36,.77,1.25};
    std::vector<FloorGainSample> samples;
    for (int fold:{0,1})
        for (int y=4;y<20;++y)
            for (int x=4;x<20;++x) {
                const Point2d other{x+32.*fold+.25,y+.25};
                const FloorRgb value{.05+.015*x,.10+.02*y,.07+.01*(x+y)};
                const FloorRgb target{value[0]*expected[0],value[1]*expected[1],value[2]*expected[2]};
                samples.push_back({other,other,target,value});
            }
    const auto gain=fit_fisheye_floor_gain(samples);
    require(gain && gain->training==256 && gain->validation==256 && gain->corrected_pass==256 &&
                gain->prior_pass<256 && std::abs(gain->multiplier[0]-expected[0])<.08 &&
                std::abs(gain->multiplier[1]-expected[1])<.08 &&
                std::abs(gain->multiplier[2]-expected[2])<.08,
            "The floor correction did not transfer independently across native blocks");
    require(!apply_fisheye_floor_gain({.9,.2,.4},expected),"A floor gain clipped a recorded colour channel");
    auto wrong=samples;
    for (std::size_t i=256;i<wrong.size();++i)
        wrong[i].fixed={.7,.7,.7};
    require(!fit_fisheye_floor_gain(wrong),"The floor gain accepted conflicting held-out colour");
    for (std::size_t i=256;i<samples.size();++i)
        samples[i].fixed_position.x-=32;
    require(!fit_fisheye_floor_gain(samples),"The floor gain reused taps from its training partition");
}
#endif
} // namespace
int main(int argc,char **argv) try {
    require(argc == 2,"Supply an analytic fisheye test case");
    const std::string_view test(argv[1]);
    if (test == "lens")
        lens_roundtrip();
    else if (test == "ring")
        rigid_ring();
    else if (test == "disconnected")
        disconnected();
    else if (test == "native_refit")
        native_refit();
    else if (test == "native_refit_outside_seed")
        native_refit(false,true);
    else if (test == "native_refit_outer_bend")
        native_refit(false,false,FisheyeRadialPolicy::quintic);
    else if (test == "native_refit_joint_profile")
        native_refit(true,false,FisheyeRadialPolicy::cubic,true);
    else if (test == "displaced_view")
        displaced_view();
    else if (test == "optical_centre_refit")
        native_refit(true);
    else if (test == "separate_dual_optical_centres")
        separate_dual_optical_centres();
    else if (test == "centre_model_selection")
        centre_model_selection();
    else if (test == "translated_plane")
        translated_plane();
    else if (test == "separate_floor_surfaces")
        separate_floor_surfaces();
    else if (test == "attachment_principal_point")
        attachment_principal_point();
    else if (test == "floor_raster_orientation")
        floor_raster_orientation();
    else if (test == "optical_aperture")
        optical_aperture();
    else if (test == "rectangular_aperture")
        rectangular_aperture();
    else if (test == "spherical_floor_patch")
        spherical_floor_patch();
    else if (test == "floor_preview")
        floor_preview();
    else if (test == "guided_floor_preview")
        guided_floor_preview();
    else if (test == "floor_guide_registration")
        floor_guide_registration();
    else if (test == "floor_seam_crossing")
        floor_seam_crossing();
    else if (test == "floor_seam_angular_reach")
        floor_seam_angular_reach();
#ifdef PANORAMA_HAVE_OPENCV_EXPOSURE
    else if (test == "floor_gain")
        floor_gain();
#endif
    else if (test == "reflected_optical_aperture")
        reflected_optical_aperture();
    else if (test == "lifted_black_optical_aperture")
        reflected_optical_aperture(true);
    else if (test == "optical_cell_bound")
        optical_cell_bound();
    else
        throw std::invalid_argument("Unknown fisheye test case");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
