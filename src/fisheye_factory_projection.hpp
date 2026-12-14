#pragma once

#include "fisheye_factory_calibration.hpp"
#include <opencv2/core.hpp>

#include <numbers>
#include <optional>

namespace capture_calibration {
using Ray=cv::Vec3d;
using Rotation=cv::Matx33d;
inline constexpr auto pi=std::numbers::pi;

inline Rotation turn_x(double angle) {
    const double c=std::cos(angle),s=std::sin(angle);
    return {1.,0.,0.,0.,c,-s,0.,s,c};
}
inline Rotation turn_y(double angle) {
    const double c=std::cos(angle),s=std::sin(angle);
    return {c,0.,s,0.,1.,0.,-s,0.,c};
}
inline Rotation turn_z(double angle) {
    const double c=std::cos(angle),s=std::sin(angle);
    return {c,-s,0.,s,c,0.,0.,0.,1.};
}
inline std::array<Rotation,2> world_to_camera(const Calibration &profile) {
    std::array<Rotation,2> camera{};
    for (std::size_t i=0;i<camera.size();++i) {
        const auto [yaw,pitch,roll]=profile.lenses[i].angles;
        if (profile.lenses[i].legacy_v1_polynomial) {
            // This V1 layout already encodes the relative back-lens turn.
            camera[i]=turn_z(yaw*pi/180.)*turn_x(pitch*pi/180.)*turn_y(roll*pi/180.);
        } else if(profile.lenses[i].v6_distortion) {
            // V6 calibration expresses the sensor roll mirrored about the nearest quarter turn.
            const auto stored_basis_roll=180.*std::round(roll/90.)-roll;
            camera[i]=turn_z(stored_basis_roll*pi/180.)*turn_x((pitch+180.*i)*pi/180.)*
                      turn_y(yaw*pi/180.);
        } else {
            camera[i]=turn_y((pitch+90.)*pi/180.)*turn_z(yaw*pi/180.)*
                      turn_x(roll*pi/180.);
            if (i==0) camera[i]=camera[i]*turn_z(pi);
        }
    }
    // Leave the first stored JPEG upright. This is a shared change of
    // global axes and preserves the relative measured rotation.
    return {Rotation::eye(),camera[1]*camera[0].t()};
}

inline cv::Point2d brown(const Lens &lens,cv::Point2d point) {
    const auto x=point.x,y=point.y,xx=x*x,yy=y*y,r2=xx+yy;
    if(lens.v6_distortion) {
        // Five radial terms, radius-dependent decentering and two prism
        // terms per image axis in the native calibration order.
        const auto &d=*lens.v6_distortion;
        const auto scale=1.+r2*(d[0]+r2*(d[1]+r2*(d[2]+r2*(d[3]+r2*d[4]))));
        const auto px=d[5]+r2*d[7],py=d[6]+r2*d[8],r4=r2*r2;
        return {x*scale+(r2+2.*xx)*px+2.*x*y*py+d[9]*r2+d[11]*r4,
                y*scale+(r2+2.*yy)*py+2.*x*y*px+d[10]*r2+d[12]*r4};
    }
    const auto [k1,k2,k3]=lens.radial;
    const auto [p1,p2]=lens.tangential;
    const auto scale=1.+r2*(k1+r2*(k2+r2*k3));
    return {x*scale+2.*p1*x*y+p2*(r2+2.*xx),
            y*scale+2.*p2*x*y+p1*(r2+2.*yy)};
}

inline double angular_radius(const Lens &lens,double theta) {
    if (lens.legacy_v1_polynomial)
        return panorama::third_party::insta360_v1::lens_19_radius_ratio(theta*180./pi);
    const auto t=theta*theta;
    return theta*(1.+t*(lens.radial[0]+t*lens.radial[1]));
}

inline std::optional<cv::Point2d> project(const Lens &lens,Ray direction) {
    if (lens.angular_limit>0.) {
        const auto side=std::hypot(direction[0],direction[1]);
        const auto theta=std::atan2(side,direction[2]);
        if (!(theta<=lens.angular_limit) || (side==0. && !(direction[2]>0.)))
            return {};
        const auto scale=side>0. ? angular_radius(lens,theta)/side : 0.;
        return cv::Point2d{lens.cx+lens.fx*scale*direction[0],lens.cy+lens.fy*scale*direction[1]};
    }
    const auto length=cv::norm(direction);
    if (!(length>0.)) return {};
    direction/=length;
    const double denominator=direction[2]+lens.xi;
    if (denominator<=0. || 1.+lens.xi*direction[2]<=0.) return {};
    const auto result=brown(lens,{direction[0]/denominator,direction[1]/denominator});
    return cv::Point2d{lens.cx+lens.fx*result.x,lens.cy+lens.fy*result.y};
}

inline std::optional<Ray> unproject(const Lens &lens,cv::Point2d pixel) {
    const cv::Point2d target{(pixel.x-lens.cx)/lens.fx,(pixel.y-lens.cy)/lens.fy};
    // At a native rim the radial Brown map may curve back. Seed the
    // inverse inside the camera's forward branch, then verify reprojection.
    auto p=target;
    const auto target_radius=cv::norm(target);
    if (lens.angular_limit>0.) {
        if (!(target_radius<=angular_radius(lens,lens.angular_limit)))
            return {};
        if (target_radius==0.)
            return Ray{0.,0.,1.};
        double lo=0.,hi=lens.angular_limit;
        for (int i=0;i<40;++i) {
            const auto middle=(lo+hi)*.5;
            if (angular_radius(lens,middle)<target_radius)
                lo=middle;
            else
                hi=middle;
        }
        const auto theta=(lo+hi)*.5;
        const auto scale=std::sin(theta)/target_radius;
        return Ray{scale*target.x,scale*target.y,std::cos(theta)};
    }
    const double max_radius=lens.xi>1. ? 1./std::sqrt(lens.xi*lens.xi-1.) : 2.;
    if (target_radius>max_radius*.95) p*=max_radius*.95/target_radius;
    for (int i=0;i<24;++i) {
        const auto a=brown(lens,p);
        const auto residual=a-target;
        if (cv::norm(residual)<1e-12) break;
        constexpr double step=1e-6;
        const auto u=(brown(lens,p+cv::Point2d(step,0))-a)/step;
        const auto v=(brown(lens,p+cv::Point2d(0,step))-a)/step;
        const auto d=u.cross(v);
        if (!(d>1e-10)) return {};
        const cv::Point2d change{residual.cross(v)/d,u.cross(residual)/d};
        bool improved=false;
        for (double factor=1.;factor>=1./64.;factor*=.5) {
            const auto trial=p-change*factor;
            if (cv::norm(trial)>=max_radius || cv::norm(brown(lens,trial)-target)>=cv::norm(residual))
                continue;
            p=trial;
            improved=true;
            break;
        }
        if (!improved) return {};
    }
    const auto r2=p.dot(p);
    const auto discriminant=1.+(1.-lens.xi*lens.xi)*r2;
    if (discriminant<=0.) return {};
    const auto z=(lens.xi+std::sqrt(discriminant))/(1.+r2);
    const Ray ray{z*p.x,z*p.y,z-lens.xi};
    const auto check=project(lens,ray);
    return check && cv::norm(*check-pixel)<=1e-5 ? std::optional(ray) : std::nullopt;
}
}
