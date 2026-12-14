#pragma once

namespace {
struct ProjectionWeights {
    double local=0.,hull=0.,geometry=0.,colour=0.;
};

class GroundProjection {
public:
    GroundProjection(const Rig &rig,const fs::path &data,const fs::path &seams,
                     const std::map<Edge,EdgeEvidence> &before,const fs::path &feedback,
                     const fs::path &ledger,bool inverse,bool local_colour_protection=false,
                     bool template_hull_fade=false,bool other_pair_footprints=false)
        :rig_(rig),template_hull_fade_(template_hull_fade) {
        std::ifstream geometry(data),targets(seams);
        std::string line;
        if (!std::getline(geometry,line)) throw std::runtime_error("Missing fitted ground projection");
        const auto row=split(line);
        if (row.size()!=20) throw std::runtime_error("Malformed fitted ground projection");
        half_=std::stod(row[0]);
        step_=std::stod(row[1]);
        if (step_<=0. || !std::isfinite(step_)) throw std::runtime_error("Invalid ground chart scale");
        for (std::size_t i=0;i<3;++i) {
            centre_[i]=std::stod(row[2+i]);
            right_[i]=std::stod(row[5+i]);
            down_[i]=std::stod(row[8+i]);
        }
        for (std::size_t i=0;i<9;++i) model_.val[i]=std::stod(row[11+i]);
        while (std::getline(geometry,line)) {
            const auto v=split(line);
            hull_.emplace_back(std::stof(v.at(0)),std::stof(v.at(1)));
        }
        if (!std::getline(targets,line)) throw std::runtime_error("Missing residual boundaries");
        std::optional<std::pair<std::size_t,std::size_t>> pair;
        const auto width=rig_.owners.width,height=rig_.owners.height;
        while (std::getline(targets,line)) {
            const auto row=split(line);
            const Edge edge{std::stoull(row.at(0)),std::stoull(row.at(1))};
            const auto &entry=before.at(edge);
            if (pair && *pair!=entry.pair) throw std::runtime_error("Ground fit must address one camera pair");
            pair=entry.pair;
            centres_.push_back(edge_ray(width,height,edge));
        }
        if (!pair || hull_.size()<3) throw std::runtime_error("Ground correction has no measured support");
        fixed_=pair->first;
        moving_=pair->second;
        if (inverse) {
            std::swap(fixed_,moving_);
            for (auto &point:hull_) {
                const auto p=model_*cv::Vec3d(point.x,point.y,1.);
                if (p[2]<=0. || !std::isfinite(p[2]))
                    throw std::runtime_error("Inverse ground support intersects the projective pole");
                point={float(p[0]/p[2]),float(p[1]/p[2])};
            }
            if (std::abs(cv::determinant(model_))<1e-10)
                throw std::runtime_error("Cannot invert the ground projection");
            model_=model_.inv();
        }
        for (const auto &[edge,entry]:before)
            if (entry.state==FactoryEdgeStatus::aligned && (entry.pair.first==moving_ || entry.pair.second==moving_))
                protected_.push_back(edge_ray(width,height,edge));
        if (feedback.empty()) return;
        std::ifstream rejected(feedback);
        std::ofstream selected(ledger);
        if (!std::getline(rejected,line) || !selected)
            throw std::runtime_error("Need the encoded comparison of the ground fit");
        selected<<"from,to,first_source,second_source,before_excess,failed_excess\n";
        while (std::getline(rejected,line)) {
            const auto v=split(line);
            if (v.at(7)!="1" || (v.at(6)=="1" && std::stod(v.at(5))<=std::stod(v.at(4)))) continue;
            const Edge edge{std::stoull(v.at(0)),std::stoull(v.at(1))};
            const auto &pair=before.at(edge).pair;
            if (pair.first!=moving_ && pair.second!=moving_) continue;
            const bool other_pair=pair!=std::pair{std::min(fixed_,moving_),std::max(fixed_,moving_)};
            if (local_colour_protection || (other_pair_footprints && other_pair)) {
                colour_protected_.push_back(raster_ray(width,height,edge.first));
                colour_protected_.push_back(raster_ray(width,height,edge.second));
            } else {
                protected_.push_back(edge_ray(width,height,edge));
            }
            selected<<edge.first<<','<<edge.second<<','<<pair.first<<','<<pair.second<<','<<v[4]<<','<<v[5]<<'\n';
        }
    }

    std::size_t moving() const { return moving_; }

    std::optional<cv::Point2d> project(Ray ray,const std::optional<cv::Point2d> &original,
                                      ProjectionWeights *details=nullptr) const {
        if (!original) return original;
        const auto n=cv::norm(ray);
        const Ray unit=ray/n;
        const auto nearest=[&](std::span<const Ray> witnesses) {
            double dot=-1.;
            for (const auto &w:witnesses) dot=std::max(dot,w.dot(unit));
            return dot;
        };
        const auto near=nearest(centres_);
        const auto radius=mixed_seam_chart_radius();
        const auto inner=std::cos(radius),outer=std::cos(2*radius);
        if (near<=outer || !rig_.project(fixed_,ray)) return original;
        const auto protected_near=nearest(protected_);
        if (protected_near>=inner) return original;
        const auto footprint=std::numbers::pi*std::numbers::sqrt2/rig_.owners.width;
        const auto colour_inner=std::cos(footprint),colour_outer=std::cos(footprint+radius);
        const auto colour_near=nearest(colour_protected_);
        if (colour_near>=colour_inner) return original;
        const auto scale=step_*centre_.dot(unit);
        if (scale<=0.) return original;
        const cv::Point2f x(float(half_+right_.dot(unit)/scale),float(half_+down_.dot(unit)/scale));
        const auto inside=cv::pointPolygonTest(hull_,x,true);
        if (inside<=0.) return original;
        const auto p=model_*cv::Vec3d(x.x,x.y,1.);
        if (p[2]<=0. || !std::isfinite(p[2])) return original;
        const auto locally_supported=smooth((near-outer)/(inner-outer));
        const auto hull_margin=template_hull_fade_ ? std::numbers::sqrt2*native_template_radius*chart_step :
            std::tan(radius);
        const auto on_heldout_surface=smooth(inside*step_/hull_margin);
        const auto validated_boundaries=smooth((inner-protected_near)/(inner-outer));
        const auto validated_colour=smooth((colour_inner-colour_near)/(colour_inner-colour_outer));
        if (details) *details={locally_supported,on_heldout_surface,validated_boundaries,validated_colour};
        const auto weight=std::min({locally_supported,on_heldout_surface,validated_boundaries,validated_colour});
        const auto u=std::lerp(double(x.x),p[0]/p[2],weight);
        const auto v=std::lerp(double(x.y),p[1]/p[2],weight);
        const auto mapped=cv::normalize(centre_+step_*(u-half_)*right_+step_*(v-half_)*down_);
        if (mapped.dot(unit)<std::cos(5.*std::numbers::pi/180.)) return original;
        const auto revised=rig_.project(moving_,n*mapped);
        return revised ? revised : original;
    }

private:
    static constexpr int native_template_radius=10;
    const Rig &rig_;
    Ray centre_,right_,down_;
    double half_=0.,step_=0.;
    cv::Matx33d model_;
    std::vector<cv::Point2f> hull_;
    std::vector<Ray> centres_,protected_,colour_protected_;
    std::size_t moving_=0,fixed_=0;
    bool template_hull_fade_=false;
};
}
