#include "fisheye_mixed_calibration.hpp"
#include "fisheye_verification_error.hpp"
#include "fisheye_gap/projection_retry.hpp"
#include "bounded_lm.hpp"
#ifdef PANORAMA_HAVE_PAIR_PROFILE
#include "fisheye_gap/loop_fit.hpp"
#endif
#include "panorama/detail/fisheye_pair_fit.hpp"
#include "panorama/detail/match_groups.hpp"
#include "panorama/rotation_camera_bundle.hpp"

#include <opencv2/calib3d.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <numbers>
#include <random>
#include <set>
#include <stdexcept>
#include <tuple>

namespace panorama::fisheye_cli {
namespace {
namespace fs=std::filesystem;
constexpr GeometryConfig acceptance{};
constexpr double no_error=std::numeric_limits<double>::infinity();
constexpr double angular_domain=std::numbers::pi-1.e-3;
using Vec=Direction3d;
using Pair=detail::FisheyePairIndices;
struct Claim {
    PointPair points;
    Vec from,to;
};

Vec cross(Vec a,Vec b) {return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
Vec rotate(const Homography &m,Vec v) {
    return {m[0]*v.x+m[1]*v.y+m[2]*v.z,m[3]*v.x+m[4]*v.y+m[5]*v.z,m[6]*v.x+m[7]*v.y+m[8]*v.z};
}
Homography transpose(const Homography &m) {return {m[0],m[3],m[6],m[1],m[4],m[7],m[2],m[5],m[8]};}
Homography product(const Homography &a,const Homography &b) {
    Homography result{};
    for(std::size_t i=0;i<3;++i)for(std::size_t j=0;j<3;++j)
        for(std::size_t k=0;k<3;++k)result[3*i+j]+=a[3*i+k]*b[3*k+j];
    return result;
}
std::optional<Claim> rays(PointPair points,const FisheyeSensor &a,const FisheyeSensor &b) {
    const auto first=a.direction(points.left),second=b.direction(points.right);
    return first && second ? std::optional(Claim{points,*first,*second}):std::nullopt;
}
double pixel_error(const Homography &m,const Homography &inv,const Claim &p,
                   const FisheyeSensor &a,const FisheyeSensor &b) {
    return detail::symmetric_fisheye_pair_error(m,inv,p.points,a,b);
}
using detail::fit_fisheye_pair_rotation;
using detail::measure_fisheye_pair_support;

double shifted_coordinate(double centre,double change) {
    return maximum_fisheye_centre_shift*std::tanh(
        std::atanh(centre/maximum_fisheye_centre_shift)+change);
}

struct Partition {
    std::vector<Pair> model_check, final_fit;
};

Partition partition_matches(std::span<const SeriesFitMatch> claims) {
    const auto groups=detail::group_match_endpoints(claims,3,100'000);
    if(!groups.completed)throw std::runtime_error("Incomplete mixed calibration match grouping");
    std::map<std::pair<std::size_t,std::size_t>,Pair> checks,final;
    for(std::size_t i=0;i<claims.size();++i) {
        const auto group=groups.endpoint_groups[groups.match_endpoints[i][0]];
        const auto &m=claims[i];
        const auto key=std::pair{m.source,m.target};
        auto &all=final.try_emplace(key,Pair{m.source,m.target,{},{}}).first->second;
        if(detail::fisheye_holdout_group(group)) {
            all.validation.push_back(i);
            continue;
        }
        all.training.push_back(i);
        auto check=std::uint64_t(group)^0x129a7345b2cd9ef1ULL;
        check=(check^(check>>30))*0xbf58476d1ce4e5b9ULL;
        check=(check^(check>>27))*0x94d049bb133111ebULL;
        auto &model=checks.try_emplace(key,Pair{m.source,m.target,{},{}}).first->second;
        ((check^(check>>31))%4==0?model.validation:model.training).push_back(i);
    }
    Partition result;
    for(auto &[key,pair]:checks)result.model_check.push_back(std::move(pair));
    for(auto &[key,pair]:final)result.final_fit.push_back(std::move(pair));
    return result;
}

struct Optics {
    FisheyeProjection family;
    double focal;
};
struct Lens {
    double focal,bend;
    Point2d shift;
    FisheyeProjection family;
};
struct Profile {
    std::vector<detail::FisheyePairFit> fits;
    std::vector<std::size_t> tree;
    std::size_t reference=0;
};
struct MixedProfile {
    std::vector<FisheyeSensor> sensors;
    Profile fit;
};

struct AngularObservation {
    std::size_t first,second;
    double pixels_per_radian;
};

struct LensCalibration {
    std::array<Optics,2> optical;
    std::array<double,2> bends;
    std::array<Point2d,2> centres;
    std::vector<FisheyeSensor> sensors;
};

double angle(Vec a,Vec b) {
    const auto z=cross(a,b);
    return std::atan2(std::hypot(z.x,z.y,z.z),a.x*b.x+a.y*b.y+a.z*b.z);
}

class AngularFit final : public cv::LMSolver::Callback {
public:
    AngularFit(std::span<const SeriesFrame> frames,std::span<const SeriesFitMatch> matches,
               std::array<Optics,2> start,std::vector<AngularObservation> samples,
               std::size_t* rejected_profiles)
       : frames_(frames),matches_(matches),start_(start),samples_(std::move(samples)),
         rejected_profiles_(rejected_profiles) {
        for (const auto &p:samples_) {
            used_.insert(p.first);
            used_.insert(p.second);
        }
    }

    std::optional<LensCalibration> decode(const cv::Mat &parameters) const {
        LensCalibration lenses{};
        for (int g=0;g<2;++g) {
            const auto k=4*g;
            const auto focal=start_[g].focal*std::exp(parameters.at<double>(k));
            if (!(focal>=.24 && focal<=1.2))return {};
            lenses.optical[g]={start_[g].family,focal};
            // r=f*theta*(1+b*(theta/domain)^2). The derivative at
            // the domain boundary is f*exp(parameter); all intermediate
            // radii remain monotone, without a scene-dependent bend limit.
            lenses.bends[g]=std::expm1(parameters.at<double>(k+1))/3.;
            if (!std::isfinite(lenses.bends[g]) || lenses.bends[g]<=-1./3.)return {};
            lenses.centres[g]={maximum_fisheye_centre_shift*std::tanh(parameters.at<double>(k+2)),
                               maximum_fisheye_centre_shift*std::tanh(parameters.at<double>(k+3))};
        }
        for (const auto &frame:frames_) {
            const auto g=frame.width>frame.height;
            const auto size=double(std::min(frame.width,frame.height));
            const auto first=lenses.optical[g].focal*size*angular_domain;
            const FisheyeRadialProfile profile{angular_domain,{first,0.,first*lenses.bends[g],0.}};
            // The analytic derivative can be positive but round to zero when
            // the actual sensor scales the polynomial. Its own validator is
            // authoritative. Discard only that trial, never clamp its bend.
            try {
                lenses.sensors.emplace_back(frame,profile,
                    Point2d{size*lenses.centres[g].x,size*lenses.centres[g].y});
            } catch (const std::invalid_argument&) {
                if (!rejected_profiles_) throw;
                ++*rejected_profiles_;
                return {};
            }
        }
        return lenses;
    }

    std::optional<cv::Mat> residual(const cv::Mat &x) const {
        const auto lens=decode(x);
        if (!lens)return {};
        std::vector<std::optional<Claim>> rays_at(matches_.size());
        for (const auto i:used_) {
            const auto &m=matches_[i];
            rays_at[i]=rays(m.points,lens->sensors[m.source],lens->sensors[m.target]);
        }
        cv::Mat output(int(samples_.size()),1,CV_64F);
        int i=0;
        for (const auto &sample:samples_) {
            const auto &a=rays_at[sample.first],&b=rays_at[sample.second];
            double residual=4.*acceptance.inlier_threshold;
            if (a&&b) {
                const auto delta=(angle(a->from,b->from)-angle(a->to,b->to))*sample.pixels_per_radian;
                const auto rr=delta/loss_scale;
                residual=std::copysign(loss_scale*std::sqrt(std::log1p(rr*rr)),delta);
            }
            output.at<double>(i++)=residual;
        }
        return output;
    }

    bool compute(cv::InputArray values,cv::OutputArray prediction,cv::OutputArray derivative) const override {
        const auto base=values.getMat();
        const auto y=residual(base);
        if (!y)return false;
        y->copyTo(prediction);
        if (!derivative.needed())return true;
        derivative.create(y->rows,base.rows,CV_64F);
        auto result=derivative.getMat();
        constexpr double step=1.e-5;
        for (int i=0;i<base.rows;++i) {
            auto a=base.clone(),b=base.clone();
            a.at<double>(i)-=step;
            b.at<double>(i)+=step;
            const auto lo=residual(a),hi=residual(b);
            cv::subtract(hi.value_or(*y),lo.value_or(*y),result.col(i));
            result.col(i)/=lo&&hi?2.*step:step;
        }
        return true;
    }
    double loss_scale=acceptance.inlier_threshold;
private:
    std::span<const SeriesFrame> frames_;
    std::span<const SeriesFitMatch> matches_;
    std::array<Optics,2> start_;
    std::vector<AngularObservation> samples_;
    std::size_t* rejected_profiles_;
    std::set<std::size_t> used_;
};

Profile model_geometry(std::span<const SeriesFrame> frames,std::span<const SeriesFitMatch> claims,
                       std::span<const Pair> pairs,std::span<const FisheyeSensor> sensors) {
    Profile profile;
    std::vector<std::size_t> order;
    for (std::size_t i=0;i<pairs.size();++i) {
        const auto f=fit_fisheye_pair_rotation(pairs[i],frames,claims,sensors);
        profile.fits.push_back(f);
        if (f.support.accepted())order.push_back(i);
    }
    std::stable_sort(order.begin(),order.end(),[&](auto a,auto b){
        return std::pair(profile.fits[a].count,-profile.fits[a].cost)>
               std::pair(profile.fits[b].count,-profile.fits[b].cost);
    });
    detail::DisjointSets components(frames.size());
    for (const auto i:order) if (components.join(pairs[i].from,pairs[i].to))profile.tree.push_back(i);
    std::vector<std::size_t> count(frames.size());
    for (std::size_t f=0;f<frames.size();++f)++count[components.root(f)];
    for (std::size_t f=0;f<frames.size();++f)
        if (count[components.root(f)]>count[components.root(profile.reference)])profile.reference=f;
    return profile;
}
using PoseSet=std::vector<std::optional<Homography>>;

PoseSet chained(std::span<const std::size_t> order,std::span<const Pair> pairs,
                const MixedProfile &fit,std::size_t count,std::size_t excluded) {
    PoseSet poses(count);
    poses[fit.fit.reference]=identity_homography;
    detail::DisjointSets components(count);
    std::vector<std::size_t> tree;
    for (const auto i:order) {
        const auto &pair=pairs[i];
        if (i!=excluded && components.join(pair.from,pair.to))tree.push_back(i);
    }
    for (std::size_t sweep=1;sweep<count;++sweep)
        for (const auto i:tree) {
            const auto &pair=pairs[i];
            const auto &rotation=*fit.fit.fits[i].rotation;
            auto &a=poses[pair.from],&b=poses[pair.to];
            if (a && !b)b=product(*a,transpose(rotation));
            if (b && !a)a=product(*b,rotation);
        }
    return poses;
}

struct PoseScore {
    std::size_t located=0,groups=0,inliers=0;
    double cost=0.;
    auto rank() const { return std::tuple(located,groups,inliers,-cost); }
};

PoseScore score_poses(const PoseSet &poses,std::span<const Pair> pairs,
        std::span<const SeriesFitMatch> claims,std::span<const SeriesFrame> frames,
        std::span<const FisheyeSensor> sensors,std::span<const std::uint8_t> coherent) {
    PoseScore score;
    for (const auto &pose:poses)score.located+=pose.has_value();
    for (const auto &pair:pairs) {
        if (!poses[pair.from] || !poses[pair.to])continue;
        const auto rotation=product(transpose(*poses[pair.to]),*poses[pair.from]);
        const auto inverse=transpose(rotation);
        std::vector<PointPair> inliers;
        std::size_t used=0;
        for (const auto id:pair.training) {
            if (!coherent[id])continue;
            const auto &claim=claims[id];
            ++used;
            const auto ray=rays(claim.points,sensors[pair.from],sensors[pair.to]);
            const auto error=ray?pixel_error(rotation,inverse,*ray,sensors[pair.from],sensors[pair.to]):no_error;
            if (error<=acceptance.inlier_threshold)inliers.push_back(claim.points);
            score.cost+=std::min(acceptance.inlier_threshold,error);
        }
        score.groups+=measure_fisheye_pair_support(inliers,used,frames[pair.from],frames[pair.to]).accepted();
        score.inliers+=inliers.size();
    }
    return score;
}

PoseSet select_pose_seed(const MixedProfile &fit,std::span<const Pair> pairs,
        std::span<const SeriesFitMatch> claims,std::span<const SeriesFrame> frames,
        std::span<const std::uint8_t> coherent,std::ostream &ledger) {
    std::vector<std::size_t> order;
    for (std::size_t i=0;i<pairs.size();++i)
        if (fit.fit.fits[i].support.accepted())order.push_back(i);
    ledger<<"order,omitted_pair,located,consistent_groups,inliers,truncated_error\n";
    std::optional<PoseScore> score;
    PoseSet chosen;
    for (const bool normalized:{false,true}) {
        const auto key=[&](std::size_t i) {
            const double number=fit.fit.fits[i].count;
            return normalized?number/pairs[i].training.size():number;
        };
        std::ranges::stable_sort(order,std::ranges::greater{},key);
        auto trial=order;
        trial.insert(trial.begin(),pairs.size());
        for (const auto excluded:trial) {
            auto candidate=chained(order,pairs,fit,frames.size(),excluded);
            const auto retained=score_poses(candidate,pairs,claims,frames,fit.sensors,coherent);
            ledger<<normalized<<','<<excluded<<','<<retained.located<<','<<retained.groups<<','<<retained.inliers
                  <<','<<retained.cost<<'\n';
            if (!score || retained.rank()>score->rank()) {
                score=retained;
                chosen=std::move(candidate);
            }
        }
    }
    return chosen;
}

std::array<Lens,2> estimate_optics(const fs::path &out,std::span<const SeriesFrame> frames,
        std::span<const SeriesFitMatch> claims,std::span<const Pair> pairs,bool model_check,
        bool bounded_calibration,std::optional<std::array<Lens,2>>* angular_alternative=nullptr) {
    std::size_t rejected_profiles=0;
    auto* rejected=bounded_calibration?&rejected_profiles:nullptr;
    fs::create_directories(out);
    std::vector<SeriesFitMatch> fitting_claims;
    if(model_check)
        for(const auto &pair:pairs)for(const auto claim:pair.training)fitting_claims.push_back(claims[claim]);
    const auto legacy=review_fisheye_rotations(frames,model_check ? std::span<const SeriesFitMatch>(fitting_claims):claims);
    if(!(legacy.focal_per_short_side>0))
        throw std::runtime_error("Could not establish initial mixed fisheye optics");
    const Optics shared{legacy.projection,legacy.focal_per_short_side};
    std::vector<AngularObservation> samples;
    std::ofstream selected(out/"source-selection.csv");
    selected<<"from,to,available,used\n";
    for(const auto &p:pairs) {
        std::vector<std::size_t> used;
        if(p.training.size()>=acceptance.minimum_inliers) {
            std::vector<cv::Point2d> a,b;
            for(const auto k:p.training) {
                const auto &q=claims[k].points;
                a.emplace_back(q.left.x,q.left.y);
                b.emplace_back(q.right.x,q.right.y);
            }
            cv::Mat mask;
            const auto trial=cv::findHomography(a,b,cv::USAC_MAGSAC,acceptance.inlier_threshold,mask,
                                               int(acceptance.maximum_iterations),acceptance.confidence);
            std::vector<PointPair> support;
            if(!trial.empty())
                for(std::size_t i=0;i<p.training.size();++i)if(mask.at<std::uint8_t>(int(i))) {
                    support.push_back(claims[p.training[i]].points);
                    used.push_back(p.training[i]);
                }
            if(!measure_fisheye_pair_support(support,p.training.size(),frames[p.from],frames[p.to]).accepted())used.clear();
        }
        selected<<p.from<<','<<p.to<<','<<p.training.size()<<','<<used.size()<<'\n';
        if(used.size()<acceptance.minimum_inliers)continue;
        const auto pixels=legacy.focal_per_short_side*.5*
            (std::min(frames[p.from].width,frames[p.from].height)+std::min(frames[p.to].width,frames[p.to].height));
        const auto n=used.size();
        std::mt19937_64 random(acceptance.seed);
        for(std::size_t i=0;i<1024;++i) {
            const auto a=random()%n,b=random()%(n-1);
            samples.push_back({used[a],used[b+(b>=a)],pixels});
        }
    }
    const bool can_polish=!samples.empty();
    const auto model=cv::makePtr<AngularFit>(frames,claims,std::array{shared,shared},std::move(samples),rejected);
    struct Proposal {
        double focal,bend;
    };
    std::vector<Proposal> seed_values{{shared.focal,0.}};
    // Cover the calibrated focal range in log space. The exponential mapping
    // is monotone for every admissible seed, even near the lens edge.
    const auto low=std::log(minimum_fisheye_focal),high=std::log(maximum_fisheye_focal);
    for (int bin=0;bin<4;++bin) {
        const double focal=std::exp(std::lerp(low,high,(bin+.5)/4.));
        for (const double bend:{-.20,0.,.35})
            seed_values.push_back({focal,bend});
    }
    const auto rank=[&](const Profile &profile,double loss) {
        detail::DisjointSets sets(frames.size());
        for (const auto index:profile.tree)sets.join(pairs[index].from,pairs[index].to);
        std::vector<std::size_t> support(frames.size());
        for(std::size_t i=0;i<frames.size();++i)++support[sets.root(i)];
        std::size_t edges=0,inliers=0;
        for (const auto &fit:profile.fits) if(fit.support.accepted()) {
            ++edges;
            inliers+=fit.count;
        }
        return std::tuple{*std::ranges::max_element(support),edges,inliers,-loss};
    };
    using Score=decltype(rank(Profile{},0.));
    std::optional<Score> best;
    std::optional<LensCalibration> lens;
    Profile verified;
    std::ofstream fit_log(out/"fit.csv");
    fit_log<<"seed,focal,normalized_bend,fit,views,links,training_inliers,angular_loss,adopted\n";
    const auto consider=[&](std::size_t id,std::string_view stage,const cv::Mat &x) {
        auto decoded=model->decode(x);
        if(!decoded)return;
        model->loss_scale=acceptance.inlier_threshold;
        double objective=0.;
        if(can_polish) {
            const auto residual=model->residual(x);
            if(!residual)return;
            objective=cv::norm(*residual,cv::NORM_L2SQR);
        }
        auto profile=model_geometry(frames,claims,pairs,decoded->sensors);
        const auto score=rank(profile,objective);
        const bool adopt=!best || score>*best;
        fit_log<<id<<','<<seed_values[id].focal<<','<<seed_values[id].bend<<','<<stage<<','
               <<std::get<0>(score)<<','<<std::get<1>(score)<<','<<std::get<2>(score)<<','<<objective<<','<<adopt<<'\n';
        if(adopt) {
            best=score;
            lens=std::move(decoded);
            verified=std::move(profile);
        }
    };
    for(std::size_t id=0;id<seed_values.size();++id) {
        const auto [focal,bend]=seed_values[id];
        cv::Mat parameters=cv::Mat::zeros(8,1,CV_64F);
        for(int group=0;group<2;++group) {
            parameters.at<double>(4*group)=std::log(focal/shared.focal);
            parameters.at<double>(4*group+1)=std::log1p(3.*bend);
        }
        consider(id,"seed",parameters);
        if(!can_polish)continue;
        for (const double scale:{4.*acceptance.inlier_threshold,2.*acceptance.inlier_threshold,acceptance.inlier_threshold}) {
            model->loss_scale=scale;
            const auto initial=model->residual(parameters);
            if(!initial)break;
            auto proposal=parameters.clone();
            cv::LMSolver::create(model,35,1.e-7)->run(proposal);
            const auto polished=model->residual(proposal);
            if(polished && cv::norm(*polished,cv::NORM_L2SQR)<cv::norm(*initial,cv::NORM_L2SQR))
                parameters=std::move(proposal);
        }
        consider(id,"refined",parameters);
    }
    const auto as_lenses=[](const LensCalibration& calibration) {
        std::array<Lens,2> result;
        for (std::size_t i=0;i<result.size();++i)
            result[i]={calibration.optical[i].focal,calibration.bends[i]/(angular_domain*angular_domain),
                       calibration.centres[i],calibration.optical[i].family};
        return result;
    };
    // A planar pixel homography is not a valid general description of
    // rotational overlap between distorted fisheyes. If it found no usable
    // training support, bootstrap the same angular fit from the consensus
    // of each viable spherical seed instead. Held-out matches stay hidden.
    if (angular_alternative && !can_polish) {
        std::ofstream ray_log(out/"ray-seed-fit.csv");
        ray_log<<"seed,views,links,training_inliers,checks,angular_before,angular_after,selected\n";
        for (std::size_t id=0;id<seed_values.size();++id) {
            const auto [focal,bend]=seed_values[id];
            cv::Mat parameters=cv::Mat::zeros(8,1,CV_64F);
            for (int group=0;group<2;++group) {
                parameters.at<double>(4*group)=std::log(focal/shared.focal);
                parameters.at<double>(4*group+1)=std::log1p(3.*bend);
            }
            const auto seed=model->decode(parameters);
            if (!seed) continue;
            const auto geometry=model_geometry(frames,claims,pairs,seed->sensors);
            const auto initial_rank=rank(geometry,0.);
            // A smaller seed component cannot establish a full-ring lens;
            // it may contain an unrelated planar patch in the scene.
            if (best && std::get<0>(initial_rank)<std::get<0>(*best)) continue;
            std::vector<AngularObservation> observations;
            for (std::size_t index=0;index<pairs.size();++index) {
                const auto& p=pairs[index];
                const auto& fit=geometry.fits[index];
                if (!fit.rotation || !fit.support.accepted()) continue;
                const auto inverse=transpose(*fit.rotation);
                std::vector<std::size_t> inliers;
                for (const auto match:p.training)
                    if (detail::symmetric_fisheye_pair_error(*fit.rotation,inverse,claims[match].points,
                            seed->sensors[p.from],seed->sensors[p.to])<=acceptance.inlier_threshold)
                        inliers.push_back(match);
                if (inliers.size()<acceptance.minimum_inliers) continue;
                const auto pixel_scale=focal*.5*(std::min(frames[p.from].width,frames[p.from].height)+
                                   std::min(frames[p.to].width,frames[p.to].height));
                std::mt19937_64 random(acceptance.seed);
                for (std::size_t i=0;i<1024;++i) {
                    const auto a=random()%inliers.size(),b=random()%(inliers.size()-1);
                    observations.push_back({inliers[a],inliers[b+(b>=a)],pixel_scale});
                }
            }
            if (observations.empty()) continue;
            const auto checks=observations.size();
            const auto solver=cv::makePtr<AngularFit>(frames,claims,std::array{shared,shared},std::move(observations),rejected);
            const auto initial=solver->residual(parameters);
            if (!initial) continue;
            const auto initial_loss=cv::norm(*initial,cv::NORM_L2SQR);
            for (const double scale:{4.*acceptance.inlier_threshold,2.*acceptance.inlier_threshold,acceptance.inlier_threshold}) {
                solver->loss_scale=scale;
                const auto current=solver->residual(parameters);
                if (!current) break;
                auto proposal=parameters.clone();
                cv::LMSolver::create(solver,35,1.e-7)->run(proposal);
                const auto polished=solver->residual(proposal);
                if (polished && cv::norm(*polished,cv::NORM_L2SQR)<cv::norm(*current,cv::NORM_L2SQR))
                    parameters=std::move(proposal);
            }
            const auto decoded=solver->decode(parameters);
            solver->loss_scale=acceptance.inlier_threshold;
            const auto residual=solver->residual(parameters);
            if (!decoded || !residual) continue;
            const auto loss=cv::norm(*residual,cv::NORM_L2SQR);
            auto candidate=model_geometry(frames,claims,pairs,decoded->sensors);
            // Scores from different seed consensuses are not comparable by
            // angular residual. Prefer only a stronger common pair graph.
            const auto score=rank(candidate,0.);
            const bool select=loss<initial_loss && (!best || score>*best);
            ray_log<<id<<','<<std::get<0>(score)<<','<<std::get<1>(score)<<','<<std::get<2>(score)
                   <<','<<checks<<','<<initial_loss<<','<<loss<<','<<select<<'\n';
            if (select) {
                best=score;
                *angular_alternative=as_lenses(*decoded);
            }
        }
    }
    if (rejected_profiles) {
        std::ofstream record(out/"rejected-profiles.csv");
        record<<"invalid_angular_evaluations\n"<<rejected_profiles<<'\n';
        record.close();
        if (!record) throw std::runtime_error("Cannot record rejected angular profiles");
    }
    if(!lens || !best || !std::get<1>(*best))
        throw GeometryNotVerified("No supported source ray pairs for mixed calibration");
    return as_lenses(*lens);
}

struct CameraBundle {
    std::array<Lens,2> lenses;
    std::vector<Homography> poses;
    std::vector<FisheyeSensor> sensors;
    std::vector<Point2d> centres;
};
constexpr double domain=angular_domain;
FisheyeSensor radial_sensor(SeriesFrame shape,const Lens &lens,FisheyeProjection projection) {
    return MixedOpticsCamera{shape,lens.focal,lens.bend,lens.shift,{},projection}.sensor();
}
// Keep a sensor trial failure distinct from malformed input and unrelated
// exceptions. Only the opt-in spatial restart handles this subtype.
struct InvalidBundleOptics final : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

class LensBundle final : public cv::LMSolver::Callback {
public:
    LensBundle(std::span<const SeriesFrame> frames,std::span<const SeriesFitMatch> claims,
               std::vector<std::size_t> training,std::array<Lens,2> optics,
               std::vector<std::optional<Homography>> poses,std::size_t reference,bool individual,
               std::span<const Point2d> prior_centres = {},
               FisheyeProjection projection=FisheyeProjection::equidistant)
         : frames_(frames),claims_(claims),training_(std::move(training)),optics_(optics),
           initial_(std::move(poses)),slots_(initial_.size(),-1),individual_(individual),
           projection_(projection),group_width_((individual?2:4)-(projection==FisheyeProjection::equisolid)) {
        count_=2*group_width_;
        for (std::size_t i=0;i<frames.size();++i) {
            centres_.push_back(prior_centres.empty()?optics_[frames[i].width>frames[i].height].shift:prior_centres[i]);
            centre_slots_.push_back(individual_ && initial_[i]?count_:-1);
            if(centre_slots_.back()>=0)count_+=2;
        }
        for (std::size_t i=0;i<slots_.size();++i) if (i!=reference && initial_[i]) {
            slots_[i]=count_;
            count_+=3;
        }
    }

    cv::Mat start() const {return cv::Mat::zeros(count_,1,CV_64F);}
    std::optional<CameraBundle> decode(cv::InputArray values) const {
        const auto x=values.getMat();
        CameraBundle current;
        for (int g=0;g<2;++g) {
            const auto p=g*group_width_;
            const auto focal=optics_[g].focal*std::exp(x.at<double>(p));
            if (!(focal>=.24 && focal<=1.2))return {};
            double curve=0.;
            // The ideal equal-area sensor has no polynomial bend. Omit
            // this column entirely; a zero derivative makes LM singular.
            if(projection_==FisheyeProjection::equidistant) {
                const auto initial_curve=std::log1p(3.*optics_[g].bend*domain*domain);
                curve=std::expm1(initial_curve+x.at<double>(p+1))/(3.*domain*domain);
                if (!std::isfinite(curve) || curve<=-1./(3.*domain*domain))return {};
            }
            current.lenses[g]={focal,curve,optics_[g].shift,optics_[g].family};
            if (!individual_) {
                const auto centre=p+group_width_-2;
                current.lenses[g].shift={shifted_coordinate(optics_[g].shift.x,x.at<double>(centre)),
                                         shifted_coordinate(optics_[g].shift.y,x.at<double>(centre+1))};
            }
        }
        for (std::size_t i=0;i<frames_.size();++i) {
            const auto shape=frames_[i];
            auto lens=current.lenses[shape.width>shape.height];
            if (individual_)lens.shift=centres_[i];
            if (const auto slot=centre_slots_[i];slot>=0)
                lens.shift={shifted_coordinate(lens.shift.x,x.at<double>(slot)),
                            shifted_coordinate(lens.shift.y,x.at<double>(slot+1))};
            current.centres.push_back(lens.shift);
            try {
                current.sensors.push_back(radial_sensor(shape,lens,projection_));
            } catch (const std::invalid_argument& error) {
                throw InvalidBundleOptics(error.what());
            }
            const auto base=initial_[i].value_or(identity_homography);
            if (const auto slot=slots_[i];slot>=0) {
                cv::Matx33d update;
                cv::Rodrigues(cv::Vec3d(x.at<double>(slot),x.at<double>(slot+1),x.at<double>(slot+2)),update);
                Homography delta;
                std::copy_n(update.val,9,delta.begin());
                current.poses.push_back(product(delta,base));
            } else current.poses.push_back(base);
        }
        return current;
    }

    std::optional<cv::Mat> residual(cv::InputArray values) const {
        const auto decoded=decode(values);
        if (!decoded)return {};
        const auto &c=*decoded;
        cv::Mat output(int(training_.size())*4,1,CV_64F);
        int row=0;
        for (const auto i:training_) {
            const auto &m=claims_[i];
            const auto &a=c.sensors[m.source],&b=c.sensors[m.target];
            const auto from=a.direction(m.points.left),to=b.direction(m.points.right);
            std::optional<Point2d> left,right;
            if (from&&to) {
                const auto relative=product(transpose(c.poses[m.target]),c.poses[m.source]);
                right=b.model_coordinate(rotate(relative,*from));
                left=a.model_coordinate(rotate(transpose(relative),*to));
            }
            if (!left||!right) {
                for (int k=0;k<4;++k)output.at<double>(row++)=acceptance.inlier_threshold*4.;
                continue;
            }
            const cv::Vec4d x(left->x-m.points.left.x,left->y-m.points.left.y,
                              right->x-m.points.right.x,right->y-m.points.right.y);
            for (auto v:x.val)output.at<double>(row++)=v;
        }
        return output;
    }

    bool compute(cv::InputArray values,cv::OutputArray predicted,cv::OutputArray gradient) const override {
        const auto x=values.getMat();
        const auto base=residual(x);
        if (!base) return false;
        base->copyTo(predicted);
        if (!gradient.needed())return true;
        gradient.create(base->rows,x.rows,CV_64F);
        auto jacobian=gradient.getMat();
        for (int i=0;i<x.rows;++i) {
            auto lo=x.clone(),hi=x.clone();
            constexpr double step=1.e-5;
            lo.at<double>(i)-=step;
            hi.at<double>(i)+=step;
            const auto a=residual(lo),b=residual(hi);
            if (!a && !b) {
                jacobian.col(i).setTo(0.);
                continue;
            }
            cv::subtract(b.value_or(*base),a.value_or(*base),jacobian.col(i));
            jacobian.col(i)/=(a&&b)?2.*step:step;
        }
        return true;
    }

private:
    std::span<const SeriesFrame> frames_;
    std::span<const SeriesFitMatch> claims_;
    std::vector<std::size_t> training_;
    std::array<Lens,2> optics_;
    std::vector<std::optional<Homography>> initial_;
    std::vector<int> slots_;
    std::vector<Point2d> centres_;
    std::vector<int> centre_slots_;
    bool individual_;
    FisheyeProjection projection_;
    int group_width_;
    int count_=0;
};

struct PairGroupScore {
    std::size_t supported = 0;
    std::size_t accepted = 0;
    double truncated_error = 0.;
    auto rank() const { return std::tuple(supported,accepted,-truncated_error); }
};

std::vector<std::size_t> pair_witnesses(const Pair &pair,Homography rotation,
                    std::span<const SeriesFitMatch> claims,std::span<const FisheyeSensor> sensors,
                    double *truncated_error = nullptr) {
    std::vector<std::size_t> result;
    const auto inverse=transpose(rotation);
    const auto &a=sensors[pair.from],&b=sensors[pair.to];
    for(const auto id:pair.training) {
        const auto observation=rays(claims[id].points,a,b);
        const auto error=observation?pixel_error(rotation,inverse,*observation,a,b):no_error;
        if(truncated_error)*truncated_error+=std::min(error,acceptance.inlier_threshold);
        if(error<=acceptance.inlier_threshold)result.push_back(id);
    }
    return result;
}

bool supported_group(const Pair &pair,std::span<const std::size_t> inliers,
                     std::span<const SeriesFitMatch> claims,std::span<const SeriesFrame> frames) {
    std::vector<PointPair> points;
    points.reserve(inliers.size());
    for(const auto id:inliers)points.push_back(claims[id].points);
    return measure_fisheye_pair_support(points,pair.training.size(),frames[pair.from],frames[pair.to]).accepted();
}

CameraBundle renew_pair_support(CameraBundle best,std::span<const SeriesFrame> frames,
                    std::span<const SeriesFitMatch> claims,std::span<const Pair> pairs,
                    const PoseSet &located,std::size_t reference,const fs::path &out,bool individual,
                    FisheyeProjection projection) {
    std::ofstream ledger(out/"renewal-pairs.csv");
    ledger<<"pass,from,to,prior_count,prior_supported,local_count,local_supported,fit_count,fit_supported\n";
    for(std::size_t pass=0;pass<3;++pass) {
        std::vector<std::vector<std::size_t>> old(pairs.size()),local(pairs.size());
        std::vector<std::size_t> proposed;
        const auto rank=[&](const CameraBundle &bundle) {
            PairGroupScore score;
            for(const auto &pair:pairs) {
                if(!located[pair.from] || !located[pair.to])continue;
                const auto rotation=product(transpose(bundle.poses[pair.to]),bundle.poses[pair.from]);
                const auto inliers=pair_witnesses(pair,rotation,claims,bundle.sensors,&score.truncated_error);
                score.accepted+=inliers.size();
                score.supported+=supported_group(pair,inliers,claims,frames);
            }
            return score;
        };
        for(std::size_t i=0;i<pairs.size();++i) {
            const auto &pair=pairs[i];
            if(!located[pair.from] || !located[pair.to])continue;
            const auto relative=product(transpose(best.poses[pair.to]),best.poses[pair.from]);
            old[i]=pair_witnesses(pair,relative,claims,best.sensors);
            const auto alternative=fit_fisheye_pair_rotation(pair,frames,claims,best.sensors);
            if(alternative.rotation)local[i]=pair_witnesses(pair,*alternative.rotation,claims,best.sensors);
            const auto &admitted=alternative.support.accepted()?local[i]:old[i];
            if(supported_group(pair,admitted,claims,frames))
                proposed.insert(proposed.end(),admitted.begin(),admitted.end());
        }
        if(proposed.empty())break;
        auto seed=located;
        for(std::size_t i=0;i<seed.size();++i)if(seed[i])seed[i]=best.poses[i];
        auto solver=cv::makePtr<LensBundle>(frames,claims,std::move(proposed),best.lenses,seed,reference,individual,best.centres,projection);
        auto parameters=solver->start();
        cv::LMSolver::create(solver,70,1.e-7)->run(parameters);
        const auto updated=solver->decode(parameters);
        if(!updated)break;
        bool regressed=false;
        for(std::size_t i=0;i<pairs.size();++i) {
            const auto &pair=pairs[i];
            if(!located[pair.from] || !located[pair.to])continue;
            const auto relative=product(transpose(updated->poses[pair.to]),updated->poses[pair.from]);
            const auto after=pair_witnesses(pair,relative,claims,updated->sensors);
            const auto was=supported_group(pair,old[i],claims,frames);
            const auto now=supported_group(pair,after,claims,frames);
            regressed|=was && !now;
            ledger<<pass<<','<<pair.from<<','<<pair.to<<','<<old[i].size()<<','<<was<<','<<local[i].size()<<','
                  <<supported_group(pair,local[i],claims,frames)<<','<<after.size()<<','<<now<<'\n';
        }
        const auto previous=rank(best), current=rank(*updated);
        if(regressed || current.rank()<=previous.rank())break;
        best=*updated;
    }
    return best;
}
struct VerifiedBundle {
    std::vector<MixedOpticsCamera> cameras;
    std::vector<FisheyePairEvidence> support;
    std::size_t reference=0;
    bool solver_aborted=false;
    bool solver_converged=false;
};

VerifiedBundle verify_bundle(const fs::path &out,const CameraBundle &bundle,std::span<const SeriesFrame> frames,
        std::span<const SeriesFitMatch> claims,std::span<const Pair> pairs,const PoseSet &initial,std::size_t reference,
        FisheyeProjection projection=FisheyeProjection::equidistant,bool recover_disconnected_reference=false) {
    detail::DisjointSets checks(frames.size());
    VerifiedBundle verified;
    verified.reference=reference;
    std::ofstream edges(out/"heldout-edges.csv"),matches(out/"heldout.csv"),cameras(out/"cameras.csv");
    edges<<"from,to,heldout,inliers,first_hull,second_hull,status\n";
    matches<<"source,target,x0,y0,x1,y1,error\n"<<std::setprecision(17);
    for(const auto &pair:pairs) {
        if(!initial[pair.from] || !initial[pair.to])continue;
        const auto relative=product(transpose(bundle.poses[pair.to]),bundle.poses[pair.from]);
        const auto inverse=transpose(relative);
        std::vector<PointPair> inliers;
        for(const auto index:pair.validation) {
            const auto &point=claims[index].points;
            const auto error=detail::symmetric_fisheye_pair_error(relative,inverse,point,
                bundle.sensors[pair.from],bundle.sensors[pair.to]);
            if(error<=acceptance.inlier_threshold) {
                inliers.push_back(point);
                matches<<pair.from<<','<<pair.to<<','<<point.left.x<<','<<point.left.y<<','
                       <<point.right.x<<','<<point.right.y<<','<<error<<'\n';
            }
        }
        const auto check=measure_fisheye_pair_support(inliers,pair.validation.size(),frames[pair.from],frames[pair.to]);
        if(check.accepted())checks.join(pair.from,pair.to);
        FisheyePairEvidence entry;
        entry.first=pair.from;
        entry.second=pair.to;
        entry.held_out=pair.validation.size();
        entry.global_holdout_inliers=inliers.size();
        entry.global_holdout_supported=check.accepted();
        verified.support.push_back(entry);
        edges<<pair.from<<','<<pair.to<<','<<entry.held_out<<','<<inliers.size()<<','
             <<check.first_hull_fraction<<','<<check.second_hull_fraction<<','<<check.status<<'\n';
    }
    // The training gauge may lose its edges on independent verification.
    // Keep its component if it still has a verified pair. Otherwise use
    // the largest already verified component without refitting any pose.
    const auto reference_root=checks.root(reference);
    auto selected_root=reference_root;
    if (recover_disconnected_reference) {
        std::vector<std::size_t> members(frames.size());
        for (std::size_t i=0;i<frames.size();++i)
            if (initial[i]) ++members[checks.root(i)];
        if (members[reference_root]<2) {
            for (std::size_t i=0;i<frames.size();++i) {
                if (!initial[i]) continue;
                const auto root=checks.root(i);
                if (members[root]>members[selected_root]) selected_root=root;
            }
        }
        if (selected_root!=reference_root) {
            std::ofstream group(out/"verified-component.csv");
            group<<"sensor,training_reference,selected,verified_component_size\n";
            for (std::size_t i=0;i<frames.size();++i) {
                const auto root=checks.root(i);
                group<<i<<','<<(i==reference)<<','<<(initial[i] && root==selected_root)<<','<<members[root]<<'\n';
            }
            group.close();
            if (!group) throw std::runtime_error("Could not save checked camera component");
        }
    }
    cameras<<"sensor,work_width,work_height,projection,focal,cubic_coefficient_per_rad2,shift_x,shift_y,located,r00,r01,r02,r10,r11,r12,r20,r21,r22\n"
           <<std::setprecision(17);
    for(std::size_t i=0;i<frames.size();++i) {
        const auto shape=frames[i];
        const auto &lens=bundle.lenses[shape.width>shape.height];
        const bool connected=initial[i] && checks.root(i)==selected_root;
        const auto &shift=bundle.centres[i];
        verified.cameras.push_back({shape,lens.focal,lens.bend,shift,
            connected ? std::optional(bundle.poses[i]):std::nullopt,projection});
        cameras<<i<<','<<shape.width<<','<<shape.height
               <<(projection==FisheyeProjection::rectilinear?",rectilinear,":
                 projection==FisheyeProjection::equisolid?",equisolid,":",equidistant,")
               <<lens.focal<<','<<lens.bend<<','
               <<shift.x<<','<<shift.y<<','<<connected;
        for(const auto q:bundle.poses[i])cameras<<','<<q;
        cameras<<'\n';
    }
    for(auto *file:{&cameras,&edges,&matches}) {
        file->close();
        if(!*file)throw std::runtime_error("Could not save mixed calibration evidence");
    }
    return verified;
}

void write_unlocated_pairs(const fs::path &out,std::span<const Pair> pairs,
                           std::span<const detail::FisheyePairFit> seeds,const VerifiedBundle &verified) {
    if (std::ranges::all_of(verified.cameras,[](const auto &camera){return camera.optical_to_reference.has_value();}))
        return;

    std::ofstream ledger(out/"unlocated-pairs.csv");
    ledger<<std::setprecision(17)
          <<"from,to,from_located,to_located,training_claims,seed_inliers,seed_first_hull,seed_second_hull,"
            "seed_status,heldout_claims,heldout_inliers,heldout_status\n";
    const auto key=[](const Pair &p){return std::pair{p.from,p.to};};
    const auto checked_key=[](const FisheyePairEvidence &p){return std::pair{p.first,p.second};};
    for (std::size_t a=0;a<verified.cameras.size();++a)
        for (std::size_t b=a+1;b<verified.cameras.size();++b) {
            const auto first=verified.cameras[a].optical_to_reference.has_value();
            const auto second=verified.cameras[b].optical_to_reference.has_value();
            if (first && second) continue;

            ledger<<a<<','<<b<<','<<first<<','<<second<<',';
            const auto slots=std::pair{a,b};
            const auto pair=std::ranges::lower_bound(pairs,slots,{},key);
            if (pair==pairs.end() || key(*pair)!=slots) {
                ledger<<"0,0,-1,-1,no_feature_claims,0,-1,not_measured\n";
                continue;
            }
            const auto &seed=seeds[std::size_t(pair-pairs.begin())];
            const auto heldout=std::ranges::lower_bound(verified.support,slots,{},checked_key);
            ledger<<pair->training.size()<<','<<seed.count<<','<<seed.support.first_hull_fraction<<','
                  <<seed.support.second_hull_fraction<<','<<seed.support.status<<','<<pair->validation.size()<<',';
            if (heldout==verified.support.end() || checked_key(*heldout)!=slots)
                ledger<<"-1,not_measured\n";
            else
                ledger<<heldout->global_holdout_inliers<<','
                      <<(heldout->global_holdout_supported?"supported":"refused")<<'\n';
        }
    ledger.close();
    if (!ledger) throw std::runtime_error("Could not save unlocated radial camera pairs");
}

VerifiedBundle fit_bundle(const fs::path &out,std::span<const SeriesFrame> frames,
        std::span<const SeriesFitMatch> claims,std::span<const Pair> pairs,std::array<Lens,2> optics,bool individual,
        bool record_unlocated_pairs=false,bool recover_disconnected_reference=false,
        vendor::opencv_lm::SolveResult* retry=nullptr,
        FisheyeProjection projection=FisheyeProjection::equidistant) {
    fs::create_directories(out);
    MixedProfile fit{};
    for (const auto &frame:frames)fit.sensors.push_back(radial_sensor(frame,optics[frame.width>frame.height],projection));
    fit.fit=model_geometry(frames,claims,pairs,fit.sensors);
    std::vector<std::size_t> training;
    std::vector<std::uint8_t> coherent(claims.size());
    std::ofstream links(out/"training-links.csv");
    links<<"from,to,rotation_inliers\n";
    for (std::size_t i=0;i<pairs.size();++i) {
        const auto &p=pairs[i];
        const auto &r=fit.fit.fits[i];
        if (!r.support.accepted())continue;
        const auto inverse=transpose(*r.rotation);
        const auto &a=fit.sensors[p.from],&b=fit.sensors[p.to];
        std::size_t used=0;
        for (const auto id:p.training)
            if (const auto observed=rays(claims[id].points,a,b);
                observed && pixel_error(*r.rotation,inverse,*observed,a,b)<=acceptance.inlier_threshold) {
                coherent[id]=1;
                ++used;
            }
        links<<p.from<<','<<p.to<<','<<used<<'\n';
    }
    links.close();
    std::ofstream seeds(out/"pose-seeds.csv");
    const auto poses=select_pose_seed(fit,pairs,claims,frames,coherent,seeds);
    seeds.close();
    for (std::size_t i=0;i<claims.size();++i)
        if (coherent[i] && poses[claims[i].source] && poses[claims[i].target])training.push_back(i);
    if (training.empty())throw GeometryNotVerified("No training pairs");
    auto objective=cv::makePtr<LensBundle>(frames,claims,std::move(training),optics,poses,fit.fit.reference,individual,
                                            std::span<const Point2d>{},projection);
    auto parameters=objective->start();
    const auto start=objective->residual(parameters);
    if(!start)throw std::runtime_error("Invalid mixed calibration seed");
    const auto before=cv::norm(*start,cv::NORM_L2SQR);
    auto trial=parameters.clone();
    int steps;
    if (retry) {
        *retry=vendor::opencv_lm::retryBounded(*objective,trial,100,1.e-7);
        steps=retry->iterations;
    } else {
        steps=cv::LMSolver::create(objective,100,1.e-7)->run(trial);
    }
    const auto residual=objective->residual(trial);
    const auto after=residual ? cv::norm(*residual,cv::NORM_L2SQR):no_error;
    if (retry && (!retry->converged || !retry->rejectedDomainSteps || !(after<before)))
        throw GeometryNotVerified("No converged domain retry with a lower training loss");
    if(after<=before)parameters=std::move(trial);
    std::ofstream history(out/"calibration.csv");
    history<<"iterations,loss_before,loss_after\n"<<steps<<','<<before<<','<<after<<'\n';
    const auto bundle=objective->decode(parameters);
    if(!bundle)throw std::runtime_error("Invalid final mixed optical model");
    const auto renewed=renew_pair_support(*bundle,frames,claims,pairs,poses,fit.fit.reference,out,individual,projection);
    auto verified=verify_bundle(out,renewed,frames,claims,pairs,poses,fit.fit.reference,
                                projection,recover_disconnected_reference);
    verified.solver_aborted=steps==-1;
    verified.solver_converged=steps>0 && after<=before;
    if (record_unlocated_pairs) write_unlocated_pairs(out,pairs,fit.fit.fits,verified);
    return verified;
}

std::optional<VerifiedBundle> fit_pinhole(const fs::path &out,std::span<const SeriesFrame> frames,
        std::span<const SeriesFitMatch> claims,std::span<const Pair> pairs) {
    std::vector<SeriesFitMatch> training;
    for(const auto &pair:pairs)
        for(const auto index:pair.training)
            training.push_back(claims[index]);
    if(training.empty())
        return {};
    constexpr auto projection=FisheyeProjection::rectilinear;
    FisheyeRotationReview fitted;
    try {
        // The inner fit and any graph decisions see only this split's
        // training claims. The outer holdout is evaluated below.
        fitted=review_fisheye_rotations(frames,training,true);
    } catch(const std::invalid_argument &) {
        return {};
    }
    if(!fitted.training_graph_connected || !(fitted.focal_per_short_side>0.))
        return {};
    CameraBundle bundle;
    bundle.lenses.fill({fitted.focal_per_short_side,0.,{},projection});
    for(std::size_t i=0;i<frames.size();++i) {
        const auto &pose=fitted.optical_to_reference[i];
        bundle.poses.push_back(pose.value_or(identity_homography));
        bundle.centres.emplace_back();
        bundle.sensors.push_back(MixedOpticsCamera{frames[i],fitted.focal_per_short_side,0.,{},pose,projection}.sensor());
    }
    fs::create_directories(out);
    return verify_bundle(out,bundle,frames,claims,pairs,fitted.optical_to_reference,fitted.reference_sensor,projection);
}

bool retains_cameras(const VerifiedBundle &radial,const VerifiedBundle &pinhole) {
    for(std::size_t i=0;i<radial.cameras.size();++i)
        if(radial.cameras[i].optical_to_reference && !pinhole.cameras[i].optical_to_reference)
            return false;
    return true;
}
// Neither candidate generation nor the objective reads final holdouts. Test the
// candidate once on the same held groups and keep the original on any loss.
bool compare_alternative(const fs::path& evidence,const fs::path& diagnostics,
                         VerifiedBundle& fitted,VerifiedBundle& candidate,
                         const vendor::opencv_lm::SolveResult* retry=nullptr) {
    const auto proof=compare_fisheye_centre_models(fitted.support,candidate.support);
    bool supported_pairs_preserved=true;
    std::size_t extra_inliers=0;
    for (const auto& pair:fitted.support) {
        if (!pair.global_holdout_supported) continue;
        const auto checked=std::ranges::find_if(candidate.support,[&](const auto& other) {
            return pair.first==other.first && pair.second==other.second;
        });
        if (checked==candidate.support.end() || checked->held_out!=pair.held_out ||
            !checked->global_holdout_supported || checked->global_holdout_inliers<pair.global_holdout_inliers) {
            supported_pairs_preserved=false;
            break;
        }
        extra_inliers+=checked->global_holdout_inliers-pair.global_holdout_inliers;
    }
    const bool improved=!proof.lost && supported_pairs_preserved && retains_cameras(fitted,candidate) &&
                        (proof.added || extra_inliers);
    std::ofstream record(diagnostics/"decision.json");
    record<<"{\"selected\":"<<std::boolalpha<<improved<<",\"added_verified_pairs\":"<<proof.added
          <<",\"lost_verified_pairs\":"<<proof.lost
          <<",\"extra_inliers_on_retained_pairs\":"<<extra_inliers;
    if(retry) record<<",\"legacy_return\":-1,\"steps\":"<<retry->iterations
                    <<",\"rejected_domain_steps\":"<<retry->rejectedDomainSteps;
    record<<"}\n";
    record.close();
    if (!record) throw std::runtime_error("Could not save alternative optics decision");
    if (improved) {
        const auto base=diagnostics/"baseline";
        fs::rename(evidence/"calibration",base);
        try {
            fs::rename(diagnostics/"candidate",evidence/"calibration");
        } catch (...) {
            fs::rename(base,evidence/"calibration");
            throw;
        }
        fitted=std::move(candidate);
    }
    return improved;
}

std::vector<MixedOpticsCamera> refine_selected_pinhole(const fs::path &out,
        std::span<const SeriesFrame> frames,std::span<const SeriesFitMatch> claims,std::span<const Pair> pairs,
        const VerifiedBundle &baseline) {
    if(std::ranges::any_of(baseline.cameras,[](const auto &camera){return !camera.optical_to_reference;}))
        return {};
    constexpr auto projection=FisheyeProjection::rectilinear;
    const auto focal=baseline.cameras.front().focal;
    CameraBundle mode;
    mode.lenses.fill({focal,0.,{},projection});
    std::vector<RotationCamera> initial;
    PoseSet poses;
    for(const auto &entry:baseline.cameras) {
        const auto &frame=entry.working;
        const auto f=focal*std::min(frame.width,frame.height);
        initial.emplace_back(PinholeIntrinsics{frame.width,frame.height,f,f,(frame.width-1)*.5,(frame.height-1)*.5},
                             *entry.optical_to_reference);
        mode.poses.push_back(*entry.optical_to_reference);
        mode.centres.emplace_back();
        mode.sensors.push_back(entry.sensor());
        poses.push_back(entry.optical_to_reference);
    }
    const auto geometry=model_geometry(frames,claims,pairs,mode.sensors);
    std::vector<SeriesFitMatch> coherent;
    for(std::size_t i=0;i<pairs.size();++i) {
        const auto &fit=geometry.fits[i];
        if(!fit.rotation || !fit.support.accepted())
            continue;
        for(const auto id:pair_witnesses(pairs[i],*fit.rotation,claims,mode.sensors))
            coherent.push_back(claims[id]);
    }
    RotationCameraBundleConfig config;
    config.shared_normalized_focal=true;
    const auto refit=refine_rotation_cameras(initial,coherent,baseline.reference,config);
    if(!fs::create_directory(out))
        throw std::runtime_error("Could not open the independent rectilinear proposal");
    std::ofstream ledger(out/"bundle.csv");
    ledger<<"status,focal_initial,focal_proposed,focal_preview,training,loss_initial,loss_final,retained_links,lost_links,added_links,ready\n"
          <<refit.status<<','<<std::setprecision(17)<<focal<<',';
    std::vector<MixedOpticsCamera> result;
    if (refit.converged && refit.improved_fit) {
        constexpr double step=.5;
        const auto full=refit.proposed.front().intrinsics().fx/std::min(frames.front().width,frames.front().height);
        const auto preview=std::exp(std::lerp(std::log(focal),std::log(full),step));
        mode.lenses.fill({preview,0.,{},projection});
        for(std::size_t i=0;i<frames.size();++i) {
            const auto delta=product(refit.proposed[i].camera_to_world(),transpose(mode.poses[i]));
            cv::Vec3d rotation;
            cv::Rodrigues(cv::Matx33d(delta.data()),rotation);
            mode.poses[i]=increment_world_rotation(mode.poses[i],{step*rotation[0],step*rotation[1],step*rotation[2]});
            mode.sensors[i]=MixedOpticsCamera{frames[i],preview,0.,{},mode.poses[i],projection}.sensor();
        }
        auto trial=verify_bundle(out,mode,frames,claims,pairs,poses,baseline.reference,projection);
        const auto check=compare_fisheye_centre_models(baseline.support,trial.support);
        const auto ready=!check.lost && retains_cameras(baseline,trial);
        ledger<<full<<','<<preview<<','<<coherent.size()<<','<<refit.initial_cost<<','<<refit.final_cost
              <<','<<check.retained<<','<<check.lost<<','<<check.added<<','<<ready<<'\n';
        if (ready)
            result=std::move(trial.cameras);
    } else {
        ledger<<",,"<<coherent.size()<<','<<refit.initial_cost<<','<<refit.final_cost<<",,,,0\n";
    }
    ledger.close();
    if (!ledger)
        throw std::runtime_error("Could not save rectilinear calibration candidate");
    return result;
}
} // namespace

FisheyeSensor MixedOpticsCamera::sensor() const {
    const auto side=double(std::min(working.width,working.height));
    if(projection==FisheyeProjection::equisolid) {
        if(cubic!=0. || quintic!=0.)throw std::invalid_argument("Equal-area retry requires an ideal sensor");
        return FisheyeSensor(working,side*focal,projection,0.,{centre.x*side,centre.y*side});
    }
    if(projection==FisheyeProjection::rectilinear)
        return FisheyeSensor(working,side*focal,projection);
    if(quintic!=0.)return FisheyeSensor::calibrated_equidistant(working,side*focal,{centre.x*side,centre.y*side},cubic,quintic);
    const auto first=side*focal*angular_domain;
    return FisheyeSensor(working,FisheyeRadialProfile{angular_domain,
        {first,0.,first*cubic*angular_domain*angular_domain,0.}},
        {centre.x*side,centre.y*side});
}

MixedCalibration calibrate_mixed_fisheye(const fs::path &evidence,
        std::span<const SeriesFrame> frames,std::span<const SeriesFitMatch> observations,bool consider_rectilinear,
        bool record_unlocated_pairs,bool recover_disconnected_reference) {
    return calibrate_mixed_fisheye(evidence,frames,observations,consider_rectilinear,
                                   record_unlocated_pairs,recover_disconnected_reference,false);
}

MixedCalibration calibrate_mixed_fisheye(const fs::path &evidence,
        std::span<const SeriesFrame> frames,std::span<const SeriesFitMatch> observations,bool consider_rectilinear,
        bool record_unlocated_pairs,bool recover_disconnected_reference,bool try_angular_optics,
        bool bounded_calibration) {
    if(frames.size()<2 || observations.empty())
        throw GeometryNotVerified("Mixed calibration requires overlapping JPEGs with matched features");
    const auto partition=partition_matches(observations);
    const auto screen=estimate_optics(evidence/"model-check"/"optics",frames,observations,partition.model_check,true,bounded_calibration);
    const auto shared=fit_bundle(evidence/"model-check"/"shared",frames,observations,partition.model_check,screen,false);
    const auto individual=fit_bundle(evidence/"model-check"/"individual",frames,observations,partition.model_check,screen,true);
    const auto choice=compare_fisheye_centre_models(shared.support,individual.support);
    std::ofstream decision(evidence/"centre-model.json");
    decision<<"{\"model\":\""<<(choice.use_individual_centres()?"individual":"shared")<<"\",\"retained\":"
            <<choice.retained<<",\"added\":"<<choice.added<<",\"lost\":"<<choice.lost<<"}\n";
    decision.close();
    if(!decision)throw std::runtime_error("Could not save mixed optical model decision");
    std::optional<std::array<Lens,2>> angular_optics;
    const auto optics=estimate_optics(evidence/"optics",frames,observations,partition.final_fit,false,
                                      bounded_calibration,try_angular_optics?&angular_optics:nullptr);
    auto fitted=fit_bundle(evidence/"calibration",frames,observations,partition.final_fit,optics,
                           choice.use_individual_centres(),record_unlocated_pairs,recover_disconnected_reference);
    const auto* selected_optics=&optics;
    if (angular_optics) {
        const auto diagnostics=evidence/"angular-optics";
        const auto alternate=diagnostics/"candidate";
        std::optional<VerifiedBundle> alternative;
        try {
            alternative=fit_bundle(alternate,frames,observations,partition.final_fit,*angular_optics,
                                   choice.use_individual_centres(),record_unlocated_pairs,recover_disconnected_reference);
        } catch (const GeometryNotVerified& error) {
            fs::create_directories(diagnostics);
            std::ofstream rejected(diagnostics/"rejected.txt");
            rejected<<error.what()<<'\n';
            if (!rejected) throw std::runtime_error("Could not save angular optics failure");
        }
        if (alternative) {
            if (compare_alternative(evidence,diagnostics,fitted,*alternative))
                selected_optics=&*angular_optics;
        }
    }
    if (bounded_calibration && fitted.solver_aborted) {
        const auto diagnostics=evidence/"bounded-calibration";
        vendor::opencv_lm::SolveResult retry;
        try {
            auto candidate=fit_bundle(diagnostics/"candidate",frames,observations,partition.final_fit,
                                      *selected_optics,choice.use_individual_centres(),record_unlocated_pairs,
                                      recover_disconnected_reference,&retry);
            compare_alternative(evidence,diagnostics,fitted,candidate,&retry);
        } catch (const GeometryNotVerified& error) {
            fs::create_directories(diagnostics);
            std::ofstream rejected(diagnostics/"rejected.txt");
            rejected<<error.what()<<"\n";
            rejected.close();
            if (!rejected) throw std::runtime_error("Cannot record bounded calibration failure");
        }
    }
    if(consider_rectilinear) {
        const auto &radial=choice.use_individual_centres()?individual:shared;
        const auto pinhole=fit_pinhole(evidence/"model-check"/"pinhole",frames,observations,partition.model_check);
        const auto screening=pinhole?compare_fisheye_centre_models(radial.support,pinhole->support)
                                    :FisheyeCentreModelComparison{};
        const auto screened=pinhole && screening.added && !screening.lost && retains_cameras(radial,*pinhole);
        auto final=screened?fit_pinhole(evidence/"pinhole",frames,observations,partition.final_fit)
                           :std::optional<VerifiedBundle>{};
        const auto confirmation=final?compare_fisheye_centre_models(fitted.support,final->support)
                                     :FisheyeCentreModelComparison{};
        const auto accepted=final && confirmation.added && !confirmation.lost && retains_cameras(fitted,*final);
        const auto write=[&](std::ostream &record,const FisheyeCentreModelComparison &proof) {
            record<<"{\"retained\":"<<proof.retained<<",\"added\":"<<proof.added<<",\"lost\":"<<proof.lost<<'}';
        };
        std::ofstream selection(evidence/"projection-selection.json");
        selection<<"{\"selected\":\""<<(accepted?"rectilinear":"radial")
                 <<"\",\"model_check_available\":"<<std::boolalpha<<bool(pinhole)<<",\"model_check\":";
        write(selection,screening);
        selection<<",\"independent_confirmation_available\":"<<bool(final)<<",\"confirmation\":";
        write(selection,confirmation);
        selection<<"}\n";
        selection.close();
        if(!selection)
            throw std::runtime_error("Could not save projection family decision");

        if(accepted) {
            const auto refinement=evidence/"rectilinear-refinement";
            std::vector<MixedOpticsCamera> refined;
            try {
                refined=refine_selected_pinhole(refinement,frames,observations,partition.final_fit,*final);
            } catch(const std::exception &error) {
                fs::create_directories(refinement);
                std::ofstream refused(refinement/"failure.txt");
                refused<<error.what()<<'\n';
            }
            return {std::move(final->cameras),false,true,std::move(refined)};
        }
    }
    return {std::move(fitted.cameras),choice.use_individual_centres()};
}
namespace {
using RotationMatrix=cv::Matx33d;

struct ExtensionReading {
    std::size_t first,second;
    cv::Vec3d first_ray,second_ray;
    double pixels_per_radian;
};

class FrozenPoseSolver final : public cv::LMSolver::Callback {
public:
    FrozenPoseSolver(std::vector<RotationMatrix> poses,std::vector<int> offsets,
                     std::vector<ExtensionReading> readings)
        : poses_(std::move(poses)),offsets_(std::move(offsets)),readings_(std::move(readings)) {}

    std::vector<RotationMatrix> rotations(const cv::Mat &parameters) const {
        auto poses=poses_;
        for(std::size_t i=0;i<offsets_.size();++i) {
            const auto k=offsets_[i];
            if(k<0)continue;
            const cv::Vec3d angles(parameters.at<double>(k),parameters.at<double>(k+1),parameters.at<double>(k+2));
            RotationMatrix change;
            cv::Rodrigues(angles,change);
            poses[i]=change*poses[i];
        }
        return poses;
    }

    cv::Mat residual(const cv::Mat &parameters) const {
        const auto poses=rotations(parameters);
        cv::Mat result(int(3*readings_.size()),1,CV_64F);
        for(std::size_t i=0;i<readings_.size();++i) {
            const auto &m=readings_[i];
            auto value=(poses[m.first]*m.first_ray-poses[m.second]*m.second_ray)*m.pixels_per_radian;
            const auto scale=cv::norm(value)/acceptance.inlier_threshold;
            if(scale>0.)value*=std::sqrt(std::log1p(scale*scale))/scale;
            for(int k=0;k<3;++k)result.at<double>(int(3*i)+k)=value[k];
        }
        return result;
    }

    bool compute(cv::InputArray p,cv::OutputArray errors,cv::OutputArray jacobian) const override {
        const auto parameters=p.getMat();
        residual(parameters).copyTo(errors);
        if(!jacobian.needed())return true;
        constexpr double step=1.e-6;
        auto upper=parameters.clone(),lower=parameters.clone();
        jacobian.create(int(3*readings_.size()),parameters.rows,CV_64F);
        auto matrix=jacobian.getMat();
        for(int i=0;i<parameters.rows;++i) {
            upper.at<double>(i)+=step;
            lower.at<double>(i)-=step;
            cv::subtract(residual(upper),residual(lower),matrix.col(i));
            matrix.col(i)/=2.*step;
            upper.at<double>(i)=lower.at<double>(i)=parameters.at<double>(i);
        }
        return true;
    }

private:
    std::vector<RotationMatrix> poses_;
    std::vector<int> offsets_;
    std::vector<ExtensionReading> readings_;
};

Homography pose_array(const RotationMatrix &matrix) {
    Homography out;
    std::copy_n(matrix.val,out.size(),out.begin());
    return out;
}
} // namespace

std::vector<MixedOpticsCamera> extend_mixed_calibration(const fs::path &evidence,
        std::span<const MixedOpticsCamera> baseline,std::span<const MixedOpticsCamera> alternative,
        std::span<const SeriesFitMatch> observations) {
    if(baseline.size()!=alternative.size() || observations.empty())
        throw std::invalid_argument("Different frame sets in spatial camera recovery");
    std::vector<SeriesFrame> frames;
    std::vector<FisheyeSensor> original_sensors,sensors;
    std::vector<std::size_t> protected_frames;
    RotationMatrix alignment_sum=RotationMatrix::zeros();
    std::size_t common=0;
    for(std::size_t i=0;i<baseline.size();++i) {
        const auto &before=baseline[i],&after=alternative[i];
        if(before.working.width!=after.working.width || before.working.height!=after.working.height)
            throw std::invalid_argument("Spatial camera recovery uses different source dimensions");
        frames.push_back(before.working);
        original_sensors.push_back(after.sensor());
        if(!before.optical_to_reference)continue;
        protected_frames.push_back(i);
        if(after.optical_to_reference) {
            alignment_sum+=RotationMatrix(before.optical_to_reference->data())*
                           RotationMatrix(after.optical_to_reference->data()).t();
            ++common;
        }
    }
    if(common<2)return {};
    const cv::SVD svd(cv::Mat(alignment_sum),cv::SVD::FULL_UV);
    const RotationMatrix u(svd.u.ptr<double>()),vt(svd.vt.ptr<double>());
    auto parity=RotationMatrix::eye();
    if(cv::determinant(u*vt)<0.)parity(2,2)=-1.;
    const auto alignment=u*parity*vt;

    std::vector<MixedOpticsCamera> candidate;
    std::vector<RotationMatrix> poses;
    std::vector<int> offsets(baseline.size(),-1);
    int parameter_count=0;
    for(std::size_t i=0;i<baseline.size();++i) {
        const bool frozen=baseline[i].optical_to_reference.has_value();
        const auto &model=frozen?baseline[i]:alternative[i];
        auto pose=RotationMatrix::eye();
        if(model.optical_to_reference) {
            pose=RotationMatrix(model.optical_to_reference->data());
            if(!frozen) {
                pose=alignment*pose;
                offsets[i]=parameter_count;
                parameter_count+=3;
            }
        }
        candidate.push_back(model);
        sensors.push_back(model.sensor());
        poses.push_back(pose);
    }
    if(!parameter_count)return {};

    const auto partition=partition_matches(observations);
    std::vector<ExtensionReading> readings;
    for(const auto &pair:partition.final_fit) {
        const auto a=pair.from,b=pair.to;
        if((offsets[a]<0 && offsets[b]<0) || !alternative[a].optical_to_reference ||
           !alternative[b].optical_to_reference)continue;
        const auto orientation=product(transpose(*alternative[b].optical_to_reference),*alternative[a].optical_to_reference);
        const auto inliers=pair_witnesses(pair,orientation,observations,original_sensors);
        if(!supported_group(pair,inliers,observations,frames))continue;
        const auto pixel_scale=.5*(candidate[a].focal*std::min(frames[a].width,frames[a].height)+
                                  candidate[b].focal*std::min(frames[b].width,frames[b].height));
        for(const auto id:inliers) {
            const auto &p=observations[id].points;
            if(const auto r=rays(p,sensors[a],sensors[b]))
                readings.push_back({a,b,{r->from.x,r->from.y,r->from.z},{r->to.x,r->to.y,r->to.z},pixel_scale});
        }
    }
    if(readings.empty())return {};
    const auto training_count=readings.size();
    auto solver=cv::makePtr<FrozenPoseSolver>(std::move(poses),std::move(offsets),std::move(readings));
    cv::Mat parameters=cv::Mat::zeros(parameter_count,1,CV_64F);
    const auto start=cv::norm(solver->residual(parameters),cv::NORM_L2SQR);
    const auto steps=cv::LMSolver::create(solver,40,1.e-7)->run(parameters);
    const auto end=cv::norm(solver->residual(parameters),cv::NORM_L2SQR);
    std::ofstream fit(evidence/"frozen-refit.csv");
    fit<<"training,iterations,initial_cost,final_cost\n"<<training_count<<','<<steps<<','
       <<std::setprecision(17)<<start<<','<<end<<'\n';
    fit.close();
    if(!fit)throw std::runtime_error("Could not record frozen camera refinement");
    if(steps<0 || !(end<start))return {};

    const auto refined=solver->rotations(parameters);
    detail::DisjointSets verified(baseline.size());
    for(const auto i:protected_frames)verified.join(protected_frames.front(),i);
    std::ofstream edges(evidence/"heldout-edges.csv");
    edges<<"from,to,heldout,inliers,first_hull,second_hull,status\n";
    for(const auto &pair:partition.final_fit) {
        const auto a=pair.from,b=pair.to;
        if(!candidate[a].optical_to_reference || !candidate[b].optical_to_reference)continue;
        const auto r=refined[b].t()*refined[a];
        const auto orientation=pose_array(r),inverse=pose_array(r.t());
        std::vector<PointPair> inliers;
        for(const auto id:pair.validation) {
            const auto &p=observations[id].points;
            if(detail::symmetric_fisheye_pair_error(orientation,inverse,p,sensors[a],sensors[b])<=acceptance.inlier_threshold)
                inliers.push_back(p);
        }
        const auto support=measure_fisheye_pair_support(inliers,pair.validation.size(),frames[a],frames[b]);
        if(support.accepted())verified.join(a,b);
        edges<<a<<','<<b<<','<<pair.validation.size()<<','<<inliers.size()<<','
             <<support.first_hull_fraction<<','<<support.second_hull_fraction<<','<<support.status<<'\n';
    }
    edges.close();
    if(!edges)throw std::runtime_error("Could not record spatial heldout camera links");

    std::size_t attached=0;
    for(std::size_t i=0;i<candidate.size();++i) {
        if(baseline[i].optical_to_reference || !candidate[i].optical_to_reference)continue;
        if(verified.root(i)==verified.root(protected_frames.front())) {
            candidate[i].optical_to_reference=pose_array(refined[i]);
            ++attached;
        } else candidate[i].optical_to_reference.reset();
    }
    if(!attached)return {};
    return candidate;
}

#include "fisheye_gap/projection_fit.inc"

std::vector<MixedOpticsCamera> rebase_mixed_calibration(const fs::path &evidence,
        std::span<const SeriesFrame> frames,std::span<const MixedOpticsCamera> baseline,
        std::span<const SeriesFitMatch> primary_matches,std::span<const SeriesFitMatch> spatial_matches,
        bool consider_rectilinear,bool bounded_calibration,
        std::span<const MixedOpticsCamera> shared_seed) {
    if(baseline.size()!=frames.size() || primary_matches.empty() || spatial_matches.empty())return {};
    const auto primary=partition_matches(primary_matches);
    std::vector<FisheyeSensor> original;
    for(const auto &camera:baseline)original.push_back(camera.sensor());

    std::vector<SeriesFitMatch> reserved;
    std::vector<Pair> protected_pairs;
    for(const auto &pair:primary.final_fit) {
        const auto &a=baseline[pair.from].optical_to_reference;
        const auto &b=baseline[pair.to].optical_to_reference;
        if(!a||!b)continue;
        const auto relative=product(transpose(*b),*a),inverse=transpose(relative);
        std::vector<PointPair> inliers;
        for(const auto id:pair.validation) {
            const auto &m=primary_matches[id].points;
            if(detail::symmetric_fisheye_pair_error(relative,inverse,m,original[pair.from],original[pair.to])
               <=acceptance.inlier_threshold)inliers.push_back(m);
        }
        if(!measure_fisheye_pair_support(inliers,pair.validation.size(),frames[pair.from],frames[pair.to]).accepted())
            continue;
        protected_pairs.push_back(pair);
        for(const auto id:pair.validation)reserved.push_back(primary_matches[id]);
    }
    if(reserved.empty())return {};

    // Remove whole endpoint groups shared with the prior holdout, so the
    // alternative cannot see those source observations at any fitting stage.
    std::vector<SeriesFitMatch> joint(spatial_matches.begin(),spatial_matches.end());
    joint.insert(joint.end(),reserved.begin(),reserved.end());
    const auto groups=detail::group_match_endpoints(joint,3,200'000);
    if(!groups.completed)return {};
    const auto group_of=[&](std::size_t i){return groups.endpoint_groups[groups.match_endpoints[i][0]];};
    std::vector<bool> held_out(groups.count);
    for(std::size_t i=spatial_matches.size();i<joint.size();++i)held_out[group_of(i)]=true;
    std::vector<SeriesFitMatch> fitting;
    fitting.reserve(spatial_matches.size());
    for(std::size_t i=0;i<spatial_matches.size();++i)
        if(!held_out[group_of(i)])fitting.push_back(spatial_matches[i]);
    if(fitting.empty())return {};

    fs::create_directories(evidence);
    std::ofstream split(evidence/"training-split.csv");
    split<<"prior_holdout,spatial_input,spatial_fitting\n"
         <<reserved.size()<<','<<spatial_matches.size()<<','<<fitting.size()<<'\n';
    split.close();
    if(!split)throw std::runtime_error("Could not record separation of camera audit from fitting");

    MixedCalibration alternative{};
    bool restarted=!shared_seed.empty();
    if (!restarted) {
        try {
            alternative=calibrate_mixed_fisheye(evidence/"proposed",frames,fitting,consider_rectilinear);
        } catch (const InvalidBundleOptics&) {
            if (!bounded_calibration || consider_rectilinear) throw;
            restarted=true;
        }
    }
    if (restarted) {
        if (!bounded_calibration || consider_rectilinear) return {};
        const auto restart=evidence/"domain-restart";
        fs::create_directories(restart);
        const auto parts=partition_matches(fitting);
        const auto complete=[](const VerifiedBundle& model){
            return model.solver_converged && std::ranges::all_of(model.cameras,[](const auto& c){
                return c.optical_to_reference.has_value();
            });
        };
        std::array<Lens,2> initial{};
        if (shared_seed.empty()) {
            // Recover from an invalid trial using a fresh estimate from the
            // inner split, not clipped parameters or withheld observations.
            initial=estimate_optics(restart/"optics",frames,fitting,parts.model_check,true,true);
            const auto screened=fit_bundle(restart/"screen",frames,fitting,parts.model_check,initial,false);
            if (!complete(screened)) return {};
            for (const auto& camera:screened.cameras) {
                const bool landscape=camera.working.width>camera.working.height;
                initial[landscape]={camera.focal,camera.cubic,camera.centre,camera.projection};
            }
        } else {
            // A fully connected shared fit improved geometry but failed
            // colour checks. Use its intrinsics only, never its rendering.
            // Do not collapse distinct centres back into one by averaging.
            if (shared_seed.size()!=frames.size()) return {};
            // LensBundle validates both parameter groups, even when only
            // portrait or only landscape photographs remain.
            initial=estimate_optics(restart/"optics",frames,fitting,parts.model_check,true,true);
            std::array<bool,2> assigned{};
            for (const auto& camera:shared_seed) {
                if (!camera.optical_to_reference || camera.projection!=FisheyeProjection::equidistant ||
                    camera.quintic!=0.) return {};
                const bool landscape=camera.working.width>camera.working.height;
                auto& lens=initial[landscape];
                if (assigned[landscape] && (lens.focal!=camera.focal || lens.bend!=camera.cubic ||
                    lens.shift.x!=camera.centre.x || lens.shift.y!=camera.centre.y)) return {};
                lens={camera.focal,camera.cubic,camera.centre,camera.projection};
                assigned[landscape]=true;
            }
        }
        // Keep a common lens per orientation, with independent centres.
        // The original groups must still pass every holdout check below.
        auto refit=fit_bundle(restart/"calibration",frames,fitting,parts.final_fit,initial,true,true,true);
        if (!complete(refit)) return {};
        alternative.cameras=std::move(refit.cameras);
        alternative.individual_centres=true;
    }
    RotationMatrix gauge_sum=RotationMatrix::zeros();
    std::size_t anchors=0;
    std::vector<FisheyeSensor> calibrated;
    for(std::size_t i=0;i<frames.size();++i) {
        const auto &a=baseline[i].optical_to_reference;
        const auto &b=alternative.cameras[i].optical_to_reference;
        if(a) {
            if(!b)return {};
            gauge_sum+=RotationMatrix(a->data())*RotationMatrix(b->data()).t();
            ++anchors;
        }
        calibrated.push_back(alternative.cameras[i].sensor());
    }
    if(anchors<2)return {};

    std::ofstream ledger(evidence/"heldout-edges.csv");
    ledger<<"from,to,reserved,prior_inliers,proposed_inliers,prior_status,proposed_status\n";
    bool retained=true,improved=false;
    for(const auto &pair:protected_pairs) {
        const auto a=pair.from,b=pair.to;
        const auto baseline_rotation=product(transpose(*baseline[b].optical_to_reference),
                                            *baseline[a].optical_to_reference);
        const auto proposed_rotation=product(transpose(*alternative.cameras[b].optical_to_reference),
                                            *alternative.cameras[a].optical_to_reference);
        const auto before_inverse=transpose(baseline_rotation),after_inverse=transpose(proposed_rotation);
        std::vector<PointPair> before,after;
        for(const auto id:pair.validation) {
            const auto &point=primary_matches[id].points;
            if(detail::symmetric_fisheye_pair_error(baseline_rotation,before_inverse,point,original[a],original[b])
               <=acceptance.inlier_threshold)before.push_back(point);
            if(detail::symmetric_fisheye_pair_error(proposed_rotation,after_inverse,point,calibrated[a],calibrated[b])
               <=acceptance.inlier_threshold)after.push_back(point);
        }
        const auto support=measure_fisheye_pair_support(after,pair.validation.size(),frames[a],frames[b]);
        retained&=support.accepted() && after.size()>=before.size();
        improved|=after.size()>before.size();
        ledger<<a<<','<<b<<','<<pair.validation.size()<<','<<before.size()<<','<<after.size()
              <<",supported,"<<support.status<<'\n';
    }
    ledger.close();
    if(!ledger)throw std::runtime_error("Could not record the independent comparison of camera models");
    if(!retained||!improved)return {};

    const cv::SVD svd(cv::Mat(gauge_sum),cv::SVD::FULL_UV);
    if(svd.w.at<double>(2)<1.e-8)return {};
    const RotationMatrix u(svd.u.ptr<double>()),vt(svd.vt.ptr<double>());
    auto parity=RotationMatrix::eye();
    if(cv::determinant(u*vt)<0.)parity(2,2)=-1.;
    const auto gauge=u*parity*vt;
    for(auto &camera:alternative.cameras)
        if(camera.optical_to_reference)
            camera.optical_to_reference=pose_array(gauge*RotationMatrix(camera.optical_to_reference->data()));
    if (restarted) {
        // verify_bundle records pre-gauge poses. Record exactly what the
        // renderer will receive, separately from the rejected initial fit.
        write_render_poses(evidence/"domain-restart"/"render-cameras.csv",alternative.cameras);
    }
    return alternative.cameras;
}

#ifdef PANORAMA_HAVE_PAIR_PROFILE
#include "fisheye_gap/loop_fit.inc"
#endif
} // namespace panorama::fisheye_cli
