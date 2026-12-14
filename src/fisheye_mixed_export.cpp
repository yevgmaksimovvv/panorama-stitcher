#include "fisheye_mixed_export.hpp"
#include "fisheye_mixed_calibration.hpp"
#include "fisheye_gap/projection_retry.hpp"
#include "fisheye_commands.hpp"
#ifdef PANORAMA_HAVE_PAIR_PROFILE
#include "fisheye_gap/pair_api.hpp"
#include "fisheye_gap/pair_common.hpp"
#include "fisheye_gap/loop_fit.hpp"
#include "fisheye_gap/loop_guard.hpp"
#endif
#include "fisheye_factory_geometry.hpp"
#include "fisheye_nadir_view.hpp"
#ifdef PANORAMA_HAVE_SPHERE_GAP
#include "fisheye_gap/planar_donor.hpp"
#include "fisheye_gap/rim_review.hpp"
#include "fisheye_gap/rim_visibility.hpp"
#endif
#include "fisheye_source_line_horizon.hpp"
#include "fisheye_verification_error.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/projected_sample_grid.hpp"
#include <opencv2/imgproc.hpp>
#include "panorama/detail/fisheye_native_matching.hpp"
#include "panorama/fisheye_aperture.hpp"
#include "panorama/fisheye_device_aperture.hpp"
#include "panorama/resampling.hpp"
#include "panorama/spherical_capacity.hpp"
#include "panorama/spherical_view_manifest.hpp"

#include <opencv2/core.hpp>
#include <opencv2/calib3d.hpp>
#include <openssl/evp.h>
#include <stb_image.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <map>
#include <numbers>
#include <stdexcept>
#include <tuple>

namespace panorama::fisheye_cli {
std::string file_sha256(const std::filesystem::path &file) {
    std::ifstream input(file,std::ios::binary);
    std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> digest(EVP_MD_CTX_new(),EVP_MD_CTX_free);
    if(!input || !digest || EVP_DigestInit_ex(digest.get(),EVP_sha256(),nullptr)!=1)
        throw std::runtime_error("Could not read SHA-256 input "+file.string());
    std::array<char,65536> bytes;
    while(input) {
        input.read(bytes.data(),bytes.size());
        if(EVP_DigestUpdate(digest.get(),bytes.data(),std::size_t(input.gcount()))!=1)
            throw std::runtime_error("Could not update SHA-256 for "+file.string());
    }
    std::array<unsigned char,32> value;
    unsigned length=0;
    if(!input.eof() || input.bad() || EVP_DigestFinal_ex(digest.get(),value.data(),&length)!=1 ||
            length!=value.size())throw std::runtime_error("Incomplete SHA-256 for "+file.string());
    std::string result;
    result.reserve(64);
    constexpr std::string_view hex="0123456789abcdef";
    for(const unsigned char byte:value) {
        result.push_back(hex[byte>>4]);
        result.push_back(hex[byte&15]);
    }
    return result;
}

namespace {
using namespace detail::native_fisheye;
namespace fs=std::filesystem;

struct Input {
    fs::path file;
    std::string sha256;
    SeriesFrame shape;
    std::uint64_t fingerprint=0;
    RgbImage resident{};
};

bool exceeds_resident_rgb_budget(std::span<const Input> inputs) {
    std::size_t total=0;
    for(const auto &input:inputs) {
        int width=0,height=0,channels=0;
        if(!stbi_info(input.file.string().c_str(),&width,&height,&channels) || width<=0 || height<=0)
            return false; // Preserve the usual image-specific error at decode.
        const auto size=checked_area(width,height);
        if(size>maximum_original_series_pixels-total)
            return true;
        total+=size;
    }
    return false;
}

struct Camera {
    FisheyeSensor rays;
    FisheyeAcquiredAperture aperture;
    bool aperture_measured=false;
};

struct SpatialSubset {
    std::vector<std::size_t> original_ids;
    std::vector<SeriesFrame> frames;
    std::vector<SeriesFitMatch> observations;
};

SpatialSubset spatial_subset(std::span<const SeriesFrame> frames,
                            std::span<const SeriesFitMatch> observations,
                            std::span<const MixedOpticsCamera> baseline) {
    std::map<std::pair<std::size_t,std::size_t>,std::size_t> counts;
    for(const auto &match:observations)
        ++counts[{match.source,match.target}];
    std::vector<bool> possible(frames.size());
    for(const auto &[pair,count]:counts)
        if(count>=GeometryConfig{}.minimum_inliers) {
            possible[pair.first]=true;
            possible[pair.second]=true;
        }

    SpatialSubset subset;
    std::vector<std::size_t> compact(frames.size(),frames.size());
    for(std::size_t i=0;i<frames.size();++i) {
        // Even a perfect fit with fewer observations than the geometry
        // minimum cannot certify an edge. Keep already located sources.
        if(!possible[i] && !baseline[i].optical_to_reference)continue;
        compact[i]=subset.frames.size();
        subset.original_ids.push_back(i);
        subset.frames.push_back(frames[i]);
    }
    if(subset.frames.size()<2 || subset.frames.size()==frames.size())return {};
    for(auto match:observations) {
        match.source=compact[match.source];
        match.target=compact[match.target];
        if(match.source<subset.frames.size() && match.target<subset.frames.size())
            subset.observations.push_back(match);
    }
    return subset;
}



void csv_path(std::ostream &stream,const fs::path &file) {
    stream<<'"';
    for(const char c:file.string()) {
        if(c=='"')stream<<'"';
        stream<<c;
    }
    stream<<'"';
}

void finish(std::ofstream &stream) {
    stream.close();
    if(!stream)throw std::runtime_error("Could not save mixed fisheye evidence");
}
struct SourceProjection {
    Point2d native;
    double optical_z;
};

std::optional<SourceProjection> project_native(const MixedOpticsCamera &model,const FisheyeSensor &sensor,
        SeriesFrame image,Direction3d world,bool bounded_working_grid) {
    if(!model.optical_to_reference)return {};
    const auto &matrix=*model.optical_to_reference;
    const Direction3d local{matrix[0]*world.x+matrix[3]*world.y+matrix[6]*world.z,
                            matrix[1]*world.x+matrix[4]*world.y+matrix[7]*world.z,
                            matrix[2]*world.x+matrix[5]*world.y+matrix[8]*world.z};
    const auto point=bounded_working_grid?sensor.coordinate(local):sensor.model_coordinate(local);
    if(!point)return {};
    const auto grid=model.working;
    return SourceProjection{{(point->x+.5)*image.width/grid.width-.5,
                             (point->y+.5)*image.height/grid.height-.5},local.z};
}

// Excluding a lens margin from the model's context does not remove a single
// acquired pixel from the composition. A ray with an interior alternative is kept.
template<class Projection>
std::size_t write_rim_context_mask(const fs::path& output,const SphericalComposition& composed,
                                  std::span<const Camera> cameras,const Projection& project) {
    const auto w=composed.rgb.width,h=composed.rgb.height;
    RgbImage excluded{w,h,std::vector<std::uint8_t>(3*checked_area(w,h))};
    const auto on_margin=[&](std::size_t source,Direction3d ray)->std::optional<bool> {
        const auto projected=project(source,ray);
        if (!projected) return {};
        const auto& circle=cameras[source].aperture.circle;
        if (!circle) return false;
        const auto p=projected->native;
        const auto far_tap=[](double at,double centre) {
            return std::max(std::abs(std::floor(at)-centre),std::abs(std::ceil(at)-centre));
        };
        const double radius=std::hypot(far_tap(p.x,circle->centre.x),far_tap(p.y,circle->centre.y));
        return circle->usable_radius-radius<=2.*(circle->measured_radius-circle->usable_radius);
    };
    std::size_t count=0;
    for (std::size_t p=0;p<composed.owner.size();++p) {
        const auto source=composed.owner[p];
        if (source>=cameras.size() || !cameras[source].aperture.circle) continue;
        const auto ray=equirectangular_direction({double(p%w),double(p/w)},w,h);
        if (!on_margin(source,ray).value_or(false)) continue;
        bool interior=false;
        for (std::size_t i=0;i<cameras.size() && !interior;++i) {
            if (i==source) continue;
            const auto margin=on_margin(i,ray);
            interior=margin.has_value() && !*margin;
        }
        if (!interior) {
            std::fill_n(excluded.pixels.data()+3*p,3,255);
            ++count;
        }
    }
    write_rgb_png(output,excluded);
    return count;
}

enum class GapEvidence { outside_located_sensors, unlocated_source_possible, outside_verified_apertures,
                         verified_sample_missing, profile_disagreement };

template<class Projection>
void write_mixed_gap_diagnosis(const fs::path &result,std::span<const std::uint8_t> rgba,
        const SphericalComposition &composed,std::span<const Input> inputs,
        std::span<const Camera> cameras,std::span<const MixedOpticsCamera> models,const Projection &project,bool check_profile=false) {
    const auto w=composed.rgb.width,h=composed.rgb.height,area=checked_area(w,h);
    if(rgba.size()!=area*4 || inputs.size()!=models.size() || cameras.size()!=models.size() ||
        composed.coverage.size()!=area)
        throw std::runtime_error("Coverage diagnosis must refer to the selected mixed sphere");

    std::vector<std::size_t> unlocated,unconfirmed_apertures;
    std::vector<FisheyeSensor> sensors;
    sensors.reserve(models.size());
    for(std::size_t source=0;source<models.size();++source) {
        sensors.push_back(models[source].sensor());
        if(!models[source].optical_to_reference)unlocated.push_back(source);
        else if(!cameras[source].aperture_measured)unconfirmed_apertures.push_back(source);
    }

    constexpr std::array names{"outside_located_sensor_footprints","possibility_of_coverage_from_unlocated_sources",
                               "inside_sensor_without_verified_aperture_sample","verified_sample_missing_from_export","unconfirmed_under_competing_profile_projections"};
    constexpr std::array<std::array<std::uint8_t,3>,5> colours{{{23,88,189},{130,72,168},{235,161,0},{223,50,53},{102,189,118}}};
    struct Tally {std::size_t pixels=0,equator=0,north=0,south=0; double solid_angle=0.;};
    std::array<Tally,names.size()> totals{};
    RgbImage mask{w,h,std::vector<std::uint8_t>(3*area)};
    std::size_t gaps=0;
    for(std::size_t y=0;y<h;++y) {
        const auto top=std::numbers::pi*(.5-double(y)/h);
        const auto bottom=std::numbers::pi*(.5-double(y+1)/h);
        const auto pixel_angle=2.*std::numbers::pi/w*(std::sin(top)-std::sin(bottom));
        for(std::size_t x=0;x<w;++x) {
            const auto p=y*w+x;
            const auto alpha=rgba[4*p+3];
            if(alpha==255)continue;
            if(alpha!=0)throw std::runtime_error("Unexpected fractional alpha in a mixed native export");
            ++gaps;
            auto evidence=unlocated.empty()?GapEvidence::outside_located_sensors:GapEvidence::unlocated_source_possible;
            if(composed.coverage[p].any())evidence=GapEvidence::verified_sample_missing;
            else {
                const auto ray=equirectangular_direction({double(x),double(y)},w,h);
                for(std::size_t f=0;f<models.size();++f) {
                    if(project(f,ray)) {evidence=GapEvidence::verified_sample_missing;break;}
                    if(check_profile){
                        const auto candidate=project_native(models[f],sensors[f],inputs[f].shape,ray,true);
                        if(candidate && cameras[f].aperture_measured && cameras[f].aperture.contains_interpolation_taps(candidate->native))
                            evidence=GapEvidence::profile_disagreement;
                    }
                    if(evidence==GapEvidence::profile_disagreement || evidence==GapEvidence::outside_verified_apertures)continue;
                    const auto &shape=inputs[f].shape;
                    const auto nominal=project_native(models[f],sensors[f],shape,ray,false);
                    const FisheyeAcquiredAperture full_sensor{shape.width,shape.height,{}};
                    if(nominal && full_sensor.contains_interpolation_taps(nominal->native))
                        evidence=GapEvidence::outside_verified_apertures;
                }
            }
            const auto index=std::size_t(evidence);
            auto &tally=totals[index];
            ++tally.pixels;
            tally.equator+=y==h/2;
            tally.north+=y==0;
            tally.south+=y==h-1;
            tally.solid_angle+=pixel_angle;
            std::ranges::copy(colours[index],mask.pixels.begin()+3*p);
        }
    }
    if(gaps!=area-composed.covered)
        throw std::runtime_error("Projected coverage diagnosis does not match the selected PNG alpha");

    write_rgb_png(result/"coverage-diagnosis.png",mask);
    std::ofstream out(result/"coverage-diagnosis.json");
    out<<std::setprecision(17)<<"{\"image\":\"panorama.png\",\"image_sha256\":\""<<file_sha256(result/"panorama.png")
       <<"\",\"mask\":\"coverage-diagnosis.png\",\"source_manifest\":\"../logs/sources.csv\","
         "\"scope\":\"encoded_pixel_centres_and_fitted_camera_models\",\"width\":"<<w
       <<",\"height\":"<<h<<",\"transparent_pixels\":"<<gaps
       <<",\"opaque_mask_rgb\":[0,0,0]";
    const auto write_ids=[&](std::string_view field,const std::vector<std::size_t> &ids) {
        out<<",\""<<field<<"\":[";
        for(std::size_t i=0;i<ids.size();++i)out<<(i?",":"")<<ids[i];
        out<<']';
    };
    write_ids("unlocated_sources",unlocated);
    write_ids("located_sources_without_confirmed_aperture",unconfirmed_apertures);
    out<<",\"regions\":[";
    for(std::size_t i=0;i<(check_profile?names.size():names.size()-1);++i) {
        const auto &tally=totals[i];
        const auto &rgb=colours[i];
        out<<(i?",":"")<<"{\"reason\":\""<<names[i]<<"\",\"mask_rgb\":["<<unsigned(rgb[0])<<','
           <<unsigned(rgb[1])<<','<<unsigned(rgb[2])<<"],\"pixels\":"<<tally.pixels
           <<",\"solid_angle_sr\":"<<tally.solid_angle<<",\"equatorial_degrees\":"<<360.*tally.equator/w
           <<",\"north_outer_row_pixels\":"<<tally.north<<",\"south_outer_row_pixels\":"<<tally.south<<'}';
    }
    out<<"]}\n";
    finish(out);
}

struct NativeColourDiagnosis {
    std::size_t no_shared_samples=0,all_shared_sources_clip=0;
    std::size_t aligned_with_unclipped_samples=0,unconfirmed_with_unclipped_samples=0;
};

NativeColourDiagnosis write_native_colour_diagnosis(const fs::path& output,std::size_t width,
        std::span<const std::pair<std::size_t,std::size_t>> conflicts,const RgbImage& owners,
        std::size_t cameras,const SphericalSourceSampler& sample,std::span<const NativeSeamObservation> geometry) {
    using Edge=std::pair<std::size_t,std::size_t>;
    const auto key=[](std::size_t a,std::size_t b)->Edge{return std::minmax(a,b);};
    std::map<Edge,const NativeSeamObservation*> checked;
    for(const auto& record:geometry)checked.emplace(key(record.edge.from,record.edge.to),&record);
    std::ofstream out(output);
    out<<"from,to,first_source,second_source,reason,geometry_primary,primary_reason,geometry_with_additional,"
         "shared_sources,unclipped_shared_sources,shared_clip_flags\n";
    const auto geometry_name=[](FactoryEdgeStatus status)->std::string_view {
        switch(status){
            case FactoryEdgeStatus::aligned:return "aligned";
            case FactoryEdgeStatus::displaced:return "displaced";
            case FactoryEdgeStatus::unmeasured:return "unmeasured";
            default:return "unreported";
        }
    };
    const auto clip_flags=[](const SphericalSourceSample& observation) {
        unsigned mask=0;
        for(unsigned c=0;c<3;++c) {
            const auto code=std::lround(255.*linear_to_srgb(std::clamp(observation.linear_rgb[c],0.,1.)));
            if(code<=0)mask|=1U<<c;
            if(code>=255)mask|=1U<<(c+3);
        }
        return mask;
    };
    NativeColourDiagnosis summary;
    for(const auto& [a,b]:conflicts) {
        const auto found=checked.find(key(a,b));
        if(found==checked.end())throw std::runtime_error("Colour conflict is missing its native seam observation");
        const auto& record=*found->second;
        const auto [primary,measured]=std::pair{record.edge.primary,record.edge.measured};
        std::vector<std::size_t> shared,unclipped;
        std::string masks;
        for(std::size_t i=0;i<cameras;++i) {
            const auto first=sample(i,a,width),second=sample(i,b,width);
            if(!first||!second)continue;
            shared.push_back(i);
            const auto x=clip_flags(*first),y=clip_flags(*second);
            if(!x&&!y)unclipped.push_back(i);
            if(!masks.empty())masks+='|';
            masks+=std::to_string(i)+':'+std::to_string(x)+':'+std::to_string(y);
        }
        std::string_view reason;
        if(shared.empty()){
            ++summary.no_shared_samples;reason="no_shared_ray_samples";
        }else if(unclipped.empty()){
            ++summary.all_shared_sources_clip;reason="all_shared_sources_clip";
        }else if(measured==FactoryEdgeStatus::aligned){
            ++summary.aligned_with_unclipped_samples;reason="residual_on_aligned_edge";
        }else{
            ++summary.unconfirmed_with_unclipped_samples;reason="geometry_unconfirmed_with_unclipped_samples";
        }
        out<<a<<','<<b<<','<<unsigned(owners.pixels[3*a+1]-1)<<','<<unsigned(owners.pixels[3*b+1]-1)<<','
           <<reason<<','<<geometry_name(primary)<<','<<record.primary_reason<<','<<geometry_name(measured)<<',';
        for(std::size_t j=0;j<shared.size();++j){if(j)out<<'|';out<<shared[j];}
        out<<',';
        for(std::size_t j=0;j<unclipped.size();++j){if(j)out<<'|';out<<unclipped[j];}
        out<<','<<masks<<'\n';
    }
    finish(out);
    return summary;
}


std::optional<Direction3d> camera_down_hint(std::span<const MixedOpticsCamera> cameras) {
    std::vector<cv::Vec3d> vertical;
    for(const auto &camera:cameras)if(camera.optical_to_reference) {
        const auto &rotation=*camera.optical_to_reference;
        vertical.push_back({rotation[1],rotation[4],rotation[7]});
    }
    constexpr double rad=std::numbers::pi/180.;
    const double compatible=std::cos(16.*rad);
    std::size_t support=0;
    cv::Vec3d down;
    const auto score_axis=[&](const cv::Vec3d &proposal) {
        cv::Vec3d sum;
        std::size_t inliers=0;
        for(const auto &axis:vertical)if(proposal.dot(axis)>=compatible) {
            sum+=axis;
            ++inliers;
        }
        if(inliers>support) {
            support=inliers;
            down=cv::normalize(sum);
        }
    };
    for(const auto &axis:vertical)score_axis(axis);
    for(std::size_t a=0;a<vertical.size();++a)for(std::size_t b=a+1;b<vertical.size();++b) {
        if(vertical[a].dot(vertical[b])<2.*compatible*compatible-1.)continue;
        score_axis(cv::normalize(vertical[a]+vertical[b]));
    }
    if(support<=vertical.size()/2)return std::nullopt;
    return Direction3d{down[0],down[1],down[2]};
}

std::optional<VerifiedHorizon> measured_horizon(std::span<const std::uint8_t> rgba,
        std::size_t w,std::size_t h,std::span<const MixedOpticsCamera> cameras) {
    if(const auto nominal=verify_nominal_line_horizon(rgba,w,h))return nominal;
    const auto down=camera_down_hint(cameras);
    return down ? verify_horizon(rgba,w,h,*down,true) : std::nullopt;
}

double equatorial_coverage(std::span<const std::uint8_t> owner,std::size_t w,std::size_t h) {
    constexpr auto hole=std::numeric_limits<std::uint8_t>::max();
    std::size_t longest=0,run=0;
    for(std::size_t x=0;x<2*w;++x) {
        run=owner[(h/2)*w+x%w]==hole?0:std::min(w,run+1);
        longest=std::max(longest,run);
    }
    return 360.*longest/w;
}

struct RestoreOpenCvThreads {
    int previous=cv::getNumThreads();
    ~RestoreOpenCvThreads() {cv::setNumThreads(previous);}
};

struct Scratch {
    fs::path directory;
    ~Scratch() {std::error_code error; fs::remove_all(directory,error);}
};
} // namespace

FloorInputOrder order_floor_registration_inputs(std::span<const fs::path> originals) {
    struct Source {
        fs::path path;
        std::string sha256;
        std::optional<std::string> time;
    };
    std::vector<Source> ordered;
    ordered.reserve(originals.size());
    for(const auto &file:originals)
        ordered.push_back({file,file_sha256(file),jpeg_datetime_hint(file)});
    FloorInputOrder result;
    result.uses_exif_datetime=std::ranges::all_of(ordered,[](const Source &source) {
        return source.time.has_value();
    });
    if(result.uses_exif_datetime) {
        std::ranges::stable_sort(ordered,{},[](const Source &source) {
            return std::tie(source.time,source.sha256);
        });
    } else {
        std::ranges::stable_sort(ordered,{},&Source::sha256);
    }
    for(auto &source:ordered)result.paths.push_back(std::move(source.path));
    return result;
}

MixedExportEvidence stitch_mixed_fisheye(const fs::path &output,std::span<const fs::path> originals,
        std::size_t sphere_width,bool review_geometry,
        std::vector<MixedSourceProblem> *source_problems,bool *bounded_rectangles,bool recover_disconnected_reference,
        bool stage_visibility,bool rim_context_requested,std::vector<IndependentOriginal> *original_observations,
        const fs::path& shifted_matcher,const fs::path& lama_model,bool review_colour_strips,const PairProfileRequest* pair_profile,
        bool bounded_calibration,const fs::path& loop_matcher,bool projection_retry_requested) {
#ifndef PANORAMA_HAVE_PAIR_PROFILE
    (void)loop_matcher;
#endif
#ifndef PANORAMA_HAVE_SPHERE_GAP
    (void)review_colour_strips;
#endif
#ifndef PANORAMA_HAVE_SPHERE_GAP_MODEL
    (void)lama_model;
#endif
    if(originals.size()<2 || originals.size()>maximum_spherical_sources)
        throw std::runtime_error("Mixed fisheye needs at least two JPEGs and a representable source map");
    const auto logs=output/"logs";
    if(!fs::create_directory(logs))throw std::runtime_error("Could not create mixed fisheye logs");
    std::vector<Input> inputs;
    for(const auto &file:originals)inputs.push_back({file,file_sha256(file),{}});
    std::ranges::stable_sort(inputs,{},&Input::sha256);
    const bool streamed=exceeds_resident_rgb_budget(inputs);
    std::vector<RgbImage> work;
    std::vector<SeriesFrame> frames;
    std::vector<Camera> apertures;
#ifdef PANORAMA_HAVE_SPHERE_GAP
    std::vector<std::optional<FisheyeApertureReview>> rim_reports;
    if (stage_visibility)rim_reports.resize(inputs.size());
#endif
    std::ofstream manifest(logs/"sources.csv");
    manifest<<"source,sha256,original\n";
    bool consider_rectilinear=review_geometry;
    std::size_t total_native_pixels=0,largest_native_source=0;
    for(std::size_t i=0;i<inputs.size();++i) {
        auto &input=inputs[i];
        auto image=read_rgb8(input.file,maximum_resampling_source_pixels);
        const auto size=checked_area(image.width,image.height);
        if(!streamed && size>maximum_original_series_pixels-total_native_pixels)
            throw std::runtime_error("Image dimensions changed during native input preparation");
        total_native_pixels+=size;
        largest_native_source=std::max(largest_native_source,size);
        input.shape={image.width,image.height};
        if(streamed)
            input.fingerprint=rgb8_fingerprint(image,maximum_resampling_source_pixels);
        manifest<<i<<','<<input.sha256<<',';
        csv_path(manifest,input.file);
        manifest<<'\n';
        auto prepared=prepare_working_rgb(image);
        frames.push_back({prepared.image.width,prepared.image.height});
        work.push_back(std::move(prepared.image));

        auto measured=measure_fisheye_aperture(image,true,true);
#ifdef PANORAMA_HAVE_SPHERE_GAP
        if (stage_visibility && measured.used_sensor_border_profile)rim_reports[i]=measured;
#endif
        consider_rectilinear&=!measured.aperture && measured.rectangular_corners.has_value();
        const auto inset=measured.aperture || measured.rectangular_corners
            ? std::nullopt:measure_rectangular_aperture_inset(image);
        auto regions=!measured.aperture && !measured.rectangular_corners && !inset
            ? measure_rectangular_aperture_regions(image):std::vector<FisheyeApertureRegion>{};
        const bool acquired=measured.aperture || measured.rectangular_corners || inset || !regions.empty();
        apertures.push_back({FisheyeSensor(frames.back(),1.,FisheyeProjection::equidistant),
            {image.width,image.height,std::move(measured.aperture),inset.value_or(0),std::move(regions)},acquired});
        if(!streamed)
            input.resident=std::move(image);
    }
    finish(manifest);
    if (original_observations) {
        std::vector<IndependentOriginal> acquired;
        acquired.reserve(inputs.size());
        for (std::size_t i=0;i<inputs.size();++i)
            acquired.push_back({inputs[i].file,inputs[i].sha256,apertures[i].aperture,apertures[i].aperture_measured});
        original_observations->swap(acquired);
    }
    std::size_t native_reads=0;
    const auto read_bound=[&](std::size_t slot) {
        const auto &input=inputs.at(slot);
        auto image=read_rgb8(input.file,maximum_resampling_source_pixels);
        if(image.width!=input.shape.width || image.height!=input.shape.height ||
           rgb8_fingerprint(image,maximum_resampling_source_pixels)!=input.fingerprint)
            throw std::runtime_error("Original changed during streamed rendering: "+input.file.string());
        ++native_reads;
        return image;
    };
    const auto gray=[&](std::size_t slot) {
        const auto image=read_bound(slot);
        const cv::Mat rgb(int(image.height),int(image.width),CV_8UC3,
                          const_cast<std::uint8_t *>(image.pixels.data()));
        cv::Mat converted;
        cv::cvtColor(rgb,converted,cv::COLOR_RGB2GRAY);
        return converted;
    };
    const RestoreOpenCvThreads thread_policy;
    cv::setNumThreads(3);
    std::vector<SeriesFitMatch> primary_claims;
    std::optional<MixedCalibration> measured_profile;
    cv::Mat stable_pair_sources;
#ifdef PANORAMA_HAVE_PAIR_PROFILE
    if(pair_profile){
        if(inputs.size()!=2)throw GeometryNotVerified("Profile pair recovery requires two surviving images");
        std::array<ProfileExposure,2> pair;
        for(std::size_t i=0;i<2;++i){
            if(!apertures[i].aperture_measured || !apertures[i].aperture.circle)
                throw GeometryNotVerified("Pair profile: no measured circular sensor boundary");
            pair[i]={inputs[i].file,inputs[i].sha256,inputs[i].shape,frames[i],*apertures[i].aperture.circle};
        }
        auto recovered=recover_calibrated_pair(*pair_profile,pair,logs,sphere_width);
        stable_pair_sources=std::move(recovered.stable_sources);measured_profile=std::move(recovered.geometry);primary_claims=std::move(recovered.matches);
    }else
#else
    (void)pair_profile;
#endif
    primary_claims=match_opencv_sift(work);
    if(bounded_rectangles)
        *bounded_rectangles=std::ranges::all_of(apertures,[](const Camera &camera) {
            return camera.aperture_measured && !camera.aperture.circle;
        });
    auto fit=measured_profile?std::move(*measured_profile):calibrate_mixed_fisheye(logs,frames,primary_claims,consider_rectilinear,
                                           source_problems!=nullptr,recover_disconnected_reference,stage_visibility,bounded_calibration);
    const bool projection_enabled=projection_retry_requested && stage_visibility && review_geometry &&
        !pair_profile && !consider_rectilinear && !fit.rectilinear && frames.size()>=2 &&
        std::ranges::all_of(apertures,[](const auto& c){return c.aperture_measured;});
    std::vector<SeriesFitMatch> spatial_points;
    bool direct_recovery=false;
    // Previously this exit preceded the second SIFT pass, including on
    // fully photographed views where the primary graph had only one node.
    if(projection_enabled && std::ranges::count_if(fit.cameras,[](const auto& c){
            return c.optical_to_reference.has_value();})<2) {
        const auto evidence=logs/"projection-retry";
        fs::create_directories(evidence);
        try {
            spatial_points=match_opencv_sift_spatial(work);
            auto retry=recover_equal_area(evidence,frames,fit.cameras,primary_claims,spatial_points);
            if(!retry.empty()) {
                fit=MixedCalibration{std::move(retry),false};
                direct_recovery=true;
            }
        } catch(const std::exception& e) {
            std::ofstream refusal(evidence/"failure.txt");
            refusal<<e.what()<<'\n';
            finish(refusal);
        }
    }
    const auto verified_component=logs/"calibration"/"verified-component.csv";
    const bool recovered_component=!direct_recovery && recover_disconnected_reference && fs::is_regular_file(verified_component);
    auto cameras=std::move(apertures);
    std::ofstream support(logs/"apertures.csv");
    support<<"source,located,available,circle,border,rectangular_regions\n";
    std::size_t original_located=0,available=0;
    for(std::size_t i=0;i<inputs.size();++i) {
        auto &camera=cameras[i];
        camera.rays=fit.cameras[i].sensor();
        const auto has_pose=fit.cameras[i].optical_to_reference.has_value();
        const bool acquired=has_pose && camera.aperture_measured;
        original_located+=has_pose;
        available+=acquired;
        if(source_problems && !acquired)
            source_problems->push_back({inputs[i].file,has_pose ? MixedSourceProblem::Reason::unconfirmed_aperture
                                                               : MixedSourceProblem::Reason::unconfirmed_geometry});
        support<<i<<','<<has_pose<<','<<acquired<<','<<bool(camera.aperture.circle)<<','
               <<camera.aperture.rectangular_inset<<','<<camera.aperture.regions.size()<<'\n';
    }
    finish(support);
    if(available<2)
        throw GeometryNotVerified(
            "Mixed calibration located "+std::to_string(original_located)+" of "+std::to_string(inputs.size())+
            " input views; "+std::to_string(available)+" have both a verified pose and optical aperture (need at least two)."
            " See logs/apertures.csv and logs/calibration/heldout-edges.csv");

    const auto baseline_available=available;
    const bool spatial_recovery=review_geometry && original_located<inputs.size();
    if(!spatial_recovery && shifted_matcher.empty())work.clear();
    const auto has_acquired_projection=[&](std::size_t i,const MixedOpticsCamera &model) {
        return cameras[i].aperture_measured && model.optical_to_reference.has_value();
    };
    const auto acquired_count=[&](std::span<const MixedOpticsCamera> models) {
        std::size_t count=0;
        for(std::size_t i=0;i<models.size();++i)count+=has_acquired_projection(i,models[i]);
        return count;
    };
    const auto lut=linear_table();
    const auto nominal=[&](std::size_t frame,Direction3d world,const MixedOpticsCamera &model,const FisheyeSensor &sensor)
            ->std::optional<SourceProjection> {
        if(!has_acquired_projection(frame,model))return {};
        if(!stable_pair_sources.empty()){
            // A coarse or fractional lookup may not import unsupported neighbours (including at +/-180).
            auto uv=equirectangular_coordinate(world,stable_pair_sources.cols,stable_pair_sources.rows);
            const auto snap=[](double t){const auto r=std::round(t);return std::abs(t-r)<1e-8?r:t;};
            const double x=snap(uv.x),y=snap(uv.y);
            const unsigned bit=1U<<frame;
            for(int yy=int(std::floor(y));yy<=int(std::ceil(y));++yy)for(int xx=int(std::floor(x));xx<=int(std::ceil(x));++xx){
                int row=std::clamp(yy,0,stable_pair_sources.rows-1);
                int col=(xx+stable_pair_sources.cols)%stable_pair_sources.cols;
                if((stable_pair_sources.at<std::uint8_t>(row,col)&bit)==0)return {};
            }
        }
        const auto projected=project_native(model,sensor,inputs[frame].shape,world,true);
        return projected && cameras[frame].aperture.contains_interpolation_taps(projected->native)
            ? projected : std::nullopt;
    };
    const auto baseline=[&](std::size_t frame,Direction3d world) {
        return nominal(frame,world,fit.cameras[frame],cameras[frame].rays);
    };

    std::vector<const RgbImage*> source_images;
    if(!streamed) {
        source_images.reserve(inputs.size());
        for(const auto &input:inputs)
            source_images.push_back(&input.resident);
    }
    const auto measure_seams=[&](const fs::path &image,const RgbImage &owners,
            const SeamSourceProjection &project,std::vector<NativeSeamObservation> *records,ObliqueSeamEvidence *oblique) {
        if(streamed)
            return review_mixed_streamed_seam_geometry(image,owners,inputs.size(),gray,project,records,oblique);
        if(records)
            return review_mixed_seam_geometry_with_records(image,owners,source_images,project,*records,oblique);
        return review_mixed_seam_geometry(image,owners,source_images,project);
    };

    struct Rendered {
        fs::path output,reports,direct;
        std::size_t covered,colour;
        std::optional<FactorySeamGeometry> geometry;
        std::vector<std::uint8_t> mask;
        bool transport_verified=false;
        bool verified_horizon=false;
        std::vector<std::pair<std::size_t,std::size_t>> colour_edges;
        MeasuredProjectionSources coverage_sources;
        std::vector<MixedOpticsCamera> planar_models;
        std::size_t extra_displaced=0,extra_measured=0;
    };
    const Scratch work_directory{output/".mixed-staging"};
    enum class CameraRecovery { none, anchored, isolated, rebased, centred, equal_area, levelled };
    const auto render=[&](const fs::path &root,const auto &project,std::span<const MixedOpticsCamera> models,
                          bool refined=false,const Rendered *prior=nullptr,CameraRecovery recovery=CameraRecovery::none,
                          bool loop_update=false,bool protect_cycle=false)->Rendered {
        const bool levelled=recovery==CameraRecovery::levelled;
        const bool projected=levelled || recovery==CameraRecovery::equal_area;
        const bool extended=recovery!=CameraRecovery::none && !projected;
        SphericalCompositionConfig config;
        config.width=sphere_width;
        config.protect_nearest_seams=protect_cycle;
        const auto widths=spherical_sample_widths(config);
        std::vector<panorama::detail::ProjectedSampleGrid<SphericalSourceSample>> grids;
        if(streamed) {
            for(const auto width:widths)
                grids.emplace_back(cameras.size()*width*(width/2),SphericalSourceSample{{0.,0.,0.},-1.});
            for(std::size_t f=0;f<cameras.size();++f) {
                if(!has_acquired_projection(f,models[f]))
                    continue;
                const auto original=read_bound(f);
                for(std::size_t k=0;k<widths.size();++k) {
                    const auto width=widths[k],area=width*(width/2);
                    for(std::size_t p=0;p<area;++p) {
                        const auto world=equirectangular_direction({double(p%width),double(p/width)},width,width/2);
                        if(const auto point=project(f,world))
                            grids[k].set(f*area+p,{native_rgb(original,point->native,lut),1.-point->optical_z});
                    }
                }
            }
        }
        const auto sample=[&](std::size_t f,std::size_t p,std::size_t width)
                ->std::optional<SphericalSourceSample> {
            if(!streamed) {
                const auto world=equirectangular_direction({double(p%width),double(p/width)},width,width/2);
                if(const auto point=project(f,world))
                    return SphericalSourceSample{native_rgb(inputs[f].resident,point->native,lut),1.-point->optical_z};
                return {};
            }
            const auto found=std::ranges::find(widths,width);
            if(found==widths.end())
                throw std::logic_error("The renderer requested an unavailable optical grid");
            const auto &value=grids[std::size_t(found-widths.begin())][f*width*(width/2)+p];
            return value.priority>=0.?std::optional(value):std::nullopt;
        };
        const auto composed=compose_spherical_samples(cameras.size(),sample,config);
        if(!composed.covered || !composed.seam_edges)
            throw GeometryNotVerified("Mixed geometry has no measured shared transition. See logs/calibration/heldout-edges.csv");
        auto rgb=composed.rgb;

        const auto w=rgb.width,h=rgb.height,area=w*h;
        if(prior) {

            const auto read=[&](const fs::path &path) {
                int w0=0,h0=0,count=0;
                std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> rgba(stbi_load(path.string().c_str(),&w0,&h0,&count,4),stbi_image_free);
                if(!rgba || w0!=int(w) || h0!=int(h) || count!=4)
                    throw std::runtime_error("Tone source must be the previous encoded sphere");
                return rgba;
            };
            const auto final_path=prior->output/"panorama.png";
            const auto base_rgb=read(fs::is_regular_file(prior->direct) ? prior->direct : final_path);
            const auto final_rgb=read(final_path);
            const auto base_owner=read_rgb8(prior->output/"source-map.png");
            std::size_t preserved=0,clipped=0;
            for(std::size_t p=0;p<area;++p) {
                const auto f=composed.owner[p];
                if(f>=cameras.size())continue;
                const auto q=project(f,equirectangular_direction({double(p%w),double(p/w)},w,h));
                if(!q)continue;
                const auto &original=inputs[f].shape;
                const auto &old=fit.cameras[f];
                const Point2d p0{(q->native.x+.5)*old.working.width/original.width-.5,
                                 (q->native.y+.5)*old.working.height/original.height-.5};
                const auto native=cameras[f].rays.direction(p0);
                if(!native)continue;
                const auto &m=*old.optical_to_reference;
                const Direction3d d{m[0]*native->x+m[1]*native->y+m[2]*native->z,
                                     m[3]*native->x+m[4]*native->y+m[5]*native->z,
                                     m[6]*native->x+m[7]*native->y+m[8]*native->z};
                const auto e=equirectangular_coordinate(d,w,h);
                const auto row=std::ptrdiff_t(std::floor(e.y)),col=std::ptrdiff_t(std::floor(e.x));
                if(row<0 || row+1>=std::ptrdiff_t(h))continue;
                const auto index=[&](std::ptrdiff_t xx,std::ptrdiff_t yy){
                    return std::size_t(yy)*w+std::size_t((xx+std::ptrdiff_t(w))%std::ptrdiff_t(w));
                };
                const std::array at{index(col,row),index(col+1,row),index(col,row+1),index(col+1,row+1)};
                if(std::ranges::any_of(at,[&](auto k){return base_owner.pixels[3*k+1]!=f+1;}))continue;
                const auto tx=e.x-col,ty=e.y-row;
                std::array<std::uint8_t,3> corrected{};
                bool legal=true;
                for(std::size_t c=0;c<3;++c) {
                    const auto delta=[&](std::size_t k) {
                        return lut[final_rgb.get()[4*k+c]]-lut[base_rgb.get()[4*k+c]];
                    };
                    const auto value=lut[rgb.pixels[3*p+c]]+
                        std::lerp(std::lerp(delta(at[0]),delta(at[1]),tx),std::lerp(delta(at[2]),delta(at[3]),tx),ty);
                    if(value<0. || value>1.) {
                        legal=false;
                        break;
                    }
                    corrected[c]=std::uint8_t(std::lround(255.*linear_to_srgb(value)));
                }
                if(legal) {
                    preserved+=!std::equal(corrected.begin(),corrected.end(),rgb.pixels.begin()+3*p);
                    std::copy(corrected.begin(),corrected.end(),rgb.pixels.begin()+3*p);
                } else ++clipped;
            }
            fs::create_directories(root);
            std::ofstream measure(root/"borrowed-tone.csv");
            measure<<"changed,clipped_refused\n"<<preserved<<','<<clipped<<'\n';
            finish(measure);
        }

        RgbImage coverage{w,h,std::vector<std::uint8_t>(3*area)},owner=coverage;
        std::size_t north=0,south=0;
        for(std::size_t p=0;p<area;++p)if(composed.owner[p]<cameras.size()) {
            owner.pixels[3*p+1]=composed.owner[p]+1;
            std::fill_n(coverage.pixels.data()+3*p,3,255);
            north+=p<w;
            south+=p>=area-w;
        }

        const auto staged=root/"result";
        const auto reports=root/"reports";
        fs::create_directories(staged);
        fs::create_directory(reports);
        const auto direct=root/"direct.png";
        const auto physical=prior ? root/"physical-direct.png" : fs::path{};
        if(prior)write_coverage_png(physical,composed.rgb,coverage);
        write_coverage_png(direct,rgb,coverage);
        std::optional<FactorySeamGeometry> geometry;
        std::optional<ObliqueSeamEvidence> oblique;
        std::vector<NativeSeamObservation> seam_records;
        if(review_geometry) {
            const SeamSourceProjection seam_projection=
                [&](std::size_t frame,capture_calibration::Ray ray)->std::optional<cv::Point2d> {
                    const auto point=project(frame,{ray[0],ray[1],ray[2]});
                    if(!point)return {};
                    return cv::Point2d{point->native.x,point->native.y};
                };
            if(!spatial_recovery || projected)oblique.emplace();
            geometry=measure_seams(direct,owner,seam_projection,&seam_records,oblique?&*oblique:nullptr);
        }
        const auto evaluate_horizon=[&](std::span<const std::uint8_t> bytes,const fs::path &line_path) {
            auto horizon=measured_horizon(bytes,w,h,models);
            std::optional<SourceLineHorizon> source_horizon;
            if (!horizon && review_geometry && fit.rectilinear && !extended) try {
                std::vector<std::optional<DuplicateAuditCamera>> source_cameras(models.size());
                std::vector<fs::path> paths;
                paths.reserve(inputs.size());
                for (std::size_t i=0;i<models.size();++i) {
                    const auto &input=inputs[i];
                    const auto &model=models[i];
                    paths.push_back(input.file);
                    if (!has_acquired_projection(i,model))
                        continue;
                    const auto &m=*model.optical_to_reference;
                    const Homography inverse{m[0],m[3],m[6],m[1],m[4],m[7],m[2],m[5],m[8]};
                    source_cameras[i]=DuplicateAuditCamera{model.sensor(),inverse,model.working,input.shape.width,
                                                           input.shape.height,streamed?input.fingerprint:rgb8_fingerprint(input.resident,maximum_resampling_source_pixels),{}};
                }
                source_horizon=review_mixed_source_line_horizon(bytes,w,h,source_cameras,paths,line_path);
                horizon=source_horizon->horizon;
            } catch (const std::exception &error) {
                std::ofstream unavailable(line_path.parent_path()/"mixed-source-horizon-error.txt");
                unavailable<<error.what()<<'\n';
            }
            return std::pair{horizon,source_horizon};
        };
        std::optional<std::optional<VerifiedHorizon>> unmodified_horizon;
        MixedRasterCheck check_orientation;
        if(prior && fit.rectilinear) {
            const auto probe_orientation=[&](const fs::path &file) {
                int columns=0,rows=0,count=0;
                const std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> pixels(
                    stbi_load(file.string().c_str(),&columns,&rows,&count,4),stbi_image_free);
                if(!pixels || columns!=int(w) || rows!=int(h) || count!=4)
                    throw std::runtime_error("Horizon guard needs the encoded transport candidate");
                return evaluate_horizon({pixels.get(),4*area},root/"blend"/"transport-horizon-lines.csv").first;
            };
            check_orientation=[&,probe_orientation](const fs::path &before,const fs::path &candidate) {
                if(!unmodified_horizon)unmodified_horizon.emplace(probe_orientation(before));
                if(!*unmodified_horizon)return true;
                const auto actual=probe_orientation(candidate);
                return actual && actual->pitch==(*unmodified_horizon)->pitch && actual->roll==(*unmodified_horizon)->roll;
            };
        }
        const auto blend_dir=root/"blend";
        const auto blend=select_mixed_colour(direct,blend_dir,owner,composed,sample,fit.rectilinear || levelled || protect_cycle,
                                            geometry ? &*geometry : nullptr,physical,review_geometry,check_orientation,levelled || protect_cycle,protect_cycle);
        for(const auto *name:{"full-multiband.json","mixed-blend.json","mixed-tone-review.json","aligned-tone-review.json","transport-audit.json","transport-followup.json"})
            if(fs::is_regular_file(blend_dir/name))fs::copy_file(blend_dir/name,reports/name);
        if(blend.tone_reviewed)
            fs::rename(blend_dir/"mixed-colour-residuals.csv",staged/"mixed-colour-residuals.csv");
        if(blend.tone_pixels)
            fs::rename(blend.tone_mask,staged/"mixed-tone-mask.png");
        const auto preview=staged/"panorama.png";
        fs::rename(blend.selected,preview);
        int rw=0,rh=0,channels=0;
        std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> rgba(
            stbi_load(preview.string().c_str(),&rw,&rh,&channels,4),stbi_image_free);
        if(!rgba || rw!=int(w) || rh!=int(h) || channels!=4)
            throw std::runtime_error("Invalid selected mixed fisheye PNG");
        std::optional<NativeColourDiagnosis> colour_sources;
        if(review_geometry) {
            if(blend.colour_conflict_edges.size()!=blend.after)
                throw std::runtime_error("Selected mixed PNG has inconsistent colour conflict evidence");
            if(blend.after) {
                std::ofstream conflicts(staged/"colour-conflicts.csv");
                conflicts<<"from,to,first_source,second_source,wrap\n";
                for(const auto &[from,to]:blend.colour_conflict_edges) {
                    if(from>=area || to>=area)
                        throw std::runtime_error("Colour conflict is outside the selected mixed PNG");
                    const auto first=owner.pixels[3*from+1],second=owner.pixels[3*to+1];
                    if(!first || !second || first==second)
                        throw std::runtime_error("Colour conflict does not cross two acquired sources");
                    const bool wrap=from%w==0 && to==from+w-1;
                    conflicts<<from<<','<<to<<','<<unsigned(first-1)<<','<<unsigned(second-1)<<','<<wrap<<'\n';
                }
                finish(conflicts);
                colour_sources=write_native_colour_diagnosis(staged/"colour-source-diagnosis.csv",
                    w,blend.colour_conflict_edges,owner,cameras.size(),sample,seam_records);
            }
            for(std::size_t p=0;p<area;++p)
                if(rgba.get()[4*p+3]!=(owner.pixels[3*p+1] ? 255 : 0))
                    throw std::runtime_error("Selected mixed PNG changed the coverage of the geometric review");
            for(const auto *name:{"seam-geometry.csv","seam-geometry.png"})
                fs::rename(direct.parent_path()/name,staged/name);
            if (oblique)
                for (const auto *name:{"seam-geometry-additional.csv","seam-geometry-additional.png"})
                    fs::rename(direct.parent_path()/name,staged/name);
        }
        const auto [horizon,source_horizon]=evaluate_horizon({rgba.get(),4*area},reports/"mixed-source-lines.csv");
        write_rgb_png(staged/"export-coverage.png",coverage);
        write_rgb_png(staged/"source-map.png",owner);
        // A complete raster also needs a bound, empty visibility ledger for the gap stage.
        const bool write_visibility=stage_visibility || (review_geometry && composed.covered<area);
        if(write_visibility)
            write_mixed_gap_diagnosis(staged,{rgba.get(),4*area},composed,inputs,cameras,models,project,!stable_pair_sources.empty());
        if(horizon) {
            auto nadir=coverage;
            std::ranges::fill(nadir.pixels,0);
            const auto down=horizon_down(*horizon);
            constexpr auto half_field=39.*std::numbers::pi/180.;
            const auto cosine=std::cos(half_field);
            for(std::size_t p=0;p<area;++p) {
                if(composed.coverage[p].count()>1)continue;
                const auto ray=equirectangular_direction({double(p%w),double(p/w)},w,h);
                if(ray.x*down.x+ray.y*down.y+ray.z*down.z>=cosine)
                    std::fill_n(nadir.pixels.data()+3*p,3,255);
            }
            write_rgb_png(staged/"nadir-review.png",nadir);
        }
        write_spherical_view_manifest(staged,"panorama");
        if(recovered_component)
            fs::copy_file(verified_component,staged/"verified-camera-component.csv");
        std::ofstream report(staged/"export-report.json");
        report<<std::setprecision(17)<<"{\"image\":\"panorama.png\",\"status\":\"review_required\","
              "\"model\":\""<<(fit.rectilinear&&!extended?"rectilinear_rotation_calibration":"mixed_fisheye_calibration")<<"\",\"centre_model\":\""
              <<(projected?"shared":extended?"per_source":(fit.individual_centres || loop_update)?"individual":"shared")<<"\",\"width\":"<<w<<",\"height\":"<<h
              <<",\"opaque_pixels\":"<<composed.covered<<",\"transparent_pixels\":"<<area-composed.covered
              <<",\"source_count\":"<<inputs.size()<<",\"located_cameras\":"
              <<std::ranges::count_if(models,[](const auto &model){return model.optical_to_reference.has_value();})
              <<",\"supported_apertures\":"<<acquired_count(models)<<",\"colour_conflicts\":"<<blend.after
              <<",\"direct_colour_conflicts\":"<<blend.before<<",\"measured_detail_edges\":"<<blend.measured_details
              <<",\"coverage_mask\":\"export-coverage.png\",\"source_map\":\"source-map.png\","
              "\"source_manifest\":\"../logs/sources.csv\",\"pair_evidence\":\"../logs/"
              <<(projected?"projection-retry/fit":recovery==CameraRecovery::centred?"spatial-recovery/centre-retry":
                 recovery==CameraRecovery::rebased?"spatial-recovery/rebase":recovery==CameraRecovery::isolated?"spatial-recovery/isolated":
                 extended?"spatial-recovery":refined?"rectilinear-refinement":fit.rectilinear?"pinhole":"calibration")<<"/heldout-edges.csv\","
              "\"floor_mode\":\"source_projection_only\",\"clean_floor_verified\":false,"
              "\"measured_coverage\":{\"equatorial_run_degrees\":"<<equatorial_coverage(composed.owner,w,h)
              <<",\"north_row_opaque\":"<<north<<",\"south_row_opaque\":"<<south<<'}';
        if (rim_context_requested && composed.covered<area) {
            constexpr auto name="component-rim-context.png";
            const auto count=write_rim_context_mask(staged/name,composed,cameras,project);
            report<<",\"component_inference_context\":{\"excluded_mask\":\""<<name<<"\",\"excluded_pixels\":"<<count
                  <<",\"mask_sha256\":\""<<file_sha256(staged/name)<<"\",\"source_sha256\":\""
                  <<file_sha256(preview)<<"\",\"scope\":\"predictor_input_only\"}";
        }
        if(pair_profile){
            report<<",\"pair_profile_evidence\":\"../logs/profile-pair/report.json\","
                     "\"pair_profile_scope\":\"relative_rotation_under_external_lens_calibration\","
                     "\"pair_profile_receipt_sha256\":\""<<file_sha256(logs/"profile-pair/report.json")<<"\"";
        }
        if(write_visibility)
            report<<",\"coverage_diagnosis\":\"coverage-diagnosis.json\"";
        if(recovered_component)
            report<<",\"initial_verified_camera_component\":\"verified-camera-component.csv\"";
        const auto append_view_hint=[&] {
            if(horizon)return;
            if(const auto down=camera_down_hint(models)) {
                constexpr auto degrees=180./std::numbers::pi;
                report<<",\"view_hint\":{\"status\":\"camera_consensus_only\",\"pitch\":"
                      <<std::atan2(-down->z,down->y)*degrees<<",\"roll\":"
                      <<std::asin(std::clamp(down->x,-1.,1.))*degrees<<'}';
            }
        };
        if(projected) {
            const auto retry=logs/"projection-retry";
            const auto poses=levelled?"levelled-cameras.csv":"render-cameras.csv";
            const auto selection=levelled?"levelled-selection.csv":"selection.csv";
            report<<",\"spatial_camera_recovery\":{\"decision\":\"../logs/projection-retry/"<<selection
                  <<"\",\"method\":\"equal_area_sift\",\"status\":\"selected\","
                    "\"cameras\":\"../logs/projection-retry/"<<poses<<"\",\"sha256\":\""
                  <<file_sha256(retry/poses)<<"\",\"checks\":\"../logs/projection-retry/old-controls.csv\","
                    "\"split\":\"../logs/projection-retry/training-split.csv\","
                    "\"sampling_basis\":\""<<(levelled?"camera_consensus":"fit")<<"\"";
            append_view_hint();
            report<<'}';
        }
        if(extended) {
            const bool centred=recovery==CameraRecovery::centred;
            const auto stage=centred?"centre-retry":"rebase";
            report<<",\"spatial_camera_recovery\":{\"decision\":\"../logs/spatial-recovery/"
                  <<(centred?"centre-retry/":"")<<"export-decision.csv\",\"status\":\"selected\"";
            if(recovery==CameraRecovery::isolated)
                report<<",\"retained_inputs\":\"../logs/spatial-recovery/isolated/sources.csv\"";
            if(recovery==CameraRecovery::rebased || centred) {
                report<<",\"source_coverage_check\":\"../logs/spatial-recovery/"<<stage<<"/coverage.csv\"";
                const auto refit=logs/"spatial-recovery"/stage/"domain-restart/render-cameras.csv";
                if (bounded_calibration && fs::is_regular_file(refit)) {
                    report<<",\"method\":\""<<(centred?"shared_centre_refit":"inner_split_optical_restart")
                          <<"\",\"cameras\":\"../logs/spatial-recovery/"<<stage<<"/domain-restart/render-cameras.csv\","
                            "\"sha256\":\""<<file_sha256(refit)<<"\"";
                    append_view_hint();
                }
            }
            report<<'}';
        }
        if(refined)
            report<<",\"geometric_refinement\":{\"status\":\"verified\",\"evidence\":\"../logs/rectilinear-refinement/export-decision.csv\","
                      "\"aperture_boundary\":\"prior_acquired_samples_retained\"}";

        if(prior) {
            if(blend.transport_verified)fs::copy_file(physical,reports/"transport-physical.png");
            report<<",\"transported_colour\":{\"method\":\"same_original_sensor_coordinate\","
                      "\"evidence\":\"../logs/transport-audit.json\","
                      "\"original_colour_projection\":\"../logs/transport-physical.png\"}";
        }
        if (bounded_calibration && fs::is_regular_file(logs/"bounded-calibration/decision.json")) {
            report<<",\"radial_retry\":{\"decision\":\"../logs/bounded-calibration/decision.json\",\"sha256\":\""
                  <<file_sha256(logs/"bounded-calibration/decision.json")<<"\"}";
        }
        if(consider_rectilinear)
            report<<",\"projection_evidence\":\"../logs/projection-selection.json\"";
        if(colour_sources)
            report<<",\"colour_review\":{\"image\":\"panorama.png\",\"edges\":\"colour-conflicts.csv\","
                    "\"original_samples\":\"colour-source-diagnosis.csv\",\"counts\":{"
                    "\"no_shared_ray_samples\":"<<colour_sources->no_shared_samples
                  <<",\"all_shared_sources_clip\":"<<colour_sources->all_shared_sources_clip
                  <<",\"residual_on_aligned_edge\":"<<colour_sources->aligned_with_unclipped_samples
                  <<",\"geometry_unconfirmed_with_unclipped_samples\":"<<colour_sources->unconfirmed_with_unclipped_samples
                  <<"},\"clip_flags\":\"source:first:second, RGB dark bits 0-2 and RGB white bits 3-5\"}";
        if(blend.tone_reviewed) {
            report<<",\"tone_review\":{\"audit\":\"../logs/mixed-tone-review.json\","
                      "\"colour_residuals\":\"mixed-colour-residuals.csv\",\"edited_pixels\":"<<blend.tone_pixels;
            if(blend.tone_pixels)report<<",\"mask\":\"mixed-tone-mask.png\"";
            if(blend.aligned_tone_reviewed)report<<",\"aligned_audit\":\"../logs/aligned-tone-review.json\"";
            if(fs::is_regular_file(blend_dir/"transport-followup.json"))
                report<<",\"transport_followup_audit\":\"../logs/transport-followup.json\"";
            report<<'}';
        }
        if(horizon)
            report<<",\"horizon\":{\"pitch\":"<<horizon->pitch<<",\"roll\":"<<horizon->roll
                  <<",\"status\":\"measured\"},\"floor_review\":{\"mask\":\"nadir-review.png\","
                    "\"meaning\":\"at_most_one_acquired_source_near_nadir\",\"retouched\":false}";
        else report<<",\"horizon\":{\"status\":\"unverified\"}";
        if(source_horizon && horizon)
            report<<",\"source_line_horizon\":{\"evidence\":\"../logs/mixed-source-lines.csv\","
                   "\"fold_axis_difference_degrees\":"<<*source_horizon->fold_axis_difference_degrees
                  <<",\"improved_png_headings\":"<<horizon->improved_directions
                  <<",\"png_lines_before\":"<<horizon->supported_before
                  <<",\"png_lines_after\":"<<horizon->supported_after<<'}';
        if(geometry) {
            const bool verified=geometry->aligned && !geometry->displaced && !geometry->unmeasured;
            report<<",\"geometry_review\":{\"status\":\""<<(verified?"verified":"review_required")
                  <<"\",\"image\":\"panorama.png\",\"method\":\"bidirectional_native_patch_correlation\""
                    ",\"edges\":\"seam-geometry.csv\",\"mask\":\"seam-geometry.png\""
                  <<",\"aligned\":"<<geometry->aligned<<",\"displaced\":"<<geometry->displaced
                  <<",\"unmeasured\":"<<geometry->unmeasured<<",\"wrap_edges\":"<<geometry->wrap_edges
                  <<",\"comparison_sphere_width\":2048,\"maximum_aligned_displacement_px\":2";
            if (oblique) {
                const auto measured=oblique->aligned+oblique->displaced;
                if (measured>geometry->unmeasured)
                    throw std::runtime_error("Unexpected oblique evidence outside unmeasured boundaries");
                report<<",\"oblique\":{\"aligned\":"<<oblique->aligned<<",\"displaced\":"<<oblique->displaced
                      <<",\"still_unmeasured\":"<<geometry->unmeasured-measured
                      <<",\"edges\":\"seam-geometry-additional.csv\",\"mask\":\"seam-geometry-additional.png\"}";
            }
            report<<'}';
        }
        report<<"}\n";
        finish(report);
        std::vector<std::uint8_t> mask(area);
        for(std::size_t p=0;p<area;++p)
            mask[p]=rgba.get()[4*p+3];
        MeasuredProjectionSources coverage_sources;
        // The spatially blended rectilinear correction is not described by a single camera model.
        if (stage_visibility && !refined) {
            coverage_sources.resize(inputs.size());
            for (std::size_t i=0;i<inputs.size();++i) {
                const auto& model=models[i];
                if (!has_acquired_projection(i,model)) continue;
                const auto& m=*model.optical_to_reference;
                const Homography inverse{m[0],m[3],m[6],m[1],m[4],m[7],m[2],m[5],m[8]};
                const auto& photo=inputs[i];
                coverage_sources[i]=MeasuredProjectionSource{photo.file,
                    {model.sensor(),inverse,model.working,photo.shape.width,photo.shape.height,
                     photo.fingerprint,cameras[i].aperture.circle}};
            }
        }
        // Retain the actual selected camera model, not an earlier rejected
        // alternative. A local blend which has no one camera model is excluded.
        std::vector<MixedOpticsCamera> planar_models;
        if (stage_visibility && !refined && composed.covered<area)
            planar_models.assign(models.begin(),models.end());
        return {staged,reports,direct,composed.covered,blend.after,std::move(geometry),std::move(mask),
                blend.transport_verified,horizon.has_value(),blend.colour_conflict_edges,std::move(coverage_sources),
                std::move(planar_models),oblique?oblique->displaced:0,
                oblique?oblique->aligned+oblique->displaced:0};
    };
    auto selected=render(work_directory.directory/"baseline",baseline,fit.cameras,false,nullptr,
                         direct_recovery?CameraRecovery::equal_area:CameraRecovery::none);
    if(direct_recovery) {
        std::ofstream record(logs/"projection-retry/selection.csv");
        record<<"status,previous_render,new_sources,pixels,displaced,conflicts\n"
              <<"selected,unavailable,"<<available<<','<<selected.covered<<','
              <<selected.geometry->displaced+selected.extra_displaced<<','<<selected.colour<<'\n';
        finish(record);
    }
#ifdef PANORAMA_HAVE_PAIR_PROFILE
    if(!direct_recovery) {
#include "fisheye_gap/loop_render.inc"
    }
#endif
    bool adopted=false;
    if (review_geometry && selected.geometry && selected.covered<selected.mask.size() &&
        !fit.rectilinear_candidate.empty()) try {
        const auto diagnostics=logs/"rectilinear-refinement";
        std::ofstream decision(diagnostics/"export-decision.csv");
        decision<<"status,opaque_prior,opaque_candidate,lost_coverage,aligned_prior,aligned_candidate,retained_prior_edges,"
                  "displaced_prior,displaced_candidate,unmeasured_prior,unmeasured_candidate,colour_prior,colour_candidate\n";
        std::vector<FisheyeSensor> updated;
        for(const auto &camera:fit.rectilinear_candidate)
            updated.push_back(camera.sensor());
        std::vector<std::vector<Direction3d>> locked(cameras.size());
        const auto radius=mixed_seam_chart_radius(),inner=std::cos(radius),outer=std::cos(2.*radius);
        const auto candidate=[&](std::size_t frame,Direction3d world)->std::optional<SourceProjection> {
            const auto original=baseline(frame,world);
            const auto proposal=nominal(frame,world,fit.rectilinear_candidate[frame],updated[frame]);
            if (!proposal || !original)return proposal ? proposal : original;
            const auto &raw=inputs[frame].shape;
            const auto margin=[&](Point2d p){return std::min({p.x,p.y,raw.width-1.-p.x,raw.height-1.-p.y});};
            const auto next=margin(proposal->native);
            const auto dx=proposal->native.x-original->native.x,dy=proposal->native.y-original->native.y;
            const auto shift=std::hypot(dx,dy);
            double amount=next>=margin(original->native) ? 1. : std::clamp(next/(2.*shift),0.,1.);
            const auto length=std::hypot(world.x,world.y,world.z);
            for (const auto &r:locked[frame]) {
                const auto q=(r.x*world.x+r.y*world.y+r.z*world.z)/length;
                if (q>=inner)return original;
                amount=std::min(amount,std::clamp((inner-q)/(inner-outer),0.,1.));
            }
            const auto weight=amount*amount*(3.-2.*amount);
            return SourceProjection{{std::lerp(original->native.x,proposal->native.x,weight),
                                     std::lerp(original->native.y,proposal->native.y,weight)},
                                     std::lerp(original->optical_z,proposal->optical_z,weight)};
        };
        const auto replay=[&](const fs::path &dir) {
            fs::create_directory(dir);
            const auto same=dir/"prior.png";
            fs::create_hard_link(selected.output/"panorama.png",same);
            const auto owners=read_rgb8(selected.output/"source-map.png");
            return measure_seams(same,owners,[&](std::size_t f,capture_calibration::Ray ray)
                    ->std::optional<cv::Point2d> {
                const auto point=candidate(f,{ray[0],ray[1],ray[2]});
                return point ? std::optional(cv::Point2d{point->native.x,point->native.y}) : std::nullopt;
            },nullptr,nullptr);
        };
        const auto &prior=*selected.geometry;
        const auto available=[&](std::size_t from,std::size_t to,const FactorySeamGeometry &evidence) {
            const auto found=std::ranges::lower_bound(evidence.edges,std::pair{from,to},{},[](const FactorySeamEdge &edge) {
                return std::pair{edge.from,edge.to};
            });
            return found!=evidence.edges.end() && found->from==from && found->to==to;
        };
        const auto owners=read_rgb8(selected.output/"source-map.png");
        for (const auto &edge:prior.edges) {
            const auto at=[&](std::size_t p) {
                return equirectangular_direction({double(p%owners.width),double(p/owners.width)},owners.width,owners.height);
            };
            const auto a=at(edge.from),b=at(edge.to);
            const auto length=std::hypot(a.x+b.x,a.y+b.y,a.z+b.z);
            const Direction3d centre{(a.x+b.x)/length,(a.y+b.y)/length,(a.z+b.z)/length};
            for (const auto p:{edge.from,edge.to})
                locked[owners.pixels[3*p+1]-1].push_back(centre);
        }
        const auto checked=replay(work_directory.directory/"protected-prior-edges");
        const auto retained=std::ranges::count_if(prior.edges,[&](const FactorySeamEdge &e) {
            return available(e.from,e.to,checked);
        });
        std::size_t lost=0;
        auto alternate=render(work_directory.directory/"candidate",candidate,fit.rectilinear_candidate,true);
        for(std::size_t i=0;i<selected.mask.size();++i)
            lost+=selected.mask[i] && !alternate.mask[i];
        const bool protects=std::size_t(retained)==prior.edges.size() && checked.displaced<=prior.displaced;

        const auto acceptable_geometry=[&](const Rendered &result) {
            return protects && !lost && result.covered>selected.covered && result.geometry &&
                result.geometry->displaced<=prior.displaced && result.geometry->unmeasured<=prior.unmeasured;
        };
        if(acceptable_geometry(alternate) && alternate.colour>selected.colour && fs::is_regular_file(selected.direct)) {
            auto transferred=render(work_directory.directory/"transported",candidate,fit.rectilinear_candidate,true,&selected);
            const auto trace=transferred.reports/"transport-audit.json";
            if(fs::is_regular_file(trace))fs::copy_file(trace,diagnostics/"transport-audit.json");
            fs::copy_file(work_directory.directory/"transported/borrowed-tone.csv",diagnostics/"transport-samples.csv");
            if(transferred.transport_verified && transferred.mask==alternate.mask &&
               acceptable_geometry(transferred) && transferred.colour<=selected.colour) {
                alternate=std::move(transferred);
            }
        }
        const auto &now=*alternate.geometry;
        adopted=acceptable_geometry(alternate) && alternate.colour<=selected.colour;
        decision<<(adopted?"accepted":"retained_baseline")<<','<<selected.covered<<','<<alternate.covered<<','<<lost
                <<','<<prior.aligned<<','<<now.aligned<<','<<retained<<','<<prior.displaced<<','<<now.displaced
                <<','<<prior.unmeasured<<','<<now.unmeasured<<','<<selected.colour<<','<<alternate.colour<<'\n';
        finish(decision);
        if(adopted) {
            const auto before=diagnostics/"before";
            fs::rename(selected.output,before);
            selected=std::move(alternate);
        }
    }
    catch (const std::exception &error) {
        std::ofstream refused(logs/"rectilinear-refinement/failure.txt");
        refused<<error.what()<<'\n';
        finish(refused);
    }
    if(spatial_recovery && selected.covered<selected.mask.size() && !adopted) {
        const auto evidence=logs/"spatial-recovery";
        fs::create_directory(evidence);
        try {
            spatial_points=match_opencv_sift_spatial(work);
            const auto& claims=spatial_points;
            if(shifted_matcher.empty())work.clear();
            std::vector<MixedOpticsCamera> extended;
            try {
                const auto alternative=calibrate_mixed_fisheye(evidence/"proposed",frames,claims,consider_rectilinear);
                extended=extend_mixed_calibration(evidence,fit.cameras,alternative.cameras,claims);
            } catch(const std::exception &error) {
                std::ofstream failure(evidence/"initial-fitting-error.txt");
                failure<<error.what()<<'\n';
                finish(failure);
            }
            auto recovery=CameraRecovery::anchored;
            if(extended.empty()) {
                auto subset=spatial_subset(frames,claims,fit.cameras);
                if(!subset.frames.empty()) {
                    const auto isolated_evidence=evidence/"isolated";
                    fs::create_directory(isolated_evidence);
                    std::ofstream ledger(isolated_evidence/"sources.csv");
                    ledger<<"fit_source,original_source\n";
                    for(std::size_t i=0;i<subset.original_ids.size();++i)
                        ledger<<i<<','<<subset.original_ids[i]<<'\n';
                    finish(ledger);
                    const auto alternative=calibrate_mixed_fisheye(isolated_evidence/"proposed",
                        subset.frames,subset.observations,consider_rectilinear);
                    auto expanded=fit.cameras;
                    for(std::size_t i=0;i<subset.original_ids.size();++i)
                        expanded[subset.original_ids[i]]=alternative.cameras[i];
                    for(auto &match:subset.observations) {
                        match.source=subset.original_ids[match.source];
                        match.target=subset.original_ids[match.target];
                    }
                    extended=extend_mixed_calibration(isolated_evidence,fit.cameras,expanded,subset.observations);
                    if(!extended.empty())recovery=CameraRecovery::isolated;
                }
            }

            if(extended.empty() && !selected.verified_horizon && selected.geometry->aligned==0) {
                extended=rebase_mixed_calibration(evidence/"rebase",frames,fit.cameras,primary_claims,claims,consider_rectilinear,bounded_calibration);
                if(!extended.empty())recovery=CameraRecovery::rebased;
            }
            const bool rebased=recovery==CameraRecovery::rebased;
            // Preserve a previously accepted render. Only retry a connected
            // shared model rejected by the raster colour test alone.
            const auto assess=[&](CameraRecovery attempt) {
                const bool centred=attempt==CameraRecovery::centred;
                const auto audit=centred?evidence/"centre-retry":evidence/"rebase";
                std::ofstream decision((centred?audit:evidence)/"export-decision.csv");
                decision<<"status,prior_coverage,candidate_coverage,missing_prior_coverage,prior_proven_edges,"
                           "retained_proven_edges,prior_displaced,candidate_displaced,prior_colour,candidate_colour,"
                           "new_colour_on_prior_area,candidate_cameras\n";
                if(extended.empty()) {
                    decision<<"unconfirmed_new_camera_links,"<<selected.covered<<",,,,,,,,,,\n";
                    finish(decision);
                    return false;
                }
                std::vector<FisheyeSensor> sensors;
                for(const auto &model:extended)sensors.push_back(model.sensor());
                const auto project=[&](std::size_t i,Direction3d ray) {
                    return nominal(i,ray,extended[i],sensors[i]);
                };
                auto proposal=render(work_directory.directory/(centred?"centred":"spatial"),project,extended,false,nullptr,attempt);
                const auto &old_geometry=*selected.geometry;
                const auto &new_geometry=*proposal.geometry;
                const auto old_owners=read_rgb8(selected.output/"source-map.png");
                const auto new_owners=read_rgb8(proposal.output/"source-map.png");
                std::size_t lost=0,retained=0,new_conflicts=0;
                if(rebased) {
                    const auto w=old_owners.width,h=old_owners.height;
                    const auto covered_at=[&](std::ptrdiff_t x,std::ptrdiff_t y) {
                        const auto row=std::clamp(y,std::ptrdiff_t(0),std::ptrdiff_t(h)-1);
                        const auto col=(x+std::ptrdiff_t(w))%std::ptrdiff_t(w);
                        return proposal.mask[std::size_t(row)*w+std::size_t(col)]!=0;
                    };
                    std::size_t mapped=0,covered_cells=0,fractional=0,nearest_uncovered=0,known_empty=0;
                    for(std::size_t i=0;i<selected.mask.size();++i) {
                        if(!selected.mask[i])continue;
                        const auto owner=old_owners.pixels[3*i+1];
                        if(!owner){++lost;continue;}
                        const auto f=std::size_t(owner-1);
                        const auto old_world=equirectangular_direction({double(i%w),double(i/w)},w,h);
                        const auto point=baseline(f,old_world);
                        const auto &camera=extended[f];
                        if(!point||!camera.optical_to_reference){++lost;continue;}
                        const auto &image=inputs[f].shape;
                        const Point2d working{(point->native.x+.5)*camera.working.width/image.width-.5,
                                              (point->native.y+.5)*camera.working.height/image.height-.5};
                        const auto ray=sensors[f].direction(working);
                        if(!ray){++lost;continue;}
                        const auto &m=*camera.optical_to_reference;
                        const Direction3d world{m[0]*ray->x+m[1]*ray->y+m[2]*ray->z,
                                                 m[3]*ray->x+m[4]*ray->y+m[5]*ray->z,
                                                 m[6]*ray->x+m[7]*ray->y+m[8]*ray->z};
                        if(!project(f,world)){++lost;continue;}
                        ++mapped;
                        const auto p=equirectangular_coordinate(world,w,h);
                        const auto x=std::ptrdiff_t(std::floor(p.x)),y=std::ptrdiff_t(std::floor(p.y));
                        const std::array cells{covered_at(x,y),covered_at(x+1,y),covered_at(x,y+1),covered_at(x+1,y+1)};
                        if(!std::ranges::any_of(cells,[](bool v){return v;})){++lost;continue;}
                        ++covered_cells;
                        fractional+=!std::ranges::all_of(cells,[](bool v){return v;});
                        const auto nx=std::lround(p.x),ny=std::lround(p.y);
                        if(covered_at(nx,ny))continue;
                        ++nearest_uncovered;
                        // A supported continuous ray can round outside the
                        // acquired aperture. A transparent supported centre
                        // is an actual loss from the recorded PNG.
                        const auto centre=equirectangular_direction({
                            double((nx+std::ptrdiff_t(w))%std::ptrdiff_t(w)),
                            double(std::clamp(std::ptrdiff_t(ny),std::ptrdiff_t(0),std::ptrdiff_t(h)-1))},w,h);
                        for(std::size_t probe=0;probe<extended.size();++probe)
                            if(project(probe,centre)){++known_empty;++lost;break;}
                    }
                    std::ofstream ledger(audit/"coverage.csv");
                    ledger<<"prior_opaque,reprojected_through_same_source,has_covered_cells,fractional_cells,"
                            "nearest_centre_uncovered,acquired_centres_left_empty,unverified_or_lost\n"
                          <<selected.covered<<','<<mapped<<','<<covered_cells<<','<<fractional
                          <<','<<nearest_uncovered<<','<<known_empty<<','<<lost<<'\n';
                    finish(ledger);
                } else {

                    for(std::size_t i=0;i<selected.mask.size();++i)
                        lost+=selected.mask[i] && !proposal.mask[i];
                    for(const auto &edge:old_geometry.edges) {
                        const auto points=std::pair{edge.from,edge.to};
                        const auto found=std::ranges::lower_bound(new_geometry.edges,points,{},[](const FactorySeamEdge &v) {
                            return std::pair{v.from,v.to};
                        });
                        retained+=found!=new_geometry.edges.end() && found->from==edge.from && found->to==edge.to &&
                            old_owners.pixels[3*edge.from+1]==new_owners.pixels[3*edge.from+1] &&
                            old_owners.pixels[3*edge.to+1]==new_owners.pixels[3*edge.to+1];
                    }
                    for(const auto &edge:proposal.colour_edges)
                        if((selected.mask.at(edge.first) || selected.mask.at(edge.second)) &&
                           !std::ranges::binary_search(selected.colour_edges,edge))
                            ++new_conflicts;
                }
                const auto count=acquired_count(extended);
                const bool audited=(!proposal.colour || !proposal.colour_edges.empty()) &&
                                   (!selected.colour || !selected.colour_edges.empty());
                const bool colours_preserved=rebased ? proposal.colour<=selected.colour : !new_conflicts;
                const bool geometry_ok=audited && count>available && !lost && proposal.covered>selected.covered &&
                    retained==old_geometry.edges.size() && new_geometry.displaced<=old_geometry.displaced &&
                    (!rebased || new_geometry.aligned>0);
                const bool accepted=geometry_ok && colours_preserved;
                decision<<(accepted?"selected":"retained_baseline")<<','<<selected.covered<<','<<proposal.covered
                        <<','<<lost<<','<<old_geometry.edges.size()<<','<<retained<<','<<old_geometry.displaced
                        <<','<<new_geometry.displaced<<','<<selected.colour<<','<<proposal.colour<<',';
                if(!rebased)decision<<new_conflicts;
                decision<<','<<count<<'\n';
                finish(decision);
                if(accepted) {
                    fs::rename(selected.output,evidence/"before");
                    selected=std::move(proposal);
                    available=count;
                    if(source_problems) {
                        source_problems->clear();
                        for(std::size_t i=0;i<inputs.size();++i)
                            if(!has_acquired_projection(i,extended[i]))
                                source_problems->push_back({inputs[i].file,extended[i].optical_to_reference
                                    ? MixedSourceProblem::Reason::unconfirmed_aperture
                                    : MixedSourceProblem::Reason::unconfirmed_geometry});
                    }
                }
                return bounded_calibration && !consider_rectilinear && attempt==CameraRecovery::rebased &&
                       geometry_ok && !colours_preserved && count==inputs.size();
            };
            if(assess(recovery)) {
                auto retry=rebase_mixed_calibration(evidence/"centre-retry",frames,fit.cameras,
                                                    primary_claims,claims,false,true,extended);
                if(!retry.empty()) {
                    extended=std::move(retry);
                    assess(CameraRecovery::centred);
                }
            }
        } catch(const std::exception &error) {
            std::ofstream refused(evidence/"failure.txt");
            refused<<error.what()<<'\n';
            finish(refused);
        }
    }

#include "fisheye_gap/projection_render.inc"

    for(const auto &record:fs::directory_iterator(selected.reports))
        fs::copy_file(record.path(),logs/record.path().filename());

    if(streamed) {
        std::ofstream telemetry(logs/"streamed-sources.csv");
        telemetry<<"sources,total_native_pixels,largest_native_source,native_reads_after_preparation\n"
                 <<inputs.size()<<','<<total_native_pixels<<','<<largest_native_source<<','<<native_reads<<'\n';
        finish(telemetry);
    }
#ifdef PANORAMA_HAVE_SPHERE_GAP
    // Keep the conservative render authoritative. A second composition may
    // use real sensor paths rejected by the inscribed-disk approximation.
    // It must not influence fitting, source selection in the primary image,
    // the synthetic mask, or the decision to release a sphere.
    if (stage_visibility && review_geometry && !streamed && !fit.rectilinear &&
        !selected.planar_models.empty() && acquired_count(selected.planar_models)==inputs.size() &&
        std::ranges::any_of(rim_reports,[](const auto& r){return r.has_value();})) try {
        const auto& models=selected.planar_models;
        std::vector<RimVisibility> fields(inputs.size());
        std::vector<FisheyeSensor> sensors;
        sensors.reserve(inputs.size());
        for (std::size_t i=0;i<inputs.size();++i) {
            sensors.push_back(models[i].sensor());
            if (rim_reports[i])fields[i]=optical_path_field(inputs[i].resident,*rim_reports[i]);
        }
        const auto supplemented=[&](std::size_t f,Direction3d world)->std::optional<SourceProjection> {
            const auto p=project_native(models[f],sensors[f],inputs[f].shape,world,true);
            if (!p || cameras[f].aperture.contains_interpolation_taps(p->native)) return p;
            if (!fields[f].contains(p->native)) return {};
            for (std::size_t peer=0;peer<models.size();++peer) {
                if (f==peer || inputs[peer].sha256==inputs[f].sha256) continue;
                const auto q=project_native(models[peer],sensors[peer],inputs[peer].shape,world,true);
                if (q && (cameras[peer].aperture.contains_interpolation_taps(q->native) ||
                          fields[peer].contains(q->native,RimVisibility::Use::witness))) return p;
            }
            return {};
        };
        bool gain=false;
        for (std::size_t p=0;!gain && p<selected.mask.size();++p) {
            if (selected.mask[p]) continue;
            const auto world=equirectangular_direction({double(p%sphere_width),double(p/sphere_width)},
                                                       sphere_width,sphere_width/2);
            for (std::size_t f=0;f<models.size();++f) {
                if (!fields[f].support.empty() && supplemented(f,world)) {gain=true;break;}
            }
        }
        if (gain) {
            const auto alternate=render(work_directory.directory/"rim-candidate",supplemented,models);
            const SeamSourceProjection projection=[&](std::size_t f,capture_calibration::Ray ray)
                    ->std::optional<cv::Point2d> {
                const auto q=supplemented(f,{ray[0],ray[1],ray[2]});
                if (!q) return {};
                return cv::Point2d{q->native.x,q->native.y};
            };
            const auto receipt=work_directory.directory/"rim-metrics";
            write_rim_review(selected.output,alternate.output,receipt,source_images,projection);
            fs::rename(receipt,logs/"rim-review");
        }
    } catch (const std::exception& e) {
        std::ofstream(logs/"rim-review-error.txt")<<e.what()<<'\n';
    }
    if (!selected.planar_models.empty()) {
        std::vector<PlanarDonorView> views;
        for (std::size_t i=0;i<inputs.size();++i)
            views.push_back({inputs[i].file,inputs[i].sha256,selected.planar_models[i],cameras[i].aperture,
                cameras[i].aperture_measured});
        if(review_colour_strips&&!pair_profile)write_outer_signal_evidence(selected.output,views);
        try {
            write_aperture_donor_preview(selected.output,views);
        } catch (const std::exception &error) {
            for (const auto *name:{"aperture-donor-preview.png","aperture-donor-labels.png","aperture-donor-review.json"}) {
                std::error_code ignored;
                fs::remove(selected.output/name,ignored);
            }
            std::ofstream failure(logs/"aperture-donor-error.txt");
            failure<<error.what()<<'\n';
        }
#ifdef PANORAMA_HAVE_SPHERE_GAP_MODEL
        if (!shifted_matcher.empty()) {
            try {
                write_shifted_donor_review(selected.output,work,views,shifted_matcher,lama_model);
            } catch (const std::exception& error) {
                std::ofstream(logs/"shifted-donor-error.txt")<<error.what()<<'\n';
            }
        }
#endif
        try {
            write_planar_donor_preview(selected.output,views,primary_claims);
        } catch (const std::exception &error) {
            for (const auto *name:{"planar-donor-preview.png","planar-donor-labels.png","planar-donor-review.json"}) {
                std::error_code ignored;
                fs::remove(selected.output/name,ignored);
            }
            std::ofstream failure(logs/"planar-donor-error.txt");
            failure<<error.what()<<'\n';
        }
    }
#endif
    fs::rename(selected.output,output/"result");
    return {selected.covered,selected.mask.size(),available,std::move(selected.coverage_sources)};
}
} // namespace panorama::fisheye_cli
