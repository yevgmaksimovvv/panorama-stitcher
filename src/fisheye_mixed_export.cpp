#include "fisheye_mixed_export.hpp"
#include "fisheye_mixed_calibration.hpp"
#include "fisheye_commands.hpp"
#include "fisheye_factory_geometry.hpp"
#include "fisheye_nadir_view.hpp"
#include "fisheye_source_line_horizon.hpp"
#include "panorama/codecs.hpp"
#include "panorama/detail/fisheye_native_matching.hpp"
#include "panorama/fisheye_aperture.hpp"
#include "panorama/fisheye_device_aperture.hpp"
#include "panorama/resampling.hpp"
#include "panorama/spherical_capacity.hpp"
#include "panorama/spherical_view_manifest.hpp"

#include <opencv2/core.hpp>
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
namespace {
using namespace detail::native_fisheye;
namespace fs=std::filesystem;

struct Input {
    fs::path file;
    std::string sha256;
    RgbImage original;
};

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


std::string sha256(const fs::path &file) {
    std::ifstream input(file,std::ios::binary);
    std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> digest(EVP_MD_CTX_new(),EVP_MD_CTX_free);
    if(!input || !digest || EVP_DigestInit_ex(digest.get(),EVP_sha256(),nullptr)!=1)
        throw std::runtime_error("Could not read SHA-256 input "+file.string());
    std::array<char,65536> bytes;
    while(input) {
        input.read(bytes.data(),bytes.size());
        if(EVP_DigestUpdate(digest.get(),bytes.data(),std::size_t(input.gcount()))!=1)
            throw std::runtime_error("Could not hash JPEG "+file.string());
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

std::optional<VerifiedHorizon> measured_horizon(std::span<const std::uint8_t> rgba,
        std::size_t w,std::size_t h,std::span<const MixedOpticsCamera> cameras) {
    if(const auto nominal=verify_nominal_line_horizon(rgba,w,h))return nominal;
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
    return verify_horizon(rgba,w,h,{down[0],down[1],down[2]},true);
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
        ordered.push_back({file,sha256(file),jpeg_datetime_hint(file)});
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

MixedExportEvidence stitch_mixed_fisheye(std::ostream &errors,const fs::path &output,std::span<const fs::path> originals,
        std::size_t sphere_width,bool review_geometry,
        std::vector<MixedSourceProblem> *source_problems) {
    if(originals.size()<2 || originals.size()>maximum_spherical_sources)
        throw std::runtime_error("Mixed fisheye needs at least two JPEGs and a representable source map");
    const auto logs=output/"logs";
    if(!fs::create_directory(logs))throw std::runtime_error("Could not create mixed fisheye logs");
    std::vector<Input> inputs;
    for(const auto &file:originals)inputs.push_back({file,sha256(file),{}});
    std::ranges::stable_sort(inputs,{},&Input::sha256);
    std::vector<RgbImage> work;
    std::vector<SeriesFrame> frames;
    std::ofstream manifest(logs/"sources.csv");
    manifest<<"source,sha256,original\n";
    std::size_t original_pixels=0;
    for(std::size_t i=0;i<inputs.size();++i) {
        auto &input=inputs[i];
        input.original=read_rgb8(input.file,maximum_resampling_source_pixels);
        const auto size=checked_area(input.original.width,input.original.height);
        if(size>maximum_original_series_pixels-original_pixels)
            throw std::runtime_error("Mixed fisheye originals exceed the native RGB budget");
        original_pixels+=size;
        manifest<<i<<','<<input.sha256<<',';
        csv_path(manifest,input.file);
        manifest<<'\n';
        auto prepared=prepare_working_rgb(input.original);
        frames.push_back({prepared.image.width,prepared.image.height});
        work.push_back(std::move(prepared.image));
    }
    finish(manifest);
    const RestoreOpenCvThreads thread_policy;
    cv::setNumThreads(3);
    const auto primary_claims=match_opencv_sift(work);
    std::vector<FisheyeApertureReview> apertures;
    apertures.reserve(inputs.size());
    for(const auto &input:inputs)
        apertures.push_back(measure_fisheye_aperture(input.original,true,true));
    const bool consider_rectilinear=review_geometry && std::ranges::all_of(apertures,[](const auto &aperture) {
        return !aperture.aperture && aperture.rectangular_corners;
    });
    const auto fit=calibrate_mixed_fisheye(logs,frames,primary_claims,consider_rectilinear);
    std::vector<Camera> cameras;
    std::ofstream support(logs/"apertures.csv");
    support<<"source,located,available,circle,border,rectangular_regions\n";
    std::size_t original_located=0,available=0;
    for(std::size_t i=0;i<inputs.size();++i) {
        const auto &image=inputs[i].original;
        const auto &measured=apertures[i];
        const auto inset=measured.aperture || measured.rectangular_corners
            ? std::nullopt:measure_rectangular_aperture_inset(image);
        auto regions=!measured.aperture && !measured.rectangular_corners && !inset
            ? measure_rectangular_aperture_regions(image):std::vector<FisheyeApertureRegion>{};
        const auto has_pose=fit.cameras[i].optical_to_reference.has_value();
        const bool aperture_measured=measured.aperture || measured.rectangular_corners || inset || !regions.empty();
        const bool acquired=has_pose && aperture_measured;
        original_located+=has_pose;
        available+=acquired;
        if (source_problems && !acquired)
            source_problems->push_back({inputs[i].file,has_pose ? MixedSourceProblem::Reason::unconfirmed_aperture
                                                               : MixedSourceProblem::Reason::unconfirmed_geometry});
        support<<i<<','<<has_pose<<','<<acquired<<','<<bool(measured.aperture)<<','<<inset.value_or(0)
               <<','<<regions.size()<<'\n';
        cameras.push_back({fit.cameras[i].sensor(),
            {image.width,image.height,measured.aperture,inset.value_or(0),std::move(regions)},aperture_measured});
    }
    finish(support);
    if(available<2)
        throw std::runtime_error("Fewer than two independently located cameras have verified apertures. See logs/apertures.csv and logs/calibration/heldout-edges.csv");

    const bool spatial_recovery=review_geometry && original_located<inputs.size();
    if(!spatial_recovery)work.clear();
    const auto has_acquired_projection=[&](std::size_t i,const MixedOpticsCamera &model) {
        return cameras[i].aperture_measured && model.optical_to_reference.has_value();
    };
    const auto acquired_count=[&](std::span<const MixedOpticsCamera> models) {
        std::size_t count=0;
        for(std::size_t i=0;i<models.size();++i)count+=has_acquired_projection(i,models[i]);
        return count;
    };
    const auto lut=linear_table();
    struct SourceProjection {
        Point2d native;
        double optical_z;
    };
    const auto nominal=[&](std::size_t frame,Direction3d world,const MixedOpticsCamera &model,const FisheyeSensor &sensor)->std::optional<SourceProjection> {
        const auto &camera=cameras[frame];
        if(!has_acquired_projection(frame,model))return {};
        const auto &matrix=*model.optical_to_reference;
        const Direction3d local{matrix[0]*world.x+matrix[3]*world.y+matrix[6]*world.z,
                                matrix[1]*world.x+matrix[4]*world.y+matrix[7]*world.z,
                                matrix[2]*world.x+matrix[5]*world.y+matrix[8]*world.z};
        const auto point=sensor.coordinate(local);
        if(!point)return {};
        const auto &image=inputs[frame].original;
        const auto grid=model.working;
        const Point2d native{(point->x+.5)*image.width/grid.width-.5,(point->y+.5)*image.height/grid.height-.5};
        if(!camera.aperture.contains_interpolation_taps(native))return {};
        return SourceProjection{native,local.z};
    };
    const auto baseline=[&](std::size_t frame,Direction3d world) {
        return nominal(frame,world,fit.cameras[frame],cameras[frame].rays);
    };
    std::vector<const RgbImage*> source_images;
    source_images.reserve(inputs.size());
    for(const auto &input:inputs)
        source_images.push_back(&input.original);

    struct Rendered {
        fs::path output,reports,direct;
        std::size_t covered,colour;
        std::optional<FactorySeamGeometry> geometry;
        std::vector<std::uint8_t> mask;
        bool transport_verified=false;
        bool verified_horizon=false;
        std::vector<std::pair<std::size_t,std::size_t>> colour_edges;
    };
    const Scratch work_directory{output/".mixed-staging"};
    enum class CameraRecovery { none, anchored, isolated, rebased };
    const auto render=[&](const fs::path &root,const auto &project,std::span<const MixedOpticsCamera> models,
                          bool refined=false,const Rendered *prior=nullptr,CameraRecovery recovery=CameraRecovery::none)->Rendered {
        const bool extended=recovery!=CameraRecovery::none;
        const auto sample=[&](std::size_t frame,std::size_t pixel,std::size_t width)->std::optional<SphericalSourceSample> {
            const auto world=equirectangular_direction({double(pixel%width),double(pixel/width)},width,width/2);
            const auto point=project(frame,world);
            if(!point)return {};
            return SphericalSourceSample{native_rgb(inputs[frame].original,point->native,lut),1.-point->optical_z};
        };
        SphericalCompositionConfig config;
        config.width=sphere_width;
        const auto composed=compose_spherical_samples(cameras.size(),sample,config);
        if(!composed.covered || !composed.seam_edges)
            throw std::runtime_error("Mixed geometry has no measured shared transition. See logs/calibration/heldout-edges.csv");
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
                const auto &original=inputs[f].original;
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
        if(review_geometry) {
            geometry=review_mixed_seam_geometry(direct,owner,source_images,
                [&](std::size_t frame,capture_calibration::Ray ray)->std::optional<cv::Point2d> {
                    const auto point=project(frame,{ray[0],ray[1],ray[2]});
                    if(!point)return {};
                    return cv::Point2d{point->native.x,point->native.y};
                });
        }
        const auto blend_dir=root/"blend";
        const auto blend=select_mixed_colour(errors,direct,blend_dir,owner,composed,sample,fit.rectilinear,
                                            geometry ? &*geometry : nullptr,physical,spatial_recovery);
        for(const auto *name:{"full-multiband.json","mixed-blend.json","mixed-tone-review.json","aligned-tone-review.json","transport-audit.json"})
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
        if(review_geometry) {
            for(std::size_t p=0;p<area;++p)
                if(rgba.get()[4*p+3]!=(owner.pixels[3*p+1] ? 255 : 0))
                    throw std::runtime_error("Selected mixed PNG changed the coverage of the geometric review");
            for(const auto *name:{"seam-geometry.csv","seam-geometry.png"})
                fs::rename(direct.parent_path()/name,staged/name);
        }
        auto horizon=measured_horizon({rgba.get(),4*area},w,h,models);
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
                const auto fingerprint=rgb8_fingerprint(input.original,maximum_resampling_source_pixels);
                source_cameras[i]=DuplicateAuditCamera{model.sensor(),inverse,model.working,input.original.width,
                                                       input.original.height,fingerprint,{}};
            }
            source_horizon=review_mixed_source_line_horizon({rgba.get(),4*area},w,h,source_cameras,paths,
                                                          reports/"mixed-source-lines.csv");
            horizon=source_horizon->horizon;
        } catch (const std::exception &error) {
            std::ofstream unavailable(reports/"mixed-source-horizon-error.txt");
            unavailable<<error.what()<<'\n';
        }
        write_rgb_png(staged/"export-coverage.png",coverage);
        write_rgb_png(staged/"source-map.png",owner);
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
        std::ofstream report(staged/"export-report.json");
        report<<std::setprecision(17)<<"{\"image\":\"panorama.png\",\"status\":\"review_required\","
              "\"model\":\""<<(fit.rectilinear&&!extended?"rectilinear_rotation_calibration":"mixed_fisheye_calibration")<<"\",\"centre_model\":\""
              <<(extended?"per_source":fit.individual_centres?"individual":"shared")<<"\",\"width\":"<<w<<",\"height\":"<<h
              <<",\"opaque_pixels\":"<<composed.covered<<",\"transparent_pixels\":"<<area-composed.covered
              <<",\"source_count\":"<<inputs.size()<<",\"located_cameras\":"
              <<std::ranges::count_if(models,[](const auto &model){return model.optical_to_reference.has_value();})
              <<",\"supported_apertures\":"<<acquired_count(models)<<",\"colour_conflicts\":"<<blend.after
              <<",\"direct_colour_conflicts\":"<<blend.before<<",\"measured_detail_edges\":"<<blend.measured_details
              <<",\"coverage_mask\":\"export-coverage.png\",\"source_map\":\"source-map.png\","
              "\"source_manifest\":\"../logs/sources.csv\",\"pair_evidence\":\"../logs/"
              <<(recovery==CameraRecovery::rebased?"spatial-recovery/rebase":recovery==CameraRecovery::isolated?"spatial-recovery/isolated":
                 extended?"spatial-recovery":refined?"rectilinear-refinement":fit.rectilinear?"pinhole":"calibration")<<"/heldout-edges.csv\","
              "\"floor_mode\":\"source_projection_only\",\"clean_floor_verified\":false,"
              "\"measured_coverage\":{\"equatorial_run_degrees\":"<<equatorial_coverage(composed.owner,w,h)
              <<",\"north_row_opaque\":"<<north<<",\"south_row_opaque\":"<<south<<'}';
        if(extended) {
            report<<",\"spatial_camera_recovery\":{\"decision\":\"../logs/spatial-recovery/export-decision.csv\",\"status\":\"selected\"";
            if(recovery==CameraRecovery::isolated)
                report<<",\"retained_inputs\":\"../logs/spatial-recovery/isolated/sources.csv\"";
            if(recovery==CameraRecovery::rebased)
                report<<",\"source_coverage_check\":\"../logs/spatial-recovery/rebase/coverage.csv\"";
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
        if(consider_rectilinear)
            report<<",\"projection_evidence\":\"../logs/projection-selection.json\"";
        if(blend.tone_reviewed) {
            report<<",\"tone_review\":{\"audit\":\"../logs/mixed-tone-review.json\","
                      "\"colour_residuals\":\"mixed-colour-residuals.csv\",\"edited_pixels\":"<<blend.tone_pixels;
            if(blend.tone_pixels)report<<",\"mask\":\"mixed-tone-mask.png\"";
            if(blend.aligned_tone_reviewed)report<<",\"aligned_audit\":\"../logs/aligned-tone-review.json\"";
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
                  <<",\"comparison_sphere_width\":2048,\"maximum_aligned_displacement_px\":2}";
        }
        report<<"}\n";
        finish(report);
        std::vector<std::uint8_t> mask(area);
        for(std::size_t p=0;p<area;++p)
            mask[p]=rgba.get()[4*p+3];
        return {staged,reports,direct,composed.covered,blend.after,std::move(geometry),std::move(mask),blend.transport_verified,horizon.has_value(),blend.colour_conflict_edges};
    };
    auto selected=render(work_directory.directory/"baseline",baseline,fit.cameras);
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
            const auto &raw=inputs[frame].original;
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
            return review_mixed_seam_geometry(same,owners,source_images,[&](std::size_t f,capture_calibration::Ray ray)
                    ->std::optional<cv::Point2d> {
                const auto point=candidate(f,{ray[0],ray[1],ray[2]});
                return point ? std::optional(cv::Point2d{point->native.x,point->native.y}) : std::nullopt;
            });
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
            const auto claims=match_opencv_sift_spatial(work);
            work.clear();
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
                extended=rebase_mixed_calibration(evidence/"rebase",frames,fit.cameras,primary_claims,claims,consider_rectilinear);
                if(!extended.empty())recovery=CameraRecovery::rebased;
            }
            const bool rebased=recovery==CameraRecovery::rebased;
            std::ofstream decision(evidence/"export-decision.csv");
            decision<<"status,prior_coverage,candidate_coverage,missing_prior_coverage,prior_proven_edges,"
                       "retained_proven_edges,prior_displaced,candidate_displaced,prior_colour,candidate_colour,"
                       "new_colour_on_prior_area,candidate_cameras\n";
            if(extended.empty()) {
                decision<<"unconfirmed_new_camera_links,"<<selected.covered<<",,,,,,,,,,\n";
                finish(decision);
            } else {
                std::vector<FisheyeSensor> sensors;
                for(const auto &model:extended)sensors.push_back(model.sensor());
                const auto project=[&](std::size_t i,Direction3d ray) {
                    return nominal(i,ray,extended[i],sensors[i]);
                };
                auto proposal=render(work_directory.directory/"spatial",project,extended,false,nullptr,recovery);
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
                        const auto &image=inputs[f].original;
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
                    std::ofstream ledger(evidence/"rebase"/"coverage.csv");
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
                const auto accepted=audited && count>available && !lost && proposal.covered>selected.covered &&
                    retained==old_geometry.edges.size() && new_geometry.displaced<=old_geometry.displaced &&
                    (!rebased || new_geometry.aligned>0) && colours_preserved;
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
            }
        } catch(const std::exception &error) {
            std::ofstream refused(evidence/"failure.txt");
            refused<<error.what()<<'\n';
            finish(refused);
        }
    }

    for(const auto &record:fs::directory_iterator(selected.reports))
        fs::copy_file(record.path(),logs/record.path().filename());
    fs::rename(selected.output,output/"result");
    return {selected.covered,selected.mask.size(),available};
}
} // namespace panorama::fisheye_cli
