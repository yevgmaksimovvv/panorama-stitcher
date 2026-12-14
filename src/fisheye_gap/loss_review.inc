// An opt-in appearance layer, downstream of pose, ownership and visibility.
// Every output is checked against the exact strict PNG. No extrapolation in
// this file is used by calibration, alignment or admission of a survey.
std::string_view lossBlock(const Evidence& input,const Json& report) {
    return missing::loss::rejection({
        input.context.value("every_surviving_original_accounted_for",false),
        input.context.contains("heldout_pose_graph_connected") &&
            !input.context.at("heldout_pose_graph_connected").get<bool>(),
        input.context.value("loop_closure",Json::object()).value("ambiguous",false),
        cv::countNonZero(input.inheritedInference),cv::countNonZero(input.donorNotExported),
        cv::countNonZero(input.uncertain),input.context.value("inside_sensor_without_verified_aperture_pixels",-1),
        report.at("input").value("absence_scope",std::string{})=="fitted_sensor_footprints"});
}

Json prepareLossReview(const Evidence& input,const cv::Mat& observed,const cv::Mat& bgr,
                       const missing::GapPredictor& predictor,const fs::path& destination,
                       const std::string& strictHash,const std::string& modelHash,const Json& report) {
    const cv::Mat requested=alphaOf(input.strict)==0;
    const auto missingPixels=cv::countNonZero(requested);
    Json info={{"schema","panorama-loss-review-v1"},{"strict_sha256",strictHash},
               {"primary","measured_only"},{"observed",false},{"included_in_measured_raster",false},
               {"full_sphere_decision",report.at("full_sphere_decision")},
               {"recorded_solid_angle_pct",report.at("confirmed_opaque_solid_angle_pct")},
               {"missing_pixels",missingPixels},{"uncertain_pixels",cv::countNonZero(input.uncertain)},
               {"components",Json::array()},{"synthetic_pixels",0},{"show_component",false}};
    const auto stop=[&](const std::string& status){info["status"]=status;return info;};
    if(!missingPixels)return stop("no_missing_rays");
    const auto blocked=lossBlock(input,report);
    if(!blocked.empty())return stop(std::string(blocked));
    if(report.value("admitted_synthesis_pixels",0)>0)return stop("local_admission_has_priority");
    const auto holes=missing::sphereHoles(requested);
    if(holes.empty())return stop("no_missing_rays");
    const auto structural=report.value("structural_preview",Json::object());
    const auto optical=report.value("optical_preview",Json::object());
    const auto component=report.value("component_preview",Json::object());
    cv::Mat analogy,analogyMask,baseline,baselineMask,opticalImage,opticalMask;
    if(structural.contains("files")){
        analogy=readRaster(destination/"structural-preview/preview.png");
        analogyMask=readRaster(destination/"structural-preview/synthetic-mask.png",cv::IMREAD_GRAYSCALE);
        if(structural.contains("affine") && structural.at("affine").value("all_collars_supported",false)){
            const auto refined=readRaster(destination/"structural-preview/affine.png");
            const auto chosen=readRaster(destination/"structural-preview/affine-mask.png",cv::IMREAD_GRAYSCALE);
            require(cv::countNonZero(chosen&~analogyMask)==0,"Invalid refinement eligibility mask");
            refined.copyTo(analogy,chosen);
            info["affine_repeat_used"]=true;
        }
    }
    if(optical.contains("files")){
        opticalImage=readRaster(destination/"optical-preview/protected.png");
        opticalMask=readRaster(destination/"optical-preview/synthetic-mask.png",cv::IMREAD_GRAYSCALE)&requested;
    }
    if(component.contains("image")){
        baseline=readRaster(destination/"component-preview/preview.png");
        baselineMask=readRaster(destination/"component-preview/synthetic-mask.png",cv::IMREAD_GRAYSCALE);
    }

    Json condition;
    const auto context=recordedContext(input,observed,condition);
    if(!condition.is_null())info["conditioning"]=condition;
    cv::Mat chosen=input.strict.clone(),kind=cv::Mat::zeros(observed.size(),CV_8U);
    bool incomplete=false;
    for(const auto& hole:holes){
        auto rec=describe(hole,observed.size());
        const auto all=[&](const cv::Mat& m){
            return !m.empty() && std::ranges::all_of(hole.pixels,[&](auto p){return bool(m.at<uchar>(p));});
        };
        const auto select=[&](const cv::Mat& image,uchar origin,const char* method){
            for(const auto p:hole.pixels) {
                const auto colour=image.at<cv::Vec4b>(p);
                require(!observed.at<uchar>(p) && colour[3]==255,"Invalid visual layer footprint");
                chosen.at<cv::Vec4b>(p)=colour;
                kind.at<uchar>(p)=origin;
            }
            rec["method"]=method;
        };
        if(all(analogyMask)){
            select(analogy,1,"supported_structural_analogy");
        }else if(all(opticalMask)){
            select(opticalImage,2,"optical_review_protected");
        }else{
            const auto nominal=std::count_if(hole.pixels.begin(),hole.pixels.end(),[&](auto p){
                return input.missingWithCertifiedRig.at<uchar>(p)!=0;
            });
            rec["outside_model_pixels"]=nominal;
            auto local=missing::makeGapChart(hole,bgr,context);
            if(local){
                rec["observed_sectors_fraction"]=local->boundaryObservedFraction;
                rec["context_chroma_lab8"]=local->nearContextChromaDeviation;
                rec["depth_degrees"]=local->maxMissingDepthDegrees;
            }
            if(!local || !missing::loss::has_context(hole,*local)){
                rec["method"]=local?"insufficient_boundary_context":"blind_sector_exceeds_local_chart";
                incomplete=true;
            }else if(!nominal){
                rec["method"]="uncertain_only_no_independent_support";
                incomplete=true;
            }else if(all(baselineMask)){
                select(baseline,3,"bounded_component_prediction");
            }else{
                // Reproject the combined hole once. A straight interpolation
                // of the missing polar rows would tear at the meridian.
                auto chart=missing::makeComponentCompletionChart(hole,bgr,context);
                if(!chart || !predictor){
                    rec["method"]="no_local_prediction";
                    incomplete=true;
                }else{
                    missing::compositeGap(hole,*chart,predictor,chosen);
                    for(auto p:hole.pixels)kind.at<uchar>(p)=4;
                    rec["method"]="joint_aperture_and_model_gap";
                }
            }
        }
        info["components"].push_back(std::move(rec));
    }
    // Preserve the measured part, local validated partial repairs and their
    // individual masks. Never publish a whole-sphere guess for a blind sector.
    if(incomplete)return stop("insufficient_support_for_full_preview");
    const cv::Mat synthetic=kind!=0;
    require(!cv::countNonZero(synthetic!=requested) && !cv::countNonZero(alphaOf(chosen)!=255) &&
            cv::norm(chosen,input.strict,cv::NORM_INF,~synthetic)==0.,"Unexpected inspection composite");
    const auto dir=destination/"loss-preview";
    require(fs::create_directory(dir),"Inspection layer already exists");
    cv::Mat layer=cv::Mat::zeros(chosen.size(),chosen.type());
    chosen.copyTo(layer,synthetic);
    Json files=Json::object();
    savePreviewRaster(dir,"layer.png",layer,files);
    savePreviewRaster(dir,"synthetic-mask.png",synthetic,files);
    savePreviewRaster(dir,"method.png",kind,files);
    auto output=input.strict.clone();
    const auto sealed=readRaster(dir/"layer.png");
    require(!cv::countNonZero(alphaOf(sealed)!=synthetic),"Inspection alpha differs from its mask");
    sealed.copyTo(output,synthetic);
    require(!cv::norm(output,chosen,cv::NORM_INF),"Inspection replay differs");
    savePreviewRaster(dir,"preview.png",output,files);
    info.update({{"files",files},{"synthetic_pixels",missingPixels},{"remaining_nonopaque",0},
                 {"model_sha256",modelHash},{"show_component",true},
                 {"synthetic_solid_angle_pct",solidAngleCoverage(synthetic)},
                 {"method_legend",{{"0","measured"},{"1","analogy"},{"2","optical_protected"},
                                   {"3","bounded_component"},{"4","joint_unverified_aperture"}}},
                 {"scope","optional synthetic inspection; never a source observation or a verified sphere"},
                 {"status","synthetic_review_only"}});
    jsonFile(dir/"review.json",info);
    return info;
}
