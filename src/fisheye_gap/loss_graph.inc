// Check the selected mixed-camera calibration, not the initial component
// or a failed restart. The two files are the actual calibration inliers
// and their denominators. A later rotation of all poses does not change
// any pair. Additional loop constraints are not needed as independent votes.
Json mixedHoldouts(const fs::path& result,const Json& native) {
    const auto count=native.at("source_count").get<std::size_t>();
    const fs::path logs=result/"../logs";
    const auto spatial=native.value("spatial_camera_recovery",Json::object());
    const auto method=spatial.value("method",std::string{});
    fs::path fit;
    if(method=="shared_centre_refit" || method=="inner_split_optical_restart") {
        const auto lane=method=="shared_centre_refit"?"centre-retry":"rebase";
        fit=logs/"spatial-recovery"/lane/"domain-restart/calibration";
    } else if (method=="equal_area_sift") {
        fit=logs/"projection-retry/fit";
    } else if(method.empty() && native.at("pair_evidence")=="../logs/calibration/heldout-edges.csv") {
        fit=logs/"calibration";
    } else throw std::runtime_error("No complete validation ledger for selected camera route");
    const auto manifest=logs/"sources.csv";
    std::ifstream sources(manifest),models(fit/"cameras.csv"),edges(fit/"heldout-edges.csv"),points(fit/"heldout.csv");
    std::string line;
    require(count>1 && std::getline(sources,line) && line=="source,sha256,original","Invalid camera list");
    std::vector<std::string> files;
    while(std::getline(sources,line)) {
        const auto start=line.find('"'),end=line.rfind('"');
        require(line.starts_with(std::to_string(files.size())+",") && start<end && end!=std::string::npos,
                "Invalid mixed camera index");
        files.push_back(fs::path(line.substr(start+1,end-start-1)).filename().string());
    }
    require(sources.eof() && files.size()==count,"Incomplete camera list");
    require(std::getline(models,line) && line.starts_with("sensor,work_width,work_height,projection,"),
            "Missing selected cameras");
    std::vector<panorama::SeriesFrame> frames;
    while(std::getline(models,line)) {
        std::ranges::replace(line,',',' ');
        std::istringstream row(line);
        std::size_t id=0,w=0,h=0;
        require((row>>id>>w>>h) && id==frames.size() && w && h,"Invalid mixed camera grid");
        frames.push_back({w,h});
    }
    require(models.eof() && frames.size()==count,"Incomplete mixed-camera validation grids");
    using Key=std::pair<std::size_t,std::size_t>;
    std::map<Key,missing::loss::HeldPair> held;
    require(std::getline(edges,line) && line=="from,to,heldout,inliers,first_hull,second_hull,status",
            "Missing mixed-camera validation edges");
    while(std::getline(edges,line)){
        std::ranges::replace(line,',',' ');
        std::istringstream row(line);
        std::size_t a=0,b=0;
        missing::loss::HeldPair p;
        double first=0,second=0;
        std::string status;
        require((row>>a>>b>>p.trials>>p.inliers>>first>>second>>status) && a!=b && a<count && b<count,
                "Invalid mixed validation edge");
        p.originally_supported=status=="supported";
        require(held.emplace(Key{a,b},std::move(p)).second,"Duplicate mixed validation edge");
    }
    require(edges.eof() && std::getline(points,line) && line=="source,target,x0,y0,x1,y1,error",
            "Incomplete mixed-camera holdout ledger");
    while(std::getline(points,line)) {
        std::ranges::replace(line,',',' ');
        std::istringstream row(line);
        std::size_t a=0,b=0;
        double error=0;
        std::array<double,4> t{};
        require((row>>a>>b>>t[0]>>t[1]>>t[2]>>t[3]>>error) && held.contains({a,b}) &&
                std::isfinite(error) && error>=0,"Unexpected mixed-camera correspondence");
        held.at({a,b}).observe(t);
    }
    require(points.eof(),"Cannot read all mixed-camera holdouts");
    panorama::detail::DisjointSets graph(count);
    std::size_t supported=0,duplicates=0,unique=0,cycleRank=0;
    Json evidence=Json::array(),components=Json::array();
    for(const auto& [key,p]:held) {
        const auto [a,b]=key;
        const auto check=p.recheck(frames[a],frames[b]);
        const bool ok=check.accepted() && p.originally_supported;
        if(ok) {
            ++supported;
            if(!graph.join(a,b))++cycleRank;
        }
        duplicates+=p.duplicates();
        unique+=p.unique.size();
        evidence.push_back({{"first_source",a},{"second_source",b},{"held_out",p.trials},
            {"inliers",p.inliers},{"distinct_inliers",p.unique.size()},{"recheck",check.status},
            {"originally_supported",p.originally_supported},{"retained",ok}});
    }
    std::map<std::size_t,std::vector<std::string>> groups;
    for(std::size_t i=0;i<count;++i)groups[graph.root(i)].push_back(files[i]);
    for(const auto& [root,names]:groups)components.push_back(names);
    Json proof=Json::object();
    for(const auto& p:{manifest,fit/"cameras.csv",fit/"heldout-edges.csv",fit/"heldout.csv"})
        proof[p.lexically_relative(logs).generic_string()]=sha256(p);
    if(!method.empty()) {
        const fs::path selected=result/spatial.at("cameras").get<std::string>();
        require(sha256(selected)==spatial.at("sha256").get<std::string>(),"Changed rendering poses");
    }
    return {{"basis","selected_mixed_calibration_distinct_inliers"},{"connected",groups.size()==1},
        {"supported_pairs",supported},{"cycle_rank",cycleRank},{"components",std::move(components)},
        {"pairs",std::move(evidence)},{"distinct_inliers",unique},{"duplicates",duplicates},
        {"files_under_logs",std::move(proof)},{"scope","selected base holdouts; extra closure pairs excluded"}};
}

void checkLossGraph(Evidence& input) {
    auto& context=input.context;
    if(context.contains("heldout_pose_graph_connected") ||
       !context.value("every_surviving_original_accounted_for",false))return;
    const auto result=fs::path(context.at("source").get<std::string>()).parent_path();
    const auto native=readJson(result/"export-report.json");
    // A profile-only pair has separate disjoint native-grid controls and
    // cannot certify unseen rays. Its legacy ledger also contains outliers.
    if(!native.contains("coverage_diagnosis") || native.contains("pair_profile_evidence"))return;
    Json graph;
    try {
        graph=mixedHoldouts(result,native);
    } catch (const std::exception& e) {
        graph={{"connected",false},{"status","holdout_check_unavailable"},{"components",Json::array()},
               {"reason",e.what()}};
    }
    if(!graph.at("connected").get<bool>()) {
        input.uncertain|=input.missingWithCertifiedRig;
        input.missingWithCertifiedRig.setTo(0);
        context["absence_scope"]="not_certified_without_control_graph";
    }
    context["heldout_pose_graph_connected"]=graph.at("connected");
    context["selected_pose_graph"]=std::move(graph);
}
