#include <algorithm>
#include <array>
#include <charconv>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <opencv2/core.hpp>
#include <stb_image.h>
#include "../fisheye_mixed_export.hpp"

int panorama_kernel_entry(int argc,char **argv);
int panorama_repair_render(int argc,char **argv);
int panorama_repair_inspect(int argc,char **argv);
namespace fs=std::filesystem;
namespace {
using Path=fs::path;
using Row=std::vector<std::string>;
using Index=std::pair<std::size_t,std::size_t>;

std::string read(const Path &path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Missing artifact: "+path.string());
    return std::string(std::istreambuf_iterator<char>(input),{});
}

std::size_t number(std::string_view text) {
    std::size_t value;
    if (std::from_chars(text.data(),text.data()+text.size(),value).ec!=std::errc{})
        throw std::runtime_error("Expected a numeric evidence field");
    return value;
}

std::size_t field(const std::string &json,std::string_view name) {
    const auto key="\""+std::string(name)+"\":";
    const auto start=json.find(key);
    if (start==std::string::npos) throw std::runtime_error("Missing evidence field "+std::string(name));
    const auto number_start=json.find_first_not_of(" \t",start+key.size());
    if(number_start==std::string::npos) throw std::runtime_error("Empty evidence field");
    return number(std::string_view(json).substr(number_start));
}

std::vector<Row> table(const Path &path) {
    std::istringstream input(read(path));
    std::string line;
    std::getline(input,line);
    std::vector<Row> rows;
    while (std::getline(input,line)) {
        std::istringstream cells(line);
        std::string value;
        Row row;
        while (std::getline(cells,value,',')) row.push_back(std::move(value));
        if (!row.empty()) rows.push_back(std::move(row));
    }
    return rows;
}

Index edge(const Row &r) {
    const auto a=number(r.at(0)),b=number(r.at(1));
    return {std::min(a,b),std::max(a,b)};
}

class LogRedirect {
public:
    LogRedirect(std::ostream &stream,std::ofstream &file)
        :stream_(stream),buffer_(stream.rdbuf(file.rdbuf())),flags_(stream.flags()),precision_(stream.precision()) {}
    ~LogRedirect() {
        stream_.rdbuf(buffer_);
        stream_.flags(flags_);
        stream_.precision(precision_);
    }
    LogRedirect(const LogRedirect &)=delete;
    LogRedirect &operator=(const LogRedirect &)=delete;
private:
    std::ostream &stream_;
    std::streambuf *buffer_;
    std::ios::fmtflags flags_;
    std::streamsize precision_;
};

struct StageFailure : std::runtime_error {
    StageFailure(std::string_view stage,int exit_code,Path error_log)
        :std::runtime_error("Pipeline stage failed: "+std::string(stage)),
         code(exit_code),log(std::move(error_log)) {}
    int code;
    Path log;
};

class TrialRunner {
public:
    TrialRunner(Path binary,Path root):binary_(std::move(binary)),root_(std::move(root)),
        threads_(cv::getNumThreads()),generator_(cv::theRNG()) {}
    void run(std::string_view id,std::string_view tool,const std::vector<std::string> &args) const {
        const auto record=root_/"commands"/id;
        std::vector<std::string> command{binary_.string()};
        command.insert(command.end(),args.begin(),args.end());
        std::ofstream ledger(record.string()+".command");
        for (const auto &part:command) ledger<<std::quoted(part)<<' ';
        ledger<<'\n';
        ledger.close();
        if (!ledger) throw std::runtime_error("Could not save pipeline invocation");
        std::vector<char *> argv;
        for (auto &arg:command) argv.push_back(arg.data());
        argv.push_back(nullptr);
        using Entry=int(*)(int,char **);
        const Entry entry=tool=="panorama-base"?panorama_kernel_entry:
            tool=="render"?panorama_repair_render:tool=="closure"?panorama_repair_inspect:nullptr;
        if (!entry) throw std::logic_error("Unknown linked stage");
        std::ofstream type(record.string()+".entry");
        type<<tool<<'\n';
        type.close();
        const auto error_log=Path(record.string()+".stderr");
        std::ofstream out(record.string()+".stdout"),err(error_log);
        if (!type || !out || !err) throw std::runtime_error("Cannot create linked stage logs");
        {
            LogRedirect redirect_out(std::cout,out),redirect_err(std::cerr,err);
            cv::setNumThreads(threads_);
            cv::theRNG()=generator_;
            const auto code=entry(int(command.size()),argv.data());
            if (code) throw StageFailure(id,code,error_log);
        }
        std::cout<<id<<" finished"<<std::endl;
    }
private:
    Path binary_,root_;
    int threads_;
    cv::RNG generator_;
};

struct Proof {
    std::size_t moved=0,colour=0;
    bool preserves=false;
};

Proof proof(const Path &trial) {
    const auto geometry=read(trial/"delta.json"),colour=read(trial/"transitions.json");
    const bool preserve=field(geometry,"lost_previous_alignment")==0 && field(geometry,"newly_displaced")==0 &&
        field(colour,"new_conflicts")==0 && field(colour,"worsened_existing_conflicts")==0 &&
        field(colour,"alpha_changed")==0 && field(colour,"native_overlap_changes")==0;
    return {field(geometry,"corrected_previously_displaced"),field(colour,"after"),preserve};
}

bool preserves_encoded_raster(const Path &baseline,const Path &trial) {
    const auto decode=[](const Path &file,int &w,int &h) {
        int channels=0;
        std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> rgba(
            stbi_load(file.string().c_str(),&w,&h,&channels,4),stbi_image_free);
        if (!rgba || channels!=4 || w<=0 || h<=0)
            throw std::runtime_error("Need the recorded RGBA exports for local repair");
        return rgba;
    };
    int w=0,h=0,nw=0,nh=0;
    const auto before=decode(baseline,w,h),after=decode(trial,nw,nh);
    if (w!=nw || h!=nh) return false;
    for (std::size_t p=0;p<std::size_t(w)*h;++p) {
        if (before.get()[4*p+3]!=after.get()[4*p+3]) return false;
        for (std::size_t c=0;c<3;++c) {
            const auto prior=before.get()[4*p+c],next=after.get()[4*p+c];
            if (prior!=next && (next==0 || next==255)) return false;
        }
    }
    return true;
}

std::optional<Index> displaced_pair(const Path &base) {
    std::set<Index> failures;
    for (const auto &r:table(base/"seam-geometry-additional.csv"))
        if (r.at(5)=="displaced") failures.insert(edge(r));
    std::set<Index> pairs;
    for (const auto &r:table(base/"seam-geometry.csv")) {
        if (r.at(3)!="displaced" && !failures.contains(edge(r))) continue;
        const auto a=number(r.at(7)),b=number(r.at(8));
        pairs.emplace(std::min(a,b),std::max(a,b));
    }
    if (pairs.size()!=1) return {};
    return *pairs.begin();
}

void merge_failures(const Path &output,const std::vector<Path> &inputs) {
    std::map<Index,Row> rows;
    for (const auto &input:inputs)
        for (const auto &r:table(input))
            if (r.at(7)=="1" && (r.at(6)!="1" || std::stod(r.at(5))>std::stod(r.at(4))))
                rows.insert_or_assign(edge(r),r);
    std::ofstream out(output);
    out<<"from,to,first,second,old_excess,new_excess,old_conflict,new_conflict,pixels_changed,old_png_new_geometry,new_png_old_geometry\n";
    for (const auto &[id,row]:rows) {
        for (std::size_t i=0;i<row.size();++i) out<<(i?",":"")<<row[i];
        out<<'\n';
    }
    out.close();
    if (!out) throw std::runtime_error("Could not preserve rendered regression evidence");
}

bool locally_supported(const Path &trial,const Path &verify) {
    std::set<Index> corrected;
    for (const auto &r:table(trial/"transitions.csv"))
        if (r.at(6)=="1" && r.at(7)=="0") corrected.insert(edge(r));
    if (corrected.empty()) return false;
    for (const auto &r:table(verify/"local-closure.csv")) {
        const auto id=edge(r);
        if (!corrected.contains(id)) continue;
        const auto samples=number(r.at(4)),support=number(r.at(11));
        if (support<8 || support*5<samples*4 || r.at(12)!="1") return false;
        corrected.erase(id);
    }
    return corrected.empty();
}

void publish(const Path &root,const Path &baseline,const Path &trial,
             const std::optional<Path> &verification) {
    const auto staged=root/".result-staging";
    fs::create_directory(staged);
    for (const auto *name:{"panorama.png","seam-geometry.csv","seam-geometry.png","seam-geometry-additional.csv",
                          "seam-geometry-additional.png","colour-conflicts.csv","transitions.csv"})
        fs::copy_file(trial/name,staged/name);
    for (const auto *name:{"source-map.png","export-coverage.png","spherical-view.txt","nadir-review.png"})
        if (fs::exists(baseline/name))fs::copy_file(baseline/name,staged/name);
    fs::copy_file(baseline.parent_path()/"logs"/"sources.csv",staged/"sources.csv");
    if (verification) {
        fs::copy_file(*verification/"local-closure.csv",staged/"ground-closure.csv");
        fs::copy_file(*verification/"local-tracks.csv",staged/"ground-tracks.csv");
    }
    const auto old=read(baseline/"export-report.json");
    const std::string marker="\"horizon\":";
    const auto start=old.find(marker);
    const auto end=start==std::string::npos ? start : old.find('}',start);
    if(end==std::string::npos) throw std::runtime_error("Missing recorded horizon");
    std::ofstream report(staged/"export-report.json");
    report<<"{\"image\":\"panorama.png\",\"status\":\"review_required\",\"experimental\":true,"
            "\"width\":"<<field(old,"width")<<",\"height\":"<<field(old,"height")
          <<",\"opaque_pixels\":"<<field(old,"opaque_pixels")<<",\"transparent_pixels\":"<<field(old,"transparent_pixels")
          <<",\"clean_floor_verified\":false,\"coverage_mask\":\"export-coverage.png\","
            "\"source_map\":\"source-map.png\",\"source_manifest\":\"sources.csv\","
            "\"colour_conflicts\":"<<proof(trial).colour
          <<",\"colour_edges\":\"colour-conflicts.csv\",\"seam_geometry\":\"seam-geometry.csv\","
            "\"additional_geometry\":\"seam-geometry-additional.csv\",\"colour_comparison\":\"transitions.csv\"";
    if (fs::exists(staged/"nadir-review.png"))
        report<<",\"floor_review\":{\"mask\":\"nadir-review.png\",\"retouched\":false}";
    if (verification)
        report<<",\"local_ground_review\":{\"image\":\"panorama.png\",\"closure\":\"ground-closure.csv\","
                "\"tracks\":\"ground-tracks.csv\"}";
    report<<','<<old.substr(start,end-start+1)<<"}\n";
    report.close();
    if (!report) throw std::runtime_error("Could not write experimental export report");
    std::vector<std::string> files;
    for (const auto &entry:fs::directory_iterator(staged)) files.push_back(entry.path().filename().string());
    std::ranges::sort(files);
    std::ofstream manifest(staged/"export-evidence.json");
    manifest<<"{\"schema\":\"panorama-export-evidence-v1\",\"image\":\"panorama.png\","
              "\"input_evidence\":\"../baseline/result/export-evidence.json\",\"input_evidence_sha256\":"
            <<std::quoted(panorama::fisheye_cli::file_sha256(baseline/"export-evidence.json"))<<",\"files\":[";
    for (std::size_t i=0;i<files.size();++i)
        manifest<<(i?",":"")<<"{\"name\":"<<std::quoted(files[i])<<",\"sha256\":"
                <<std::quoted(panorama::fisheye_cli::file_sha256(staged/files[i]))<<'}';
    manifest<<"]}\n";
    manifest.close();
    if (!manifest) throw std::runtime_error("Could not publish experimental export fingerprint");
    fs::rename(staged,root/"result");
}
}

int main(int argc,char **argv) try {
    constexpr std::string_view repair_flag="--experiment-local-repair";
    bool recovery=false;
    for (int i=1;i<argc;++i) {
        const std::string_view token(argv[i]);
        if (!token.starts_with('-')) break;
        if (token==repair_flag) recovery=true;
        if (token=="--sphere-width" || token=="--experiment-device-aperture") ++i;
    }
    if (!recovery) return panorama_kernel_entry(argc,argv);
    std::vector<std::string> base_flags;
    bool exporting=false,automatic=false;
    int i=1;
    for (;i<argc;++i) {
        const std::string_view token(argv[i]);
        if (token==repair_flag) continue;
        if (token=="--export") exporting=true;
        else if (token=="--experiment-auto-fisheye") automatic=true;
        else if (token=="--experiment-factory-ring-alignment") {
            base_flags.emplace_back(token);
            continue;
        } else if (token=="--sphere-width" && i+1<argc) {
            base_flags.emplace_back(token);
            base_flags.emplace_back(argv[++i]);
            continue;
        } else if (token.starts_with('-')) {
            throw std::invalid_argument("Local repair requires the standard automatic export options");
        } else break;
        base_flags.emplace_back(token);
    }
    if (!exporting || !automatic || argc-i!=2)
        throw std::invalid_argument("Expected --export --experiment-auto-fisheye --experiment-local-repair OUTPUT IMAGE_DIRECTORY");
    const auto inputs=fs::canonical(argv[i+1]);
    if (!fs::is_directory(inputs)) throw std::invalid_argument("Expected original JPEG directory");
    const auto root=fs::absolute(argv[i]);
    if (!fs::create_directory(root)) throw std::runtime_error("Output directory already exists");
    fs::create_directory(root/"commands");
    const TrialRunner engine(fs::absolute(argv[0]),root);
    const auto baseline=root/"baseline";
    base_flags.push_back(baseline.string());
    base_flags.push_back(inputs.string());
    const auto result=baseline/"result";
    std::ofstream decision(root/"selection.tsv");
    if (!decision) throw std::runtime_error("Could not open selection evidence");
    decision<<"stage\treason\tselected_output\n";
    try {
        engine.run("baseline","panorama-base",base_flags);
    } catch (const StageFailure &failure) {
        const auto route=baseline/"route-selection.json";
        const auto &evidence=fs::is_regular_file(route)?route:failure.log;
        decision<<"baseline-refused\tautomatic export exited with "<<failure.code
                <<", see "<<evidence.lexically_relative(root).generic_string()<<"\t\n";
        decision.close();
        if (!decision) throw std::runtime_error("Could not preserve baseline refusal");
        std::ifstream log(failure.log);
        std::string line,last;
        while (std::getline(log,line)) if (!line.empty()) last=std::move(line);
        if (!last.empty()) std::cerr<<last<<'\n';
        std::cerr<<"Automatic export evidence: "<<evidence<<'\n';
        return failure.code;
    }
    std::optional<Path> best,first_feedback,ground_support;
    try {
        if (!fs::is_regular_file(result/"seam-geometry-additional.csv") ||
            field(read(result/"export-report.json"),"transparent_pixels")!=0)
            throw std::runtime_error("local recovery requires a complete optically calibrated export");
        const auto pair=displaced_pair(result);
        if (!pair) throw std::runtime_error("local recovery requires a uniquely identified pair of displaced views");
        std::size_t best_source=0;
        Proof best_proof;
        for (const auto source:{pair->first,pair->second}) {
            const auto id="motion-"+std::to_string(source);
            const auto direct=root/id;
            const auto moving=std::to_string(source);
            engine.run(id,"render",{baseline.string(),direct.string(),moving,"--blend-grouped-tone"});
            auto chosen=direct;
            auto measurement=proof(direct);
            if (!measurement.preserves && measurement.moved) {
                chosen=root/(id+"-screened");
                engine.run(id+"-screened","render",{baseline.string(),chosen.string(),moving,"--blend-screen",
                                                    (direct/"transitions.csv").string()});
                measurement=proof(chosen);
            }
            if (!measurement.preserves || !measurement.moved ||
                !preserves_encoded_raster(result/"panorama.png",chosen/"panorama.png")) continue;
            if (best && (measurement.moved<best_proof.moved ||
                (measurement.moved==best_proof.moved && measurement.colour>=best_proof.colour))) continue;
            best=chosen;
            best_proof=measurement;
            best_source=source;
            first_feedback=direct/"transitions.csv";
        }
        if (!best) throw std::runtime_error("no reprojection preserved measured geometry and colour");
        decision<<"rotation\tmeasured improvement with no newly failing edges\t"<<best->filename().string()<<'\n';
        if (best_proof.colour) {
            const auto selected=root/"rotation-selected";
            fs::create_directory(selected);
            for (const auto *name:{"panorama.png","seam-geometry.csv","seam-geometry-additional.csv"})
                fs::create_hard_link(*best/name,selected/name);
            const auto remaining=*best/"colour-conflicts.csv",model=root/"floor-fit";
            engine.run("floor-fit","closure",{baseline.string(),remaining.string(),model.string(),"--normalize"});
            const auto h=model/"homography.model.csv";
            const auto floor=[&](std::string_view id,std::string_view mode,const std::optional<Path> &locks={}) {
                const auto dest=root/id;
                std::vector<std::string> args{baseline.string(),dest.string(),std::to_string(best_source),
                    std::string(mode),first_feedback->string(),h.string(),remaining.string(),selected.string()};
                if (locks) args.push_back(locks->string());
                engine.run(id,"render",args);
                return dest;
            };
            const auto initial=floor("ground-inverse","--blend-ground-inverse");
            const auto screened=floor("ground-screened","--blend-ground-inverse",initial/"transitions.csv");
            const auto locks=root/"ground-locks.csv";
            merge_failures(locks,{initial/"transitions.csv",screened/"transitions.csv"});
            const auto hull=floor("ground-hull","--blend-ground-hull",locks);
            const auto complete=root/"ground-complete-locks.csv";
            merge_failures(complete,{locks,hull/"transitions.csv"});
            const auto candidate=floor("ground-cross","--blend-ground-hull-cross",complete);
            const auto tested=proof(candidate);
            if (tested.preserves && tested.colour<best_proof.colour &&
                preserves_encoded_raster(selected/"panorama.png",candidate/"panorama.png")) {
                const auto holdout=root/"ground-holdout";
                engine.run("ground-holdout","closure",{baseline.string(),remaining.string(),holdout.string(),
                    "--closure-hull-cross-strict",h.string(),selected.string(),complete.string()});
                if (locally_supported(candidate,holdout)) {
                    best=candidate;
                    ground_support=holdout;
                    decision<<"ground\tlocal original-tap holdout and rendered comparisons passed\t"
                            <<best->filename().string()<<'\n';
                } else decision<<"ground\tlocal original-tap support insufficient\t"<<best->filename().string()<<'\n';
            }
        }
    } catch (const std::exception &error) {
        decision<<"fallback\t"<<error.what()<<'\t'<<(best?best->filename().string():"baseline/result")<<'\n';
    }
    if (best) {
        publish(root,result,*best,ground_support);
        decision<<"final\texperimental review required\tresult\n";
        std::cout<<"review_required "<<root/"result"/"panorama.png"<<'\n';
    } else std::cout<<"baseline retained "<<result<<'\n';
    decision.close();
    if (!decision) throw std::runtime_error("Could not preserve final selection");
} catch (const std::exception &error) {
    std::cerr<<error.what()<<'\n';
    return 2;
}
