#include "native_probe_io.hpp"
#include "pair_support.hpp"
#include "panorama/native_image_geometry.hpp"
#include "reference_deformed_geometry.hpp"
#include "sha256.hpp"
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>

namespace {
using namespace panorama;
using namespace verification::native_io;
namespace reference=verification::reference_deformation;
std::vector<std::optional<LocalDeformation>> fields(const fs::path &root,std::size_t count) {
    const auto independent=reference::read(root,count);
    std::vector<std::optional<LocalDeformation>> result(count);
    for(std::size_t i=0;i<count;++i)if(independent[i]) {
        LocalDeformation d;d.radius=double(independent[i]->radius);
        for(auto p:independent[i]->centres)d.centres.push_back({double(p[0]),double(p[1])});
        for(auto p:independent[i]->coefficients)d.coefficients.push_back({double(p[0]),double(p[1])});
        require(certify_local_deformation(d),"Refresh measurement field is not certified");result[i]=std::move(d);
    }
    return result;
}
void copy_context(const fs::path &from,const fs::path &to) {
    for(const auto *name:{"deformation-frames.csv","deformation-coefficients.csv","fitting-only.json"})
        if(fs::exists(from/name))fs::copy_file(from/name,to/name);
}
}
int main(int argc,char **argv) {
    try {
        require(argc>=5 && argc<=11,"Usage: panorama_refresh_native_training FROZEN_RUN NEW_OUTPUT EVIDENCE1 EVIDENCE2 ...");
        const fs::path input=fs::canonical(argv[1]),root=fs::weakly_canonical(argv[2]);
        require(!fs::exists(root),"Native training refresh output must be new");
        const auto inputs=csv(input/"inputs.csv",3),models=csv(input/"working/diagnostic-poses.csv",10);
        require(inputs.size()>=2 && inputs.size()<=15 && models.size()==inputs.size(),"Refresh source arrays differ");
        std::vector<RgbImage> images;std::vector<Homography> poses;
        for(std::size_t i=0;i<inputs.size();++i) {
            require(index(inputs[i][0])==i && index(models[i][0])==i && verification::file_sha256(inputs[i][1])==inputs[i][2],"Refresh original photo changed");
            const fs::path path(inputs[i][1]);images.push_back(path.extension()==".ppm"?verification::read_ppm(path):read_rgb8(path));
            const auto working=read_rgb8(input/"working"/("F"+std::to_string(i)+".png"));
            require(working.width==images.back().width && working.height==images.back().height && working.pixels==images.back().pixels,"Refresh refuses a resized working source");
            Homography h{};for(std::size_t k=0;k<9;++k)h[k]=number(models[i][k+1]);
            require(invert_homography(h).has_value(),"Invalid refresh pose");poses.push_back(h);
        }
        struct Region {fs::path context,records;Table rows;};std::vector<Region> regions;
        for(int i=3;i<argc;++i) {
            const auto file=fs::canonical(argv[i]);
            if(fs::is_regular_file(file)) {
                const auto rows=csv(file,13);std::map<std::size_t,Table> groups;
                for(const auto &r:rows) {
                    require(index(r[12])==1,"Refresh needs reproduced original measurements");
                    groups[index(r[0])].push_back({r[1],r[2],r[3],r[4],r[5],r[6],r[7],r[8],r[9],r[10],r[11],"1"});
                }
                for(auto &[id,rows]:groups) {(void)id;regions.push_back({file.parent_path(),file,std::move(rows)});}
            } else regions.push_back({file,file/"local-measured-correspondences.csv",csv(file/"local-measured-correspondences.csv",12)});
        }
        require(regions.size()>=2 && regions.size()<=8,"Refresh region work budget exceeded");
        fs::create_directories(root);
        std::ofstream manifest(root/"regions.csv");manifest<<"region,input,input_sha256,output,training,refreshed,validation\n";
        std::size_t all=0,refreshed=0,validation=0;
        for(std::size_t region=0;region<regions.size();++region) {
            const auto &record=regions[region];auto rows=record.rows;
            require(!rows.empty(),"Empty training refresh region");
            const auto source=index(rows[0][0]),target=index(rows[0][1]);
            require(source<images.size() && target<images.size() && source!=target,"Invalid refresh pair");
            const auto geometry=fields(record.context,images.size());
            const auto *sf=geometry[source]?&*geometry[source]:nullptr,*tf=geometry[target]?&*geometry[target]:nullptr;
            const auto inv=invert_homography(poses[target]);
            const auto h=inv?multiply_homographies(*inv,poses[source]):std::nullopt;
            const auto back=h?invert_homography(*h):std::nullopt;require(h && back,"Singular native refresh pair");
            const auto folder=root/("region-"+std::to_string(region));fs::create_directory(folder);copy_context(record.context,folder);
            std::vector<Point2d> points;std::vector<std::size_t> selected;
            std::size_t train_count=0,val_count=0,changed=0;
            for(std::size_t j=0;j<rows.size();++j) {
                const auto &r=rows[j];require(index(r[0])==source && index(r[1])==target,"Refresh region changed pair identity");
                const bool fit=index(r[10])!=0;
                require(fit==((std::size_t(number(r[3])/32)+std::size_t(number(r[4])/32))%2==0),"Refresh cannot change the frozen spatial split");
                if(fit)++train_count;else ++val_count;
                if(fit && index(r[9])==1 && index(r[11])==3) {selected.push_back(j);points.push_back({number(r[3]),number(r[4])});}
            }
            std::ofstream audit(folder/"native-preference.csv");audit<<std::setprecision(17)<<"query,sx,sy,old_x,old_y,new_x,new_y,updated,roundtrip,best_distance,status\n";
            if(!points.empty()) {
                std::cout<<"Native-window training refresh "<<region+1<<'/'<<regions.size()<<" points "<<points.size()<<std::endl;
                const auto measured=measure_native_border_points(images[source],images[target],*h,points,{},5,{16,false},sf,tf);
                const auto precise=[](double x) {std::ostringstream s;s<<std::setprecision(17)<<x;return s.str();};
                for(std::size_t k=0;k<selected.size();++k) {
                    auto &r=rows[selected[k]];const auto &o=measured[k].point;
                    audit<<r[2]<<','<<r[3]<<','<<r[4]<<','<<r[5]<<','<<r[6]<<','<<o.matched.x<<','<<o.matched.y<<','<<o.match_valid<<','<<o.roundtrip<<','<<o.best_distance<<','<<o.status<<'\n';
                    if(!o.match_valid)continue;
                    const auto desired=project(*back,deform_image_coordinate(tf,images[target].width,images[target].height,o.matched));
                    require(bool(desired),"Native refresh target has no finite source chart coordinate");
                    r[5]=precise(o.matched.x);r[6]=precise(o.matched.y);
                    r[7]=precise((desired->x-number(r[3]))/images[source].width);r[8]=precise((desired->y-number(r[4]))/images[source].height);
                    r[11]="4";++changed;
                }
            }
            finish(audit);
            std::ofstream data(folder/"local-measured-correspondences.csv");data<<"source,target,query,ax,ay,bx,by,du,dv,in_local_support,training,native_query\n";
            for(std::size_t j=0;j<rows.size();++j) {
                if(index(record.rows[j][10])==0)require(rows[j]==record.rows[j],"Native refresh modified a validation record");
                for(std::size_t k=0;k<rows[j].size();++k)data<<(k?",":"")<<rows[j][k];data<<'\n';
            }
            finish(data);
            manifest<<region<<','<<quote(record.records.string())<<','<<verification::file_sha256(record.records)<<','<<quote(folder.string())<<','<<train_count<<','<<changed<<','<<val_count<<'\n';
            all+=rows.size();refreshed+=changed;validation+=val_count;
        }
        finish(manifest);
        std::ofstream summary(root/"verification.json");summary<<"{\"own_cpp_native_window_preference\":true,\"regions\":"<<regions.size()<<",\"records_preserved\":"<<all<<",\"training_records_refreshed\":"<<refreshed<<",\"validation_records_unchanged\":"<<validation<<",\"all_input_records_audited\":true,\"source_query_positions_changed\":false,\"thresholds_changed\":false,\"field_parameters_fitted\":false,\"reference_geometry_loaded\":false,\"candidate_adopted\":false}\n";finish(summary);
        std::cout<<"Native refresh: "<<refreshed<<" training estimates updated; "<<validation<<" validation records unchanged\n";
    } catch(const std::exception &e) {std::cerr<<e.what()<<'\n';return 1;}
}
