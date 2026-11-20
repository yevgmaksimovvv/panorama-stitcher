#include "native_probe_io.hpp"
#include "mesh_fixture.hpp"
#include "reference_source_mesh.hpp"
#include <iomanip>
#include <iostream>

// Source meshes are imported with their ordinary constructor/certificate.
// The continuous RBF/lens forward map and bilinear forward/inverse below do
// not call production geometry, lens, deformation, inverse or native matcher.
using namespace verification::native_io;
namespace oracle=verification::mesh_oracle;
namespace {
using P=oracle::P;using R=long double;
struct Source{std::size_t width=0,height=0;R beta=0;std::array<R,9> h{};};
struct Kernel{R radius=0,x=0,y=0,dx=0,dy=0;};
P continuous(const Source&s,std::span<const Kernel> kernels,P p) {
    const P unit{(p[0]+.5L)/s.width,(p[1]+.5L)/s.height};P d{};
    for(const auto&k:kernels){const auto r=std::hypot(unit[0]-k.x,unit[1]-k.y)/k.radius;
        if(r<1){const auto w=std::pow(1-r,4)*(1+4*r);d[0]+=w*k.dx;d[1]+=w*k.dy;}}
    p[0]+=s.width*d[0];p[1]+=s.height*d[1];
    const R cx=(s.width-1)/2.L,cy=(s.height-1)/2.L,r2=(R(s.width)*s.width+R(s.height)*s.height)/4;
    const auto x=p[0]-cx,y=p[1]-cy,denominator=1+s.beta*(x*x+y*y)/r2;
    p={cx+x/denominator,cy+y/denominator};const auto&h=s.h;const auto z=h[6]*p[0]+h[7]*p[1]+h[8];
    require(denominator>0&&z!=0,"Independent local source chart is undefined");
    return {(h[0]*p[0]+h[1]*p[1]+h[2])/z,(h[3]*p[0]+h[4]*p[1]+h[5])/z};
}
P bilinear(const panorama::ForwardSourceMesh&m,P p) {
    const auto&d=m.domain();const R u=(p[0]+.5L)/m.width()*(d.columns-1),v=(p[1]+.5L)/m.height()*(d.rows-1);
    require(u>=0&&v>=0&&u<=d.columns-1&&v<=d.rows-1,"Independent native source point is outside mesh domain");
    const auto x=std::min(d.columns-2,std::size_t(u)),y=std::min(d.rows-2,std::size_t(v));
    const auto a=u-x,b=v-y;const auto nodes=m.vertices();P out{};
    for(unsigned yy=0;yy<2;++yy)for(unsigned xx=0;xx<2;++xx){const auto q=nodes[(y+yy)*d.columns+x+xx];const auto w=(xx?a:1-a)*(yy?b:1-b);out[0]+=w*q.x;out[1]+=w*q.y;}
    return out;
}
std::array<R,4> continuous_jacobian(const Source &s,std::span<const Kernel> k,P p) {
    // Independent long-double central differences, no production derivative.
    constexpr R h=.001L;std::array<R,4> j{};
    for(unsigned axis=0;axis<2;++axis){auto low=p,high=p;low[axis]-=h;high[axis]+=h;
        const auto a=continuous(s,k,low),b=continuous(s,k,high);
        for(unsigned output=0;output<2;++output)j[2*output+axis]=(b[output]-a[output])/(2*h);}
    return j;
}
}
int main(int argc,char**argv){try{
    require(argc==3,"Supply ordinary scene review folder and NEW independent geometry JSON");
    const auto root=fs::canonical(argv[1]),output=fs::weakly_canonical(argv[2]);require(!fs::exists(output),"Local geometry proof must be new");
    const auto local=root/"local-refinement";
    const auto global_root=fs::exists(root/"global-native-audit")?root/"global-native-audit":root/"native-audit";
    const auto native_root=fs::exists(local/"native-audit")?local/"native-audit":root/"native-audit";
    const auto models=csv(global_root/"source-projective-lenses.csv",19),fields=csv(local/"fields.csv",7),
        config=csv(native_root/"config.csv",15),pairs=csv(native_root/"pairs.csv",17);
    constexpr std::uintmax_t maximum_local_vertex_csv = 15 * 8192 * 96;
    const auto meshes=verification::source_mesh_fixture(local/"meshes", maximum_local_vertex_csv);
    for (const auto &mesh : meshes)
        require(mesh.vertices().size() <= 8192, "Local source mesh exceeded the original vertex budget");
    require(models.size()==meshes.size()&&config.size()==1,"Local geometric source dimensions differ");
    std::vector<Source> sources;std::vector<std::vector<Kernel>> kernels(models.size());
    for(std::size_t f=0;f<models.size();++f){const auto&r=models[f];Source s;s.width=index(r[2]);s.height=index(r[3]);s.beta=number(r[4]);for(unsigned k=0;k<9;++k)s.h[k]=number(r[k+6]);
        require(index(r[0])==f&&meshes[f].width()==s.width&&meshes[f].height()==s.height,"Local source frame identity changed");sources.push_back(s);}
    for(const auto&r:fields){const auto f=index(r[0]);require(f<kernels.size()&&index(r[1])==kernels[f].size(),"Local kernel identity changed");kernels[f].push_back({number(r[2]),number(r[3]),number(r[4]),number(r[5]),number(r[6])});}
    std::size_t vertices=0;R maximum_vertex_error=0;
    std::vector<oracle::Map> inverse;for(const auto&m:meshes)inverse.emplace_back(m);
    for(std::size_t f=0;f<meshes.size();++f){const auto&m=meshes[f];const auto&d=m.domain();const auto nodes=m.vertices();
        for(std::size_t y=0;y<d.rows;++y)for(std::size_t x=0;x<d.columns;++x){const P p{-.5L+R(m.width())*x/(d.columns-1),-.5L+R(m.height())*y/(d.rows-1)};
            const auto expected=continuous(sources[f],kernels[f],p);const auto actual=nodes[y*d.columns+x];
            maximum_vertex_error=std::max(maximum_vertex_error,std::hypot(expected[0]-actual.x,expected[1]-actual.y));++vertices;}}
    require(maximum_vertex_error<1e-7L,"Saved mesh vertices do not implement the declared native-field/lens/H order");
    const auto columns=index(config[0][0]),rows=index(config[0][1]),cells=columns*rows;
    require(columns&&rows&&cells<=1024,"Invalid local native audit grid");
    std::ifstream ledger(native_root/"observations.csv");std::string line;require(bool(std::getline(ledger,line))&&row(line).size()==26,"Local native audit schema changed");
    std::size_t planned=0,eligible=0,matched=0;R maximum_prediction=0,maximum_drift=0;
    while(std::getline(ledger,line)){const auto r=row(line);require(r.size()==26,"Malformed local native observation");const auto pair=planned/(2*cells),direction=(planned%(2*cells))/cells;
        require(pair<pairs.size()&&index(r[0])==pair&&index(r[1])==direction&&index(r[2])==planned%cells&&
            index(r[3])==index(pairs[pair][1+direction])&&index(r[4])==index(pairs[pair][2-direction]),"Local native source query was lost, duplicated or reordered");++planned;
        if(!index(r[23]))continue;++eligible;const auto a=index(r[3]),b=index(r[4]);const P p{number(r[5]),number(r[6])};
        const auto predicted=inverse[b].inverse(bilinear(meshes[a],p));require(predicted.has_value(),"Independent local inverse lost an eligible target");
        maximum_prediction=std::max(maximum_prediction,std::hypot((*predicted)[0]-number(r[7]),(*predicted)[1]-number(r[8])));
        if(index(r[24])){++matched;const P q{number(r[9]),number(r[10])};const auto back=inverse[a].inverse(bilinear(meshes[b],q));
            require(back.has_value(),"Independent local inverse lost a measured return");
            const auto forward=std::hypot((*predicted)[0]-q[0],(*predicted)[1]-q[1]),
                backward=std::hypot((*back)[0]-number(r[11]),(*back)[1]-number(r[12]));
            maximum_drift=std::max({maximum_drift,std::abs(forward-number(r[20])),std::abs(backward-number(r[21])),
                std::abs(std::max(forward,backward)-number(r[22])),std::abs(std::hypot(number(r[11])-p[0],number(r[12])-p[1])-number(r[19]))});
        }
    }
    require(!ledger.bad()&&planned==pairs.size()*2*cells&&eligible&&matched&&maximum_prediction<1e-7L&&maximum_drift<1e-7L,
        "Stored local native predictions/drifts differ from independent bilinear geometry");
    std::size_t corrections=0;R maximum_constraint=0,maximum_correction_decrease=0;
    if(fs::exists(local/"corrected-fitting-points.csv")) {
        const auto fitted=csv(local/"fitting.csv",7),corrected=csv(local/"corrected-fitting-points.csv",6);
        require(fitted.size()==corrected.size(),"Optimal correction lost a fitting row");
        for(std::size_t i=0;i<fitted.size();++i) {
            const auto &f=fitted[i],&c=corrected[i];const auto a=index(f[0]),b=index(f[1]);
            require(a<sources.size()&&b<sources.size()&&index(c[0])==i&&index(c[5])==0,
                "Latent correction replaced/reordered a measured correspondence");
            const P p{number(c[1]),number(c[2])},q{number(c[3]),number(c[4])};
            const auto wp=continuous(sources[a],kernels[a],p),wq=continuous(sources[b],kernels[b],q);
            maximum_constraint=std::max(maximum_constraint,std::hypot(wp[0]-wq[0],wp[1]-wq[1]));
            const auto s=continuous_jacobian(sources[a],kernels[a],p),t=continuous_jacobian(sources[b],kernels[b],q);
            const auto det=t[0]*t[3]-t[1]*t[2];require(det>0,"Independent latent target derivative is singular/reflected");
            const std::array<R,4> j{(t[3]*s[0]-t[1]*s[2])/det,(t[3]*s[1]-t[1]*s[3])/det,
                (-t[2]*s[0]+t[0]*s[2])/det,(-t[2]*s[1]+t[0]*s[3])/det};
            const auto rx=q[0]-number(f[4]),ry=q[1]-number(f[5]),
                gx=p[0]-number(f[2])+j[0]*rx+j[2]*ry,gy=p[1]-number(f[3])+j[1]*rx+j[3]*ry,
                xx=1+j[0]*j[0]+j[2]*j[2],xy=j[0]*j[1]+j[2]*j[3],yy=1+j[1]*j[1]+j[3]*j[3],
                denominator=xx*yy-xy*xy;
            maximum_correction_decrease=std::max(maximum_correction_decrease,
                (yy*gx*gx-2*xy*gx*gy+xx*gy*gy)/denominator);++corrections;
        }
        std::ifstream meta(local/"metrics.json");const std::string json{std::istreambuf_iterator<char>(meta),{}};
        const std::string key="\"maximum_correction_objective_resolution\":";const auto start=json.find(key);
        require(start!=std::string::npos&&json.find(key,start+1)==std::string::npos,"Missing/duplicated point-solve numerical resolution");
        const auto resolution=std::stod(json.substr(start+key.size()));
        require(std::isfinite(resolution)&&resolution>=0&&resolution<1e-5&&maximum_constraint<1e-6L&&
            maximum_correction_decrease<=16*resolution+1e-12L,
            "Latent fitting corrections violate the continuous source geometry or numerical stationarity");
    }
    std::ofstream proof(output);proof<<std::setprecision(17)<<"{\"verified\":true,\"all_source_mesh_vertices\":"<<vertices<<",\"all_planned_rows_read\":"<<planned
        <<",\"all_eligible_predictions\":"<<eligible<<",\"all_matched_drifts\":"<<matched<<",\"maximum_continuous_node_difference_px\":"<<double(maximum_vertex_error)
        <<",\"maximum_prediction_difference_px\":"<<double(maximum_prediction)<<",\"maximum_drift_difference_px\":"<<double(maximum_drift)
        <<",\"all_latent_fitting_pairs_checked\":"<<corrections<<",\"maximum_latent_common_chart_difference\":"<<double(maximum_constraint)
        <<",\"maximum_latent_predicted_decrease_px2\":"<<double(maximum_correction_decrease)
        <<",\"production_coordinate_or_inverse_calls\":false,\"inverse_by_independent_quadratic_solution\":true,\"independent_whole_mesh_certificate_claimed\":false,\"patch_costs_recomputed\":false,\"panorama_permitted\":false}\n";finish(proof);
    std::cout<<"Independent local geometry: vertices "<<vertices<<" / predictions "<<eligible<<" / max "<<double(maximum_prediction)<<" px\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
