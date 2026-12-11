// Prescribed rigid-deformable solid-boundary benchmark for issue #115.
// Uses the frozen exact oracle; no backend, canonical scene or oracle changes.
#include "../../bench/rigid_deformable/scoring.hpp"
#include "fast_collision.h"
#include "fast_collision_cuda.h"
#include <array>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <stdexcept>

namespace rd=rigid_deformable;
using Clock=std::chrono::steady_clock;
static void ck(cudaError_t e) {if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));}
struct Spec {const char* name;FcdBackend backend;uint32_t hash,high;bool fast;};
static const std::array<Spec,5> specs{{
    {"bvh8_exact",FCD_BACKEND_BVH8,2,0,false},
    {"st_knn_s2",FCD_BACKEND_ST_KNN,2,0,false},
    {"st_knn_fast_s6",FCD_BACKEND_ST_KNN,6,0,true},
    {"meshlet_fast",FCD_BACKEND_MESHLET_KNN,2,0,false},
    {"meshlet_high",FCD_BACKEND_MESHLET_KNN,2,1,false}
}};
struct Detector {
    FcdDetector* p=nullptr;
    Detector(const rd::Scene& s,const Spec& spec,uint32_t nv,uint32_t ne) {
        FcdConfig c{};fcd_default_config(spec.backend,s.radius,&c);
        c.hash_stride=spec.hash;c.bvh_stride=1;c.meshlet_high_recall=spec.high;
        c.max_vt_pairs=nv*64u;c.max_ee_pairs=ne*64u;
        p=fcd_create(s.rest.data(),nv,s.faces.data(),uint32_t(s.faces.size()/3),&c);
        if(!p) throw std::runtime_error("fcd_create failed");
        fcd_set_fast_budget(p,spec.fast);
    }
    ~Detector(){if(p)fcd_destroy(p);}
    Detector(const Detector&)=delete;
};
struct DeviceBuffer {
    void* p=nullptr;
    explicit DeviceBuffer(size_t size){ck(cudaMalloc(&p,size));}
    ~DeviceBuffer(){if(p)cudaFree(p);}
    template<class T>T* as(){return static_cast<T*>(p);}
};
struct Stream {
    cudaStream_t value=nullptr;Stream(){ck(cudaStreamCreate(&value));}~Stream(){cudaStreamDestroy(value);}
};
struct Event {
    cudaEvent_t value=nullptr;Event(){ck(cudaEventCreate(&value));}~Event(){cudaEventDestroy(value);}
};
struct Options {
    int n=16,frames=48,qualityRepeats=3,timingRepeats=6,warmups=6,trajectories=5;
    bool reversed=false;
    std::string mode="all",output,scene,revision="unknown";
};
static void common(std::ostream& o,const rd::Scene& s,const fcd::CollisionMesh& m) {
    o<<s.name<<','<<s.subdivisions<<','<<m.vertexCount<<','<<m.faceCount<<','<<m.edgeCount<<','<<s.reversed;
}
static void count(std::ostream& o,rd::Count c){o<<','<<c.hit<<','<<c.slots;}
static void groups(std::ostream& o,const rd::Groups& g,const rd::Set& vt,const rd::Set& ee) {
    count(o,rd::score(g.vtCrit,vt));count(o,rd::score(g.eeCrit,ee));
    count(o,rd::score(g.vtTop,vt));count(o,rd::score(g.eeTop,ee));
}
static void quality(const rd::Scene& s,const fcd::CollisionMesh& m,const Options& opt,std::ostream& out) {
    const uint32_t cv=m.vertexCount*64u,ce=m.edgeCount*64u;
    std::vector<uint32_t> vv(cv),vf(cv),e0(ce),e1(ce);
    std::vector<rd::Gold> gold;std::vector<std::vector<float>> frames;
    for(int t=0;t<s.steps;++t) {frames.push_back(s.frame(t));gold.push_back(rd::evaluate(s,m,frames.back()));}
    uint64_t crossSlots=0;int empty=0;
    for(const auto& g:gold){crossSlots+=g.crossAllVt+g.crossAllEe;empty+=g.crossAllVt+g.crossAllEe==0;}
    if(!crossSlots || !empty)throw std::runtime_error("scene needs both contact and separated frames");
    for(int rep=0;rep<opt.qualityRepeats;++rep) for(size_t turn=0;turn<specs.size();++turn) {
        const auto& spec=specs[(rep+turn)%specs.size()];Detector d(s,spec,m.vertexCount,m.edgeCount);
        for(int t=0;t<s.steps;++t) {
            FcdDetectStats st{};if(fcd_detect(d.p,frames[t].data(),s.radius,vv.data(),vf.data(),e0.data(),e1.data(),&st))throw std::runtime_error("detect failed");
            uint32_t foundV=0,foundE=0;fcd_get_found_counts(d.p,&foundV,&foundE);
            if(st.vt_count>cv || st.ee_count>ce || foundV!=st.vt_count || foundE!=st.ee_count)throw std::runtime_error("pair buffer truncated");
            rd::Set vt,ee;uint64_t invalid=0,nonOracle=0;double maxExcess=0;
            for(uint32_t i=0;i<st.vt_count;++i) {
                uint32_t v=vv[i],f=vf[i];
                if(v>=m.vertexCount || f>=m.faceCount || v==m.faces[3*f] || v==m.faces[3*f+1] || v==m.faces[3*f+2]){++invalid;continue;}
                auto k=rd::oracle::packKey(v,f);vt.insert(k);
                if(!gold[t].validVt.count(k)){++nonOracle;maxExcess=std::max(maxExcess,double(std::sqrt(rd::distance(m,frames[t],v,f,false))-s.radius));}
            }
            for(uint32_t i=0;i<st.ee_count;++i) {
                uint32_t a=std::min(e0[i],e1[i]),b=std::max(e0[i],e1[i]);
                if(a>=m.edgeCount || b>=m.edgeCount || a==b){++invalid;continue;}
                auto a0=m.edges[2*a],a1=m.edges[2*a+1],b0=m.edges[2*b],b1=m.edges[2*b+1];
                if(a0==b0 || a0==b1 || a1==b0 || a1==b1){++invalid;continue;}
                auto k=rd::oracle::packKey(a,b);ee.insert(k);
                if(!gold[t].validEe.count(k)){++nonOracle;maxExcess=std::max(maxExcess,double(std::sqrt(rd::distance(m,frames[t],a,b,true))-s.radius));}
            }
            common(out,s,m);out<<','<<rep<<','<<t<<','<<spec.name;
            groups(out,gold[t].global,vt,ee);groups(out,gold[t].cross,vt,ee);
            count(out,rd::scoreAll(gold[t].crossCritVt,vt));count(out,rd::scoreAll(gold[t].crossCritEe,ee));
            out<<','<<gold[t].crossAllVt<<','<<gold[t].crossAllEe<<','<<invalid<<','<<nonOracle<<','<<maxExcess<<','<<st.vt_count<<','<<st.ee_count<<'\n';
            if(invalid)throw std::runtime_error("malformed output pairs");
        }
        out.flush();std::fprintf(stderr,"quality %s n=%d rep=%d %s complete\n",s.name.c_str(),s.subdivisions,rep,spec.name);
    }
}
static void timing(const rd::Scene& s,const fcd::CollisionMesh& m,const Options& opt,std::ostream& out) {
    std::vector<std::unique_ptr<Detector>> detectors;
    for(const auto& spec:specs)detectors.emplace_back(new Detector(s,spec,m.vertexCount,m.edgeCount));
    const size_t frameSize=m.vertexCount*3u*sizeof(float);
    DeviceBuffer positions(frameSize*s.steps),vv(m.vertexCount*64u*sizeof(uint32_t)),vf(m.vertexCount*64u*sizeof(uint32_t)),
        e0(m.edgeCount*64u*sizeof(uint32_t)),e1(m.edgeCount*64u*sizeof(uint32_t)),counters(2*sizeof(uint32_t));
    for(int t=0;t<s.steps;++t){auto p=s.frame(t);ck(cudaMemcpy(positions.as<float>()+size_t(t)*m.vertexCount*3,p.data(),frameSize,cudaMemcpyHostToDevice));}
    Stream stream;Event start,end;
    auto step=[&](size_t backend,int t) {
        if(fcd_cuda_encode_detect(detectors[backend]->p,positions.as<float>()+size_t(t)*m.vertexCount*3,s.radius,
            vv.as<uint32_t>(),vf.as<uint32_t>(),e0.as<uint32_t>(),e1.as<uint32_t>(),counters.as<uint32_t>(),
            m.vertexCount*64u,m.edgeCount*64u,stream.value)<0)throw std::runtime_error("encode failed");
    };
    for(int w=0;w<opt.warmups;++w)for(size_t b=0;b<specs.size();++b) {
        fcd_reset(detectors[b]->p);ck(cudaDeviceSynchronize());
        for(int t=0;t<s.steps;++t)step(b,t);ck(cudaStreamSynchronize(stream.value));
    }
    for(int rep=0;rep<opt.timingRepeats;++rep)for(size_t turn=0;turn<specs.size();++turn) {
        const size_t b=(rep%2 ? specs.size()-1-turn : turn);
        double total=0;
        for(int trial=0;trial<opt.trajectories;++trial) {
            fcd_reset(detectors[b]->p);ck(cudaDeviceSynchronize());
            for(int t=0;t<5;++t)step(b,t);
            ck(cudaEventRecord(start.value,stream.value));
            for(int t=5;t<s.steps;++t)step(b,t);
            ck(cudaEventRecord(end.value,stream.value));ck(cudaEventSynchronize(end.value));
            float ms=0;ck(cudaEventElapsedTime(&ms,start.value,end.value));total+=ms;
            uint32_t found[2]{};ck(cudaMemcpy(found,counters.p,sizeof(found),cudaMemcpyDeviceToHost));
            if(found[0]>m.vertexCount*64u || found[1]>m.edgeCount*64u)throw std::runtime_error("timing capacity exceeded");
        }
        common(out,s,m);out<<','<<rep<<','<<turn<<','<<specs[b].name<<','<<total/(opt.trajectories*(s.steps-5))<<'\n';out.flush();
    }
    std::fprintf(stderr,"timing %s n=%d complete\n",s.name.c_str(),s.subdivisions);
}
static std::ofstream create(const std::string& path) {
    if(std::filesystem::exists(path))throw std::runtime_error("output exists: "+path);
    std::ofstream out(path);if(!out)throw std::runtime_error("cannot create "+path);out<<std::setprecision(10);return out;
}
int main(int argc,char** argv) {
    try {
        Options o;
        for(int i=1;i<argc;++i) {
            std::string a=argv[i];if(a=="--reverse-bodies"){o.reversed=true;continue;}
            if(a=="--help"){std::puts("--output PREFIX [--mode all|quality|timing] [--subdivisions 16] [--frames 48] [--quality-repeats 3] [--timing-repeats 6] [--warmups 6] [--trajectories 5] [--reverse-bodies] [--scene NAME] [--revision SHA]");return 0;}
            if(i+1>=argc)throw std::runtime_error("missing option value");std::string v=argv[++i];
            if(a=="--output")o.output=v;else if(a=="--mode")o.mode=v;else if(a=="--scene")o.scene=v;else if(a=="--revision")o.revision=v;
            else if(a=="--subdivisions")o.n=std::stoi(v);else if(a=="--frames")o.frames=std::stoi(v);
            else if(a=="--quality-repeats")o.qualityRepeats=std::stoi(v);else if(a=="--timing-repeats")o.timingRepeats=std::stoi(v);
            else if(a=="--warmups")o.warmups=std::stoi(v);else if(a=="--trajectories")o.trajectories=std::stoi(v);
            else throw std::runtime_error("unknown option: "+a);
        }
        if(o.output.empty() || (o.mode!="quality"&&o.mode!="timing"&&o.mode!="all") || o.qualityRepeats<1 || o.timingRepeats<1 || o.warmups<1 || o.trajectories<1)throw std::runtime_error("invalid options; use --help");
        auto scenes=rd::makeScenes(o.n,o.frames,o.reversed);
        if(!o.scene.empty()){scenes.erase(std::remove_if(scenes.begin(),scenes.end(),[&](const auto& s){return s.name!=o.scene;}),scenes.end());if(scenes.empty())throw std::runtime_error("unknown scene");}
        int device=0,driver=0,runtime=0;ck(cudaGetDevice(&device));ck(cudaDriverGetVersion(&driver));ck(cudaRuntimeGetVersion(&runtime));cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,device));
        auto meta=create(o.output+"-metadata.json");
        meta<<"{\"revision\":\""<<o.revision<<"\",\"gpu\":\""<<prop.name<<"\",\"driver\":"<<driver<<",\"runtime\":"<<runtime<<",\"subdivisions\":"<<o.n<<",\"frames\":"<<o.frames<<",\"reverse_bodies\":"<<o.reversed<<",\"quality_repeats\":"<<o.qualityRepeats<<",\"timing_repeats\":"<<o.timingRepeats<<",\"warmups\":"<<o.warmups<<",\"trajectories\":"<<o.trajectories<<",\"capacity_per_query\":64,\"query_radius\":0.0075,\"score_k\":4}\n";
        std::ofstream q,t;
        if(o.mode!="timing") {
            q=create(o.output+"-quality.csv");q<<"scene,n,vertices,faces,edges,reversed,repeat,frame,backend";
            for(const char* scope:{"global","cross"})for(const char* metric:{"vt_crit","ee_crit","vt_top4","ee_top4"})q<<','<<scope<<'_'<<metric<<"_hit,"<<scope<<'_'<<metric<<"_slots";
            q<<",cross_all_crit_vt_hit,cross_all_crit_vt_slots,cross_all_crit_ee_hit,cross_all_crit_ee_slots,cross_all_vt,cross_all_ee,invalid,nonoracle,max_excess_m,vt_count,ee_count\n";
        }
        if(o.mode!="quality"){t=create(o.output+"-timing.csv");t<<"scene,n,vertices,faces,edges,reversed,repeat,order,backend,gpu_ms\n";}
        for(const auto& s:scenes) {
            fcd::CollisionMesh m(s.rest.data(),uint32_t(s.body.size()),s.faces.data(),uint32_t(s.faces.size()/3));
            if(o.mode!="timing")quality(s,m,o,q);
            if(o.mode!="quality")timing(s,m,o,t);
        }
        std::puts("PASS: benchmark completed without malformed pairs or truncated buffers (recall is reported, not thresholded)");return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
}
