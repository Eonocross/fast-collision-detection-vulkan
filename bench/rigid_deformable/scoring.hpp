#pragma once

#include "scenes.hpp"
#include "../../cuda/bench/oracle.hpp"

namespace rigid_deformable {
using fcd_bench::TieGroup;
using Set=std::unordered_set<uint64_t>;
namespace oracle=fcd_bench::oracle;

struct Groups { std::vector<TieGroup> vtTop,vtCrit,eeTop,eeCrit; };
struct Gold {
    Groups global,cross;
    Set validVt,validEe,crossCritVt,crossCritEe;
    size_t crossAllVt=0,crossAllEe=0;
};
struct Count { uint64_t hit=0,slots=0; };
inline Count score(const std::vector<TieGroup>& groups,const Set& emitted) {
    Count r;
    for(const auto& g:groups) {
        r.slots+=g.slots;
        int hit=0;
        for(auto key:g.members) if(emitted.count(key) && ++hit==g.slots) break;
        r.hit+=hit;
    }
    return r;
}
inline Count scoreAll(const Set& required,const Set& emitted) {
    Count r{0,required.size()}; for(auto key:required) r.hit+=emitted.count(key); return r;
}
inline bool crossVt(const Scene& s,const fcd::CollisionMesh& m,uint32_t v,uint32_t f) {
    return s.body[v]!=s.body[m.faces[3*f]];
}
inline bool crossEe(const Scene& s,const fcd::CollisionMesh& m,uint32_t a,uint32_t b) {
    return s.body[m.edges[2*a]]!=s.body[m.edges[2*b]];
}
inline float distance(const fcd::CollisionMesh& m,const std::vector<float>& p,uint32_t a,uint32_t b,bool ee) {
    using oracle::readV3;
    if(ee) return oracle::edgeDistSq(readV3(p,m.edges[2*a]),readV3(p,m.edges[2*a+1]),readV3(p,m.edges[2*b]),readV3(p,m.edges[2*b+1]));
    return oracle::triDistSq(readV3(p,m.faces[3*b]),readV3(p,m.faces[3*b+1]),readV3(p,m.faces[3*b+2]),readV3(p,a));
}
inline void rank(const Scene& s,const fcd::CollisionMesh& m,const std::vector<float>& p,const Set& all,bool ee,Gold& gold) {
    std::vector<std::vector<std::pair<float,uint32_t>>> hits(ee ? m.edgeCount : m.vertexCount);
    for(auto key:all) {
        const uint32_t a=uint32_t(key>>32),b=uint32_t(key);
        hits[a].emplace_back(distance(m,p,a,b,ee),b);
    }
    const float crit=0.25f*s.radius*s.radius;
    for(uint32_t a=0;a<hits.size();++a) {
        auto& h=hits[a];
        std::sort(h.begin(),h.end(),[](auto x,auto y){return x.first!=y.first ? x.first<y.first : x.second<y.second;});
        oracle::appendTieGroups(a,h,std::min(4,int(h.size())),crit,ee?gold.global.eeTop:gold.global.vtTop,ee?gold.global.eeCrit:gold.global.vtCrit);
        h.erase(std::remove_if(h.begin(),h.end(),[&](auto x){return !(ee?crossEe(s,m,a,x.second):crossVt(s,m,a,x.second));}),h.end());
        (ee?gold.crossAllEe:gold.crossAllVt)+=h.size();
        for(auto x:h) if(x.first<crit) (ee?gold.crossCritEe:gold.crossCritVt).insert(oracle::packKey(a,x.second));
        oracle::appendTieGroups(a,h,std::min(4,int(h.size())),crit,ee?gold.cross.eeTop:gold.cross.vtTop,ee?gold.cross.eeCrit:gold.cross.vtCrit);
    }
}
inline Gold evaluate(const Scene& s,const fcd::CollisionMesh& m,const std::vector<float>& p) {
    // Request every in-radius partner from the unchanged oracle, then filter by
    // body BEFORE ranking cross-body Top-4. Filtering global Top-4 afterwards
    // would hide contact starvation by same-body partners.
    auto all=oracle::evaluate(m,p,s.radius,int(std::max(m.faceCount,m.edgeCount)));
    Gold gold;
    gold.validVt=std::move(all.vtTopK); gold.validEe=std::move(all.eeTopK);
    rank(s,m,p,gold.validVt,false,gold); rank(s,m,p,gold.validEe,true,gold);
    return gold;
}
} // namespace rigid_deformable
