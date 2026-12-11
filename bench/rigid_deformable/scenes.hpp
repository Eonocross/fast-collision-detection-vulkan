#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace rigid_deformable {

struct Point { float x, y, z; };
constexpr float pi = 3.14159265358979323846f;

// Closed, welded solid boundaries. Body 0 deforms; every other body is rigid.
// The trajectories are prescribed and independent of detector outputs.
struct Scene {
    std::string name;
    int subdivisions = 0, steps = 0, kind = 0;
    bool reversed = false;
    float radius = 0.0075f;
    std::vector<Point> local;
    std::vector<uint32_t> body, faces;
    std::vector<float> rest;

    std::vector<float> frame(int step) const {
        const float phase = 2.0f * pi * float(step) / float(steps - 1);
        const float gap = 0.0015f + 0.010f * (0.5f - 0.5f * std::cos(phase));
        std::vector<float> p(local.size() * 3);
        Point lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f};
        auto put = [&](size_t i, Point v) { p[3*i]=v.x; p[3*i+1]=v.y; p[3*i+2]=v.z; };
        for (size_t i=0; i<local.size(); ++i) {
            if (body[i] != 0) continue;
            const Point q=local[i];
            Point v;
            if (kind == 2) {
                const float sx=0.85f+0.10f*std::cos(phase), sy=1.0f/std::sqrt(sx);
                v={sx*q.x+0.04f*std::sin(phase)*q.y, sy*q.y, sy*q.z};
            } else {
                const float sx=1.0f+0.04f*std::sin(phase), sz=1.0f/(sx*sx);
                const float cx=std::cos(pi*q.x/0.20f), cy=std::cos(pi*q.y/0.16f);
                const float bump=0.002f*(0.5f+0.5f*std::sin(phase))*cx*cx*cy*cy;
                v={sx*q.x+0.025f*std::sin(phase)*q.y, sx*q.y, sz*q.z+bump};
            }
            // Both analytic deformation maps have positive unit Jacobian.
            put(i,v);
            lo={std::min(lo.x,v.x),std::min(lo.y,v.y),std::min(lo.z,v.z)};
            hi={std::max(hi.x,v.x),std::max(hi.y,v.y),std::max(hi.z,v.z)};
        }
        for (size_t i=0; i<local.size(); ++i) {
            if (body[i] == 0) continue;
            const Point q=local[i];
            Point v;
            if (kind == 2) {
                const float side=body[i]==1 ? -1.0f : 1.0f;
                const float angle=side*0.25f*std::sin(phase), c=std::cos(angle), s=std::sin(angle);
                const float center=side<0 ? lo.x-gap-0.02f : hi.x+gap+0.02f;
                v={q.x+center,c*q.y-s*q.z+side*0.015f*std::sin(phase),s*q.y+c*q.z};
            } else {
                const float tx=0.025f*std::sin(phase), ty=0.015f*std::cos(phase);
                const float angle=kind==1 ? tx/0.04f : 0.20f*std::sin(phase);
                const float c=std::cos(angle), s=std::sin(angle);
                if(kind==1) v={c*q.x+s*q.z+tx,q.y+ty,-s*q.x+c*q.z+hi.z+0.04f+gap};
                else v={c*q.x-s*q.y+tx,s*q.x+c*q.y+ty,q.z+hi.z+0.02f+gap};
            }
            put(i,v);
        }
        return p;
    }
};

inline void appendClosedBody(Scene& sc, int n, uint32_t body, Point half, bool sphere) {
    std::map<std::array<int,3>,uint32_t> vertices;
    auto vertex=[&](std::array<int,3> key) {
        auto it=vertices.find(key);
        if(it!=vertices.end()) return it->second;
        Point q{float(key[0])/n,float(key[1])/n,float(key[2])/n};
        if(sphere) {
            const float inv=1.0f/std::sqrt(q.x*q.x+q.y*q.y+q.z*q.z);
            q={q.x*inv,q.y*inv,q.z*inv};
        }
        q={q.x*half.x,q.y*half.y,q.z*half.z};
        const auto id=uint32_t(sc.local.size());
        sc.local.push_back(q); sc.body.push_back(body); vertices.emplace(key,id);
        return id;
    };
    for(int axis=0;axis<3;++axis) for(int sign : {-1,1}) {
        const int u=(axis+1)%3,v=(axis+2)%3;
        auto at=[&](int i,int j) {
            std::array<int,3> key{}; key[axis]=sign*n; key[u]=2*i-n; key[v]=2*j-n;
            return vertex(key);
        };
        for(int j=0;j<n;++j) for(int i=0;i<n;++i) {
            uint32_t a=at(i,j),b=at(i+1,j),c=at(i+1,j+1),d=at(i,j+1);
            if(sign>0) sc.faces.insert(sc.faces.end(),{a,b,c,a,c,d});
            else sc.faces.insert(sc.faces.end(),{a,c,b,a,d,c});
        }
    }
}

inline std::vector<Scene> makeScenes(int subdivisions,int steps,bool reversed) {
    if(subdivisions<2 || subdivisions>96 || steps<8 || steps>1000)
        throw std::runtime_error("subdivisions must be 2..96 and frames 8..1000");
    std::vector<Scene> scenes;
    for(int kind=0;kind<3;++kind) {
        Scene s; s.kind=kind; s.subdivisions=subdivisions; s.steps=steps; s.reversed=reversed;
        s.name=kind==0 ? "sliding_platen" : kind==1 ? "rolling_sphere" : "squeezing_jaws";
        std::vector<uint32_t> order=kind==2 ? std::vector<uint32_t>{0,1,2} : std::vector<uint32_t>{0,1};
        if(reversed) std::reverse(order.begin(),order.end());
        for(uint32_t b:order) {
            Point h=b==0 ? (kind==2 ? Point{0.08f,0.07f,0.06f} : Point{0.10f,0.08f,0.05f})
                        : (kind==0 ? Point{0.065f,0.055f,0.02f} : kind==1 ? Point{0.04f,0.04f,0.04f} : Point{0.02f,0.08f,0.07f});
            appendClosedBody(s,subdivisions,b,h,kind==1 && b!=0);
        }
        s.rest=s.frame(0); scenes.push_back(std::move(s));
    }
    return scenes;
}

} // namespace rigid_deformable
