// Failure-mode characterization for Paper RFC #115 §2 (Limitations & Failure Boundary).
//
// Standalone harness: it builds its own meshes and trajectories, runs every backend through the
// public C API, and grades every step against the same frozen CPU spatial-hash oracle that
// `fcd-bench-cuda` uses (cuda/bench/oracle.hpp). It deliberately does not touch the Suite v3
// scoreboard, the shared scene header, or any kernel.
//
// Experiments
//   teleport  Discontinuous frame: one layer jumps at step T (in-plane slide by J, or a flip to
//             the far side of the other layer). Reports per-step critical and Top-4 recall around
//             the jump, the pairs the oracle excludes, and what `fcd_reset` buys.
//   pole      High-valence pole sheets (center valence 6..48) at r/h = 0.73 and r/h = 2.
//   sliver    Anisotropic sheets (aspect 1..16) at the same two radii.
//   setup     Cost of the documented topology-change fallback (`fcd_create`) against one detect.
//
// Build & run: scripts/run_failure_modes.sh [--only teleport,pole,sliver,setup]

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <unordered_set>
#include <vector>

#include "fast_collision.h"
#include "fast_collision_cuda.h"
#include "../src/collision_mesh.hpp"
#include "oracle.hpp"

using namespace fcd_bench;

namespace {

// ---------------------------------------------------------------------------------------
// Scoring (single-step variant of the scoreboard's 3-substep window recall)
// ---------------------------------------------------------------------------------------

double recallOf(const std::vector<TieGroup>& groups, const std::unordered_set<uint64_t>& set) {
    int slots = 0, hit = 0;
    for (const TieGroup& g : groups) {
        slots += g.slots;
        int found = 0;
        for (uint64_t key : g.members) {
            if (set.find(key) != set.end()) ++found;
            if (found == g.slots) break;
        }
        hit += found;
    }
    return slots == 0 ? 1.0 : static_cast<double>(hit) / static_cast<double>(slots);
}

struct StepScore {
    double vtCrit = 1.0, eeCrit = 1.0, vtTop = 1.0, eeTop = 1.0;
    uint32_t vtPairs = 0, eePairs = 0;
    uint32_t stale = 0;    // emitted pairs the oracle excludes (distance >= r at this frame)
    double maxStaleExcess = 0.0;  // largest (distance - r) over those pairs, in meters
    uint32_t invalid = 0;  // out-of-range ids, or a pair that shares a vertex
    uint32_t dropped = 0;  // pairs found but not written (capacity)
    double gpuMs = 0.0;
};

struct BackendSpec {
    std::string label;
    FcdBackend backend;
    uint32_t hashStride = 2;
    uint32_t bvhStride = 1;
    uint32_t meshletHigh = 0;
    bool fast = false;
    bool resetOnJump = false;  // call fcd_reset() on the jump step
};

// ---------------------------------------------------------------------------------------
// Mesh builders
// ---------------------------------------------------------------------------------------

void appendGrid(std::vector<float>& pos, std::vector<uint32_t>& faces,
                int nx, int nz, float dx, float dz, float y) {
    const uint32_t base = static_cast<uint32_t>(pos.size() / 3);
    for (int j = 0; j < nz; ++j) {
        for (int i = 0; i < nx; ++i) {
            pos.push_back((static_cast<float>(i) - 0.5f * static_cast<float>(nx - 1)) * dx);
            pos.push_back(y);
            pos.push_back((static_cast<float>(j) - 0.5f * static_cast<float>(nz - 1)) * dz);
        }
    }
    for (int j = 0; j < nz - 1; ++j) {
        for (int i = 0; i < nx - 1; ++i) {
            const uint32_t a = base + static_cast<uint32_t>(j * nx + i);
            const uint32_t b = a + 1u;
            const uint32_t c = a + static_cast<uint32_t>(nx);
            const uint32_t d = c + 1u;
            faces.insert(faces.end(), {a, c, b, b, c, d});
        }
    }
}

// Fan sheet whose center vertex has valence `spokes`. Ring 1 sits at radius spokes*h/(2*pi) so its
// ring edges are ~h; the spokes are then spokes*h/(2*pi) long, i.e. a valence-Delta pole cannot be
// built without slivers (aspect ~ Delta / 2pi). Further rings step outward by h.
void appendPole(std::vector<float>& pos, std::vector<uint32_t>& faces,
                int spokes, int rings, float h, float y) {
    const uint32_t base = static_cast<uint32_t>(pos.size() / 3);
    const float twoPi = 6.283185307179586f;
    const float r1 = static_cast<float>(spokes) * h / twoPi;
    pos.push_back(0.0f);
    pos.push_back(y);
    pos.push_back(0.0f);
    for (int k = 1; k <= rings; ++k) {
        const float radius = r1 + static_cast<float>(k - 1) * h;
        for (int i = 0; i < spokes; ++i) {
            const float ang = twoPi * static_cast<float>(i) / static_cast<float>(spokes);
            pos.push_back(radius * std::cos(ang));
            pos.push_back(y);
            pos.push_back(radius * std::sin(ang));
        }
    }
    auto ring = [&](int k, int i) {
        return base + 1u + static_cast<uint32_t>((k - 1) * spokes + (i % spokes));
    };
    for (int i = 0; i < spokes; ++i) {
        faces.insert(faces.end(), {base, ring(1, i), ring(1, i + 1)});
    }
    for (int k = 1; k < rings; ++k) {
        for (int i = 0; i < spokes; ++i) {
            const uint32_t a = ring(k, i), b = ring(k, i + 1);
            const uint32_t c = ring(k + 1, i), d = ring(k + 1, i + 1);
            faces.insert(faces.end(), {a, c, b, b, c, d});
        }
    }
}

struct MeshStats {
    uint32_t maxValence = 0;
    double maxAspect = 0.0;   // longest edge / altitude to it
    double minAngleDeg = 180.0;
    double avgEdge = 0.0;
};

MeshStats meshStats(const fcd::CollisionMesh& mesh) {
    MeshStats st;
    std::vector<std::vector<uint32_t>> adj(mesh.vertexCount);
    auto link = [&](uint32_t a, uint32_t b) {
        if (std::find(adj[a].begin(), adj[a].end(), b) == adj[a].end()) adj[a].push_back(b);
        if (std::find(adj[b].begin(), adj[b].end(), a) == adj[b].end()) adj[b].push_back(a);
    };
    for (uint32_t f = 0; f < mesh.faceCount; ++f) {
        const uint32_t v[3] = {mesh.faces[f * 3 + 0], mesh.faces[f * 3 + 1], mesh.faces[f * 3 + 2]};
        link(v[0], v[1]);
        link(v[1], v[2]);
        link(v[2], v[0]);
    }
    for (const auto& n : adj) st.maxValence = std::max(st.maxValence, static_cast<uint32_t>(n.size()));

    auto p = [&](uint32_t v) {
        const size_t o = static_cast<size_t>(v) * 3;
        return std::array<double, 3>{mesh.restPositions[o], mesh.restPositions[o + 1], mesh.restPositions[o + 2]};
    };
    for (uint32_t f = 0; f < mesh.faceCount; ++f) {
        const auto a = p(mesh.faces[f * 3 + 0]);
        const auto b = p(mesh.faces[f * 3 + 1]);
        const auto c = p(mesh.faces[f * 3 + 2]);
        auto sub = [](const std::array<double, 3>& u, const std::array<double, 3>& w) {
            return std::array<double, 3>{u[0] - w[0], u[1] - w[1], u[2] - w[2]};
        };
        auto dot = [](const std::array<double, 3>& u, const std::array<double, 3>& w) {
            return u[0] * w[0] + u[1] * w[1] + u[2] * w[2];
        };
        auto cross = [](const std::array<double, 3>& u, const std::array<double, 3>& w) {
            return std::array<double, 3>{u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
        };
        const auto ab = sub(b, a), ac = sub(c, a), bc = sub(c, b);
        const double lab = std::sqrt(dot(ab, ab)), lac = std::sqrt(dot(ac, ac)), lbc = std::sqrt(dot(bc, bc));
        const auto n = cross(ab, ac);
        const double area2 = std::sqrt(dot(n, n));  // 2 * area
        const double longest = std::max({lab, lac, lbc});
        if (area2 > 0.0) st.maxAspect = std::max(st.maxAspect, longest * longest / area2);
        auto angle = [](double x, double y, double z) {  // angle opposite z
            const double c = (x * x + y * y - z * z) / (2.0 * x * y);
            return std::acos(std::clamp(c, -1.0, 1.0)) * 57.29577951308232;
        };
        if (lab > 0 && lac > 0) st.minAngleDeg = std::min(st.minAngleDeg, angle(lab, lac, lbc));
        if (lab > 0 && lbc > 0) st.minAngleDeg = std::min(st.minAngleDeg, angle(lab, lbc, lac));
        if (lac > 0 && lbc > 0) st.minAngleDeg = std::min(st.minAngleDeg, angle(lac, lbc, lab));
    }
    st.avgEdge = mesh.avgEdgeLen;
    return st;
}

// ---------------------------------------------------------------------------------------
// Scenes
// ---------------------------------------------------------------------------------------

struct Scene {
    std::string name;
    std::vector<float> rest;
    std::vector<uint32_t> faces;
    uint32_t layerA = 0;  // vertices of the layer that teleports
    float radius = 0.0075f;
    int steps = 24;
    int jumpStep = -1;
    std::function<std::vector<float>(int)> frame;
};

constexpr float kH = 0.4f / 39.0f;  // short edge length used by every scene (~10.26 mm)
constexpr float kR = 0.0075f;       // query radius; r/h ~ 0.73

// Two rigid sheets closing on each other; layer A drifts in x so the contact set keeps changing.
// `slide` moves layer A in x by that many radii on the jump step; `flip` mirrors it to the far
// side of layer B (same distance, opposite side) and shifts it by 3h so no pair survives.
Scene makeTeleportScene(const std::string& name, float slideRadii, bool flip, int jumpStep) {
    Scene sc;
    sc.name = name;
    sc.radius = kR;
    sc.steps = 24;
    sc.jumpStep = jumpStep;
    // The sheets close from 10 mm to 1.5 mm within the first 8 steps and then hold, so both
    // before and after the jump (step 12) every vertex/edge has critical partners (< 0.5 r).
    const float gap0 = 0.010f, gap1 = 0.0015f;
    appendGrid(sc.rest, sc.faces, 40, 40, kH, kH, 0.0f);
    sc.layerA = static_cast<uint32_t>(sc.rest.size() / 3);
    appendGrid(sc.rest, sc.faces, 40, 40, kH, kH, gap0);
    const std::vector<float> rest = sc.rest;
    const uint32_t layerA = sc.layerA;
    sc.frame = [rest, layerA, gap0, gap1, slideRadii, flip, jumpStep](int step) {
        std::vector<float> p = rest;
        const float gap = std::max(gap1, gap0 - 0.0012f * static_cast<float>(step));
        const float drift = 0.0003f * static_cast<float>(step);
        for (size_t v = 0; v < rest.size() / 3; ++v) {
            const bool isA = v < layerA;
            float x = rest[v * 3 + 0] + (isA ? drift : 0.0f);
            float y = isA ? rest[v * 3 + 1] : gap;
            if (isA && step >= jumpStep) {
                x += slideRadii * kR + (flip ? 3.0f * kH : 0.0f);
                if (flip) y = 2.0f * gap - rest[v * 3 + 1];
            }
            p[v * 3 + 0] = x;
            p[v * 3 + 1] = y;
        }
        return p;
    };
    return sc;
}

// Pole sheet (layer A) under a regular sheet (layer B), same r/h for every valence.
Scene makePoleScene(int spokes, float radius) {
    Scene sc;
    sc.name = "pole D=" + std::to_string(spokes) + ", r/h=" + std::to_string(static_cast<int>(std::lround(radius / kH * 100.0f))) + "%";
    sc.radius = radius;
    sc.steps = 20;
    appendPole(sc.rest, sc.faces, spokes, 8, kH, 0.0f);
    sc.layerA = static_cast<uint32_t>(sc.rest.size() / 3);
    appendGrid(sc.rest, sc.faces, 24, 24, kH, kH, 0.010f);
    const std::vector<float> rest = sc.rest;
    const uint32_t layerA = sc.layerA;
    sc.frame = [rest, layerA](int step) {
        std::vector<float> p = rest;
        const float gap = 0.010f + (0.0015f - 0.010f) * static_cast<float>(step) / 19.0f;
        const float drift = 0.0003f * static_cast<float>(step);
        for (size_t v = 0; v < rest.size() / 3; ++v) {
            const bool isA = v < layerA;
            p[v * 3 + 0] = rest[v * 3 + 0] + (isA ? drift : 0.0f);
            p[v * 3 + 1] = isA ? rest[v * 3 + 1] : gap;
        }
        return p;
    };
    return sc;
}

// Anisotropic sheets: short edge h, long edge aspect*h, both layers identical.
Scene makeSliverScene(int aspect, float radius) {
    Scene sc;
    sc.name = "sliver rho=" + std::to_string(aspect) + ", r/h=" + std::to_string(static_cast<int>(std::lround(radius / kH * 100.0f))) + "%";
    sc.radius = radius;
    sc.steps = 20;
    const float dx = static_cast<float>(aspect) * kH;
    const int nx = std::max(3, static_cast<int>(std::lround(0.24f / dx)));
    const int nz = 24;
    appendGrid(sc.rest, sc.faces, nx, nz, dx, kH, 0.0f);
    sc.layerA = static_cast<uint32_t>(sc.rest.size() / 3);
    appendGrid(sc.rest, sc.faces, nx, nz, dx, kH, 0.010f);
    const std::vector<float> rest = sc.rest;
    const uint32_t layerA = sc.layerA;
    sc.frame = [rest, layerA](int step) {
        std::vector<float> p = rest;
        const float gap = 0.010f + (0.0015f - 0.010f) * static_cast<float>(step) / 19.0f;
        const float drift = 0.0003f * static_cast<float>(step);
        for (size_t v = 0; v < rest.size() / 3; ++v) {
            const bool isA = v < layerA;
            p[v * 3 + 0] = rest[v * 3 + 0] + (isA ? drift : 0.0f);
            p[v * 3 + 1] = isA ? rest[v * 3 + 1] : gap;
        }
        return p;
    };
    return sc;
}

// ---------------------------------------------------------------------------------------
// Runner
// ---------------------------------------------------------------------------------------

struct SceneRun {
    std::vector<StepScore> steps;
    double setupMs = 0.0;
};

SceneRun runScene(const Scene& sc, const BackendSpec& spec,
                  const std::vector<ExactOracleResult>& oracles) {
    SceneRun run;
    run.steps.resize(static_cast<size_t>(sc.steps));

    FcdConfig cfg{};
    fcd_default_config(spec.backend, sc.radius, &cfg);
    cfg.hash_stride = spec.hashStride;
    cfg.bvh_stride = spec.bvhStride;
    cfg.meshlet_high_recall = spec.meshletHigh;
    const uint32_t vCount = static_cast<uint32_t>(sc.rest.size() / 3);
    const uint32_t fCount = static_cast<uint32_t>(sc.faces.size() / 3);

    const auto t0 = std::chrono::steady_clock::now();
    FcdDetector* det = fcd_create(sc.rest.data(), vCount, sc.faces.data(), fCount, &cfg);
    const auto t1 = std::chrono::steady_clock::now();
    run.setupMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (!det) {
        std::fprintf(stderr, "ERROR: fcd_create failed for %s / %s\n", sc.name.c_str(), spec.label.c_str());
        std::exit(3);
    }
    if (spec.fast) fcd_set_fast_budget(det, 1);

    uint32_t maxVt = 0, maxEe = 0;
    fcd_get_pair_capacity(det, &maxVt, &maxEe);
    std::vector<uint32_t> vtV(maxVt), vtF(maxVt), ee0(maxEe), ee1(maxEe);

    const fcd::CollisionMesh mesh(sc.rest.data(), vCount, sc.faces.data(), fCount);
    const float r2 = sc.radius * sc.radius;

    for (int s = 0; s < sc.steps; ++s) {
        if (spec.resetOnJump && s == sc.jumpStep) fcd_reset(det);
        const std::vector<float> pos = sc.frame(s);
        FcdDetectStats stats{};
        if (fcd_detect(det, pos.data(), sc.radius, vtV.data(), vtF.data(), ee0.data(), ee1.data(), &stats) != 0) {
            std::fprintf(stderr, "ERROR: fcd_detect failed at step %d\n", s);
            std::exit(3);
        }
        uint32_t foundVt = 0, foundEe = 0;
        fcd_get_found_counts(det, &foundVt, &foundEe);

        StepScore& score = run.steps[static_cast<size_t>(s)];
        score.vtPairs = stats.vt_count;
        score.eePairs = stats.ee_count;
        score.gpuMs = stats.gpu_ms;
        score.dropped = (foundVt > stats.vt_count ? foundVt - stats.vt_count : 0u)
                      + (foundEe > stats.ee_count ? foundEe - stats.ee_count : 0u);

        std::unordered_set<uint64_t> vtSet, eeSet;
        vtSet.reserve(stats.vt_count);
        eeSet.reserve(stats.ee_count);
        for (uint32_t k = 0; k < stats.vt_count; ++k) {
            const uint32_t v = vtV[k], f = vtF[k];
            if (v >= mesh.vertexCount || f >= mesh.faceCount) { ++score.invalid; continue; }
            const uint32_t f0 = mesh.faces[f * 3 + 0], f1 = mesh.faces[f * 3 + 1], f2 = mesh.faces[f * 3 + 2];
            if (v == f0 || v == f1 || v == f2) { ++score.invalid; continue; }
            vtSet.insert(oracle::packKey(v, f));
            const float d2 = oracle::triDistSq(oracle::readV3(pos, f0), oracle::readV3(pos, f1),
                                               oracle::readV3(pos, f2), oracle::readV3(pos, v));
            if (!(d2 < r2)) {
                ++score.stale;
                score.maxStaleExcess = std::max(score.maxStaleExcess,
                                                static_cast<double>(std::sqrt(d2)) - sc.radius);
            }
        }
        for (uint32_t k = 0; k < stats.ee_count; ++k) {
            const uint32_t a = ee0[k], b = ee1[k];
            if (a >= mesh.edgeCount || b >= mesh.edgeCount || a == b) { ++score.invalid; continue; }
            const uint32_t lo = std::min(a, b), hi = std::max(a, b);
            const uint32_t u0 = mesh.edges[lo * 2 + 0], u1 = mesh.edges[lo * 2 + 1];
            const uint32_t v0 = mesh.edges[hi * 2 + 0], v1 = mesh.edges[hi * 2 + 1];
            if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) { ++score.invalid; continue; }
            eeSet.insert(oracle::packKey(lo, hi));
            const float d2 = oracle::edgeDistSq(oracle::readV3(pos, u0), oracle::readV3(pos, u1),
                                                oracle::readV3(pos, v0), oracle::readV3(pos, v1));
            if (!(d2 < r2)) {
                ++score.stale;
                score.maxStaleExcess = std::max(score.maxStaleExcess,
                                                static_cast<double>(std::sqrt(d2)) - sc.radius);
            }
        }

        const ExactOracleResult& orc = oracles[static_cast<size_t>(s)];
        score.vtCrit = recallOf(orc.vtCritGroups, vtSet);
        score.eeCrit = recallOf(orc.eeCritGroups, eeSet);
        score.vtTop = recallOf(orc.vtTopKGroups, vtSet);
        score.eeTop = recallOf(orc.eeTopKGroups, eeSet);
    }

    fcd_destroy(det);
    return run;
}

struct OracleSlots {
    int vtCrit = 0, eeCrit = 0, vtTop = 0, eeTop = 0;
};

int slotsOf(const std::vector<TieGroup>& groups) {
    int s = 0;
    for (const TieGroup& g : groups) s += g.slots;
    return s;
}

OracleSlots slotsAt(const std::vector<ExactOracleResult>& oracles, int step) {
    const ExactOracleResult& o = oracles[static_cast<size_t>(step)];
    OracleSlots s;
    s.vtCrit = slotsOf(o.vtCritGroups);
    s.eeCrit = slotsOf(o.eeCritGroups);
    s.vtTop = slotsOf(o.vtTopKGroups);
    s.eeTop = slotsOf(o.eeTopKGroups);
    return s;
}

std::vector<ExactOracleResult> oracleFor(const Scene& sc) {
    const uint32_t vCount = static_cast<uint32_t>(sc.rest.size() / 3);
    const uint32_t fCount = static_cast<uint32_t>(sc.faces.size() / 3);
    const fcd::CollisionMesh mesh(sc.rest.data(), vCount, sc.faces.data(), fCount);
    std::vector<ExactOracleResult> out(static_cast<size_t>(sc.steps));
    for (int s = 0; s < sc.steps; ++s) {
        out[static_cast<size_t>(s)] = oracle::evaluate(mesh, sc.frame(s), sc.radius, 4);
    }
    return out;
}

std::vector<BackendSpec> coreSpecs() {
    return {
        {"st-knn (hash s=2)", FCD_BACKEND_ST_KNN, 2, 1, 0, false, false},
        {"st-knn (fast, s=6)", FCD_BACKEND_ST_KNN, 6, 1, 0, true, false},
        {"st-knn (hash s=1)", FCD_BACKEND_ST_KNN, 1, 1, 0, false, false},
        {"meshlet-knn (s=6)", FCD_BACKEND_MESHLET_KNN, 1, 1, 0, false, false},
        {"bvh8 (exact, s=1)", FCD_BACKEND_BVH8, 2, 1, 0, false, false},
        {"grid-hash (exact)", FCD_BACKEND_GRID_HASH, 1, 1, 0, false, false},
    };
}

// ---------------------------------------------------------------------------------------
// Experiments
// ---------------------------------------------------------------------------------------

void experimentTeleport() {
    std::printf("\n## Teleport / discontinuous frame\n\n");
    std::printf("Two 40x40 sheets (h = %.2f mm, r = %.2f mm, r/h = %.2f) close from 10 mm to 1.5 mm in 8 steps and "
                "then hold, so critical pairs (< 0.5 r) exist throughout; layer A teleports on step 12 (a hash "
                "step for stride 2 and 6) or step 13 (an off-hash step, where only the CFL motion check can "
                "notice the jump). Recall is "
                "single-step recall against the frozen oracle, VT and EE averaged. `pairs (T)` is what the backend "
                "emitted on the jump step; `stale` counts emitted pairs the oracle excludes (distance >= r at "
                "that frame); `invalid` counts malformed pairs.\n\n",
                kH * 1000.0f, kR * 1000.0f, kR / kH);

    struct Jump { std::string name; float slide; bool flip; };
    const std::vector<Jump> jumps = {
        {"control (no jump)", 0.0f, false},
        {"slide 2 r", 2.0f, false},
        {"slide 10 r", 10.0f, false},
        {"flip to far side (+3h)", 0.0f, true},
    };
    // Step 12 is a scheduled hash step for both stride 2 and stride 6; step 13 is an off-hash
    // step for both, so the CFL motion check is the only thing that can notice the jump.
    const std::vector<int> jumpSteps = {12, 13};

    for (const Jump& jump : jumps) {
      for (int jumpStep : jumpSteps) {
        const Scene sc = makeTeleportScene(jump.name, jump.slide, jump.flip, jumpStep);
        const auto oracles = oracleFor(sc);
        const int T = sc.jumpStep;
        const OracleSlots sPre = slotsAt(oracles, T - 1), sT = slotsAt(oracles, T), sPost = slotsAt(oracles, T + 1);
        std::printf("### %s, jump on step %d (%s)\n\n", sc.name.c_str(), jumpStep,
                    jumpStep % 2 == 0 ? "hash step for s=2 and s=6" : "off-hash step for s=2 and s=6");
        std::printf("Oracle slots at T-1 / T / T+1: critical %d / %d / %d, Top-4 %d / %d / %d.\n\n",
                    sPre.vtCrit + sPre.eeCrit, sT.vtCrit + sT.eeCrit, sPost.vtCrit + sPost.eeCrit,
                    sPre.vtTop + sPre.eeTop, sT.vtTop + sT.eeTop, sPost.vtTop + sPost.eeTop);

        std::vector<BackendSpec> specs = coreSpecs();
        if (jump.slide != 0.0f || jump.flip) {
            BackendSpec resetSpec = specs[0];
            resetSpec.label = "st-knn (hash s=2) + fcd_reset";
            resetSpec.resetOnJump = true;
            specs.push_back(resetSpec);
        }

        std::vector<SceneRun> runs;
        runs.reserve(specs.size());
        for (const BackendSpec& spec : specs) runs.push_back(runScene(sc, spec, oracles));

        for (int metric = 0; metric < 2; ++metric) {
            const bool crit = (metric == 0);
            std::printf("**%s recall**\n\n", crit ? "Critical (< 0.5 r)" : "Top-4");
            std::printf("| Backend | T-1 | T | T+1 | T+2 | T+3 | T+4 | T+5 | T+6 | min (T-1..T+6) | pairs (T) | stale (all) | invalid (all) |\n");
            std::printf("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
            for (size_t i = 0; i < specs.size(); ++i) {
                const SceneRun& run = runs[i];
                double minRecall = 1.0;
                uint32_t stale = 0, invalid = 0;
                std::printf("| %s |", specs[i].label.c_str());
                for (int d = -1; d <= 6; ++d) {
                    const StepScore& s = run.steps[static_cast<size_t>(T + d)];
                    const double r = crit ? 0.5 * (s.vtCrit + s.eeCrit) : 0.5 * (s.vtTop + s.eeTop);
                    std::printf(" %.1f%% |", r * 100.0);
                    minRecall = std::min(minRecall, r);
                }
                for (const StepScore& s : run.steps) {
                    stale += s.stale;
                    invalid += s.invalid;
                }
                const StepScore& atT = run.steps[static_cast<size_t>(T)];
                std::printf(" %.1f%% | %u | %u | %u |\n", minRecall * 100.0,
                            atT.vtPairs + atT.eePairs, stale, invalid);
            }
            std::printf("\n");
        }
      }
    }
}

// Shared table for the two static-mesh-quality experiments (poles and slivers).
void meshQualityTable(const std::vector<Scene>& scenes) {
    const std::vector<BackendSpec> all = coreSpecs();
    const std::vector<BackendSpec> specs = {all[0], all[1], all[3], all[4]};

    std::vector<std::vector<SceneRun>> runs(scenes.size());
    uint32_t totalStale = 0, totalInvalid = 0, totalDropped = 0;
    for (size_t i = 0; i < scenes.size(); ++i) {
        const Scene& sc = scenes[i];
        const uint32_t vCount = static_cast<uint32_t>(sc.rest.size() / 3);
        const uint32_t fCount = static_cast<uint32_t>(sc.faces.size() / 3);
        const fcd::CollisionMesh mesh(sc.rest.data(), vCount, sc.faces.data(), fCount);
        const MeshStats st = meshStats(mesh);
        const auto oracles = oracleFor(sc);

        double critSlots = 0.0, topSlots = 0.0;
        int evalN = 0;
        for (int s = 8; s < sc.steps; ++s) {
            const OracleSlots sl = slotsAt(oracles, s);
            critSlots += static_cast<double>(sl.vtCrit + sl.eeCrit);
            topSlots += static_cast<double>(sl.vtTop + sl.eeTop);
            ++evalN;
        }
        std::printf("| %s | %u | %.1f | %.1f deg | %.0f | %.0f |", sc.name.c_str(),
                    st.maxValence, st.maxAspect, st.minAngleDeg, critSlots / evalN, topSlots / evalN);

        for (const BackendSpec& spec : specs) {
            const SceneRun run = runScene(sc, spec, oracles);
            for (const StepScore& st : run.steps) {
                totalStale += st.stale;
                totalInvalid += st.invalid;
                totalDropped += st.dropped;
            }
            runs[i].push_back(run);
        }
        // Static columns are printed above; the recall columns follow in the two tables below.
        std::printf("\n");
    }
    std::printf("\nPairs the oracle excludes (distance >= r): %u, malformed pairs: %u, pairs dropped by "
                "capacity: %u, over every backend and step of this table.\n\n",
                totalStale, totalInvalid, totalDropped);

    std::printf("**Pairs the oracle excludes (distance >= r) over all steps, per backend; worst excess over r in nanometers**\n\n");
    std::printf("| Scene | st-knn (hash s=2) | st-knn (fast, s=6) | meshlet-knn (s=6) | bvh8 (exact, s=1) |\n");
    std::printf("|---|---:|---:|---:|---:|\n");
    for (size_t i = 0; i < scenes.size(); ++i) {
        std::printf("| %s |", scenes[i].name.c_str());
        for (const SceneRun& run : runs[i]) {
            uint32_t stale = 0;
            double excess = 0.0;
            for (const StepScore& st : run.steps) {
                stale += st.stale;
                excess = std::max(excess, st.maxStaleExcess);
            }
            std::printf(" %u (%.3f nm) |", stale, excess * 1.0e9);
        }
        std::printf("\n");
    }
    std::printf("\n");


    for (int metric = 0; metric < 2; ++metric) {
        const bool crit = (metric == 0);
        std::printf("**%s recall (VT / EE, mean over steps 8..19)**\n\n", crit ? "Critical (< 0.5 r)" : "Top-4");
        std::printf("| Scene | st-knn (hash s=2) | st-knn (fast, s=6) | meshlet-knn (s=6) | bvh8 (exact, s=1) |\n");
        std::printf("|---|---:|---:|---:|---:|\n");
        for (size_t i = 0; i < scenes.size(); ++i) {
            std::printf("| %s |", scenes[i].name.c_str());
            for (const SceneRun& run : runs[i]) {
                double vt = 0.0, ee = 0.0;
                int n = 0;
                for (int s = 8; s < scenes[i].steps; ++s) {
                    const StepScore& sc = run.steps[static_cast<size_t>(s)];
                    vt += crit ? sc.vtCrit : sc.vtTop;
                    ee += crit ? sc.eeCrit : sc.eeTop;
                    ++n;
                }
                std::printf(" %.1f%% / %.1f%% |", 100.0 * vt / n, 100.0 * ee / n);
            }
            std::printf("\n");
        }
        std::printf("\n");
    }
}

void experimentPole() {
    std::printf("\n## High-valence poles (same short edge, two radii)\n\n");
    std::printf("A fan sheet with center valence Delta under a regular sheet. Ring-1 edges are kept at h, so the "
                "spokes are Delta*h/(2*pi) long: a high-valence pole cannot be built without slivers. Static "
                "columns (valence, aspect, min angle) come from the rest mesh alone, i.e. at setup time; slot "
                "counts are per-step averages. r/h = 73%% is the Suite v3 regime, r/h = 200%% puts many more "
                "partners inside one query ball.\n\n");
    std::printf("| Scene | max valence | max aspect | min angle | crit slots | Top-4 slots |\n");
    std::printf("|---|---:|---:|---:|---:|---:|\n");
    std::vector<Scene> scenes;
    for (float radius : {kR, 2.0f * kH}) {
        for (int spokes : {6, 8, 12, 24, 48}) scenes.push_back(makePoleScene(spokes, radius));
    }
    meshQualityTable(scenes);
}

void experimentSliver() {
    std::printf("\n## Sliver / anisotropic sheets (same short edge, two radii)\n\n");
    std::printf("Both layers are grids with short edge h and long edge rho*h. Static columns (valence, aspect, "
                "min angle) come from the rest mesh alone, i.e. at setup time; slot counts are per-step "
                "averages.\n\n");
    std::printf("| Scene | max valence | max aspect | min angle | crit slots | Top-4 slots |\n");
    std::printf("|---|---:|---:|---:|---:|---:|\n");
    std::vector<Scene> scenes;
    for (float radius : {kR, 2.0f * kH}) {
        for (int aspect : {1, 2, 4, 8, 16}) scenes.push_back(makeSliverScene(aspect, radius));
    }
    meshQualityTable(scenes);
}

// Topology change (tearing / remeshing) has no in-place path: the adjacency tables live in the
// detector, so the documented fallback is a fresh fcd_create. Measure what that costs.
void experimentSetup() {
    std::printf("\n## Topology-change fallback cost (fcd_create vs one detect)\n\n");
    std::printf("The first `fcd_create` on a process pays CUDA context and module setup, so a throwaway "
                "detector is created first and the table reports steady-state setup cost.\n\n");
    {
        std::vector<float> warmPos;
        std::vector<uint32_t> warmFaces;
        appendGrid(warmPos, warmFaces, 8, 8, kH, kH, 0.0f);
        FcdConfig warmCfg{};
        fcd_default_config(FCD_BACKEND_ST_KNN, kR, &warmCfg);
        FcdDetector* warm = fcd_create(warmPos.data(), 64u, warmFaces.data(),
                                       static_cast<uint32_t>(warmFaces.size() / 3), &warmCfg);
        if (warm) fcd_destroy(warm);
    }
    std::printf("| Sheet | vertices | fcd_create ms | st-knn detect ms/step | bvh8 detect ms/step |\n");
    std::printf("|---|---:|---:|---:|---:|\n");
    for (int n : {32, 64, 128}) {
        Scene sc;
        sc.name = std::to_string(n) + "x" + std::to_string(n) + " two-layer";
        sc.radius = kR;
        sc.steps = 12;
        appendGrid(sc.rest, sc.faces, n, n, kH, kH, 0.0f);
        sc.layerA = static_cast<uint32_t>(sc.rest.size() / 3);
        appendGrid(sc.rest, sc.faces, n, n, kH, kH, 0.006f);
        const std::vector<float> rest = sc.rest;
        const uint32_t layerA = sc.layerA;
        sc.frame = [rest, layerA](int step) {
            std::vector<float> p = rest;
            const float drift = 0.0003f * static_cast<float>(step);
            for (size_t v = 0; v < rest.size() / 3; ++v) {
                p[v * 3 + 0] = rest[v * 3 + 0] + (v < layerA ? drift : 0.0f);
            }
            return p;
        };
        const auto oracles = oracleFor(sc);
        const std::vector<BackendSpec> all = coreSpecs();
        const SceneRun st = runScene(sc, all[0], oracles);
        const SceneRun bvh = runScene(sc, all[4], oracles);
        double stMs = 0.0, bvhMs = 0.0;
        for (int s = 4; s < sc.steps; ++s) {
            stMs += st.steps[static_cast<size_t>(s)].gpuMs;
            bvhMs += bvh.steps[static_cast<size_t>(s)].gpuMs;
        }
        const int n10 = sc.steps - 4;
        std::printf("| %s | %u | %.1f | %.3f | %.3f |\n", sc.name.c_str(),
                    static_cast<uint32_t>(sc.rest.size() / 3), st.setupMs, stMs / n10, bvhMs / n10);
    }
    std::printf("\n");
}

}  // namespace

int main(int argc, char** argv) {
    std::string only;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--only") == 0 && i + 1 < argc) only = argv[++i];
    }
    const auto want = [&](const char* name) { return only.empty() || only.find(name) != std::string::npos; };

    char devName[256] = "Unknown CUDA GPU";
    if (fcd_cuda_device_name(devName, sizeof(devName)) != 0) {
        std::fprintf(stderr, "ERROR: No CUDA device available.\n");
        return 2;
    }
    std::printf("# STNC failure modes (Paper RFC #115 §2)\n\n");
    std::printf("Device: %s\n", devName);

    if (want("teleport")) experimentTeleport();
    if (want("pole")) experimentPole();
    if (want("sliver")) experimentSliver();
    if (want("setup")) experimentSetup();
    return 0;
}
