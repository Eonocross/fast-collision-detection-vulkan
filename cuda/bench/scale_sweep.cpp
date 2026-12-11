// Mesh-scale sweep for RFC #114 §2: every backend on cloth from 4K to 512K vertices.
//
// The sheet grows while the edge length h and the query radius r stay fixed, so r/h (and with it
// the number of in-radius partners per primitive) stays the same and only the element count
// changes. The Suite makes its 32K scenes by refining a 0.6 m sheet instead; taken to 512K, that
// would shrink the edges to about 1.2 mm (r/h ~ 6) and mostly measure same-surface saturation (#61).
//
// Families
//   shear     The `32K Two-Layer Shear` trajectory on two sheets with h = 0.6 m / 127 (r/h ~ 1.59).
//             gridN 45, 64, 128, 256, 512 per side, i.e. 4K to 512K vertices.
//   fold      The `32K Single-Layer Fold` trajectory with h = 0.6 m / 179 (r/h ~ 2.24).
//             gridN 64, 90, 180, 362, 724 per side, i.e. 4K to 512K vertices.
//   shuffled  `shear` with its vertex and face IDs randomly permuted, to see what input order costs.
//
// At gridN 128 (shear) and 180 (fold) the sheet is the Suite mesh. Before running, the harness
// checks that the mesh and every frame there match bench/scenes.hpp bit for bit, so those rows
// reproduce the scoreboard.
//
// The configurations are the ones fcd-bench-cuda runs, and they are scored the same way: 3-substep
// window recall against the frozen oracle (cuda/bench/oracle.hpp), and the --device-only timing loop
// (6 warm-up trajectories, then the median of 3 runs, each averaging 5 repetitions of steps 5..end).
// It also reports pairs found beyond the default capacity (fcd_get_found_counts), fcd_create wall
// time, and the device memory a detector holds after its first trajectory.
//
// No kernel, Suite scene or oracle is changed.
//
// Build & run: scripts/run_scale_sweep.sh [--only shear,fold,shuffled] [--backends st-knn,bvh8]
//                                         [--max-verts N] [--device D] [--json out.json]

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <future>
#include <iomanip>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#include <cuda_runtime_api.h>

#include "fast_collision.h"
#include "fast_collision_cuda.h"
#include "../src/collision_mesh.hpp"
#include "oracle.hpp"
#include "../../bench/scenes.hpp"

using namespace fcd_bench;

namespace {

constexpr float kDt = 1.0f / 300.0f;   // Suite substep (makeScenarios' dt)
constexpr float kQueryRadius = 0.0075f;
constexpr int kSteps = 25;             // as S5 / S6
const std::vector<int> kEvalSteps = {15, 20, 24};

// ---------------------------------------------------------------------------------------
// Scenes
// ---------------------------------------------------------------------------------------

struct SweepScene {
    std::string family;
    int gridN = 0;
    std::vector<float> restPos;
    std::vector<uint32_t> faces;
    float edgeLen = 0.0f;   // grid spacing h
    std::function<std::vector<float>(int)> makeFrame;
    std::string anchor;     // Suite scene this must equal bit for bit, or empty
};

// Side length that keeps the grid spacing of an anchor mesh (anchorN vertices per side over
// 0.6 m). Computed in double so that gridN == anchorN gives exactly 0.6f: the Suite mesh.
float sheetSize(int gridN, int anchorN) {
    return static_cast<float>(static_cast<double>(0.6f) * (gridN - 1) / (anchorN - 1));
}

// `32K Two-Layer Shear` at any grid size: the Suite mesh generator and trajectory (bench/scenes.hpp).
SweepScene makeShear(int gridN) {
    SweepScene sc;
    sc.family = "shear";
    sc.gridN = gridN;
    const float size = sheetSize(gridN, 128);
    auto mesh = makeTwoLayerCloth(gridN, size, 0.0045f);
    sc.restPos = std::move(mesh.first);
    sc.faces = std::move(mesh.second);
    sc.edgeLen = size / static_cast<float>(gridN - 1);
    if (gridN == 128) sc.anchor = "32K Two-Layer Shear";
    const std::vector<float> rest = sc.restPos;
    sc.makeFrame = [rest, gridN](int step) { return twoLayerShearFrame(rest, gridN, step, kDt); };
    return sc;
}

// `32K Single-Layer Fold` at any grid size: the Suite mesh generator and trajectory (bench/scenes.hpp).
SweepScene makeFold(int gridN) {
    SweepScene sc;
    sc.family = "fold";
    sc.gridN = gridN;
    const float size = sheetSize(gridN, 180);
    auto mesh = makeSingleLayerCloth(gridN, size);
    sc.restPos = std::move(mesh.first);
    sc.faces = std::move(mesh.second);
    sc.edgeLen = size / static_cast<float>(gridN - 1);
    if (gridN == 180) sc.anchor = "32K Single-Layer Fold";
    const std::vector<float> rest = sc.restPos;
    sc.makeFrame = [rest, gridN](int step) { return singleLayerFoldFrame(rest, gridN, step, kDt); };
    return sc;
}

// `shear` with vertex and face IDs permuted by a Fisher-Yates shuffle (the Suite's LCG).
SweepScene makeShuffled(int gridN) {
    const SweepScene base = makeShear(gridN);
    SweepScene sc;
    sc.family = "shuffled";
    sc.gridN = gridN;
    sc.edgeLen = base.edgeLen;

    uint64_t rng = 0x5CA1E5EEDULL + static_cast<uint64_t>(gridN);
    auto nextRand = [&rng]() -> uint32_t {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>(rng >> 32);
    };
    const int vCnt = static_cast<int>(base.restPos.size() / 3);
    const int fCnt = static_cast<int>(base.faces.size() / 3);
    std::vector<int> vPerm(vCnt);   // new id -> old id
    for (int i = 0; i < vCnt; ++i) vPerm[i] = i;
    for (int i = vCnt - 1; i >= 1; --i) {
        std::swap(vPerm[i], vPerm[nextRand() % static_cast<uint32_t>(i + 1)]);
    }
    std::vector<uint32_t> oldToNew(vCnt);
    sc.restPos.resize(base.restPos.size());
    for (int newId = 0; newId < vCnt; ++newId) {
        const int oldId = vPerm[newId];
        oldToNew[oldId] = static_cast<uint32_t>(newId);
        for (int k = 0; k < 3; ++k) sc.restPos[newId * 3 + k] = base.restPos[oldId * 3 + k];
    }
    std::vector<int> fPerm(fCnt);
    for (int i = 0; i < fCnt; ++i) fPerm[i] = i;
    for (int i = fCnt - 1; i >= 1; --i) {
        std::swap(fPerm[i], fPerm[nextRand() % static_cast<uint32_t>(i + 1)]);
    }
    sc.faces.resize(base.faces.size());
    for (int newF = 0; newF < fCnt; ++newF) {
        for (int k = 0; k < 3; ++k) sc.faces[newF * 3 + k] = oldToNew[base.faces[fPerm[newF] * 3 + k]];
    }
    const auto baseFrame = base.makeFrame;
    sc.makeFrame = [baseFrame, vPerm](int step) {
        const std::vector<float> b = baseFrame(step);
        std::vector<float> p(b.size());
        for (size_t newId = 0; newId < vPerm.size(); ++newId) {
            for (int k = 0; k < 3; ++k) p[newId * 3 + k] = b[static_cast<size_t>(vPerm[newId]) * 3 + k];
        }
        return p;
    };
    return sc;
}

// The anchor rows only mean something if they are the Suite scene: same mesh, same frames.
bool matchesSuite(const SweepScene& sc, const std::vector<std::vector<float>>& frames,
                  const std::vector<Scenario>& suite) {
    for (const Scenario& s : suite) {
        if (s.name != sc.anchor) continue;
        if (s.restPos != sc.restPos || s.faces != sc.faces || s.steps != kSteps ||
            s.evalSteps != kEvalSteps || s.queryRadius != kQueryRadius) {
            return false;
        }
        for (int step = 0; step < kSteps; ++step) {
            const std::vector<float> ref = s.makeFrame(step);
            if (ref.size() != frames[step].size() ||
                std::memcmp(ref.data(), frames[step].data(), ref.size() * sizeof(float)) != 0) {
                return false;
            }
        }
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------------------
// Scoring (the scoreboard's 3-substep window recall and validity checks, cuda/bench/main.cpp)
// ---------------------------------------------------------------------------------------

double windowRecall(const std::vector<TieGroup>& groups,
                    const std::deque<std::unordered_set<uint64_t>>& window) {
    int slots = 0;
    int hit = 0;
    for (const TieGroup& g : groups) {
        slots += g.slots;
        int found = 0;
        for (uint64_t key : g.members) {
            for (const auto& s : window) {
                if (s.find(key) != s.end()) {
                    ++found;
                    break;
                }
            }
            if (found == g.slots) break;
        }
        hit += found;
    }
    return slots == 0 ? 1.0 : static_cast<double>(hit) / static_cast<double>(slots);
}

struct AlgoSpec {
    std::string label;
    FcdBackend backend;
    uint32_t hashStride;
    uint32_t bvhStride;
    uint32_t meshletHighRecall;
    bool fastBudget;
};

const std::vector<AlgoSpec> kAlgos = {
    {"bvh8 (exact, s=1)",       FCD_BACKEND_BVH8,        2u, 1u, 0u, false},
    {"bvh8 (amort, s=2)",       FCD_BACKEND_BVH8,        2u, 2u, 0u, false},
    {"st-knn (hash s=2)",       FCD_BACKEND_ST_KNN,      2u, 1u, 0u, false},
    {"st-knn (fast, s=6)",      FCD_BACKEND_ST_KNN,      6u, 1u, 0u, true},
    {"st-knn (hash s=1)",       FCD_BACKEND_ST_KNN,      1u, 1u, 0u, false},
    {"meshlet-knn (s=6)",       FCD_BACKEND_MESHLET_KNN, 1u, 1u, 0u, false},
    {"meshlet-knn (s=6, high)", FCD_BACKEND_MESHLET_KNN, 1u, 1u, 1u, false},
    {"grid-hash (exact)",       FCD_BACKEND_GRID_HASH,   1u, 1u, 0u, false},
};

struct RunResult {
    std::string label;
    double ms = 0.0;
    double vtCrit = 0.0, eeCrit = 0.0, vtTop = 0.0, eeTop = 0.0;
    int invalid = 0;
    uint64_t droppedMax = 0;   // most pairs one step found beyond the capacity
    double setupMs = 0.0;
    double deviceMiB = 0.0;
    double pairsPerStep = 0.0;
};

bool cudaOk(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::fprintf(stderr, "ERROR: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

size_t freeDeviceBytes() {
    size_t freeB = 0, totalB = 0;
    cudaDeviceSynchronize();
    cudaMemGetInfo(&freeB, &totalB);
    return freeB;
}

// Returns false on any API failure.
bool runAlgo(const AlgoSpec& spec, const SweepScene& sc, const fcd::CollisionMesh& mesh,
             const std::vector<std::vector<float>>& frames,
             const std::vector<ExactOracleResult>& oracles, RunResult& out) {
    out.label = spec.label;
    const uint32_t vCount = mesh.vertexCount;
    const uint32_t fCount = mesh.faceCount;

    FcdConfig cfg{};
    fcd_default_config(spec.backend, kQueryRadius, &cfg);
    cfg.hash_stride = spec.hashStride;
    cfg.bvh_stride = spec.bvhStride;
    cfg.meshlet_high_recall = spec.meshletHighRecall;
    cfg.max_vt_pairs = 0u;
    cfg.max_ee_pairs = 0u;

    const size_t freeBefore = freeDeviceBytes();
    const auto t0 = std::chrono::steady_clock::now();
    FcdDetector* det = fcd_create(sc.restPos.data(), vCount, sc.faces.data(), fCount, &cfg);
    cudaDeviceSynchronize();
    const auto t1 = std::chrono::steady_clock::now();
    if (!det) {
        std::fprintf(stderr, "ERROR: fcd_create failed for %s\n", spec.label.c_str());
        return false;
    }
    out.setupMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    uint32_t maxVt = 0u, maxEe = 0u;
    fcd_get_pair_capacity(det, &maxVt, &maxEe);
    if (spec.fastBudget) fcd_set_fast_budget(det, 1);

    // Quality: one trajectory through the synchronous C ABI, scored at the eval steps.
    std::vector<uint32_t> vtV(maxVt), vtF(maxVt), ee0(maxEe), ee1(maxEe);
    std::deque<std::unordered_set<uint64_t>> recentVt, recentEe;
    double vtCritSum = 0.0, eeCritSum = 0.0, vtTopSum = 0.0, eeTopSum = 0.0, pairSum = 0.0;
    int evalN = 0;
    fcd_reset(det);
    for (int s = 0; s < kSteps; ++s) {
        FcdDetectStats stats{};
        if (fcd_detect(det, frames[s].data(), kQueryRadius, vtV.data(), vtF.data(),
                       ee0.data(), ee1.data(), &stats) != 0) {
            std::fprintf(stderr, "ERROR: fcd_detect failed on %s step %d\n", spec.label.c_str(), s);
            fcd_destroy(det);
            return false;
        }
        uint32_t foundVt = 0u, foundEe = 0u;
        fcd_get_found_counts(det, &foundVt, &foundEe);
        const uint64_t dropped = static_cast<uint64_t>(foundVt > stats.vt_count ? foundVt - stats.vt_count : 0u)
                               + static_cast<uint64_t>(foundEe > stats.ee_count ? foundEe - stats.ee_count : 0u);
        out.droppedMax = std::max(out.droppedMax, dropped);

        std::unordered_set<uint64_t> vtSet;
        vtSet.reserve(stats.vt_count);
        for (uint32_t k = 0; k < stats.vt_count; ++k) {
            const uint32_t v = vtV[k], f = vtF[k];
            if (v >= mesh.vertexCount || f >= mesh.faceCount) { ++out.invalid; continue; }
            const uint32_t f0 = mesh.faces[f * 3 + 0], f1 = mesh.faces[f * 3 + 1], f2 = mesh.faces[f * 3 + 2];
            if (v == f0 || v == f1 || v == f2) { ++out.invalid; continue; }
            vtSet.insert(oracle::packKey(v, f));
        }
        std::unordered_set<uint64_t> eeSet;
        eeSet.reserve(stats.ee_count);
        for (uint32_t k = 0; k < stats.ee_count; ++k) {
            const uint32_t a = ee0[k], b = ee1[k];
            if (a >= mesh.edgeCount || b >= mesh.edgeCount || a == b) { ++out.invalid; continue; }
            const uint32_t lo = std::min(a, b), hi = std::max(a, b);
            const uint32_t u0 = mesh.edges[lo * 2 + 0], u1 = mesh.edges[lo * 2 + 1];
            const uint32_t v0 = mesh.edges[hi * 2 + 0], v1 = mesh.edges[hi * 2 + 1];
            if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) { ++out.invalid; continue; }
            eeSet.insert(oracle::packKey(lo, hi));
        }
        recentVt.push_back(std::move(vtSet));
        if (recentVt.size() > 3) recentVt.pop_front();
        recentEe.push_back(std::move(eeSet));
        if (recentEe.size() > 3) recentEe.pop_front();

        for (size_t e = 0; e < kEvalSteps.size(); ++e) {
            if (kEvalSteps[e] != s) continue;
            vtCritSum += windowRecall(oracles[e].vtCritGroups, recentVt);
            eeCritSum += windowRecall(oracles[e].eeCritGroups, recentEe);
            vtTopSum  += windowRecall(oracles[e].vtTopKGroups, recentVt);
            eeTopSum  += windowRecall(oracles[e].eeTopKGroups, recentEe);
            pairSum   += static_cast<double>(stats.vt_count) + static_cast<double>(stats.ee_count);
            ++evalN;
        }
    }
    const double n = static_cast<double>(std::max(1, evalN));
    out.vtCrit = 100.0 * vtCritSum / n;
    out.eeCrit = 100.0 * eeCritSum / n;
    out.vtTop = 100.0 * vtTopSum / n;
    out.eeTop = 100.0 * eeTopSum / n;
    out.pairsPerStep = pairSum / n;
    out.deviceMiB = static_cast<double>(freeBefore - std::min(freeBefore, freeDeviceBytes())) / (1024.0 * 1024.0);

    // Timing: fcd-bench-cuda --device-only's zero-copy stream loop.
    const size_t posBytes = static_cast<size_t>(vCount) * 3u * sizeof(float);
    std::vector<float*> dFrames(kSteps, nullptr);
    uint32_t *dVtV = nullptr, *dVtF = nullptr, *dEe0 = nullptr, *dEe1 = nullptr, *dCnt = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t evS = nullptr, evE = nullptr;
    bool ok = true;
    for (int s = 0; s < kSteps && ok; ++s) {
        ok = cudaOk(cudaMalloc(reinterpret_cast<void**>(&dFrames[s]), posBytes), "cudaMalloc frame")
          && cudaOk(cudaMemcpy(dFrames[s], frames[s].data(), posBytes, cudaMemcpyHostToDevice), "cudaMemcpy frame");
    }
    ok = ok && cudaOk(cudaMalloc(reinterpret_cast<void**>(&dVtV), maxVt * sizeof(uint32_t)), "cudaMalloc vtV")
            && cudaOk(cudaMalloc(reinterpret_cast<void**>(&dVtF), maxVt * sizeof(uint32_t)), "cudaMalloc vtF")
            && cudaOk(cudaMalloc(reinterpret_cast<void**>(&dEe0), maxEe * sizeof(uint32_t)), "cudaMalloc ee0")
            && cudaOk(cudaMalloc(reinterpret_cast<void**>(&dEe1), maxEe * sizeof(uint32_t)), "cudaMalloc ee1")
            && cudaOk(cudaMalloc(reinterpret_cast<void**>(&dCnt), 2 * sizeof(uint32_t)), "cudaMalloc counters")
            && cudaOk(cudaStreamCreate(&stream), "cudaStreamCreate")
            && cudaOk(cudaEventCreate(&evS), "cudaEventCreate")
            && cudaOk(cudaEventCreate(&evE), "cudaEventCreate");
    auto encode = [&](int s) {
        return fcd_cuda_encode_detect(det, dFrames[s], kQueryRadius, dVtV, dVtF, dEe0, dEe1, dCnt,
                                      maxVt, maxEe, stream) >= 0;
    };
    if (ok) {
        for (int w = 0; w < 6 && ok; ++w) {
            fcd_reset(det);
            for (int s = 0; s < kSteps && ok; ++s) ok = encode(s);
        }
        ok = ok && cudaOk(cudaStreamSynchronize(stream), "warm-up");
    }
    std::vector<double> runAvgMs;
    constexpr int kReps = 5;
    for (int runIdx = 0; runIdx < 3 && ok; ++runIdx) {
        double totalMs = 0.0;
        int totalSteps = 0;
        for (int r = 0; r < kReps && ok; ++r) {
            fcd_reset(det);
            for (int s = 0; s < 5 && ok; ++s) ok = encode(s);
            cudaEventRecord(evS, stream);
            for (int s = 5; s < kSteps && ok; ++s) {
                ok = encode(s);
                ++totalSteps;
            }
            cudaEventRecord(evE, stream);
            ok = ok && cudaOk(cudaStreamSynchronize(stream), "timed run");
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, evS, evE);
            totalMs += static_cast<double>(ms);
        }
        runAvgMs.push_back(totalMs / static_cast<double>(std::max(1, totalSteps)));
    }
    if (!ok) std::fprintf(stderr, "ERROR: timing failed for %s\n", spec.label.c_str());

    if (evS) cudaEventDestroy(evS);
    if (evE) cudaEventDestroy(evE);
    if (stream) cudaStreamDestroy(stream);
    cudaFree(dCnt);
    cudaFree(dEe1);
    cudaFree(dEe0);
    cudaFree(dVtF);
    cudaFree(dVtV);
    for (float* p : dFrames) cudaFree(p);
    fcd_destroy(det);
    if (!ok) return false;
    std::sort(runAvgMs.begin(), runAvgMs.end());
    out.ms = runAvgMs[1];
    return true;
}

std::string jsonEscape(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '\\' || c == '"') out += '\\';
        out += c;
    }
    return out;
}

std::string verticesLabel(uint32_t v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.0fK", static_cast<double>(v) / 1024.0);   // 32768 -> 32K, as the Suite names it
    return buf;
}

double secondsSince(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> families = {"shear", "fold", "shuffled"};
    std::vector<AlgoSpec> algos = kAlgos;
    uint32_t maxVerts = 0u;   // 0 = no limit
    int deviceId = -1;
    std::string jsonPath;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--only" && i + 1 < argc) {
            families.clear();
            std::stringstream ss(argv[++i]);
            for (std::string f; std::getline(ss, f, ',');) families.push_back(f);
        } else if (a == "--backends" && i + 1 < argc) {
            // Keep the configurations whose label starts with one of the comma-separated names.
            std::vector<std::string> names;
            std::stringstream ss(argv[++i]);
            for (std::string b; std::getline(ss, b, ',');) names.push_back(b);
            algos.clear();
            for (const AlgoSpec& spec : kAlgos) {
                for (const std::string& b : names) {
                    if (spec.label.compare(0, b.size(), b) == 0) {
                        algos.push_back(spec);
                        break;
                    }
                }
            }
            if (algos.empty()) {
                std::fprintf(stderr, "ERROR: --backends matched no configuration\n");
                return 2;
            }
        } else if (a == "--max-verts" && i + 1 < argc) {
            maxVerts = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--device" && i + 1 < argc) {
            deviceId = std::atoi(argv[++i]);
        } else if (a == "--json" && i + 1 < argc) {
            jsonPath = argv[++i];
        } else {
            std::fprintf(stderr, "usage: %s [--only shear,fold,shuffled] [--backends st-knn,bvh8] [--max-verts N] [--device D] [--json out.json]\n", argv[0]);
            return 2;
        }
    }
    for (const std::string& f : families) {
        if (f != "shear" && f != "fold" && f != "shuffled") {
            std::fprintf(stderr, "ERROR: unknown family '%s'\n", f.c_str());
            return 2;
        }
    }
    if (deviceId >= 0 && fcd_cuda_set_device(deviceId) != 0) {
        std::fprintf(stderr, "ERROR: Failed to select CUDA device %d.\n", deviceId);
        return 2;
    }
    char devName[256] = "Unknown CUDA GPU";
    if (fcd_cuda_device_name(devName, sizeof(devName)) != 0) {
        std::fprintf(stderr, "ERROR: No CUDA device available.\n");
        return 2;
    }

    // Pay context and module load once, on a throwaway detector, so no row's setup time carries it.
    {
        const auto warm = makeSingleLayerCloth(8, 0.05f);
        for (const AlgoSpec& spec : algos) {
            FcdConfig cfg{};
            fcd_default_config(spec.backend, kQueryRadius, &cfg);
            FcdDetector* det = fcd_create(warm.first.data(), static_cast<uint32_t>(warm.first.size() / 3),
                                          warm.second.data(), static_cast<uint32_t>(warm.second.size() / 3), &cfg);
            if (det) {
                FcdDetectStats stats{};
                fcd_detect(det, warm.first.data(), kQueryRadius, nullptr, nullptr, nullptr, nullptr, &stats);
                fcd_destroy(det);
            }
        }
    }

    const std::vector<int> shearGrid = {45, 64, 128, 256, 512};
    const std::vector<int> foldGrid = {64, 90, 180, 362, 724};
    const std::vector<Scenario> suite = makeScenarios();

    std::printf("# Mesh-Scale Sweep (`%s`)\n", devName);
    std::printf("Fixed edge length h and query radius r (constant r/h), growing sheet | frozen CPU oracle | "
                "3-substep window recall | zero-copy stream timing (median of 3)\n\n");

    struct SceneRecord {
        std::string family;
        uint32_t vertices = 0;
        std::vector<RunResult> runs;
    };
    std::vector<SceneRecord> records;
    std::ostringstream json;
    json << std::fixed << std::setprecision(4) << "{\n  \"device\": \"" << jsonEscape(devName) << "\",\n  \"scenes\": [";
    bool firstScene = true;

    for (const std::string& family : families) {
        const std::vector<int>& grid = (family == "fold") ? foldGrid : shearGrid;
        for (int gridN : grid) {
            const uint32_t verts = static_cast<uint32_t>(gridN) * gridN * (family == "fold" ? 1u : 2u);
            if (maxVerts && verts > maxVerts) continue;

            const auto tScene = std::chrono::steady_clock::now();
            const SweepScene sc = (family == "shear") ? makeShear(gridN)
                                : (family == "fold")  ? makeFold(gridN)
                                                      : makeShuffled(gridN);
            const uint32_t vCount = static_cast<uint32_t>(sc.restPos.size() / 3);
            const uint32_t fCount = static_cast<uint32_t>(sc.faces.size() / 3);
            const fcd::CollisionMesh mesh(sc.restPos.data(), vCount, sc.faces.data(), fCount);
            std::vector<std::vector<float>> frames(kSteps);
            for (int s = 0; s < kSteps; ++s) frames[s] = sc.makeFrame(s);

            if (!sc.anchor.empty() && !matchesSuite(sc, frames, suite)) {
                std::fprintf(stderr, "ERROR: %s gridN=%d differs from Suite scene '%s'\n",
                             family.c_str(), gridN, sc.anchor.c_str());
                return 3;
            }

            std::vector<std::future<ExactOracleResult>> pending;
            for (int es : kEvalSteps) {
                pending.push_back(std::async(std::launch::async, [&mesh, &frames, es]() {
                    return oracle::evaluate(mesh, frames[es], kQueryRadius, 4);
                }));
            }
            std::vector<ExactOracleResult> oracles;
            double inRadius = 0.0;
            for (auto& p : pending) {
                oracles.push_back(p.get());
                inRadius += static_cast<double>(oracles.back().vtAllCount + oracles.back().eeAllCount);
            }
            inRadius /= static_cast<double>(kEvalSteps.size());
            std::fprintf(stderr, "[%s %s] scene + oracle %.1f s\n", family.c_str(),
                         verticesLabel(vCount).c_str(), secondsSince(tScene));

            std::printf("### %s — %s (`%uV`, `%uF`, `%uE`, h = %.2f mm, r/h = %.2f%s)\n",
                        family.c_str(), verticesLabel(vCount).c_str(), mesh.vertexCount, mesh.faceCount,
                        mesh.edgeCount, 1000.0 * sc.edgeLen, kQueryRadius / sc.edgeLen,
                        sc.anchor.empty() ? "" : (", = Suite `" + sc.anchor + "`").c_str());
            std::printf("Oracle in-radius pairs per vertex: %.3f\n\n", inRadius / static_cast<double>(vCount));
            std::printf("| Backend | GPU ms/step | ns / vertex | VT crit | EE crit | VT Top-4 | EE Top-4 | Invalid | Dropped (max/step) | Setup ms | Device MiB |\n");
            std::printf("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");

            SceneRecord rec;
            rec.family = family;
            rec.vertices = vCount;
            if (!firstScene) json << ",";
            firstScene = false;
            json << "\n    {\"family\": \"" << family << "\", \"grid_n\": " << gridN
                 << ", \"vertices\": " << mesh.vertexCount << ", \"faces\": " << mesh.faceCount
                 << ", \"edges\": " << mesh.edgeCount << ", \"edge_len_mm\": " << 1000.0 * sc.edgeLen
                 << ", \"in_radius_pairs_per_vertex\": " << inRadius / static_cast<double>(vCount)
                 << ", \"anchor\": \"" << jsonEscape(sc.anchor) << "\", \"results\": [";

            for (size_t aIdx = 0; aIdx < algos.size(); ++aIdx) {
                const auto tAlgo = std::chrono::steady_clock::now();
                RunResult r;
                if (!runAlgo(algos[aIdx], sc, mesh, frames, oracles, r)) return 3;
                std::fprintf(stderr, "  %-24s %.1f s\n", r.label.c_str(), secondsSince(tAlgo));
                std::printf("| %-23s | %7.3f | %6.2f | %5.1f%% | %5.1f%% | %5.1f%% | %5.1f%% | %d | %llu | %8.1f | %7.1f |\n",
                            r.label.c_str(), r.ms, 1.0e6 * r.ms / static_cast<double>(vCount),
                            r.vtCrit, r.eeCrit, r.vtTop, r.eeTop, r.invalid,
                            static_cast<unsigned long long>(r.droppedMax), r.setupMs, r.deviceMiB);
                std::fflush(stdout);
                json << (aIdx ? "," : "") << "\n      {\"backend\": \"" << jsonEscape(r.label) << "\""
                     << ", \"gpu_ms\": " << r.ms << ", \"vt_crit\": " << r.vtCrit << ", \"ee_crit\": " << r.eeCrit
                     << ", \"vt_top4\": " << r.vtTop << ", \"ee_top4\": " << r.eeTop
                     << ", \"invalid\": " << r.invalid << ", \"dropped_max\": " << r.droppedMax
                     << ", \"pairs_per_step\": " << r.pairsPerStep << ", \"setup_ms\": " << r.setupMs
                     << ", \"device_mib\": " << r.deviceMiB << "}";
                rec.runs.push_back(r);
            }
            json << "\n    ]}";
            std::printf("\n");
            records.push_back(std::move(rec));
        }
    }
    json << "\n  ]\n}\n";

    // Summary: GPU ms/step per backend across scales, and the log-log slope from the smallest to
    // the largest scale (1.0 = linear in the element count).
    for (const std::string& family : families) {
        std::vector<const SceneRecord*> rows;
        for (const SceneRecord& r : records) {
            if (r.family == family) rows.push_back(&r);
        }
        if (rows.empty()) continue;
        std::printf("### Summary — %s: GPU ms/step\n| Backend |", family.c_str());
        for (const SceneRecord* r : rows) std::printf(" %s |", verticesLabel(r->vertices).c_str());
        std::printf(" Slope |\n|---|");
        for (size_t i = 0; i < rows.size(); ++i) std::printf("---:|");
        std::printf("---:|\n");
        for (size_t a = 0; a < algos.size(); ++a) {
            std::printf("| %-23s |", algos[a].label.c_str());
            for (const SceneRecord* r : rows) std::printf(" %7.3f |", r->runs[a].ms);
            double slope = 0.0;
            if (rows.size() >= 2) {
                const SceneRecord* lo = rows.front();
                const SceneRecord* hi = rows.back();
                slope = std::log(hi->runs[a].ms / lo->runs[a].ms)
                      / std::log(static_cast<double>(hi->vertices) / static_cast<double>(lo->vertices));
            }
            std::printf(" %4.2f |\n", slope);
        }
        std::printf("\n");
    }

    if (!jsonPath.empty()) {
        std::ofstream out(jsonPath);
        out << json.str();
        if (!out) {
            std::fprintf(stderr, "ERROR: could not write %s\n", jsonPath.c_str());
            return 2;
        }
    }
    return 0;
}
