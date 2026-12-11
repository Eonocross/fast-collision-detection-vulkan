# Failure modes (Paper RFC #115 §2)

The scoreboard grades detectors on smooth trajectories. This harness probes the three failure
modes the paper's limitations section claims are *statically detectable or bounded*: a
discontinuous frame (teleport), high-valence poles and sliver triangles, and the cost of the
topology-change fallback.

It builds its own meshes and trajectories, drives every backend through the public C API, and
grades each step against the same frozen CPU spatial-hash oracle as `fcd-bench-cuda`
(`cuda/bench/oracle.hpp`). It does not touch the Suite v3 scenes, the scoreboard, or any kernel.

## Run it

```bash
bash scripts/build_cuda.sh              # builds .build/cuda/libFastCollisionCUDA.so
bash scripts/run_failure_modes.sh       # all four experiments
bash scripts/run_failure_modes.sh --only teleport,pole
```

Output is Markdown on stdout; the numbers behind the paper paragraph are in
[`results/gb10.md`](results/gb10.md) (NVIDIA GB10, sm_121).

## What each experiment measures

| Experiment | Setup | Reported |
|---|---|---|
| `teleport` | Two 40x40 sheets (h = 10.26 mm, r = 7.5 mm, r/h = 0.73) close from 10 mm to 1.5 mm in 8 steps and hold; layer A jumps on step 12 (a hash step for stride 2 and 6) or step 13 (off-hash, so only the CFL motion check can notice it). Jumps: slide by 2 r, slide by 10 r (7.3 h), flip to the far side of the other sheet. | Per-step critical and Top-4 recall around the jump, pairs emitted on the jump step, stale pairs (emitted but outside r at that frame), malformed pairs. |
| `pole` | Fan sheet with center valence 6/8/12/24/48 under a regular sheet, at r/h = 0.73 and r/h = 2. Ring-1 edges are kept at h, so spokes are `valence*h/(2*pi)`: a high-valence pole cannot be built without slivers. | Static setup-time metrics (max valence, max aspect, min angle), oracle slot counts, critical and Top-4 recall. |
| `sliver` | Both layers are grids with short edge h and long edge `rho*h`, rho = 1/2/4/8/16, same two radii. | Same as `pole`. |
| `setup` | Two-layer grids of 2K / 8K / 32K vertices. | `fcd_create` time against one `fcd_detect`, i.e. what a topology change costs. |

## Things to know

- **Recall here is single-step**, not the scoreboard's 3-substep window: a teleport is exactly the
  case where the window would hide the damage.
- **No pair farther than `r` is emitted, by any backend, in any experiment**, and malformed pairs are
  0 everywhere: a discontinuous frame costs recall, never correctness. `bvh8` does emit pairs at
  exactly `d = r` once `r/h = 2` (60-740 per 12-step run), because its radius test is inclusive where
  the oracle's `d < r` is strict; `st-knn` and `meshlet-knn` emit none that the oracle excludes.
- **The pole family does not isolate valence from aspect.** Keeping ring edges at h forces spoke
  length `valence*h/(2*pi)`, and the quad split between rings adds its own thin triangles, so max
  aspect is not monotonic in valence. Read the two static columns together, not as independent knobs.
- **These scenes do not exercise the 1-ring crease filter.** The pole sits against a second sheet,
  so its contacts are cross-sheet; the >8-neighbour crease-filter case is covered by #118's disc
  test instead.
- **Partner density dominates mesh quality.** At `r/h = 2` the Tier-3 fast budget loses EE Top-4
  recall (89.9% at worst), and on the sliver family it loses the most on the *most regular* sheet
  (rho = 1), which is also the one with the most partners inside r. Critical recall stays at 99.7%
  or above throughout.
- **Recall varies by a few tenths of a percent between runs** (GPU thread order), so read the
  tables as "which regime loses recall", not as exact per-scene values.
