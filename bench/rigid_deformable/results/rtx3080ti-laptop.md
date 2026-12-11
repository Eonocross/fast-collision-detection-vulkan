# Rigid-deformable boundary results: RTX 3080 Ti Laptop

Backend: `78752e90b90d26572af417c03421430053388006` (main after #140).
Main was subsequently integrated through `6a33eb9` (#141 scale sweep); the measured
CUDA/core sources, build script, oracle and this benchmark are unchanged by that merge.
Benchmark source: `a54fdc61c11385edfc0ac4df23a41681fc27d257`.
Windows, CUDA 12.4.99, driver 596.08, MSVC 19.44, `sm_86`, K=4. AC power throughout; clocks unlocked.

Three scenes, two resolutions, both body orders, 48 frames and three quality repeats: **8,640 frame/backend observations**. No malformed, truncated or non-oracle output pairs. BVH8 misses 15 global EE critical slots and 24 global EE Top-4 slots across the three repeats (all in platen scenes); VT has no global misses. Its lowest aggregate EE critical recall is 99.999788%, and EE Top-4 is 99.999710%. The [pair audit](rtx3080ti-laptop-bvh8-audit.txt) reproduces the seven affected scene/frame/order cases using the original frozen oracle groups, with identical counts to this harness. Selected alternatives lie slightly farther away under the oracle distance, outside its tie tolerance. The benchmark retains these misses and does not relax that tolerance. Independent cross-body targets have different denominators; near-perfect global recall does not imply full inter-body contact coverage.

These are prescribed, discrete solid-boundary trajectories. They do not establish contact-solver stability, tetrahedral interior coverage, or CCD. See [the method](../README.md) for geometry, ownership and scoring definitions.

## Main observations

At n=24, fast ST-KNN is 1.38-1.80x as fast as BVH8 across the six
scene/order cases (speedup = BVH8 time / backend time). At n=12 it is slower:
0.76-0.95x. Meshlet fast ranges from 1.09-1.54x at n=24 and 0.93-1.01x at n=12.
These timings compare existing backends and must be read with their recall losses.

The n=24 sphere has 100% global critical recall with BVH8, but only 66.932%
independently ranked cross-body VT critical recall. Reversing body order changes
its cross-body EE critical recall from 100% to 56.467%, while all exhaustive
cross-body pair counts remain unchanged. Canonical ownership and competition for
a global four-slot budget matter even on closed solid boundaries. Approximate
backends can sometimes score higher on the cross-body target by returning a
different set; that does not make them more exact on the global target.

Cold start also matters. On the n=24 sphere in normal order, ST-KNN at stride 2
has 98.724% / 99.465% aggregate global VT / EE critical recall, but its worst
frame is 65.695% / 78.797%. The report retains frame zero rather than hiding it
inside a temporal scoring window.

## Reading the tables

Recall is a slot-weighted percentage across frames and repeats, including cold start. `critical` means the critical subset of Top-4; `all-critical` includes every in-radius cross-body pair with d < r/2. Each VT/EE cell lists those two metrics separately. Empty frames add no slots. The JSON includes counts, missing slots and worst nonempty frame for all ten metrics.

Time is median GPU ms per frame. Speedup is the median of six within-repeat BVH8/backend ratios: values below 1 are slower. Both the qualification batch (Q) and a separate timing-only confirmation (C) are retained. Confirmation had no concurrent CPU tests/builds; qualification did. Ranges are observed min/max ratios, not confidence intervals. Construction, upload, CPU oracle and readback are excluded; both contact and separated frames and same-body queries are included.

The [JSON](rtx3080ti-laptop.json) includes metadata and complete summaries; [raw timings](rtx3080ti-laptop-timing.csv) and [compressed raw quality rows](rtx3080ti-laptop-quality.csv.gz) retain every sample. The archive is plain CSV after gzip decompression.

## n=12, normal body order

| Scene | Backend | Global critical VT / EE % | Global Top-4 VT / EE % | Cross critical VT / EE % | Cross Top-4 VT / EE % | Cross all-critical VT / EE % |
|---|---|---:|---:|---:|---:|---:|
| sliding_platen | bvh8_exact | 100.000000 / 100.000000 | 100.000000 / 100.000000 | 100.000000 / 100.000000 | 93.929460 / 100.000000 | 90.194076 / 51.416719 |
| sliding_platen | st_knn_s2 | 100.000000 / 100.000000 | 99.810734 / 99.747230 | 100.000000 / 100.000000 | 93.922877 / 99.962646 | 90.194076 / 51.416719 |
| sliding_platen | st_knn_fast_s6 | 100.000000 / 99.956868 | 99.502577 / 99.472926 | 100.000000 / 99.956868 | 92.543149 / 98.891419 | 90.194076 / 51.416719 |
| sliding_platen | meshlet_fast | 100.000000 / 99.977165 | 99.952443 / 99.897664 | 100.000000 / 99.977165 | 93.712232 / 99.667426 | 90.194076 / 51.412805 |
| sliding_platen | meshlet_high | 100.000000 / 99.977165 | 99.952443 / 99.943549 | 100.000000 / 99.977165 | 93.712232 / 99.671041 | 90.194076 / 51.412805 |
| rolling_sphere | bvh8_exact | 100.000000 / 100.000000 | 100.000000 / 100.000000 | 100.000000 / 100.000000 | 81.278962 / 100.000000 | 85.851319 / 41.039427 |
| rolling_sphere | st_knn_s2 | 98.940270 / 99.557561 | 99.548709 / 99.638812 | 100.000000 / 100.000000 | 80.558130 / 98.475783 | 85.851319 / 41.039427 |
| rolling_sphere | st_knn_fast_s6 | 98.837715 / 99.095360 | 99.410498 / 98.991825 | 100.000000 / 100.000000 | 80.424261 / 98.874644 | 85.851319 / 41.039427 |
| rolling_sphere | meshlet_fast | 100.000000 / 99.608063 | 99.967416 / 98.037054 | 100.000000 / 100.000000 | 80.568428 / 97.606838 | 85.851319 / 41.039427 |
| rolling_sphere | meshlet_high | 100.000000 / 99.947303 | 99.967416 / 99.344179 | 100.000000 / 100.000000 | 80.568428 / 97.564103 | 85.851319 / 41.039427 |
| squeezing_jaws | bvh8_exact | 100.000000 / 100.000000 | 100.000000 / 100.000000 | 100.000000 / 100.000000 | 97.973784 / 100.000000 | 90.028141 / 70.309504 |
| squeezing_jaws | st_knn_s2 | 100.000000 / 100.000000 | 99.736667 / 99.895271 | 100.000000 / 100.000000 | 96.979930 / 99.549539 | 90.028141 / 70.309504 |
| squeezing_jaws | st_knn_fast_s6 | 100.000000 / 100.000000 | 99.645586 / 99.539560 | 100.000000 / 100.000000 | 96.526698 / 98.908224 | 90.028141 / 70.309504 |
| squeezing_jaws | meshlet_fast | 100.000000 / 100.000000 | 99.703396 / 99.700013 | 100.000000 / 100.000000 | 96.125305 / 97.944475 | 90.028141 / 70.309504 |
| squeezing_jaws | meshlet_high | 100.000000 / 100.000000 | 99.703396 / 99.771155 | 100.000000 / 100.000000 | 96.125305 / 98.077242 | 90.028141 / 70.309504 |

| Scene | Backend | Q ms | Q speedup | C ms | C speedup | C speedup range |
|---|---|---:|---:|---:|---:|---:|
| sliding_platen | bvh8_exact | 0.078136 | 1.000x | 0.077855 | 1.000x | 1.000-1.000x |
| sliding_platen | st_knn_s2 | 0.089926 | 0.870x | 0.090143 | 0.866x | 0.862-0.879x |
| sliding_platen | st_knn_fast_s6 | 0.084030 | 0.930x | 0.084735 | 0.923x | 0.918-0.942x |
| sliding_platen | meshlet_fast | 0.081751 | 0.956x | 0.081375 | 0.957x | 0.956-1.199x |
| sliding_platen | meshlet_high | 0.091122 | 0.858x | 0.090743 | 0.858x | 0.857-1.146x |
| rolling_sphere | bvh8_exact | 0.083161 | 1.000x | 0.083401 | 1.000x | 1.000-1.000x |
| rolling_sphere | st_knn_s2 | 0.109397 | 0.762x | 0.109959 | 0.759x | 0.749-0.760x |
| rolling_sphere | st_knn_fast_s6 | 0.091298 | 0.915x | 0.094008 | 0.889x | 0.799-0.921x |
| rolling_sphere | meshlet_fast | 0.087345 | 0.952x | 0.087490 | 0.953x | 0.952-0.954x |
| rolling_sphere | meshlet_high | 0.097025 | 0.857x | 0.097001 | 0.860x | 0.855-0.861x |
| squeezing_jaws | bvh8_exact | 0.072978 | 1.000x | 0.073156 | 1.000x | 1.000-1.000x |
| squeezing_jaws | st_knn_s2 | 0.088407 | 0.832x | 0.088381 | 0.828x | 0.799-0.884x |
| squeezing_jaws | st_knn_fast_s6 | 0.081841 | 0.902x | 0.081696 | 0.901x | 0.866-0.964x |
| squeezing_jaws | meshlet_fast | 0.078065 | 0.935x | 0.078148 | 0.936x | 0.936-1.001x |
| squeezing_jaws | meshlet_high | 0.089660 | 0.814x | 0.089838 | 0.814x | 0.814-0.871x |

## n=12, reversed body order

| Scene | Backend | Global critical VT / EE % | Global Top-4 VT / EE % | Cross critical VT / EE % | Cross Top-4 VT / EE % | Cross all-critical VT / EE % |
|---|---|---:|---:|---:|---:|---:|
| sliding_platen | bvh8_exact | 100.000000 / 100.000000 | 100.000000 / 99.999710 | 100.000000 / 100.000000 | 93.929460 / 91.940638 | 90.194076 / 78.878366 |
| sliding_platen | st_knn_s2 | 100.000000 / 100.000000 | 99.813136 / 99.868380 | 100.000000 / 100.000000 | 93.903129 / 91.945738 | 90.194076 / 78.878366 |
| sliding_platen | st_knn_fast_s6 | 100.000000 / 100.000000 | 99.515787 / 99.517327 | 100.000000 / 100.000000 | 92.519452 / 90.539897 | 90.194076 / 78.878366 |
| sliding_platen | meshlet_fast | 100.000000 / 100.000000 | 99.952443 / 99.946617 | 100.000000 / 100.000000 | 93.712232 / 91.865842 | 90.194076 / 78.878366 |
| sliding_platen | meshlet_high | 100.000000 / 100.000000 | 99.952443 / 99.971278 | 100.000000 / 100.000000 | 93.712232 / 91.908340 | 90.194076 / 78.878366 |
| rolling_sphere | bvh8_exact | 100.000000 / 100.000000 | 100.000000 / 100.000000 | 100.000000 / 100.000000 | 81.278962 / 80.967600 | 85.851319 / 82.616487 |
| rolling_sphere | st_knn_s2 | 98.890546 / 99.625857 | 99.547080 / 99.655308 | 99.720670 / 100.000000 | 80.383071 / 80.625964 | 85.611511 / 82.616487 |
| rolling_sphere | st_knn_fast_s6 | 98.775561 / 99.169532 | 99.453944 / 99.024617 | 99.813780 / 100.000000 | 80.444856 / 80.853721 | 85.691447 / 82.616487 |
| rolling_sphere | meshlet_fast | 100.000000 / 99.588010 | 99.967416 / 98.048239 | 100.000000 / 100.000000 | 80.568428 / 80.284329 | 85.851319 / 82.616487 |
| rolling_sphere | meshlet_high | 100.000000 / 99.948096 | 99.967416 / 99.328224 | 100.000000 / 100.000000 | 80.568428 / 80.306370 | 85.851319 / 82.616487 |
| squeezing_jaws | bvh8_exact | 100.000000 / 100.000000 | 100.000000 / 100.000000 | 100.000000 / 100.000000 | 97.973784 / 94.758813 | 90.028141 / 61.721344 |
| squeezing_jaws | st_knn_s2 | 100.000000 / 100.000000 | 99.739617 / 99.875377 | 100.000000 / 100.000000 | 96.974746 / 94.059337 | 90.028141 / 61.721344 |
| squeezing_jaws | st_knn_fast_s6 | 100.000000 / 100.000000 | 99.639687 / 99.478301 | 100.000000 / 100.000000 | 96.512627 / 93.179756 | 90.028141 / 61.721344 |
| squeezing_jaws | meshlet_fast | 100.000000 / 100.000000 | 99.703396 / 99.680667 | 100.000000 / 100.000000 | 96.125305 / 92.213613 | 90.028141 / 61.721344 |
| squeezing_jaws | meshlet_high | 100.000000 / 100.000000 | 99.703396 / 99.783964 | 100.000000 / 100.000000 | 96.125305 / 92.734380 | 90.028141 / 61.721344 |

| Scene | Backend | Q ms | Q speedup | C ms | C speedup | C speedup range |
|---|---|---:|---:|---:|---:|---:|
| sliding_platen | bvh8_exact | 0.072349 | 1.000x | 0.072590 | 1.000x | 1.000-1.000x |
| sliding_platen | st_knn_s2 | 0.090624 | 0.802x | 0.100954 | 0.720x | 0.667-0.803x |
| sliding_platen | st_knn_fast_s6 | 0.083792 | 0.863x | 0.095025 | 0.764x | 0.727-0.861x |
| sliding_platen | meshlet_fast | 0.078053 | 0.927x | 0.078236 | 0.928x | 0.927-0.928x |
| sliding_platen | meshlet_high | 0.086066 | 0.841x | 0.086280 | 0.841x | 0.841-0.842x |
| rolling_sphere | bvh8_exact | 0.089948 | 1.000x | 0.088490 | 1.000x | 1.000-1.000x |
| rolling_sphere | st_knn_s2 | 0.111626 | 0.809x | 0.113795 | 0.780x | 0.715-0.807x |
| rolling_sphere | st_knn_fast_s6 | 0.093713 | 0.970x | 0.101604 | 0.910x | 0.710-0.978x |
| rolling_sphere | meshlet_fast | 0.087673 | 1.026x | 0.087885 | 1.007x | 1.005-1.090x |
| rolling_sphere | meshlet_high | 0.097725 | 0.920x | 0.097949 | 0.904x | 0.903-0.978x |
| squeezing_jaws | bvh8_exact | 0.076633 | 1.000x | 0.076836 | 1.000x | 1.000-1.000x |
| squeezing_jaws | st_knn_s2 | 0.094015 | 0.854x | 0.087995 | 0.873x | 0.853-0.877x |
| squeezing_jaws | st_knn_fast_s6 | 0.089471 | 0.917x | 0.080744 | 0.952x | 0.926-0.982x |
| squeezing_jaws | meshlet_fast | 0.080451 | 0.953x | 0.080670 | 0.952x | 0.952-1.020x |
| squeezing_jaws | meshlet_high | 0.091886 | 0.834x | 0.092096 | 0.834x | 0.834-0.857x |

## n=24, normal body order

| Scene | Backend | Global critical VT / EE % | Global Top-4 VT / EE % | Cross critical VT / EE % | Cross Top-4 VT / EE % | Cross all-critical VT / EE % |
|---|---|---:|---:|---:|---:|---:|
| sliding_platen | bvh8_exact | 100.000000 / 99.999855 | 100.000000 / 99.999843 | 90.561097 / 100.000000 | 73.813085 / 99.984738 | 64.414714 / 28.940804 |
| sliding_platen | st_knn_s2 | 99.460680 / 99.722631 | 98.626308 / 99.197210 | 90.646870 / 100.000000 | 73.061326 / 99.953261 | 64.475723 / 28.940804 |
| sliding_platen | st_knn_fast_s6 | 99.335556 / 99.423783 | 98.580564 / 98.412384 | 90.628653 / 99.811523 | 73.226695 / 96.044018 | 64.470324 / 28.940804 |
| sliding_platen | meshlet_fast | 99.982220 / 99.907697 | 99.748681 / 99.732740 | 90.561097 / 99.903126 | 72.757036 / 99.679502 | 64.414714 / 28.940804 |
| sliding_platen | meshlet_high | 99.982220 / 99.986890 | 99.748681 / 99.933021 | 90.561097 / 99.924214 | 72.757036 / 99.729739 | 64.414714 / 28.940804 |
| rolling_sphere | bvh8_exact | 100.000000 / 100.000000 | 100.000000 / 100.000000 | 66.932084 / 100.000000 | 22.211344 / 100.000000 | 45.757285 / 20.210526 |
| rolling_sphere | st_knn_s2 | 98.724213 / 99.464670 | 97.703007 / 99.285963 | 68.805621 / 100.000000 | 22.098209 / 96.980783 | 47.038104 / 20.210526 |
| rolling_sphere | st_knn_fast_s6 | 98.409408 / 99.001071 | 97.456469 / 98.685632 | 69.086651 / 98.746142 | 22.002480 / 94.491401 | 47.230227 / 20.210526 |
| rolling_sphere | meshlet_fast | 99.999830 / 99.469277 | 99.995325 / 99.399629 | 66.932084 / 99.421296 | 21.963318 / 97.704049 | 45.757285 / 20.210526 |
| rolling_sphere | meshlet_high | 99.999830 / 99.957301 | 99.995325 / 99.883089 | 66.932084 / 99.729938 | 21.963318 / 98.036247 | 45.757285 / 20.210526 |
| squeezing_jaws | bvh8_exact | 100.000000 / 100.000000 | 100.000000 / 100.000000 | 99.699801 / 100.000000 | 95.201783 / 99.776619 | 65.468015 / 42.414934 |
| squeezing_jaws | st_knn_s2 | 99.592781 / 99.767110 | 99.242124 / 99.457311 | 99.699801 / 100.000000 | 92.814457 / 97.252157 | 65.468015 / 42.414934 |
| squeezing_jaws | st_knn_fast_s6 | 99.468274 / 99.320347 | 99.025135 / 98.890901 | 99.697381 / 100.000000 | 92.212904 / 96.558946 | 65.468015 / 42.414934 |
| squeezing_jaws | meshlet_fast | 100.000000 / 99.914412 | 99.650567 / 99.605363 | 99.699801 / 100.000000 | 93.122430 / 97.567916 | 65.468015 / 42.414934 |
| squeezing_jaws | meshlet_high | 100.000000 / 99.995903 | 99.650567 / 99.771373 | 99.699801 / 100.000000 | 93.122430 / 97.660401 | 65.468015 / 42.414934 |

| Scene | Backend | Q ms | Q speedup | C ms | C speedup | C speedup range |
|---|---|---:|---:|---:|---:|---:|
| sliding_platen | bvh8_exact | 0.127283 | 1.000x | 0.129331 | 1.000x | 1.000-1.000x |
| sliding_platen | st_knn_s2 | 0.105286 | 1.213x | 0.101131 | 1.274x | 1.258-1.313x |
| sliding_platen | st_knn_fast_s6 | 0.086676 | 1.483x | 0.087514 | 1.507x | 1.439-1.553x |
| sliding_platen | meshlet_fast | 0.105420 | 1.216x | 0.107992 | 1.197x | 1.133-1.275x |
| sliding_platen | meshlet_high | 0.118317 | 1.082x | 0.120313 | 1.080x | 1.026-1.115x |
| rolling_sphere | bvh8_exact | 0.117667 | 1.000x | 0.120194 | 1.000x | 1.000-1.000x |
| rolling_sphere | st_knn_s2 | 0.095913 | 1.247x | 0.095825 | 1.222x | 1.141-1.277x |
| rolling_sphere | st_knn_fast_s6 | 0.085128 | 1.372x | 0.087207 | 1.378x | 1.347-1.403x |
| rolling_sphere | meshlet_fast | 0.104684 | 1.153x | 0.105422 | 1.143x | 1.030-1.192x |
| rolling_sphere | meshlet_high | 0.114386 | 1.031x | 0.115876 | 1.039x | 0.970-1.067x |
| squeezing_jaws | bvh8_exact | 0.167391 | 1.000x | 0.168129 | 1.000x | 1.000-1.000x |
| squeezing_jaws | st_knn_s2 | 0.101714 | 1.623x | 0.101512 | 1.642x | 1.586-1.667x |
| squeezing_jaws | st_knn_fast_s6 | 0.089857 | 1.865x | 0.093417 | 1.804x | 1.695-1.881x |
| squeezing_jaws | meshlet_fast | 0.109868 | 1.559x | 0.109330 | 1.539x | 1.402-1.610x |
| squeezing_jaws | meshlet_high | 0.118489 | 1.422x | 0.119075 | 1.412x | 1.329-1.441x |

## n=24, reversed body order

| Scene | Backend | Global critical VT / EE % | Global Top-4 VT / EE % | Cross critical VT / EE % | Cross Top-4 VT / EE % | Cross all-critical VT / EE % |
|---|---|---:|---:|---:|---:|---:|
| sliding_platen | bvh8_exact | 100.000000 / 99.999788 | 100.000000 / 99.999878 | 90.561097 / 88.544351 | 73.813085 / 67.646829 | 64.414714 / 50.730658 |
| sliding_platen | st_knn_s2 | 99.459548 / 99.727254 | 98.663450 / 99.396070 | 90.633207 / 88.539357 | 73.275637 / 67.555817 | 64.466005 / 50.730086 |
| sliding_platen | st_knn_fast_s6 | 99.358330 / 99.443750 | 98.615662 / 98.954420 | 90.622580 / 88.288693 | 73.229735 / 67.398465 | 64.464385 / 50.701859 |
| sliding_platen | meshlet_fast | 99.982220 / 99.879881 | 99.748681 / 99.368532 | 90.561097 / 88.312661 | 72.757036 / 64.462912 | 64.414714 / 50.691178 |
| sliding_platen | meshlet_high | 99.982220 / 99.973966 | 99.748681 / 99.661705 | 90.561097 / 88.326309 | 72.757036 / 65.966257 | 64.414714 / 50.695756 |
| rolling_sphere | bvh8_exact | 100.000000 / 100.000000 | 100.000000 / 100.000000 | 66.932084 / 56.467198 | 22.211344 / 10.084428 | 45.757285 / 38.959064 |
| rolling_sphere | st_knn_s2 | 98.718483 / 99.464618 | 97.716033 / 99.300892 | 68.836846 / 57.744250 | 21.989426 / 10.398687 | 47.059451 / 39.840156 |
| rolling_sphere | st_knn_fast_s6 | 98.388304 / 98.998638 | 97.467178 / 98.713227 | 68.961749 / 57.823360 | 21.935035 / 11.006098 | 47.144839 / 39.894737 |
| rolling_sphere | meshlet_fast | 99.999830 / 99.437438 | 99.995325 / 99.363588 | 66.932084 / 55.856925 | 21.963318 / 10.771576 | 45.757285 / 38.538012 |
| rolling_sphere | meshlet_high | 99.999830 / 99.953308 | 99.995325 / 99.882930 | 66.932084 / 55.856925 | 21.963318 / 10.310350 | 45.757285 / 38.538012 |
| squeezing_jaws | bvh8_exact | 100.000000 / 100.000000 | 100.000000 / 100.000000 | 99.699801 / 93.504188 | 95.201783 / 83.732421 | 65.468015 / 32.885231 |
| squeezing_jaws | st_knn_s2 | 99.581127 / 99.762514 | 99.231698 / 99.614063 | 99.699801 / 93.494634 | 92.797368 / 82.439801 | 65.468015 / 32.882058 |
| squeezing_jaws | st_knn_fast_s6 | 99.468606 / 99.303536 | 99.025078 / 99.046498 | 99.699398 / 93.468892 | 92.192217 / 81.635976 | 65.468015 / 32.874031 |
| squeezing_jaws | meshlet_fast | 100.000000 / 99.917031 | 99.650395 / 99.656611 | 99.699801 / 93.434126 | 93.122969 / 81.301873 | 65.468015 / 32.861991 |
| squeezing_jaws | meshlet_high | 100.000000 / 99.992401 | 99.650395 / 99.790631 | 99.699801 / 93.441292 | 93.122969 / 81.670116 | 65.468015 / 32.863671 |

| Scene | Backend | Q ms | Q speedup | C ms | C speedup | C speedup range |
|---|---|---:|---:|---:|---:|---:|
| sliding_platen | bvh8_exact | 0.128155 | 1.000x | 0.132413 | 1.000x | 1.000-1.000x |
| sliding_platen | st_knn_s2 | 0.090693 | 1.425x | 0.089774 | 1.442x | 1.351-1.488x |
| sliding_platen | st_knn_fast_s6 | 0.078000 | 1.650x | 0.080910 | 1.641x | 1.625-1.664x |
| sliding_platen | meshlet_fast | 0.106489 | 1.235x | 0.108389 | 1.229x | 1.117-1.271x |
| sliding_platen | meshlet_high | 0.118455 | 1.088x | 0.120041 | 1.108x | 1.047-1.120x |
| rolling_sphere | bvh8_exact | 0.110325 | 1.000x | 0.112100 | 1.000x | 1.000-1.000x |
| rolling_sphere | st_knn_s2 | 0.091991 | 1.203x | 0.092377 | 1.212x | 1.190-1.226x |
| rolling_sphere | st_knn_fast_s6 | 0.080929 | 1.381x | 0.081325 | 1.378x | 1.349-1.439x |
| rolling_sphere | meshlet_fast | 0.104293 | 1.103x | 0.104558 | 1.087x | 0.982-1.168x |
| rolling_sphere | meshlet_high | 0.113990 | 0.978x | 0.115688 | 0.977x | 0.920-1.030x |
| squeezing_jaws | bvh8_exact | 0.157551 | 1.000x | 0.158508 | 1.000x | 1.000-1.000x |
| squeezing_jaws | st_knn_s2 | 0.101116 | 1.555x | 0.102129 | 1.565x | 1.232-1.579x |
| squeezing_jaws | st_knn_fast_s6 | 0.090169 | 1.751x | 0.089988 | 1.761x | 1.709-1.809x |
| squeezing_jaws | meshlet_fast | 0.107746 | 1.472x | 0.108065 | 1.453x | 1.381-1.552x |
| squeezing_jaws | meshlet_high | 0.117891 | 1.338x | 0.118451 | 1.336x | 1.308-1.378x |
