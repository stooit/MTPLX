# DeepSeek 1017: M3 Max findings and M5 handoff

Snapshot: 25 October 2026. This is an experimental research checkpoint, not a release. Read this before launching any old supervisor or benchmark.

## Verified outcome

M3 Max, 128 GiB unified memory. Best observed experimental HTTP result: **292.946 prefill / 24.425 decode tok/s**, median of three warm requests, each with **fresh KV**, 16,387 prompt tokens and 128 generated tokens. Individual warm prefill: 293.431, 292.786, 292.946. Cold prefill/decode: 180.438/13.737. Zero swap growth, minimum free memory 9%. Warming refers to the process/model, not a reused conversation KV cache. This implies roughly 56 seconds to prefill this 16K workload. We have not reached 500 prefill, have exceeded 20 experimental decode, and have not proven fastest published M3 Max implementation.

Authoritative receipt: `outputs/reports/deepseek-1017/maya-v1.1.22-audit/iq1-probe/http-indexed257-verified-artifact.json`.

The hybrid uses Maya-XS IQ1 experts, IQ2 MTP draft, original MXFP8 dense weights and Engram; revision d1fc01009f21e26157acb6858c315d0365483b72. It inherits experimental whole-FFN/prefill arithmetic. Exact equality is to our pinned experimental reference, **not a proof of original 1017 quality or conformance**. No broad coding/tool evaluation has passed. Do not advertise original-quality preservation, a production 64K agent, or UI integration of these latest gains.

## Where the work actually lives

The Git checkout is MTPLX, branch `recovery/local-source-20261017`, HEAD a1f503d25c2b194307b5f49ea91263e4b5eb2749. Most speed work is in ignored source snapshots under:

`outputs/reports/deepseek-1017/resume-20261020/mlx-stream-1017-audit/mlx-stream-maya-xsNN-*`

These are source snapshots, mostly not independent Git repositories. Scripts, shaders, receipts, rejected experiments and captured fixtures are under:

`outputs/reports/deepseek-1017/maya-v1.1.22-audit/iq1-probe/`

The complete historical ledger is `streaming-resume-20261023.json` there. The entire report tree is retained in the transfer; read actual receipts instead of reconstructing success from filenames. Some inherited owner-script scope strings are stale (e.g. raw249 labelled MXFP8); inspect the actual command/source-hash/component receipts.

Tracked/untracked Swift and Python edits implement an older MTPLX UI/native-runtime bridge. They are separate from the latest IQ1 benchmark engine. The registered DeepSeek manifest still targets an older EXL3 runtime, not the newest 257 binary. Qwen is **Qwen3.8-27B-RedTeam-Q4_K_M**, served by llama.cpp, not an MLX/MTP-accelerated Qwen implementation.

## Accepted experimental path and evidence

| Snapshot | Change | Evidence / observed result |
|---|---|---|
| 171 | Short-tail experimental CED baseline | 221.12 / 22.38 HTTP |
| 200 | Ragged expert execution | 232.29 / 21.47 HTTP |
| 206 | Direct IQ1 raw-bank projection, no affine staging | 253.01 / 23.57 HTTP |
| 217 | Preserve actual BF16 attention input storage | 260.72 / 23.66 HTTP |
| 222 | Two attention heads per SIMD | 267.74 / 22.76 HTTP |
| 231/232 | M3 Steel index-score epilogue fusion | Exact native 1.019x; 281.02 / 24.53 HTTP |
| 235/236 | Return expert output parts directly, avoid merged output | Exact native 1.011x; 284.20 / 23.76 HTTP |
| 247 + cache320 | Diagnostic worker; larger hot-expert cache, old raw decoder | 287.07 / 24.50 HTTP, no swap growth |
| 253/255 | Hoisted indexed activation row lookup, contiguous float4 reads | Exact component; combined gate/up about 3.1–3.7% faster |
| 256 | Native indexed activation loader | Every hidden byte and 66,191,360 scored F32 logits exact; native speed 0.999x, no native gain |
| 257 | Same loader plus 247 worker diagnostic support | Current best 292.95 / 24.43 HTTP; four final-head files and output token sequences match pinned experimental reference |
| 258 | Indexed loader + fused up/SwiGLU epilogue | Exact component, about 3.2–3.5% vs original pipeline; incremental gain over indexed-only 255 NOT established; not native integrated |

These are sequential observations with different runs; do not multiply component gains or add percentages. The 257 vs cache320 difference is about 2% across separate runs and merits a controlled repeat.

## Rejected, inconclusive, and useful negative findings

- Weight three-level precompute (241/242): exhaustive CPU/GPU IQ1 edge-value equality; native +5.6%, but HTTP slower (273.69/21.63). Actual controlled fresh16K 247 comparison was inconclusive. Keep original raw decoder in best profile.
- Packed 2-bit codebook (243/245): exact, no reliable incremental gain over level decoder; compiler likely removes much of nibble overhead.
- Raw tile sweeps (174, 233, 249): no general win over M32/N64/BK32. Earlier M96 loader had invalid n_reads24; repaired n_reads8 is exact but slower. All 15 corrected249 cases passed full bits/repeat/FP64, none faster.
- Down-only M64 (237): exact, native 0.984x; reject.
- Fused paired gate/up MMA (238/239): exact, flat/slower. Up-only SwiGLU epilogue (240) roughly 1–2% component gain; no native proof alone.
- Naive indexed input loads (252): exact, slower (best about 92% of current). Hoist rowmap outside K loop and use vector reads (253/255); reuse-aware combined tests are necessary because stock gathers once for both gate and up.
- Expert cache330: exact but 271.93/20.58 and 387.44 MiB swap growth; cache310: 241.46/20.18, no swap. Cache320 is the best observed compromise. Do not assume all larger caches improve speed.
- All-route wider half MMA (213): timing flat and failed unchanged quality budgets (NLL +0.004897, KL .008373, top agreement98.828%). Not admitted.
- Chunk2048 (223) changed pinned AR tokens. Earlier220 also changed CED split; neither is valid exact speed evidence.
- Two-pass attention (221), four heads/SIMD and packed attention (224), global-row half normalization fresh-weight variants (225/228), prior affine2/sparse-hole/wider bounds/input reuse variants: exactness or timing gates rejected promotion; see complete retained ledgers.
- Internal SSD is required for active weights/Engram. External is scratch/archive/download only. Internal migration did not by itself produce the large hypothesized win.
- No valid GPU hardware-counter trace was captured; earlier trace save/disk failures are not evidence of bottlenecks.
- Source changes partly adapt upstream Maya/mlx-stream concepts; attribute upstream. Do not claim invention of DSpark, expert caching, joinless APIs or fused index scoring.

## Correctness and ownership gates

One shared flock `outputs/reports/deepseek-1017/gpu-owner.lock` and reservation JSON serialize **both GPU execution and native compilation**. Inspect actual PIDs plus reservation at every update. A stale reservation is not proof of a live process. Never restart merely because polling times out.

AC and at least30% charge are required by `benchmark_power_guard.py`. Keep the scoped caffeinate and existing swap/free-memory/time guards. Whole-model gates generally permit at most512MiB swap growth/free>=3%, quiet launch>85%; components at most128MiB/free>=10%/4GiB MLX soft limit. Record growth, not accumulated system swap.

Pinned native8192 hidden SHA256: `90cb48c572845bfcaf1690443ef59e4a4b7f99ca5c8343021dfb18b6e740af13`. Native comparison covers all hidden bytes and512x129280 F32 scored logits. Pinned fresh16K final-head SHA256: `0deb4f0fac3f91affbc099d615ce204d3cf8c29754572d3c269ea109e971f6de`. Every generated128-token sequence must match experimental171 AR.

Fresh16K CED prefix13312 runs20 FFN layers plus layer20 KV-only, with3075-token tail through40layers. Latest worker context16531/outputcap2048; tested output128. It is text-only/greedy and not ready for Quantcode tools. Adapter currently rejects tool messages/tool_choice, has no full reasoning/DSML parser, no effective disconnect cancellation, and single-flight limits. Registered older UI context66560 is not proof the latest worker supports it.

## Reproduction on the M5 Ultra 256GB

1. Verify physical chip and memory using `system_profiler SPHardwareDataType` and `sysctl hw.memsize`; prior tests are ONLY M3 Max128GB. Name M5 results separately.
2. Read the backup root README, copy inventory and verification receipts. Keep the backup attached while restoring symlinked archives. Copy active model files to INTERNAL SSD before timing. The transfer includes a reusable model mirror and references to pre-existing backup models; do not blindly duplicate them.
3. Restore worktrees, preserve `.git` and dirty/untracked files, and rebuild virtual environments/native toolchains for the new host. Copied venvs/build caches/binaries are historical artifacts; Python shebangs, native dylib paths and build caches can be machine-specific.
4. Old paths are `/Users/accountuser/MTPLX`, `/Users/accountuser/.cache/mtplx-models`, and `/Volumes/Backup/MTPLX`. The apps/MTPLX path on the source is a symlink. Restore compatible paths or intentionally rewrite source/config/index/manifest references and symlinks. Never mass-replace binary weights, `.git` objects or receipt hashes. Reissue manifests and new binary hashes after rebuild.
5. Toolchains: component Python used MLX0.32.3; native lib is `.../mlxc-wheel-0.32.3/stage/lib`; Zig is `.../mlx-serve/.zig-toolchain/zig`; build cwd `.../m3-host14b/host`. Native source256 vs257 differs only worker diagnostics inherited247. Xcode is needed for full Swift UI validation. Qwen llama-server was Homebrew llama.cpp0.7.0; rebuild/revalidate on destination.
6. Rebuild source257 using `compile_native_indexed257_owned.py` after path repair and hash source snapshots. Inspect old run scripts before executing: most carry fixed M3 GPU budgets/expected exact counts. Start the same cache320/fresh16K workload for an apples-to-apples comparison. KeepM3 profile constants for this initial comparison; then vary256GBcache separately.
7. Re-run native256 exact ABBA and257 HTTP correctness, followed by longer coding/tool validation. Source binaries alone are not deployment. M5 matrix hardware may offer new paths (NAX) unavailable onM3; independently port/gate them rather than assuming M3 Steel is optimal.
8. Next optimization: controlled257repeat, then measure258 fused SwiGLU incrementally against255 indexed-only, native gate if worthwhile. More memory may allow near/full expert residency and remove cold streaming. Benchmark multiple contexts and first-request vs warm explicitly.

## Other models / downloads

User requested Orcarouter abliterated1017 Mix128G and ISTA-DASLab GSQ-RCO GGUF variants (Strata ecosystem) as next targets. Downloads are under `/Volumes/Backup/MTPLX/model-staging/deepseek-1017-next`; pinned manifests/status/downloader scripts are in `next-model-targets-20261024`. Model marketing quality/speed claims were not validated here. Qwen GGUF already lives at `/Volumes/Backup/MTPLX/quant-sentinel/models/Qwen3.8-27B-RedTeam-Q4_K_M.gguf`.

Engram payload reuse reconstruction **failed full verification**, despite sampled range equality. Never count111GB saved or assume identity. The normal downloader queue remains authoritative and continues unchanged. Finished canonical files are checksum verified; `.part` files are incomplete. Do not unplug the drive while the downloader or backup writer is active. Destination can run the resumable downloader after credentials/network setup; no credentials are embedded in public docs.

## Commit readiness

A WIP checkpoint is appropriate now. A polished/upstreamable speed PR is not ready. Most actual speed changes are ignored snapshots, so committing only tracked Swift/Python files would omit the optimizations. First checkpoint documentation, exact source subset/attribution, scripts and immutable manifests; keep huge models, dumps, venvs, caches and personal runtime configuration outsideGit. Extract the accepted changes against a pinned mlx-stream upstream base into the fork/submodule/vendor package actually owning those kernels. Separate UI/runtime bridge tests from engine patches and experimental fixtures. Do not automatically promote rejected or only component-proven variants.

The backup preserves all source history and dirty work without committing or pushing it. Local branch contains earlier upstream merges; freshness against current remote heads must be checked explicitly before claiming current upstream. A future integration should include tool/reasoning/SSE cancellation/context/UI contract tests and package reproducible runtime launch controls.
