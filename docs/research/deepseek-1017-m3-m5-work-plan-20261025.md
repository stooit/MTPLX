# Parallel M3 Max / M5 Ultra handoff

This is the user's agreed plan: send a usable research pack to the M5 Ultra so it can work independently while the M3 continues. Exchange findings and patches, then converge on a shared implementation with measured hardware-specific settings. Neither machine should silently change the other's baseline or label isolated component results as full-model gains.

## Common baseline and shared requirements

- M3 reference machine: M3 Max128GiB. New machine: user-reported M5 Ultra256GB; verify chip, GPU cores, RAM, OS, SSD and power on arrival. Never relabel M5 numbers as M3 gains.
- Best observed M3 experimental HTTP result:292.946 prefill /24.425 decode tok/s, fresh16,387-token prompt/128 output, median three warm process runs, zero swap growth. Model: IQ1 experts/IQ2 draft/MXFP8 dense and Engram. It is a quantized hybrid, distinct from the abliterated download, and original1017 quality remains unproven.
- Source257 plus pinned binary/source receipts is the measured best observed prefill path. Source256 native ABBA was exact but flat. Source258 indexed+SwiGLU fusion is component-only and has no demonstrated incremental full-model gain. Read the comprehensive handoff and David Tai quality plan before choosing candidates.
- Shared goal: strongest validated quality with the fastest fresh prefill and decode on each machine. Maintain original objective500 prefill/20 decode on M3 while seeking better results; do not declare completion from short text-only tests.
- Serialize GPU experiments AND native compilation on each machine under that machine's own lock/reservation. Inspect actual processes. No shared cross-machine lockfile on the external volume. Keep AC, quiet-memory, swap-growth and free-memory guards.

## M3 work lane

Preserve the known result and its full receipts. Reproduce best257 under matched workloads; investigate incremental kernel changes, host waits, expert cache and speculation. Keep original and candidate output checks. Measure end-to-end HTTP after any component/native gain. Avoid running benchmarks while copying/hashing hundreds of GB; transfer I/O would confound storage results.

## M5 work lane

1. Restore source trees and model files, repair paths, rebuild environments/toolchains, and verify all input hashes. Copy active weights/Engram to INTERNAL SSD before timing. Copied caches/venvs/binaries are historical artifacts, not guaranteed portable executables.
2. Run the same IQ1/cache320/fresh16K/128 workload as M3 first. This gives a common baseline before tuning for256GB.
3. Independently reproduce David Tai's complete1017 EXL3 EAQ2.9 serving recipe, including K2/K3 geometry, pinned host/plugin, acceptance policy and exact prompt encoding. PR25 reports620 prefill at16K and32–35 decode on a128GB Mac; related PR27 studies identifyM5 Max128GB, notM3. The EXL3 bank may need additional preparation/download; our IQ1 backup does not magically supply a complete EXL3 expert bank. Use the existing hybrid while preparing it.
4. Test larger or near-full expert residency with separate prompt/decode budgets, preserving OS and workspace margins.256GB changes the memory trade-off; do not simply copy theM3 optimum or assume full precision fits.
5. Evaluate M5-specific matrix routes separately. Upstream fusion/overlap knobs did not reliably win end-to-end; do not enable them blindly. Record exact vs tolerance-based numerical behavior and keep quality gates unchanged.
6. Prioritize independent quality evidence: original-reference fidelity, coding execution, tools, long context and multi-turn agent behavior. The detailed David Tai plan separates quantization, porting, kernel and speculative-acceptance errors. Existing exact experimental-reference tests do not prove original-model quality.
7. Other-model lane: completed Orcarouter abliterated1017 Mix128G GGUF, existing Qwen3.8-27B-RedTeam-Q4_K_M GGUF, and ISTA GSQ-RCO once downloaded. Validate backend support before promising MTPLX/MLX acceleration. Qwen currently uses llama.cpp. Keep engine/model identity visible in every report.

## Exchange and convergence

Use a dedicated branch per machine/candidate. Each exchange contains a commit or source patch, exact base commit, source/binary hashes, model/tokenizer/Engram revisions, request token IDs, sampling/acceptance settings, hardware/OS/SSD/power, cold and warm measurements, memory/swap, output/quality gates, logs and rejected attempts. Transfer these SMALL result bundles over the network where practical; do not repeatedly duplicate weights or move the only backup drive between active writers.

A shared result schema should include machine, model revision, quantization, source commit, binary hash, context/prompt/output lengths, cache state, TTFT, prefill and decode timing definitions, MTP acceptance/depth, memory/swap and quality. Compare identical workloads. Use exact acceptance for the initial comparison; report typical0.3 or other approximate policies separately.

Port successful general improvements in both directions and rerun correctness plus end-to-end timing on both machines. Keep a shared engine with explicit hardware-specific kernel/cache profiles when the optimal settings differ. Do not weaken quality to obtain a faster headline. Do not claim fastest published until the matched baselines and quality evidence support it. No automatic push, deployment or UI promotion is implied by this pack.

## Downloads and drive handling

At observation1792963391UTC seconds, allfive Orcarouter shards were SHA-verified (224,571,284,416 bytes total). ISTAIQ1_M firstbackbone shard was12.18/39.36GB; total remaining queued bytes219.14GB. Downloader46592 had16 parallel connections,8MiB chunks and bounded32-chunk prefetch. Recent measured rate over665.7seconds was4.385MB/s, implying about13.9hours remaining plus checksum time, not a guarantee. See live external-download-status.json for current offsets/PID.

The source downloader and handoff copier both write to /Volumes/Backup. DO NOT EJECT while either is live. Latest benchmark active DeepSeek weights are internal; build caches, archives, Qwen and downloads still reference the external drive. The transfer is not complete until transfer-status.json and verification.json report success, and the supplemental quant-sentinel verification passes.

The backup plus remaining downloads may require roughly40–60GB MORE free space than currently available. The downloader keeps8GiB in reserve and waits instead of deleting files. Do not remove archived/source models automatically. Free space, move a separate copy, or resume the remaining download on M5 storage. You can send a usable pack to the M5 over the network and start testing the already available models before ISTA finishes.

Canonical downloaded files are full-SHA checked; .part files are incomplete and resumable. Engram reuse reconstruction failed full verification, so no111GB saving is credited. Keep normal download verification. Handoff snapshots of live status are not evidence of eventual completion.
