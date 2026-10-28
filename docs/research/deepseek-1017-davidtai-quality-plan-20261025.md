# David Tai: reproduction and quality plan for the M5

## What the evidence says

The older model-card smoke test (231 prefill / 30.3 decode) is superseded as a research lead by merged mlx-stream PR25. It reports the 1017 EXL3 EAQ 2.9bpw pack on a 128GB Mac: 620 tok/s prefill at 16K and 32–35 decode across a 1K–64K sweep. It uses card sampling, DSpark typical acceptance 0.3, 3.8–4.2 accepted drafts per round, and 121 prompt /153 decode resident expert rows. Each context has a fresh server; reported peak physical used memory is102GiB. PR25 does not name the chip. PR27 explicitly identifies its related 1017 prefill studies as M5 Max128GB. Do not label these figures M3 Max.

Sources:
- https://github.com/davidtai/mlx-stream/pull/25
- https://github.com/davidtai/mlx-stream/pull/27
- https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw#quality-vs-the-original-model

The observed upstream main commit is ac3b772b61bce66450862bca697dbb742c35453f. This is the same revision already consulted for our M3 index-score adaptation. Our snapshots use a separate IQ1 path. Reproduce the complete upstream EXL3 server before attributing its performance to individual kernels.

## Implementation lessons

1. **Establish a production baseline.** Pin the host, plugin, model revision, K2/K3 layer geometry, and kernel manifests. Reproduce fresh4K/16K/64K requests with identical prompt encoding, output lengths, sampling, power and memory budgets. Report wall-clock TTFT separately from prefill-event time: our current293 figure uses the latter, while some upstream tables divide prompt tokens by TTFT.
2. **Measure speculation.** Log draft and verification time, accepted/emitted tokens per round, rejected drafts, I/O waits and depth. Start with greedy exact acceptance. The published typical0.3 policy is a different rule; its decode number does not demonstrate exact speculative equivalence. Validate KV and Engram rollback. Extra M5 memory may permit a higher-quality draft and more resident experts.
3. **Audit installed decode paths.** Upstream describes banked expert GEMVs, device-side hit waves, early first-step submission, staged draft commits, demand-range reads with gate/up first, and aligned direct reads into slots. Some already exist in our base. Confirm call paths and counters before treating them as missing features. Preserve attribution.
4. **Use separate prompt/decode memory budgets.** Account for K2/K3 geometry, workspace, host transients, KV, draft and OS reserve. The2.9bpw expert bank is196GB decimal plus18.7GB dense tensors; greater residency on256GB is promising but not a fit guarantee. Keep Engram on internal SSD and test residency independently of kernel changes.
5. **Require end-to-end evidence.** PR27 reports overlap/staging684.4→682.9, fused attention673.9→611.6, and BF16 operand attention688.2→696.9 tok/s on M5 Max. All remain off by default. Their attention parity is tolerance-based, not bit-exact. Do not assume these options caused the much faster baseline or relax our gates to adopt them.

## Quality evidence still required

**Separate the sources of error.** Measure original1017→EXL3 quantization, original1017→IQ1 hybrid, each conservative quantized implementation→its optimized version, and target-only generation→speculative generation. Our exact hidden/logit comparisons cover the optimized-versus-experimental-reference comparison. They do not establish fidelity to original weights. The current runtime explicitly logs partial FP8 reference support and full_conformance=false.

**Use an independent original reference.** Pin original weights, tokenizer, prompt encoder, Engram tables and activation rules. Obtain teacher-forced logits through a validated independent implementation or pinned original-reference fixtures. Offline streaming is acceptable if the original model does not fit. A changing cloud endpoint is not an identical-weight oracle. Check FP8 rounding, FP4 expert decoding, attention, router, hyper-connections, Engram, compressor and the CED split.

**Measure fidelity on held-out data.** Use full129280-vocabulary KL(reference||candidate), NLL delta, top1/top5 agreement, and conversation-level confidence intervals. Include code, agentic, tool, chat and thinking strata at short and long contexts. The EAQ source reports89,880 assistant tokens across100 conversations, pooled KL0.0137 and96.6% top1 agreement. These are reported fidelity measurements for that EXL3 quant, not generated-code success and not results for our IQ1 hybrid.

**Execute generated code and agent tasks.** Run versioned coding suites and held-out Quantcode/quant-sentinel tasks with identical scaffolding, tests and timeouts. Record test pass rates, malformed or missed tool calls, argument correctness, parsing, loops, truncation and completion failures. Publish failures and uncertainty. HumanEval/MBPP-style checks help but do not establish coding-agent reliability alone.

**Exercise serving behavior.** Test4K/16K/32K/64K, multi-turn continuations, fresh and reused KV, prefix invalidation, rollback, cancellation, timeouts, long outputs and concurrent agent queues. Our newest worker remains16K text-only; the older UI's64K registration is not evidence for it.

## Next M5 sequence

Reproduce the upstream EXL3 baseline and quality reference, then test our IQ1 hybrid. Compare identical workloads and acceptance policies. Port validated improvements, measure incremental effects, and choose quantization using the observed quality/speed trade-off. Keep M3 and M5 results separate.

Defensible current claim: experimental1017 IQ1 hybrid on M3 Max128GB,293 tok/s fresh16K prefill and24.4 greedy speculative decode, zero swap growth, exact to our pinned experimental reference. Original-model quality and fastest-published status remain unproven.
