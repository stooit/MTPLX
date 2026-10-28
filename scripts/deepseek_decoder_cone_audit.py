#!/usr/bin/env python3
"""CPU-only dependency accounting; this does not establish model equivalence."""
import argparse
import json


def plan(prompt, layers, window, retained):
    """Required intervals for causal local attention plus tokenwise operations.

    Global encoder KV must already be complete and immutable. Each decoder
    layer's final `retained` input rows are also retained for its decode cache
    and possible MTP taps. This models dependencies, not floating-point kernels.
    """
    out_start = max(0, prompt - retained)
    rows = []
    for layer in reversed(range(layers)):
        in_start = max(0, out_start - window + 1)
        rows.append(dict(layer=layer, input_start=in_start,
                         output_start=out_start, end=prompt,
                         input_rows=prompt-in_start,
                         output_rows=prompt-out_start))
        out_start = in_start
    return list(reversed(rows))


def brute_dependencies(prompt, layers, window, retained):
    needed = set(range(max(0, prompt-retained), prompt))
    result = []
    for layer in reversed(range(layers)):
        inputs = {j for i in needed for j in range(max(0, i-window+1), i+1)}
        result.append((layer, set(needed), inputs))
        needed = inputs
    return list(reversed(result))


def audit():
    checked = 0
    for prompt in (1, 2, 7, 17, 63, 128, 129):
        for layers in (1, 2, 5, 20):
            for window in (1, 2, 4, 8):
                for retained in (1, 3, 16):
                    p = plan(prompt, layers, window, retained)
                    for row, (_, outputs, inputs) in zip(
                            p, brute_dependencies(prompt, layers, window, retained)):
                        assert outputs == set(range(row['output_start'], prompt))
                        assert inputs == set(range(row['input_start'], prompt))
                        assert set(range(max(0, prompt-retained), prompt)) <= inputs
                    checked += 1
    prompt, encoder, decoder, window, retained, chunk = 16387, 20, 20, 128, 128, 1024
    p = plan(prompt, decoder, window, retained)
    conservative_tail = min(prompt, retained+decoder*(window-1))
    prefix = ((prompt-conservative_tail)//chunk)*chunk
    current_tail = prompt-prefix
    rectangular = encoder*prompt + decoder*current_tail
    cone_outputs = encoder*prompt + sum(r['output_rows'] for r in p)
    cone_inputs = encoder*prompt + sum(r['input_rows'] for r in p)
    return dict(scope='dependency DAG / row accounting only; no GPU or model proof',
                exhaustive_small_geometries=checked, prompt_tokens=prompt,
                conservative_tail=conservative_tail, current_prefix=prefix,
                current_tail=current_tail, current_token_layer_rows=rectangular,
                cone_token_layer_output_rows=cone_outputs,
                cone_token_layer_input_rows=cone_inputs,
                tokenwise_output_work_reduction=1-cone_outputs/rectangular,
                input_projection_work_reduction=1-cone_inputs/rectangular,
                decoder_layers=p,
                limitations=[
                    'No measured speedup; row counts are not wall-clock time.',
                    'KV preparation must cover input interval, queries/FFN output interval.',
                    'All required global encoder KV must be preserved.',
                    'Retain per-layer final cache rows and MTP taps/absolute positions.',
                    'Changing expert row counts can cross the 64-row arithmetic cutoff.',
                    'GEMM shape changes can change rounding and subsequent routing.',
                    'Real model full cache/logit/AR/quality/memory gates remain required.'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output')
    args = parser.parse_args()
    result = audit()
    text = json.dumps(result, indent=2)+'\n'
    if args.output:
        with open(args.output, 'w') as f:
            f.write(text)
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ('decoder_layers', 'limitations')}, indent=2))
