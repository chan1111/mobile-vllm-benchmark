# Mobile family vLLM same-baseline benchmark (2026-12-18)

Same-baseline measurements for the native vLLM support proposed in
[vLLM RFC #74441](https://github.com/vllm-project/vllm/issues/74441)
(fork branches
[`mobilemoe-support`](https://github.com/chan1111/vllm/tree/mobilemoe-support),
[`mobilellm-pro-support`](https://github.com/chan1111/vllm/tree/mobilellm-pro-support),
[`mobilellm-r2-support`](https://github.com/chan1111/vllm/tree/mobilellm-r2-support),
[`mobilellm-r1-docs`](https://github.com/chan1111/vllm/tree/mobilellm-r1-docs)
on [chan1111/vllm](https://github.com/chan1111/vllm)).

Both models have a complete matrix: Transformers reference, vLLM
native eager, and vLLM native graph, at batch 1 and batch 8.

- **MobileMoE-M-SFT**: native graph is **68.3x** the reference on
  batch-1 latency and **76.4x** on batch-8 total throughput.
- **MobileLLM-Pro**: native graph is **6.84x** the reference on
  batch-1 latency and **6.18x** on batch-8 total throughput. The
  correctness gate passed with a full 128/128 common greedy prefix
  at batch 1 (eager and graph).

Each model's three routes ran sequentially on a single RTX 4090
under identical conditions, so each model's ratios are
same-machine comparisons. The two models were measured in two
sessions on two different RTX 4090 pods on the same day (see
"Pro gate failure, root cause, and fix" below), so absolute times
are not comparable across models.

## Method

- Models: `facebook/MobileMoE-M-SFT`, `facebook/MobileLLM-Pro`.
- Routes: Transformers reference (`trust_remote_code`,
  transformers 4.57.6 venv), vLLM native eager (`enforce_eager`),
  vLLM native graph (torch.compile + CUDA graphs). Native routes
  apply the fork branches' `vllm/`-only patch on top of the
  `vllm/vllm-openai:v0.35.0` image's installed package tree (the
  tree Python actually imports), verified with a dry run before
  applying and `patch -R --dry-run` afterwards. A CPU-only
  preflight (`scripts/preflight_native.py`, config.json only, no
  weights downloaded yet) proves the imported registry resolves
  the native architecture and parses the config without remote
  code. The native model directory has `auto_map` removed and no
  remote-code `.py` files; the reference directory keeps the full
  upstream files.
- Same baseline for every route: BF16, prompt = 8 non-overlapping
  64-token id sequences fed directly as token ids (batch 1 uses
  the first, batch 8 uses all eight; see `results/prompts.json`,
  sha256 `796e5533d2126c94ea8726188c2440183ab3ee0d92262f722dac2fd0b3aa1e23`),
  128 output tokens per sequence, greedy, ignore EOS, detokenize /
  logprobs / prefix caching off, `max_model_len=1024`,
  `gpu_memory_utilization=0.85`.
- Warmup per cell: 16 tokens plus a second full-length 128-token
  run, both discarded. Repeats: native 3, reference batch 1 x3,
  reference batch 8 x2. Timing is end-to-end wall time from
  tokenized input to all output ids; model loading is excluded
  (recorded as `load_s` in each JSON).
- Correctness gate: first measured run's greedy ids; the native
  eager batch-1 top-1 must match the reference or the model stops
  and no ratio is claimed. Common prefixes are recorded below.

## Environment

- RunPod Secure RTX 4090, driver 595.112.13, CUDA 13.2,
  torch 2.14.0+cu132, vLLM 0.35.0, transformers 5.25.1 (native
  route) / 4.57.6 (reference venv). Image
  `vllm/vllm-openai:v0.35.0`.
- Per-cell `nvidia-smi` clocks/temperature are in each result JSON
  (`smi_before` / `smi_after`); SM clocks were roughly
  2,520–2,790 MHz during the Pro session.

## Results

Median wall time for 128 output tokens per sequence; range in
brackets. Throughput = total output tokens / median time.

| Model | Route | Batch | Median s | Range s | tok/s |
|---|---|---|---|---|---|
| MobileMoE-M-SFT | reference | 1 | 19.06 | [18.51, 19.49] | 6.7 |
| MobileMoE-M-SFT | native eager | 1 | 4.94 | [4.80, 5.00] | 25.9 |
| MobileMoE-M-SFT | native graph | 1 | 0.279 | [0.278, 0.279] | 458.7 |
| MobileMoE-M-SFT | reference | 8 | 37.55 | [37.41, 37.68] | 27.3 |
| MobileMoE-M-SFT | native eager | 8 | 5.09 | [4.86, 5.38] | 201.3 |
| MobileMoE-M-SFT | native graph | 8 | 0.492 | [0.491, 0.502] | 2,083 |
| MobileLLM-Pro | reference | 1 | 2.730 | [2.718, 2.739] | 46.9 |
| MobileLLM-Pro | native eager | 1 | 1.945 | [1.929, 1.968] | 65.8 |
| MobileLLM-Pro | native graph | 1 | 0.399 | [0.399, 0.399] | 320.9 |
| MobileLLM-Pro | reference | 8 | 2.862 | [2.857, 2.868] | 357.8 |
| MobileLLM-Pro | native eager | 8 | 2.021 | [2.011, 2.054] | 506.7 |
| MobileLLM-Pro | native graph | 8 | 0.463 | [0.463, 0.463] | 2,210 |

## Same-baseline speedups (median ratios)

MobileMoE-M-SFT:

- Batch 1 latency: native graph vs reference **68.3x**
  (19.06 s → 0.279 s); native eager vs reference 3.86x.
- Batch 8 total throughput: native graph vs reference **76.4x**
  (27.3 → 2,083 tok/s); native eager vs reference 7.38x.
- Native graph vs native eager: batch 1 **17.7x**, batch 8
  **10.3x**. Note `enforce_eager` disables both torch.compile and
  CUDA graphs, so this is the combined compile+graph gain, not
  CUDA graphs alone.
- Native graph batch 1→8 total-throughput scaling: 4.54x.

MobileLLM-Pro:

- Batch 1 latency: native graph vs reference **6.84x**
  (2.730 s → 0.399 s); native eager vs reference 1.40x.
- Batch 8 total throughput: native graph vs reference **6.18x**
  (357.8 → 2,210 tok/s); native eager vs reference 1.42x.
- Native graph vs native eager: batch 1 **4.88x**, batch 8
  **4.36x** (combined compile+graph gain, as above).
- Native graph batch 1→8 total-throughput scaling: 6.89x.

The Pro reference is far faster than the MoE reference under
Transformers (batch 8 reference throughput 357.8 vs 27.3 tok/s),
which is why the Pro ratios are smaller; the native graph
throughputs of the two models are similar (~2,100–2,200 tok/s at
batch 8).

## Correctness notes

- MobileLLM-Pro: gate passed. Batch 1 greedy output matches the
  reference for all 128 tokens (common prefix 128/128) in both
  native eager and native graph. At batch 8, native eager
  matches the reference top-1 on all 8 sequences (common
  prefixes 128, 128, 2, 2, 128, 128, 2, 128); native graph
  matches top-1 on 7 of 8 sequences (prefixes 128, 128, 128, 2,
  128, 0, 2, 128). Short prefixes after a matching top-1 are
  consistent with near-tie greedy divergence on random-token
  prompts, not a systematic mismatch.
- MobileMoE-M: top-1 matches (3972), common prefix 1/128. The
  first-token top-20 distribution is nearly identical between
  native and reference, but the greedy sequences of all three
  routes diverge at token 2 on this random-token prompt. The MoE
  ratios are same-workload-shape timing comparisons, not proof of
  token-identical output.
- The prompts are random token-id sequences, chosen so every
  route sees byte-identical inputs without tokenizer differences.
  They are not natural text, and greedy divergence behaviour on
  them does not directly transfer to real prompts.

## Pro gate failure, root cause, and fix

The first Pro session (same day) failed the correctness gate:
reference top-1 449 vs native eager top-1 2531, common prefix 0,
and the native top-20 distribution was entirely different (not a
BF16 near-tie). Root cause, found afterwards by diffing the two
patch versions on disk: that session applied an older patch in
which `mobilellm_p1.py` called `get_rope` with
`is_neox_style=True` (NeoX-style rotary embedding). MobileLLM-Pro
requires the interleaved layout (`is_neox_style=False`), which
the fork branch and the GPU-verified patch already had; the stale
patch was the only functional difference. The config warnings
seen in both sessions (`attn_temperature_tuning`,
`no_rope_layers`, `rope_parameters`) also appear in the passing
session and were not the cause.

The Pro numbers above are from the rerun with the corrected
patch. The applied patch was verified on the pod before
measuring: dry run, apply, reverse dry run, and a grep confirming
`is_neox_style=False` in the installed
`vllm/model_executor/models/mobilellm_p1.py` (patched file
sha256 `c95524e351471d803314bc648c6eb24d9d99dfe96cb0e3ea05e52726b7bd943a`;
applied `vllm/`-only patch sha256
`deaa00a9f7b5f4bd3ebdb1790b4a5b62e079d1c418b809dd7fa40ab593a8de9e`).
The MoE numbers are unchanged from the first session; the patch
difference does not affect MobileMoE (its part of the two patch
versions differs only in formatting/context).

## Limitations

- One GPU model (RTX 4090), one prompt/output shape (64/128),
  BF16 only, batch 1 and 8 only. No serving metrics (TTFT/TPOT
  under load, continuous batching) and no real-device numbers;
  these are on-device models measured on a desktop GPU.
- Reference timings include Transformers `generate` overhead;
  that is the point of the comparison (what a user gets today
  vs the native vLLM route), but the ratios should not be read
  as kernel-only speedups.
- Small repeat counts (2–3); ranges are reported alongside
  medians. Native graph times were extremely stable
  (sub-millisecond ranges); reference and eager times varied by
  a few percent.
- The two models were measured on different pods (same GPU model,
  image, and driver). Within-model ratios are same-machine;
  cross-model absolute comparisons are indicative only.

## Raw data

`results/` contains the per-cell JSON for all twelve cells plus
`prompts.json`. `scripts/` contains `bench_ref.py`,
`bench_vllm.py` (with the `--expect-arch` registry guard) and
`preflight_native.py`. No weights, tokens, signed URLs, or pod
credentials are included.
