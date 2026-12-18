import argparse, inspect, json, subprocess, time
import torch

def smi():
    try:
        return subprocess.check_output(
            ["nvidia-smi","--query-gpu=name,driver_version,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"], text=True, timeout=10).strip()
    except Exception as e:
        return f"smi_error:{e}"

p = argparse.ArgumentParser()
p.add_argument("--model-dir", required=True)
p.add_argument("--model-name", required=True)
p.add_argument("--batch", type=int, required=True)
p.add_argument("--repeats", type=int, required=True)
p.add_argument("--enforce-eager", action="store_true")
p.add_argument("--expect-arch", default=None,
               help="native architecture that must be in the imported "
                    "vLLM registry; fail before engine start otherwise")
p.add_argument("--out", required=True)
a = p.parse_args()

prompts = json.load(open("/workspace/bench/prompts.json"))[:a.batch]
import transformers, vllm
from vllm import LLM, SamplingParams

if a.expect_arch:
    # Guard against the 2026-12-18 failure: patch present in a clone on
    # disk but not in the package Python imports, which made vLLM fall
    # back to the transformers backend instead of the native class.
    from vllm.model_executor.models.registry import ModelRegistry
    supported = set()
    fn = getattr(ModelRegistry, "get_supported_archs", None)
    if callable(fn):
        supported = set(fn())
    else:
        for name in dir(ModelRegistry):
            val = getattr(ModelRegistry, name, None)
            if isinstance(val, dict):
                supported.update(str(k) for k in val.keys())
    if a.expect_arch not in supported:
        raise SystemExit(
            f"PREFLIGHT_FAIL: {a.expect_arch} not in imported vLLM "
            f"registry ({vllm.__file__}); refusing to benchmark a "
            "fallback backend as if it were native.")

t_load = time.time()
llm = LLM(model=a.model_dir, tokenizer=a.model_dir, dtype="bfloat16",
          enforce_eager=a.enforce_eager, max_model_len=1024,
          gpu_memory_utilization=0.85, enable_prefix_caching=False,
          trust_remote_code=False, seed=0)
load_s = time.time() - t_load
gen_params = inspect.signature(llm.generate).parameters
use_kwarg = "prompt_token_ids" in gen_params

def run(n_new):
    sp = SamplingParams(temperature=0, max_tokens=n_new, ignore_eos=True,
                        detokenize=False)
    t0 = time.time()
    if use_kwarg:
        outs = llm.generate(prompt_token_ids=prompts, sampling_params=sp)
    else:
        outs = llm.generate([{"prompt_token_ids": x} for x in prompts], sp)
    dt = time.time() - t0
    out_ids = [list(o.outputs[0].token_ids) for o in outs]
    return dt, out_ids

smi_before = smi()
warm_dt, _ = run(16)
warm2_dt, _ = run(128)  # full-length warmup, discarded
times, first_ids, all_lens = [], None, []
for i in range(a.repeats):
    dt, out_ids = run(128)
    times.append(dt)
    all_lens.append([len(x) for x in out_ids])
    if i == 0:
        first_ids = out_ids
res = {
    "model": a.model_name,
    "route": "native_eager" if a.enforce_eager else "native_graph",
    "batch": a.batch, "prompt_len": 64, "out_len": 128,
    "times_s": times, "warmup16_s": warm_dt, "warmup128_s": warm2_dt,
    "load_s": load_s,
    "first_run_ids": first_ids, "out_lens": all_lens,
    "env": {"torch": torch.__version__, "transformers": transformers.__version__,
            "vllm": vllm.__version__, "vllm_file": vllm.__file__,
            "expect_arch": a.expect_arch,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0)},
    "smi_before": smi_before, "smi_after": smi(),
}
json.dump(res, open(a.out, "w"))
print("RESULT_JSON=" + json.dumps(res))
