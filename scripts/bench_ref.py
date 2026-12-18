import argparse, json, os, subprocess, time
import torch

def smi():
    try:
        out = subprocess.check_output(
            ["nvidia-smi","--query-gpu=name,driver_version,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"], text=True, timeout=10).strip()
        return out
    except Exception as e:
        return f"smi_error:{e}"

p = argparse.ArgumentParser()
p.add_argument("--model-dir", required=True)
p.add_argument("--model-name", required=True)
p.add_argument("--batch", type=int, required=True)
p.add_argument("--repeats", type=int, required=True)
p.add_argument("--out", required=True)
a = p.parse_args()

prompts = json.load(open("/workspace/bench/prompts.json"))[:a.batch]
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained(a.model_dir, trust_remote_code=True)
pad_id = tok.pad_token_id if isinstance(tok.pad_token_id, int) else (
    tok.eos_token_id if isinstance(tok.eos_token_id, int) else 0)
t_load = time.time()
if "MobileLLM-Pro" in a.model_name:
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    cfg_cls = get_class_from_dynamic_module(
        "configuration_mobilellm_p1.MobileLLMP1TextConfig", a.model_dir)
    config = cfg_cls.from_pretrained(a.model_dir)
    model_cls = get_class_from_dynamic_module(
        "modeling_mobilellm_p1.MobileLLMP1ForCausalLM", a.model_dir)
    model = model_cls.from_pretrained(a.model_dir, config=config,
                                      dtype=torch.bfloat16, device_map="cuda",
                                      trust_remote_code=True)
else:
    model = AutoModelForCausalLM.from_pretrained(
        a.model_dir, trust_remote_code=True, dtype=torch.bfloat16,
        device_map="cuda")
model.eval()
load_s = time.time() - t_load
ids = torch.tensor(prompts, dtype=torch.long, device="cuda")
mask = torch.ones_like(ids)

def run(n_new):
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        gen = model.generate(input_ids=ids, attention_mask=mask,
                             max_new_tokens=n_new, min_new_tokens=n_new,
                             do_sample=False, pad_token_id=pad_id)
    torch.cuda.synchronize()
    dt = time.time() - t0
    out_ids = gen[:, ids.shape[1]:].tolist()
    return dt, out_ids

smi_before = smi()
warm_dt, _ = run(16)
# Second, full-length warmup, discarded: on 2026-12-18 Pro's first
# timed repeat was ~3x the median (9.18s vs 3.00s) after only a
# 16-token warmup.
warm2_dt, _ = run(128)
times, first_ids, all_lens = [], None, []
for i in range(a.repeats):
    dt, out_ids = run(128)
    times.append(dt)
    all_lens.append([len(x) for x in out_ids])
    if i == 0:
        first_ids = out_ids
res = {
    "model": a.model_name, "route": "reference", "batch": a.batch,
    "prompt_len": 64, "out_len": 128, "times_s": times,
    "warmup16_s": warm_dt, "warmup128_s": warm2_dt, "load_s": load_s,
    "first_run_ids": first_ids, "out_lens": all_lens,
    "env": {"torch": torch.__version__, "transformers": transformers.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)},
    "smi_before": smi_before, "smi_after": smi(),
}
json.dump(res, open(a.out, "w"))
print("RESULT_JSON=" + json.dumps(res))
