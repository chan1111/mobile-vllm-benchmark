#!/usr/bin/env python3
"""CPU-only preflight for the Mobile-family native vLLM benchmark.

Run this on the pod BEFORE downloading weights or starting any timed cell.
It needs only config.json in --model-dir. It fails (exit 1) unless the
vLLM package that Python actually imports resolves the expected native
architecture and parses the config without remote code.

Why this exists (2026-12-18 failure): the setup gate recorded a cloned
repo SHA and gate_ok=true, but bench_vllm.py imported the image's
installed vLLM from dist-packages, which did not contain the Mobile
registry/config entries. MobileMoE died on config parsing
(model_type "mobilemoe" unrecognized) and MobileLLM-Pro fell through
to the transformers Llama4 backend. Checking a clone on disk does not
prove anything about the imported package; this script checks the
imported package.

Usage:
  python3 preflight_native.py --model-dir /workspace/bench/model_native \
      --expect-arch MobileMoEForCausalLM --expect-config-class MobileMoEConfig
  python3 preflight_native.py --model-dir ... \
      --expect-arch MobileLLMP1ForCausalLM
      # Pro has no internal config class (model_type llama4_text);
      # architecture resolution is the check that matters there.
  python3 preflight_native.py --model-dir ... \
      --expect-arch MobileLLMR2ForCausalLM \
      --expect-config-class MobileLLMR2Config

  --config-only skips the vLLM import checks (for local syntax/config
  testing on a machine without vLLM installed). Never use it on the pod.
"""
import argparse
import json
import os
import sys


def fail(msg):
    print(f"PREFLIGHT_FAIL: {msg}")
    sys.exit(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--expect-arch", required=True)
    p.add_argument("--expect-config-class", default=None)
    p.add_argument("--config-only", action="store_true")
    a = p.parse_args()

    cfg_path = os.path.join(a.model_dir, "config.json")
    if not os.path.isfile(cfg_path):
        fail(f"no config.json in {a.model_dir}")
    with open(cfg_path) as f:
        cfg = json.load(f)

    archs = cfg.get("architectures") or []
    if a.expect_arch not in archs:
        fail(f"config architectures={archs}, expected {a.expect_arch}")
    if "auto_map" in cfg:
        fail("config.json still has auto_map; native route must not need "
             "remote code. Remove auto_map and the remote .py files from "
             "the native copy (keep them only in the reference copy).")
    print(f"config ok: model_type={cfg.get('model_type')} "
          f"architectures={archs}")

    if a.config_only:
        print("PREFLIGHT_OK (config-only; vLLM checks skipped)")
        return

    import vllm
    print(f"vllm {vllm.__version__} imported from {vllm.__file__}")

    # 1. The imported package must know the architecture natively.
    #    If it does not, vLLM silently falls back to the transformers
    #    backend (that is how Pro ended up in Llama4 modeling).
    from vllm.model_executor.models.registry import ModelRegistry
    supported = None
    for attr in ("get_supported_archs", "get_supported_architectures"):
        fn = getattr(ModelRegistry, attr, None)
        if callable(fn):
            try:
                supported = set(fn())
                break
            except Exception:
                pass
    if supported is None:
        # Fall back to inspecting the registry dicts directly.
        supported = set()
        for name in dir(ModelRegistry):
            val = getattr(ModelRegistry, name, None)
            if isinstance(val, dict):
                supported.update(str(k) for k in val.keys())
    if a.expect_arch not in supported:
        fail(f"{a.expect_arch} is not in the imported vLLM registry "
             f"({vllm.__file__}). The patch was applied somewhere Python "
             "does not import from, or only partially. Apply the patch "
             "to the installed package tree and re-run this preflight.")
    print(f"registry ok: {a.expect_arch} is a native architecture")

    # 2. Config parsing must succeed without remote code. For
    #    mobilemoe / mobilellm_r2 this proves the internal config
    #    mapping (vllm/transformers_utils/config.py) is present in the
    #    imported package; that mapping was missing on 2026-12-18.
    from vllm.transformers_utils.config import get_config
    try:
        parsed = get_config(a.model_dir, trust_remote_code=False)
    except Exception as e:
        fail(f"vLLM get_config failed without remote code: "
             f"{type(e).__name__}: {e}")
    cls = type(parsed).__name__
    print(f"config parse ok: {cls} "
          f"(model_type={getattr(parsed, 'model_type', None)})")
    if a.expect_config_class and cls != a.expect_config_class:
        fail(f"parsed config class is {cls}, expected "
             f"{a.expect_config_class}; the internal config mapping is "
             "not in the imported package.")

    print("PREFLIGHT_OK")


if __name__ == "__main__":
    main()
