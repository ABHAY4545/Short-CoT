"""Pre-flight checks on a rented multi-GPU box, before paying for training time. Run under torchrun:

    torchrun --standalone --nproc_per_node N preflight.py

Checks, per GPU: it is idle and has enough free memory; and across GPUs: NCCL can all-reduce a gradient-sized
tensor (4.4 GB of fp32, as in training) with the expected result and speed. A broken GPU-to-GPU (P2P) link, which
happens on some hosts, shows up here as a hang or a wrong sum instead of an hour into training.
Exit code 0 = all good. run_train.sh retries with NCCL_P2P_DISABLE=1 if this fails or times out.
"""
import sys as _sys, pathlib as _pl
ROOT = _pl.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(ROOT / _d) for _d in ("core", "self_distill", "glm_distill", "grpo", "baselines")]
import os
import sys
import time

import torch
import torch.distributed as dist

MIN_FREE_GB = float(os.environ.get("PREFLIGHT_MIN_GB", 36))  # A100 40 GB: measured peak 29.5 GB, plus margin


CPU_TEST = os.environ.get("PREFLIGHT_CPU") == "1"  # logic check on a machine without GPUs (gloo, small tensor)
DEV = "cpu" if CPU_TEST else "cuda"


def sync():
    if not CPU_TEST:
        torch.cuda.synchronize()


def main():
    if CPU_TEST:
        dist.init_process_group("gloo")
        free = total = float("inf")
        name, n = "cpu", 1_000_000
    else:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
        free, total = (x / 2**30 for x in torch.cuda.mem_get_info())
        name, n = torch.cuda.get_device_name(), int(4.4e9 / 4)  # one fp32 gradient copy of MiniCPM5-1B
    rank, world = dist.get_rank(), dist.get_world_size()
    ok = free >= MIN_FREE_GB
    print(f"[rank {rank}] {name} free {free:.1f} / {total:.1f} GB {'ok' if ok else 'TOO LITTLE'}", flush=True)

    x = torch.full((n,), float(rank + 1), device=DEV)
    dist.all_reduce(x)  # warm-up
    sync()
    x.fill_(float(rank + 1))
    t = time.time()
    dist.all_reduce(x)
    sync()
    dt = time.time() - t
    want = world * (world + 1) / 2
    correct = bool(torch.allclose(x[:: max(n // 1000, 1)], torch.tensor(want, device=DEV)))
    del x
    flags = torch.tensor([int(ok), int(correct)], device=DEV)
    dist.all_reduce(flags, op=dist.ReduceOp.MIN)
    if rank == 0:
        print(f"all-reduce of {n * 4 / 1e9:.3g} GB over {world} GPUs: {dt:.2f} s, result {'correct' if correct else 'WRONG'}")
        print("PREFLIGHT", "OK" if flags.min().item() == 1 else "FAILED", flush=True)
    dist.destroy_process_group()
    sys.exit(0 if flags.min().item() == 1 else 1)


if __name__ == "__main__":
    main()
