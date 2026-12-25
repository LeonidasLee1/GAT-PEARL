"""GPU 选卡：选「显存余量充足 + 利用率低」的卡，不做显存预占。
调用方式（替代 wait_and_lock_gpu）：
    from gpu_picker import pick_gpu
    device = pick_gpu(headroom_mb=6000)          # 训练/评估入口
    device = pick_gpu(headroom_mb=4000)          # 小型评估
"""

import os
import subprocess
import time


def _query_gpus():
    try:
        out = subprocess.check_output(
            ["nvidia-smi",
             "--query-gpu=index,memory.used,memory.total,utilization.gpu",
             "--format=csv,nounits,noheader"],
            encoding="utf-8", timeout=10,
        )
    except Exception:
        return []
    gpus = []
    for line in out.strip().split("\n"):
        parts = [x.strip() for x in line.split(",")]
        if len(parts) != 4:
            continue
        idx, used, total, util = parts
        gpus.append({
            "index": int(idx),
            "mem_used": int(used),
            "mem_total": int(total),
            "util": int(util) if util.isdigit() else 0,
        })
    return gpus


def _visible_indices():
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip() != ""]
    return [int(p) for p in parts] if parts else []


def pick_gpu(headroom_mb=6000, max_wait_seconds=300, wait_seconds=10,
             mem_weight=0.7, util_weight=0.3):
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        import torch
        return torch.device("cpu")
    deadline = time.time() + max_wait_seconds
    visible = _visible_indices()
    waited = 0

    while True:
        gpus = _query_gpus()
        if visible is not None:
            gpus = [g for g in gpus if g["index"] in visible]

        cands = [g for g in gpus if g["mem_used"] + headroom_mb <= g["mem_total"]]
        if cands:
            for g in cands:
                g["free"] = g["mem_total"] - g["mem_used"]
                g["score"] = (
                    mem_weight * g["free"] / max(g["mem_total"], 1)
                    + util_weight * (100 - g["util"]) / 100.0
                )
            best = max(cands, key=lambda g: g["score"])
            print(
                f"🎯 选定物理 GPU {best['index']}：空闲 {best['free']} MB "
                f"(阈值预算 {headroom_mb} MB)，利用率 {best['util']}%，"
                f"得分 {best['score']:.3f}；候选 {[g['index'] for g in cands]}"
            )
            break

        timed_out = time.time() >= deadline
        if timed_out:
            if gpus:
                best = max(gpus, key=lambda g: g["mem_total"] - g["mem_used"])
                print(
                    f"⚠️ 等待 {waited}s 后无卡满足 headroom={headroom_mb} MB，"
                    f"降级选空闲最大的物理 GPU {best['index']}"
                    f"（空闲 {best['mem_total'] - best['mem_used']} MB），"
                    f"显存不足将由 torch OOM 报错暴露"
                )
            else:
                best = None
                print("⚠️ 查询不到任何 GPU，退回 cuda:0")
            break

        print(
            f"⏳ 无卡满足 headroom={headroom_mb} MB"
            f"（当前可见: {[(g['index'], g['mem_used']) for g in gpus]}），"
            f"{wait_seconds}s 后重试..."
        )
        time.sleep(wait_seconds)
        waited += wait_seconds

    import torch
    if best is None:
        return torch.device("cuda:0")
    if visible is not None and best["index"] in visible:
        local = visible.index(best["index"])
    else:
        all_idx = sorted(g["index"] for g in gpus)
        local = all_idx.index(best["index"]) if best["index"] in all_idx else 0
    return torch.device(f"cuda:{local}")
