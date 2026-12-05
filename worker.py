from collections import deque
from dataclasses import dataclass, field
import gc
import io
import math
import os
import random
import tarfile
import tempfile
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple
import torch
from peft import LoraConfig
from safetensors.torch import save as safetensors_save
from transformers import AutoModelForCausalLM

from multilora import (
    BatchContext,
    build_batch_context,
    compute_chunked_loss,
    inject_multilora,
)

LOSS_SCALE = 512.0
MAX_ADAPTER_MEM_BYTES = int(2.8 * (1024**3))
MAX_ACTIVE_SLOTS = 16
MAX_BATCH_TOKENS = 3072
MAX_MICRO_TOKENS = 2048
CHUNK_LM_TOKENS = 512


@dataclass
class JobPayload:
    job_id: str
    tier: str
    r: int
    alpha: float
    targets: Tuple[str, ...]
    lr: float
    epochs: int
    batch_size: int
    max_len: int
    seed: int
    examples: List[Tuple[List[int], List[int]]]
    tar_path: str
    arrival_ts: float


@dataclass
class MicroStep:
    step_idx: int
    micro_idx: int
    n_micros: int
    step_total_tokens: int
    examples: List[Tuple[List[int], List[int]]]
    max_len: int
    actual_tokens: int


@dataclass
class JobRuntime:
    payload: JobPayload
    weights: Dict[str, Tuple[torch.nn.Parameter, torch.nn.Parameter]]
    params: List[torch.nn.Parameter]
    optimizer: torch.optim.AdamW
    mem_bytes: int
    scale: float
    target_set: set
    steps: List[List[MicroStep]]
    total_steps: int
    done_steps: int = 0
    cur_micro_idx: int = 0
    cur_step_loss_sum: float = 0.0
    cur_step_valid_tokens: int = 0
    last_loss: Optional[float] = None
    on_gpu: bool = True
    last_reported_step: int = -1

    def remaining_steps(self) -> int:
        return self.total_steps - self.done_steps

    def next_micro(self) -> MicroStep:
        return self.steps[self.done_steps][self.cur_micro_idx]


def _build_steps(payload: JobPayload) -> List[List[MicroStep]]:
    rng = random.Random(payload.seed)
    n = len(payload.examples)
    bs = payload.batch_size
    all_steps: List[List[MicroStep]] = []
    step_counter = 0
    for _ in range(payload.epochs):
        items = list(payload.examples)
        rng.shuffle(items)
        epoch_batches: List[List[Tuple[List[int], List[int]]]] = []
        if bs > 1 and n > bs:
            win = max(bs * 4, 16)
            bucketed: List[Tuple[List[int], List[int]]] = []
            for i in range(0, n, win):
                chunk = items[i : i + win]
                chunk.sort(key=lambda x: len(x[0]))
                bucketed.extend(chunk)
            for i in range(0, n, bs):
                epoch_batches.append(bucketed[i : i + bs])
            rng.shuffle(epoch_batches)
        else:
            for i in range(0, n, bs):
                epoch_batches.append(items[i : i + bs])
        for batch in epoch_batches:
            step_tokens = 0
            for _, lab in batch:
                step_tokens += sum(1 for v in lab[1:] if v != -100)
            batch_max_len = max(len(ids) for ids, _ in batch)
            mb_size = max(1, min(len(batch), MAX_MICRO_TOKENS // max(batch_max_len, 1)))
            micro_chunks = [
                batch[i : i + mb_size] for i in range(0, len(batch), mb_size)
            ]
            n_micros = len(micro_chunks)
            micros: List[MicroStep] = []
            for m_idx, m_ex in enumerate(micro_chunks):
                m_max = max(len(ids) for ids, _ in m_ex)
                m_act = sum(len(ids) for ids, _ in m_ex)
                micros.append(
                    MicroStep(
                        step_idx=step_counter,
                        micro_idx=m_idx,
                        n_micros=n_micros,
                        step_total_tokens=step_tokens,
                        examples=m_ex,
                        max_len=m_max,
                        actual_tokens=m_act,
                    )
                )
            all_steps.append(micros)
            step_counter += 1
    return all_steps


def _init_job_runtime(
    payload: JobPayload,
    layer_shapes: Dict[str, Tuple[int, int]],
    device: torch.device,
    use_fused: bool,
) -> JobRuntime:
    target_set = set(payload.targets)
    cpu_gen = torch.Generator(device="cpu").manual_seed(payload.seed)
    weights: Dict[str, Tuple[torch.nn.Parameter, torch.nn.Parameter]] = {}
    params: List[torch.nn.Parameter] = []
    for layer_key in sorted(layer_shapes.keys()):
        leaf = layer_key.rsplit(".", 1)[-1]
        if leaf not in target_set:
            continue
        in_dim, out_dim = layer_shapes[layer_key]
        a_cpu = torch.empty((payload.r, in_dim), dtype=torch.float32)
        torch.nn.init.kaiming_uniform_(a_cpu, a=math.sqrt(5), generator=cpu_gen)
        b_cpu = torch.zeros((out_dim, payload.r), dtype=torch.float32)
        p_a = torch.nn.Parameter(a_cpu.to(device))
        p_b = torch.nn.Parameter(b_cpu.to(device))
        weights[layer_key] = (p_a, p_b)
        params.append(p_a)
        params.append(p_b)
    opt_kwargs: Dict[str, Any] = {
        "lr": payload.lr,
        "betas": (0.9, 0.999),
        "eps": 1e-8,
        "weight_decay": 0.01,
    }
    if use_fused and device.type == "cuda":
        opt_kwargs["fused"] = True
    else:
        opt_kwargs["foreach"] = True
    optimizer = torch.optim.AdamW(params, **opt_kwargs)
    steps = _build_steps(payload)
    mem_bytes = sum(p.numel() for p in params) * 16
    return JobRuntime(
        payload=payload,
        weights=weights,
        params=params,
        optimizer=optimizer,
        mem_bytes=mem_bytes,
        scale=float(payload.alpha) / float(payload.r),
        target_set=target_set,
        steps=steps,
        total_steps=len(steps),
        on_gpu=True,
    )


def _move_optimizer_state(optimizer: torch.optim.AdamW, target_device: torch.device) -> None:
    for state in optimizer.state.values():
        for k, v in state.items():
            if torch.is_tensor(v) and v.ndim > 0:
                state[k] = v.to(target_device, non_blocking=False)


def _offload_job(job: JobRuntime) -> None:
    if not job.on_gpu:
        return
    cpu = torch.device("cpu")
    for p in job.params:
        p.data = p.data.to(cpu)
        if p.grad is not None:
            p.grad = p.grad.to(cpu)
    _move_optimizer_state(job.optimizer, cpu)
    job.on_gpu = False


def _reload_job(job: JobRuntime, device: torch.device) -> None:
    if job.on_gpu:
        return
    for p in job.params:
        p.data = p.data.to(device)
        if p.grad is not None:
            p.grad = p.grad.to(device)
    _move_optimizer_state(job.optimizer, device)
    job.on_gpu = True


def _get_adapter_config_bytes(
    cache: Dict[Tuple[int, float, Tuple[str, ...]], bytes],
    model_name: str,
    r: int,
    alpha: float,
    targets: Tuple[str, ...],
) -> bytes:
    key = (r, alpha, targets)
    cached = cache.get(key)
    if cached is not None:
        return cached
    cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        target_modules=list(targets),
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        base_model_name_or_path=model_name,
    )
    with tempfile.TemporaryDirectory() as tmp_dir:
        cfg.save_pretrained(tmp_dir)
        with open(os.path.join(tmp_dir, "adapter_config.json"), "rb") as f:
            data = f.read()
    cache[key] = data
    return data


def _save_adapter_tar(
    job: JobRuntime,
    cfg_cache: Dict[Tuple[int, float, Tuple[str, ...]], bytes],
    model_name: str,
) -> None:
    cfg_bytes = _get_adapter_config_bytes(
        cfg_cache, model_name, job.payload.r, job.payload.alpha, job.payload.targets
    )
    tensors: Dict[str, torch.Tensor] = {}
    for layer_key, (p_a, p_b) in job.weights.items():
        prefix = f"base_model.model.{layer_key}"
        tensors[f"{prefix}.lora_A.weight"] = p_a.detach().to("cpu", dtype=torch.float32).contiguous()
        tensors[f"{prefix}.lora_B.weight"] = p_b.detach().to("cpu", dtype=torch.float32).contiguous()
    model_bytes = safetensors_save(tensors)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, raw in (
            ("adapter_config.json", cfg_bytes),
            ("adapter_model.safetensors", model_bytes),
        ):
            info = tarfile.TarInfo(name=name)
            info.size = len(raw)
            info.mode = 0o644
            tf.addfile(info, io.BytesIO(raw))
    tar_path = job.payload.tar_path
    os.makedirs(os.path.dirname(tar_path), exist_ok=True)
    tmp_path = f"{tar_path}.tmp.{os.getpid()}"
    with open(tmp_path, "wb") as f:
        f.write(buf.getvalue())
    os.replace(tmp_path, tar_path)


def _collate_super_batch(
    selected: List[Tuple[JobRuntime, MicroStep]],
    pad_token_id: int,
    device: torch.device,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    List[Tuple[int, int, Dict[str, Tuple[torch.Tensor, torch.Tensor]], float, int]],
    List[Tuple[int, int]],
]:
    max_len = max(ms.max_len for _, ms in selected)
    aligned_len = max(2, ((max_len + 15) // 16) * 16)
    total_rows = sum(len(ms.examples) for _, ms in selected)
    ids = torch.full((total_rows, aligned_len), pad_token_id, dtype=torch.long)
    labels = torch.full((total_rows, aligned_len), -100, dtype=torch.long)
    row_weights = torch.zeros(total_rows, dtype=torch.float32)
    entries = []
    slices = []
    cursor = 0
    for job, ms in selected:
        start = cursor
        denom = float(max(ms.step_total_tokens, 1))
        w = LOSS_SCALE / denom if ms.step_total_tokens > 0 else 0.0
        for ex_ids, ex_lab in ms.examples:
            seq_len = len(ex_ids)
            ids[cursor, :seq_len] = torch.tensor(ex_ids, dtype=torch.long)
            labels[cursor, :seq_len] = torch.tensor(ex_lab, dtype=torch.long)
            row_weights[cursor] = w
            cursor += 1
        end = cursor
        entries.append((start, end, job.weights, job.scale, job.payload.r))
        slices.append((start, end))
    return (
        ids.to(device, non_blocking=True),
        labels.to(device, non_blocking=True),
        row_weights.to(device, non_blocking=True),
        entries,
        slices,
    )


def _select_super_batch(
    active_jobs: Dict[str, JobRuntime],
    max_batch_tokens: int,
) -> List[Tuple[JobRuntime, MicroStep]]:
    fast_list = [j for j in active_jobs.values() if j.payload.tier == "fast"]
    batch_list = [j for j in active_jobs.values() if j.payload.tier != "fast"]
    fast_list.sort(key=lambda j: (j.remaining_steps(), j.payload.arrival_ts))
    batch_list.sort(key=lambda j: (j.payload.arrival_ts, j.remaining_steps()))
    ordered = fast_list + batch_list
    if not ordered:
        return []
    primary = ordered[0]
    p_ms = primary.next_micro()
    selected: List[Tuple[JobRuntime, MicroStep]] = [(primary, p_ms)]
    cur_rows = len(p_ms.examples)
    cur_max_len = p_ms.max_len
    cur_act = p_ms.actual_tokens
    primary_is_fast = primary.payload.tier == "fast"
    if cur_rows * cur_max_len >= max_batch_tokens:
        return selected
    others = ordered[1:]
    others.sort(
        key=lambda j: (
            j.payload.tier != "fast",
            len(j.next_micro().examples) != len(p_ms.examples)
            or j.payload.r != primary.payload.r,
            abs(j.next_micro().max_len - cur_max_len),
            j.payload.arrival_ts,
        )
    )
    for job in others:
        if primary_is_fast and job.payload.tier != "fast":
            if cur_rows * cur_max_len >= 1536:
                continue
        ms = job.next_micro()
        m_rows = len(ms.examples)
        new_rows = cur_rows + m_rows
        new_max = max(cur_max_len, ms.max_len)
        new_padded = new_rows * new_max
        if new_padded > max_batch_tokens:
            continue
        if primary_is_fast and job.payload.tier != "fast":
            if new_max > int(cur_max_len * 1.25) + 16:
                continue
        new_act = cur_act + ms.actual_tokens
        if new_act / float(max(new_padded, 1)) < 0.55:
            continue
        selected.append((job, ms))
        cur_rows = new_rows
        cur_max_len = new_max
        cur_act = new_act
    return selected


def _finish_job_step(
    job: JobRuntime,
    inv_scale: float,
    cfg_cache: Dict[Tuple[int, float, Tuple[str, ...]], bytes],
    model_name: str,
    event_queue: Any,
    gpu_id: int,
) -> bool:
    if job.cur_step_valid_tokens > 0:
        grads = [p.grad for p in job.params if p.grad is not None]
        if grads:
            torch._foreach_mul_(grads, inv_scale)
            is_fin = True
            for g in grads:
                if not bool(torch.isfinite(g).all().item()):
                    is_fin = False
                    break
            if is_fin:
                torch.nn.utils.clip_grad_norm_(job.params, 1.0, foreach=True)
                job.optimizer.step()
    job.optimizer.zero_grad(set_to_none=True)
    step_loss = job.cur_step_loss_sum / float(max(job.cur_step_valid_tokens, 1))
    job.last_loss = round(step_loss, 6)
    job.done_steps += 1
    job.cur_micro_idx = 0
    job.cur_step_loss_sum = 0.0
    job.cur_step_valid_tokens = 0
    if job.done_steps >= job.total_steps:
        _save_adapter_tar(job, cfg_cache, model_name)
        event_queue.put(
            {
                "type": "done",
                "job_id": job.payload.job_id,
                "gpu_id": gpu_id,
                "done_steps": job.done_steps,
                "total_steps": job.total_steps,
                "loss": job.last_loss,
                "done_at": time.time(),
            }
        )
        return True
    if job.done_steps - job.last_reported_step >= 2 or job.done_steps == 1:
        job.last_reported_step = job.done_steps
        event_queue.put(
            {
                "type": "progress",
                "job_id": job.payload.job_id,
                "gpu_id": gpu_id,
                "done_steps": job.done_steps,
                "total_steps": job.total_steps,
                "loss": job.last_loss,
            }
        )
    return False


def _run_warmup(
    base_model: Any,
    lm_head_weight: torch.Tensor,
    ctx: BatchContext,
    layer_shapes: Dict[str, Tuple[int, int]],
    device: torch.device,
    pad_token_id: int,
    use_fused: bool,
) -> None:
    dummy_ex = [([1, 2, 3] * 40, [-100] * 60 + [3] * 60) for _ in range(4)]
    dummy_payload = JobPayload(
        job_id="warmup",
        tier="fast",
        r=16,
        alpha=32.0,
        targets=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        lr=1e-4,
        epochs=1,
        batch_size=4,
        max_len=512,
        seed=1,
        examples=dummy_ex,
        tar_path="",
        arrival_ts=0.0,
    )
    j1 = _init_job_runtime(dummy_payload, layer_shapes, device, use_fused)
    j2 = _init_job_runtime(dummy_payload, layer_shapes, device, use_fused)
    for seq_len in (128, 256, 512):
        ids = torch.full((4, seq_len), pad_token_id, dtype=torch.long, device=device)
        labels = torch.full((4, seq_len), -100, dtype=torch.long, device=device)
        ids[:, :64] = 100
        labels[:, 32:64] = 100
        rw = torch.full((4,), LOSS_SCALE / 128.0, dtype=torch.float32, device=device)
        entries = [
            (0, 2, j1.weights, j1.scale, 16),
            (2, 4, j2.weights, j2.scale, 16),
        ]
        build_batch_context(ctx, layer_shapes, entries)
        j1.optimizer.zero_grad(set_to_none=True)
        j2.optimizer.zero_grad(set_to_none=True)
        out = base_model(input_ids=ids, use_cache=False)
        loss, _, _ = compute_chunked_loss(
            out.last_hidden_state, labels, lm_head_weight, rw, chunk_tokens=CHUNK_LM_TOKENS
        )
        if loss is not None:
            loss.backward()
        ctx.clear()
        for j in (j1, j2):
            torch.nn.utils.clip_grad_norm_(j.params, 1.0, foreach=True)
            j.optimizer.step()
            j.optimizer.zero_grad(set_to_none=True)
    del j1, j2
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()


def worker_main(
    gpu_id: int,
    model_path: str,
    model_name: str,
    pad_token_id: int,
    inbox_queue: Any,
    event_queue: Any,
    ready_event: Any,
    stop_event: Any,
) -> None:
    try:
        has_cuda = torch.cuda.is_available() and gpu_id >= 0
        if has_cuda:
            torch.cuda.set_device(gpu_id)
            device = torch.device(f"cuda:{gpu_id}")
            dtype = torch.float16
        else:
            device = torch.device("cpu")
            dtype = torch.float32

        try:
            full_model = AutoModelForCausalLM.from_pretrained(
                model_path,
                dtype=dtype,
                attn_implementation="sdpa",
                local_files_only=True,
            )
        except TypeError:
            full_model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=dtype,
                attn_implementation="sdpa",
                local_files_only=True,
            )
        full_model.to(device)
        full_model.eval()
        lm_head_weight = full_model.lm_head.weight.detach()
        base_model = full_model.model
        ctx = BatchContext()
        _, layer_shapes = inject_multilora(full_model, ctx)

        use_fused = has_cuda
        if has_cuda:
            try:
                p_test = torch.nn.Parameter(torch.zeros(4, device=device))
                torch.optim.AdamW([p_test], lr=1e-4, fused=True)
            except Exception:
                use_fused = False

        _run_warmup(
            base_model,
            lm_head_weight,
            ctx,
            layer_shapes,
            device,
            pad_token_id,
            use_fused,
        )
        ready_event.set()
    except Exception:
        event_queue.put({"type": "worker_fatal", "gpu_id": gpu_id, "error": traceback.format_exc()})
        return

    cfg_cache: Dict[Tuple[int, float, Tuple[str, ...]], bytes] = {}
    waiting_fast: deque[JobPayload] = deque()
    waiting_batch: deque[JobPayload] = deque()
    active_jobs: Dict[str, JobRuntime] = {}
    paused_jobs: Dict[str, JobRuntime] = {}
    used_mem = 0
    max_batch_tokens = MAX_BATCH_TOKENS
    inv_scale = 1.0 / LOSS_SCALE

    def _drain_inbox(block_timeout: float = 0.0) -> None:
        if block_timeout > 0:
            try:
                item = inbox_queue.get(timeout=block_timeout)
                if item is None:
                    return
                if item.tier == "fast":
                    waiting_fast.append(item)
                else:
                    waiting_batch.append(item)
            except Exception:
                return
        while True:
            try:
                item = inbox_queue.get_nowait()
            except Exception:
                break
            if item is None:
                continue
            if item.tier == "fast":
                waiting_fast.append(item)
            else:
                waiting_batch.append(item)

    def _estimate_mem(payload: JobPayload) -> int:
        tset = set(payload.targets)
        numel = 0
        for lk, (in_d, out_d) in layer_shapes.items():
            if lk.rsplit(".", 1)[-1] in tset:
                numel += (in_d + out_d) * payload.r
        return numel * 16

    def _admit_jobs() -> None:
        nonlocal used_mem
        while waiting_fast:
            nxt = waiting_fast[0]
            need = _estimate_mem(nxt)
            while (
                (used_mem + need > MAX_ADAPTER_MEM_BYTES or len(active_jobs) >= MAX_ACTIVE_SLOTS)
                and any(j.payload.tier != "fast" for j in active_jobs.values())
            ):
                batch_cands = [j for j in active_jobs.values() if j.payload.tier != "fast"]
                batch_cands.sort(key=lambda j: (j.cur_micro_idx > 0, -j.remaining_steps()))
                victim = batch_cands[0]
                _offload_job(victim)
                del active_jobs[victim.payload.job_id]
                paused_jobs[victim.payload.job_id] = victim
                used_mem -= victim.mem_bytes
            if used_mem + need <= MAX_ADAPTER_MEM_BYTES and len(active_jobs) < MAX_ACTIVE_SLOTS:
                waiting_fast.popleft()
                rt = _init_job_runtime(nxt, layer_shapes, device, use_fused)
                active_jobs[nxt.job_id] = rt
                used_mem += rt.mem_bytes
                event_queue.put(
                    {
                        "type": "started",
                        "job_id": nxt.job_id,
                        "gpu_id": gpu_id,
                        "total_steps": rt.total_steps,
                    }
                )
            elif not active_jobs:
                waiting_fast.popleft()
                rt = _init_job_runtime(nxt, layer_shapes, device, use_fused)
                active_jobs[nxt.job_id] = rt
                used_mem += rt.mem_bytes
                event_queue.put(
                    {
                        "type": "started",
                        "job_id": nxt.job_id,
                        "gpu_id": gpu_id,
                        "total_steps": rt.total_steps,
                    }
                )
            else:
                break

        if not waiting_fast and paused_jobs:
            for jid in list(paused_jobs.keys()):
                pj = paused_jobs[jid]
                if used_mem + pj.mem_bytes <= MAX_ADAPTER_MEM_BYTES and len(active_jobs) < MAX_ACTIVE_SLOTS:
                    _reload_job(pj, device)
                    del paused_jobs[jid]
                    active_jobs[jid] = pj
                    used_mem += pj.mem_bytes

        while waiting_batch and not waiting_fast:
            nxt = waiting_batch[0]
            need = _estimate_mem(nxt)
            if (
                (used_mem + need <= MAX_ADAPTER_MEM_BYTES and len(active_jobs) < MAX_ACTIVE_SLOTS)
                or not active_jobs
            ):
                waiting_batch.popleft()
                rt = _init_job_runtime(nxt, layer_shapes, device, use_fused)
                active_jobs[nxt.job_id] = rt
                used_mem += rt.mem_bytes
                event_queue.put(
                    {
                        "type": "started",
                        "job_id": nxt.job_id,
                        "gpu_id": gpu_id,
                        "total_steps": rt.total_steps,
                    }
                )
            else:
                break

    def _run_batch(selected: List[Tuple[JobRuntime, MicroStep]]) -> None:
        nonlocal used_mem
        for job, ms in selected:
            if ms.micro_idx == 0:
                job.optimizer.zero_grad(set_to_none=True)
                job.cur_step_loss_sum = 0.0
                job.cur_step_valid_tokens = 0
        ids_gpu, labels_gpu, rw_gpu, entries, slices = _collate_super_batch(
            selected, pad_token_id, device
        )
        build_batch_context(ctx, layer_shapes, entries)
        try:
            out = base_model(input_ids=ids_gpu, use_cache=False)
            total_scaled_loss, row_loss_sum, row_token_cnt = compute_chunked_loss(
                out.last_hidden_state,
                labels_gpu,
                lm_head_weight,
                rw_gpu,
                chunk_tokens=CHUNK_LM_TOKENS,
            )
            if total_scaled_loss is not None:
                total_scaled_loss.backward()
        finally:
            ctx.clear()

        row_loss_cpu = row_loss_sum.detach().cpu().tolist()
        row_cnt_cpu = row_token_cnt.detach().cpu().tolist()
        for idx, (job, ms) in enumerate(selected):
            s, e = slices[idx]
            job.cur_step_loss_sum += sum(row_loss_cpu[s:e])
            job.cur_step_valid_tokens += sum(row_cnt_cpu[s:e])
            job.cur_micro_idx += 1
            if job.cur_micro_idx >= ms.n_micros:
                finished = _finish_job_step(
                    job, inv_scale, cfg_cache, model_name, event_queue, gpu_id
                )
                if finished:
                    used_mem -= job.mem_bytes
                    del active_jobs[job.payload.job_id]
                    del job

    while not stop_event.is_set():
        _drain_inbox(block_timeout=0.02 if not active_jobs else 0.0)
        _admit_jobs()
        if not active_jobs:
            continue
        selected = _select_super_batch(active_jobs, max_batch_tokens)
        if not selected:
            continue
        try:
            _run_batch(selected)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                ctx.clear()
                if has_cuda:
                    torch.cuda.empty_cache()
                gc.collect()
                max_batch_tokens = max(1024, max_batch_tokens // 2)
                for job, _ in selected:
                    try:
                        if job.cur_micro_idx > 0:
                            job.optimizer.zero_grad(set_to_none=True)
                            job.cur_micro_idx = 0
                            job.cur_step_loss_sum = 0.0
                            job.cur_step_valid_tokens = 0
                        for retry_ms in job.steps[job.done_steps]:
                            _run_batch([(job, retry_ms)])
                    except Exception as inner_exc:
                        event_queue.put(
                            {
                                "type": "failed",
                                "job_id": job.payload.job_id,
                                "gpu_id": gpu_id,
                                "error": repr(inner_exc),
                            }
                        )
                        used_mem -= job.mem_bytes
                        active_jobs.pop(job.payload.job_id, None)
            else:
                for job, _ in selected:
                    event_queue.put(
                        {
                            "type": "failed",
                            "job_id": job.payload.job_id,
                            "gpu_id": gpu_id,
                            "error": traceback.format_exc()[-1000:],
                        }
                    )
                    used_mem -= job.mem_bytes
                    active_jobs.pop(job.payload.job_id, None)
