import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
import hmac
import math
import multiprocessing
import os
import secrets
import signal
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from fastapi import FastAPI, Header, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from soup_cli.data.formats import format_to_messages
from soup_cli.data.loss_mask import build_assistant_only_labels
import torch
from transformers import AutoTokenizer
import uvicorn

from multilora import ALL_TARGETS
from worker import JobPayload, worker_main

ALL_TARGETS_SET = set(ALL_TARGETS)
INFLIGHT_BATCH_CAP = 12


@dataclass
class JobState:
    job_id: str
    token: str
    tier: str
    total_steps: int
    tar_path: str
    arrival_ts: float
    status: str = "queued"
    done_steps: int = 0
    loss: Optional[float] = None
    done_at: Optional[float] = None
    assigned_gpu: Optional[int] = None


class ServiceState:
    def __init__(self, model_path: str, model_name: str, work_dir: str) -> None:
        self.model_path = model_path
        self.model_name = model_name
        self.work_dir = work_dir
        self.adapters_dir = os.path.join(work_dir, "adapters")
        os.makedirs(self.adapters_dir, exist_ok=True)
        self.jobs_lock = threading.Lock()
        self.jobs: Dict[str, JobState] = {}
        self.ready = False
        self.tokenizer_local = threading.local()
        self.tokenize_pool = ThreadPoolExecutor(max_workers=4)

        self.dispatch_cv = threading.Condition()
        self.pending_fast: deque[Tuple[JobPayload, int]] = deque()
        self.pending_batch: deque[Tuple[JobPayload, int]] = deque()
        self.gpu_inflight: Dict[int, Dict[str, Tuple[str, int]]] = {}

        self.mp_ctx = multiprocessing.get_context("spawn")
        self.stop_event = self.mp_ctx.Event()
        self.event_queue = self.mp_ctx.Queue()
        self.inbox_queues: Dict[int, Any] = {}
        self.ready_events: Dict[int, Any] = {}
        self.workers: Dict[int, multiprocessing.Process] = {}
        self.gpu_ids: List[int] = []
        self.pad_token_id: int = 0
        self.stop_threads = threading.Event()
        self.event_thread: Optional[threading.Thread] = None
        self.dispatch_thread: Optional[threading.Thread] = None

    def get_tokenizer(self) -> Any:
        tok = getattr(self.tokenizer_local, "tok", None)
        if tok is None:
            tok = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
            self.tokenizer_local.tok = tok
        return tok

    def start(self) -> None:
        tok = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
        self.pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
        n_gpus = torch.cuda.device_count()
        self.gpu_ids = list(range(n_gpus)) if n_gpus > 0 else [-1]
        for gid in self.gpu_ids:
            self.gpu_inflight[gid] = {}
            iq = self.mp_ctx.Queue()
            re = self.mp_ctx.Event()
            self.inbox_queues[gid] = iq
            self.ready_events[gid] = re
            proc = self.mp_ctx.Process(
                target=worker_main,
                args=(
                    gid,
                    self.model_path,
                    self.model_name,
                    self.pad_token_id,
                    iq,
                    self.event_queue,
                    re,
                    self.stop_event,
                ),
                daemon=True,
            )
            proc.start()
            self.workers[gid] = proc

        self.event_thread = threading.Thread(target=self._event_loop, daemon=True)
        self.dispatch_thread = threading.Thread(target=self._dispatch_loop, daemon=True)
        self.event_thread.start()
        self.dispatch_thread.start()

        deadline = time.time() + 280.0
        while time.time() < deadline:
            if all(ev.is_set() for ev in self.ready_events.values()):
                self.ready = True
                return
            for gid, proc in self.workers.items():
                if not proc.is_alive():
                    raise RuntimeError(f"worker {gid} exited during startup with code {proc.exitcode}")
            time.sleep(0.2)
        raise RuntimeError("workers failed to warm up within timeout")

    def shutdown(self) -> None:
        self.stop_threads.set()
        self.stop_event.set()
        with self.dispatch_cv:
            self.dispatch_cv.notify_all()
        for iq in self.inbox_queues.values():
            try:
                iq.put_nowait(None)
            except Exception:
                pass
        for proc in self.workers.values():
            proc.join(timeout=3.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
            if proc.is_alive():
                proc.kill()
        self.tokenize_pool.shutdown(wait=False)

    def _pick_gpu(self, is_fast: bool) -> Optional[int]:
        if not self.gpu_ids:
            return None
        if is_fast:
            return min(
                self.gpu_ids,
                key=lambda g: (
                    sum(w for t, w in self.gpu_inflight[g].values() if t == "fast"),
                    sum(w for _, w in self.gpu_inflight[g].values()),
                    len(self.gpu_inflight[g]),
                    g,
                ),
            )
        avail = [g for g in self.gpu_ids if len(self.gpu_inflight[g]) < INFLIGHT_BATCH_CAP]
        if not avail:
            return None
        return min(
            avail,
            key=lambda g: (
                len(self.gpu_inflight[g]),
                sum(w for _, w in self.gpu_inflight[g].values()),
                g,
            ),
        )

    def _dispatch_loop(self) -> None:
        while not self.stop_threads.is_set():
            dispatched = False
            with self.dispatch_cv:
                while self.pending_fast:
                    gid = self._pick_gpu(is_fast=True)
                    if gid is None:
                        break
                    payload, work_units = self.pending_fast.popleft()
                    self.gpu_inflight[gid][payload.job_id] = ("fast", work_units)
                    with self.jobs_lock:
                        job = self.jobs.get(payload.job_id)
                        if job is not None:
                            job.assigned_gpu = gid
                    self.inbox_queues[gid].put(payload)
                    dispatched = True

                while self.pending_batch:
                    gid = self._pick_gpu(is_fast=False)
                    if gid is None:
                        break
                    payload, work_units = self.pending_batch.popleft()
                    self.gpu_inflight[gid][payload.job_id] = ("batch", work_units)
                    with self.jobs_lock:
                        job = self.jobs.get(payload.job_id)
                        if job is not None:
                            job.assigned_gpu = gid
                    self.inbox_queues[gid].put(payload)
                    dispatched = True

                if not dispatched:
                    self.dispatch_cv.wait(timeout=0.05)

    def _event_loop(self) -> None:
        while not self.stop_threads.is_set():
            try:
                ev = self.event_queue.get(timeout=0.1)
            except Exception:
                continue
            etype = ev.get("type")
            jid = ev.get("job_id")
            gid = ev.get("gpu_id")
            if etype == "worker_fatal":
                print(f"worker {gid} fatal: {ev.get('error')}", file=sys.stderr, flush=True)
                continue
            if not jid:
                continue
            release = False
            with self.jobs_lock:
                job = self.jobs.get(jid)
                if job is not None:
                    if etype == "started":
                        if job.status == "queued":
                            job.status = "running"
                        if "total_steps" in ev:
                            job.total_steps = ev["total_steps"]
                    elif etype == "progress":
                        if job.status == "queued":
                            job.status = "running"
                        job.done_steps = ev["done_steps"]
                        job.loss = ev["loss"]
                    elif etype == "done":
                        job.done_steps = ev["done_steps"]
                        job.loss = ev["loss"]
                        job.done_at = ev["done_at"]
                        job.status = "done"
                        release = True
                    elif etype == "failed":
                        job.status = "failed"
                        release = True
            if release:
                with self.dispatch_cv:
                    if gid in self.gpu_inflight:
                        self.gpu_inflight[gid].pop(jid, None)
                    self.dispatch_cv.notify_all()

    def enqueue_tokenization(
        self,
        job_id: str,
        tier: str,
        r: int,
        alpha: float,
        targets: Tuple[str, ...],
        lr: float,
        epochs: int,
        batch_size: int,
        max_len: int,
        seed: int,
        examples: List[Dict[str, Any]],
        tar_path: str,
        arrival_ts: float,
    ) -> None:
        def _task() -> None:
            try:
                tok = self.get_tokenizer()
                encoded: List[Tuple[List[int], List[int]]] = []
                work_tokens = 0
                for ex in examples:
                    row = {"instruction": ex["instruction"], "output": ex["output"]}
                    inp = ex.get("input")
                    if inp:
                        row["input"] = inp
                    msg = format_to_messages(row, "alpaca")
                    out = build_assistant_only_labels(
                        msg["messages"], tok, max_length=max_len
                    )
                    ids = out["input_ids"]
                    lab = out["labels"]
                    encoded.append((ids, lab))
                    work_tokens += len(ids)
                payload = JobPayload(
                    job_id=job_id,
                    tier=tier,
                    r=r,
                    alpha=alpha,
                    targets=targets,
                    lr=lr,
                    epochs=epochs,
                    batch_size=batch_size,
                    max_len=max_len,
                    seed=seed,
                    examples=encoded,
                    tar_path=tar_path,
                    arrival_ts=arrival_ts,
                )
                work_units = max(1, work_tokens * epochs)
                with self.dispatch_cv:
                    if tier == "fast":
                        self.pending_fast.append((payload, work_units))
                    else:
                        self.pending_batch.append((payload, work_units))
                    self.dispatch_cv.notify_all()
            except Exception:
                with self.jobs_lock:
                    job = self.jobs.get(job_id)
                    if job is not None:
                        job.status = "failed"

        self.tokenize_pool.submit(_task)

    def authorize(self, job_id: str, authorization: Optional[str]) -> Optional[JobState]:
        if not authorization or not authorization.startswith("Bearer "):
            return None
        token = authorization[7:]
        if not token:
            return None
        with self.jobs_lock:
            job = self.jobs.get(job_id)
            if job is None:
                return None
            if not hmac.compare_digest(token, job.token):
                return None
            return job


def _validate_job_payload(body: Any) -> Tuple[str, int, float, Tuple[str, ...], float, int, int, int, int, List[Dict[str, Any]]]:
    if not isinstance(body, dict):
        raise ValueError("body must be object")
    tier = body.get("tier")
    if tier not in ("fast", "batch"):
        raise ValueError("invalid tier")
    lora = body.get("lora")
    if not isinstance(lora, dict):
        raise ValueError("invalid lora")
    r = lora.get("r")
    if not isinstance(r, int) or isinstance(r, bool) or r < 1 or r > 256:
        raise ValueError("invalid lora.r")
    alpha = lora.get("alpha")
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("invalid lora.alpha")
    raw_targets = lora.get("targets")
    if not isinstance(raw_targets, list) or not raw_targets:
        raise ValueError("invalid lora.targets")
    targets_dedup: List[str] = []
    seen_targets = set()
    for t in raw_targets:
        if not isinstance(t, str) or t not in ALL_TARGETS_SET:
            raise ValueError("invalid lora target")
        if t not in seen_targets:
            seen_targets.add(t)
            targets_dedup.append(t)

    train = body.get("train")
    if not isinstance(train, dict):
        raise ValueError("invalid train")
    lr = train.get("lr")
    if not isinstance(lr, (int, float)) or isinstance(lr, bool) or not math.isfinite(lr) or lr <= 0 or lr > 1e-2:
        raise ValueError("invalid train.lr")
    epochs = train.get("epochs")
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1 or epochs > 100:
        raise ValueError("invalid train.epochs")
    batch_size = train.get("batch_size")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1 or batch_size > 256:
        raise ValueError("invalid train.batch_size")
    max_len = train.get("max_len")
    if not isinstance(max_len, int) or isinstance(max_len, bool) or max_len < 16 or max_len > 4096:
        raise ValueError("invalid train.max_len")
    seed = train.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("invalid train.seed")

    examples = body.get("examples")
    if not isinstance(examples, list) or not examples:
        raise ValueError("invalid examples")
    for ex in examples:
        if not isinstance(ex, dict):
            raise ValueError("invalid example item")
        if not isinstance(ex.get("instruction"), str):
            raise ValueError("invalid instruction")
        if not isinstance(ex.get("output"), str):
            raise ValueError("invalid output")
        if "input" in ex and ex["input"] is not None and not isinstance(ex["input"], str):
            raise ValueError("invalid input")

    return (
        tier,
        r,
        float(alpha),
        tuple(targets_dedup),
        float(lr),
        epochs,
        batch_size,
        max_len,
        seed,
        examples,
    )


def create_app(state: ServiceState) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        state.start()
        try:
            yield
        finally:
            state.shutdown()

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def _validation_exc_handler(_req: Request, _exc: RequestValidationError):
        return JSONResponse(status_code=400, content={"detail": "invalid request"})

    @app.post("/v1/jobs")
    async def post_job(request: Request):
        try:
            body = await request.json()
            tier, r, alpha, targets, lr, epochs, batch_size, max_len, seed, examples = _validate_job_payload(body)
        except Exception:
            return JSONResponse(status_code=400, content={"detail": "invalid request"})

        now = time.time()
        job_id = secrets.token_hex(12)
        token = secrets.token_urlsafe(24)
        total_steps = math.ceil(len(examples) / batch_size) * epochs
        tar_path = os.path.join(state.adapters_dir, f"{job_id}.tar")
        deadline = int(now + (60 if tier == "fast" else 360))

        job_state = JobState(
            job_id=job_id,
            token=token,
            tier=tier,
            total_steps=total_steps,
            tar_path=tar_path,
            arrival_ts=now,
        )
        with state.jobs_lock:
            state.jobs[job_id] = job_state

        state.enqueue_tokenization(
            job_id=job_id,
            tier=tier,
            r=r,
            alpha=alpha,
            targets=targets,
            lr=lr,
            epochs=epochs,
            batch_size=batch_size,
            max_len=max_len,
            seed=seed,
            examples=examples,
            tar_path=tar_path,
            arrival_ts=now,
        )
        return {
            "job_id": job_id,
            "token": token,
            "tier": tier,
            "deadline": deadline,
        }

    @app.get("/v1/jobs/{job_id}")
    async def get_job_status(job_id: str, authorization: Optional[str] = Header(default=None)):
        job = state.authorize(job_id, authorization)
        if job is None:
            return JSONResponse(status_code=404, content={"detail": "not found"})
        with state.jobs_lock:
            return {
                "status": job.status,
                "done_steps": job.done_steps,
                "total_steps": job.total_steps,
                "loss": job.loss,
                "done_at": job.done_at,
            }

    @app.get("/v1/jobs/{job_id}/adapter")
    async def get_job_adapter(job_id: str, authorization: Optional[str] = Header(default=None)):
        job = state.authorize(job_id, authorization)
        if job is None:
            return JSONResponse(status_code=404, content={"detail": "not found"})
        with state.jobs_lock:
            status = job.status
            tar_path = job.tar_path
        if status != "done" or not os.path.exists(tar_path):
            return JSONResponse(status_code=409, content={"detail": "adapter not ready"})
        with open(tar_path, "rb") as f:
            data = f.read()
        return Response(content=data, media_type="application/x-tar")

    @app.get("/v1/stats")
    async def get_stats():
        if not state.ready:
            return JSONResponse(status_code=503, content={"ready": False})
        with state.jobs_lock:
            counts = {"queued": 0, "running": 0, "done": 0, "failed": 0}
            tiers = {"fast": 0, "batch": 0}
            for j in state.jobs.values():
                counts[j.status] = counts.get(j.status, 0) + 1
                tiers[j.tier] = tiers.get(j.tier, 0) + 1
            total = len(state.jobs)
        return {
            "ready": True,
            "gpus": state.gpu_ids,
            "total_jobs": total,
            "status_counts": counts,
            "tier_counts": tiers,
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-name", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--work-dir", default="./work")
    args = parser.parse_args()

    state = ServiceState(
        model_path=os.path.abspath(args.model),
        model_name=args.model_name,
        work_dir=os.path.abspath(args.work_dir),
    )

    def _sig_handler(_signum: int, _frame: Any) -> None:
        state.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _sig_handler)
    app = create_app(state)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
