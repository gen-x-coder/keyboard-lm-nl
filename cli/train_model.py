"""06_train_model: train a Llama keyboard model from scratch — pausable.

Training can be stopped and continued any number of times:
  - Ctrl+C, a file named STOP in --output-dir, or --max-hours pauses cleanly;
  - a checkpoint is also written every --save-minutes, so even a crash, power
    cut or closed window loses at most that much work;
  - running the same command again resumes from <output-dir>/checkpoint.pt
    (model, optimizer and step counter), unless --fresh is given.

`main` (tier selection, arch overrides, VRAM auto-tune, I/O) is unit-tested with
the heavy bits mocked. The actual training loop (`_train_model`) and VRAM probe
(`_detect_vram`) are exercised for real by tests/integration/.
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

from cli import _runtime
from keyboard_lm import arch, logging_setup

log = logging.getLogger("keyboard_lm")


def _detect_vram() -> int:  # pragma: no cover - depends on GPU presence
    try:
        import torch

        if torch.cuda.is_available():
            # Free (not total) memory: the desktop/compositor and other
            # processes already hold some of the card, and autotune budgets
            # against what's actually available.
            free, _total = torch.cuda.mem_get_info()
            return free
    except Exception:
        pass
    return 0


def _cuda_available() -> bool:  # pragma: no cover - depends on torch build/GPU
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


CHECKPOINT_NAME = "checkpoint.pt"
STOP_FILE_NAME = "STOP"


SCATTER_RUN = 128  # consecutive lines read before jumping to a new random spot


def scattered_lines(path: str, rng, run: int = SCATTER_RUN):
    """Endless lines from random places in a (possibly huge) text file.

    Jumps to a random byte offset, skips the partial line it landed in, yields
    the next `run` whole lines, then jumps again. Training files are written
    source by source (web, then subtitles, then Wikipedia ...); reading them
    front to back made the model see one kind of text for hours at a time, and
    end the run tuned to whatever came last. Scattered reads mix all sources
    into every batch without having to shuffle many GB on disk.

    Lines are sampled with replacement, so over a long run some appear twice
    and some never: fine for tens of millions of lines. An empty file yields
    nothing.
    """
    size = os.path.getsize(path)
    if size == 0:
        return
    with open(path, "rb") as f:
        while True:
            f.seek(rng.randrange(size))
            f.readline()  # partial line (or the rest of the one we landed in)
            for _ in range(run):
                raw = f.readline()
                if not raw:
                    break  # hit the end: jump again
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if line:
                    yield line + "\n"


def _line_iter(path: str, rng, start_anywhere: bool):  # pragma: no cover - file I/O loop
    """Infinite line reader for one training file.

    A fresh run starts at the top. A resumed run starts at a random byte offset
    (then skips to the next full line), so it does not replay the exact lines the
    previous session already trained on. After the first pass it loops from the
    top again, like the original reader.
    """
    first = True
    while True:
        produced = False
        with open(path, encoding="utf-8", errors="replace") as f:
            if first and start_anywhere:
                f.seek(0, 2)
                size = f.tell()
                f.seek(rng.randrange(size) if size else 0)
                f.readline()  # drop the partial line we landed in
            first = False
            for line in f:
                produced = True
                yield line
        if not produced:
            return


class _Prefetcher:  # pragma: no cover - thread + torch, covered by integration smoke
    """Builds the next micro-batches on a background thread while the GPU is
    busy with the current one, so the GPU does not wait for tokenizing.

    Order is preserved (one producer), so training sees exactly the same data as
    without prefetching. An exception in the producer (including the end of the
    data) is handed to the training loop and raised there.
    """

    def __init__(self, chunks, batch_size: int, pin: bool, depth: int = 16):
        import queue
        import threading

        import torch

        self._torch = torch
        self._q: queue.Queue = queue.Queue(maxsize=depth)
        self._stop = threading.Event()
        self._chunks = chunks
        self._batch_size = batch_size
        self._pin = pin
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        import queue

        torch = self._torch
        try:
            while not self._stop.is_set():
                rows = [next(self._chunks) for _ in range(self._batch_size)]
                item = torch.tensor(rows, dtype=torch.long)
                if self._pin:
                    item = item.pin_memory()
                while not self._stop.is_set():
                    try:
                        self._q.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except BaseException as e:  # noqa: BLE001 - forwarded to the training loop
            self._q.put(e)

    def get(self):
        import queue

        while True:  # short timeouts keep Ctrl+C responsive on Windows
            try:
                item = self._q.get(timeout=0.5)
                break
            except queue.Empty:
                continue
        if isinstance(item, StopIteration):
            raise RuntimeError("training data ran out (are the input files empty?)")
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self) -> None:
        self._stop.set()


def _atomic_save(obj, path: Path) -> None:  # pragma: no cover - torch I/O
    """torch.save to a temp file, then rename over the real one. A crash or
    power cut mid-write never leaves a half-written checkpoint behind."""
    import torch

    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)  # atomic on Windows and Linux


def _train_model(  # pragma: no cover - heavy torch training, covered by integration smoke
    *,
    config: dict,
    sp_model: str,
    inputs: list[str],
    steps: int,
    batch_size: int,
    grad_accum: int,
    output_dir: str,
    lr: float,
    seed: int,
    device: str,
    resume: bool = True,
    save_minutes: float = 15.0,
    max_hours: float | None = None,
    schedule: str = "cosine",
    warmup: int | None = None,
    data_order: str = "scattered",
) -> bool:
    """Train; return True when all `steps` are done, False when paused."""
    import random as _random

    import sentencepiece as spm
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    from keyboard_lm.datamix import mix, tokenize_and_chunk

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / CHECKPOINT_NAME
    stop_path = out / STOP_FILE_NAME
    if stop_path.exists():
        stop_path.unlink()  # a leftover STOP from last time must not end this run at once

    sp = spm.SentencePieceProcessor(model_file=sp_model)
    context_len = config["max_position_embeddings"]

    model = LlamaForCausalLM(
        LlamaConfig(vocab_size=sp.get_piece_size(), bos_token_id=1, eos_token_id=2, **config)
    )
    model.to(device)
    model.train()
    # fused=True runs the whole optimizer update as one GPU kernel (faster on
    # CUDA; the saved state is the same format, so checkpoints stay compatible).
    opt = torch.optim.AdamW(model.parameters(), lr=lr, fused=(device == "cuda"))

    start_step = 0
    if resume and ckpt_path.exists():
        # Load onto the CPU: the RNG states must stay CPU ByteTensors (set_rng_state
        # rejects a CUDA tensor), and load_state_dict below copies the weights and
        # optimizer state to the model's device by itself.
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if state["config"] != config or state["vocab_size"] != sp.get_piece_size():
            raise SystemExit(
                f"{ckpt_path} was made with a different model shape or tokenizer.\n"
                "Use the same --tier/overrides and --sp-model as before, or start over "
                "with --fresh (or a different --output-dir)."
            )
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start_step = state["step"]
        torch.set_rng_state(state["torch_rng"])
        if device == "cuda" and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])
        log.info("resuming from %s at step %d/%d", ckpt_path, start_step, steps)
        print(f"resuming at step {start_step}/{steps}")
    else:
        torch.manual_seed(seed)
        if ckpt_path.exists():
            log.info("--fresh: ignoring existing %s (it will be overwritten)", ckpt_path)

    if start_step >= steps:
        print(f"already finished ({start_step}/{steps} steps); raise --steps to train longer")
        model.save_pretrained(out)
        return True

    # The data order is reseeded per session: a resumed run continues on a new,
    # random part of the corpus instead of replaying the start of each file.
    rng = _random.Random(seed + start_step)
    if data_order == "scattered":
        readers = [scattered_lines(p, rng) for p in inputs]
    else:
        readers = [_line_iter(p, rng, start_step > 0) for p in inputs]
    lines = mix(readers, [1] * len(inputs), rng)
    log.info("reading training data %s", data_order)
    chunks = tokenize_and_chunk(lines, lambda s: sp.encode(s, out_type=int), 1, 2, context_len)

    log.info(
        "training on %s: %s params, batch=%d x grad_accum=%d for %d steps",
        device,
        f"{model.num_parameters():,}",
        batch_size,
        grad_accum,
        steps,
    )

    def save_checkpoint(step: int) -> None:
        _atomic_save(
            {
                "step": step,
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "config": config,
                "vocab_size": sp.get_piece_size(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
            },
            ckpt_path,
        )
        log.debug("checkpoint saved at step %d", step)

    # bf16 mixed precision on CUDA: ~halves activation memory (and uses the
    # tensor cores) while the params/grads/Adam states stay fp32. bf16 shares
    # fp32's exponent range, so no GradScaler is needed. Disabled on CPU.
    use_amp = device == "cuda"
    if use_amp:
        log.info("using bf16 autocast (mixed precision)")

    batches = _Prefetcher(chunks, batch_size, pin=(device == "cuda"))

    started = time.monotonic()
    last_save = started
    step = start_step
    done = start_step
    reason = None
    bar = _runtime.progress(
        range(start_step, steps),
        desc="train",
        log=log,
        total=steps,
        unit="step",
        initial=start_step,
    )
    try:
        for step in bar:
            step_lr = lr * arch.lr_factor(step, steps, warmup, schedule)
            for group in opt.param_groups:
                group["lr"] = step_lr
            opt.zero_grad(set_to_none=True)
            loss_sum = None
            for _ in range(grad_accum):
                ids = batches.get().to(device, non_blocking=True)
                with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
                    loss = model(input_ids=ids, labels=ids).loss / grad_accum
                loss.backward()
                # Keep the running loss on the GPU: calling .item() here would make
                # the CPU wait for the GPU after every micro-batch.
                loss_sum = loss.detach() if loss_sum is None else loss_sum + loss.detach()
            opt.step()
            done = step + 1
            step_loss = loss_sum.item()  # one sync per step
            bar.set_postfix(loss=f"{step_loss:.3f}", lr=f"{step_lr:.2e}")
            log.log(logging_setup.DEV, "step %d/%d loss=%.4f", done, steps, step_loss)
            if done % 500 == 0 or done == steps:
                # Also lands in work/<lang>/logs/train.log, so the loss curve is kept.
                log.info("step %d/%d loss=%.4f lr=%.2e", done, steps, step_loss, step_lr)

            now = time.monotonic()
            if now - last_save >= save_minutes * 60:
                save_checkpoint(done)
                last_save = now
            if stop_path.exists():
                reason = f"found {stop_path.name} file"
                break
            if max_hours is not None and now - started >= max_hours * 3600:
                reason = f"--max-hours {max_hours} reached"
                break
        else:
            done = steps
    except KeyboardInterrupt:
        # Ctrl+C: everything up to the last *finished* step is kept.
        done = step
        reason = "Ctrl+C"
    finally:
        bar.close()
        batches.close()

    save_checkpoint(done)
    if stop_path.exists():
        stop_path.unlink()
    # Always also write a normal HF model: after a pause you can already run
    # 07_convert_to_gguf.py on it and try the half-trained model on your phone.
    model.save_pretrained(out)
    if reason:
        print(f"paused at step {done}/{steps} ({reason}). Run the same command again to continue.")
        return False
    log.info("saved model to %s", out)
    return True


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Train a Llama keyboard model.")
    p.add_argument("--input", nargs="+", required=True, help="Training text file(s).")
    p.add_argument("--sp-model", required=True, help="SentencePiece .model file.")
    p.add_argument("--output-dir", default="models/nl")
    p.add_argument("--tier", choices=sorted(arch.TIERS), default="low")
    p.add_argument("--steps", type=int, default=200_000)
    p.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate.")
    p.add_argument(
        "--lr-schedule",
        choices=arch.LR_SCHEDULES,
        default="cosine",
        help="cosine (default): warm up, then slowly lower the learning rate towards the "
        "end, which gives a better model in the same number of steps; constant: as before.",
    )
    p.add_argument("--warmup", type=int, default=None, help="Warm-up steps (default: auto).")
    p.add_argument(
        "--data-order",
        choices=("scattered", "sequential"),
        default="scattered",
        help="scattered (default): read from random places so every batch mixes all "
        "sources; sequential: front to back, as before.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--vram-bytes", type=int, default=None, help="Override detected VRAM.")
    p.add_argument("--hidden", type=int, help="Override hidden_size.")
    p.add_argument("--layers", type=int, help="Override num_hidden_layers.")
    p.add_argument("--heads", type=int, help="Override num_attention_heads.")
    p.add_argument("--ffn", type=int, help="Override intermediate_size.")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument(
        "--save-minutes",
        type=float,
        default=15.0,
        help="Write a resumable checkpoint at least this often (default 15).",
    )
    p.add_argument(
        "--max-hours",
        type=float,
        default=None,
        help="Pause cleanly after this many hours (e.g. 8 for one night).",
    )
    p.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore an existing checkpoint in --output-dir and start from step 0.",
    )
    p.add_argument(
        "--device",
        choices=arch.DEVICE_CHOICES,
        default="auto",
        help="Where to train: auto (GPU if present), cpu, or cuda.",
    )
    _runtime.add_common_args(p)
    args = p.parse_args(argv)
    _runtime.configure(args)

    inputs = [f for f in _runtime.expand_inputs(args.input) if Path(f).is_file()]
    if not inputs:
        print("no input files found", file=sys.stderr)
        return 1

    cuda = _cuda_available()
    device = arch.resolve_device(args.device, cuda)
    if args.device == "cuda" and not cuda:
        log.warning("CUDA requested but unavailable (CPU torch build or no GPU); using CPU instead")
    log.info("device=%s (cuda_available=%s)", device, cuda)

    config = arch.tier_config(args.tier)
    if args.hidden:
        config["hidden_size"] = args.hidden
    if args.layers:
        config["num_hidden_layers"] = args.layers
    if args.heads:
        config["num_attention_heads"] = args.heads
    if args.ffn:
        config["intermediate_size"] = args.ffn

    if args.batch_size and args.grad_accum:
        batch_size, grad_accum = args.batch_size, args.grad_accum
    else:
        vram = args.vram_bytes if args.vram_bytes is not None else _detect_vram()
        batch_size, grad_accum = arch.autotune(vram, config)

    print(f"tier={args.tier} batch={batch_size} grad_accum={grad_accum} steps={args.steps}")
    finished = _train_model(
        config=config,
        sp_model=args.sp_model,
        inputs=inputs,
        steps=args.steps,
        batch_size=batch_size,
        grad_accum=grad_accum,
        output_dir=args.output_dir,
        lr=args.lr,
        seed=args.seed,
        device=device,
        resume=not args.fresh,
        save_minutes=args.save_minutes,
        max_hours=args.max_hours,
        schedule=args.lr_schedule,
        warmup=args.warmup,
        data_order=args.data_order,
    )
    if finished is False:
        return 0  # paused cleanly; _train_model already said how to continue
    print(f"saved model to {args.output_dir}")
    return 0
