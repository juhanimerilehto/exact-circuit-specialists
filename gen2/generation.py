"""Frozen model transport and first-answer collection."""
import gc
import json
import os
from pathlib import Path
import time

from model.run_io import save
from gen2.io import require, verify
from gen2.contracts import FAMILIES

V1 = ("REAL", "EQUATORIAL", "ENTANGLED")
NAMES = (*V1, *FAMILIES)


def emit(f, row):
    f.write(json.dumps(row, allow_nan=False) + "\n")
    f.flush()
    os.fsync(f.fileno())


def start_call(state, plan, n, check):
    check()
    require(state["model_calls"] + n <= plan["max_calls"], "First-response limit")
    state["model_calls"] += n


def generation(run, plan, state, check, lock, requests):
    import torch
    from transformers import GPT2LMHeadModel
    from model.scratch_bpe import Codec, EOS, PAD
    from model.scratch_causal_greedy import responses
    from gen2.positions import AlignedPrompt, positioner

    require(
        all(set(x) == {"id", "family", "prompt"} and x["family"] in NAMES for x in requests)
        and len({x["id"] for x in requests}) == len(requests),
        "Only unique typed dispatches are allowed",
    )
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 6 * 2**30, "GPU availability")
    state.update(
        device=torch.cuda.get_device_name(), cuda=torch.version.cuda, families={}, transport_errors=0
    )

    def guard():
        check()
        if torch.cuda.max_memory_reserved() > 8 * 2**30:
            raise RuntimeError("8 GiB GPU ceiling")

    with torch.inference_mode(), (run / "predictions.jsonl").open("x", encoding="utf8") as log, (
        run / "attempts.jsonl"
    ).open("x", encoding="utf8") as attempts:
        for name in NAMES:
            rows = [r for r in requests if r["family"] == name]
            if not rows:
                continue
            state.update(stage="load " + name)
            check(True)
            entry = lock["specialists"][name]
            cp = Path(entry["checkpoint"])
            verify({cp / p: h for p, h in entry["files"].items()}, check)
            model, info = GPT2LMHeadModel.from_pretrained(
                cp,
                local_files_only=True,
                use_safetensors=True,
                attn_implementation=entry["attention"],
                torch_dtype=torch.float32,
                output_loading_info=True,
            )
            require(
                not any(info.values())
                and model.config.n_positions == entry["context"]
                and sum(p.numel() for p in model.parameters()) == entry["parameters"]
                and model.config._attn_implementation == entry["attention"],
                "Checkpoint loading/attention mismatch",
            )
            model = model.cuda().eval().requires_grad_(False)
            model.config.use_cache = True
            codec = Codec(
                cp / "tokenizer.json", entry["files"]["tokenizer.json"], entry["prefix"], entry["cap"]
            )
            positions_for = positioner(codec, entry["positions"])
            state.update(stage="first responses " + name)
            state["families"][name] = 0
            check(True)
            for offset in range(0, len(rows), entry["batch"]):
                if name in V1:
                    gc.collect()
                    torch.cuda.empty_cache()
                batch, tokens, pos = [], [], []
                for row in rows[offset : offset + entry["batch"]]:
                    try:
                        source = codec.encode_prompt(row["prompt"])
                        trace = positions_for(source) if positions_for else None
                        if trace:
                            require(
                                trace[-1]
                                + entry["cap"]
                                + (48 if entry["positions"].get("line_positions") else 0)
                                < entry["context"],
                                "Position overflow",
                            )
                    except ValueError as exc:
                        emit(
                            log,
                            dict(
                                id=row["id"],
                                family=name,
                                attempt=1,
                                circuit="",
                                error=str(exc),
                                finish_reason="transport_error",
                                input_ids=[],
                                output_ids=[],
                            ),
                        )
                        state["transport_errors"] += 1
                        state["completed"] += 1
                        continue
                    tokens.append(source)
                    pos.append(trace)
                    batch.append(row)
                if not batch:
                    continue
                length = max(map(len, tokens))
                x = torch.tensor([[PAD] * (length - len(t)) + t for t in tokens], device="cuda")
                decoder = model
                if positions_for:
                    padded = torch.tensor([[0] * (length - len(t)) + t for t in pos], device="cuda")
                    decoder = AlignedPrompt(
                        model, padded, (x != PAD).sum(-1), newline=positions_for.keywords.get("newline")
                    )
                outputs = [[] for _ in batch]
                ids = [r["id"] for r in batch]
                persisted = []
                start_call(state, plan, len(batch), guard)
                emit(attempts, dict(ids=ids, family=name, time=time.time(), padded_width=length))
                began = time.monotonic()
                try:
                    for i, ended in responses(
                        decoder,
                        x,
                        (x != PAD).long(),
                        eos=EOS,
                        pad=PAD,
                        outputs=outputs,
                        check=guard,
                        max_tokens=entry["cap"],
                    ):
                        raw, error, eos = codec.decode_answer(outputs[i])
                        require(eos == ended, "Stop evidence conflict")
                        emit(
                            log,
                            dict(
                                id=ids[i],
                                family=name,
                                attempt=1,
                                circuit=raw,
                                error=error,
                                input_ids=tokens[i],
                                input_positions=pos[i],
                                output_ids=outputs[i],
                                finish_reason="eos" if ended else "length",
                                batch_elapsed=time.monotonic() - began,
                            ),
                        )
                        persisted.append(ids[i])
                        state["completed"] += 1
                        state["families"][name] += 1
                except BaseException:
                    save(
                        run / "interrupted.json",
                        dict(ids=ids, persisted=persisted, outputs=outputs, inputs=tokens),
                        new=True,
                    )
                    raise
                del x, decoder
            del model
            gc.collect()
            torch.cuda.empty_cache()
            check(True)
    state.update(peak_gpu_bytes=torch.cuda.max_memory_reserved())
