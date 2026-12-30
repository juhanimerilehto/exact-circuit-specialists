"""Ask a local, pinned Qwen server for one interpretation. Never dispatch a circuit here."""
import argparse
from contextlib import ExitStack
import hashlib
from http.client import HTTPConnection
import json
from pathlib import Path

from model.baseline import gpu_locks
from model.run_io import save
from model.specialist_normalizer import exact_object
from gen2.io import DEFAULT, HERE, inputs, load, require, verify
from gen2.policy import topic
from gen2.review import interpret
from gen2.router import route


def configuration():
    q = load(HERE / "normalizer.json")
    file = HERE / "systems.json"
    verify({file: q["systems_sha256"]})
    return q, load(file)


def chat(source, system):
    """The two-message, plain-text branch of the pinned think-off template."""
    require(isinstance(source, str) and 1 <= len(source) <= 4096 and source == source.strip(),
            "Use nonempty text without exterior whitespace")
    require("<|" not in source and "|>" not in source and source not in system, "Unsafe or repeated source")
    text = ("<|im_start|>system\n" + system + "<|im_end|>\n<|im_start|>user\n" + source
            + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    require(text.count(source) == 1, "Request must appear exactly once")
    return text


def session_id(packet):
    data = json.dumps(packet, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def review_packet(request, raw, finish):
    """Bind the full proposed prompt, its source and original response for explicit local confirmation."""
    q, blocks = configuration()
    text = request["prompt"]
    require(route(text) is None, "Use the exact runner for contract inputs")
    rendered = chat(text, blocks[topic(text)])
    decision = interpret(text, raw, finish)
    packet = dict(request=request, model_digest=q["digest"], chat_sha256=hashlib.sha256(rendered.encode()).hexdigest(),
                  raw=raw, finish=finish, decision=decision, status="held")
    if decision.get("reviewable"):
        packet["status"] = "awaiting_confirmation"
        packet["confirmation"] = session_id(packet)
    return packet


def confirmed(packet, confirmation):
    require(isinstance(confirmation, str) and len(confirmation) == 64, "Explicit confirmation required")
    current = review_packet(packet["request"], packet["raw"], packet["finish"])
    require(current["status"] == "awaiting_confirmation" and current == packet
            and current["confirmation"] == confirmation, "Held, altered or unconfirmed proposal")
    return current["decision"]


def local_api(port, endpoint, payload=None):
    connection = HTTPConnection("127.0.0.1", port, timeout=180)
    try:
        body = json.dumps(payload).encode() if payload is not None else None
        connection.request("POST" if body else "GET", "/api/" + endpoint, body,
                           headers={"Content-Type": "application/json"})
        result = connection.getresponse()
        require(result.status == 200, f"Local Ollama HTTP {result.status}")
        return json.loads(result.read(2**20), object_pairs_hook=exact_object)
    finally:
        connection.close()


def suggest(request, weights, port):
    from tokenizers import Tokenizer
    q, blocks = configuration()
    source = request["prompt"]
    require(route(source) is None, "Already an exact input")
    prompt = chat(source, blocks[topic(source)])
    file = weights / "normalizer" / "tokenizer.json"
    verify({file: q["tokenizer_sha256"]})
    count = len(Tokenizer.from_file(str(file)).encode(prompt, add_special_tokens=False).ids)
    require(count + q["options"]["num_predict"] <= q["options"]["num_ctx"], "Context limit")
    require(local_api(port, "version")["version"] == q["ollama"], "Ollama version mismatch")
    models = local_api(port, "tags")["models"]
    require(any(m.get("name") == q["model"] and m.get("digest") == q["digest"] for m in models),
            "This Ollama installation lacks the pinned local model digest")
    response = local_api(port, "generate", dict(model=q["model"], prompt=prompt, raw=True, think=False,
                                                stream=False, keep_alive="3m", options=q["options"]))
    require(response["model"] == q["model"] and response["done"] is True and not response.get("thinking")
            and 0 < response["prompt_eval_count"] <= count
            and response["eval_count"] <= q["options"]["num_predict"], "Invalid model response")
    finish = {"stop": "eos", "length": "length"}.get(response.get("done_reason"), "invalid")
    return review_packet(request, response["response"], finish)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True, help="Exactly one held JSONL request")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=DEFAULT)
    parser.add_argument("--port", type=int, default=11434)
    parser.add_argument("--gpu-lock-dir", type=Path, default=Path("gpu-locks"))
    args = parser.parse_args()
    request, = inputs(args.requests)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    args.gpu_lock_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        gpu_locks(args.gpu_lock_dir, stack)
        packet = suggest(request, args.weights, args.port)
    save(args.output_dir / "review.json", packet, new=True)
    print(packet["status"])
    if packet["status"] == "awaiting_confirmation":
        print("Read review.json. Check all fields, the proposed request and any omitted instructions before confirming.")


if __name__ == "__main__":
    main()
