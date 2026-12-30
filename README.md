# Exact Circuit Specialists

> **[Generation 2 research preview](gen2/README.md)** adds seven 5.25M specialists in a separate ten-family runner. See the [scorecard](gen2/REPORT.md) and [Hugging Face collection](https://huggingface.co/collections/merileijona/exact-circuit-specialists-generation-2-6b356b600928e785e2373356). The commands below continue to run the stable three-model release.

Three from-scratch 124M models write complete OpenQASM 2.0 circuits for narrowly specified ideal quantum states. The Windows CUDA harness routes an exact-format request to one model, checks the first circuit by simulation, and returns it unchanged if it passes.

![Exact-format request routes to one of three 124M specialists, then its first circuit is verified and returned unchanged or held.](architecture.svg)

| Specialist | State prepared from zero | Checkpoint |
|---|---|---|
| Real product | Independent real amplitudes on 2–3 qubits | [Hugging Face](https://huggingface.co/merileijona/exact-circuit-real-product-124m) |
| Equatorial product | Independent signed relative phases on 2–3 qubits | [Hugging Face](https://huggingface.co/merileijona/exact-circuit-equatorial-product-124m) |
| Equal-weight two-branch | Two basis strings and their relative phase on 2–5 qubits | [Hugging Face](https://huggingface.co/merileijona/exact-circuit-two-branch-entangled-124m) |

[Technical report and scorecard](REPORT.md) · [Final training data](https://huggingface.co/datasets/merileijona/exact-circuit-specialists-training) · [Public benchmark and raw answers](https://huggingface.co/datasets/merileijona/exact-circuit-specialists-benchmark)

## Run on Windows CUDA

Use Python 3.12 and an NVIDIA GPU with a CUDA 12.8-compatible driver. See [runtime.json](runtime.json) for the evaluated environment.

```powershell
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python download.py --benchmark
python -m model.specialist_exact_app --requests examples.jsonl --output-dir results/demo --gpu-lock-dir gpu-locks --max-seconds 300
```

`download.py` verifies every file against the pinned revisions and SHA-256 values in [release.json](release.json). The three FP32 checkpoints together download about 1.5 GB. Each invocation needs a new output directory. Multiple processes sharing one GPU should use the same lock directory.

Each input line has an `id` and `prompt`. Follow the wording in [examples.jsonl](examples.jsonl). The CLI accepts up to 32 unique requests per batch. Results are in `results/demo/results.json`. A `verified` result contains the original circuit. A hold or failure has a status and no circuit.

## Reproduce the public scorecard

```powershell
python public_benchmark.py --output-dir results/public-benchmark --gpu-lock-dir gpu-locks
```

Rescore the archived first answers on CPU:

```powershell
python download.py --benchmark-only
python public_benchmark.py --predictions public-evaluation/predictions.jsonl
```

The evaluator checks the raw first circuit against an ideal state up to global phase. It counts missing or invalid outputs and reports verified delivery and safe holds separately. The public benchmark is a regression suite for the stated contract.
