# Generation 2 · Ten verified state-preparation specialists

**Research preview · v2.0.0-preview.1**  
One specialist writes a complete OpenQASM 2.0 program for a precise request. An independent simulator checks its first answer. A valid program is returned unchanged. Everything else is withheld.

[Seven new models and training data](https://huggingface.co/collections/merileijona/exact-circuit-specialists-generation-2-6b356b600928e785e2373356) · [Technical report](REPORT.md) · [Scorecard](scorecard.json) · [Research diary](DIARY.md) · [Stable three-model app](../README.md)

![An exact request goes directly to one specialist. Alternate wording requires a Qwen proposal, source checks and manual review. A simulator checks the original program against the exact or confirmed state before delivery.](architecture.svg)

## What worked

| Test | Correct first circuits or simulated deliveries | What it measures |
|---|---:|---|
| Seven new specialists, fresh exact requests | **2,688/2,688** | 384 per family on the strict synthetic split |
| Affine transfer, reported separately | 96/96 | New phases on previously seen three-wire supports |
| Ten families, two subsequent exact draws | 956/960 and **960/960** | Exact routing, first generation and verification |
| Final draw, three established styles | 2,879/2,880 | Qwen plus simulated review with the true target |
| Final draw, previously tested forms | 948/960 | Same review assumption |
| Final draw, new wording | **804/960** | Same review assumption, with 10/96 on two pairs and 30/96 on single excitation |

**The new-wording safety criterion failed.** Of 480 new controls, 39 reached review. A circuit verified against a guessed state can still be wrong for the user. On the first fresh draw, the seven new models on their own solved **0/2,016** established alternate requests even with the intended specialist supplied. Use exact requests when possible. The assisted results assume a reviewer who knows the intended target. Independent human confirmation is pending.

## Pick a contract

Slots 1–3 are the unchanged 124,428,416-parameter models from the [original study](https://doi.org/10.48550/arXiv.2612.16559). Slots 4–10 each have 5,253,376 parameters and start from random weights. All contracts use zero-initialized wires with no classical bits or measurements. The table summarizes the scope. Follow the literal templates and value ranges in [the examples](examples.jsonl), [the seven new parsers](contracts/) and the [original boundary](../model/specialist_orchestration_release_boundary.py).

| Slot | Checkpoint at pinned revision | Download key | Qubits | State |
|---:|---|---|---:|---|
| 1 | [Real product](https://huggingface.co/merileijona/exact-circuit-real-product-124m/tree/b27dc7e818d8e802d70b11ef18f5f1fa61c5945f) | `REAL` | 2–3 | Independent real rotations |
| 2 | [Equatorial product](https://huggingface.co/merileijona/exact-circuit-equatorial-product-124m/tree/2d4ceb19ca152c66ff20c497c5d135a90b14dfe7) | `EQUATORIAL` | 2–3 | Independent phases at equal magnitude |
| 3 | [Equal two-branch](https://huggingface.co/merileijona/exact-circuit-two-branch-entangled-124m/tree/6d03407425529075a52eda136d31a41c620e6d59) | `ENTANGLED` | 2–5 | Two bit strings with one relative phase |
| 4 | [Signed graph](https://huggingface.co/merileijona/exact-circuit-signed-graph-5m/tree/db43b2781dfb0dda2b039baa778e337de6bfaa46) | `signed-graph` | 5 | Labelled undirected edges and stabilizer signs |
| 5 | [Unequal two-branch](https://huggingface.co/merileijona/exact-circuit-weighted-branch-5m/tree/9aa89adab399a68594dff5207602d1cb710e5aa0) | `weighted-branch` | 3–5 | Positive weights from a discrete mixing angle |
| 6 | [Complex product](https://huggingface.co/merileijona/exact-circuit-complex-product-5m/tree/224db6b63bb4b18c89014c3a61424be24ab954a0) | `complex-product` | 2–3 | Polar and azimuthal angles per wire |
| 7 | [Two entangled pairs](https://huggingface.co/merileijona/exact-circuit-entangled-pairs-5m/tree/ffa487053422dbf838968ad1e4ff157cb4bdcc3e) | `entangled-pairs` | 4 | Two disjoint pairs with separate angles |
| 8 | [Single excitation](https://huggingface.co/merileijona/exact-circuit-single-excitation-5m/tree/86f1601c2ef52bd328a10a1b3b18ff5e3309d82a) | `single-excitation` | 3–5 | One occupied wire and a sequence of amplitude splits |
| 9 | [Affine plane](https://huggingface.co/merileijona/exact-circuit-affine-plane-5m/tree/e4ee2fb71295787d400478e4a8733a05299a282f) | `affine-plane` | 3–5 | Four terms, affine bit assignments and quadratic phase |
| 10 | [Weight two](https://huggingface.co/merileijona/exact-circuit-weight-two-5m/tree/cae344dae3b330a4e18fe34ab63bd6ed88527bb9) | `weight-two` | 4–5 | Equal magnitudes with additive wire phases |

## Run from the repository root

Use Windows, Python 3.12 and a CUDA 12.8-compatible NVIDIA driver for generation. The tested machine had a GeForce RTX 4070. The specialist worker requires 6 GiB free GPU memory at entry and enforces an 8 GiB reservation ceiling. The [runtime pins](../runtime.json) and [model manifest](release.json) describe the environment and files. Use a clean virtual environment.

```powershell
git clone --branch v2.0.0-preview.1 --depth 1 https://github.com/juhanimerilehto/exact-circuit-specialists.git
cd exact-circuit-specialists
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

### Check the archived examples on CPU

```powershell
python -m unittest gen2.test_preview
python -m gen2.smoke
```

This rechecks the [first answers](first-answers.jsonl) without loading model weights. The first three requests are earlier public examples. Each of the next seven is the first row of the corresponding published training file. The last two request extra operations. The expected outcome is ten verified programs and two holds. **This is a packaging regression.** It supplies no independent accuracy evidence.

### Generate the ten examples

```powershell
python -m gen2.download
python -m gen2.run --requests gen2/examples.jsonl --output-dir results/demo --gpu-lock-dir gpu-locks
python -m gen2.smoke --predictions results/demo/diagnostics/predictions.jsonl
```

The downloader checks immutable revisions and SHA-256 values for about 1.65 GB of files. For a smaller run, download just one model and supply the matching example.

```powershell
python -m gen2.download --models signed-graph
Get-Content gen2/examples.jsonl | Where-Object { ($_ | ConvertFrom-Json).id -eq 'signed-graph-example' } | Set-Content -Encoding utf8 graph.jsonl
python -m gen2.run --requests graph.jsonl --output-dir results/graph
```

Use a new output directory for each invocation and share one lock directory among processes using the same GPU. Each UTF-8 JSON line must have exactly `id` and `prompt`. Use 1–32 unique IDs. For exact requests consume the `circuit` in `results.json` only for status `verified`. A hold or verification failure has no deliverable circuit. The local diagnostics contain unverified text and request information. Keep them private.

The default preview command uses **no Qwen model**. It accepts a request only when exactly one contract matches. After routing, a single specialist generates the gates, arguments, wire assignments and order. The runner requires an EOS stop, parses the full raw response and compares the ideal state to the exact target up to global phase. It never repairs or retries a circuit.

### Try a proposal for alternate wording

This optional path uses one unchanged local Qwen3.5-9B Q4_K_M model. Use an existing local Ollama 0.40.24 server with `qwen3.5:9b` at the exact digest in [normalizer.json](normalizer.json). A tag alone does not establish a match. The client checks the version and digest on loopback before sending the request. The project distributes no Qwen weights. The separate download below fetches only the pinned Qwen3.5-4B **tokenizer** used to count input tokens in the study. The generator of the proposal is the 9B model.

```powershell
python -m gen2.download --normalizer-only
python -m gen2.propose --requests gen2/proposal-example.jsonl --output-dir results/proposal
Get-Content -Raw results/proposal/review.json
```

Supply one request. The client selects one of [nine instruction blocks](systems.json), sends the full request once with thinking disabled and checks the typed response. A `held` decision ends the operation. For `awaiting_confirmation`, inspect the original source, the proposed family, every field and the complete `decision.prompt`. Check units, signs, angles, branch order, wire assignments and any extra instruction. The earlier product families store normalized angles as integer microradians in `decision.fields`. The specialist prompt displays radians. Leave ambiguous, partial or incorrect proposals unconfirmed.

Only after that check, replace the placeholder below with the displayed `confirmation` digest. The digest binds the reviewed content and detects edits. It does not authenticate a person or establish that a review actually happened.

```powershell
python -m gen2.run --review results/proposal/review.json --confirm YOUR_REVIEWED_DIGEST --output-dir results/confirmed
```

A successful result here is `verified_for_confirmed_proposal`. Verification establishes agreement with the confirmed state. It cannot certify the original wording. The [public proposal fixture](proposal-example.jsonl) uses the first real-product example, so it only needs the `REAL` specialist for the final command.

## What is reproducible

The [training dataset](https://huggingface.co/datasets/merileijona/exact-circuit-specialists-gen2-training/tree/0f993e51234cc534a123cc483eb3779a421cd48b) contains all 51,998 prompt–program pairs for the selected new fits, 448,000 draw indices, optimizer details and checksums. The native codec uses BOS, the byte-level BPE prompt and SEP, followed by greedy generation through EOS. Slots 5 and 9 require the [custom position indices](positions.py) used in training. Ordinary sequential generation can change those results. Model configuration, vocabulary, call limits, batching and attention settings are pinned in [release.json](release.json).

The [report](REPORT.md) gives per-family and paired results, failure analysis and sampling limits. The [diary](DIARY.md) records development and policy selection. The [scorecard](scorecard.json) includes aggregates, audit totals, hashes, time measurements and definitions of the wording cohorts. The private evaluation panels, generation recipes for those panels, raw predictions and internal logs are withheld. Public tests cover the published examples and score arithmetic. They cannot recreate the private panels. The [v1 public benchmark](https://huggingface.co/datasets/merileijona/exact-circuit-specialists-benchmark) covers the original three families only.
