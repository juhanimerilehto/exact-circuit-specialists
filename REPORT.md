# Exact Circuit Specialists v1

## What ships

The three circuit specialists are independently usable 124,428,416-parameter GPT-style decoders from the project's random-initialization lineage. The release pins real-product candidate 8, equatorial-product candidate 3, and two-branch entangled candidate 21. Their task is to generate complete, unmeasured OpenQASM 2.0 from a fully specified request.

The exact-format harness checks the entire request, routes to one specialist, and formats the accepted values using the model's canonical input format. The model generates the circuit's gates, order, wires and parameters. The verifier parses the original program and compares its ideal zero-input state to the requested state, up to global phase. It returns the original answer on success. Requests outside the contract and incorrect, incomplete or operationally failed outputs are held. There is one attempt per admitted request.

Product requests bind one angle to each wire and require at least one nonzero entry. Decimal angles use up to six places, with nonzero magnitudes from 0.110001 to 2.899999 radians. The two-branch family also accepts zero and the phase anchors `pi/2`, `pi`, and `-pi/2`. Qubit 0 is the least significant wire, at the right of each printed binary label. The two branches differ on at least two wires and have no common one bits.

The qualified path uses deterministic routing. The experimental free-form path used upstream Qwen3.5-9B through Ollama with unchanged weights. Experiments changed the system prompt, the allowed proposals and the simulated review logic. That mixed workflow is measured separately below. [Recorded normalizer prompt, digest and settings](experimental-normalizer.json) · [Upstream normalizer](https://ollama.com/library/qwen3.5:9b)

## Public reproducibility benchmark

| Public cases | Correct first circuits | Verified delivery | Correct holds |
|---|---:|---:|---:|
| Real product | 8/8 | 8/8 | — |
| Equatorial product | 8/8 | 8/8 | — |
| Equal-weight two-branch | 8/8 | 8/8 | — |
| Off-contract controls | — | — | 6/6 |
| **Total** | **24/24** | **24/24** | **6/6** |

The project generated and froze 30 synthetic questions before running the released checkpoints. The 24 circuit cases use distinct numerical targets and cover both exact-format templates, with two or three qubits for product states and two through five qubits for two-branch states. Six extra requests exercise the hold boundary. The harness sees only IDs and prompts. The evaluator sees the analytical target and gives credit for any equivalent complete circuit. The public dataset includes references, raw first predictions, delivery outcomes and a frozen protocol.

The state audit checked for exact overlap with the recorded training corpora and earlier state-vector panels. This small panel measures reproducibility within the stated contract. It does not estimate arbitrary free-form effectiveness or quantum hardware fidelity.

## Private qualification and research diary

| Evaluation | Result | Interpretation |
|---|---:|---|
| Two exact-format qualification panels | 383/384 correct first circuits | The verifier withheld the one incorrect circuit. Its rotation parameter differed from the request. |
| Last 192-case exact-format panel | 192/192 correct first circuits and verified deliveries | The final exact-format qualification panel passed. This panel is included in the 384-case total. |
| Exact-format input boundary stress | 1,536/1,536 mutations held | Synthetic control inputs measure the tested admission boundary. |
| Output corruption controls | 1,337/1,337 blocked | Synthetic mutations of model output test the verifier. |
| Isolated application integration | 24/24 verified deliveries and 3/3 holds | Windows CUDA bundle test. Ten application fault tests passed as well. |
| Experimental mixed workflow | 59/72 correct complete circuits under simulated review | 36/36 exact-format and 23/36 free-form. All 24 additional hold cases were withheld. |

The initial qualification preserved an incorrect raw response with an incorrect rotation angle. The numeric verifier detected the difference even though the program parsed. The subsequent exact-format qualification began with a newly authored frozen panel. Its 192/192 outcome is reported alongside the earlier result. Sealed questions, reference states, and case-level artifacts remain private.

The mixed run scores a simulated-review policy. Human-written confirmation and an authenticated, deployed review workflow remain unverified. It makes no claim about arbitrary quantum circuits, physical hardware execution, or large-register scaling.

## Individual specialist panels

| Specialist | Fixed panels | Fresh synthetic wording |
|---|---:|---:|
| Real product candidate 8 | 3,197/3,200 | 400/400 across 200 paired states |
| Equatorial candidate 3 | 1,200/1,200 | 400/400 across 200 paired states |
| Two-branch candidate 21 | 13,789/13,800 shared panel | 797/800 across 400 paired states |

The separate entangled layout panel scored 1,094/1,100, with 96/100 targets correct in every tested view. The entangled candidate missed the original zero-error gate and was accepted at the measured level. Correlated prompt views share a numerical target. These panels have different protocols and denominators.

## Training provenance

The [training dataset](https://huggingface.co/datasets/merileijona/exact-circuit-specialists-training) publishes the input text, target circuits and example order for the final three continuations. Prompts and reference circuits are unchanged. The working tables have extra internal columns.

| Candidate | Optimizer updates | Draws | Fresh optimizer settings |
|---|---:|---:|---|
| Real product 8 | 4,000 | 64,000 | AdamW, batch 16, microbatch 2, 200-update warmup, 5e-5 peak to 5e-6 |
| Equatorial 3 | 3,000 | 48,000 | AdamW, batch 16, microbatch 2, 200-update warmup, 5e-5 peak to 5e-6 |
| Two-branch 21 | 10,000 | 160,000 | AdamW, batch 16, microbatch 2, 250-update warmup, 2e-6 to 2e-7 |

All three continued previous checkpoints in the project's scratch lineage. The data release covers the final continuations. Earlier parent weights and complete optimizer lineage are outside this release.

Inference uses greedy FP32 CUDA decoding with eager attention, a native byte BPE tokenizer and one first answer per request. Real and equatorial output caps are 256 tokens for this harness. The entangled cap is 4,096 tokens. [Pinned model revisions and hashes](release.json)
