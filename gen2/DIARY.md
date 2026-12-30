# Research diary · From three specialists to ten

[Technical report](REPORT.md) · [Aggregate data](scorecard.json) · [Public examples](examples.jsonl)

This is the public experimental record in execution order. It retains failed fits, rejected policies, the interrupted answer and the distinction between new and reused targets. The private evidence includes per-run launches, policy snapshots, case manifests and raw answers. This summary withholds the evaluation cases and their construction code.

## 1 · Keep the circuit as the learning target

We kept the three published models and added seven decoders of 5,253,376 parameters each. Each new fit started from the same random seed. A training example pairs a complete, exact-format request with a complete circuit from an offline constructor. Every deployed operation, argument, wire and sequence comes from the model. The verifier derives amplitudes from the specification and scores the original circuit.

Each family had 200 numerical development cases, each presented in the exact format and one alternate wording. We split semantic groups before varying the language. The two views share states. The development result for every selected fit was **200/200 exact and 0/200 alternate**. We therefore kept the exact formatting contract visible. These figures explain why the language experiment matters.

The signed graph, complex product, two-pair, single-excitation and weight-two families reached the development target in fit 1. Two families took longer.

### Unequal two-branch, slot 5

The 4,000 training rows, 16 exposures per row, model size, seed and 2,000-update budget stayed fixed. All fits used the same two evaluation views. Fit 2 gave us a concrete goal for the next comparisons. Fix all 20 three-wire misses and keep all 180 longer successes.

| Fit | Training change | Three wires | Four wires | Five wires | Exact | Other wording |
|---|---|---:|---:|---:|---:|---:|
| 1 | Uniform baseline | 2/20 | 30/40 | 140/140 | 172/200 | 0/200 |
| 2 | Five wires first | 0/20 | 40/40 | 140/140 | 180/200 | 0/200 |
| 3 | Pair shorter widths within batches | 0/20 | 39/40 | 140/140 | 179/200 | 0/200 |
| 4 | Align digits, five wires first, mask bug | 0/20 | 0/40 | 138/140 | 138/200 | 0/200 |
| 5 | Align digits, mix widths from the start, mask bug | 0/20 | 0/40 | 138/140 | 138/200 | 0/200 |
| **6** | **Fit 5 with an explicit training mask** | **20/20** | **40/40** | **140/140** | **200/200** | **0/200** |

Only two three-wire supports contributed those 20 development cases. Fit 2 added an unnecessary controlled operation in ten and omitted a required one in ten. Changing minibatch composition did little. We reserved five position indices for each binary string and right-aligned its digits. In fits 4 and 5, Transformers 4.56.2 interpreted position gaps as packed sequence boundaries when the training attention mask was missing. That cut off part of the prompt. Those fits cannot isolate the effect of digit alignment. The explicit attention mask in fit 6 kept the prompt visible. It retained every longer success from fit 2.

### Affine plane, slot 9

| Fit | Training and position convention | 3 wires | 4 wires | 5 wires | Exact | Other wording |
|---|---|---:|---:|---:|---:|---:|
| 1 | Minimal witness, sequential positions | 20/20 | 59/60 | 109/120 | 188/200 | 0/200 |
| 2 | Minimal witness, evenly spaced assignment starts | 0/20 | 31/60 | 109/120 | 140/200 | 0/200 |
| 3 | Explicit identities, sequential positions | 11/20 | 60/60 | 116/120 | 187/200 | 0/200 |
| 4 | Explicit identities, aligned assignments and common answer start | 20/20 | 60/60 | 117/120 | 197/200 | 0/200 |
| 5 | Fit 4 with line-based response positions | 20/20 | 60/60 | 120/120 | 200/200 | 0/200 |

Fit 2 changed the positions where answers started at different widths. It had 25 parse failures. For fit 3 we replaced only the training witnesses after checking all 8,000 rows again. The new witnesses contain 30,600 identity operations. Each extra wire has a place for each variable and the constant term. Absent terms receive explicit identities in the supervised circuit. No identity gets added to model output. Fit 4 fixed the assignment and suffix positions. Fit 5 also spaced short output lines using only previously generated tokens. All five fits used the same prompt and target panels.

## 2 · Freeze the models before independent synthetic confirmation

The seven selected fits each delivered 384/384 on their strict fresh split. We kept the 96 three-wire affine transfer cases separate because every possible support had already been seen. The [report](REPORT.md) gives the split units and boundary tests. On a separate panel of 960 states across all ten families, the exact runner delivered every case.

One shared instruction for Qwen3.5-9B yielded 1,134/2,880 correct alternate deliveries under simulated review. Among 115 wrong typed proposals that cleared the checks, 54 changed pair assignments, 52 reordered wires or steps, six selected another family and three changed signs or values. Every resulting circuit passed verification against the proposed state. Verification alone cannot establish source intent.

## 3 · Reconstruct the original baseline and set a target

On the original-family subset of that initial panel, direct generation with the intended specialist supplied passed 527/864. The original 1+3 policy, called v29, preserved 759/864 specifications and delivered 667/864 under simulated review. It retained 522 direct successes, gained 145 and lost five. Sixteen of 144 controls reached review.

Before sampling the next panel we fixed the proportional floors at 759/864 for proposal agreement and 667/864 for delivery, including the latter floor per family. We also required matching or beating v29 on the original three families combined. A single wrong proposal or control reaching review failed that cohort's safety criterion. The floors apply independently to each wording cohort.

## 4 · Develop a family-specific proposal policy

All tuning here used the consumed initial panel. We kept the ten circuit checkpoints and the quantized Qwen model fixed. Visible words and notation chose one of nine instructions. Two product families shared one. Every model response was used once. If a conversation stayed byte-identical across conditions, we reused that response. An unchanged specialist dispatch for the same input likewise reused its original first circuit. A change to the checks alone did not justify resampling.

| Pilot | New Qwen calls | Preserved and eligible | Ordinary | Reordered | Compact | Gains / losses vs previous | Intended control label | Control passes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 480 | 298/360 | 100/120 | 102/120 | 96/120 | — | 115/120 | 0/120 |
| 2 | 242 | 345/360 | 109/120 | 116/120 | 120/120 | 58 / 11 | 98/120 | 0/120 |
| 3 | 144 | 359/360 | 120/120 | 119/120 | 120/120 | 15 / 1 | 102/120 | 0/120 |
| 4, veto replay | 0 | 359/360 | 120/120 | 119/120 | 120/120 | 0 / 0 | 102/120 | 0/120 |

The first pilot lost 62 valid requests to refusals. Single excitation accounted for 35. Subsequent instructions clarified which fields determine a state, how pair amplitudes combine and how the remaining single-excitation amplitude is defined. Separate checks exposed a sign-matching error and incompatible trailing instructions. The development results include the pilot rows.

On the full development panel 2,873 valid proposals reached review and led to 2,873 correct circuits. One incomplete graph control also reached review. A further placeholder check blocked it without another model call. The selected policy retained 1,132 successes from the shared instruction, gained 1,741 and lost two. These were selection results.

## 5 · First independent draw

We froze the first family-specific policy and screened against 153,918 archived vectors in 87 archives. Each of 960 new numerical states had an exact request, three established styles and one additional form. Forty three-wire unequal-branch requests reused older states with new wording. We scored them separately. Two preparation attempts stopped before inference. The corrections concerned graph representation and an out-of-contract complex-product value. Both failures stayed in the log.

All 960 exact responses parsed. The verifier delivered 956 and withheld four. Three product responses had a changed angle. In the equal two-branch response the wire assignments differed. All 672 new-family cases succeeded.

The direct alternative received the intended family and unchanged text. The worker reached its memory limit during the 840th answer. We counted that incomplete answer as failed, preserved the entire attempted prefix and processed the remaining 3,040 requests after releasing idle cache. The score includes all 286 length-limited answers.

| Direct specialist cohort | Parsed | Structure valid | Correct first circuit |
|---|---:|---:|---:|
| Original three, established descriptions | 792/864 | 741/864 | 514/864 |
| Seven additions, established descriptions | 33/2,016 | 25/2,016 | 0/2,016 |
| Original three, additional descriptions | 276/288 | 266/288 | 165/288 |
| Seven additions, additional descriptions | 0/672 | 0/672 | 0/672 |
| Three-wire transfer only | 0/40 | 0/40 | 0/40 |

On established styles the original policy delivered 655/864 for the original three and the first family-specific policy delivered 852/864 on the same inputs. Across all ten families, the shared policy delivered 1,167/2,880 and the family-specific policy delivered 2,856/2,880. The additional wording exposed a sharp drop to 642/960 for the family-specific policy. The checks vetoed 238 correct proposals and let two incomplete graph controls through. We closed this comparison and designated the entire draw as development data for the revision.

## 6 · Compare two revisions without changing the checkpoints

We added checks for explicitly ordered value lists, relative-phase references, unresolved details and incompatible operations. Condition A revised the graph, single-excitation and affine instructions. Of 4,840 messages, 1,438 changed and 3,402 reused their first answer. Condition B revised only single excitation and affine again.

| Development condition | Established proposals correct past veto | Additional proposals correct past veto | Lowest family on additional wording | Controls at review |
|---|---:|---:|---|---:|
| A | 2,877/2,880 | 947/960 | 90/96 affine | 0/960 |
| B | 2,859/2,880 | 931/960 | 70/96 single excitation | 0/960 |

B improved affine but lost 21 single-excitation requests relative to A on the additional wording. The lowest-family criterion selected A. We restored the selected source snapshot and checked its hashes. Of 3,864 specialist dispatches, 3,551 matched an earlier input and 313 were new. The development deliveries were 2,865/2,880 and 943/960, plus 40/40 transfers.

## 7 · Second freeze and final draw

The second lock fixed 79 source files, all checkpoints and the selected instruction blocks. The exclusion check covered 154,918 archived vectors in 88 archives. We qualified 7,240 inputs. These comprised 960 exact requests, 4,800 alternate requests on those same states, 1,440 controls and 40 separate transfers. The fifth alternate form was written after the second freeze. Some structural supports necessarily recur. The numerical states in the main panel were new.

The exact run produced 960 verified first circuits. The original v29 policy received 1,872 applicable inputs and dispatched 1,002 circuits in the offline analysis.

| Cohort | Qwen agrees | Correct past veto | Simulated delivery | Wrong at review | Controls at review |
|---|---:|---:|---:|---:|---:|
| Established | 754/864 | 666/864 | 666/864 | 0 | 16/144 |
| Previously tested forms | 214/288 | 96/288 | 96/288 | 0 | 9/144 |
| New forms | 208/288 | 192/288 | 192/288 | 0 | 23/144 |

The revised policy received the full set of 6,280 alternate, control and transfer inputs. Its 6,280 first responses included ten length stops. The proposal worker used 4,158.35 seconds. The circuit worker used 823.30 seconds for 4,710 offline dispatches. They ran sequentially on an RTX 4070. These measurements include worker setup and checks. They exclude user review time.

| Cohort | Qwen agrees | Correct past veto | Simulated delivery | Wrong at review | Controls at review | Correct hold label |
|---|---:|---:|---:|---:|---:|---:|
| Established | 2,879/2,880 | 2,879/2,880 | 2,879/2,880 | 0 | 0/480 | 365/480 |
| Previously tested forms | 948/960 | 948/960 | 948/960 | 0 | 0/480 | 315/480 |
| New forms | 804/960 | 804/960 | 804/960 | 0 | 39/480 | 328/480 |
| Three-wire transfer | 40/40 | 40/40 | 40/40 | 0 | Separate | Separate |

All delivery figures in these two tables assume a simulated reviewer with access to the target. An incorrect hold label or malformed response can still block a request. The last column therefore differs from the total held. The 39 new controls each produced a circuit that verified against the proposed state. We did not approve any of them. The 156 failures on valid new wording occurred before specialist dispatch. Pair-angle order and single excitation account for 152 of the 156. See the [failure breakdown](REPORT.md#why-the-new-forms-failed).

## 8 · Close the study and check packaging separately

The wording study used 46,719 first responses across 76 records, with 73 completions and three failed attempts. It made zero training updates. A separate parser and NumPy simulator agreed on 21,467 verdicts where a reference was available. This count includes repeated states and reused answers. The audit also identified 133 verified programs for controls without a unique in-scope reference.

For release we checked all training rows and draw indices against their source records. A clean checkout loaded the ten downloaded checkpoints, generated ten first programs and withheld both controls. Seven example requests came from training. The other three came from the earlier public panel. One additional public request to the pinned Qwen model preserved both real angles and stopped for inspection. This is a packaging regression only. Independent human confirmation is pending.
