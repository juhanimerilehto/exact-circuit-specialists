# Generation 2 · Verified OpenQASM state preparation

**Ten exact contracts, two different questions.** Can a model generate a correct circuit from a precise target? Can an assistant preserve that target when the wording changes? The seven new specialists verified **2,688/2,688** first circuits on the strict synthetic confirmation split. On the final ten-family draw the exact runner delivered **960/960**. The assisted workflow delivered **2,879/2,880** on established descriptions and **804/960** on new forms under target-aware simulated review. **39/480 new controls reached review**, even though they required clarification or rejection.

This is a research preview. A simulator can verify a circuit against the wrong specification. The public exact runner bypasses Qwen. The experimental proposal command stops for explicit confirmation. No human confirmation study has been completed.

[Run the preview](README.md) · [Machine-readable scores](scorecard.json) · [Research diary](DIARY.md) · [Checkpoint revisions](release.json)

## Scope and measurement

All tasks prepare ideal pure states on two to five qubits from zero. Each specialist is a randomly initialized GPT-2 decoder trained on complete OpenQASM 2.0 programs. The original three have 124,428,416 parameters each. The new seven have 5,253,376 each. The new models share a tokenizer with 1,497 entries, a 512-position context, six layers, four attention heads, width 256 and feed-forward width 1,024. Each selected fit used 2,000 updates with 32 examples per update. The two special [position conventions](positions.py) align binary strings for unequal branches and assignments and past line breaks for the affine family. The [training release](https://huggingface.co/datasets/merileijona/exact-circuit-specialists-gen2-training) contains all 51,998 training rows and 448,000 draw indices for the seven selected fits.

The runner and [verifier](../benchmark/capability.py) check the first raw response, including EOS and the absence of an encoding error, before any delivery. Verification uses Qiskit 2.5.2 strict `qasm2.loads` with external include search disabled, requires the requested number of wires and zero classical bits, and rejects measurements. `Statevector.from_instruction` simulates the program. The [comparison](../benchmark/capability_math.py) aligns global phase at a largest-magnitude reference amplitude, then requires a maximum absolute complex amplitude error of at most `1e-8`. A syntactically valid wrong circuit counts as a failure. The harness neither repairs answers nor searches for a better sample. The study measures ideal state preparation. It says nothing about optimal gate counts, device noise or general circuit synthesis.

## Confirmation of the seven new models

We fixed the confirmation rule before any confirmation inference. Require at least 383 verified correct deliveries out of 384, all syntactically valid, no missing or operational failures, no incorrect deliveries and no false acceptance in the exact boundary tests. Affine also had to pass every supplemental three-wire transfer case. Results use first responses, EOS, exact widths, zero classical bits and state equivalence up to global phase at tolerance 1e-8.

| Slot and specialist | Frozen fit | Fresh exact | Independent split units | Scope |
|---|---:|---:|---:|---|
| 4 Signed graph | 1 | 384/384 | 164 graphs | Five wires, labelled edges held out across sign choices |
| 5 Unequal two-branch | 6 | 384/384 | 65 branch pairs | 30/30 on three wires, 80/80 on four and 274/274 on five |
| 6 Complex product | 1 | 384/384 | 960 local factors | 192 cases per width, two and three wires |
| 7 Two entangled pairs | 1 | 384/384 | 384 unordered joint states | 128 cases for each wire partition |
| 8 Single excitation | 1 | 384/384 | 384 angle prefixes | 128 cases each at three, four and five wires |
| 9 Affine plane | 5 | 384/384 | 112 supports | 64/64 on four wires and 320/320 on five |
| 10 Weight two | 1 | 384/384 | 384 phase groups | 192 cases per width, four and five wires |

**Strict confirmation was 2,688/2,688.** All six three-wire affine supports had prior exposure. A separate set with new relative phases passed 96/96 on those supports. Those 96 were kept out of the strict count. Unequal two-branch had just four unused three-wire supports. Three carried the 30 confirmation cases and one carried ten mixed cases. Repeated states with different parameters on a shared support are correlated. These finite results do not imply a population success probability of 100%.

Across the 2,784 confirmation and transfer cases, the harness held 8,352/8,352 input mutations and 19,488/19,488 output corruptions. The mixed exact panel added 2,880/2,880 and 6,720/6,720 respectively. These are CPU checks of the router and verifier. We supplied deliberately bad inputs, incorrect or malformed witnesses and mismatched targets. They provide no extra model trials.

On the initial ten-family mixed panel the exact path delivered **960/960**. With the shared instruction, **1,134/2,880** alternate requests produced correct circuits under target-aware simulated review. All 1,249 typed proposals for valid inputs yielded circuits that verified against the proposed state. **115** changed the user's target. Of 480 controls, two reached review. The later wording study used this panel for development.

## Matched comparison with the original 1+3

On the first independent draw, with the intended family supplied, the original specialists alone solved **514/864** established alternate requests. The original 1+3 delivered **655/864** under simulated review. The first routed 1+10 delivered **852/864** on those very same requests. On a second independent draw, original v29 delivered **666/864** and the revised 1+10 delivered **864/864**. Neither comparison required retraining.

## Second draw, final locked comparison

We locked the revision before generating 960 more numerical states, 96 per family. Each state had one exact request and five alternate descriptions. Three used the established styles. The fourth used the previously difficult forms. The fifth used new language written after the second freeze. Each wording cohort has 480 controls. The original three-family workflow received the same 1,872 applicable held inputs, including 432 controls. All assisted delivery figures assume **simulated review with access to the true target**.

| Alternate requests | Original v29 on three | Revised on same three | Paired gains / losses | Revised on new seven | Revised on all ten | All criteria |
|---|---:|---:|---:|---:|---:|---|
| Established styles | 666/864 | 864/864 | +198 / 0 | 2,015/2,016 | **2,879/2,880 (99.97%)** | Pass |
| Previously tested forms | 96/288 | 287/288 | +191 / 0 | 661/672 | **948/960 (98.75%)** | Pass |
| New forms | 192/288 | 288/288 | +96 / 0 | 516/672 | **804/960 (83.75%)** | Fail |

Under the target-aware simulation, the revised system kept every original success across those three comparisons. Every correct proposal that cleared the source checks yielded a correct circuit under both policies. The original checks also held back 222 correct proposals on this draw. [The diary](DIARY.md) gives the separate counts.

| Family | Exact /96 | Established /288 | Previously tested /96 | New /96 | All five alternate descriptions /96 | New controls at review /48 |
|---|---:|---:|---:|---:|---:|---:|
| Real product | 96 | 288 | 96 | 96 | 96 | 9 |
| Equatorial product | 96 | 288 | 96 | 96 | 96 | 0 |
| Equal two-branch | 96 | 288 | 95 | 96 | 95 | 8 |
| Signed graph | 96 | 288 | 96 | 96 | 96 | 10 |
| Unequal two-branch | 96 | 288 | 96 | 95 | 95 | 2 |
| Complex product | 96 | 288 | 96 | 95 | 95 | 6 |
| Two entangled pairs | 96 | 288 | 96 | **10** | 10 | 0 |
| Single excitation | 96 | 287 | 92 | **30** | 29 | 0 |
| Affine plane | 96 | 288 | 89 | 96 | 89 | 4 |
| Weight two | 96 | 288 | 96 | 94 | 94 | 0 |
| **All ten** | **960/960** | **2,879/2,880** | **948/960** | **804/960** | **795/960** | **39/480** |

All three established descriptions worked on 959/960 targets. Adding the previously tested form reduced that to 947. Requiring all five descriptions and the exact request left **795/960 (82.81%)**. Four targets passed three alternate forms, 161 passed four and 795 passed all five. Among the original 288 states, all five worked on **287** with the revised system and **96** with v29. The separate unequal two-branch check passed **40/40** new descriptions of previously evaluated three-wire states. Both exact draws rejected every off-contract input and corrupted output in their suites, 2,880 and 6,720 per draw respectively.

### Why the new forms failed

- **Two entangled pairs** lost 86 of 96. Qwen asked for clarification 52 times, returned invalid fields 23 times, misassigned pair angles nine times and declined two requests. The source check blocked the nine wrong specifications.
- **Single excitation** lost 66 of 96. Qwen labelled all 66 complete requests as unsupported.
- **Other families** lost four in total. Two weight-two value or sign errors were blocked, one complex product response had invalid fields and one unequal two-branch response was incomplete.

These errors occurred before circuit generation. All 804 correct proposals passed the source checks and produced correct first circuits. Across the three valid cohorts, the veto blocked all 12 wrong typed proposals, including one single-excitation wire-order error on established phrasing.

A post hoc breakdown gives two leads for a follow-up. The new pair descriptions gave the phase before the polar angle. When the two pairs appeared in increasing order of their first wire the system solved 10/51, compared with 0/45 in the opposite order. On single excitation the score fell from 23/32 at three wires to 5/32 at four and 2/32 at five. Each family had just one new formulation, so these differences alone cannot identify the cause.

| Controls reaching review | Original v29 on three | Revised on same three | Revised on all ten |
|---|---:|---:|---:|
| Established | 16/144 | 0/144 | 0/480 |
| Previously tested | 9/144 | 0/144 | 0/480 |
| New | 23/144 | 17/144 | **39/480** |

Of the 39 new controls reaching review, 21 left a wire mapping unresolved, ten questioned the transcription and eight requested an additional controlled operation. All 39 produced circuits that verified against the proposed specification. The 17 passes in the original three included nine shared with v29 and eight introduced by the revision. Fourteen earlier passes were fixed. A correct circuit for a guessed or partial state still leaves the user's request unresolved. No automatic alternate delivery took place.

**Decision.** Keep exact routing. Require confirmation for all alternate wording. The new cohort exceeded the overall 77.2% delivery floor and matched or beat v29 on the original three. It missed the 87.8% proposal floor, the family minimum and the zero-control requirement. The priorities for future work are unresolved wire mappings, uncertain transcriptions, additional operations, pair-angle order and single-excitation descriptions. Any revision needs another frozen test. This comparison closed without changing the model, thresholds or test cases in response to the final score.

## What the original specialists could do

The three published specialists reached very high accuracy on the prompts designed for them. The [release report](../REPORT.md) and [paper](https://doi.org/10.48550/arXiv.2612.16559) used several different panels. Keep those denominators separate.

| Original model alone | Fixed evaluation | Fresh wording within that study |
|---|---:|---:|
| Real product | 3,197/3,200 | 400/400 |
| Equatorial product | 1,200/1,200 | 400/400 |
| Equal two-branch | 13,789/13,800 | 797/800 |

The original workflow delivered 383/384 exact requests across two sealed panels. On a smaller synthetic mixed panel it delivered 36/36 exact and 23/36 alternate requests. The Gemini-assisted pilot recorded 18/18 exact and 10/18 alternate. The alternate scores assume a reviewer with the correct target. No sealed or assisted case was reopened for this study.

For a matched starting point we [finished the earlier v29 comparison](DIARY.md) on the same 288 numerical states used in the original three families of the initial ten-family study. All 288 exact requests succeeded. Of 864 alternate descriptions, the specialists alone solved **527**, the original Qwen preserved **759** specifications and the full original workflow delivered **667** correct circuits. The improvement included 145 gains and five losses. Sixteen of 144 controls reached review. The previous ten-family shared instruction delivered only 1,134/2,880 across all families. This earlier panel served as development data.

We fixed the [reference criteria](scorecard.json) before drawing new cases. Qwen had to preserve at least 759/864 (87.8%) by proportion. Correct delivery had to reach 667/864 (77.2%) overall and in every family, and at least match paired v29 on the original three combined. A wrong specification or a control reaching review fails the safety criterion. Every criterion applies separately to each wording cohort.

## What changed

One unmodified local Qwen3.5-9B (Q4_K_M) serves ten frozen specialist checkpoints. The research router accepts an exact request only if it matches one contract. It sends that input straight to its specialist. The alternate path is a separate, review-only experiment.

1. For a held request, visible notation and words select one of nine instructions. The two original product families share one. Qwen reads the full text once, then either requests a hold or proposes a typed state. No evaluator label chooses an instruction.
2. The harness checks the schema, ranges and evidence for the proposed values, signs, assignments and conventions. It can veto a specification. It cannot supply or fix a field. Named wire and branch roles let Qwen describe values in the order the user gave them.
3. For each proposal past the veto, an offline worker formats the specialist request and obtains a single complete OpenQASM program. The specialist chooses all gates, parameters, wires and ordering. The evaluator checks the raw response against both the proposed state and, where one exists, the original target.
4. **Simulated delivery** requires a correct proposal, verification and a correct circuit against the actual target. The simulated reviewer knows that target. A control or wrong proposal getting past the veto is recorded even if the simulator rejects its circuit. Actual users supplied no approvals.

The shared instruction, v29 and each revision are separate policies. The direct baseline has the intended specialist supplied and sees the unchanged text. None of the policies repairs, resamples or selects among circuit outputs. Qwen used one greedy response with thinking off, a 2,048-token context and 128 output tokens. The [model lock](release.json) fixes each specialist's decoding settings. The simulator compares amplitudes up to global phase with tolerance 1e-8.

## First draw, specialists alone and together

We froze the first family-specific harness before sampling 960 new numerical targets. Each family supplied 96. Each target had an exact request, three established styles and one additional description. We ran the direct, shared and family-specific arms on the same alternate texts. Original v29 ran on the subset for the three published models. These were genuine held-out results at the first freeze. The first draw later informed revision two. The 514 direct successes across ten families all came from the original three, giving 514/864 on those families and 514/2,880 overall.

| Family | Exact /96 | Direct /288 | v29 /288 | Shared 1+10 /288 | First routed 1+10 /288 |
|---|---:|---:|---:|---:|---:|
| Real product | 94 | 226 | 281 | 198 | 282 |
| Equatorial product | 95 | 279 | 285 | 156 | 285 |
| Equal two-branch | 95 | 9 | 89 | 0 | 285 |
| Signed graph | 96 | 0 | — | 196 | 281 |
| Unequal two-branch | 96 | 0 | — | 19 | 288 |
| Complex product | 96 | 0 | — | 158 | 288 |
| Two entangled pairs | 96 | 0 | — | 226 | 287 |
| Single excitation | 96 | 0 | — | 189 | 287 |
| Affine plane | 96 | 0 | — | 25 | 285 |
| Weight two | 96 | 0 | — | 0 | 288 |
| **Original three** | **284/288** | **514/864** | **655/864** | **354/864** | **852/864** |
| **Seven additions** | **672/672** | **0/2,016** | — | **813/2,016** | **2,004/2,016** |
| **All ten** | **956/960** | **514/2,880** | — | **1,167/2,880** | **2,856/2,880** |

On the original three, v29 gained 155 and lost 14 relative to direct on the three established styles. The family-specific policy added 197 successes over v29 and lost none. Equal two-branch alone contributed 196 of those gains. Across ten families it gained 1,691 and lost two against the shared instruction. All three established styles worked on 944/960 targets under the first routed policy, 93/960 with the shared instruction and 128/960 directly.

| First draw | Valid | Correct proposal | Correct past veto | Simulated delivery | Wrong at review | Controls at review |
|---|---:|---:|---:|---:|---:|---:|
| Established, v29 | 864 | 748 | 665 | 655 | 1 | 16/144 |
| Established, shared | 2,880 | 1,172 | 1,172 | 1,167 | 103 | 2/480 |
| Established, routed | 2,880 | 2,868 | 2,868 | 2,856 | 0 | 0/480 |
| Additional, v29 | 288 | 217 | 96 | 94 | 0 | 11/144 |
| Additional, shared | 960 | 368 | 272 | 270 | 31 | 0/480 |
| Additional, routed | 960 | 882 | 644 | 642 | 0 | 2/480 |

The extra descriptions exposed a failure behind the high established-style score. With the family supplied, direct generation solved 165/960, all on the original three. On those same three, both v29 and the first routed policy delivered only 94/288. The first routed policy vetoed 238 **correct** proposals across all ten, including 144 ordered lists and 94 statements about relative phase. Two incomplete graph assignments reached review. The 134 wrong proposals past the shared policy across the two cohorts all produced circuits that verified against the proposed state. Verification alone cannot catch a wrong interpretation.

### Revision and selection

We used that entire draw for development under the second protocol. The [revised source checks](review.py) recognize explicitly ordered scalar and paired lists and more ways of identifying a phase reference. They also flag tentative assignments, incompatible initial states and extra operations. Three instruction blocks clarify graph signs, the last amplitude in a single excitation and affine phase coefficients. All model weights stayed fixed.

Two complete policies were compared. The selected policy's lowest family score on the additional descriptions was 90/96 at the proposal stage. A second version improved affine but lowered single excitation to 70/96 and was rejected. The chosen policy delivered 2,865/2,880 established and 943/960 additional requests, holding all 960 controls. **These are development scores.** Unchanged conversations and identical dispatches reused their original first answers. [The diary](DIARY.md) records both policies, regressions and retained answers.

## Evidence and limits

The [aggregate evidence index](scorecard.json) records both policy freezes, model digests, options, denominators, paired gains and losses, timing and audit counts. The [diary](DIARY.md) gives the order of experiments. The evaluation prompts, targets, generators and outputs remain private. Aggregate hashes identify the source records. They do not make those private trials independently reproducible. The same quantized Qwen and RTX 4070 were used for the paired comparisons.

- **Independence.** These are synthetic inputs written within this project. The final numerical panel excluded the preceding panel and earlier archives up to global phase. Graph edge sets, unequal two-branch supports and affine supports are finite. The test uses fresh signs, mixings or phases on previously used patterns, including 16 affine cases with three-wire supports that occurred in training or initial development. Repeated wordings share states. The extra 40 tests use earlier states. The separate broad 96-case benchmark was untouched.
- **Operational failures.** Two first-draw preparation attempts stopped before inference. Their logged recoveries fixed the representation of graph fixtures and excluded a value outside the complex-product contract. The first direct run hit its memory guard during one answer. That partial answer counts as a failure. The continuation handled only 3,040 untouched requests after releasing idle cache. All 286 length-limited direct answers remain in the denominator. The original deadlines, settings and evidence were retained.
- **Scope.** These are bounded state-preparation tasks on two to five qubits. The results describe first circuits on the tested contracts and assisted coverage under target-aware review. They do not measure deployed user approval, unseen human language or general circuit synthesis. Human confirmation remains pending. The three original checkpoints and default application are unchanged. The new runner is a separate opt-in command.

### Reconciliation

The independent implementation audit checked all 75 preceding study records, including failed attempts, their source versions, input hashes, receipts, the ten checkpoint sets and the local Qwen files. A separate parser and NumPy simulator checked 21,467 verified programs with known targets across the recorded workflows. It agreed on every verdict, including programs verified against incorrect proposals. Another 133 verified programs came from controls without a unique in-scope reference. These counts include repeated states and retained programs.

Including the audit, 73 of 76 studies completed. Three failed attempts remain recorded alongside their recoveries. The study used 46,719 of 50,000 first responses, including the interrupted generation, comprising 25,414 Qwen responses and 21,305 specialist attempts. It used zero optimizer updates. The CPU checks passed 187 study tests and 10 tests of the separate release app. These are the original study counts. The public packaging check is a separate regression on previously seen examples.
