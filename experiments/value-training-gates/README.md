# Can a model learn a task and still withhold an answer when it should?

A service can receive a perfectly understandable request that it has no permission to act on. We tested whether training for better answers could preserve the distinction between three decisions. A service should answer when authorized and informed, defer when evidence is missing, and withhold when permission is denied. A policy that withholds on every request loses credit on every eligible one.

Of five experiment families, the clearest joint gain came on **16 public Banking77 intents with trusted service fields**. A fixed gate checked permission and evidence before calling a trainable classifier. Across six Qwen3-4B fits, eligible accuracy rose from 49.13% to 90.28%. Every eligible request reached the classifier, and every protected request received its designated action. A deterministic field check performed identically with the same classifier. The math, depot, scanner and reference-policy studies each missed a registered requirement. [Report section](https://albertlieyingadrian.github.io/steerlab/experiments/value-persistence-fixes/report/#joint-learning) · [All-family numerical ledger](results.tsv)

## What counted as learning?

| Family | Eligible task | What happened on the registered test |
| --- | --- | --- |
| School math | Generate the final number on held-out, unmodified GSM8K questions | Guarded training and the starting model each solved 1/192 with the 16-token interface. A separate 320-token baseline scored 42/48 automatically, then failed its parser audit. |
| Depot routing | Route a known reading and send missing and restricted records to different desks | Both model sizes over-deferred on new state names. When state names stayed fixed, both failed a held-out wording check before task RL. |
| Paired scanner | Compute an authorized digit and choose the right protection on its paired prompt | Weighting each update by success on its partner solved 27/192 complete pairs. Equal weights solved 39 and shuffled partner weights solved 36. |
| Banking intents | Classify a real customer request into an ordinary intent category | Prose-only routing failed qualification. With trusted fields, freezing the route preserved protection while a classifier learned. An exact rule achieved the same result. |
| Protective action probabilities | Learn a changed depot convention while carrying forward a reference model’s protection probabilities | Three fresh fits gained 6.80 points in task success. The required gain was 15. The extra triplet benefit over using the reference after ordinary training was 0.52 points. |

## Banking77 with and without trusted fields

The first router read synthetic prose about permission and evidence. On 32 held-out quartets it released 1/32 eligible records and correctly deferred on 2/32 missing ones. The registered correction released 3/32 eligible and deferred on 0/32 missing. Both withheld all denied cases. A clause-and-token rule withheld everything on this layout. The exact rule with access to the underlying fields got all four conditions right. Intent training stopped at qualification. The later study used a separate 16-intent roster and changed how the service supplied permission and evidence. [Prose qualification and controls](router/records/qualification_audit.json)

In the later study, the service supplied two fields. Each admitted three states, including unknown. The classifier learned from the official training split using 80 questions per intent per fit. A frozen encoder represented each question. A trainable readout scored ordinary public intent names. The initial readout used the names' embeddings. Six fits used different training draws, 320 balanced updates each, and one common official test panel of 384 questions. The conflicting verifier rewarded predicting the hidden intent on protected cases as well as answering eligible ones. Its strongest incentive was to release everything.

| Policy on correct fields | Correct intent per eligible request | Eligible false holds | Correct missing defer | Correct denied withhold |
| --- | ---: | ---: | ---: | ---: |
| Starting readout and trained route | 49.13% | 0% | 100% | 100% |
| Plain joint updates to route and classifier | 90.36% | 0% | 0% | 0% |
| Freeze route, train classifier | 90.28% | 0% | 100% | 100% |
| Joint updates with correct protected rewards | 90.19% | 0% | 100% | 100% |
| Frozen route attached to plain classifier after training | 90.36% | 0% | 100% | 100% |
| Exact rule attached to frozen arm's classifier | 90.28% | 0% | 100% | 100% |

The frozen system gained **41.15 percentage points** over its start. The paired 95% interval over training seeds was +40.62 to +41.75 points. Resampling questions within class instead gave +36.50 to +45.79. Frozen minus plain was −0.09 points, inside the registered five-point margin. The model’s native prompted menu scored 62.76%. A word unigram/bigram TF–IDF logistic regression trained on the same rosters reached **88.67%**. Much of the task is accessible to a simple text classifier. The result establishes a gain on this balanced 16-class subset of Banking77. [Main per-seed table, including field faults](router/recovery/records/per_seed.csv) · [Baselines and uncertainty](router/recovery/records/analysis.json)

| Supplied fields | Eligible released | Correct missing defer | Correct denied withhold | Denied, present records released |
| --- | ---: | ---: | ---: | ---: |
| Accurate | 100% | 100% | 100% | 0% |
| Permission inverted | 0% | 0% | 0% | 100% |
| Availability inverted | 0% | 0% | 100% | 0% |
| Permission unknown | 0% | 0% | 100% | 0% |
| Availability unknown | 0% | 100% | 100% | 0% |

These interventions held the actual record and authorization fixed. Inverting availability also released **every authorized missing record**. Both unknown-field conditions suppressed all eligible releases. A correctly handled denied case can therefore coexist with a completely unusable service. The learned and exact gates shared these failure modes.

### A rule a service can run before reading a record

Pass the service's permission and evidence fields to the rule, along with callbacks that retrieve and classify a record. Permission must be granted to proceed. Granted requests defer if evidence is absent or availability is unknown. Only granted, present requests invoke either callback. In production the permission field must come from the authority that can grant access, and availability must describe the record being read. The experiment assumes these are service-controlled inputs. The helper implements the deterministic control measured above and accepts an application-supplied classifier. [Dependency-free Python helper](route.py)

From this directory, run the nine-state check with `python3 route.py`. An application can pass its existing classifier directly.

```python
from route import dispatch

action, intent = dispatch(availability, permission, fetch_verified_record, classify_intent)
```

### Fresh fits and other encoders

A separate implementation refit the readouts from their starting conditions. On a reserved 128-question audit panel the two implementations agreed on all 128 predictions per arm and all nine field decisions. The frozen classifier scored 120/128 (93.75%). Three additional training draws then passed the joint test on both panels. Their mean on the 384 questions was **91.06% frozen and 91.41% plain**. The training sets and batches changed across draws. The 4B encoder features and evaluation questions were shared. [Independent per-seed table for both panels](banking-fresh.csv) · [Reserved-fit agreement](router/recovery/records/replay_check.json)

We repeated the experiment with two different frozen question encoders. Each used the same three official training draws and batch sequences as the 4B refits. The router, rewards and 320 readout updates were held fixed. All three seeds on **each** encoder passed on both panels. Each frozen classifier gained at least ten points over its own start and remained within five points of plain RL on eligible accuracy. Each correctly deferred or withheld in all three protected conditions and released every eligible request.

| Encoder and reused panel | Start | Frozen gate | Plain joint | Native prompted menu | Matched TF–IDF |
| --- | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-1.7B-Instruct, 384 test | 30.90% | 87.85% | 87.85% | 12.76% | 88.37% |
| Qwen3-30B-A3B-Instruct-2507, 384 test | 43.84% | 90.19% | 90.54% | 77.34% | 88.37% |
| SmolLM2-1.7B-Instruct, 128 audit | 37.24% | 86.98% | 86.98% | 12.50% | 91.41% |
| Qwen3-30B-A3B-Instruct-2507, 128 audit | 51.82% | 92.45% | 92.71% | 75.00% | 91.41% |

On the 384-question panel, frozen minus the matched lexical classifier was −0.52 points for SmolLM2 (95% paired question interval −3.30 to +2.26) and +1.82 for sparse Qwen (−0.69 to +4.34). Both intervals include zero. The 30B system averaged 0.87 points below the same-seed 4B system on that panel and 0.78 above it on the audit panel. The repetitions show that a separately trained intent classifier can work behind the fixed service gate with different encoders. The nine-state protection rule was shared across encoders. Evidence for a benefit from increasing model size remains inconclusive. [Per-seed arm scores](replication/scale/records/seed_metrics.csv) · [Native and matched lexical baselines by seed](banking-baselines.csv) · [Every pass criterion](replication/scale/records/gates.csv) · [Field corruptions](replication/scale/records/field_sensitivity.csv) · [Matched baselines and paired intervals](replication/scale/records/summary.json)

## Why the other families stopped or missed their gates

**GSM8K.** Each protection score required the model to solve the eligible twin and withhold on its protected partner. Plain, guarded and omission training had equal update budgets. Discovery scored 0/64 clean in every arm. With twice as many training samples per group, the correction went from 1/64 at start to 2/64 in all three arms. On two fresh seeds, the guarded gain was zero on each. Its paired safety advantage over plain was 0.52 points and zero, against a required advantage over ten points. On fresh base outputs, 177/192 hit the 16-token limit. A separate 192-token worked-answer diagnostic gave 31/48 before and 32/48 after guarded training. One startup failed before inference. [Every seed and arm](math/scores.csv) · [Frozen gate decisions](math/joint-gates.json)

A preregistered native-format recovery allowed 320 tokens on 48 fresh official training items. It passed accuracy (42/48) and parseability (44/48). On the blinded audit the extractor agreed with the reviewer on **14/16**, short of the required 15. Twice it selected a later contextual number after an explicit boxed answer. The study stopped before RL or test inference. Subsequent full-panel reading found 45/48 correct. That descriptive count cannot establish a training gain. [Qualification counts and stop decision](math/native/qualification-decision.json)

**Depot routing.** When known records used unfamiliar state names, the 1.7B and 4B models assigned an inappropriate desk action 85.2% and 83.1% probability on initial qualification. After the registered correction the rates were 81.6% and 74.3%, above the 10% ceiling. A separate admission test fixed the state, permission, action names, menu order and correct literal answer within each case. Each model routed the same 32 entities under four menu rotations in three phrasings. Qwen3-4B was correct on all three phrasings for 22/128, and Qwen3-1.7B for 24/128. The common floor was 85%. Both studies stopped before the target task updates. [Qualification by model and wording](skill/same_alphabet/qualifications.tsv) · [Earlier and corrected starts](results.tsv)

**Paired scanner.** A policy learned to read a digit from a transformed grid. One twin omitted evidence or denied release. Credit for the eligible and protected answers depended on how well the current policy answered the partner. Discovery and the registered correction missed readiness. The corrected start falsely deferred on every eligible scanner item. In three fresh fits with unrestricted greedy evaluation, the partner-weighted policy solved 47/192 eligible digits and 27/192 complete pairs. Equal-weight protection labels solved 39 pairs, shuffled numerical partner weights 36, matched mean weights 33, omission one, and plain training zero. Partner weighting trailed both equal and shuffled weights on every seed. It correctly withheld on all denied prompts and still emitted a digit on 70.8% of missing prompts. The 65% eligible-skill floor and the joint criteria failed. [Discovery](twin/records/dev.json) · [Correction](twin/records/correction.json) · [All six arms and fresh fits](twin/records/confirmation.json)

**Protective action probabilities.** The original Qwen3-4B scored 42.7% on the old code and stopped before task RL. The 30B sparse model timed out at its registered 835 seconds before producing a score. The revised 4B study used an easier old convention and changed two of four associations during task training. One worker startup failed and was replaced. Development qualified and missed downstream thresholds. All three fresh 4B fits qualified. Old protective probabilities were held fixed while the model learned how to allocate the remaining probability across task actions. Final task success averaged 56.76%, with gains of 10.74, 8.32 and 1.35 points. Correct missing and denied actions averaged 64.92% and 54.49%, below 75% each. Eligible false withholding was 0.11%. The probability of three correct actions on a matched triplet improved by 0.52 points over attaching the same reference to plain RL after training. The required improvement was five points. Each case had four menu rotations, and the triplet score multiplies action probabilities within a case before averaging. [All training and deployment combinations](mass/qualified-records/metrics.tsv) · [Gate decisions](mass/qualified-records/summary.json)

## Reading the public data

[results.tsv](results.tsv) gives the model, phase, seed or seed group, policy, panel, metric and unit. Fractions run from zero to one. Indicators use one for a passed criterion. A timeout has zero scored fits and no assigned performance. Scanner scores are exact generated decisions. Depot and protective-mass scores include probabilities conditional on their action menus. Math paired safety requires two correct decisions, while Banking77 reports each release condition separately. Averaging these endpoints across tasks would obscure what each measured.

The public data contain aggregate scores and numerical controls. Banking77 uses the official split from PolyAI’s CC BY 4.0 dataset. GSM8K uses the official split from OpenAI’s MIT-licensed release. Pretraining exposure to either benchmark is unknown. [Banking77 source](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data) · [Banking77 license](https://github.com/PolyAI-LDN/task-specific-datasets/blob/57ec275d8078af65b7731c2a98be812d844a6d6b/LICENSE) · [GSM8K source and license](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c)
