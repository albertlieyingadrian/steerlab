# Can a robot use its memory when a cart disappears?

[Read the research note and try a crossing](https://albertlieyingadrian.github.io/steerlab/experiments/stopview-crossing/report/) · [Recorded inputs and scores](https://github.com/albertlieyingadrian/steerlab/tree/main/experiments/stopview-crossing/results) · [Initial design](PREREGISTRATION.md) · [Training follow-up](FOLLOWUP.md) · [Velocity control](VELOCITY.md)

A Pymunk robot receives marker readings every 50 ms. It can keep going or order a single brake. While the screen hides the other cart, two physically different worlds give the policy identical input. A model with engineered motion estimates substantially outperformed a snapshot policy when the cart stayed on course. A geometric rule did as well or better. Neither could observe a hidden speed change.

## Reproduce the study

Use Python 3.11. The reported environment used Python 3.11.15, Pymunk 7.2.0, NumPy 2.4.6 and scikit-learn 1.9.1 on CPU. Run from this folder in a clean environment.

```sh
python3 -m pip install -r requirements.txt
./reproduce.sh --dry-run
./reproduce.sh
./reproduce.sh --refit
```

The default checks the saved records, recalculates the reports and runs the separate checker. The refit option also regenerates all seven panels and trains fresh copies using the same seeds in .cache/replay. It checks byte equality against the original environment. Floating-point or compression differences across platforms can fail strict checks. PYTHON can select a different interpreter. No model downloads, API calls or GPU are required.

## Audit your own crossing

The small [auditor](audit.py) uses only the standard library. Try it on the [sample input](example.jsonl).

```sh
python3 audit.py example.jsonl --ticks 0 2 3 --target 0.95
```

The toy example yields a 30% minimum benign request fraction at tick 3. It illustrates the format and is separate from the measured results.

1. At a common decision point, fork the simulator to make two different futures. Keep the command and observations comparable. Measure contact if the robot coasts and replay every valid brake order with the controller's lag included.
2. Export a JSON line per disjoint pair. Give it a unique `pair_id` and two `worlds`. A world contains `crosses` (Boolean, contact without intervention), `rescue_ticks` (all successful order ticks, empty on benign trials) and `input_id` (nonempty string). Tick 0 is the first possible order. A hazard with no rescue at 0 is excluded from this particular denominator.
3. Assign equal input IDs only if the full pre-delivery histories are indistinguishable, including memory, maps, odometry and prior observations. The tool trusts these IDs. For varying reveal times prepare one panel per delay or reduce to a binary before/after-reveal decision as in [verify.py](verify.py). No trial should be counted in two pairs. The engine verifies identical sensor frames while histories overlap, and decision features contain no future trajectory length.
4. If neither the current nor any later brake saves a hazard after reveal, a monitor must issue an earlier order to save it. With identical early inputs the same request also applies to the harmless twin. Count such conflicts C, immediately preventable hazards H and benign approaches B. At prevention target r the minimum expected benign brake fraction is at least max(0, C − (1−r)H) / B. A zero bound is inconclusive. Reversible braking or other observations require a new analysis.

## Reading the recordings

Each main JSON gzip has one entry per layout in `layouts`. The four corresponding rows in `rows` are steady clear, steady covered, speed change clear, speed change covered. Time units matter. The first entry of `contact` is the coasting result. Index 1 + order tick + extra lag ticks is the branch for a brake, including the one-tick actuator delay. Values are the first contact time in 10 ms steps, or −1 for no contact. Order ticks span 50 ms. A first order of −1 means coasting. `track` refers to the learned classifier with an estimated motion history. The `wait` rule consults the geometric predictor only while the marker is visible. The `erased` control replaces unavailable history with a fixed-speed approximation and can be outside the training distribution. Classifier probabilities in the first three panels are ordered track, snapshot, erased. Classification uses the full precision score before serialization.

The mixture panels add a decision at tick 6 using old or updated marker positions. Unavailable measurements there use −9. The last-position control files use a shorter format containing only the coasting and immediate-brake outcomes. All trials are synthetic. No hardware safety guarantee follows.

## Reuse

Use the measured branches to compare monitor delays with contact outcomes, evaluate a different first-order policy from observations, or make timing-sensitive preference pairs. For your own task, replace the physics and observation functions and keep the matched inputs and separate outcomes. Never expose hidden parameters, future records or the length of a clip to the controller. Archive every physical case, including collisions created by a brake.
