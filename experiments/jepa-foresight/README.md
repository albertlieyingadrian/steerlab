# Can V-JEPA 2 foresee an accident?

Code and scores for the [research note](report/index.html). Pairs of MuJoCo clips start from the same picture and end in an accident or a near miss.
The video is cut before the accident, and V-JEPA 2 ([arXiv 2506.09985](https://arxiv.org/abs/2506.09985)) fills in what comes next.

| File | What it is |
|---|---|
| [PREREG.md](PREREG.md) | Question, clips, predictions, with dated amendments |
| [worlds.py](worlds.py) | Makes the pairs of clips, with real physics |
| [features.py](features.py) | Runs the model on a rented GPU: features, predictions, surprise, and the follow-up measurements |
| [analyse.py](analyse.py) | Readouts, baselines and the four predictions: [results/summary.json](results/summary.json) |
| [follow_up.py](follow_up.py) | Checks added after the main results: [results/follow_up.json](results/follow_up.json) |
| [make_figures.py](make_figures.py), [reproduce.sh](reproduce.sh) | Redraw the figures from the saved scores |

In the results, the number after the slash is how many whole steps (0.13 s each) are cut away before the step with the accident.

To run everything again (about $1.50 on one L40S, plus a laptop):

```
python worlds.py data/c_train0.npz 100 0      # also c_train1 (100 100), c_train2 (100 200), c_test (100 100000)
modal run features.py --src data --parts test,train0,train1,train2
modal run features.py --src data --parts test --follow
python analyse.py data results/summary.json && python follow_up.py data results/follow_up.json
```
