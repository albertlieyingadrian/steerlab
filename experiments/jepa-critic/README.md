# Can a video model's surprise judge physics?

Code and scores for the [research note](report/index.html). V-JEPA 2 ([arXiv 2506.09985](https://arxiv.org/abs/2506.09985)) guesses what comes next in a video, and its
error ("surprise") is used as a physics score, on matched MuJoCo pairs and on AI-generated videos that people have rated ([VideoPhy-2](https://arxiv.org/abs/2503.06800)).

| File | What it is |
|---|---|
| [PREREG.md](PREREG.md) | Question, clips, predictions, with dated amendments |
| [modal_app.py](modal_app.py) | Runs both models on a rented GPU: surprise, features, answers, and the follow-up on matched pairs |
| [analyse.py](analyse.py) | Every main number: [results/summary.json](results/summary.json); one row per video: [results/scores.csv](results/scores.csv) |
| [follow_up.py](follow_up.py) | Checks added after the main results: [results/follow_up.json](results/follow_up.json) |
| [rate_page.py](rate_page.py) | Builds a blind rating page for 120 videos. Nobody has filled it in yet |
| [make_figures.py](make_figures.py), [reproduce.sh](reproduce.sh) | Redraw the figures from the saved scores |

The clips come from two earlier notes, [vlm-impossible-physics](../vlm-impossible-physics/) and [physics-judge](../physics-judge/). No video is stored here.

`results/scores.csv`: `human_rating` is the mean of three annotators (1 to 5), `violation` is 1 when it is below 4, and in every judge's column a higher score means "more likely to break physics".

To run everything again (about $5 on L40S GPUs; the matched pairs must be on the volume of vlm-impossible-physics):

```
modal run modal_app.py::fetch
modal deploy modal_app.py      # then spawn jepa(part=0, parts=2), jepa(part=1, parts=2) and vlm(), and download the .pkl files to data/
modal run modal_app.py::past --out data/past.pkl
python analyse.py data && python follow_up.py data
```
