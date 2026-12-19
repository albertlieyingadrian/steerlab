# An AI fact-checker, a crowd, and a coin

Code and totals for the [research note](report/index.html). Three open models judge 190 fact-checked statements that crowd workers had already judged. How much does a perfect referee gain
by picking between them, and how much would it gain with a coin in place of the crowd?

| File | What it is |
|---|---|
| [PREREG.md](PREREG.md) | Question, measures, predictions and amendments |
| [build_items.py](build_items.py) | Joins the published crowd data with the expert verdicts |
| [run_judges.py](run_judges.py) | Runs the three models on a rented GPU |
| [analyze.py](analyze.py) | Everything in [results/summary.json](results/summary.json) |
| [make_figures.py](make_figures.py), [reproduce.sh](reproduce.sh) | Redraw the figures from the totals |

The statements and the workers' judgments are not in this folder. They come from [crowdsourcingTruthfulness](https://github.com/KevinRoitero/crowdsourcingTruthfulness) (studies SIGIR2020 and CIKM2020);
see the rights file in each study before reusing them.

In the results, `hum` is the crowd, `oracle` the perfect referee, `coin` the referee with a coin, `real` the difference. `g15`, `gcv` and `glog` are the gains of the three rules. Each value is followed by its 95% interval.

To run everything again (about $2 of GPU time), clone the data as described in `build_items.py`, then:

```
python build_items.py
modal run run_judges.py
python analyze.py --alt
```
