# Is an opposite view the part that helps?

[Paired comparison plan](PLAN.md) · [Angle check plan](ANGLES.md) · [Predictions](run_20261220_100312/decisions.csv) · [All offsets](run_20261220_100312/sweep.csv)

This follow-up uses the 19 ModelNet10 validation desks. The first
camera starts at each multiple of 30° and the second is 60° farther
around the object. A third camera moves from a relative offset of
30° to 180°. The starting direction need not face the front of a desk.

## What happens without the third image?

The weights stay fixed. The original three-view max head can pool
two images by taking a maximum over two vectors. This input check
uses the same weights as the two triples. The separately trained
two-view classifier plays no role here.

| Adjacent → opposite | Pair correct | Pair wrong | Total |
| --- | ---: | ---: | ---: |
| Wrong → right | 12 | 27 | 39 |
| Right → wrong | 10 | 14 | 24 |
| Both right | 553 | 8 | 561 |
| Both wrong | 0 | 60 | 60 |
| All decisions | 575 | 109 | 684 |

The rows pair the same desk, seed and start. Among the 60 cases where
both triples were wrong, 11 switched between two wrong labels.
The number of sofa errors fell from 29 to 14 while table errors rose
from 34 to 40. The labels alone cannot establish the visual cue.

![Desk changes and the outcomes of the retained pair](run_20261220_100312/swap.png)

Four desks gained, ten tied and five lost correct decisions. The net
gain was 15. Two desks, `desk_0109` and `desk_0143`, gained 11 and 9 by
themselves. Resampling whole desks gave a mean change of +2.19
percentage points and a 95% interval of −2.34 to +7.17. Leaving out
one desk at a time gave means from +0.62 to +3.40. These checks answer
different questions. Leaving out one desk never removes both large
gains together.

### Same 30° start, opposite outcomes

The retained images are 30° and 90°. The old third image is 60°.
The new image is 210°. These are **absolute** directions. The third
offset relative to the start changes from 30° to 180°.

| Desk | Seed | With 60° | Pair alone | With 210° |
| --- | ---: | --- | --- | --- |
| desk_0143 | 17 | sofa | sofa | desk |
| desk_0143 | 42 | sofa | sofa | desk |
| desk_0143 | 73 | sofa | sofa | desk |
| desk_0116 | 17 | desk | table | table |
| desk_0116 | 42 | desk | desk | table |
| desk_0116 | 73 | desk | desk | table |

These examples were selected for their different outcomes before
calculating the pair-only predictions. Each `p_desk` column gives
the softmax score for desk, even when a different class wins.

## Does the offset need to be 180°?

Every unused offset is shown. Scores use 12 starts and three seeds.
The 352-object column averages the existing validation scores in
[angles.csv](../../runs/run_20261220_100312/angles.csv). It includes the desks.

| Third offset | Desks correct / 684 | Desk recall | All 352 objects |
| ---: | ---: | ---: | ---: |
| 30° | 585 | 85.53% | 95.43% |
| 90° | 588 | 85.96% | 95.78% |
| 120° | 590 | 86.26% | 96.16% |
| 150° | 602 | 88.01% | 96.25% |
| 180° | 600 | 87.72% | 96.09% |
| 210° | 618 | 90.35% | 96.43% |
| 240° | 598 | 87.43% | 96.09% |
| 270° | 602 | 88.01% | 96.27% |
| 300° | 590 | 86.26% | 96.16% |
| 330° | 593 | 86.70% | 95.71% |

Against the mean of 150° and 210°, the 180° difference was −1.46
points (95% desk interval −4.46 to +1.02). These results leave the
benefit of exact opposition unresolved. Offsets of 120° and 300°
produce the same sets after rotating through all starts. Their
matching totals are a useful check on angle indexing.

The validation set was used for checkpoint selection. The 684 decisions
reuse the same 19 objects. This descriptive follow-up does not select a
new configuration for testing.

## Replay

From the repository root, the saved records support the following checks.

```powershell
python tools/check_swap.py
python desk_sweep.py
python plot_swap.py --output output/curve_check
```

With the local validation feature pack, run `python desk_swap.py` and
`python desk_sweep.py --from-pack` to repeat inference. With a full
feature cache, use `--from-cache` on both scripts. The scripts verify
existing records and refuse to replace them with different data.
A fresh `python run_study.py --full` saves both files under the newly
trained run.
