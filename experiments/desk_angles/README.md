# Does seeing the opposite side help with desks?

The [plan](PLAN.md) records the prediction before the desk comparison. Two
cameras stay at 0° and 60°. Moving the third from 30° to 180° adds an
opposite view. The expected benefit was seeing the front and back together.
The first camera is on the negative y side of the mesh. A model's semantic
front can differ from this direction.

## Fixed or turned together?

| Three azimuths | Correct at 0° by seed (17, 42, 73), out of 19 | Fixed recall | Correct over 12 starts by seed, out of 228 | Mean recall |
| --- | --- | ---: | --- | ---: |
| Adjacent, 0° 30° 60° | 15, 15, 15 | 78.95% | 191, 196, 198 | 85.53% |
| Opposite pair, 0° 60° 180° | 14, 14, 14 | 73.68% | 196, 202, 202 | 87.72% |
| Uniform, 0° 120° 240° | 15, 16, 16 | 82.46% | 195, 204, 204 | 88.16% |

The fixed comparison with adjacent cameras turned on one object.
All three heads changed from **desk** to **table** on `desk_0195`.
Rotating the opposite layout by 30° to (30°, 90°, 210°) brought all three
back to **desk**. The other 18 desks had the same number of correct
predictions for the two fixed layouts.

Over all starts, the opposite layout recovered 39 adjacent errors and lost 24
correct decisions. The remaining 561 were correct under both layouts and 60
were wrong under both. The net increase of 15 in 684 matched decisions
amounts to **2.19 percentage points**. These decisions reuse 19 desks. A
large gain on a few objects can outweigh several smaller losses. For example,
`desk_0109` improved from 18 to 29 correct decisions out of 36, while
`desk_0195` fell from 33 to 26.

| Opposite pair compared with | More hits¹ | Tied | Fewer |
| --- | ---: | ---: | ---: |
| Adjacent, fixed | 0 | 18 | 1 |
| Uniform, fixed | 0 | 17 | 2 |
| Adjacent, all starts | 4 | 10 | 5 |
| Uniform, all starts | 3 | 11 | 5 |

¹ Each column counts objects. Each desk contributes one comparison of its
correct totals across seeds and the specified starts. The 12 equally weighted
starts include zero. Uniform uses four distinct triples three times each.
Each prediction uses only three images.

The proposed layout missed uniform spacing by three correct decisions across
all starts. These desks were used for checkpoint selection, prior overall
results were known, and the sample is small. This analysis cannot establish
a preferred layout for new desks or show that the classifier recognized a
front or back. No test subset was evaluated for this question.

## Replay

The fresh run `live_20261219_181754` started from the training code in
[f142166](https://github.com/kiritojie/CV_final_project_2609/commit/f14216674e837ca7f6d74327379ec6735ea23c6f).
It trained new heads from the existing frozen features. The settings, epoch
log and all 24 checkpoints matched v2 byte for byte. This repeats the same
seeds and split. The original [test results](../../runs/v2/summary.json)
remain under v2.

[Predictions](../../runs/live_20261219_181754/desk_predictions.csv) ·
[Totals per desk](../../runs/live_20261219_181754/desk_totals.csv) ·
[Training history](../../runs/live_20261219_181754/history.csv) ·
[Run index](../../configs/live_20261219_181754.csv) ·
[Loss curve](../../runs/live_20261219_181754/figures/loss.png)

From the repository root in PowerShell, the first check after defining the
run uses only the Python standard library. It checks the saved table. If
the local split is present it verifies the IDs and the split hash too.

```powershell
$run = "live_20261219_181754"
python tools/check_desks.py --name $run
python tools/check_runs.py --name $run --source
python read_log.py --name $run --run max3_s17 --start 31 --end 34
python plot.py --name $run --loss-only --output output/desk_curve
```

To reproduce the predictions from features, follow the [setup steps](../../README.md)
through `features.py`. The first command selects validation desks, checks
the saved predictions and creates a compact local pack. The last command
also works offline in the review folder with its bundled pack and split.

```powershell
python desk_angles.py --name $run --make-pack
python desk_angles.py --name $run --from-pack
```

For an interactive replay, run `python desk_demo.py --name $run` after
rendering the views. Open `demo_data/Desks_live_20261219_181754.html`.
Use the initial desk, then turn the cameras by 30°. Select `desk_0109`
with seed 17 at 30° to see the opposite outcome. The page displays
the selected seed alongside the total number of correct predictions
across seeds. Changing the displayed desk leaves the full-set scores intact.

For a fresh full training run, use a new name for `train.py`, then use
`python desk_angles.py --name NEW_NAME --save --make-pack`. The script
checks any existing result tables before writing and refuses to replace a
changed reference.
