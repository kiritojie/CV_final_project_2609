# What changes when the same images are grouped differently?

Three equally spaced views helped in the original test comparison. One possible
reason is how the model learned to combine views. The [plan](PLAN.md) was
[recorded before fitting these nine heads](https://github.com/kiritojie/CV_final_project_2609/commit/ad14746b746b83136c0b14ed5ed56118f5876193).
The prior v2 test and desk results were already known. This follow-up uses
**validation only** and leaves the v2 test comparison unchanged.

## A fair image budget

For each training object, shuffle the 12 possible starting angles. At each
start, select three images using the offsets below. A block lasts 12 epochs.
Each camera appears once at each offset, so every image appears three times
per block. Three blocks give each image nine appearances per head.

| Layout | Offsets | Distinct triples across 12 starts |
| --- | --- | ---: |
| Adjacent | 0°, 30°, 60° | 12 |
| Opposite | 0°, 60°, 180° | 12 |
| Uniform | 0°, 120°, 240° | 4 |

[Training code](../../balanced.py) uses the same initialization, object order
and starting angles within each seed. The image encoder is frozen. Only the
5,130 parameters of a linear classifier after max pooling and fixed layer
normalization change. All nine heads use AdamW, batch size 128, learning
rate 0.001, weight decay 0.01 and the final epoch, 36. The 3,179 training
objects match v2. The earlier random-triple models used 35 epochs and
validation-based checkpoint selection. The comparison here stays within
the three 36-epoch training policies.

## Does training layout change the gain?

Read each row across to hold the weights fixed. Each cell gives accuracy
across 352 validation objects, three seeds and twelve starts. There is one
prediction per triple, with no vote between starts.

| Training layout | Adjacent | Opposite | Uniform |
| --- | ---: | ---: | ---: |
| Adjacent | 95.49% | 95.67% | 95.88% |
| Opposite | 95.08% | 95.87% | 96.02% |
| Uniform | 94.92% | 95.64% | 96.16% |

![Validation accuracy and desk recall for the three training layouts](../../runs/balanced36/figures/layouts.png)

The table below subtracts adjacent from uniform **validation** accuracy in
percentage points. Differences were computed before rounding.

| Training layout | Seed 17 | Seed 42 | Seed 73 | Mean | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Adjacent | +0.47 | +0.64 | +0.07 | +0.39 | −0.20 to +1.00 |
| Opposite | +1.18 | +0.78 | +0.88 | +0.95 | +0.24 to +1.69 |
| Uniform | +1.16 | +1.14 | +1.44 | +1.25 | +0.52 to +2.02 |

![Raw epoch losses at seed 17 and paired validation differences for each seed](../../runs/balanced36/figures/gains.png)

All nine differences were positive. For adjacent training the interval
includes zero. Switching training from adjacent to uniform widened this
gap by **0.85 points** (0.17 to 1.58). Uniform validation accuracy rose
by 0.28 points while adjacent accuracy fell by 0.57. The larger gap came
mostly from poorer performance on nearby views.

Each object contributes one mean across starts and seeds. For the change
in the gap, subtract the two gaps on that same object first. The intervals
are the 2.5th and 97.5th percentiles of 5,000 resamples of objects with
replacement, using seed 460. The trained models stay fixed. The 352
objects belong to different silhouette groups. The intervals describe
variation over these objects and do not capture uncertainty from training
new models or choosing comparisons on a familiar validation set.

The matching rule controls total image exposure. It still changes when
images occur together and how many distinct triples occur. The experiment
cannot separate these effects or establish a universal advantage of wide
spacing.

## Why a tie can hide different mistakes

Consider only the opposite-trained row and the 19 validation desks.
Using the opposite layout gave 203, 207 and 199 correct predictions for
seeds 17, 42 and 73. Uniform gave 204, 204 and 201. Both add up to **609
of 684** (89.04%). At the same desk, seed and start, each layout was
uniquely correct 19 times. Across all starts and seeds, opposite got more
right on three desks, tied on twelve and got fewer right on four.

- For `opposite_s17`, at a 60° start, the opposite layout recognized
  `desk_0143`. Uniform predicted bed.
- At a 0° start, the same head called `desk_0109` a bed with the opposite
  layout. Uniform recognized it.

These examples were selected after examining mistakes. The 684 decisions
reuse 19 desks and the camera at 0° need not face the object's front.
The [earlier desk comparison](../desk_angles/README.md) used different
training and selected epochs.

## Reproduce the results

Use the [Windows environment](../../README.md#run-it-on-windows) and work
from the project root. The first two commands need only this checkout.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py check_balanced.py
& $py plot_balanced.py --output output/matched
```

The check rebuilds the schedule, checks all nine saved classifiers and
324 epoch records, then recounts the 114,048 saved validation predictions.
With the complete v2 feature cache, the first command below recomputes all
predictions from the weights. The second trains nine fresh heads in a new
directory and checks them. The final command builds a local viewer from
the original 12-view stacks.

```powershell
& $py check_balanced.py --from-cache
& $py run_study.py --balanced
& $py desk_demo.py --name live_20261219_181754 --balanced balanced36
```

If only the local desk pack and split are available, use
`& $py check_balanced.py --from-pack` to replay all 6,156 desk predictions.
Each mode also compares the saved arrays and tables. The viewer has buttons
for both directions of disagreement across every desk, seed and start.

[Settings](../../runs/balanced36/config.json) · [Raw loss log](../../runs/balanced36/history.csv) · [Checkpoint index](../../runs/balanced36/checkpoints.csv) · [Seed counts](../../runs/balanced36/scores.csv) · [Paired differences](../../runs/balanced36/paired.csv) · [Class predictions](../../runs/balanced36/validation.npz)

In the counts file, `recall` is the correct share for the selected subset.
For all classes pooled it equals overall accuracy. For desks it is desk
recall. The prediction array is indexed by seed, training layout, validation
layout, object and start.
