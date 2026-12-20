# What changes after a 15° turn?

The two layouts share the first view. Adjacent uses offsets of 0°, 30° and 60°. Uniform uses 0°, 120° and 240°. Each prediction uses one triple and one saved max-pooling head. Turn all three cameras by 15° for a second prediction.

This is an exploratory check on the same 908 test objects as the main comparison. It reuses existing test predictions. No model, checkpoint or starting angle was chosen from these results.

## How often are both predictions correct?

| Outcome | Adjacent | Uniform |
| --- | ---: | ---: |
| Correct both times | 56,311 (86.13%) | 57,543 (88.02%) |
| Correct then wrong | 1,969 | 1,947 |
| Wrong then correct | 1,969 | 1,947 |
| Wrong both times | 5,127 (7.84%) | 3,939 (6.03%) |
| Total pairs | 65,376 | 65,376 |

Uniform gained (57,543 − 56,311) / 65,376 = **1.88 percentage points** before rounding the individual percentages. Its paired 95% interval was **+1.27 to +2.51 points**. The denominator includes every pair. A pair can be wrong twice even if the label changes. The label changed in 4,518 adjacent and 4,236 uniform pairs.

## What does a start mean?

Interleave the original and shifted grids from [the recorded run](../../runs/run_20261220_100312/rotation.csv). Each of the 24 starts pairs with its successor, including 345° with 0°. Stepping around a closed circle makes the counts of correct-to-wrong and wrong-to-correct transitions equal. Uniform has eight distinct triples because rotating by 120° just permutes the views.

The single prediction at each start averages three seeds and 908 objects. Uniform was more accurate at 20 of 24 starts. Adjacent led at 210°, 225°, 240° and 270°. These starts overlap. The main result in the report stays on the original grid.

For the interval, compute the difference in the fraction correct both times per object, averaged over all 24 starts and seeds 17, 42 and 73. Resample 882 silhouette groups with replacement 5,000 times using seed 460. Members of a group stay together. Each object gets equal weight. Use the 2.5th and 97.5th percentiles with the trained heads fixed.

## Repeat the calculation

From the project root, Python and NumPy are enough for the [counting script](../../turn_check.py).

```powershell
python turn_check.py
python turn_check.py --csv turns_replay.csv
```

The first command compares all [48 rows](./run_20261220_100312/headings.csv) and cross-checks the single predictions against the original rotation scores. The second writes a new file. To use a different complete run, add `--name RUN_FOLDER`.

With the local sample pack available, run `python turn_demo.py` to check 1,440 labels from the ten objects and build the [offline viewer](../../turn_demo.py). The viewer opens in English. Select 中文 for Chinese. Compare `desk_0205` and `night_stand_0220` at 0° with seed 17. Uniform loses the desk and recovers the night stand. The examples illustrate individual changes. The percentages above use the full test split.
