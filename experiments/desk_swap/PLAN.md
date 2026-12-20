# What did the third camera change?

This is an exploratory follow-up on 19 validation desks. The earlier
adjacent and opposite predictions, the 39 recoveries and 24 losses,
and two opposite examples at a 30° start were already known. The
two-view predictions below have not yet been calculated for this check.

Use the existing three-view max heads from `run_20261220_100312`
(seeds 17, 42 and 73). Freeze the weights. For all 12 starts per desk,
compare the predictions made from the following relative angles.

| Input | Angles |
| --- | --- |
| Retained pair | 0°, 60° |
| Adjacent | 0°, 30°, 60° |
| Opposite | 0°, 60°, 180° |

The model can pool two feature vectors without changing the classifier.
This is an input ablation on the three-view head, distinct from the
separately trained two-view baseline. No labels from the test split
enter this check.

1. Match both triples to their original labels. In all 684 comparisons,
   count how often the retained pair is correct for each outcome of the
   two triples. Keep both-correct and both-wrong cases in the table.
2. At the same 30° start, show the pair and both triples for
   `desk_0143` and `desk_0116`. Report every seed for these examples.
   Describe the prediction changes without attributing them to specific
   pixels or assuming that 0° faces the front.
3. Pair by desk, seed and start. Report differences over 19 objects,
   resampling whole desks with replacement 5,000 times using seed 460.
   Check the range when each desk is left out once. Count how often the
   predicted error class changes, even if neither triple is correct.

This check uses no new training, model selection or test-set predictions.
The known examples illustrate the question and do not estimate how
often a change will generalize.
