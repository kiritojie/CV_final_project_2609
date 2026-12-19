# Can an opposite pair help us recognize a desk?

The student chose **0°, 60°, 180°** from the suggested layouts. The prediction
is that seeing both sides might make the desk easier to recognize. Zero
degrees is the first camera in our renderer. We have no guarantee that this
camera faces the front of each desk.

This plan was written on 2026-12-19 after training `live_20261219_181754`
and before calculating the following desk comparisons. The assistant ran
training and prepared the analysis. The student chose the angles and the
reason for trying them.

- Keep all 19 desk objects in the validation split. Use the saved max-pooling
  heads trained on three views, with seeds 17, 42 and 73. No further fitting.
- Compare the chosen angles against adjacent views (0°, 30°, 60°) and
  evenly spaced views (0°, 120°, 240°).
- First compare the three **fixed** layouts as written. Count correct desk
  predictions for each seed and report mean desk recall across seeds.
- Then rotate each entire layout by 0°, 30°, ..., 330°. Give all 12 starts
  equal weight. The evenly spaced layout has four unique triples, each
  repeated three times. Each prediction uses only three views.
- For each comparison, count desks on which the chosen layout gets more,
  the same, or fewer predictions right, pairing seeds and starts on the same
  object. The unit of comparison is one desk, even when it is seen repeatedly.
- This is exploratory. Checkpoints already used the validation set for
  selection, and earlier overall results are known. We will not choose a new
  checkpoint, evaluate this hypothesis on the test set or infer a population
  effect from 19 desks.
