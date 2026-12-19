# Three cameras with exactly matched image exposure

## Question

Does the advantage of a wider test-time camera layout depend on which views
a classifier saw **together** during training? This is a follow-up to the
v2 experiment and the first [desk comparison](../desk_angles/README.md).
Their results were visible when this plan was written on 2026-12-19.
No results for the new training schedules had been calculated at that point.

## Design

Keep the cached v2 split, frozen image features, max pooling, classifier,
batch size, optimizer settings and seeds (17, 42, 73). Use 3,179 training
objects. For each seed fit three separate heads.

| Training and validation layouts | Relative azimuths |
| --- | --- |
| Adjacent | 0°, 30°, 60° |
| Opposite pair | 0°, 60°, 180° |
| Uniform | 0°, 120°, 240° |

Use three blocks of 12 epochs. In each block, independently shuffle the
twelve possible camera starts for each training object. Use the same start
schedule, initialization and object order across the three heads within a
seed. At one start use the three distinct relative azimuths for that head.

Over one block every original image of a given object appears exactly
three times in each policy. Over 36 epochs it appears exactly nine times.
The images and their frequencies match. The grouping and the timing of
their co-occurrence change. Uniform spacing has only four distinct triples
per rotation cycle. This difference in triple diversity is part of the policy.

Use the last epoch, 36, for all nine heads. Never choose an epoch or a
policy by its validation score. Save unsmoothed training loss for each
epoch. Keep this study separate from the 35-epoch random-view v2 runs.

## Readout

1. On all 352 validation objects evaluate each head on all three layouts
   at 12 equally weighted starts. Each triple produces a separate label.
   Report all nine means across seeds, objects and starts. Each cell has
   12,672 predictions on the same 352 objects.
2. Within each training row compute uniform minus adjacent accuracy with
   the same weights. Report all three seeds. The expectation is that
   uniform spacing will help even a head trained with neighboring views.
   Compare this difference between uniform-trained and adjacent-trained
   heads to see whether the advantage changes.
3. Show all nine desk recall values for the same 19 validation desks as
   an exploratory subgroup. Check how often the opposite layout is right
   with each of the three training policies. Treat desks as units when
   summarizing differences. Do not count repeated views as new objects.
4. Report unfavorable results too. Use the v2 test metrics unchanged.
   No test predictions will be generated for this new experiment. The
   validation set is familiar and these comparisons are exploratory.
