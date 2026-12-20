# Does the third camera need to be exactly opposite?

The retained-pair check gave 585 correct adjacent decisions and 600
opposite decisions on the validation desks. It changed the distance
from the other cameras and the side of the object at the same time.
This exploratory check keeps the first two cameras 60° apart.

Use the existing three max3 heads from `run_20261220_100312`. Sweep the
third offset through every remaining position on the 30° grid. At each
offset, rotate the whole set through all twelve starts. Keep all ten
offsets in the results, including the two already compared.

The question of interest is whether 180° beats the average of 150°
and 210°. Compare these settings within each of the same 19 desks,
averaging over twelve starts and three seeds. Report the counts per
offset and a paired interval from 5,000 resamples of whole desks using
seed 460. For context, average the existing validation column of
`angles.csv` across starts for all 352 objects, which include the desks.
Averaging over starts can reuse triples in a different order.

This is an additional question on familiar validation data. The
all-object validation scores already exist. No new training, held-out
scoring or choice of a best model follows from this comparison. A small
difference would leave the role of exact opposition unresolved.
