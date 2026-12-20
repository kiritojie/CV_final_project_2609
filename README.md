# ViewFusion · Where should three cameras look?

With three views of an object, should a classifier see three nearby angles or three evenly spaced angles? On **908 ModelNet10 test objects**, moving the cameras from 30° to 120° apart improved accuracy from **89.59% to 90.98%**. Both layouts used the same trained weights and gave each starting direction equal coverage.

[Study plan and changes](PROTOCOL.md) · [中文代码导读与练习](LEARN.md) · [Training log](runs/run_20261220_100312/history.csv) · [Run index](configs/run_20261220_100312.csv) · [Hand-in checklist](SUBMISSION.md)

> **The default replay uses [run_20261220_100312](runs/run_20261220_100312/config.json) and [its matched validation run](runs/run_20261220_100312_balanced/config.json).** All 24 main heads and the log match v2 byte for byte. This repeats the corrected experiment using the same seeds and split. In v1, `table_0194` and `table_0397` were in different splits. Rotating the sequence by 180° made all twelve images identical. The revised split screens rotations, reflections and near matches before training. The v1 files remain for audit. The new camera experiments reuse the same test objects and are exploratory.

![The comparison on the original and shifted grids with paired intervals](runs/v2/figures/rotation.png)

### What if two cameras face opposite sides?

The [desk experiment](experiments/desk_angles/README.md) keeps two views at 0° and 60° and moves a third from 30° to 180°. On the 19 validation desks, this cost one correct desk at the fixed start. After averaging over twelve starts, recall rose from 85.53% to 87.72%. Even spacing reached 88.16%. These are exploratory validation results. The [repeat training run](runs/live_20261219_181754/history.csv) reproduced all 24 v2 heads with the same seeds.

### Is exactly 180° special?

[Remove the third image](experiments/desk_swap/README.md) and keep the same three-view weights. Of 39 decisions recovered when moving the camera, 27 were also wrong on the remaining pair. In the other 12 the pair was already right. The switch lost 24 correct decisions. Only four desks improved overall, ten tied and five got worse. Across 19 desks the paired 95% interval for the gain runs from −2.34 to +7.17 points.

![Change in each desk's correct count and the retained-pair check](experiments/desk_swap/run_20261220_100312/swap.png)

The [angle check](experiments/desk_swap/ANGLES.md) compared 180° with its two neighbors on the 30° grid. With the first two cameras 60° apart, offsets of 150°, 180° and 210° yielded 602, 600 and 618 correct decisions out of 684. The estimated advantage of 180° over the two neighbors' mean was −1.46 points (−4.46 to +1.02). The same validation desks recur throughout this analysis.

### Does it matter which views the classifier sees together?

The [matched training study](experiments/balanced36/README.md) gives each training image exactly nine appearances. Only the way views are grouped and scheduled changes. With adjacent training, uniform views led adjacent views by 0.39 percentage points on the 352 validation objects. With uniform training, the difference grew to 1.25 points. Most of this change came from a drop on adjacent views. The study uses nine new heads and the same validation objects. Its scores are exploratory.

## What changed when the cameras moved?

One grayscale image is the baseline. For three images, a frozen ResNet-18 produces three 512-dimensional vectors. Max pooling keeps the largest value in each position. A linear layer predicts one of ten categories. For the main comparison, only the angles change. No vote across camera starts is used to make a prediction.

| Original 30° grid | Accuracy (%) | Macro-F1 (%) |
| --- | ---: | ---: |
| One view | 85.32 | 84.85 |
| Three adjacent views, max | 89.59 | 89.35 |
| Three random views, max, exact mean over 220 triples | 90.37 | 90.14 |
| Three evenly spaced views, max | **90.98** | **90.77** |
| Three evenly spaced views, mean | 91.07 | 90.89 |
| Three evenly spaced views, attention | 91.55 | 91.42 |
| Twelve views, max | 91.45 | 91.18 |

- **Primary estimate.** For each object, average correctness over camera starts and seeds 17, 42 and 73. Subtract adjacent from evenly spaced. The mean difference is **+1.39 percentage points**. The paired 95% bootstrap interval is **+0.86 to +1.93**, resampling 882 silhouette groups together with all their members. The difference was positive on 166 objects, negative on 69 and zero on 673. The interval holds the trained models fixed.
- **What changes after a 15° turn?** Uniform led at 20 of 24 starts. Its predictions were right both before and after the turn in 88.02% of pairs, compared with 86.13% for adjacent. The difference from the raw counts was +1.88 points (95% interval +1.27 to +2.51). This [exploratory check](experiments/turn15/README.md) reuses the same test objects.
- **Does a single layout transfer?** The validation choice (60°, 90°, 240°) scored 91.04% on test at that orientation and 90.10% averaged over rotations. Wider spacing helped desks most, while tables and night stands had a small decrease in recall.
- **Sensitivity to repeated shapes.** Giving each silhouette group equal weight produced +1.41 points. Removing the 94 test objects in groups that also contained excluded training IDs left 814 test objects and a gain of +1.43 points (95% interval +0.87 to +2.00). The main estimate retains all 908.
- **New views of the same objects.** Re-rendering each camera 15° farther around the object gave 88.71% adjacent and 91.02% evenly spaced. The gain increased by 0.92 points. This result mainly reflects lower accuracy for adjacent views. It gives no evidence about new categories or real photographs.
- **Why did four views dip?** Holding the four-view heads fixed, rotating a camera square from 0° to 45° changed accuracy from 82.34% to 92.51%. These are two orientations from an exploratory check. The experiment cannot establish that adding one camera hurts.

![All 220 camera triples and class changes](runs/v2/figures/angles.png)

### Does pooling follow a majority vote?

The three views of `night_stand_0220` at 0°, 120° and 240° give **bed, night stand, night stand** when classified one at a time by `max1_s17`. The max-pooled head predicts **dresser**. It chooses the largest value in each of 512 feature positions before producing class scores.

[inspect_views.py](inspect_views.py) checks this example and the full original-grid predictions. At least one single view was correct in 94.92% of adjacent triples and 95.77% of evenly spaced triples. Among 10,896 evenly spaced decisions (908 objects × 4 starts × 3 seeds), the pooled head missed 221 cases with a correct single-view majority. It got 60 right when all three single predictions were wrong. The single-view head was trained separately, so this is a descriptive check. It uses ground truth and cannot serve as a rule for choosing cameras.

## Run it on Windows

Use PowerShell in the project folder. The reference machine used Python 3.12.4 on Windows x64. If the virtual environment already exists, set `$py` and go straight to the checks.

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
```

For **CPU** replay, install these versions.

```powershell
& $py -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchvision==0.29.1
& $py -m pip install numpy==2.5.5 opencv-python==5.1.0.95 numba==0.68.1 matplotlib==3.11.2 scikit-learn==1.10.0
```

For the **CUDA** environment used for training on an RTX 4060 Laptop GPU, use `& $py -m pip install -r requirements-windows.txt` in a clean environment with a CUDA 13.0 compatible driver. Use `check_env.py` only for a GPU check.

### Check the results without downloading data

After installing the packages, `& $py run_study.py` checks the recorded 35-epoch and 36-epoch studies. It recomputes the camera comparisons, verifies all 48 starting-angle rows, checks the desk tables and writes eight plots to `output/curve_check/`. It also replays local feature packs and PNG sheets when available. The public checkout omits the packs, images and pretrained encoder. The commands below use `run_20261220_100312` by default. The `cache/v2` path is the data version.

```powershell
& $py -m pip check
& $py test_viewfusion.py
& $py read_log.py --start 31 --end 34
& $py tools/check_runs.py --source
& $py tools/check_results.py
& $py inspect_views.py
& $py tools/check_swap.py
& $py desk_sweep.py
& $py turn_check.py
& $py study_page.py
& $py plot.py --loss-only --output output/curve_check
& $py plot.py --output output/figures
```

[read_log.py](read_log.py) uses only Python’s standard library. It shows the requested epochs and the first validation maximum over the entire run. `--source` compares six training files with the hashes recorded during training. Omit this flag to inspect an earlier run after editing the code. The run check matches 24 checkpoints with 840 rows of [unmodified loss and validation data](runs/run_20261220_100312/history.csv). The result check recomputes the camera comparisons and intervals from saved class predictions. It also checks split membership when `cache/v2/split.csv` is present. The first plot command recreates `output/curve_check/loss.png` for `max1_s17` and `max3_s17`. Add `--seed 42` to inspect a different run.

Open `ViewFusion_local.html` after running [study_page.py](study_page.py). The page opens in English. Select **中文** to switch to Chinese and **English** to switch back. The selected object, camera layout, epoch and any local CSV stay in place. The page reads imported logs in memory only. It links to local viewers and documents when present. Rebuild the page after adding viewers.

### Predict a named example

A public checkout has the exact [test IDs and labels](samples/ids.csv). To obtain input images locally, run the download and replay commands below. The resumable downloader verifies the [official ModelNet10 archive](https://3dvision.princeton.edu/projects/2014/3DShapeNets/ModelNet10.zip) (473 MB) at `data/ModelNet10.zip` and the [encoder weights](https://download.pytorch.org/models/resnet18-f37072fd.pth) (47 MB) at `data/torch/hub/checkpoints/resnet18-f37072fd.pth`. Keep the archive zipped.

```powershell
& $py tools/download_data.py
& $py sample.py
& $py main.py
& $py main.py --id desk_0205 --angles 0 30 60
& $py main.py --image samples/images/desk_0205.png --angles 15 135 255
& $py sample.py --from-images
& $py sample.py --from-cad
& $py demo.py
& $py turn_demo.py
& $py study_page.py
```

On a fresh checkout `sample.py` renders the ten named objects and caches their features. It verifies 100 labels and scores against [sample_predictions.csv](runs/run_20261220_100312/sample_predictions.csv), allowing 0.0001 absolute score error. `--from-images` uses the PNG sheets and `--from-cad` renders them again. Each sheet has four rows of six grayscale images, starting at 0° and stepping by 15°. A single 224 × 224 input to `main.py --image` uses `max1_s17`.

The [image index](samples/image_hashes.csv) records the pixel order of each sheet. Both cached replay and PNG replay check those pixels. For offline PNG inference after downloading the weights, run `& $py offline_encoder.py`. This saves the original feature layers in `samples/resnet18_features.pt` and verifies each of the 120 tensors against the ImageNet checkpoint. `sample.py --from-images` also compares all 240 feature vectors with the cached values when available.

For `desk_0205` the true class is desk. With `max3_s17.pt`, (0°, 120°, 240°) gives **desk 77.3%**. Switching to (0°, 30°, 60°) gives **night_stand 68.5%**. Turning the evenly spaced cameras by 15° gives **night_stand 58.3%**. These are top softmax scores.

Open `demo_data/Turns_run_20261220_100312.html` to check the 15° turns. The viewer matches 1,440 predictions from the local pack against the saved labels. The 3D explorer is `demo_data/ViewFusion_run_20261220_100312.html`. Choose a sample, change a camera or turn all three by 15°. The page contains precomputed predictions for 220 triples on each of two angle grids per object. Dragging the mesh changes the preview only. The original ten examples were selected after v1 and retained in v2. The metrics above use all 908 objects.

### Train a new run

After data preparation, `& $py run_study.py --full` runs both studies in one command. It needs the full data, original encoder, rendered views and feature caches. Starting on a new machine, run the following three commands first.

```powershell
& $py tools/download_data.py
& $py prepare.py --workers 8 --fresh
& $py features.py
```

The full command creates two new time-stamped directories. The main run trains the 24 original heads, evaluates the original camera protocol on test, checks the PNG examples and draws five plots. The directory ending in `_balanced` contains the nine matched heads, validation results and two plots. Only the main run is evaluated on the test set. The command also prints the paths of the new log, test summary, matched scores and local desk viewer.

To run the main experiment one script at a time after preparation, use a new name such as `repeat`.

```powershell
& $py train.py --name repeat
& $py evaluate.py --name repeat
& $py followup.py --name repeat
& $py rotation.py --name repeat
& $py sample.py --name repeat --make-pack --save
& $py sample.py --name repeat
& $py turn_check.py --name repeat --csv experiments/turn15/repeat/headings.csv
& $py turn_demo.py --name repeat
& $py tools/check_runs.py --name repeat --source --output configs/repeat.csv
& $py tools/check_results.py --name repeat
& $py inspect_views.py --name repeat
& $py plot.py --name repeat
& $py demo.py --name repeat
```

- [prepare.py](prepare.py) renders all 4,899 objects. [split_groups.py](split_groups.py) links pairs with combined foreground IoU ≥ 0.99 after alignment. All 460 training IDs in repeated groups are excluded, including 149 linked to test groups. This leaves 3,179 training and 352 validation objects. This conservative rule may exclude different shapes with similar silhouettes and may still miss other duplicates. Inspect `cache/v2/split.csv`, `pairs.csv` and `audit.json`.
- [train.py](train.py) trains the heads for 35 epochs. For three views it checks all 220 triples on validation. It keeps the earliest checkpoint with the highest validation accuracy. See [experiment settings](experiment.json) and [run configuration with source hashes](runs/v2/config.json).
- After feature extraction, `& $py learn_step.py` traces one update on CPU. `& $py train.py --quick --name practice` trains two short runs. `& $py practice.py --angles 0 60 120` compares three layouts on validation using the reference model. The complete evaluation commands require all eight model settings.
- To change the renderer, use a fresh working copy with a new cache. Regenerate both feature grids and the sample pack before comparing the new run. Numerical results can vary across platforms.

### Repeat training and inspect the first batch

With the full features already in place, `& $py run_study.py --train` trains all 24 heads in a new time-stamped folder, saves the index and loss plot, and compares the three layouts on validation desks. It stops after validation. Use the individual evaluation commands above with that new folder name for the original test protocol.

```powershell
& $py learn_step.py --make-pack
& $py learn_step.py --from-pack
$run = "run_20261220_100312"
& $py desk_angles.py --name $run --make-pack
& $py desk_swap.py
& $py desk_sweep.py --from-pack
& $py desk_demo.py --name $run --balanced "${run}_balanced" --swap
```

The first two commands trace the first update of a freshly initialized `max3_s17` on CPU. The 128 training objects and their chosen images match the sampler in `train.py`. The resulting model stays in memory. The desk viewer uses local rendered images. Open the printed HTML path to compare pictures, seeds and starts. Choose **Remove / swap** to change the third offset while retaining the first two images. Choose 中文 for Chinese labels.

Use `& $py run_study.py --balanced` to train the nine matched heads in their own directory. The viewer lets you switch training policies and find examples where the opposite and uniform layouts disagree on correctness.

## Reproduction notes

A clean rebuild from the CAD archive and official ResNet weights reproduced all 4,899 object records, image digests, groups, features and both training schedules. A separate replay from the verified feature caches matched all 46 files of the original v2 result folder, including results for the independently rendered 15° grid, both sets of predictions and the plots.

The Windows path check exposed two issues. OpenCV could fail to open an existing training PNG inside a Chinese-named directory. The loader now reads bytes with Python before decoding. PyTorch also used different internal archive names when saving tensors to certain paths. Writing through an open file keeps the archive layout consistent.

After these changes, a full fit from the verified image stacks reproduced all 24 checkpoint tensor payloads, all four feature packs and the original measurements. The 21 files containing logs, predictions, summaries and figures were byte-identical to the earlier FP32 v2 run. The recorded source hashes and file-container hashes changed. Use the [current index](configs/v2.csv) for this checkout. Both the image loader and the saved file layout have regression tests.

An intermittent ZIP decompression error occurred during a multithreaded render. Four sequential passes over the complete archive returned identical mesh contents. The current loader reads each mesh on the main thread and sends a bounded queue of meshes to the renderer. If decompression fails, it checks the archive SHA-256 and reopens the file for one retry. A persistent failure stops the run before any incomplete split can be used.

## Export a review copy

The [export instructions](SUBMISSION.md#export-one-full-run-automatically) show how to collect one named run together with your own PDF and README. This step is local. It keeps other training folders and raw data out of the ZIP.

## Evidence and credits

[Per-run scores](runs/v2/scores.csv) · [All triples](runs/v2/angles.csv) · [Paired changes](runs/v2/per_object.csv) · [Rotation study](runs/v2/rotation.json) · [Four-view comparisons](runs/v2/followup.csv) · [Training curves](runs/v2/figures/loss.png) · [Confusion matrix](runs/v2/figures/confusion.png)

[Princeton ModelNet](https://modelnet.cs.princeton.edu/download.html) supplies CAD data for academic research. The public repository omits the original CAD objects, rendered inputs and generated mesh viewer. [Su et al.](https://openaccess.thecvf.com/content_iccv_2015/papers/Su_Multi-View_Convolutional_Neural_ICCV_2015_paper.pdf) and CS460 Lecture 13 motivated pooling across views. The frozen encoder uses [torchvision ResNet-18 ImageNet-1K V1](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).

OpenAI Codex helped plan the study, generated the reference implementation, ran the experiments and prepared the checks, figures and documentation. This repository records AI-assisted development. Personal training, interpretation and any student modifications belong in the final course record.
