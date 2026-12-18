# ViewFusion

> **Correction to v1.** An input audit found that test object `table_0397` and training object `table_0194` have identical images after a 180° rotation of the camera sequence. The original fixed-order check missed this pair. The results below are historical. The [revised protocol](PROTOCOL.md) specifies a stricter grouping rule and a rotation experiment before retraining.

**Where should three cameras look?** On 908 held-out ModelNet10 objects, spacing three cameras by 120° reached **90.27%** accuracy. Three neighboring views at 30° intervals reached **89.02%** with exactly the same classifiers. The paired difference was **+1.25 percentage points** (95% object-bootstrap interval +0.74 to +1.78).

This is a CS460 development prototype. The [study plan](PROTOCOL.md) records the protocol, background and data audit. See [the learning guide in Chinese](LEARN.md) for the code walkthrough and [the submission checklist](SUBMISSION.md) for preparing a separate instructor copy.

![All 220 triples, with a per-class breakdown of uniform minus adjacent recall](runs/v1/figures/angles.png)

Each point is a three-camera layout, averaged over three runs. The ring identifies the validation choice. For the primary comparison, average over all starts within each layout and over seeds within each object. Both policies use every angle equally. The 10 examples in the explorer are illustrative cases selected after evaluation. All reported accuracy and macro-F1 values here use the full test split.

## Results

| Policy | Accuracy (%) | Macro-F1 (%) |
| --- | ---: | ---: |
| One view, averaged over starting angles | 84.46 | 83.88 |
| Three adjacent, max | 89.02 | 88.76 |
| Three sampled uniformly without replacement, max | 89.80 | 89.55 |
| Three evenly spaced, max | 90.27 | 90.04 |
| Three evenly spaced, mean | 90.74 | 90.54 |
| Three evenly spaced, attention | 90.77 | 90.58 |
| Fixed triple chosen on validation, max | 91.48 | 91.18 |
| Twelve, max | 90.86 | 90.54 |

The fixed triple (60°, 240°, 270°) uses the common orientation of ModelNet10 and may not transfer to objects facing arbitrary directions. Attention and mean pooling were close. When one view was blurred, the attention model assigned it 11.83% weight on average, down from 33.33%, and accuracy fell to 88.70%.

![Accuracy by view count and a follow-up that changes only the rotation of the square](runs/v1/figures/counts.png)

**Exploratory follow-up.** Four evenly spaced views averaged 88.17%. Rotating a fixed four-view model's camera square by 30° changed accuracy from 81.64% to 91.70%. Replacing the square with offsets (0°, 60°, 120°, 240°), averaged over rotations, reached 90.43%. This comparison was added after seeing the four-view dip. It cannot isolate why the layout matters.

## Windows setup

Use 64-bit Python 3.12 from this directory. Create an environment, then choose one of the two installations below.

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
```

**CPU setup for checking predictions and figures.** This also works without an NVIDIA GPU.

```powershell
& $py -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchvision==0.29.1
& $py -m pip install numpy==2.5.5 opencv-python==5.1.0.95 numba==0.68.1 matplotlib==3.11.2 scikit-learn==1.10.0
& $py -m pip check
& $py test_viewfusion.py
```

**CUDA setup for the original training environment.** The v1 runs used an RTX 4060 Laptop GPU with a CUDA 13.0 compatible driver. The optional `check_env.py` requires CUDA. See the [PyTorch version table](https://pytorch.org/get-started/previous-versions/) for alternative builds.

```powershell
& $py -m pip install -r requirements-windows.txt
& $py -m pip check
& $py test_viewfusion.py
```

## Verify the saved runs

A fresh GitHub checkout includes the trainable heads and logs. Original CAD objects and their images stay out of Git. On the first run without `samples/features.pt`, the sample code retrieves the [official ModelNet10 ZIP](https://3dvision.princeton.edu/projects/2014/3DShapeNets/ModelNet10.zip) (473 MB) and [ResNet-18 weights](https://download.pytorch.org/models/resnet18-f37072fd.pth) (47 MB). The local instructor package includes the held-out feature inputs for offline checking. Use the same PowerShell session as above.

If a download is interrupted, run `& $py tools/download_data.py` to fetch both files in resumable blocks and verify their SHA-256 digests. They belong at `data/ModelNet10.zip` and `data/torch/hub/checkpoints/resnet18-f37072fd.pth`.

```powershell
& $py main.py
& $py main.py --id desk_0205 --angles 0 30 60
& $py sample.py
& $py tools/check_runs.py
& $py plot.py --loss-only --output output/curve_check
```

For `desk_0205` the truth is desk. With `max3_s17`, the default 0°, 120°, 240° layout predicts desk. Switching to 0°, 30°, 60° yields night_stand. The replay checks 50 labels against [saved predictions](runs/v1/sample_predictions.csv). The plot command reads the [unaltered CSV](runs/v1/history.csv) and generates `output/curve_check/loss.png`. To start from the mesh again, use `sample.py --from-cad`.

```powershell
& $py demo.py
```

Open `demo_data/ViewFusion.html` in Edge or Chrome. Building the file needs the original CAD archive. Once built, the page is self-contained. Dragging the preview rotates the mesh. Changing the three marked cameras looks up predictions computed by the saved heads for all 220 triples for that object.

## Train and evaluate a new run

The scripts use paths relative to their own directory. Use a fresh run name. For a short training exercise after feature extraction, run `train.py --quick --name practice` instead of the full comparison.

```powershell
& $py prepare.py --workers 8
& $py features.py
& $py train.py --name repeat
& $py evaluate.py --name repeat
& $py followup.py --name repeat
& $py sample.py --name repeat --make-pack --save
& $py sample.py --name repeat
& $py tools/check_runs.py --name repeat --output configs/repeat.csv
& $py plot.py --name repeat
& $py demo.py --name repeat
```

The training script writes into a new folder, never replacing v1. Rebuild the local `cache/` in a new directory if the camera or rendering code changes. The 12 renderings stay together for each object. The split keeps all official test objects and excludes 141 training IDs with exact duplicate view stacks. This leaves 3,465 training and 385 validation objects. Split details appear in `cache/split.csv` after preparation.

## Reproduction checks

The v1 training and evaluation were repeated twice on the original Windows machine, once from saved features and once from fresh official downloads. All 42 files under `runs/v1/` matched byte for byte in both repeats. Rebuilding from the downloads also reproduced all 4,899 rendered image stacks, the split, both feature caches and the local demo. A separate PyTorch CPU installation recovered all 50 example labels from the original meshes and from the packaged features. The extracted review ZIP reproduced the four plots and the run index. Results on other machines can vary.

For a short exercise after feature extraction, open [learn_step.py](learn_step.py) in PyCharm. It runs one CPU update on the first batch of `max3_s17`, prints a weight and its gradient, and leaves the saved checkpoints untouched.

## Evidence and credits

- The [per-run configuration index](configs/v1.csv) ties each run ID to its settings, selected epoch, checkpoint and SHA-256. For example, `max3_s17` means max pooling over three views, seed 17. Its first validation maximum was epoch 34. The [original configuration](runs/v1/config.json) records the shared settings and hashes of the training files.
- [Run settings and source hashes](runs/v1/config.json), [training log](runs/v1/history.csv), [test metrics](runs/v1/scores.csv), [paired estimates](runs/v1/summary.json), [all camera triples](runs/v1/angles.csv) and [four-camera follow-up](runs/v1/followup.csv).
- [Princeton ModelNet](https://modelnet.cs.princeton.edu/download.html) provides the CAD models for academic research. [Su et al.](https://openaccess.thecvf.com/content_iccv_2015/papers/Su_Multi-View_Convolutional_Neural_ICCV_2015_paper.pdf) and CS460 Lecture 13 motivated view pooling. The frozen backbone uses [torchvision ResNet-18 ImageNet-1K V1](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html). The study plan lists the method sources.
- OpenAI Codex assisted with planning, generated the prototype code, ran the v1 training and evaluation commands, and produced the figures, documentation and checks. The v1 runs are an AI-assisted reference for study and independent replication. No personal rerun or student-authored implementation is claimed here.
