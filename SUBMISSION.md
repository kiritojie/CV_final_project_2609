# Preparing the instructor copy

This checklist is for assembling and checking the final hand-in. The project guide and course announcements determine what to submit.

## Collect evidence during each run

- Save the split and sample IDs. Respect any official held-out split, keep related examples together and split before applying augmentation.
- Record the source commit, seed, preprocessing, trainable parameters, optimizer settings and checkpoint selection rule. Use the same run ID in the configuration, raw log, predictions and figure captions.
- Keep the original training loss by epoch or optimizer step. Select checkpoints on validation data and report final metrics on the stated evaluation split.
- Save predictions that show where the baseline and variant agree or differ. Include each sample ID, ground truth and the run or checkpoint that produced the prediction.

## Assemble a separate folder

Create a local `submission/` directory when the results are ready. Copy in only the files intended for the instructor. The following names are suggestions. The packaging helper expects a top-level `README.md` and an English report in PDF format.

| Item | What to include |
| --- | --- |
| English report | In your own words, explain the question, personally trained or fine-tuned baseline, meaningful variant, findings and limits. Interpret a specific interval of a real loss curve and explain one training decision. Compare ground truth and predictions visually. Credit data, methods, weights and adapted code. |
| Code and configuration | Include the actual training, evaluation, curve generation and sample prediction commands or notebook cells, with their dependencies and run configurations. |
| Evidence | Include the original machine-generated training log for each reported curve. Provide checkpoints or accessible download links. |
| Small test pack | Typically 5–10 held-out images with labels and saved predictions suffice. If redistribution is restricted, provide the exact IDs and retrieval instructions. The small pack is for verification. Compute report metrics on the declared evaluation split. |
| Instructor README | Give versioned dependencies, data and weight locations, exact reproduction commands, and a named example with its expected prediction. Credit sources and describe AI assistance, personal work and verification. |

## Avoid mixing versions

The v1 and v2 heads share short names such as `max3_s17`. Use the run directory and the corresponding index in `configs/` together. The reference split and sample pack are `cache/v2/split.csv` and `samples/features24.pt`. Preserve all 24 views per sheet in 15° order. The sample CSV contains 100 rows from ten objects. The demonstration is optional and includes mesh data, so keep it local.

For a new run, use the same run name for training, evaluation, the two follow-up scripts, the sample CSV, figures and index. Check that all values in the English report match that run. Preserve the development record and describe precisely which decisions, edits and training steps you completed personally. Keep the AI-assisted reference report separate from your own report.

## Export one full run automatically

After you have written your own report and instructor README, place them in a private folder such as `reports/`. Complete the training, evaluation, follow-up, rotation, sample, index and plot commands for your chosen run. If that run is called `my_run`, the instructor README should call each script with `--name my_run`. The reference replay uses `run_20261220_100312` and its `_balanced` companion. A single-run export can have a different name.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py tools/export_run.py --name my_run --report reports/my_report.pdf --readme reports/my_readme.md
```

The command gathers the recorded training sources, experiment settings, checkpoints, raw logs, plots and the ten samples. It runs the source, checkpoint, split, paired result and sample prediction checks inside a temporary copy. A successful export replaces `dist/ViewFusion_my_run_review.zip`. A failed check leaves the previous archive in place.

The default export contains one run, cached features and your two documents. To enable offline inference on a new PNG, run `& $py offline_encoder.py` and add `--offline-images` to the export command. This includes the frozen ResNet-18 feature layers and checks scores from all ten sheets. To include a separate matched study described in your report, add `--balanced my_36` using your actual matched run name. That option verifies the saved validation predictions, model files and training logs. A recorded desk swap or third-angle sweep is exported and replayed with its matching run. Keep both run names clear in your report and README.

The exporter targets the file layout of this project. It does not verify report prose or numerical claims inside the PDF, and cannot determine authorship. Check your report against your own log and outputs before sharing. If you added a new module, input type or metric, include it in `files_for_run` or use the manual option below.

## Build and test the ZIP manually

From the repository root, run the following command with Python 3.12. It uses only the standard library.

```powershell
py -3.12 tools/package_submission.py
```

While working on the draft, use `py -3.12 tools/package_submission.py --review` to save `dist/ViewFusion_v2_review.zip` separately. After personal training, replace the draft, logs, run settings, sample outputs, figures and contribution statement with your actual evidence before building the hand-in.

The helper prints the file list, generates a fresh `SHA256SUMS.txt` inside the ZIP, checks the archive and enforces a conservative limit of 50,000,000 bytes. The checksum list covers every file other than itself. The helper leaves the input folder untouched. By default a successful build replaces the local `dist/CS460_Final_Project.zip`. Both folders are ignored by Git. If the archive exceeds the limit, move large checkpoints or samples to an accessible download and update the instructor README before rebuilding.

Before submitting, extract the ZIP in a fresh directory. Follow its own README to regenerate the curve from the raw log and reproduce the named prediction. Verify links without relying on the owner's signed-in session. Be ready to explain the weight update, an observed error and how it relates to the question.
