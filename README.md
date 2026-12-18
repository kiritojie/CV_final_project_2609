# CS460 Computer Vision Final Project

This repository tracks the code, configurations and reproducibility notes for the course project. The research question is still open. The environment check uses synthetic inputs only. No project model has been trained or evaluated yet.

## Check the Windows environment

The tested setup uses 64-bit Python 3.12, PyTorch 2.14.1 and torchvision 0.29.1 with CUDA 13.0. The check requires a CUDA-capable NVIDIA GPU and compatible driver. See the [PyTorch installation table](https://pytorch.org/get-started/previous-versions/) for the package pairing.

Run these commands from the repository root in PowerShell. For an existing environment, start at the last two commands.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-windows.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe check_env.py
```

The check runs a forward pass and an optimizer step, reloads an in-memory checkpoint, compares predictions and exercises image processing, plotting and evaluation. It finishes with `PASS  Environment ready. Synthetic check only.`

## From experiments to submission

Once the question is set, keep the data split, model configuration, original logs and representative predictions traceable to each run. Record the source commit that generated each reported result. Keep private material, raw datasets and large weights outside Git.

Use the [submission checklist](SUBMISSION.md) to prepare a separate package for the instructor. The working repository and the course submission have different contents.

## Assistance

OpenAI Codex helped set up the Windows environment, write the synthetic checks and prepare packaging and documentation. The final submission will describe the actual contributions and verification performed during the experiments.
