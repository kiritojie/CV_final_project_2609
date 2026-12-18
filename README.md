# ViewFusion

**Where should three cameras look?** This CS460 project compares adjacent and evenly spaced viewpoints for category recognition on ModelNet10. The experiment uses the same objects, classifier weights and number of images in both conditions. The [study plan](PROTOCOL.md) defines the comparison before test evaluation.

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

## Run the experiment

Run the following from the project directory using the Python environment above.

```powershell
.\.venv\Scripts\python.exe test_viewfusion.py
.\.venv\Scripts\python.exe prepare.py --workers 8
.\.venv\Scripts\python.exe features.py
.\.venv\Scripts\python.exe train.py --name v1
```

`prepare.py` retrieves the official CAD archive and renders twelve views per object. `features.py` downloads the frozen ResNet-18 encoder and caches its outputs. `train.py` writes the settings, loss log and validation-selected heads to a new folder in `runs/`. For a short practice run, use `train.py --name practice --quick`. Keep separate names for separate runs.

Use the [submission checklist](SUBMISSION.md) to prepare a separate package for the instructor. The working repository and the course submission have different contents.

## Assistance

This is an AI-assisted development version. OpenAI Codex helped with study design, environment setup, rendering, training code, experiments, testing and documentation. See the study plan for method and data sources.
