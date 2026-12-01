# TiSAM

[![bioRxiv](https://img.shields.io/badge/bioRxiv-10.64898%2F2026.10.16.759688-b31b1b)](https://www.biorxiv.org/content/10.64898/2026.10.16.759688v1)
[![CI](https://github.com/Kiemen-Lab/tisam/actions/workflows/ci.yml/badge.svg)](https://github.com/Kiemen-Lab/tisam/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![CODAvision](https://img.shields.io/badge/CODAvision-integrated-2563eb)](https://github.com/Kiemen-Lab/CODAvision)

**Tissue Segment Anything Model (TiSAM)** fuses frozen SAM3 spatial features and histopathology foundation-model embeddings (UNI2-h, Virchow2, or UNI2-SEAL) via multiscale spatially gated fusion and a trainable query-based decoder for data-efficient whole-slide image (WSI) semantic segmentation.

- **Preprint (under review at *Nature Communications*):** *TiSAM: fusing spatial and histopathology foundation models for whole-slide image segmentation* — Ding, Z.\*, Dequiedt, L.\*, Forjaz, M., et al. (2026), [bioRxiv v1](https://www.biorxiv.org/content/10.64898/2026.10.16.759688v1) (`doi:10.64898/2026.10.16.759688`). *(\*Co-first authors.)*
- **GUI & end-to-end lab workflow:** TiSAM is integrated into [CODAvision](https://github.com/Kiemen-Lab/CODAvision) for interactive annotation, training, and slide overlay visualization.
- **Package scope:** This repository provides the standalone `tisam` Python package—dual-encoder architecture, single-process training, validation, and tiled WSI inference.

<p align="center">
  <img src="docs/assets/architecture.png" alt="Proposed TiSAM architecture fusing SAM3 spatial and pathology foundation encoders" width="560" />
</p>

## Highlights

- **Annotation efficiency:** With annotations from 5 human pancreas WSIs, TiSAM achieved **93.3% macro-F1** on the held-out pancreas test set (vs. 86.1% for DeepLabV3+; +7.2 pp).
- **External benchmark performance:** Achieved **89.18% overall Dice** and **80.41% four-class macro-Dice** on the hidden-label BEETLE external test set (vs. 80.50% and 66.33% for DeepLabV3+), and evaluated across IGNITE, PUMA, BEETLE, and BCSS.
- **Pan-organ multi-class segmentation:** Achieved **88.6% class-balanced accuracy** across **MegaMouse** (52 tissue classes spanning 12 mouse organs), outperforming DeepLabV3+ in F1 on 34 of 52 classes.
- **Cross-scanner consistency:** Demonstrated stronger cross-scanner prediction consistency across eight slide scanners on matched human pancreas and mouse reproductive specimens.

## Weights & Data Availability

- **Code:** Hosted at [Kiemen-Lab/tisam](https://github.com/Kiemen-Lab/tisam). No package registry release or project license has been selected yet.
- **Pretrained backbone encoders:** SAM3, UNI2-h, Virchow2, and UNI2-SEAL remain external gated models obtained from their respective providers via Hugging Face (see [Pretrained weights](#pretrained-weights)). This repository does not bundle pretrained weights or task-specific checkpoints.
- **Datasets:** Per the bioRxiv preprint Data Availability statement, the MegaMouse and human pancreas image tiles will be released upon peer-reviewed publication.

## Install

Model loading, training, prediction, and evaluation support Python 3.9 or newer,
PyTorch 2.8 or newer, and NumPy 1.26 or newer. Linux and Windows CI cover representative versions 3.9, 3.12, and 3.14;
the Python 3.9 job also checks PyTorch 2.8.0, torchvision 0.23.0, NumPy 1.26.4,
tifffile 2024.8.28, and Zarr 2.18.2. Newer Python versions retain the modern
dependency stack.
CUDA is needed for practical pretrained-model execution. This project does not
select a CUDA backend in its package metadata; select one with uv when installing
as described below.

Python 3.9–3.10 use tifffile before 2025.5.21 with Zarr 2; Python 3.11+ use
tifffile 2025.5.21+ with Zarr 3. These pairs preserve lazy TIFF reads. WSI writer
locks use portalocker rather than a Unix-only API.

### Windows quick-start (NVIDIA GPU)

With Git, uv, and an NVIDIA driver installed, run in PowerShell:

```powershell
git clone https://github.com/Kiemen-Lab/tisam.git
cd tisam
uv venv --python 3.12
uv pip install --torch-backend=auto '.[train,inference]'
uv run --no-sync tisam --help
```

No activation is needed. Keep `--no-sync` to preserve the selected backend.
See [backend selection](#select-a-pytorch-backend) for CUDA options and CPU
fallback, and [pretrained weights](#pretrained-weights) for model access.
For Git hooks, install the [development dependencies](#install-for-development-or-testing) first.

### Choose dependencies for your workflow

Training and inference do not require pytest, Ruff, or mypy. Choose the runtime
extras you need; add the `dev` group only when developing TiSAM or running its
tests.

| Selection | Intended use | What it adds |
| --- | --- | --- |
| Base package (no extras) | Construct `TiSAM`, load checkpoints, and run your own tensor-based workflow | Model architecture, configuration, and checkpoint loading |
| `train` extra | Train and resume models with TiSAM's training workflow | Mammoth, datasets, augmentation, image I/O, and TensorBoard logging |
| `inference` extra | Predict RGB images, segment TIFF/WSI inputs, or evaluate validation/test tiles | Image I/O, preprocessing, WSI dependencies, and Mammoth background pipelines |
| `train,inference` extras | Use both training and inference workflows | Both sets of runtime dependencies |
| `dev` dependency group | Develop this repository or run its tests | pytest, Ruff, mypy, and PyYAML type stubs; no additional runtime workflow |

`train` and `inference` are package extras selected with square brackets. They
can be requested when installing TiSAM from GitHub or a local checkout. `dev`
is a repository dependency group selected with `--group dev`, not a package
extra: use it from the repository root. The full test suite also needs both
runtime extras.

### Install for normal use

Install Git and uv first. Git is required because SAM3, PrettyTerm, and Mammoth
use immutable public Git references. No second local checkout is needed.
The commands below also work in Windows PowerShell; activating the virtual
environment is not required.

If you do not already have a Python environment, create one in your working
directory:

```sh
uv venv --python 3.12
```

Choose **one** installation below. These commands work in a POSIX shell or
Windows PowerShell and select the PyTorch backend on the target machine:

```sh
# Base model API only.
uv pip install --torch-backend=auto 'tisam @ git+https://github.com/Kiemen-Lab/tisam.git'

# Training and resume.
uv pip install --torch-backend=auto 'tisam[train] @ git+https://github.com/Kiemen-Lab/tisam.git'

# Image/WSI prediction and validation/test evaluation.
uv pip install --torch-backend=auto 'tisam[inference] @ git+https://github.com/Kiemen-Lab/tisam.git'

# Both training and inference.
uv pip install --torch-backend=auto 'tisam[train,inference] @ git+https://github.com/Kiemen-Lab/tisam.git'
```

For installation from a local checkout, run the corresponding command from the
repository root:

```sh
uv pip install --torch-backend=auto .
uv pip install --torch-backend=auto '.[train]'
uv pip install --torch-backend=auto '.[inference]'
uv pip install --torch-backend=auto '.[train,inference]'
```

These are alternatives, not sequential steps. None installs the `dev` group.
Optional workflows are not imported by `import tisam` or CLI help.
See [Select a PyTorch backend](#select-a-pytorch-backend) for explicit CUDA
versions, Python 3.9, and CPU fallback behavior.

### Install for development or testing

From a cloned repository, choose one of these setup routes.

To reproduce the locked development environment, including all runtime extras
and development tools:

```sh
uv sync --locked --all-extras --group dev
```

To select a PyTorch backend for the target GPU machine while installing all
runtime extras and development tools:

```sh
uv venv --python 3.12
uv pip install --torch-backend=auto -e '.[train,inference]' --group dev
```

The second route installs TiSAM in editable mode so source edits take effect
without reinstalling. It resolves dependencies without using `uv.lock`.
`uv sync` does not implicitly select `--torch-backend=auto`; the current lockfile
uses PyPI's CPU-only PyTorch wheels on Windows. A later `uv sync` can replace a
manually selected backend, so use `--no-sync` when running that environment:

```sh
uv run --no-sync tisam --help
uv run --no-sync pytest -q
```

Running tests is optional for normal users. The default tests use offline
fixtures and do not download model weights. See [Development](#development)
for repository checks and opt-in pretrained-model tests.

### Select a PyTorch backend

Use `uv pip install --torch-backend` to select the PyTorch wheel index, including
when TiSAM is a dependency of a downstream package. These examples use uv 0.10.10
and an existing environment with the desired Python version. For a typical
installation on the target GPU machine with Python 3.10+, start with `auto`.
Use `cu128` for Python 3.9, and an explicit backend for CI or deployments that
require a fixed backend:

```sh
# Recommended for installation on the target GPU machine with Python 3.10+.
uv pip install --torch-backend=auto 'tisam[train,inference] @ git+https://github.com/Kiemen-Lab/tisam.git'

# CUDA 13.0: requires a compatible Python 3.10+ environment.
uv pip install --torch-backend=cu130 'tisam[train,inference] @ git+https://github.com/Kiemen-Lab/tisam.git'

# CUDA 12.8: also supports Python 3.9 with PyTorch 2.8.0 / torchvision 0.23.0.
uv pip install --torch-backend=cu128 'tisam[train,inference] @ git+https://github.com/Kiemen-Lab/tisam.git'

# The same option works when installing from the project root.
uv pip install --torch-backend=auto '.[train,inference]'
```

Omit `[train,inference]` for the base package. Use a fresh environment for a new
backend, or add `--reinstall-package torch --reinstall-package torchvision` when
switching an existing installation. Add `--dry-run` to preview dependency
resolution without installing packages. The environment variable form is
equivalent, for example `UV_TORCH_BACKEND=cu128 uv pip install '.[train,inference]'`
in a POSIX shell. In PowerShell:

```powershell
$env:UV_TORCH_BACKEND = "cu128"
uv pip install '.[train,inference]'
Remove-Item Env:UV_TORCH_BACKEND
```

PowerShell environment assignments persist for the current shell session;
`Remove-Item` clears the override after use.

Dependency resolution follows these rules:

- Without `--torch-backend` or `UV_TORCH_BACKEND`, uv uses the configured indexes
  (normally PyPI). TiSAM does not guarantee a default CUDA version or detect the
  GPU. `cu12` and `cu13` are not TiSAM extras.
- An explicit backend selects the index for PyTorch packages, including
  transitive `torch` and `torchvision` dependencies. Other dependencies continue
  to use the configured indexes. All Python, platform, package, and selected-extra
  constraints still apply; the backend does not pin a PyTorch version.
- Python 3.9 with `cu128` resolves to PyTorch 2.8.0 and torchvision 0.23.0.
  Python 3.9 with `cu130` fails because compatible `cp39` wheels are unavailable;
  uv does not fall back to another backend or upgrade Python. A downstream
  `requires-python = ">=3.9"` is a minimum requirement, not a pin to Python 3.9.
- `--torch-backend=auto` detects the local GPU/driver and selects a backend, with
  CPU fallback when no supported GPU is detected. It then resolves dependencies
  within that backend; it does not switch backends if the Python or dependency
  constraints cannot be satisfied. For example, Python 3.9 still fails if `auto`
  selects `cu130`; specify `cu128` instead. Successful resolution alone does not
  verify that the GPU and driver can execute the selected build.
- In uv 0.10.10, this option is available through the `uv pip` interface, not
  `uv sync`. `uv pip install` resolves the package metadata without using this
  repo's `uv.lock`; it does not update a downstream lockfile. The development
  `uv sync` command above uses the locked dependencies. A later `uv sync` or
  synchronizing `uv run` can replace a backend installed with `uv pip`; use
  `uv run --no-sync` to run that environment without synchronization.

See the [uv PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/)
for backend selection and project-level index configuration.

### Pretrained weights

Pretrained SAM3, UNI2-h, Virchow2 and UNI2-SEAL weights remain external. Obtain
access from their respective providers, then authenticate from the directory
containing your TiSAM environment:

```sh
uv run --no-sync hf auth login
uv run --no-sync hf auth whoami
```

`hf auth login` follows an interactive login flow and saves credentials locally
for model downloads. Follow its prompts; if asked for a token, create one with
access to the required models at [Hugging Face token settings](https://huggingface.co/settings/tokens).
Do not put credentials in configuration files or Git. `hf auth whoami` displays
the currently authenticated account; it does not download weights or confirm
access to a particular model. Login alone does not grant access to gated models:
request or accept access on each model's page using the same account.
`--no-sync` preserves the installed PyTorch backend while running the CLI.

Weights download only when constructing an encoder, not when installing or
importing TiSAM. The optional `sam3_checkpoint` path must contain the same canonical SAM3 weights.
Existing Hugging Face cache entries are reused;
`HF_HUB_OFFLINE=1` prevents network access. Encoder code and weights retain their
own license/access conditions; this project does not grant additional rights.

## Use the architecture

```python
import torch
from tisam import TiSAM, ModelConfig

config = ModelConfig(
    num_classes=2,  # tissue classes, excluding canonical void at index 0
    extra_encoder="hf-hub:MahmoodLab/UNI2-h",
)
model = TiSAM(config).to("cuda").eval()
images = torch.randn(1, 3, 1024, 1024, device="cuda")  # normalized RGB
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    logits = model(images)  # B x (num_classes + 1) x H x W
    labels = logits.argmax(dim=1)
```

Set `extra_encoder` to `hf-hub:paige-ai/Virchow2` or
`hf-hub:MahmoodLab/UNI2-SEAL` for the other supported foundation encoders.
Both encoders are always present. `total_queries` defaults to `num_classes + 1`.
The foundation width is derived from its identity. `input_hw` and `output_hw`
both default to `(1024, 1024)`, and `model(images)` requires an input whose
spatial shape matches `input_hw`. Defaults use final-feature fusion, no
positional embedding, no SAM projection, frozen encoders and six query-decoder
layers. `ModelConfig` exposes the existing fusion, positional embedding,
projection, interpolation and finetuning options.

## Train and evaluate

Start with [the example configuration](examples/train.yaml). Each dataset root
contains paired `images/<stem>.png` and `labels/<stem>.png` files (TIFF `.tif`
pairs are also supported). Images are RGB and masks contain integer raw IDs.
`metadata.label_to_class_name` maps each raw ID to a canonical class name.
Canonical `class_names` begins with `void`; preserve tissue identifiers exactly.
Input paths resolve relative to the configuration file. Output paths resolve
relative to the working directory and default to `./runs`.

```sh
uv run --no-sync tisam train --config examples/train.yaml
uv run --no-sync tisam eval validate --config examples/train.yaml --checkpoint runs/tisam/checkpoints/best.safetensors
uv run --no-sync tisam eval test --config examples/train.yaml --checkpoint runs/tisam/checkpoints/best.safetensors
```

Training resumes its latest checkpoint by default. Use a new run name for fresh
training or `--initialize-from path/to/weights.safetensors` to initialize a new
run. The default objective is median-frequency weighted cross-entropy, adopted
from the CODA DeepLab implementation. Every supervised class needs training
support; explicitly mark unsupervised raw IDs in dataset metadata. Focal/Dice
and tempered weighted-CE/Dice/background objectives are available as explicit
options. The latter requires a canonical `background` tissue class distinct
from `void`.

Training is single-process and supports AMP, gradient accumulation, separate
encoder learning rates, early stopping, optional `torch.compile`, resumable
`.pt` checkpoints and best `.safetensors` weights. Every invocation creates an
attempt under `runs/<name>/logs/executions/<execution-id>/` containing:

- `rank-0.jsonl.zst`: Mammoth lifecycle, progress, epoch metrics, and checkpoint
  publication receipts (paths, roles, epochs, byte sizes, SHA-256 hashes, and
  retired paths).
- `rank-0.log`: Python logging diagnostics, including setup failures.
- `execution.json` and `config.json`: attempt identity, resume provenance, and
  the resolved configuration snapshot.
- `tensorboard/`: dense metric history. Point TensorBoard at `runs/<name>/logs`
  to include all attempts and older runs.

Event streams use seekable Zstandard compression. Read both new compressed streams
and historical plain JSONL with Mammoth event readers; do not open compressed
event files as text. The adjacent `.idx` file is a disposable live-read cache.
Existing logs are not converted, and each new training attempt uses the compressed
format.

JSONL progress records include `batches_per_second`, an epoch-to-date rate,
when elapsed time is positive. Rates are omitted if the clock has not advanced.
Mammoth's native `throughput` counts accumulation windows/s during training and
batches/s during validation; `throughput_unit` identifies which. Batch rates use
the actual consumed batch count, including a shorter final accumulation window.
With batch size one, batches/s also equals tiles/s. Epoch summaries retain their
full metric mapping as `epoch_metrics`.

The convenience `runs/<name>/config.json` contains the latest attempt's config;
older attempt snapshots remain intact. Mammoth owns the cross-platform run lease,
text logs, and execution lifecycle. The lease prevents concurrent training
invocations from writing the same run. Before upgrading from a TiSAM version
that used `.training.lock`, stop its training processes: older and newer versions
use different ownership locks. Existing checkpoints remain compatible.
Use the same training configuration and epoch horizon when resuming. Weight
initialization is the supported way to change the training objective or dataset.
See [the checkpoint contract](docs/architecture.md) for details.

Validation and test report foreground accuracy, class-macro precision, recall
and F1 plus a confusion matrix. They apply raw-label metric validity before
canonical remapping. Mean foreground IoU remains available internally for
training checkpoint selection; it is not part of the public evaluation summary.

## Predict images and whole slides

```python
from tisam import load_model
from tisam.inference import predict, segment_wsi

model = load_model("weights.safetensors", device="cuda")
# labels = predict(model, rgb_uint8_array)
segment_wsi(model, "slide.tif", "mask.tif")
```

```sh
uv run --no-sync tisam eval segment --config examples/train.yaml --checkpoint weights.safetensors \
  --source slides/ --output predictions/ --check-classify --mini-check-classify
```

The CLI uses explicit options instead of positional arguments. Validation and
Test accept `--output` for the metrics JSON (defaults: `validation.json` and
`test.json`). Training retains `--checkpoint` for resume and
`--initialize-from` for weight initialization.

For segmentation, `--source` accepts one RGB TIFF/PNG or a directory of them
(nonrecursive). `--output` is a directory: each source produces `<stem>.tif`
with integer class IDs. Duplicate stems are rejected before inference.
`--check-classify` and `--mini-check-classify` are independent and both default
to false. They add `check_classification/<stem>.jpg` and
`check_classification/mini/<stem>.jpg`, respectively. Mini-only mode does not
save a regular JPG. Both previews blend 30% class color with 70% original RGB;
mini width and height are reduced tenfold (minimum one pixel).

Preview generation requires `data.colormap`, keyed by the exact names in
`data.class_names`, with RGB integer triples in [0, 255]. Missing colors fail
before model loading. Mask-only inference does not require colors. See the
example YAML; no separate label mapping file is needed.

With default `--resume`, completed masks are reused and missing requested
previews are generated without rerunning inference. Existing masks are treated
as explicitly selected results, not verified against a different checkpoint;
choose a new output directory when changing models or preprocessing. Existing
JPGs are retained; use a new output directory to change their palette.
`--no-resume` refuses existing masks. Preview rendering materializes one slide
and its mask in memory; mask inference itself retains its bounded-memory writer.
CUDA inference prefetches one input batch on an H2D stream and transfers integer
prediction cores back through a D2H stream. One Mammoth worker writes Zarr chunks
while the next batch runs. A second bounded worker fuses/publishes the completed
TIFF and requested overlays while the next slide is inferred. Each queue accepts
at most one active job; a slow writer applies backpressure instead of accumulating
slides or batches. Background failures propagate to the command, accepted jobs
are drained on exit, and incomplete mask scratch remains resumable. DataLoader
workers use spawn so they do not fork the background threads or CUDA context.
CPU inference retains background writing/publication without CUDA transfers.

The Python `segment_wsi` API still takes a single output TIFF path and returns
only after publishing it; cross-slide overlap is provided by the directory CLI.

`predict` accepts a uint8 HWC RGB image and returns HW labels; request
`probabilities=True` for CHW probabilities. Pass `mean` and `std` explicitly if
training used nondefault normalization. The CLI uses the configuration values.
Tensor `model(images)` expects already normalized inputs.

WSI inference reads tiled TIFFs lazily, stitches effective tile centers, handles
image boundaries, and writes a 256x256 tiled Zstd TIFF without allocating the
whole output in RAM. A sibling `mask.tif.work` directory retains chunked mask
and completion state after interruption. Calling the same command resumes only
when source identity, preprocessing, geometry and exact model weights match.
Existing final outputs are never overwritten. Successful publication removes
its reproducible scratch. Start with a new output path to change inputs.

### Multiprocessing in Python scripts

When using `num_workers > 0` in your own Python script, put model loading and
workflow execution inside a function guarded by `if __name__ == "__main__":`:

```python
from tisam import load_model
from tisam.inference import segment_wsi


def main():
    model = load_model("weights.safetensors", device="cuda")
    segment_wsi(model, "slide.tif", "mask.tif", num_workers=2)


if __name__ == "__main__":
    main()
```

Windows uses `spawn`, which imports the main script in each worker. The guard
prevents workers from loading the model and starting the workflow again. It is
also needed with `spawn` or `forkserver` on Linux; Python 3.14 defaults to
`forkserver` there. Linux's `fork` avoids this re-import, but inherits process
state, including file handles and locks, and cannot safely reuse initialized
CUDA state in workers. Keep the guard for portable scripts.

The installed `tisam` CLI already guards its entry point, so CLI commands need
no changes. With `num_workers=0`, no DataLoader worker processes are started.

## Import historical TiSAM weights

```python
from tisam import load_model
from tisam.checkpointing import export_weights

model = load_model("old-best.safetensors", device="cuda")
export_weights(model, "portable.safetensors")
```

Historical dual-encoder `.pt` and `.safetensors` weights are supported. If a file
has no architecture metadata, pass an explicit `ModelConfig`. Historical `.pt`
files containing arbitrary Python/NumPy state may require `trusted=True` (CLI:
`--trusted`); use that only for files you trust. Historical optimizer, scheduler,
benchmark manifests and run lineage are not imported.

Frozen encoder weights may be absent from these files. Loading reconstructs the
pretrained encoders first, then validates every required TiSAM parameter and
shape. Copying a decoder checkpoint alone does not make a deployment offline.

## Development

```sh
uv tool install prek
prek install
prek run --all-files
prek run --all-files --hook-stage pre-push
uv build
```

Python hooks use `uv run --no-sync` and the dependencies already installed in
the project environment, preserving the selected CUDA backend. Install the
`dev` group and both runtime extras using the
[development setup](#install-for-development-or-testing) before running hooks;
hooks do not install missing dependencies. Ruff runs at commit time; type checks
and offline tests run at pre-push. The separate `uv lock --check` hook checks
lockfile consistency when dependency files change.

GitHub Actions runs offline tests and type checks across Linux and Windows with
Python 3.9, 3.12, and 3.14 for pull requests, pushes to `main`, and manual runs.
On both operating systems, Python 3.12 also runs lint, format, lock and workflow
checks, builds the distribution, and verifies the base wheel's public imports
and CLI in a clean environment without optional extras using
`scripts/verify_wheel.py`.
CI uses the locked dependencies, with explicit minimum-stack overrides on Python
3.9, and does not require GPU access or model weights. Training, checkpoint
resume, inference, and loss tests run on every OS/Python combination.
Windows uses CPU-only PyTorch wheels.

Ordinary tests use small offline fixtures. Real pretrained-model checks require
cached SAM3, UNI2-h, UNI2-SEAL and Virchow2 weights and CUDA. Select an available
GPU (physical GPU 1 in this example) and run them explicitly:

```sh
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 uv run --no-sync pytest tests/test_real.py -m real -q
```

In PowerShell, the equivalent is:

```powershell
$env:CUDA_VISIBLE_DEVICES = "1"
$env:HF_HUB_OFFLINE = "1"
uv run --no-sync pytest tests/test_real.py -m real -q
Remove-Item Env:CUDA_VISIBLE_DEVICES, Env:HF_HUB_OFFLINE
```

These checks cover a training step and multi-patch WSI inference for each
encoder. Set `TISAM_TEST_CHECKPOINT` to an existing TiSAM checkpoint to also check
GPU inference before and after exporting and reloading native weights. That
checkpoint check is skipped when the variable is unset. Tests do not download
weights. See [architecture and dependency boundaries](docs/architecture.md)
for package and checkpoint contracts.

## Citation

If you use TiSAM in your research, please cite the bioRxiv preprint (see also [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{ding2026tisam,
  title   = {TiSAM: fusing spatial and histopathology foundation models for whole-slide image segmentation},
  author  = {Ding, Zhiyuan and Dequiedt, Lucie and Forjaz, Marta and Matos-Romero, Valentina and Shen, Yu and Benducci, Talia and Forjaz, Andr{\'e} and Fei, Xiaoke and Zhu, Yutong and Nwoga, Patricia and Dhana, William and Pascalin, Julie and Lee, Sam S. and Garza, Luis and Lee, Seung Hyun and Pearce, Edward J. and Canto, Marcia Irene and Morton, Jennifer P. and Cihakova, Daniela and Wirtz, Denis and {Data Science TeamLab} and Kiemen, Ashley L.},
  journal = {bioRxiv},
  year    = {2026},
  month   = {oct},
  doi     = {10.64898/2026.10.16.759688},
  url     = {https://www.biorxiv.org/content/10.64898/2026.10.16.759688v1}
}
```
