## Research Repo Convention

Build a standalone, open-source research repository that others can clone to reproduce experiments.

### Layout

```text
configs/             # Experiment configs. Use omegaconf unless otherwise specified.
notebooks/           # Example runs and figures.
outputs/             # Results, logs, caches, and output checkpoints. Add to gitignore.
scripts/             # Data downloading and processing, experiment, and evaluation scripts.
src/<package_name>/  # Project code. Split into subfolders e.g. datasets, metrics, models, serving etc as needed.
tests/               # Project tests. Use pytest unless otherwise specified.
third_party/         # External GitHub repositories managed as Git submodules.
pyproject.toml       # Setup and dependencies.
README.md            # Setup, project overview, and reproduction commands.
```

Use GitHub's [Python.gitignore](https://github.com/github/gitignore/blob/main/Python.gitignore) as the base.

In `README.md`, document data and checkpoint downloads, environment requirements, and exact commands to reproduce experiments, including configs and seeds.

### Third-party Dependencies

Manage external GitHub repositories as Git submodules under `third_party/`.

Add a dependency:

```bash
git submodule add https://github.com/<owner>/<repo>.git third_party/<repo>
```

Initialize dependencies after cloning:

```bash
git submodule update --init --recursive
```

Pin each submodule to a specific commit. Commit `.gitmodules` and submodule references in the parent repository. Update pinned commits deliberately; retain licenses and do not copy external source into the repo.

### Package Setup

Adapt this `pyproject.toml`. I will tell you `<package_name>` and `<project_name>` as well as initial dependencies to install; please prompt if I don't.

```toml
[build-system]
requires = ["setuptools"]
build-backend = "setuptools.build_meta"

[project]
name = "<project_name>"
version = "0.0.1"
dependencies = []

[project.optional-dependencies]
dev = []
```

We use pip to install and manage dependencies. Run from the repo root:

```bash
python -m venv "<env_name>"
source "<env_name>/bin/activate"
python -m pip install -e ".[dev]"
```

### Datasets
Before downloading a dataset, ask the user for a data directory. Download with a script (`scripts/download_<dataset_name>.py`) so others can repeat the download exactly. After downloading, write a `download.yaml` in the dataset's root directory that records:

```yaml
name: <dataset_name>
version: <version>
command: python <project_path>/scripts/download_<dataset_name>.py --data-dir <data_dir>
files:
  - path: <top-level filename>
    sha256: <checksum>
    size_bytes: <size>
notes: <concise description of dataset/download process nuances>
```

Check whether the dataset is already there. If it is, check it against its `download.yaml` instead of downloading it again. If the dataset was already downloaded, copy the script over.

## Checkpoints
Same thing for checkpoints. For a checkpoint create a folder with the checkpoint inside and `download.yaml`.


## Coding Standards

Keep code neat, concise, and match the style and convention of the code that's already there. Use Python unless otherwise specified.

### Naming Conventions

**NEVER use generic names:** `misc`, `utils`, `helpers`, `common`.

Use descriptive, specific names that indicate purpose. Do not abbreviate too much.

### File and Class Naming

A component is a group of related files that serve a common purpose. Use component-first filenames, followed by increasingly specific qualifiers:

```text
<component>.py
<component>_<variant>.py
<component>_<variant>_<specialization>.py
```

For class names, place the component last and use PascalCase:

```text
<Component>
<Variant><Component>
<Variant><Specialization><Component>
```

Example:

```text
Filename                     Class
---------------------------  ------------------------
dataset_audio.py             AudioDataset
dataset_image.py             ImageDataset
dataset_image_multiscale.py  ImageMultiscaleDataset
dataset_text.py              TextDataset
dataset_text_utils.py        —
```

Use specific, scoped names for utility files (e.g., `dataset_text_utils.py`, not `utils.py`).

### File layout
Organize files into nested folders, keeping the top level limited to a few broad groups. Keep in mind components are independent of the folder they reside in.

Example:

```text
src/<package_name>/
    data/
        dataset_audio.py
        dataset_image.py
        tokenizer_audio.py
        tokenizer_audio_utils.py
        tokenizer_image.py
        tokenizer_image_utils.py
    models/
        attention.py            not models_attention.py
        transformer.py
        encoder/                not a top-level vision_models/
            image_encoder.py
            feature_projector_pixel_unshuffle.py
            feature_projector_3dconv.py
```

### Documentation

Write clean, concise, and informative module and function docstrings. For module docstrings, write in complete sentences without skipping logical steps.

Example docstring:

```python
def point_to_segment_distance(p: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> float:
    """Euclidean distance from point p to segment a-b.

    Args:
        p: Query point with shape (B, 2).
        a: Segment start point with shape (B, 2).
        b: Segment end point with shape (B, 2).

    Returns:
        float: Shortest distance from p to the segment in meters.
    """
```

Example docstring with ascii figure:

```python
def block_causal_mask(block_sizes: list[int]) -> torch.Tensor:
    """Construct a block-wise causal attention mask.

    Tokens attend bidirectionally within their own block and
    attend to all preceding blocks, but not to future blocks.

    Example with block_sizes = [2, 3, 1]:

                   Keys
              A A | B B B | C
            +-----+-------+---
          A | 1 1 | 0 0 0 | 0
          A | 1 1 | 0 0 0 | 0
    Query   +-----+-------+---
          B | 1 1 | 1 1 1 | 0
          B | 1 1 | 1 1 1 | 0
          B | 1 1 | 1 1 1 | 0
            +-----+-------+---
          C | 1 1 | 1 1 1 | 1

    Args:
        block_sizes: Number of tokens in each consecutive block.

    Returns:
        Boolean attention mask with shape (N, N), where N is
        the total number of tokens and True permits attention.
    """
```

For tensor shapes in docstrings, use only conventional dimension abbreviations (e.g. B for batch size, T for time, S for sequence length, D for hidden size, C for channels, and V for vocabulary size). Spell out all other dimension names.

### Tests

Test files should follow the repository's existing naming and directory conventions.

- Name test files `test_<module_name>.py` and test functions `test_<behavior>()`.
- Use small, deterministic inputs with fixed random seeds where applicable.
- Keep tests lightweight.
- Run relevant tests after modifying an implementation.

Example:

```text
src/<package_name>/
    tokenizer.py
    tokenizer_image.py
    tokenizer_text.py

tests/
    test_tokenizer.py
    test_tokenizer_image.py
    test_tokenizer_text.py
```

### Scripts

Scripts serve as lightweight entry points for running repo components.

- Use argparse for command-line argument parsing.
- Use descriptive --snake_case argument names. Avoid abbreviated short flags e.g. -b.
- Define a main() function and invoke it under an if __name__ == "__main__": guard.

Example of standard training script:

```python
import argparse
from pathlib import Path


def train():
    # Setup dataset, dataloaders, tokenizers, and models. Run training process and save checkpoints. 


def main():
    def main():
    parser = argparse.ArgumentParser(
        description=(
            "Train a decoder-only transformer using next-token prediction on raw text"
            "Tokenize the training and validation splits and pack tokens into fixed-length "
            "sequences before training."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        required=True,
        help=(
            "Directory containing train.txt and val.txt as UTF-8 encoded plain text files, "
            "with one document per line."
        ),
    )
    # other arguments...
   
    args = parser.parse_args()

    train(**vars(args))


if __name__ == "__main__":
    main()
```

When referencing scripts in README, comments, or when talking to the user, format as a multiline command 

```text
python scripts/train.py \
    --data_dir data \
    --output_dir outputs/example_experiment \
    --batch_size 64 \
    --learning_rate 3e-4 \
    --precision bf16 \
    --resume
```

### Commit message format

Concise one sentence description of the change. Do not add `Co-Authored-By: [Agent]`.

Before pushing a commit, grill youself and make sure there is NO AI SLOP in comments or code.