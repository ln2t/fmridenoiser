<div align="center">

# fmridenoiser

**fMRI Denoising BIDS App for fMRIPrep Outputs**

[Features](#features) | [Installation](#installation) | [Quick Start](#quick-start) | [Strategies](#denoising-strategies) | [Output Contract](docs/temporal_contract.md) | [External Regressors](#external-regressors) | [References](#references)

</div>

## Overview

fmridenoiser applies denoising (confound regression + optional temporal filtering), optional Gaussian temporal filtering, and optional FD-based temporal censoring to fMRI data preprocessed with [fMRIPrep](https://fmriprep.org). It produces BIDS-compliant denoised outputs that can be used as input to downstream tools like [connectomix](https://github.com/ln2t/connectomix) (connectomix version 4.0.0 and onwards).

## Features

- **9 predefined denoising strategies** based on neuroimaging best practices (Wang et al. 2024)
- **FD-based motion censoring** with configurable threshold, extension, and segment filtering (scrubbing)
- **Optional geometric harmonization** across subjects when enabled
- **Optional Gaussian temporal filtering** before nuisance fitting, with configurable sigma and DC restoration
- **Automatic brain mask resampling** to reference geometry when functional images are resampled
- **BIDS-compliant** outputs with JSON sidecars for provenance tracking
- **HTML quality reports** with denoising histograms, confound time series, and FD traces
- **Brain mask copying** from fMRIPrep outputs (both anatomical and functional masks)
- **Wildcard support** for confound selection (e.g., `a_comp_cor_*`)
- **External regressors** from other BIDS-app derivatives (e.g., [retroicorix](https://gitlab.ulb.be/ln2t/retroicorix) RETROICOR regressors)

## Installation

```bash
git clone https://github.com/ln2t/fmridenoiser.git
cd fmridenoiser
pip install -e .
```

## Quick Start

```bash
# Basic denoising with a predefined strategy
fmridenoiser /path/to/fmriprep /path/to/fmridenoiser_output participant --strategy csfwm_6p

# Enable geometry harmonization when datasets mix voxel sizes or FOVs
fmridenoiser /path/to/fmriprep /path/to/fmridenoiser_output participant --strategy csfwm_6p --harmonize-geometry

# Process a specific subject
fmridenoiser /path/to/fmriprep /path/to/fmridenoiser_output participant --participant-label 01 --strategy minimal

# With FD-based motion censoring
fmridenoiser /path/to/fmriprep /path/to/fmridenoiser_output participant --strategy csfwm_6p --fd-threshold 0.5

# Retain the original time grid for downstream workflows as well as the usual censored image
fmridenoiser /path/to/fmriprep /path/to/fmridenoiser_output participant \
  --strategy csfwm_6p --fd-threshold 0.5 --save-uncensored

# Enable z-scoring during denoising (disabled by default)
fmridenoiser /path/to/fmriprep /path/to/fmridenoiser_output participant --strategy csfwm_6p --zscore

# Enable detrending during denoising (disabled by default)
fmridenoiser /path/to/fmriprep /path/to/fmridenoiser_output participant --strategy csfwm_6p --detrend

# Apply Gaussian temporal filtering before nuisance fitting with DC restoration
fmridenoiser /path/to/fmriprep /path/to/fmridenoiser_output participant --strategy csfwm_6p --temporal-filter-sigma 12 --temporal-filter-restore-dc

# Apply Gaussian temporal filtering before nuisance fitting without DC restoration
fmridenoiser /path/to/fmriprep /path/to/fmridenoiser_output participant --strategy csfwm_6p --temporal-filter-sigma 12 --no-temporal-filter-restore-dc

# Butterworth band-pass filtering with censoring (choose one filter family)
fmridenoiser /path/to/fmriprep /path/to/fmridenoiser_output participant --strategy csfwm_6p --high-pass 0.01 --low-pass 0.08 --fd-threshold 0.5 --save-uncensored

# Using scrubbing5 strategy (includes FD censoring)
fmridenoiser /path/to/fmriprep /path/to/fmridenoiser_output participant --strategy scrubbing5

# Using a configuration file
fmridenoiser /path/to/fmriprep /path/to/fmridenoiser_output participant --config config.yaml

# With external RETROICOR regressors from retroicorix
fmridenoiser /path/to/fmriprep /path/to/fmridenoiser_output participant \
    --derivatives retroicorix=/path/to/retroicorix_output \
    --strategy csfwm_6p \
    --regressors 'retroicorix=cardiac_* respiratory_*'
```

## Denoising Strategies

| Strategy | Confounds | Description |
|----------|-----------|-------------|
| `minimal` | 6 motion params | Motion parameters only |
| `csfwm_6p` | CSF + WM + 6 motion | Standard physiological + motion |
| `csfwm_12p` | CSF + WM + 12 motion | With motion derivatives |
| `gs_csfwm_6p` | GS + CSF + WM + 6 motion | With global signal regression |
| `gs_csfwm_12p` | GS + CSF + WM + 12 motion | GSR + motion derivatives |
| `csfwm_24p` | CSF + WM + 24 motion | Full motion model |
| `compcor_6p` | 6 aCompCor + 6 motion | Data-driven + motion |
| `simpleGSR` | GS + CSF + WM + 24 motion | Preserves time series continuity |
| `scrubbing5` | CSF/WM deriv + 24 motion + FD=0.5mm + scrub=5 | Motion censoring with expanded nuisance model |

## Configuration Files

fmridenoiser can read configuration from JSON or YAML files, enabling reproducible and reusable denoising pipelines without lengthy command-line arguments. Configuration files are particularly useful for:

- **Complex parameter combinations** combining filtering, censoring settings, and custom confounds
- **Reproducible analysis** — commit config files to version control alongside your analysis code
- **Team projects** — standardize settings across multiple researchers
- **Batch processing** — specify different configurations for different datasets

### Basic Configuration Example

**config.yaml (YAML format)**
```yaml
# Simple configuration with predefined strategy
denoising_strategy: csfwm_6p

# Filtering options
subject:
  - "01"
  - "02"
  - "03"
tasks:
  - "rest"
spaces:
  - "MNI152NLin2009cAsym"

# Censoring
censoring:
  enabled: false
```

**config.json (JSON format)**
```json
{
  "denoising_strategy": "csfwm_6p",
  "subject": ["01", "02", "03"],
  "tasks": ["rest"],
  "spaces": ["MNI152NLin2009cAsym"],
  "censoring": {
    "enabled": false
  }
}
```

### Using Configuration Files

```bash
# Load configuration from file
fmridenoiser /data/input /data/output participant --config config.yaml

# CLI arguments override config file settings
fmridenoiser /data/input /data/output participant --config config.yaml --strategy minimal
```

### Advanced Configuration Example

```yaml
# BIDS entity filtering
subject:
  - "01"
  - "02"
  - "03"
tasks:
  - "rest"
  - "memory"
sessions:
  - "01"
runs:
  - "1"
  - "2"
spaces:
  - "MNI152NLin2009cAsym"

# Custom output label
label: "denoised_v2"

# Denoising parameters (OR use a strategy)
confounds:
  - "csf"
  - "white_matter"
  - "trans_x"
  - "trans_y"
  - "trans_z"
  - "rot_x"
  - "rot_y"
  - "rot_z"
  - "a_comp_cor_00"
  - "a_comp_cor_01"

high_pass: 0.01
low_pass: 0.08
zscore: false
detrend: false
temporal_filtering:
  enabled: false  # Gaussian is not combined with censoring or Butterworth
  sigma_seconds: null
  restore_dc: true
ica_aroma: false

# Optional geometry harmonization across the full dataset
harmonize_geometry: false

# Reference anatomy for resampling
reference_functional_file: "first_functional_file"

# Force reprocessing of existing files
overwrite: true

# Motion censoring (FD-based scrubbing)
censoring:
  enabled: true
  drop_initial_volumes: 4
  motion_censoring:
    enabled: true
    fd_threshold: 0.5
    extend_before: 1
    extend_after: 2
    min_segment_length: 5
  min_volumes_retained: 50
  min_fraction_retained: 0.3
```

### Configuration Parameters

### Temporal Filtering Modes

fmridenoiser exposes two alternative temporal-filtering families:

- **Butterworth filtering (`high_pass`, `low_pass`)**: Smooth frequency response with cutoff parameters in Hz, implemented by `nilearn.signal.butterworth`. Select high-pass, low-pass, or both (band-pass). Cutoffs must lie below the Nyquist frequency, `1 / (2 * TR)`.
- **Gaussian high-pass filtering (`temporal_filtering`)**: Subtracts a Gaussian-smoothed trend, with sigma in seconds; this is a smooth high-pass operation, not a hard frequency cutoff. Optional DC restoration preserves the incoming mean. The same operation is applied to nuisance columns before fitting.

Choose one family. Combining Gaussian with Butterworth filtering is rejected. Gaussian filtering with censoring is also rejected until an original-time implementation is validated; use Butterworth for filtered, censored data. Neither filter is enabled by default.

See [processing order, output definitions, and limitations](docs/temporal_contract.md) before choosing parameters for downstream analysis.

#### BIDS Filters
| Parameter | Type | Description |
|-----------|------|-------------|
| `subject` | list of strings | Subject IDs to process (without 'sub-' prefix) |
| `tasks` | list of strings | Task names to process (without 'task-' prefix) |
| `sessions` | list of strings | Session IDs to process (without 'ses-' prefix) |
| `runs` | list of strings | Run numbers to process |
| `spaces` | list of strings | Template spaces to process (e.g., 'MNI152NLin2009cAsym') |
| `label` | string | Custom label added to output filenames |

#### Denoising Parameters
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `denoising_strategy` | string | null | Predefined strategy name (minimal, csfwm_6p, csfwm_12p, gs_csfwm_6p, gs_csfwm_12p, csfwm_24p, compcor_6p, simpleGSR, scrubbing5) |
| `confounds` | list | [] | Confound column names to regress out. Supports wildcards (e.g., `a_comp_cor_*`). If omitted and no strategy is selected, no regressors are used. |
| `high_pass` | float | null | Butterworth high-pass cutoff parameter in Hz. If unset, high-pass filtering is disabled |
| `low_pass` | float | null | Butterworth low-pass cutoff parameter in Hz. If unset, low-pass filtering is disabled |
| `zscore` | boolean | false | Apply z-scoring to voxel time series during denoising |
| `detrend` | boolean | false | Regress a linear drift evaluated at original acquisition times |
| `temporal_filtering.enabled` | boolean | false | Enable Gaussian temporal filtering before nuisance fitting |
| `temporal_filtering.sigma_seconds` | float | null | Gaussian sigma (seconds) for temporal filtering before nuisance fitting (smooth high-pass-like trend removal) |
| `temporal_filtering.restore_dc` | boolean | true | Restore the original DC component after temporal filtering before nuisance fitting |
| `ica_aroma` | boolean | false | Use ICA-AROMA denoised files instead of raw fMRIPrep outputs |
| `harmonize_geometry` | boolean | false | Check all functional images for geometric differences and resample to a reference geometry when needed |
| `reference_functional_file` | string | "first_functional_file" | Reference image for resampling ("first_functional_file" or path) |
| `overwrite` | boolean | false | Re-denoise files even if they already exist |

#### Censoring Parameters

The `censoring` section controls volume removal:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `enabled` | boolean | false | Enable temporal censoring |
| `drop_initial_volumes` | integer | 0 | Number of initial volumes to remove (dummy scans) |
| `min_volumes_retained` | integer | 50 | Warn below this retained volume count |
| `min_fraction_retained` | float | 0.3 | Warn below this retained fraction (0-1) |
| `warn_fraction_retained` | float | 0.5 | Log warning if retention fraction drops below this |
| `save_uncensored` | boolean | false | Also save the full-length denoised representation with NaN placeholders at excluded positions; the mapping is always saved when censoring is enabled |

**motion_censoring** (nested under `censoring`):

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `enabled` | boolean | false | Enable FD-based motion censoring |
| `fd_threshold` | float | 0.5 | Framewise displacement threshold in mm (fMRIPrep reports FD in mm) |
| `fd_column` | string | "framewise_displacement" | Column name for FD in confounds file |
| `extend_before` | integer | 0 | Number of volumes to censor before high-motion volumes |
| `extend_after` | integer | 0 | Number of volumes to censor after high-motion volumes |
| `min_segment_length` | integer | 0 | Minimum contiguous segment length to keep (scrubbing). Removes short segments between censored volumes |

### Precedence: CLI Arguments Override Config Files

When both a config file and CLI arguments are specified, **CLI arguments take precedence**:

```bash
# config.yaml specifies denoising_strategy: csfwm_6p
# This command uses minimal instead:
fmridenoiser /data/input /data/output participant --config config.yaml --strategy minimal
```

This allows you to use a base config file and override specific settings on a per-run basis.

### Tips and Best Practices

1. **Use strategies when possible** — The predefined strategies encode best practices from literature. Only define custom `confounds` when you have specific research requirements.

2. **Version control your configurations** — Store config files alongside your analysis scripts to ensure reproducibility across runs and team members.

3. **Start with validation** — Test your config file with a single subject before running on the full dataset:
   ```bash
   fmridenoiser /data/input /data/output participant --config config.yaml \
       --participant-label 01
   ```

4. **Choose censoring thresholds in millimetres** — fMRIPrep reports FD in mm. For example, `--fd-threshold 0.5` excludes frames with FD above 0.5 mm. Inspect your motion distribution and retained duration; no threshold is appropriate for every dataset.

5. **Monitor volume retention** — Set `min_fraction_retained` appropriately for your analysis (typically 0.3–0.5). Check reports to ensure sufficient power.

6. **Wildcard confound patterns** — Use wildcards for data-driven components:
   ```yaml
   confounds:
     - "csf"
     - "white_matter"
     - "trans_x"
     - "trans_y"
     - "trans_z"
     - "rot_x"
     - "rot_y"
     - "rot_z"
     - "a_comp_cor_*"  # Matches all aCompCor components
   ```

## External Regressors

fmridenoiser can include regressors from external BIDS-app derivatives alongside the standard fMRIPrep confounds. This is useful for including physiological noise regressors (e.g., RETROICOR) or any other time-series regressors produced by separate processing pipelines.

### How It Works

1. **Register the derivative** with `--derivatives KEY=PATH`, where `KEY` is a name you choose and `PATH` points to the derivative's output directory
2. **Select regressors** with `--regressors 'KEY=COL1 COL2 ...'` to specify which columns to extract from that derivative's TSV files
3. **File matching** is automatic: for each functional file being processed, fmridenoiser uses BIDSLayout to find the matching regressor TSV in the derivative directory, filtering by subject, session, task, and run entities. Both `*_timeseries.tsv` and `*_regressors.tsv` suffixes are searched. Exactly one match must be found per functional file.
4. **Confounds are merged**: columns from all sources are horizontally concatenated and processed together by the same temporal filter and retained-sample nuisance regression

### The `--regressors` Option

The `--regressors` flag replaces or supplements strategy-selected confounds. If no strategy is set, default confound selection is empty.

**Simple usage** (fMRIPrep regressors only, equivalent to the old behavior):
```bash
fmridenoiser /data/input /data/output participant \
    --regressors csf white_matter trans_x trans_y trans_z rot_x rot_y rot_z
```

**Multi-source usage** (specify regressors per derivative):
```bash
fmridenoiser /data/input /data/output participant \
    --derivatives retroicorix=/data/derivatives/retroicorix \
    --regressors 'fmriprep=csf white_matter trans_x trans_y trans_z rot_x rot_y rot_z' \
                 'retroicorix=cardiac_sin_01 cardiac_cos_01 respiratory_sin_01 respiratory_cos_01'
```

**With a predefined strategy + external regressors** (strategy sets fMRIPrep confounds, external regressors are added on top):
```bash
fmridenoiser /data/input /data/output participant \
    --derivatives retroicorix=/data/derivatives/retroicorix \
    --strategy csfwm_6p \
    --regressors 'retroicorix=cardiac_* respiratory_*'
```

Wildcard patterns are supported (e.g., `cardiac_*` matches all columns starting with `cardiac_`).

### Example: RETROICOR with retroicorix

[retroicorix](https://gitlab.ulb.be/ln2t/retroicorix) is a BIDS-app that generates RETROICOR physiological noise regressors from respiratory belt and PPG/pulse oximetry recordings. Its output follows BIDS conventions:

```
retroicorix_output/
├── dataset_description.json
└── sub-003/
    └── func/
        ├── sub-003_task-passiveMicro_desc-retroicor_regressors.tsv
        └── sub-003_task-passiveMicro_desc-retroicor_regressors.json
```

The `_regressors.tsv` file contains one row per fMRI volume with columns like `cardiac_sin_01`, `cardiac_cos_01`, `respiratory_sin_01`, `respiratory_cos_01`, etc.

To include these RETROICOR regressors in the denoising:

```bash
# Step 1: Generate RETROICOR regressors
retroicorix /data/rawdata /data/derivatives/retroicorix participant

# Step 2: Denoise with fMRIPrep confounds + RETROICOR regressors
fmridenoiser /data/rawdata /data/derivatives/fmridenoiser participant \
    --derivatives fmriprep=/data/derivatives/fmriprep \
    --derivatives retroicorix=/data/derivatives/retroicorix \
    --strategy csfwm_6p \
    --regressors 'retroicorix=cardiac_* respiratory_*'
```

This applies the `csfwm_6p` strategy (CSF + WM + 6 motion parameters from fMRIPrep) and adds all cardiac and respiratory RETROICOR regressors on top.

### Configuration File Syntax

External regressors can also be specified in a config file using the `regressors` key:

```yaml
# Use 'regressors' to specify per-source regressor selections
regressors:
  fmriprep:
    - csf
    - white_matter
    - trans_x
    - trans_y
    - trans_z
    - rot_x
    - rot_y
    - rot_z
  retroicorix:
    - "cardiac_*"
    - "respiratory_*"
```

When using `regressors` in a config file:
- The `fmriprep` key sets the fMRIPrep confound columns (equivalent to the `confounds` field)
- Other keys (e.g., `retroicorix`) define external regressor sources
- You still need to register the derivative paths with `--derivatives` on the command line (or in the config file's derivatives section if supported)

The `regressors` key takes precedence over the `confounds` key when both are present.

## Processing Order

Exclusions are decided **before temporal cleaning**. With Butterworth filtering, excluded interior values in both BOLD and nuisance series are replaced by cubic interpolation from retained original-time observations for filtering only; excluded edges are trimmed, and no observations are extrapolated. Nuisance regression and optional z-scoring then use retained samples only. Without filtering, nuisance fitting directly uses the retained rows. Linear drift always uses original acquisition times, including irregular gaps.

When censoring is enabled, the usual output is a physically shortened `desc-censored_bold.nii.gz`, with an original-time keep/drop TSV. `--save-uncensored` additionally saves `desc-uncensored_bold.nii.gz` on the original grid: retained values are identical, and excluded positions are NaN placeholders. No extra full-length `desc-denoised` BOLD is left behind. With censoring disabled, the single BOLD output remains `desc-denoised`, even if `--save-uncensored` is supplied.

Every cleaned BOLD output links to a retained mean image measured **before** temporal cleaning, and records scale, filters, nuisance columns, source and artifact content hashes. Keep these artifacts together. A shortened series is irregular in original time and must not be treated as an evenly sampled series at the original TR.

The [complete output contract and worked examples](docs/temporal_contract.md), [censored export configuration](examples/censor_original_grid.yaml), and [filtered configuration](examples/censor_bandpass.yaml) describe safe downstream use and migration from older outputs.

## Brain Mask Handling

Brain masks from fMRIPrep are copied to the output directory for quality assurance and downstream analysis. When `--harmonize-geometry` is enabled and geometric inconsistencies are detected across the dataset (varying voxel dimensions or field of view), the following sequence is applied:

1. **Functional images** are resampled to a reference geometry
2. **Brain masks** are automatically resampled on-the-fly to match the reference geometry using nearest-neighbor interpolation
3. Both resampled images and masks maintain **binary integrity** (values remain 0 or 1 after resampling)
4. Copied masks are **resampled in-place** (original fMRIPrep masks are never modified)

This ensures spatial consistency between your functional data and brain masks when harmonization is enabled, which is critical for:
- **Connectivity analysis** (downstream tools like connectomix)
- **Group-level statistics** (requires aligned geometries)
- **Quality control** (masked reports accurately reflect processed data)

## Integration with connectomix

fmridenoiser is designed to work as a preprocessing step before [connectomix](https://github.com/ln2t/connectomix):

```bash
# Step 1: Denoise with fmridenoiser
fmridenoiser /path/to/fmriprep /path/to/fmridenoiser_output participant --strategy csfwm_6p

# Step 2: Compute connectivity with connectomix
connectomix /path/to/fmridenoiser_output /path/to/connectomix_output participant \
    --method roiToRoi --atlas schaefer2018n100
```

## Development checks

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

The suite checks numerical invariance to excluded BOLD/confound spikes, original-time drift fitting, baseline preservation, cache-content validation, and the actual participant workflow's exported representations.

## References

- **fMRIPrep**: Esteban et al. (2019). fMRIPrep: a robust preprocessing pipeline for functional MRI. *Nature Methods*, 16, 111-116.
- **Nilearn**: Abraham et al. (2014). Machine learning for neuroimaging with scikit-learn. *Frontiers in Neuroinformatics*, 8, 14.
- **Denoising strategies**: Wang et al. (2024). Benchmarking fMRI denoising strategies for functional connectomics.
- **Motion scrubbing**: Power et al. (2012). Spurious but systematic correlations in functional connectivity MRI networks arise from subject motion. *NeuroImage*, 59, 2142-2154.

## Acknowledgments

fmridenoiser is built on Nilearn, a powerful Python library for analyzing neuroimaging data. For questions, refer to the [Nilearn documentation](https://nilearn.github.io/).

## License

AGPLv3 License - See [LICENSE](LICENSE) file for details.
