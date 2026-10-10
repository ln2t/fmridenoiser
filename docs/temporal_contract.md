# Cleaned-data interface, contract 1.0.0

This contract is introduced in fmridenoiser 1.1.0.dev0. It describes generic temporal cleaning outputs independently of downstream analysis software. Software version and data contract version are separate: the contract version describes metadata interpretation.

## Commands and output selection

```bash
# Usual shortened cleaned data, plus a lightweight original-time mapping.
fmridenoiser /data/bids /data/derivatives/denoised participant \
  --derivatives fmriprep=/data/derivatives/fmriprep \
  --participant-label 01 --task rest --session 1 --run 1 \
  --strategy csfwm_6p --fd-threshold 0.5

# Also export the original acquisition grid for consumers that require it.
fmridenoiser /data/bids /data/derivatives/denoised-original-grid participant \
  --derivatives fmriprep=/data/derivatives/fmriprep \
  --participant-label 01 --task rest --session 1 --run 1 \
  --strategy csfwm_6p --fd-threshold 0.5 --save-uncensored

# Equivalent original-grid export configured in a reviewable YAML file.
fmridenoiser /data/bids /data/derivatives/denoised-configured participant \
  --derivatives fmriprep=/data/derivatives/fmriprep \
  --config examples/censor_original_grid.yaml --participant-label 01

# Example filter settings, to be selected for the acquisition and target analysis.
fmridenoiser /data/bids /data/derivatives/denoised-bandpass participant \
  --derivatives fmriprep=/data/derivatives/fmriprep \
  --config examples/censor_bandpass.yaml --participant-label 01
```

The example 0.01–0.08 Hz passband is an example, not a recommended universal setting. Both cutoffs must be below `1 / (2 * TR)` Hz. Filtering changes the quantity available to a later estimator and must be considered together with its target regressor.

| Censoring | `--save-uncensored` | BOLD outputs |
|---|---|---|
| Off | Off or on | One `desc-denoised_bold.nii.gz`, all acquired volumes |
| On | Off | One `desc-censored_bold.nii.gz`, retained volumes only |
| On | On | The censored image plus `desc-uncensored_bold.nii.gz`, all original positions |

The optional full-length image contains exactly the same cleaned retained values as the shortened image. Excluded positions are **NaN placeholders**, not interpolated observations or estimates to fit. It is called uncensored only because its fourth dimension has not been physically shortened; exclusions still apply. A consumer must read the mask and avoid fitting, averaging, lag estimation, or filtering excluded placeholders.

A representative censored export contains:

```text
sub-01_task-rest_censoring-fd05_desc-censored_bold.nii.gz
sub-01_task-rest_censoring-fd05_desc-censored_bold.json
sub-01_task-rest_censoring-fd05_desc-censored_mean.nii.gz
sub-01_task-rest_censoring-fd05_desc-censored_mean.json
sub-01_task-rest_censoring-fd05_desc-samplemask_timeseries.tsv
sub-01_task-rest_censoring-fd05_desc-samplemask_timeseries.json
sub-01_task-rest_censoring-fd05_desc-censored_regressors.tsv
sub-01_task-rest_censoring-fd05_desc-censored_regressors.json
```

The regressors artifacts are present when nuisance columns or a linear drift are selected. Session, run, acquisition, reconstruction, direction, echo, part, space, resolution, denoising strategy, and other source entities are retained in real filenames so distinct variants cannot overwrite one another. Read linked paths from JSON rather than constructing names. The optional image and JSON add `desc-uncensored_bold`; both representations share the baseline, mask, and processing history.

## Original-time mapping

Censoring always writes a TSV, independently of the optional image flag:

```text
original_index	time_seconds	keep	exclusion_reason
0	0.0	1	
1	3.0	0	motion_fd>0.5mm
2	6.0	1	
```

`original_index` is zero-based in the stored input image. `time_seconds = original_index * RepetitionTime`; time origin is the first stored input volume, including initial volumes later excluded. `keep` is strictly 0 or 1. The shortened BOLD's kth frame corresponds to the kth TSV row with `keep=1`. The TSV JSON records column definitions, original volume count, TR in seconds, and source SHA-256 identity. It is not a mapping back to volumes removed by a separate earlier preprocessing tool.

A physically shortened series with internal gaps is irregular in original time. Its NIfTI TR alone cannot express those gaps. Time-dependent consumers must reconstruct original acquisition times from the TSV or use the optional full-grid representation with the same mask. A frequency filter on a compressed series would incorrectly join times across gaps.

## Temporal processing and numerical meaning

1. Determine initial-volume, FD, extension, custom-mask, and segment exclusions before temporal cleaning.
2. Compute each voxel's baseline as the mean of retained input observations before detrending, filtering, regression, or standardization. With spatial harmonization it is measured on the resampled input grid.
3. For Butterworth filtering, interpolate excluded interior BOLD and nuisance values with a cubic spline fitted to retained original acquisition times. Trim excluded leading/trailing positions; no edge extrapolation is used. Interpolation serves only the evenly sampled filter. These filled positions never enter regression or the retained output.
4. Apply the same Butterworth filter to signals and nuisance columns. Without filtering, use retained rows directly.
5. Fit nuisance effects on retained observations. Optional linear drift is a column evaluated at original acquisition times, so internal gaps are respected. Missing nuisance entries (NaNs, including unavailable first-frame derivatives) are imputed with the mean of finite retained values only; excluded rows never influence that mean. Retained infinities and columns with no finite retained values are rejected. Per-column retained imputation counts are recorded. Nuisance columns are centered and standardized for the QR projection.
6. Optionally apply sample z-scoring to retained cleaned values, then publish the requested representations.

Gaussian trend subtraction is an alternative high-pass operation for uncensored data: it is applied to signals and nuisance columns before regression. Gaussian plus censoring, and Gaussian plus Butterworth, are explicitly rejected until validated compatible implementations are available. It is not a hard frequency cutoff.

The cleaned-signal estimator does **not** assert equivalence to fitting a scientific target regressor jointly with nuisance effects on uncleaned data. In particular, an external target needs a compatible transformation and sample support; independently regressing it on cleaned BOLD generally does not recover the joint-model coefficient. Downstream software must restrict accepted combinations or implement and validate the complete model. For a surrogate derived from these same cleaned observations, the result describes association with that cleaned surrogate.

## Metadata and scale

The [machine-readable JSON schema](contracts/cleaned-bold-1.0.0.schema.json) defines the exported metadata. A BOLD JSON contains these machine-readable fields (additional history is retained):

| Field | Meaning |
|---|---|
| `ContractVersion` | `1.0.0` |
| `Representation` | `full_length`, `physically_censored`, or `full_length_censor_aware` |
| `EstimatorSupport` | `cleaned_signal` |
| `SignalScaling` | `original_units` or `zscore_sample` |
| `BaselineImage` | Relative path to the 3D retained pre-cleaning voxel mean |
| `BaselineDefinition` | `retained_mean_before_temporal_cleaning` |
| `SampleMask` | Relative TSV path when censoring is enabled |
| `RepetitionTime` | Seconds, consistent with the normalized output NIfTI time units |
| `TemporalProcessing` | Actual filter family, cutoffs/sigma, interpolation/edge policy, original-time drift, standardization and library version |
| `Confounds`, `ExpandedConfounds` | Requested patterns and actual selected source columns |
| `RegressorsFile` | Linked effective nuisance columns on the original grid, when any are fitted |
| `SourceImage`, `SourceImageSHA256` | Source file identity |
| `BaselineImageSHA256`, `SampleMaskSHA256`, `DenoisedImageSHA256` | Linked artifact content identities |
| `ProcessingFingerprint` | Identity of input contents, nuisance values, mask, TR and numerical processing |

Nuisance TSV rows retain the original acquisition grid, even when filtering trimmed excluded leading or trailing positions. Retained rows contain the actual temporally transformed nuisance values before centering, scaling and QR projection; excluded rows contain NaN placeholders. The nuisance JSON explicitly records original row indices, times in seconds, retained original indices and the value definition. Generated linear drift is identified separately from source-file regressors. This export describes the effective cleaned-signal nuisance design and does not supply a complete reusable operator for joint fitting an arbitrary external target.

The baseline JSON also records source identity and confirms that excluded observations did not contribute. If geometric harmonization was used, metadata additionally distinguishes the original source from the processed spatial input.

`original_units` preserves the amplitude units of the incoming BOLD signal. It does not mean the cleaned time series retains its original mean: high-pass filtering and detrending can remove the DC component. Algorithms requiring a percentage denominator must use the linked, positive finite baseline in their analysis mask; they must not estimate that denominator from filtered residuals. Z-scored BOLD is dimensionless and cannot be converted to a percent response by simply dividing by this baseline. A consumer requiring original BOLD amplitude must reject `zscore_sample`.

## Reuse, migration, and failures

Input-content and nuisance-content hashes, the censor mask, TR, parameters, and library version participate in validation. Matching filenames or matching requested wildcard patterns are insufficient. Existing outputs with incompatible or incomplete metadata require `--overwrite` or a new output directory. Missing or changed linked artifacts are rejected by direct image-cache reuse. The participant censoring route recomputes the full-grid intermediate in a temporary directory and replaces only compatible final artifacts; it never reuses an unvalidated unmasked intermediate.

Changing the optional export setting in the same directory requires `--overwrite`. When overwriting with the flag disabled, the previous optional image and its JSON are removed. Legacy full-length `desc-denoised` images encountered for a censored run also require `--overwrite`; that explicitly replaces the old output policy and removes the obsolete full-length image. Use a new output directory when retaining previous processing versions for scientific comparison.

Failures include non-binary masks, incompatible original volume counts, non-finite retained BOLD observations, retained nuisance infinities or columns with no finite retained nuisance values, invalid TR/cutoffs, insufficient retained observations for the nuisance rank, and unsupported filter combinations. FD is in millimetres; the unavailable first-frame displacement may be NaN, but later non-finite or negative FD values are rejected. Retention thresholds currently emit warnings; the numerical fit additionally rejects fewer than three retained observations or an exhausted nuisance design.

## Small verification example

```python
from pathlib import Path
import json
import nibabel as nib
import numpy as np
import pandas as pd

full_path = Path("/data/derivatives/denoised/sub-01/func/your_desc-uncensored_bold.nii.gz")
meta = json.loads(full_path.with_suffix("").with_suffix(".json").read_text())
mask = pd.read_csv(full_path.parent / meta["SampleMask"], sep="\t")
keep = mask["keep"].to_numpy(dtype=bool)
full = nib.load(full_path).get_fdata()
assert full.shape[-1] == len(keep)
assert np.isnan(full[..., ~keep]).all()
assert np.isfinite(full[..., keep]).all()
np.testing.assert_allclose(mask["time_seconds"], np.arange(len(keep)) * meta["RepetitionTime"])
baseline = nib.load(full_path.parent / meta["BaselineImage"]).get_fdata()
assert baseline.shape == full.shape[:3]
# Compare full[..., keep] with the matching desc-censored image if desired.
```

Copy the complete linked artifact family when moving or sharing derivatives. Do not copy an optional BOLD alone and assume its stored TR or mean provides its exclusions or percentage scale.
