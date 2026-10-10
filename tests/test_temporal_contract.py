"""Numerical and orchestration tests for the original-time export contract."""
import json
import logging

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from fmridenoiser.config.defaults import CensoringConfig, DenoisingConfig, MotionCensoringConfig, TemporalFilteringConfig
from fmridenoiser.core.pipeline import run_denoising_pipeline
from fmridenoiser.preprocessing.denoising import denoise_image
from fmridenoiser.utils.exceptions import PreprocessingError


def fixture_dataset(tmp_path, spike=500):
    raw = tmp_path / "raw"
    derivative = raw / "derivatives/fmriprep"
    folder = derivative / "sub-01/func"
    folder.mkdir(parents=True)
    (raw / "dataset_description.json").write_text(json.dumps({"Name": "test", "BIDSVersion": "1.8.0"}))
    (derivative / "dataset_description.json").write_text(json.dumps({"Name": "fMRIPrep", "BIDSVersion": "1.8.0", "DatasetType": "derivative", "GeneratedBy": [{"Name": "fMRIPrep"}]}))
    stem = "sub-01_task-rest_space-MNI152NLin2009cAsym"
    times = np.arange(120) * 3.
    values = np.broadcast_to(1000 + 10 * np.sin(2 * np.pi * .03 * times), (2, 2, 2, 120)).copy()
    values[..., 40] += spike
    source = folder / (stem + "_desc-preproc_bold.nii.gz")
    image = nib.Nifti1Image(values, np.eye(4))
    image.header.set_zooms((1, 1, 1, 3))
    image.header.set_xyzt_units(t="sec")
    nib.save(image, source)
    source.with_suffix("").with_suffix(".json").write_text(json.dumps({"RepetitionTime": 3.0, "TaskName": "rest"}))
    fd = np.zeros(120)
    fd[40] = 1
    confounds = folder / "sub-01_task-rest_desc-confounds_timeseries.tsv"
    pd.DataFrame({"framewise_displacement": fd, "trans_x": np.sin(times / 10)}).to_csv(confounds, sep="\t", index=False)
    return raw, derivative, source, confounds, values


@pytest.mark.parametrize("censoring,save_uncensored,n_images", [(True, False, 1), (True, True, 2), (False, True, 1)])
def test_actual_orchestration_exports_only_requested_representations(tmp_path, monkeypatch, censoring, save_uncensored, n_images):
    raw, derivative, source, confounds, original = fixture_dataset(tmp_path)
    monkeypatch.setattr("fmridenoiser.core.pipeline._generate_denoising_report", lambda **kwargs: None)
    output = tmp_path / "out"
    config = DenoisingConfig(subject=["01"], tasks=["rest"], confounds=["trans_x"], high_pass=.01, low_pass=.1,
        censoring=CensoringConfig(enabled=censoring, save_uncensored=save_uncensored,
            motion_censoring=MotionCensoringConfig(enabled=True)))
    result = run_denoising_pipeline(raw, output, config, {"fmriprep": derivative}, logging.getLogger("test"))
    images = list(output.rglob("*bold.nii.gz"))
    assert len(images) == n_images
    keep = np.arange(120) != 40 if censoring else np.ones(120, bool)
    primary = result["censored"][0] if censoring else result["denoised"][0]
    metadata = json.loads(primary.with_suffix("").with_suffix(".json").read_text())
    baseline = nib.load(primary.parent / metadata["BaselineImage"]).get_fdata()
    np.testing.assert_allclose(baseline, original[..., keep].mean(axis=-1))
    import jsonschema
    from pathlib import Path
    schema = json.loads((Path(__file__).parents[1] / "docs/contracts/cleaned-bold-1.0.0.schema.json").read_text())
    jsonschema.validate(metadata, schema)
    assert metadata["ContractVersion"] == "1.0.0"
    assert metadata["SignalScaling"] == "original_units"
    assert metadata["EstimatorSupport"] == "cleaned_signal"
    assert metadata["ExpandedConfounds"] == ["trans_x"]
    assert len(metadata["DenoisedImageSHA256"]) == 64
    if censoring:
        assert not any("desc-denoised" in item.name for item in images)
        mapping = pd.read_csv(primary.parent / metadata["SampleMask"], sep="\t")
        np.testing.assert_array_equal(mapping.keep, keep.astype(int))
        np.testing.assert_array_equal(mapping.time_seconds, np.arange(120) * 3)
        assert mapping.original_index.tolist() == list(range(120))
        if save_uncensored:
            full = nib.load(result["uncensored"][0]).get_fdata()
            np.testing.assert_array_equal(full[..., keep], nib.load(primary).get_fdata())
            assert np.isnan(full[..., ~keep]).all()
            optional = json.loads(result["uncensored"][0].with_suffix("").with_suffix(".json").read_text())
            jsonschema.validate(optional, schema)
            for key in ["MotionCensoring", "ExpandedConfounds", "BaselineImage", "TemporalProcessing", "SourceImageSHA256"]:
                assert optional[key] == metadata[key]


@pytest.mark.parametrize("filtered", [False, True])
def test_excluded_data_and_confounds_do_not_change_retained_cleaning(tmp_path, filtered):
    raw, derivative, source, confounds, values = fixture_dataset(tmp_path)
    keep = np.ones(120, bool)
    keep[[0, 40, 41, 119]] = False
    covariates = pd.read_csv(confounds, sep="\t")["trans_x"].to_numpy()[:, None]
    output_values = []
    baselines = []
    for spike in [0., 1.e7]:
        changed = values.copy()
        changed[..., ~keep] = spike
        changed_covariates = covariates.copy()
        changed_covariates[~keep] = spike
        nib.save(nib.Nifti1Image(changed, np.eye(4)), source)
        out = tmp_path / f"desc-clean{spike}_bold.nii.gz"
        denoise_image(source, confounds, [], .01 if filtered else None, .1 if filtered else None,
                      False, True, out, logging.getLogger("test"), t_r=3., sample_mask=keep,
                      preloaded_confounds=changed_covariates, preloaded_confound_names=["trans_x"])
        output_values.append(nib.load(out).get_fdata()[..., keep])
        metadata = json.loads(out.with_suffix("").with_suffix(".json").read_text())
        baselines.append(nib.load(out.parent / metadata["BaselineImage"]).get_fdata())
    np.testing.assert_allclose(output_values[0], output_values[1], atol=1.e-9, rtol=0)
    np.testing.assert_array_equal(baselines[0], baselines[1])


def test_linear_trend_uses_original_times_with_irregular_retained_samples(tmp_path):
    times = np.arange(30) * 3.
    values = (1000 + 3 * times)[None, None, None, :]
    source = tmp_path / "source_bold.nii.gz"
    nib.save(nib.Nifti1Image(values, np.eye(4)), source)
    keep = np.ones(30, bool)
    keep[[1, 2, 3, 8, 12, 13, 14, 19]] = False
    out = tmp_path / "desc-clean_bold.nii.gz"
    denoise_image(source, tmp_path / "absent.tsv", [], None, None, False, True, out,
                  logging.getLogger("test"), t_r=3., sample_mask=keep)
    cleaned = nib.load(out).get_fdata()[..., keep]
    np.testing.assert_allclose(cleaned, np.full(cleaned.shape, values[..., keep].mean()), atol=1.e-9)


def test_content_change_and_changed_cache_artifact_require_overwrite(tmp_path):
    _, _, source, confounds, values = fixture_dataset(tmp_path)
    out = tmp_path / "desc-clean_bold.nii.gz"
    kwargs = dict(img_path=source, confounds_path=confounds, confound_names=["trans_*"],
        high_pass=None, low_pass=None, zscore=False, detrend=False, output_path=out,
        logger=logging.getLogger("test"), t_r=3., overwrite=False)
    denoise_image(**kwargs)
    denoise_image(**kwargs)  # wildcard requests compare expanded columns consistently.
    nib.save(nib.Nifti1Image(values + 1, np.eye(4)), source)
    with pytest.raises(PreprocessingError, match="current input contents"):
        denoise_image(**kwargs)
    denoise_image(**{**kwargs, "overwrite": True})
    nib.save(nib.Nifti1Image(np.zeros(values.shape), np.eye(4)), out)
    with pytest.raises(PreprocessingError, match="artifact.*changed"):
        denoise_image(**kwargs)


def test_unsupported_gaussian_censoring_fails_explicitly(tmp_path):
    _, _, source, confounds, values = fixture_dataset(tmp_path)
    keep = np.ones(120, bool)
    keep[40] = False
    with pytest.raises(PreprocessingError, match="Gaussian temporal filtering with censoring is not supported"):
        denoise_image(source, confounds, [], None, None, False, False,
            tmp_path / "desc-clean_bold.nii.gz", logging.getLogger("test"), t_r=3., sample_mask=keep,
            temporal_filtering=TemporalFilteringConfig(enabled=True, sigma_seconds=12))


def test_standardization_is_declared_without_changing_baseline_units(tmp_path):
    _, _, source, confounds, values = fixture_dataset(tmp_path)
    out = tmp_path / "desc-clean_bold.nii.gz"
    denoise_image(source, confounds, [], None, None, True, False, out, logging.getLogger("test"), t_r=3.)
    metadata = json.loads(out.with_suffix("").with_suffix(".json").read_text())
    assert metadata["SignalScaling"] == "zscore_sample"
    np.testing.assert_allclose(nib.load(out.parent / metadata["BaselineImage"]).get_fdata(), values.mean(axis=-1))


def test_config_strategy_and_optional_export_survive_cli_strategy(tmp_path):
    from fmridenoiser.cli import create_parser
    from fmridenoiser.__main__ import _build_config
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps({"denoising_strategy": "minimal", "censoring": {"save_uncensored": True}}))
    args = create_parser().parse_args(["/data/bids", "/data/out", "participant", "--config", str(config_file)])
    configured = _build_config(args, logging.getLogger("test"))
    assert configured.confounds == ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z"]
    args = create_parser().parse_args(["/data/bids", "/data/out", "participant", "--config", str(config_file), "--strategy", "scrubbing5"])
    configured = _build_config(args, logging.getLogger("test"))
    assert configured.censoring.save_uncensored is True
    assert configured.censoring.motion_censoring.fd_threshold == .5


def test_documented_config_examples_load_and_validate():
    from pathlib import Path
    from fmridenoiser.cli import create_parser
    from fmridenoiser.__main__ import _build_config
    examples = Path(__file__).parents[1] / "examples"
    for example in ["censor_original_grid.yaml", "censor_bandpass.yaml"]:
        args = create_parser().parse_args(["/data/bids", "/data/out", "participant", "--config", str(examples / example)])
        config = _build_config(args, logging.getLogger("test"))
        config.validate()
        assert config.censoring.save_uncensored
        assert len(config.confounds) == 8


@pytest.mark.parametrize("filtered", [False, True])
def test_missing_retained_nuisance_uses_only_retained_values(tmp_path, filtered):
    from fmridenoiser.io.readers import load_confounds
    _, _, source, confounds_path, values = fixture_dataset(tmp_path)
    keep = np.ones(120, bool)
    keep[40] = False
    cleaned = []
    for excluded_value in [0., 1.e9]:
        nuisance = np.sin(np.arange(120) / 9)
        nuisance[0] = np.nan  # e.g., unavailable first-frame motion derivative.
        nuisance[40] = excluded_value
        pd.DataFrame({"motion_derivative": nuisance}).to_csv(confounds_path, sep="\t", index=False)
        # The public reader also supports an explicit keep mask without modifying read-only pandas arrays.
        loaded, _ = load_confounds(confounds_path, ["motion_derivative"], sample_mask=keep)
        assert loaded[0, 0] == pytest.approx(np.nanmean(nuisance[keep]))
        out = tmp_path / f"desc-nan{excluded_value}_bold.nii.gz"
        denoise_image(source, confounds_path, ["motion_derivative"],
            .01 if filtered else None, .1 if filtered else None, False, False,
            out, logging.getLogger("test"), t_r=3., sample_mask=keep)
        cleaned.append(nib.load(out).get_fdata()[..., keep])
        meta = json.loads(out.with_suffix("").with_suffix(".json").read_text())
        assert meta["TemporalProcessing"]["ConfoundRetainedImputedCounts"] == [1]
    np.testing.assert_allclose(cleaned[0], cleaned[1], rtol=0, atol=1.e-9)


def test_actual_orchestration_preserves_resolution_variants(tmp_path, monkeypatch):
    raw, derivative, source, confounds, values = fixture_dataset(tmp_path)
    first = source.with_name(source.name.replace("_desc-preproc", "_res-2_desc-preproc"))
    source.rename(first)
    source.with_suffix("").with_suffix(".json").rename(first.with_suffix("").with_suffix(".json"))
    second = first.with_name(first.name.replace("_res-2_", "_res-3_"))
    nib.save(nib.Nifti1Image(values + 1, np.eye(4)), second)
    second.with_suffix("").with_suffix(".json").write_text(first.with_suffix("").with_suffix(".json").read_text())
    monkeypatch.setattr("fmridenoiser.core.pipeline._generate_denoising_report", lambda **kwargs: None)
    config = DenoisingConfig(subject=["01"], tasks=["rest"],
        censoring=CensoringConfig(enabled=True, motion_censoring=MotionCensoringConfig(enabled=True)))
    outputs = run_denoising_pipeline(raw, tmp_path / "out", config, {"fmriprep": derivative}, logging.getLogger("test"))
    assert len(outputs["censored"]) == 2
    assert len(set(outputs["censored"])) == 2
    assert any("_res-2_" in item.name for item in outputs["censored"])
    assert any("_res-3_" in item.name for item in outputs["censored"])
    baseline_paths = []
    for output in outputs["censored"]:
        meta = json.loads(output.with_suffix("").with_suffix(".json").read_text())
        baseline_paths.append(output.parent / meta["BaselineImage"])
    assert len(set(baseline_paths)) == 2


def test_output_filename_keeps_acquisition_reconstruction_echo_and_unknown_entities(tmp_path):
    from fmridenoiser.core.pipeline import _extract_entities_from_path, _get_output_path
    source = tmp_path / "sub-01_ses-1_task-rest_acq-fast_rec-moco_dir-AP_run-2_echo-1_part-mag_space-MNI_res-2_custom-a_desc-preproc_bold.nii.gz"
    result = _get_output_path(tmp_path, _extract_entities_from_path(source), "denoised", "bold", ".nii.gz")
    for token in ["acq-fast", "rec-moco", "dir-AP", "echo-1", "part-mag", "res-2", "custom-a"]:
        assert token in result.name


def test_effective_filtered_nuisance_exports_original_grid_after_edge_censoring(tmp_path):
    _, _, source, confounds, _ = fixture_dataset(tmp_path)
    keep = np.ones(120, bool)
    keep[[0, 1, 40, 118, 119]] = False
    out = tmp_path / "desc-clean_bold.nii.gz"
    denoise_image(source, confounds, ["trans_x"], .01, .1, False, True, out,
                  logging.getLogger("test"), t_r=3., sample_mask=keep)
    metadata = json.loads(out.with_suffix("").with_suffix(".json").read_text())
    design_path = out.parent / metadata["RegressorsFile"]
    design = pd.read_csv(design_path, sep="\t")
    design_meta = json.loads(design_path.with_suffix(".json").read_text())
    assert len(design) == 120
    assert np.isnan(design.to_numpy()[~keep]).all()
    assert np.isfinite(design.to_numpy()[keep]).all()
    assert design_meta["OriginalIndices"] == list(range(120))
    assert design_meta["RetainedOriginalIndices"] == np.flatnonzero(keep).tolist()
    np.testing.assert_array_equal(design_meta["TimeSeconds"], np.arange(120) * 3.)
    assert "original_time_linear_drift" in design.columns
    assert design_meta["RegressorSources"]["fmridenoiser_generated"] == ["original_time_linear_drift"]
