import json

import nibabel as nib
import numpy as np

from fmridenoiser.config.defaults import CensoringConfig, DenoisingConfig, MotionCensoringConfig
from fmridenoiser.core.pipeline import _save_censoring_sidecar, _write_uncensored_sidecar
from fmridenoiser.preprocessing.censoring import TemporalCensor


def test_censor_mapping_round_trip_preserves_original_times(tmp_path):
    config = CensoringConfig(
        enabled=True,
        drop_initial_volumes=1,
        motion_censoring=MotionCensoringConfig(enabled=False),
    )
    censor = TemporalCensor(config, n_volumes=4, tr=3.0)
    censor.apply_initial_drop()
    censor.mask[2] = False
    censor.censoring_log[2] = ["motion_fd>0.5mm"]
    summary = censor.get_summary()

    source = tmp_path / "source_bold.nii.gz"
    censored = tmp_path / "sub-01_desc-censored_bold.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((1, 1, 1, 4)), np.eye(4)), source)
    nib.save(censor.apply_to_image(nib.load(source)), censored)
    mapping_path = _save_censoring_sidecar(censored, summary, DenoisingConfig(censoring=config), source, 3.0)
    uncensored = tmp_path / "sub-01_desc-uncensored_bold.nii.gz"
    nib.save(nib.load(source), uncensored)
    _write_uncensored_sidecar(uncensored, mapping_path, source, 3.0)

    mapping = np.genfromtxt(mapping_path, delimiter="\t", names=True, dtype=None, encoding="utf-8")
    assert mapping["original_index"].tolist() == [0, 1, 2, 3]
    assert mapping["time_seconds"].tolist() == [0.0, 3.0, 6.0, 9.0]
    assert mapping["keep"].tolist() == [0, 1, 0, 1]
    with mapping_path.with_suffix(".json").open() as stream:
        assert json.load(stream)["OriginalVolumes"] == 4
