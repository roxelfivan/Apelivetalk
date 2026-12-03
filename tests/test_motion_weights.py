from omegaconf import OmegaConf

from talkingportrait_mlx.errors import MissingWeightsError
from talkingportrait_mlx.motion.runtime_assets import ensure_runtime_assets


def test_missing_local_weights_do_not_download(monkeypatch, tmp_path):
    monkeypatch.delenv("TPM_ALLOW_WEIGHT_DOWNLOAD", raising=False)
    monkeypatch.setenv("TPM_CHECKPOINT_DIR", str(tmp_path / "empty"))
    infer = OmegaConf.create(
        {
            "models": {
                "landmark": {"model_path": "./checkpoints/liveportrait_mlx/landmark.npz"},
            }
        }
    )
    try:
        ensure_runtime_assets(infer, include_joyvasa=False)
    except MissingWeightsError as exc:
        assert "auto-download" in str(exc) or "missing" in str(exc).lower()
        return
    raise AssertionError("expected MissingWeightsError without downloading")
