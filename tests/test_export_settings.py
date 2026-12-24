"""Per-adapter overrides in configs/export.yaml (base model, repetition penalty)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def test_export_settings_per_model_overrides():
    from namerec.export.settings import ExportSettings

    default = ExportSettings(tag="large_full")
    big = ExportSettings(tag="kaggle_1p5b_large")
    assert default.mcfg["base"] == "Qwen/Qwen2.5-Coder-0.5B-Instruct"
    assert big.mcfg["base"] == "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    assert big.mcfg["max_code_tokens"] == default.mcfg["max_code_tokens"]  # rest of model: unchanged
    assert big.data_paths.dataset == default.data_paths.dataset            # same benchmark data
    assert str(big.adapter).endswith("models/kaggle_1p5b_large/adapter")
    assert default.repetition_penalty == 1.05
    assert big.repetition_penalty == 1.1
