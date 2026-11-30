"""Test the utmos22-strong model."""

import warnings

import torch
from torch import nn

from .model import UTMOS22Strong
from ..fairseq_alt import migrate_legacy_weight_norm_state_dict


def test_model_init():
    """Test the `UTMOS22Strong` instantiation."""

    # Preparation
    UTMOS22Strong()

    # Test
    assert True, "UTMOS22Strong is not properly instantiated."


def test_model_forward():
    """Test the `UTMOS22Strong` forward run."""

    # Preparation
    model = UTMOS22Strong()
    sr = 16000
    ipt = torch.tensor([1. for _ in range(int(sr * 0.5))]).unsqueeze(0)

    # Prerequesite Test
    assert ipt.size() == (1, 8000), "Prerequesites are not satisfied."

    # Test
    model(ipt, sr)
    assert True, "UTMOS22Strong is not properly forwarded."


def test_model_output_shape():
    """Test the `UTMOS22Strong` forward output shape."""

    # Preparation
    model = UTMOS22Strong()
    sr = 16000
    ipt = torch.tensor([1. for _ in range(int(sr * 0.5))]).unsqueeze(0)

    # Prerequesite Test
    assert ipt.size() == (1, 8000), "Prerequesites are not satisfied."

    # Test
    opt = model(ipt, sr)
    assert opt.size() == (1,), "UTMOS22Strong is not properly forwarded."


def test_model_init_without_deprecated_weight_norm():
    """Inference model construction must not use the deprecated weight_norm wrapper."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        UTMOS22Strong()

    assert not any(
        "weight_norm is deprecated" in str(warning.message)
        for warning in caught
    ), "Deprecated torch.nn.utils.weight_norm warning was emitted."


def test_legacy_weight_norm_checkpoint_is_migrated():
    """Old weight_g/weight_v checkpoints must load into the plain Conv1d module."""
    model = UTMOS22Strong()
    conv = model.wav2vec2.encoder.pos_conv[0]
    assert isinstance(conv, nn.Conv1d)

    prefix = "wav2vec2.encoder.pos_conv.0"
    weight = conv.weight.detach().clone()
    dim = 2
    # Old weight_norm keeps the kernel dimension and reduces the channel dims.
    norm_dims = tuple(d for d in range(weight.ndim) if d != dim)
    norm = weight.norm(p=2, dim=norm_dims, keepdim=True)

    legacy_state_dict = model.state_dict()
    legacy_state_dict.pop(f"{prefix}.weight")
    legacy_state_dict[f"{prefix}.weight_g"] = norm.detach().clone()
    legacy_state_dict[f"{prefix}.weight_v"] = weight.detach().clone()

    migrated = migrate_legacy_weight_norm_state_dict(legacy_state_dict)
    assert f"{prefix}.weight" in migrated
    assert f"{prefix}.weight_g" not in migrated
    assert f"{prefix}.weight_v" not in migrated
    assert torch.allclose(migrated[f"{prefix}.weight"], weight, atol=1e-6)

    loaded_model = UTMOS22Strong()
    loaded_model.load_state_dict(legacy_state_dict)
    loaded_weight = loaded_model.wav2vec2.encoder.pos_conv[0].weight
    assert torch.allclose(loaded_weight, weight, atol=1e-6)
