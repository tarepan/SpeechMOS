"""Test the wv-mos model."""

import torch

from .model import WVMOS, convert_wvmos_state_dict, load_wvmos_checkpoint


def test_wvmos_init():
    """Test `WVMOS` instantiation."""

    # Preparation
    WVMOS()

    # Test
    assert True, "WVMOS is not properly instantiated."


def test_wvmos_forward_output_shape():
    """Test the `WVMOS` forward output shape."""

    # Preparation
    model = WVMOS()
    model.eval()
    sr = 16000
    wave = torch.randn(1, sr)

    # Test
    with torch.no_grad():
        score = model(wave, sr)

    assert score.size() == (1,), "WVMOS output shape is incorrect."


def test_wvmos_checkpoint_keys_are_mapped():
    """Official Hugging Face/lightning keys are renamed to SpeechMOS keys."""

    state_dict = {
        "model.encoder.masked_spec_embed": torch.randn(768),
        "model.encoder.feature_extractor.conv_layers.0.conv.weight": torch.randn(512, 1, 10),
        "model.encoder.feature_extractor.conv_layers.0.layer_norm.weight": torch.randn(512),
        "model.encoder.feature_extractor.conv_layers.1.conv.weight": torch.randn(512, 512, 3),
        "model.encoder.feature_projection.layer_norm.bias": torch.randn(512),
        "model.encoder.feature_projection.projection.weight": torch.randn(768, 512),
        "model.encoder.encoder.pos_conv_embed.conv.bias": torch.randn(768),
        "model.encoder.encoder.pos_conv_embed.conv.weight_g": torch.randn(1, 1, 128),
        "model.encoder.encoder.pos_conv_embed.conv.weight_v": torch.randn(768, 48, 128),
        "model.encoder.encoder.layer_norm.weight": torch.randn(768),
        "model.encoder.encoder.layers.0.attention.q_proj.weight": torch.randn(768, 768),
        "model.encoder.encoder.layers.0.attention.k_proj.bias": torch.randn(768),
        "model.encoder.encoder.layers.0.layer_norm.weight": torch.randn(768),
        "model.encoder.encoder.layers.0.feed_forward.intermediate_dense.weight": torch.randn(3072, 768),
        "model.encoder.encoder.layers.0.feed_forward.output_dense.bias": torch.randn(768),
        "model.encoder.encoder.layers.0.final_layer_norm.weight": torch.randn(768),
        "model.dense.0.weight": torch.randn(128, 768),
        "model.dense.3.bias": torch.randn(1),
    }

    converted = convert_wvmos_state_dict(state_dict)

    expected_keys = {
        "wav2vec2.mask_emb",
        "wav2vec2.feature_extractor.conv_layers.0.0.weight",
        "wav2vec2.feature_extractor.conv_layers.0.2.weight",
        "wav2vec2.feature_extractor.conv_layers.1.0.weight",
        "wav2vec2.layer_norm.bias",
        "wav2vec2.post_extract_proj.weight",
        "wav2vec2.encoder.pos_conv.0.bias",
        "wav2vec2.encoder.pos_conv.0.weight_g",
        "wav2vec2.encoder.pos_conv.0.weight_v",
        "wav2vec2.encoder.layer_norm.weight",
        "wav2vec2.encoder.layers.0.self_attn.q_proj.weight",
        "wav2vec2.encoder.layers.0.self_attn.k_proj.bias",
        "wav2vec2.encoder.layers.0.self_attn_layer_norm.weight",
        "wav2vec2.encoder.layers.0.fc1.weight",
        "wav2vec2.encoder.layers.0.fc2.bias",
        "wav2vec2.encoder.layers.0.final_layer_norm.weight",
        "dense.0.weight",
        "dense.3.bias",
    }
    assert set(converted) == expected_keys
    assert converted["wav2vec2.mask_emb"] is state_dict["model.encoder.masked_spec_embed"]
    assert converted["dense.0.weight"] is state_dict["model.dense.0.weight"]


def test_wvmos_legacy_pos_conv_can_be_folded():
    """Legacy weight_norm parameters can be folded for plain Conv1d targets."""

    weight_g = torch.randn(1, 1, 128)
    weight_v = torch.randn(768, 48, 128)
    state_dict = {
        "model.encoder.encoder.pos_conv_embed.conv.weight_g": weight_g,
        "model.encoder.encoder.pos_conv_embed.conv.weight_v": weight_v,
    }

    converted = convert_wvmos_state_dict(state_dict, fold_positional_weight_norm=True)

    base_key = "wav2vec2.encoder.pos_conv.0"
    expected_weight = weight_g * weight_v / weight_v.norm(p=2, dim=(0, 1), keepdim=True)
    assert torch.allclose(converted[f"{base_key}.weight"], expected_weight)
    assert f"{base_key}.weight_g" not in converted
    assert f"{base_key}.weight_v" not in converted


def test_load_wvmos_checkpoint_extracts_state_dict(tmp_path):
    """Plain checkpoint dictionaries are unwrapped without a Lightning dependency."""

    checkpoint_path = tmp_path / "wvmos-test.ckpt"
    state_dict = {"dense.0.weight": torch.randn(128, 768)}
    torch.save({"state_dict": state_dict, "epoch": 1}, checkpoint_path)

    loaded = load_wvmos_checkpoint(str(checkpoint_path))

    assert loaded.keys() == state_dict.keys()
    assert torch.equal(loaded["dense.0.weight"], state_dict["dense.0.weight"])
