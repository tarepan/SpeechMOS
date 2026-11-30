"""WV-MOS inference model."""

import contextlib
import importlib.util
import os
import re
import sys
import types
from typing import Optional

import torch
from torch import nn, Tensor
import torchaudio # pyright: ignore [reportMissingTypeStubs]

from ..utmos22.fairseq_alt import Wav2Vec2Model


def _map_wvmos_key(key: str) -> Optional[str]:
    """Map an official Hugging Face/lightning checkpoint key to SpeechMOS names."""

    if key.startswith("model."):
        key = key[len("model."):]

    if key == "encoder.masked_spec_embed":
        return "wav2vec2.mask_emb"

    prefixes = (
        ("encoder.feature_extractor.conv_layers.", "wav2vec2.feature_extractor.conv_layers."),
        ("encoder.feature_projection.layer_norm.", "wav2vec2.layer_norm."),
        ("encoder.feature_projection.projection.", "wav2vec2.post_extract_proj."),
        ("encoder.encoder.pos_conv_embed.conv.", "wav2vec2.encoder.pos_conv.0."),
        ("encoder.encoder.layer_norm.", "wav2vec2.encoder.layer_norm."),
        ("encoder.encoder.layers.", "wav2vec2.encoder.layers."),
        ("dense.", "dense."),
    )

    mapped: Optional[str] = None
    for old_prefix, new_prefix in prefixes:
        if key.startswith(old_prefix):
            mapped = new_prefix + key[len(old_prefix):]
            break

    if mapped is None:
        return None

    if mapped.startswith("wav2vec2.feature_extractor.conv_layers."):
        mapped = re.sub(
            r"^(wav2vec2\.feature_extractor\.conv_layers\.\d+)\.conv\.",
            r"\1.0.",
            mapped,
        )
        mapped = re.sub(
            r"^(wav2vec2\.feature_extractor\.conv_layers\.\d+)\.layer_norm\.",
            r"\1.2.",
            mapped,
        )

    mapped = mapped.replace(".attention.", ".self_attn.")
    mapped = mapped.replace(".feed_forward.intermediate_dense.", ".fc1.")
    mapped = mapped.replace(".feed_forward.output_dense.", ".fc2.")
    if re.match(r"^wav2vec2\.encoder\.layers\.\d+\.layer_norm\.", mapped):
        mapped = mapped.replace(".layer_norm.", ".self_attn_layer_norm.", 1)

    return mapped


def _fold_positional_weight_norm(state_dict: dict) -> None:
    """Fold legacy weight_norm parameters into a plain positional Conv1d weight."""

    base_key = "wav2vec2.encoder.pos_conv.0"
    weight_g_key = f"{base_key}.weight_g"
    weight_v_key = f"{base_key}.weight_v"
    weight_key = f"{base_key}.weight"

    if weight_g_key in state_dict and weight_v_key in state_dict and weight_key not in state_dict:
        weight_g = state_dict[weight_g_key]
        weight_v = state_dict[weight_v_key]
        norm_dims = tuple(axis for axis in range(weight_v.ndim) if axis != 2)
        norm = weight_v.norm(p=2, dim=norm_dims, keepdim=True)
        state_dict[weight_key] = weight_g * weight_v / norm
        del state_dict[weight_g_key]
        del state_dict[weight_v_key]


@contextlib.contextmanager
def _stub_missing_checkpoint_modules():
    """Allow deserializing the released Lightning checkpoint without installing Lightning."""

    prefixes = {"pytorch_lightning", "torchmetrics", "lightning", "lightning_fabric"}

    class _Dummy:
        def __init__(self, *args, **kwargs):
            pass

        def __setstate__(self, state):
            if isinstance(state, dict):
                self.__dict__.update(state)

    class _DummyModule(types.ModuleType):
        def __getattr__(self, name):
            return _Dummy

    class _StubFinder:
        def find_spec(self, name, path, target=None):
            if name.split(".")[0] in prefixes:
                return importlib.util.spec_from_loader(name, loader=self)

        def create_module(self, spec):
            return _DummyModule(spec.name)

        def exec_module(self, module):
            pass

    finder = _StubFinder()
    sys.meta_path.insert(0, finder)
    try:
        yield
    finally:
        sys.meta_path.remove(finder)
        for name in list(sys.modules):
            if name.split(".")[0] in prefixes:
                del sys.modules[name]


def load_wvmos_checkpoint(path: str) -> dict:
    """Load a released WV-MOS checkpoint and return its plain ``state_dict``."""

    with _stub_missing_checkpoint_modules():
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    if isinstance(checkpoint, dict) and isinstance(checkpoint.get("state_dict"), dict):
        return checkpoint["state_dict"]
    return checkpoint


def download_wvmos_checkpoint(url: str, progress: bool = True) -> dict:
    """Download the released WV-MOS checkpoint into the torch hub cache and load it."""

    model_dir = os.path.join(torch.hub.get_dir(), "checkpoints")
    os.makedirs(model_dir, exist_ok=True)
    cached_file = os.path.join(model_dir, "wvmos.ckpt")

    if not os.path.exists(cached_file):
        torch.hub.download_url_to_file(url, cached_file, progress=progress)

    return load_wvmos_checkpoint(cached_file)


def convert_wvmos_state_dict(
    state_dict: dict,
    model: Optional[nn.Module] = None,
    fold_positional_weight_norm: Optional[bool] = None,
) -> dict:
    """Convert a released WV-MOS checkpoint to the SpeechMOS module naming.

    The released checkpoint stores Hugging Face ``wav2vec2-base`` keys and a
    frame-wise regression head. The encoder is the same wav2vec2-base
    architecture already used by UTMOS22 strong, so only key renaming is
    required on branches that still wrap the positional convolution with
    weight_norm. When the target model uses a plain convolution, the legacy
    ``weight_g``/``weight_v`` pair is folded into ``weight``.
    """

    if isinstance(state_dict, dict) and isinstance(state_dict.get("state_dict"), dict):
        state_dict = state_dict["state_dict"]

    converted = {}
    for key, value in state_dict.items():
        mapped_key = _map_wvmos_key(key)
        if mapped_key is None:
            raise ValueError(f"Unsupported WV-MOS checkpoint key: {key}")
        converted[mapped_key] = value

    if fold_positional_weight_norm is None and model is not None:
        pos_conv = model.wav2vec2.encoder.pos_conv[0]
        fold_positional_weight_norm = not hasattr(pos_conv, "weight_g")

    if fold_positional_weight_norm:
        _fold_positional_weight_norm(converted)

    return converted


class WVMOS(nn.Module):
    """WV-MOS inference model: wav2vec2-base encoder plus frame-wise MOS head."""

    def __init__(self):
        """Init."""

        super().__init__() # pyright: ignore [reportUnknownMemberType]

        self.wav2vec2 = Wav2Vec2Model()
        self.dense = nn.Sequential(
            nn.Linear(768, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
        )

    def forward(self, wave: Tensor, sr: int) -> Tensor: # pylint: disable=invalid-name
        """wave-to-score :: (B, T) -> (B,) """

        # Resampling :: (B, T) -> (B, T)
        wave = torchaudio.functional.resample(wave, orig_freq=sr, new_freq=16000)

        # Wav2Vec2Processor normalizes each utterance to zero mean and unit variance.
        wave = wave - wave.mean(dim=-1, keepdim=True)
        wave = wave / torch.sqrt(wave.var(dim=-1, keepdim=True, unbiased=False) + 1e-7)

        # Feature extraction :: (B, T) -> (B, Frame, Feat)
        features = self.wav2vec2(wave)

        # Frame-scale score :: (B, Frame, Feat) -> (B, Frame, 1)
        frame_score = self.dense(features)

        # Utterance-scale score :: (B, Frame, 1) -> (B,)
        return frame_score.mean(dim=1).squeeze(1)
