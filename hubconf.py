"""torch.hub configuration."""

dependencies = ["torch", "torchaudio"]

import torch                                             # pylint: disable=wrong-import-position

from speechmos.utmos22.strong.model import UTMOS22Strong # pylint: disable=wrong-import-position
from speechmos.wvmos.model import WVMOS, convert_wvmos_state_dict, download_wvmos_checkpoint # pylint: disable=wrong-import-position


URLS = {
    "utmos22_strong": "https://github.com/tarepan/SpeechMOS/releases/download/v1.0.0/utmos22_strong_step7459_v1.pt",
    "wvmos": "https://zenodo.org/records/6201162/files/wav2vec2.ckpt?download=1",
}
# [Origin]
# "utmos22_strong" is derived from official sarulab-speech/UTMOS22 'UTMOS strong learner' checkpoint, under MIT lisence (Copyright 2022 Saruwatari&Koyama laboratory, The University of Tokyo, https://github.com/sarulab-speech/UTMOS22/blob/master/LICENSE).
# Weight transfer code is in my fork (`/demo/utmos_strong_alt`).
# "wvmos" is an inference reimplementation of https://github.com/AndreevP/wvmos. The released checkpoint is archived at https://zenodo.org/records/6201162 under CC-BY-4.0.


def utmos22_strong(progress: bool = True, pretrained: bool = True) -> UTMOS22Strong:
    """
    `UTMOS strong learner` speech naturalness MOS predictor.

    Args:
        progress - Whether to show model checkpoint load progress
    """

    # Init
    model = UTMOS22Strong()

    # Pretrained weights
    if pretrained:
        state_dict = torch.hub.load_state_dict_from_url(url=URLS["utmos22_strong"], map_location="cpu", progress=progress)
        model.load_state_dict(state_dict)

    # Mode
    model.eval()

    return model


def wvmos(progress: bool = True, pretrained: bool = True) -> WVMOS:
    """
    `WV-MOS` speech quality MOS predictor.

    Args:
        progress - Whether to show model checkpoint load progress
    """

    # Init
    model = WVMOS()

    # Pretrained weights
    if pretrained:
        state_dict = download_wvmos_checkpoint(URLS["wvmos"], progress=progress)
        state_dict = convert_wvmos_state_dict(state_dict, model=model)
        model.load_state_dict(state_dict)

    # Mode
    model.eval()

    return model
