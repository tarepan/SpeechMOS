## WV-MOS

MOS prediction system from the [WV-MOS upstream repository](https://github.com/AndreevP/wvmos).
The released checkpoint is archived at [Zenodo record 6201162](https://zenodo.org/records/6201162)
under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/).

We reimplement the inference model with SpeechMOS's existing wav2vec2-base encoder.
The upstream runtime uses Hugging Face Transformers; this integration uses only
`torch` and `torchaudio`.

- ***WV-MOS***: `WVMOS` (`wvmos` specifier)

The upstream source repository does not declare a source-code license. This integration
is an original inference reimplementation and does not copy upstream source code.
