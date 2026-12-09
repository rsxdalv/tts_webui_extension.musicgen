# Musicgen extension for TTS WebUI

License - the source code within this repository is licensed under the MIT license.

MusicGen generates music from text, optionally following a melody, with Facebook's Audiocraft models (and AudioGen for sound effects). It was split out of [tts_webui_extension.audiocraft](https://github.com/rsxdalv/tts_webui_extension.audiocraft), so Musicgen runs in its own process and has its own page. The models are Facebook's [Audiocraft](https://github.com/facebookresearch/audiocraft) (https://github.com/facebookresearch/audiocraft/blob/main/docs/MUSICGEN.md).

## Features

- Generate music from text descriptions
- Melody conditioning
- Small, Medium and Large models, stereo and melody variants, and AudioGen
- Multi-band diffusion for higher quality output

## Pages

- The Gradio tab (`musicgen_tab.py`, API name `/musicgen`).
- A React page in the page format, shipped as package data in `tts_webui_extension/musicgen/ui/` (the source is `ui-src/page.tsx`), shown as the engine page's Bundled view.

## Safetensors checkpoints

audiocraft reads its checkpoints (`state_dict.bin`, `compression_state_dict.bin`) with `torch.load`, i.e. through pickle. This extension prefers a safetensors copy of the same weights: when a model is loaded it first looks for `rsxdalv/<model>-safetensors` (e.g. `rsxdalv/musicgen-small-safetensors` for `facebook/musicgen-small`) and rebuilds exactly the object audiocraft expects from `*.safetensors` + `*.json` (the training config), without unpickling. If that repo is missing or unreachable, or the files are damaged, audiocraft's normal `.bin` loading runs, so offline use and local checkpoints keep working. Set `TTS_WEBUI_DISABLE_SAFETENSORS=1` to skip safetensors. The repo names are constants in `tts_webui_extension/musicgen/safetensors_loading.py`.

Convert (and optionally publish) a model, any audiocraft repo id works:

```bash
python scripts/convert_to_safetensors.py facebook/musicgen-small facebook/audiogen-medium            # writes ./converted/, uploads nothing
HF_TOKEN=hf_... python scripts/convert_to_safetensors.py facebook/musicgen-small --upload auto      # also uploads to rsxdalv/musicgen-small-safetensors
python scripts/verify_generation.py facebook/musicgen-small                                         # same seed, same audio from both paths
```

The converter checks that every tensor is bit-identical after reloading. The weights keep their original licence (CC-BY-NC-4.0, non-commercial) and the generated README says so. Tests: `pytest tests`.
