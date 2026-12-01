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
