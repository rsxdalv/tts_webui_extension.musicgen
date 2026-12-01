import gradio as gr
from .musicgen_tab import musicgen_tab


def ui():
    musicgen_tab()


def extension__tts_generation_webui():
    ui()

    return {
        "package_name": "tts_webui_extension.musicgen",
        "name": "Musicgen",
        "requirements": "git+https://github.com/rsxdalv/tts_webui_extension.musicgen@main",
        "description": "MusicGen generates music from text, optionally following a melody, with Facebook's Audiocraft models (and AudioGen for sound effects)",
        "extension_type": "interface",
        "extension_class": "audio-music-generation",
        "author": "Facebook",
        "extension_author": "rsxdalv",
        "license": "MIT",
        "website": "https://github.com/facebookresearch/audiocraft",
        "extension_website": "https://github.com/rsxdalv/tts_webui_extension.musicgen",
        "extension_platform_version": "0.0.1",
    }


if __name__ == "__main__":
    if "demo" in locals():
        demo.close()  # type: ignore
    with gr.Blocks() as demo:
        ui()

    demo.launch(
        server_port=7771,
    )
