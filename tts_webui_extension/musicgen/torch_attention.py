"""Run audiocraft on PyTorch's own attention when xformers cannot be used.

audiocraft's `StreamingMultiheadAttention` calls `_verify_xformers_memory_efficient_compat()` whenever a checkpoint says
`memory_efficient`, and `load_lm_model` then switches the backend to "xformers". On machines where `xformers.ops` does not
import (xformers needs `mslk`, which can be an empty placeholder), every model fails to build with "xformers is not installed".
audiocraft already has a "torch" backend (F.scaled_dot_product_attention) with the same weights layout, so when the xformers ops
really fail to import we turn the check into a no-op and keep the backend on "torch". A machine where xformers works is untouched.
"""


def use_torch_attention_if_xformers_missing() -> bool:
    """Returns True when the torch backend was forced."""
    try:
        from xformers.ops import memory_efficient_attention, LowerTriangularMask  # noqa: F401

        return False
    except Exception:  # ImportError, or an OSError from a broken binary
        pass

    import audiocraft.modules.transformer as transformer

    if getattr(transformer, "_tts_webui_torch_attention", False):
        return True
    transformer._verify_xformers_memory_efficient_compat = lambda: None
    transformer.set_efficient_attention_backend = lambda backend="torch": setattr(
        transformer, "_efficient_attention_backend", "torch"
    )
    transformer._efficient_attention_backend = "torch"

    # `_get_mask` still does `from xformers.ops import LowerTriangularMask` and only needs a non-None marker: the torch backend
    # turns "mask is not None" into `is_causal=True`. Give it one when xformers.ops lacks the class.
    try:
        import xformers.ops as xops

        if not hasattr(xops, "LowerTriangularMask"):

            class LowerTriangularMask:  # marker only, never applied as a bias
                pass

            xops.LowerTriangularMask = LowerTriangularMask
    except Exception:
        pass
    transformer._tts_webui_torch_attention = True
    print("NOTICE: xformers is not usable here; audiocraft uses PyTorch attention (scaled_dot_product_attention).")
    return True
