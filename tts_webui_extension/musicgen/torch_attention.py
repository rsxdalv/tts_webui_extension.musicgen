"""Run audiocraft without a usable xformers, on PyTorch's scaled_dot_product_attention.

Where `xformers.ops` does not import fully (it needs `mslk`, which can be an empty placeholder), every audiocraft model fails to
build with "xformers is not installed". audiocraft's own "torch" backend is not a full substitute: it turns ANY attention mask into
plain causal attention, which silently breaks MAGNeT (its later stages use a non-causal, local mask). So audiocraft keeps its
xformers code path here, and only the few xformers functions it calls are supplied by PyTorch, mask included.
A machine where xformers works is untouched.
"""


def use_torch_attention_if_xformers_missing() -> bool:
    """Returns True when the PyTorch stand-ins were put in."""
    try:
        from xformers.ops import memory_efficient_attention, LowerTriangularMask  # noqa: F401

        return False
    except Exception:  # ImportError, or an OSError from a broken binary
        pass

    import types

    import torch
    import xformers.ops as xops
    import audiocraft.modules.transformer as transformer

    if getattr(transformer, "_tts_webui_torch_attention", False):
        return True

    class LowerTriangularMask:
        """Stands for "causal", as xformers' class of the same name does."""

    def memory_efficient_attention(q, k, v, attn_mask=None, p=0.0):
        # xformers' layout is (batch, time, heads, dim); a tensor mask is an additive bias, as in PyTorch.
        q, k, v = (x.transpose(1, 2) for x in (q, k, v))
        causal = isinstance(attn_mask, LowerTriangularMask)
        out = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=None if causal else attn_mask, is_causal=causal, dropout_p=p
        )
        return out.transpose(1, 2)

    xops.LowerTriangularMask = LowerTriangularMask  # audiocraft imports it from there when it builds a mask
    transformer.ops = types.SimpleNamespace(memory_efficient_attention=memory_efficient_attention, unbind=torch.unbind)
    transformer._verify_xformers_memory_efficient_compat = lambda: None
    transformer._tts_webui_torch_attention = True
    print("NOTICE: xformers is not usable here; audiocraft attention runs on PyTorch (scaled_dot_product_attention).")
    return True
