import torch


_IMPORT_ERROR: ImportError | None = None

try:
    from vllm.vllm_flash_attn import (
        fa_version_unsupported_reason,
        flash_attn_varlen_func as _flash_attn_varlen_func,
    )
except ImportError as vllm_error:
    try:
        from vllm_flash_attn import (
            fa_version_unsupported_reason,
            flash_attn_varlen_func as _flash_attn_varlen_func,
        )
    except ImportError as standalone_error:
        _flash_attn_varlen_func = None
        fa_version_unsupported_reason = None
        _IMPORT_ERROR = ImportError(
            "vLLM FlashAttention is unavailable. Install a compatible vLLM "
            "build that provides vllm.vllm_flash_attn._vllm_fa2_C. "
            f"The vLLM import failed with: {vllm_error}"
        )
        _IMPORT_ERROR.__cause__ = standalone_error


def validate_vllm_flash_attn(device: int | torch.device | None = None):
    if _flash_attn_varlen_func is None:
        raise _IMPORT_ERROR
    if not torch.cuda.is_available():
        raise RuntimeError("vLLM FlashAttention requires CUDA")
    if device is not None:
        device_index = (
            device if isinstance(device, int) else torch.device(device).index
        )
        if device_index is not None and torch.cuda.current_device() != device_index:
            raise RuntimeError(
                "validate_vllm_flash_attn must run on the current device"
            )
    reason = fa_version_unsupported_reason(2)
    if reason is not None:
        raise RuntimeError(f"vLLM FlashAttention 2 is unavailable: {reason}")


def vllm_flash_attn_varlen_func(*args, **kwargs):
    if _flash_attn_varlen_func is None:
        raise _IMPORT_ERROR
    requested_version = kwargs.setdefault("fa_version", 2)
    if requested_version != 2:
        raise ValueError("nano-vLLM currently supports only vLLM FlashAttention 2")
    return _flash_attn_varlen_func(*args, **kwargs)
