"""Safe loading of LightGBM text models.

A LightGBM text model stores the size of every tree in bytes. When Git (core.autocrlf on Windows) or an editor turns
its line endings into CRLF, those sizes are wrong; LightGBM then raises inside its parallel loader, which ends the
whole Python process instead of raising an exception. Always load models with ``load_booster``.
"""

from __future__ import annotations

from pathlib import Path


def load_booster(path: str | Path):
    """The LightGBM booster stored at ``path``, whatever its line endings."""
    import lightgbm as lgb

    text = Path(path).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
    if not text.startswith("tree") or "end of trees" not in text:
        raise ValueError(f"{path} is not a complete LightGBM model")  # LightGBM itself would end the process
    return lgb.Booster(model_str=text)
