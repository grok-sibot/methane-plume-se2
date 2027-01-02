"""Read HF_TOKEN from Colab secrets or the environment. Never print the token."""
from __future__ import annotations

import os


def read_hf_token():
    """Return a token or None. The value is never printed by this module."""
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok
    try:
        from google.colab import userdata  # type: ignore
        tok = userdata.get("HF_TOKEN")
        return tok or None
    except Exception:
        return None


def login_if_needed(required=False):
    tok = read_hf_token()
    if not tok:
        if required:
            raise RuntimeError("HF_TOKEN is required for this step and was not found in Colab secrets or the environment")
        return False
    from huggingface_hub import login
    login(token=tok, add_to_git_credential=False)
    return True
