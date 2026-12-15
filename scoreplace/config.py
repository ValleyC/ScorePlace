"""Locate packaged flow templates and the study configuration."""

import json
import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if not (_ROOT / "flows").is_dir():
    _ROOT = _ROOT.parent

FLOWS = _ROOT / "flows"
_CONFIG = Path(os.environ.get("SCOREPLACE_CONFIG", _ROOT / "configs" / "study.json"))
STUDY = json.loads(_CONFIG.read_text(encoding="utf-8"))
TRAINING = STUDY["training"]
EVALUATION = STUDY["evaluation"]
