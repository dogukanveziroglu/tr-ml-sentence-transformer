from __future__ import annotations
from types import SimpleNamespace
from pathlib import Path
import yaml, os

def _to_ns(obj):
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_ns(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_ns(v) for v in obj]
    return obj

def load_config(path: str | os.PathLike) -> SimpleNamespace:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    cfg = _to_ns(raw)

    root = path.parent.parent  # configs/.. → proje kökü
    def resolve(p: str | None) -> str | None:
        if p is None: return None
        pp = Path(p)
        return str(pp if pp.is_absolute() else (root / pp).resolve())

    # data yolları normalize
    for k, v in vars(cfg.data).items():
        if isinstance(v, str):
            setattr(cfg.data, k, resolve(v))
    # train yolları
    cfg.training.output_dir = resolve(cfg.training.output_dir)
    cfg.training.stage2.input_dir = resolve(cfg.training.stage2.input_dir)
    cfg.training.stage2.output_dir = resolve(cfg.training.stage2.output_dir)
    return cfg
