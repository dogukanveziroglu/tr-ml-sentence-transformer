#!/usr/bin/env python
"""
Sıralı fine-tuning pipeline çalıştırıcısı.

Çalıştırma:
  python run_all.py --config configs/default.yaml --steps all
  python run_all.py --config configs/default.yaml --steps download,translate,merge,localqa,stage1,stage2,compare
  python run_all.py --config configs/default.yaml --steps all --force

Notlar:
- Script, aynı klasörde duran şu dosyaları çağırır:
  config.py, download_arxiv.py, translate_en_tr.py, merge_datasets.py,
  gen_qa_from_arxiv.py, stage1.py, stage2.py, compare_models.py
- Her adımın beklenen çıktı yolu config.yaml içinden okunur.
- Çıktı varsa adım atlanır; --force ile tekrar koşturulur.
"""

from __future__ import annotations
import argparse
import subprocess
import sys
import os
from pathlib import Path
import yaml

DEFAULT_STEPS = ["download", "translate", "merge", "localqa", "stage1", "stage2", "compare"]

def load_cfg(cfg_path: str) -> dict:
    with open(cfg_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    # relative path'leri çalışma dizinine göre çöz
    root = Path(cfg_path).parent.parent  # configs/.. → proje kökü varsayımı
    def resolve(p):
        if p is None:
            return None
        pp = Path(p)
        return str(pp if pp.is_absolute() else (root / pp).resolve())
    # veri yollarını normalize et
    for k, v in list(raw.get("data", {}).items()):
        if isinstance(v, str):
            raw["data"][k] = resolve(v)
    # eğitim yollarını normalize et
    if "training" in raw:
        t = raw["training"]
        if isinstance(t.get("output_dir"), str):
            t["output_dir"] = resolve(t["output_dir"])
        if "stage2" in t:
            if isinstance(t["stage2"].get("input_dir"), str):
                t["stage2"]["input_dir"] = resolve(t["stage2"]["input_dir"])
            if isinstance(t["stage2"].get("output_dir"), str):
                t["stage2"]["output_dir"] = resolve(t["stage2"]["output_dir"])
    return raw

def exists_any(paths) -> bool:
    for p in paths:
        if not p:
            continue
        if Path(p).exists():
            return True
    return False

def run_step(py_file: str, args_list: list[str]) -> None:
    cmd = [sys.executable, py_file] + args_list
    print(f"\n$ {' '.join(cmd)}")
    completed = subprocess.run(cmd)
    if completed.returncode != 0:
        raise SystemExit(f"Adım hata ile bitti: {py_file} (exit={completed.returncode})")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--steps", default="all",
                    help="download,translate,merge,localqa,stage1,stage2,compare veya 'all'")
    ap.add_argument("--force", action="store_true", help="Çıktı olsa da adımı yeniden çalıştır")
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    steps = (DEFAULT_STEPS if args.steps == "all"
             else [s.strip().lower() for s in args.steps.split(",") if s.strip()])

    # beklenen çıktılar (varsa adımı atlamak için)
    expected_outputs = {
        "download": [cfg["data"].get("ml_en_raw_dir")],
        "translate": [cfg["data"].get("tr_ml_raw_dir")],
        "merge": [cfg["data"].get("combined_tr_ml_dir")],
        "localqa": [cfg["data"].get("tr_ml_local_dir")],
        "stage1": [cfg["training"].get("output_dir")],
        "stage2": [cfg["training"]["stage2"].get("output_dir") if cfg.get("training") and cfg["training"].get("stage2") else None],
        "compare": [],  # sadece rapor çıktısı; her zaman çalışabilir
    }

    # çağrılacak python dosyaları (aynı klasörde bulunmalı)
    scripts = {
        "download": "download_arxiv.py",
        "translate": "translate_en_tr.py",
        "merge": "merge_datasets.py",
        "localqa": "gen_qa_from_arxiv.py",
        "stage1": "stage1.py",
        "stage2": "stage2.py",
        "compare": "compare_models.py",
    }

    # çalışma dizini (bu dosyanın olduğu yer)
    cwd = Path(__file__).resolve().parent
    os.chdir(cwd)

    for step in steps:
        if step not in scripts:
            print(f"Uyarı: bilinmeyen adım atlandı: {step}")
            continue

        py_file = cwd / scripts[step]
        if not py_file.exists():
            raise SystemExit(f"Gerekli script bulunamadı: {py_file.name}")

        outs = expected_outputs.get(step, [])
        if outs and exists_any(outs) and not args.force:
            print(f"\n=== {step} → çıktı mevcut, atlanıyor (skip). --force ile zorlayabilirsin.")
            print(f"Mevcut çıktılar: {outs}")
            continue

        print(f"\n=== {step} başlıyor ===")
        extra = []
        # bu scriptler --config kabul ediyor. compare_models.py de aynı şekilde.
        extra = ["--config", args.config]
        run_step(str(py_file), extra)
        print(f"=== {step} tamamlandı ===")

    print("\nTüm istenen adımlar tamamlandı.")

if __name__ == "__main__":
    main()
