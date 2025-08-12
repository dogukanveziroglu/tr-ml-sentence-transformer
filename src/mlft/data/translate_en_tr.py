#!/usr/bin/env python
from pathlib import Path
import argparse
from datasets import (load_from_disk, Dataset, Features, Value, concatenate_datasets)
from transformers import MarianMTModel, MarianTokenizer, pipeline
from tqdm.auto import tqdm
from src.mlft.config import load_config

def run(cfg_path: str):
    cfg = load_config(cfg_path)
    SRC_DIR = Path(cfg.data.ml_en_raw_dir)
    OUT_DIR = Path(cfg.data.tr_ml_raw_dir); OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("🔧  Marian (en→tr) yükleniyor…")
    MODEL_ID = cfg.translation.model_id
    tok = MarianTokenizer.from_pretrained(MODEL_ID)
    mdl = MarianMTModel.from_pretrained(MODEL_ID, device_map="auto")

    translate = pipeline(
        "translation",
        model=mdl,
        tokenizer=tok,
        batch_size=cfg.translation.batch_size,
        max_length=cfg.translation.max_length,
        truncation=True
    )

    ds_en = load_from_disk(str(SRC_DIR))
    total = len(ds_en)
    print(f"Yüklendi: {total:,} İngilizce paragraf")

    features = Features({"paragraph": Value("string")})
    parts    = []
    pbar = tqdm(total=total, desc="🌐  Çeviri", miniters=1, dynamic_ncols=True)

    shard_size = cfg.translation.shard_size
    bs = cfg.translation.batch_size
    for start in range(0, total, shard_size):
        end   = min(start + shard_size, total)
        chunk = ds_en[start:end]["paragraph_en"]
        out = []
        for i in range(0, len(chunk), bs):
            tr = [o["translation_text"] for o in translate(chunk[i:i+bs])]
            out.extend(tr)
            pbar.update(len(tr))
        parts.append(Dataset.from_dict({"paragraph": out}, features=features))
    pbar.close()

    print("\nBirleştiriliyor ve kaydediliyor…")
    concatenate_datasets(parts).save_to_disk(str(OUT_DIR))
    print("Dataset →", OUT_DIR.resolve())

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    run(args.config)
