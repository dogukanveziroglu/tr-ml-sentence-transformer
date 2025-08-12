from datasets import load_from_disk, load_dataset, concatenate_datasets
import argparse
from src.mlft.config import load_config

def run(cfg_path: str):
    cfg = load_config(cfg_path)
    GENERAL_DIR = cfg.data.tr_general_dir
    ML_JSONL    = cfg.data.ml_paraphrase_jsonl
    OUT_DIR     = cfg.data.combined_tr_ml_dir

    general_ds = load_from_disk(GENERAL_DIR)

    # General TR verinizin 'texts' alanında [src, dst] çiftleri olmalı.
    if "texts" not in general_ds.column_names:
        raise ValueError("Genel TR datasetinde 'texts' kolonu bekleniyor (ör. [kaynak, hedef]).")

    ml_ds = load_dataset("json", data_files={"train": ML_JSONL}, split="train")
    ml_ds = ml_ds.map(lambda ex: {"texts": [ex["input"], ex["output"]]},
                      remove_columns=["input", "output"], num_proc=4)

    merged = concatenate_datasets([general_ds, ml_ds])
    merged.save_to_disk(OUT_DIR)
    print(f"Birleştirme tamam! Toplam örnek: {len(merged):,}")
    print("Kaydedilen Dataset →", OUT_DIR)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    run(args.config)
