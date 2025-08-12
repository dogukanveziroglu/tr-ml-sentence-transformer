import math, argparse
from pathlib import Path
from datasets import load_from_disk
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, InputExample
from sentence_transformers.losses import MultipleNegativesRankingLoss
from src.mlft.config import load_config

def run(cfg_path: str):
    cfg = load_config(cfg_path)
    ds = load_from_disk(str(cfg.data.combined_tr_ml_dir))
    if "texts" not in ds.column_names:
        raise ValueError("Dataset 'texts' kolonu (iki öğeli liste) içermelidir.")
    examples = [InputExample(texts=pair) for pair in ds["texts"]]
    loader = DataLoader(examples, batch_size=cfg.training.batch_size, shuffle=True)

    model = SentenceTransformer(cfg.training.base_model, device=cfg.project.device)
    loss_fn = MultipleNegativesRankingLoss(model)

    steps = math.ceil(len(loader) * cfg.training.epochs)
    warmup = math.ceil(steps * cfg.training.warmup_ratio)

    Path(cfg.training.output_dir).mkdir(parents=True, exist_ok=True)
    model.fit(
        train_objectives=[(loader, loss_fn)],
        epochs=cfg.training.epochs,
        warmup_steps=warmup,
        use_amp=True,
        output_path=str(cfg.training.output_dir),
    )
    print("Stage-1 bitti →", Path(cfg.training.output_dir).resolve())

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    run(args.config)
