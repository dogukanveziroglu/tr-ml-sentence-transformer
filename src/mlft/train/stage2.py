import argparse
from pathlib import Path
from datasets import load_from_disk
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, InputExample, losses
from src.mlft.config import load_config

def run(cfg_path: str):
    cfg = load_config(cfg_path)
    ds = load_from_disk(str(cfg.data.tr_ml_local_dir))
    examples = [InputExample(texts=rec["texts"]) for rec in ds]
    loader = DataLoader(examples, batch_size=cfg.training.stage2.batch_size,
                        shuffle=True, drop_last=True, num_workers=0, pin_memory=False)

    model = SentenceTransformer(str(cfg.training.stage2.input_dir), device=cfg.project.device)
    core = model._first_module()
    if hasattr(core, "auto_model"):
        core.auto_model.gradient_checkpointing_enable()
        core.auto_model.config.use_cache = False

    loss_fn = losses.MultipleNegativesRankingLoss(model)
    Path(cfg.training.stage2.output_dir).mkdir(parents=True, exist_ok=True)
    model.fit(
        train_objectives=[(loader, loss_fn)],
        epochs=cfg.training.stage2.epochs,
        warmup_steps=int(len(loader) * 0.1),
        use_amp=True,
        optimizer_params={"lr": cfg.training.stage2.lr},
        show_progress_bar=True,
        checkpoint_path=str(Path(cfg.training.stage2.output_dir) / "ckpt"),
        checkpoint_save_steps=max(1, len(loader)),
    )
    model.save(str(cfg.training.stage2.output_dir))
    print("Stage-2 bitti →", Path(cfg.training.stage2.output_dir).resolve())

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    run(args.config)
