import math, re, textwrap, time, gc, argparse, requests, feedparser
from pathlib import Path
from typing import List
from datasets import Dataset
from tqdm.auto import tqdm
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, pipeline
from src.mlft.config import load_config

def fetch_abstracts(n: int, arxiv_batch: int, sleep_sec: int) -> List[str]:
    base = "http://export.arxiv.org/api/query"
    abstracts = []
    pages = math.ceil(n / arxiv_batch)
    for p in tqdm(range(pages), desc="ArXiv"):
        start = p * arxiv_batch
        url = (f"{base}?search_query=cat:cs.LG+OR+cat:stat.ML"
               f"&sortBy=submittedDate&sortOrder=descending"
               f"&start={start}&max_results={arxiv_batch}")
        try:
            r = requests.get(url, timeout=30); r.raise_for_status()
            feed = feedparser.parse(r.text)
            for e in feed.entries:
                abstracts.append(e.summary.replace("\n", " "))
                if len(abstracts) >= n: return abstracts
        except Exception as err:
            print(f"start={start} → {err}")
        time.sleep(sleep_sec)
    return abstracts

def run(cfg_path: str):
    cfg = load_config(cfg_path)
    lg = cfg.local_generation
    out_dir = Path(cfg.data.tr_ml_local_dir); out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Yükleniyor: {lg.model_id}…")
    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(lg.model_id)
    tok.pad_token = tok.eos_token; tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(lg.model_id, device_map="auto",
                                                 quantization_config=bnb_cfg, trust_remote_code=True)
    gen = pipeline("text-generation", model=model, tokenizer=tok,
                   max_new_tokens=lg.max_new_tokens, do_sample=lg.do_sample,
                   batch_size=lg.batch_generation)

    PROMPT = textwrap.dedent("""\
    Aşağıdaki paragrafı oku ve paragrafta cevabı bulunan {k} makine öğrenmesi sorusu üret.
    Sadece soruları yeni satıra geçerek yaz.

    Paragraf:
    {paragraph}

    Sorular:
    """)

    print(f"{lg.n_papers:,} makale işleniyor…")
    pairs, abstracts = [], fetch_abstracts(lg.n_papers, lg.arxiv_batch, lg.sleep_sec)

    for i in tqdm(range(0, len(abstracts), lg.batch_generation), desc="💬  Üretim"):
        batch_abs = abstracts[i:i+lg.batch_generation]
        prompts = [PROMPT.format(paragraph=a, k=lg.questions_per_abstract) for a in batch_abs]
        try:
            outs = gen(prompts)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); gc.collect()
            outs = [gen(p)[0] for p in prompts]
        else:
            outs = [o[0] if isinstance(o, list) else o for o in outs]

        for abs_txt, out in zip(batch_abs, outs):
            raw = out["generated_text"].split("Sorular:")[-1]
            qs = [re.sub(r"^[-•\d\.]*\s*", "", l).strip()
                  for l in raw.splitlines() if l.strip()][:lg.questions_per_abstract]
            for q in qs: pairs.append({"texts": [q, abs_txt]})

    Dataset.from_list(pairs).save_to_disk(str(out_dir))
    print("Kaydedilen çift:", f"{len(pairs):,}")
    print("Dataset →", out_dir.resolve())

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    run(args.config)
