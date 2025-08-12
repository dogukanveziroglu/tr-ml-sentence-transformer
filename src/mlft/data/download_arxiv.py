import time, hashlib, argparse, requests, feedparser
from tqdm.auto import tqdm
from pathlib import Path
from datasets import Dataset, Features, Value
from src.mlft.config import load_config

sha1 = lambda s: hashlib.sha1(s.encode("utf-8")).hexdigest()

def run(cfg_path: str):
    cfg = load_config(cfg_path)
    cats = cfg.arxiv.categories
    n_target = cfg.arxiv.n_target
    batch = cfg.arxiv.batch
    sleep_sec = cfg.arxiv.sleep_sec
    out_dir = Path(cfg.data.ml_en_raw_dir); out_dir.mkdir(parents=True, exist_ok=True)

    abstracts, seen = [], {}
    pbar = tqdm(total=n_target, desc="📥  İndirilen")
    for cat in cats:
        start, empty = 0, 0
        while len(abstracts) < n_target:
            url = (f"http://export.arxiv.org/api/query?search_query=cat:{cat}"
                   f"&sortBy=submittedDate&sortOrder=descending"
                   f"&start={start}&max_results={batch}")
            try:
                feed = feedparser.parse(requests.get(url, timeout=30).text)
            except Exception:
                time.sleep(10); continue
            if not feed.entries:
                empty += 1
                if empty >= 3: break
                start += batch; time.sleep(sleep_sec); continue
            empty = 0
            for e in feed.entries:
                abs_en = e.summary.replace("\n", " ")
                h = sha1(abs_en)
                if h in seen: continue
                seen[h] = 1
                abstracts.append(abs_en); pbar.update(1)
                if len(abstracts) >= n_target: break
            start += batch; time.sleep(sleep_sec)
        if len(abstracts) >= n_target: break
    pbar.close()

    features = Features({"paragraph_en": Value("string")})
    Dataset.from_dict({"paragraph_en": abstracts}, features=features)\
           .save_to_disk(str(out_dir))
    print("Dataset →", out_dir.resolve())

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    run(args.config)
