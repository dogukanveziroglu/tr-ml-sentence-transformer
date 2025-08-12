from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np, argparse
from src.mlft.config import load_config

def run(cfg_path: str):
    cfg = load_config(cfg_path)
    orig = SentenceTransformer("BAAI/bge-m3")
    fine = SentenceTransformer(cfg.training.output_dir)

    query = "Denetimli öğrenme nedir?"
    db = [
        "Makine öğrenmesi, verilerden öğrenen algoritmalar bütünüdür.",
        "Denetimli öğrenme, etiketli verilerle yapılan bir öğrenme türüdür.",
        "Denetimsiz öğrenme, etiketli veri olmadan yapılan öğrenmedir.",
        "Python, veri bilimi için kullanılan bir dildir.",
        "Sınıflandırma, makine öğrenmesinde kullanılan bir görevdir.",
        "Doğal dil işleme, metin analizi ile ilgilenir."
    ]

    s1 = cosine_similarity([orig.encode(query)], orig.encode(db))[0]
    s2 = cosine_similarity([fine.encode(query)], fine.encode(db))[0]
    i1, i2 = int(np.argmax(s1)), int(np.argmax(s2))

    print("\n[ORİJİNAL] BAAI/bge-m3")
    print("En benzer:", db[i1]); print("Cos:", round(float(s1[i1]), 4))
    print("\nFINE-TUNED]", cfg.training.output_dir)
    print("En benzer:", db[i2]); print("Cos:", round(float(s2[i2]), 4))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    run(args.config)
