# ML Fine-Tuning Projesi

## Amaç  
Bu proje, makine öğrenmesi alanında Türkçe odaklı bir Sentence Transformer modelini ince ayar (fine-tuning) yöntemiyle eğitmek için tasarlanmıştır.  
Veri setleri hem genel Türkçe cümle çiftlerinden hem de makine öğrenmesi konulu makalelerden (arXiv) elde edilir.  
Proje iki aşamalı bir eğitim süreci içerir:  
1. Genel + ML veri ile temel ince ayar  
2. Yalnızca ML odaklı veri ile ek ince ayar

## Proje Yapısı
```
configs/
  default.yaml           # Tüm yollar ve parametreler burada
src/
  mlft/
    __init__.py
    config.py            # Config yükleyici
    data/
      download_arxiv.py  # arXiv özetlerini indirir
      translate_en_tr.py # İngilizce özetleri Türkçe'ye çevirir
      merge_datasets.py  # Genel + ML veri setlerini birleştirir
      gen_qa_from_arxiv.py # arXiv özetlerinden soru-özet çiftleri üretir
    train/
      stage1.py           # Birinci aşama eğitim
      stage2.py           # İkinci aşama eğitim
    eval/
      compare_models.py   # Orijinal ve eğitilmiş model karşılaştırması
      eval_rag.py         # RAG değerlendirme iskeleti
scripts/
  run_pipeline.py         # Tüm adımları otomatik sırayla çalıştırır
data/                     # Veri dosyaları (oluşturulur)
models/                   # Eğitilmiş modeller (oluşturulur)
```

## Kurulum  
1. Sanal ortam oluşturun ve etkinleştirin:
```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows:
.venv\Scripts\activate
```
2. Bağımlılıkları yükleyin:
```bash
pip install torch sentence-transformers transformers datasets accelerate bitsandbytes tqdm pyyaml feedparser requests scikit-learn
```

## Kullanım  
### 1. Config Ayarı  
`configs/default.yaml` dosyasında veri yolları, model parametreleri ve eğitim ayarlarını düzenleyin.

### 2. Otomatik Pipeline Çalıştırma  
Tüm süreci tek komutla çalıştırabilirsiniz:
```bash
python scripts/run_pipeline.py --config configs/default.yaml --steps all
```
Sadece belirli adımları çalıştırmak için:
```bash
python scripts/run_pipeline.py --config configs/default.yaml --steps download,translate,merge,stage1,compare
```
Mevcut çıktıları görmezden gelmek ve yeniden çalıştırmak için:
```bash
python scripts/run_pipeline.py --config configs/default.yaml --steps all --force
```

## Adım Açıklamaları
- **download_arxiv**: Belirli arXiv kategorilerinden İngilizce özetler indirir.  
- **translate_en_tr**: İngilizce özetleri Türkçe'ye çevirir.  
- **merge_datasets**: Genel Türkçe veri ile ML odaklı veriyi birleştirir.  
- **gen_qa_from_arxiv**: Türkçe arXiv özetlerinden soru-özet çiftleri oluşturur (opsiyonel).  
- **stage1**: Genel + ML veri ile temel model eğitimi.  
- **stage2**: Yalnızca ML veri ile ek model eğitimi.  
- **compare_models**: Orijinal ve eğitilmiş model karşılaştırması.

## Notlar
- İlk çalıştırmada veri indirme ve model yükleme işlemleri uzun sürebilir.  
- Büyük modellerde GPU belleği yetersiz kalırsa batch size değerini `default.yaml` içinden düşürün.  
- `eval_rag.py` dosyası örnek amaçlıdır; kendi RAG sistemi ile entegre edilmelidir.  

## Lisans  
Bu proje eğitim ve araştırma amaçlıdır. Verilerin ve kullanılan modellerin kendi lisans koşulları geçerlidir.  
