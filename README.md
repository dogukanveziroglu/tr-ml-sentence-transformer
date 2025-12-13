# Turkish ML Sentence Transformer

A specialized fine-tuning pipeline for creating domain-specific sentence embeddings optimized for Turkish machine learning texts.

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Architecture](#architecture)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Pipeline Steps](#pipeline-steps)
- [Project Structure](#project-structure)
- [Technical Details](#technical-details)
- [Data Flow](#data-flow)
- [Requirements](#requirements)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgments](#acknowledgments)

## Overview

This project fine-tunes the [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) sentence transformer model to create a specialized embedding model for Turkish machine learning content. The fine-tuning process uses a two-stage training approach:

1. **Stage 1**: Broad fine-tuning on combined general Turkish + ML-specific data
2. **Stage 2**: Deep specialization on ML-only data with focused hyperparameters

### Why This Project?

General-purpose sentence embedding models like BGE-M3 are trained on broad-domain text and may not capture the nuances of specialized domains. This project addresses this gap by:

- Creating embeddings that understand ML terminology in Turkish
- Improving semantic search quality for Turkish ML documentation
- Enabling better RAG (Retrieval-Augmented Generation) systems for Turkish AI/ML contexts

## Key Features

- **Modular Pipeline Architecture**: Each step is independent and can be run selectively
- **Two-Stage Training**: Prevents overfitting while building domain expertise
- **Automated Data Collection**: Downloads and processes arXiv abstracts automatically
- **Neural Machine Translation**: Translates English ML content to Turkish using Helsinki-NLP models
- **LLM-Based Data Augmentation**: Generates question-answer pairs using Mixtral-8x7B
- **Memory-Efficient Training**: Implements gradient checkpointing, mixed precision, and 4-bit quantization
- **Resume Capability**: Skips completed steps automatically, supports forced re-runs
- **YAML Configuration**: All parameters centralized in a single config file

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           PIPELINE ORCHESTRATOR                              │
│                         (scripts/run_all.py)                                 │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
          ┌───────────────────────────┼───────────────────────────┐
          │                           │                           │
          ▼                           ▼                           ▼
┌─────────────────────┐   ┌─────────────────────┐   ┌─────────────────────┐
│   DATA PIPELINE     │   │  TRAINING PIPELINE  │   │ EVALUATION PIPELINE │
│                     │   │                     │   │                     │
│ ┌─────────────────┐ │   │ ┌─────────────────┐ │   │ ┌─────────────────┐ │
│ │ Download arXiv  │ │   │ │    Stage 1      │ │   │ │  Compare Models │ │
│ │   Abstracts     │ │   │ │  (General+ML)   │ │   │ │                 │ │
│ └────────┬────────┘ │   │ └────────┬────────┘ │   │ └─────────────────┘ │
│          ▼          │   │          ▼          │   │                     │
│ ┌─────────────────┐ │   │ ┌─────────────────┐ │   │                     │
│ │ Translate EN→TR │ │   │ │    Stage 2      │ │   │                     │
│ │  (Marian MT)    │ │   │ │   (ML-Only)     │ │   │                     │
│ └────────┬────────┘ │   │ └─────────────────┘ │   │                     │
│          ▼          │   │                     │   │                     │
│ ┌─────────────────┐ │   │                     │   │                     │
│ │ Merge Datasets  │ │   │                     │   │                     │
│ └────────┬────────┘ │   │                     │   │                     │
│          ▼          │   │                     │   │                     │
│ ┌─────────────────┐ │   │                     │   │                     │
│ │  Generate QA    │ │   │                     │   │                     │
│ │  (Mixtral LLM)  │ │   │                     │   │                     │
│ └─────────────────┘ │   │                     │   │                     │
└─────────────────────┘   └─────────────────────┘   └─────────────────────┘
```

## Installation

### Prerequisites

- Python 3.10 or higher
- NVIDIA GPU with CUDA 12.x support (recommended: 24GB+ VRAM for full pipeline)
- 50GB+ free disk space for datasets and models

### Setup

1. **Clone the repository**:
```bash
git clone https://github.com/yourusername/tr-ml-sentence-transformer.git
cd tr-ml-sentence-transformer
```

2. **Create and activate virtual environment**:
```bash
python -m venv .venv

# Linux/macOS
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

4. **Verify CUDA installation** (optional but recommended):
```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

## Configuration

All project parameters are centralized in `configs/default.yaml`. Key configuration sections:

### Project Settings
```yaml
project:
  seed: 42           # Random seed for reproducibility
  device: "cuda"     # Use "cpu" if no GPU available
```

### Data Paths
```yaml
data:
  ml_en_raw_dir: "data/ml_en_raw"           # Raw English arXiv abstracts
  tr_ml_raw_dir: "data/tr_ml_raw"           # Translated Turkish abstracts
  tr_general_dir: "data/tr_general"         # General Turkish paraphrase data
  ml_paraphrase_jsonl: "data/ml_paraphrase_dataset_45k_tr.jsonl"
  combined_tr_ml_dir: "data/tr_combined_60k"
  tr_ml_local_dir: "data/tr_ml_local"       # LLM-generated QA pairs
```

### arXiv Download Settings
```yaml
arxiv:
  categories:        # ML-related categories to download
    - "cs.LG"        # Machine Learning
    - "stat.ML"      # Statistics - Machine Learning
    - "cs.AI"        # Artificial Intelligence
    - "cs.CV"        # Computer Vision
    - "eess.SY"      # Systems and Control
  n_target: 40000    # Target number of abstracts
  batch: 2000        # Records per API request
  sleep_sec: 1       # Rate limiting delay
```

### Translation Settings
```yaml
translation:
  model_id: "Helsinki-NLP/opus-mt-tc-big-en-tr"
  batch_size: 16     # Adjust based on GPU memory
  shard_size: 10000  # Process in shards for memory efficiency
  max_length: 512    # Maximum token length
```

### Training Settings
```yaml
training:
  base_model: "BAAI/bge-m3"
  output_dir: "models/bge-m3-ml-specialized"
  batch_size: 64
  epochs: 1
  warmup_ratio: 0.1

  stage2:
    input_dir: "models/bge-m3-ml-specialized"
    output_dir: "models/bge-m3-stage2"
    batch_size: 32   # Smaller for focused learning
    epochs: 3        # More epochs for specialization
    lr: 1.0e-5       # Lower learning rate
```

## Usage

### Running the Full Pipeline

Execute all steps sequentially:
```bash
python scripts/run_all.py --config configs/default.yaml --steps all
```

### Running Specific Steps

Run only selected steps:
```bash
python scripts/run_all.py --config configs/default.yaml --steps download,translate,stage1,compare
```

### Force Re-run

Override existing outputs and re-run:
```bash
python scripts/run_all.py --config configs/default.yaml --steps all --force
```

### Available Steps

| Step | Description |
|------|-------------|
| `download` | Download arXiv abstracts from specified categories |
| `translate` | Translate English abstracts to Turkish |
| `merge` | Combine general Turkish data with ML-specific data |
| `localqa` | Generate QA pairs using Mixtral-8x7B LLM |
| `stage1` | Stage 1 training (general + ML data) |
| `stage2` | Stage 2 training (ML-only data) |
| `compare` | Compare original vs fine-tuned model performance |

## Pipeline Steps

### Step 1: Download arXiv Abstracts (`download_arxiv.py`)

Downloads English abstracts from arXiv in machine learning categories.

**Process**:
1. Queries arXiv API by category (cs.LG, stat.ML, cs.AI, cs.CV, eess.SY)
2. Batches requests with rate limiting to respect API limits
3. Deduplicates using SHA1 hashing
4. Saves as HuggingFace Dataset format (Arrow files)

**Output**: `data/ml_en_raw/` containing ~40,000 English abstracts

---

### Step 2: Translate to Turkish (`translate_en_tr.py`)

Translates English abstracts to Turkish using Helsinki-NLP's Marian MT model.

**Process**:
1. Loads English abstracts from disk
2. Initializes `Helsinki-NLP/opus-mt-tc-big-en-tr` translation model
3. Processes in shards (10,000 records each) for memory efficiency
4. Combines shards into final dataset

**Output**: `data/tr_ml_raw/` containing Turkish translations

---

### Step 3: Merge Datasets (`merge_datasets.py`)

Combines general Turkish paraphrase data with ML-focused translated data.

**Process**:
1. Loads general Turkish dataset (expected format: `{"texts": [source, target]}`)
2. Loads ML paraphrase JSONL (format: `{"input": ..., "output": ...}`)
3. Transforms and concatenates both datasets
4. Saves merged dataset

**Output**: `data/tr_combined_60k/` containing combined training data

---

### Step 4: Generate QA Pairs (`gen_qa_from_arxiv.py`)

Uses Mixtral-8x7B-Instruct to generate question-abstract pairs for training.

**Process**:
1. Loads quantized Mixtral model (4-bit for memory efficiency)
2. Fetches fresh arXiv abstracts
3. Generates 2 ML-related questions per abstract
4. Creates `{"texts": [question, abstract]}` training pairs

**Output**: `data/tr_ml_local/` containing QA pairs

---

### Step 5: Stage 1 Training (`stage1.py`)

Fine-tunes the base model on combined general + ML data.

**Process**:
1. Loads combined dataset from merge step
2. Initializes SentenceTransformer with BAAI/bge-m3
3. Uses `MultipleNegativesRankingLoss` for contrastive learning
4. Trains with mixed precision (AMP) and warmup schedule

**Hyperparameters**:
- Batch size: 64
- Epochs: 1
- Warmup: 10% of total steps
- Loss: MultipleNegativesRankingLoss

**Output**: `models/bge-m3-ml-specialized/`

---

### Step 6: Stage 2 Training (`stage2.py`)

Further specializes the model on ML-only data.

**Process**:
1. Loads Stage 1 model
2. Loads ML-specific QA dataset
3. Enables gradient checkpointing for memory efficiency
4. Trains with lower learning rate for focused specialization
5. Saves checkpoints every epoch

**Hyperparameters**:
- Batch size: 32 (smaller for focused learning)
- Epochs: 3
- Learning rate: 1e-5 (lower than Stage 1)

**Output**: `models/bge-m3-stage2/`

---

### Step 7: Compare Models (`compare_models.py`)

Evaluates and compares original vs fine-tuned model performance.

**Process**:
1. Loads both original and fine-tuned models
2. Tests on sample ML queries in Turkish
3. Calculates cosine similarity scores
4. Reports top matches for each model

**Example Query**: "Denetimli öğrenme nedir?" (What is supervised learning?)

## Project Structure

```
tr-ml-sentence-transformer/
├── configs/
│   └── default.yaml              # Central configuration file
│
├── scripts/
│   └── run_all.py                # Pipeline orchestrator
│
├── src/
│   └── mlft/                     # Main package
│       ├── __init__.py
│       ├── config.py             # Configuration loader
│       │
│       ├── data/                 # Data processing modules
│       │   ├── __init__.py
│       │   ├── download_arxiv.py
│       │   ├── translate_en_tr.py
│       │   ├── merge_datasets.py
│       │   └── gen_qa_from_arxiv.py
│       │
│       ├── train/                # Training modules
│       │   ├── __init__.py
│       │   ├── stage1.py
│       │   └── stage2.py
│       │
│       └── eval/                 # Evaluation modules
│           ├── __init__.py
│           └── compare_models.py
│
├── data/                         # Generated datasets (created at runtime)
│   ├── ml_en_raw/
│   ├── tr_ml_raw/
│   ├── tr_combined_60k/
│   └── tr_ml_local/
│
├── models/                       # Trained models (created at runtime)
│   ├── bge-m3-ml-specialized/
│   └── bge-m3-stage2/
│
├── requirements.txt
└── README.md
```

## Technical Details

### Base Model: BAAI/bge-m3

[BGE-M3](https://huggingface.co/BAAI/bge-m3) is a versatile embedding model supporting:
- **Multi-Functionality**: Dense, sparse, and multi-vector retrieval
- **Multi-Linguality**: 100+ languages including Turkish
- **Multi-Granularity**: Handles both short sentences and long documents (up to 8192 tokens)

### Training Strategy

| Aspect | Stage 1 | Stage 2 |
|--------|---------|---------|
| **Data** | General Turkish + ML | ML-only (QA pairs) |
| **Purpose** | Broad domain adaptation | Deep specialization |
| **Batch Size** | 64 | 32 |
| **Epochs** | 1 | 3 |
| **Learning Rate** | Default | 1e-5 (lower) |
| **Focus** | Build vocabulary | Refine representations |

### Loss Function: MultipleNegativesRankingLoss

This contrastive loss function:
- Takes pairs of (query, positive) texts
- Uses other queries in the batch as negative examples
- Learns to maximize similarity between positive pairs
- Efficient: no explicit negative sampling required

### Memory Optimization Techniques

1. **Gradient Checkpointing**: Trades compute for memory in Stage 2
2. **Mixed Precision (AMP)**: Uses FP16 where possible
3. **4-bit Quantization**: For Mixtral LLM in QA generation
4. **Shard Processing**: Handles large datasets without OOM errors

## Data Flow

```
┌──────────────────────┐
│     arXiv API        │
│  (cs.LG, stat.ML,    │
│   cs.AI, cs.CV)      │
└──────────┬───────────┘
           │ 40,000 abstracts
           ▼
┌──────────────────────┐
│   ml_en_raw/         │
│  (English abstracts) │
└──────────┬───────────┘
           │ Helsinki-NLP Marian MT
           ▼
┌──────────────────────┐     ┌──────────────────────┐
│   tr_ml_raw/         │     │   tr_general/        │
│ (Turkish abstracts)  │     │  (External dataset)  │
└──────────┬───────────┘     └──────────┬───────────┘
           │                            │
           └────────────┬───────────────┘
                        │ Merge
                        ▼
           ┌──────────────────────┐
           │   tr_combined_60k/   │
           │ (Combined training)  │
           └──────────┬───────────┘
                      │
        ┌─────────────┴─────────────┐
        │                           │
        ▼                           ▼
┌───────────────┐          ┌───────────────────┐
│   STAGE 1     │          │   Mixtral-8x7B    │
│   Training    │          │   QA Generation   │
└───────┬───────┘          └─────────┬─────────┘
        │                            │
        ▼                            ▼
┌───────────────────┐       ┌───────────────────┐
│ bge-m3-ml-        │       │   tr_ml_local/    │
│ specialized/      │       │   (QA pairs)      │
└───────┬───────────┘       └─────────┬─────────┘
        │                             │
        └─────────────┬───────────────┘
                      │
                      ▼
             ┌───────────────┐
             │   STAGE 2     │
             │   Training    │
             └───────┬───────┘
                     │
                     ▼
             ┌───────────────────┐
             │  bge-m3-stage2/   │
             │ (Final Model)     │
             └───────────────────┘
```

## Requirements

### Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU VRAM | 8GB | 24GB+ |
| RAM | 16GB | 32GB+ |
| Disk Space | 30GB | 50GB+ |
| CUDA | 11.8 | 12.x |

### Software Dependencies

Core dependencies from `requirements.txt`:

| Package | Version | Purpose |
|---------|---------|---------|
| `torch` | 2.7.1+cu128 | Deep learning framework |
| `sentence-transformers` | 5.0.0 | Sentence embedding training |
| `transformers` | latest | Transformer models |
| `datasets` | 4.0.0 | Efficient data handling |
| `arxiv` | 2.2.0 | arXiv API client |
| `bitsandbytes` | 0.46.1 | 4-bit quantization |
| `accelerate` | 1.9.0 | Training acceleration |
| `scikit-learn` | 1.7.1 | Similarity metrics |
| `pyyaml` | 6.0.2 | Configuration parsing |
| `tqdm` | 4.67.1 | Progress bars |

## Troubleshooting

### Common Issues

#### CUDA Out of Memory (OOM)

**Symptom**: `RuntimeError: CUDA out of memory`

**Solutions**:
1. Reduce batch size in `configs/default.yaml`:
   ```yaml
   training:
     batch_size: 32  # Reduce from 64
     stage2:
       batch_size: 16  # Reduce from 32
   ```
2. Enable gradient checkpointing (already enabled in Stage 2)
3. Use a GPU with more VRAM

#### arXiv API Rate Limiting

**Symptom**: `HTTP 429 Too Many Requests`

**Solution**: Increase sleep time in config:
```yaml
arxiv:
  sleep_sec: 3  # Increase from 1
```

#### Translation Memory Issues

**Symptom**: OOM during translation step

**Solution**: Reduce shard size:
```yaml
translation:
  shard_size: 5000  # Reduce from 10000
  batch_size: 8     # Reduce from 16
```

#### Missing External Dataset

**Symptom**: `FileNotFoundError: tr_general_dir not found`

**Solution**: Ensure you have the general Turkish paraphrase dataset at the configured path, or update the path in config.

### Debug Mode

For verbose output during pipeline execution:
```bash
python scripts/run_all.py --config configs/default.yaml --steps stage1 --force 2>&1 | tee training.log
```

## Contributing

Contributions are welcome! Please follow these guidelines:

1. **Fork the repository**
2. **Create a feature branch**: `git checkout -b feature/your-feature-name`
3. **Follow code style**: Run `ruff format .` and `ruff check .`
4. **Add tests** for new functionality
5. **Update documentation** as needed
6. **Submit a pull request**

### Development Setup

```bash
# Install dev dependencies
pip install ruff mypy pytest pytest-cov

# Format code
ruff format .

# Check linting
ruff check .

# Run type checking
mypy src/
```

## License

This project is intended for educational and research purposes. The datasets and pre-trained models used have their own respective licenses:

- **BAAI/bge-m3**: MIT License
- **Helsinki-NLP/opus-mt-tc-big-en-tr**: Apache 2.0
- **Mixtral-8x7B**: Apache 2.0
- **arXiv data**: Subject to arXiv's terms of use

## Acknowledgments

- [BAAI](https://www.baai.ac.cn/) for the BGE-M3 model
- [Helsinki-NLP](https://blogs.helsinki.fi/language-technology/) for the Marian MT translation models
- [Mistral AI](https://mistral.ai/) for the Mixtral-8x7B model
- [Hugging Face](https://huggingface.co/) for the transformers and datasets libraries
- [arXiv](https://arxiv.org/) for providing open access to research papers

---

**Note**: This project is under active development. For issues or feature requests, please open an issue on the repository.
