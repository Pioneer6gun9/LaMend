# LaMend: Missingness-Aware Latent Semantic Mending with Reliability Gating for Robust Multimodal Sentiment Analysis

**LaMend** addresses incomplete Multimodal Sentiment Analysis (MSA) under both random intra-modal missingness (`r = 0.0 .. 0.9`) and structured local outages (contiguous blocks, multi-fragment drops, and whole-modality dropout).

[![LaMend pipeline showing how visual, audio, and language features are mended and fused for sentiment regression](assets/pipeline.png)](assets/pipeline.pdf)

## Directory Structure

```text
LaMend/
├── configs/          # Finalized configurations & eval.yaml for SIMS, MOSI, and MOSEI
├── checkpoints/      # Saved best checkpoints for SIMS and MOSI
├── data/             # Symlink to processed MOSI / MOSEI / SIMS datasets
├── pretrained/       # Symlink to BERT (Chinese / English) and Qwen3-1.7B weights
├── src/lamend/       # Core models, data pipeline, losses, training and evaluation
├── scripts/          # Training, evaluation, and baseline comparison scripts
└── results/          # Final Markdown and JSON benchmark outputs
```

## Quick Start

```bash
# 1. Train CH-SIMS / CMU-MOSI configurations
PYTHONPATH=src python -m lamend.train --config configs/sims/f1.yaml --seed 1111
PYTHONPATH=src python -m lamend.train --config configs/sims/main.yaml --seed 1111
PYTHONPATH=src python -m lamend.train --config configs/mosi/main.yaml --seed 1111

# 2. Evaluate best benchmark tables (r = 0.0 .. 0.9 + structured local missingness)
bash scripts/evaluate.sh
```
