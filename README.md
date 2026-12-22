# LaMend: Missingness-Aware Latent Semantic Mending with Reliability Gating for Robust Multimodal Sentiment Analysis

**LaMend** addresses incomplete Multimodal Sentiment Analysis (MSA) under both random intra-modal missingness (`r = 0.0 .. 0.9`) and structured local outages (contiguous blocks, multi-fragment drops, and whole-modality dropout).

Instead of low-level feature hallucination or utterance-level blind semantic addition, LaMend introduces a **Read -> Reason -> Write-Back** paradigm:

1. **Missingness-Aware Read-Write Mending (`models/mending.py`)**: Explicitly decouples valid sequence length (`valid`) from observed evidence (`observed`), injects learnable modality missing tokens and observation embeddings with padding-isolated local convolutions, `Read`s reliable evidence into compact queries, and performs **Targeted Semantic `Write-Back`** to mend missing slots (`valid & ~observed`) using joint intra-modal and LLM cross-modal semantic memory.
2. **Frozen LLM Latent Semantic Reasoner (`models/reasoner.py`)**: Leverages a frozen `Qwen3-1.7B` backbone via continuous hidden-state refinement (without text decoding) to produce $O$ cross-modal semantic prior slots $\mathbf{Z}$.
3. **Clean-to-Masked Latent Inpainting (`utils/losses.py`)**: Aligns mended latent representations strictly at missing slots against a lightweight momentum unimodal teacher without extra LLM forward passes.
4. **Two-Level Reliability & Entropy-Aware Dynamic Fusion (`models/fusion.py`)**: Dynamically weighs mended modalities via explicit observation ratios and intra-modal attention entropy, and calibrates global LLM semantic reliance via cross-modal Shannon entropy.

## Directory Structure

```text
LaMend/
├── configs/          # Finalized configurations & eval.yaml for SIMS, MOSI, and MOSEI
├── checkpoints/      # Saved best checkpoints for SIMS and MOSI
├── data/             # Symlink to processed MOSI / MOSEI / SIMS datasets
├── pretrained/       # Symlink to BERT (Chinese / English) and Qwen3-1.7B weights
├── src/lamend/       # Core models, data pipeline, losses, training and evaluation
├── scripts/          # Training, evaluation, and baseline comparison scripts
├── results/          # Final Markdown and JSON benchmark outputs
└── tests/            # Unit and edge-case tests
```

## Quick Start

```bash
# 1. Run unit & edge-case tests
PYTHONPATH=src python -m unittest discover -s tests -v

# 2. Train CH-SIMS / CMU-MOSI configurations
PYTHONPATH=src python -m lamend.train --config configs/sims/f1.yaml --seed 1111
PYTHONPATH=src python -m lamend.train --config configs/sims/main.yaml --seed 1111
PYTHONPATH=src python -m lamend.train --config configs/mosi/main.yaml --seed 1111
PYTHONPATH=src python -m lamend.train --config configs/mosi/acc7.yaml --seed 1111

# 3. Evaluate best benchmark tables (r = 0.0 .. 0.9 + structured local missingness)
bash scripts/evaluate.sh
```
