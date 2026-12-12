# Small Language Models as Reasoning Agents

Fine-tuning a small embedding model for a next-best-offer case. Theory in the deck; practice in
four self-contained notebooks that run fully on a laptop CPU (no GPU, no API keys, only a
one-time ~90MB model download).

Started from a base given at a summer school; I ran the notebooks and experimented from there.

## Contents

| File | What |
|---|---|
| `slm-agents-part3.pptx` | Theory deck |
| `notebooks/01_dataset_and_baseline.ipynb` | The NBO case, synthetic data, off-the-shelf embeddings fail |
| `notebooks/02_finetune_embeddings.ipynb` | Contrastive finetuning by hand — recall jumps |
| `notebooks/03_embedding_space_health.ipynb` | Collapse metrics + a deliberate crash |
| `notebooks/04_advanced_architectures.ipynb` | Multi-head shared embedding + Mixture of Experts |
| `notebooks/nbo_utils.py` | Shared dataset & encoding helpers (explained in notebook 01) |

## Setup

```bash
pip install torch transformers pandas scikit-learn matplotlib jupyter
jupyter lab   # then run the notebooks in order, 01 → 04
```

Model: `all-MiniLM-L6-v2` (22M parameters). Notebook 02 trains it in ~2–5 min on CPU.
Notebook 02 saves artifacts that 03 and 04 reuse — run in order.
