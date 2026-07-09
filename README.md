# Part 3 — Small Language Models as Reasoning Agents

1-hour session. Theory in the deck; practice in four self-contained notebooks that run
fully on a laptop CPU (no GPU, no API keys — only a one-time ~90MB model download).

## Deliverables

| File | What |
|---|---|
| `slm-agents-part3.pptx` | Theory deck (present in class) |
| `notebooks/01_dataset_and_baseline.ipynb` | The NBO case, synthetic data, off-the-shelf embeddings fail |
| `notebooks/02_finetune_embeddings.ipynb` | Contrastive finetuning by hand — recall jumps |
| `notebooks/03_embedding_space_health.ipynb` | Collapse metrics + a deliberate crash |
| `notebooks/04_advanced_architectures.ipynb` | Multi-head shared embedding + Mixture of Experts |
| `notebooks/nbo_utils.py` | Shared dataset & encoding helpers (explained in notebook 01) |

## Student setup

```bash
pip install torch transformers pandas scikit-learn matplotlib jupyter
jupyter lab   # then run the notebooks in order, 01 → 04
```

Model: `all-MiniLM-L6-v2` (22M parameters). Notebook 02 trains it in ~2–5 min on CPU.
Notebook 02 saves artifacts that 03 and 04 reuse — run in order.
