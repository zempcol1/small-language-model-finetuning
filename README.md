# Fine-tuning a small language model to suggest bank products

Can a small AI model learn which product to suggest to which customer, on a normal laptop? Tested with 12 invented products and 600 invented customers.

**Result:** the right product came first 45.8% of the time before training and 100% after, on customers it had not seen. They are built from the same phrases as the training data, so this shows that the method works, not how it would do with real people.

| Notebook | What happens |
|---|---|
| `01_dataset_and_baseline` | How the ready-made model does |
| `02_finetune_embeddings` | Training it: 45.8% to 100% |
| `03_embedding_space_health` | Breaking it on purpose: down to 13.3% |
| `04_advanced_architectures` | Two extensions, no saved results yet |

```bash
pip install torch transformers pandas scikit-learn matplotlib jupyter
jupyter lab   # run the notebooks in order
```

Starting material from a summer school in 2026.
