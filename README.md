# fine-tuning

Walkthroughs of the main ways to fine-tune a language model in 2026, side by side. Each notebook is its own approach — read one or all.

## What's inside

- `fine_tuning.ipynb` — four approaches in one notebook, top to bottom:
  - Hugging Face `Trainer` on a sequence-classification task (DistilBERT)
  - LoRA / PEFT on a causal LM
  - OpenAI fine-tuning API (file upload + job)
  - QLoRA with `SFTTrainer` (TRL) + `bitsandbytes` 4-bit quantization
- `hf_finetuning_around.ipynb` — a full PyTorch training loop fine-tuning BERT for binary spam classification. Tokenizer, custom Dataset, training/validation loops, classification report at the end.

## Why these four

The four approaches in `fine_tuning.ipynb` cover the realistic decision tree:

- HF `Trainer` — small classification head, single GPU, fastest path.
- PEFT/LoRA — adapt a frozen base model, light on memory, swap adapters.
- OpenAI API — when you don't want to manage hardware.
- QLoRA — fit a large model on a single consumer GPU.

`hf_finetuning_around.ipynb` is the same idea one level deeper: the raw PyTorch loop that `Trainer` wraps.

## Run

```bash
pip install transformers datasets peft trl bitsandbytes accelerate scikit-learn
jupyter notebook
```

QLoRA needs a CUDA GPU. For the OpenAI cell, export `OPENAI_API_KEY`.

## License

Apache-2.0
