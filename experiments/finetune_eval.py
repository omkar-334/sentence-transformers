"""Fine-tune an encoder with MNRL and evaluate on NanoBEIR (all 13 datasets).

Usage: finetune_eval.py MODEL OUT [--recipe msmarco|nq|none] [--seed N]
"""

from __future__ import annotations

import argparse
import json
import os

from datasets import load_dataset
from transformers import set_seed

from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.sentence_transformer.evaluation import NanoBEIREvaluator
from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss
from sentence_transformers.sentence_transformer.modules import Pooling, Transformer

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("out")
p.add_argument("--recipe", default="none", choices=["none", "msmarco", "nq"])
p.add_argument("--seed", type=int, default=0)
p.add_argument("--max_seq_length", type=int, default=128)
p.add_argument("--zero_shot", action="store_true")
a = p.parse_args()
set_seed(a.seed)

if os.path.exists(os.path.join(a.model, "modules.json")):  # a RetroMAE-saved ST model (CLS pooling)
    model = SentenceTransformer(a.model)
else:  # a plain Hub model: build it explicitly with CLS pooling (SentenceTransformer(name) would default to mean pooling)
    t = Transformer(a.model, max_seq_length=a.max_seq_length)
    model = SentenceTransformer(modules=[t, Pooling(t.get_embedding_dimension(), "cls")])
assert model[1].pooling_mode == "cls", "all runs must use CLS pooling"
model.max_seq_length = a.max_seq_length
evaluator = NanoBEIREvaluator()
key = "NanoBEIR_mean_cosine_ndcg@10"
results = {}
if a.zero_shot or a.recipe == "none":
    results["zero_shot"] = evaluator(model)
    print("ZERO-SHOT", results["zero_shot"][key])
if a.recipe != "none":
    if a.recipe == "msmarco":  # BM25 hard negatives, as in the RetroMAE fine-tuning setup (triplets)
        ds = load_dataset("sentence-transformers/msmarco-bm25", "triplet", split="train[:600000]")
        steps, lr = 4000, 2e-5
    else:
        ds = load_dataset("sentence-transformers/natural-questions", split="train[:100000]")
        steps, lr = 600, 5e-5
    args = SentenceTransformerTrainingArguments(
        output_dir=a.out, max_steps=steps, per_device_train_batch_size=128, learning_rate=lr, warmup_ratio=0.1,
        bf16=True, logging_steps=100, save_strategy="no", report_to="none", batch_sampler="no_duplicates", seed=a.seed,
    )  # fmt: skip
    SentenceTransformerTrainer(
        model=model, args=args, train_dataset=ds, loss=MultipleNegativesRankingLoss(model)
    ).train()
    results["finetuned"] = evaluator(model)
    print("FINETUNED", a.recipe, a.seed, results["finetuned"][key])
json.dump(results, open(a.out + "_results.json", "w"), default=float, indent=1)
