# RetroMAELoss experiment logs

Supporting material for the `RetroMAELoss` PR (huggingface/sentence-transformers#3748). Everything here was run on Modal (A100) with the code in the PR branch `feat/retromae-loss`. Not meant to be merged.

## Reproduce
```
modal run --detach experiments/modal_matrix.py
```
`experiments/modal_matrix.py` defines 8 jobs. Each one optionally pre-trains with `RetroMAELoss` on MS MARCO passages (`examples/.../RetroMAE/train_retromae.py`), then fine-tunes with MNRL (`experiments/finetune_eval.py`) and evaluates on NanoBEIR (all 13 datasets, mean cosine nDCG@10).
`experiments/modal_run.py` is the earlier, smaller script used for the first ModernBERT runs.

## Files
| File | What it is |
|---|---|
| `volume/<job>_summary.json` | Final scores of one matrix job: `zero_shot` (before fine-tuning) and `<recipe>_seed<N>` (after fine-tuning; `msmarco` = 4000 steps on 600k BM25 hard-negative triplets, `nq` = 600 steps on 100k NQ pairs) |
| `matrix.local.log` | Client-side output of the matrix run (the Modal client lost its connection partway, so it is incomplete; the summaries are the source of truth) |
| `bert_baseline.volume.log`, `bert_retromae16k.volume.log` | Full training/eval logs of those two jobs, including loss curves (`encoder_mlm`, `decoder_mlm`) |
| `modernbert_{baseline,retromae,dupmae}.local.log` + `*.remote.txt` | First, smaller ModernBERT runs (3000 steps, 200k passages, 6 NanoBEIR datasets, NQ fine-tune). Not comparable to the matrix numbers; mean-pooled baseline, see below |

## Matrix results (NanoBEIR-13 nDCG@10, all runs CLS pooling)
| Job | Zero-shot | Fine-tuned (msmarco; seeds 0/1/2) | Fine-tuned (nq) |
|---|---|---|---|
| bert_baseline_cls | 0.0737 | 0.4381 / 0.4413 / 0.4409 | 0.4411 |
| bert_retromae16k | 0.3608 | 0.4606 / 0.4550 / 0.4627 | 0.4663 |
| bert_retromae3k | 0.3500 | 0.4511 | |
| bert_dupmae16k | 0.3663 | 0.4532 | |
| bert_headinit16k | 0.3525 | 0.4626 | |
| bert_len256_16k | 0.3618 | 0.4581 | |
| modernbert_baseline_cls | 0.0283 | 0.4053 | 0.4666 |
| modernbert_retromae16k | 0.2198 | 0.4187 | 0.4764 |

## Known error in the first baselines (superseded)
`bert_baseline_summary.json` and `modernbert_baseline_summary.json`, and the first small ModernBERT runs (`modernbert_*.local.log`, `*.remote.txt`), are **superseded**: those baselines were built with `SentenceTransformer("<hub name>")`, which uses **mean** pooling, while the RetroMAE models use CLS pooling. That made the RetroMAE gain look larger (BERT: mean-pooled baseline 0.428 vs CLS baseline 0.440). `experiments/finetune_eval.py` now builds plain Hub models explicitly with CLS pooling and asserts it; the `*_baseline_cls*` files are the corrected runs. The RetroMAE-only ablations (3k, DupMAE, head init, seq 256) are unaffected.

Caveats: one pre-training run per config (seeds only vary the fine-tuning), NanoBEIR instead of full BEIR, 16k pre-training steps at batch 128 (<1 epoch of 2.2M passages). `matrix_cls_baselines.local.log` is the client log of the corrected baseline run; it stops updating partway, the summaries are the source of truth.

## Notebook
`notebooks/retromae_demo.ipynb`: shortened version (3k pre-training steps + the same fine-tune, baseline vs RetroMAE, 13 NanoBEIR datasets). Needs a ~40 GB GPU (Colab A100), about 50 minutes. A full run on an A100-40GB gave zero-shot 0.074 -> 0.352 and fine-tuned 0.436 -> 0.449.
