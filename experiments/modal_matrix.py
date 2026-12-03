"""Replication / ablation matrix on Modal. `modal run --detach experiments/modal_matrix.py`

Every job: optional RetroMAE pre-training on the MS MARCO corpus, then MNRL fine-tuning runs, each evaluated on NanoBEIR (13).
"""

from __future__ import annotations

import json

import modal

repo = "/Users/omkarkabde/Desktop/sentence-transformers"
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "transformers", "datasets", "accelerate", "scikit-learn")
    .add_local_dir(repo + "/sentence_transformers", "/repo/sentence_transformers", copy=True)
    .add_local_file(repo + "/pyproject.toml", "/repo/pyproject.toml", copy=True)
    .add_local_file(repo + "/README.md", "/repo/README.md", copy=True)
    .run_commands("pip install '/repo[train]'")
    .add_local_dir(repo + "/examples/sentence_transformer/unsupervised_learning/RetroMAE", "/repo/ex")
    .add_local_file(repo + "/experiments/finetune_eval.py", "/repo/finetune_eval.py")
)
app = modal.App("retromae-matrix", image=image)
vol = modal.Volume.from_name("retromae-out", create_if_missing=True)
BERT, MBERT = "google-bert/bert-base-uncased", "answerdotai/ModernBERT-base"

# name -> (model, pretrain args or None, [(recipe, seed), ...])
MSM3 = [("msmarco", 0), ("msmarco", 1), ("msmarco", 2)]
JOBS = {
    "bert_baseline": (BERT, None, MSM3 + [("nq", 0)]),
    "bert_retromae16k": (BERT, "--max_steps 16000", MSM3 + [("nq", 0)]),
    "bert_retromae3k": (BERT, "--max_steps 3000", [("msmarco", 0)]),  # 1: scale
    "bert_dupmae16k": (BERT, "--max_steps 16000 --bow_loss_weight 1.0", [("msmarco", 0)]),
    "bert_headinit16k": (BERT, "--max_steps 16000 --init_head_from_mlm", [("msmarco", 0)]),  # 5: implementation
    "bert_len256_16k": (BERT, "--max_steps 16000 --max_seq_length 256", [("msmarco", 0)]),  # 4: sequence length
    "modernbert_baseline": (MBERT, None, [("msmarco", 0), ("nq", 0)]),  # 3: base model, 2: recipe
    "modernbert_retromae16k": (MBERT, "--max_steps 16000", [("msmarco", 0), ("nq", 0)]),
    # corrected baselines: the *_baseline jobs above ran with mean pooling by mistake; these use CLS like every other run
    "bert_baseline_cls": (BERT, None, MSM3 + [("nq", 0)]),
    "modernbert_baseline_cls": (MBERT, None, [("msmarco", 0), ("nq", 0)]),
}


@app.function(gpu="A100-80GB", timeout=12 * 3600, volumes={"/out": vol})
def job(name: str):
    import os
    import subprocess

    model, pre, fts = JOBS[name]
    log = open(f"/out/{name}.log", "a")

    def sh(cmd):
        print(">>", cmd, flush=True)
        log.write(f">> {cmd}\n")
        p = subprocess.Popen(
            cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=dict(os.environ)
        )
        for line in p.stdout:
            if "it/s]" in line or "s/it]" in line:
                continue  # skip progress-bar spam
            print(line, end="")
            log.write(line)
        log.flush()
        assert p.wait() == 0, cmd

    init = model
    if pre:
        sh(
            f"python /repo/ex/train_retromae.py --model {model} --output_dir /out/{name} --batch_size 128 --num_samples 2200000 {pre}"
        )
        init = f"/out/{name}/final"
    out = {}
    if pre is None:
        sh(f"python /repo/finetune_eval.py {init} /out/{name}_zs")
        out["zero_shot"] = json.load(open(f"/out/{name}_zs_results.json"))["zero_shot"]["NanoBEIR_mean_cosine_ndcg@10"]
    else:
        sh(f"python /repo/finetune_eval.py {init} /out/{name}_zs --zero_shot --recipe none")
        out["zero_shot"] = json.load(open(f"/out/{name}_zs_results.json"))["zero_shot"]["NanoBEIR_mean_cosine_ndcg@10"]
    for recipe, seed in fts:
        sh(f"python /repo/finetune_eval.py {init} /out/{name}_{recipe}{seed} --recipe {recipe} --seed {seed}")
        r = json.load(open(f"/out/{name}_{recipe}{seed}_results.json"))["finetuned"]
        out[f"{recipe}_seed{seed}"] = r["NanoBEIR_mean_cosine_ndcg@10"]
        json.dump(r, open(f"/out/{name}_{recipe}{seed}_full.json", "w"))
    json.dump(out, open(f"/out/{name}_summary.json", "w"))
    vol.commit()
    return out


@app.local_entrypoint()
def main(only: str = ""):
    names = only.split(",") if only else list(JOBS)
    calls = {n: job.spawn(n) for n in names}
    res = {}
    for n, c in calls.items():
        res[n] = c.get()
        json.dump(res, open(f"{repo}/experiment_logs/matrix_summary.json", "w"), indent=1)
        print(n, res[n], flush=True)
