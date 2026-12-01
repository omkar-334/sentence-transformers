"""Run RetroMAE pre-training + downstream fine-tuning/eval on Modal. `modal run experiments/modal_run.py --model X --tag T`"""

from __future__ import annotations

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
    .add_local_dir(repo + "/experiments", "/repo/exp")
)
app = modal.App("retromae-exp", image=image)
vol = modal.Volume.from_name("retromae-out", create_if_missing=True)


@app.function(gpu="A100", timeout=4 * 3600, volumes={"/out": vol})
def run(model: str, tag: str, steps: int = 3000, bow: float = 0.0, ft_steps: int = 600, baseline_only: bool = False):
    import os
    import subprocess

    env = dict(os.environ)
    log = open(f"/out/{tag}.log", "w")

    def sh(cmd):
        print(">>", cmd, flush=True)
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        for line in p.stdout:
            print(line, end="")
            log.write(line)
        log.flush()
        assert p.wait() == 0

    if not baseline_only:
        sh(
            f"python /repo/ex/train_retromae.py --model {model} --output_dir /out/{tag} --max_steps {steps} --bow_loss_weight {bow}"
        )
        sh(f"python /repo/exp/finetune_eval.py /out/{tag}/final /out/{tag}_ft --steps {ft_steps}")
    else:
        sh(f"python /repo/exp/finetune_eval.py {model} /out/{tag}_ft --steps {ft_steps}")
    vol.commit()
    return open(f"/out/{tag}.log").read()[-6000:]


@app.local_entrypoint()
def main(model: str, tag: str, steps: int = 3000, bow: float = 0.0, ft_steps: int = 600, baseline_only: bool = False):
    out = run.remote(model, tag, steps, bow, ft_steps, baseline_only)
    open(f"{repo}/experiment_logs/{tag}.remote.txt", "w").write(out)
    print(out)
