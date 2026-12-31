"""Entry point for the Kaggle GPU notebook: train, then score base and tuned models.

Kaggle mounts the project (this folder, uploaded as a dataset) read-only under
/kaggle/input, so it is copied to /kaggle/working first. Everything worth keeping
ends up in /kaggle/working: the LoRA adapter, the training log and results/*.json.
"""

import glob
import os
import shutil
import subprocess

WORK = "/kaggle/working"


def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


src = os.path.dirname(glob.glob("/kaggle/input/**/schema.py", recursive=True)[0])
shutil.copytree(src, f"{WORK}/proj", dirs_exist_ok=True)
os.chdir(f"{WORK}/proj")
# Kaggle datasets skip subfolders, so the data files are uploaded at the top level.
os.makedirs("data", exist_ok=True)
for name in glob.glob("*.jsonl"):
    shutil.move(name, f"data/{name}")
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # one T4 is plenty; avoids multi-GPU surprises
os.environ["TOKENIZERS_PARALLELISM"] = "false"

sh("pip install -q -U peft bitsandbytes accelerate datasets")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")

# The v1 adapter is uploaded flat (Kaggle datasets skip subfolders); rebuild its folder.
os.makedirs("adapters/v1", exist_ok=True)
for name in glob.glob("v1_*"):
    shutil.move(name, "adapters/v1/" + name[len("v1_"):])

sh("python train.py --out out --epochs 1")
tests = "data/test.jsonl data/test_final.jsonl"
sh(f"python evaluate.py --name base --batch-size 16 --data {tests}")
sh(f"python evaluate.py --name base-detailed-prompt --detailed-prompt --batch-size 16 --data {tests}")
sh(f"python evaluate.py --name v1 --adapter adapters/v1 --batch-size 16 --data {tests}")
sh(f"python evaluate.py --name v2 --adapter out/adapter --batch-size 16 --data data/val.jsonl {tests}")

shutil.copytree("out/adapter", f"{WORK}/adapter", dirs_exist_ok=True)
shutil.copy("out/train_log.json", f"{WORK}/train_log.json")
shutil.copytree("results", f"{WORK}/results", dirs_exist_ok=True)
print("done", flush=True)
