"""Run the full pipeline on a Kaggle GPU as a Python *script* kernel (not a notebook).

Paste this file into a Kaggle Script (Code -> New Notebook -> File -> Editor type: Script), attach the
"Brain MRI Images" dataset, set Accelerator = GPU T4 and Internet = On, then Save Version -> Save & Run All.

It downloads the project code from GitHub, installs imbalanced-learn (for SMOTE) and runs each step of
src/main.py in its own process, so memory is released between steps. Results end up in /kaggle/working/outputs.
"""
import os
import shutil
import subprocess
import sys

REPO = "https://github.com/vignxhhh/brain-tumor-mri-cnn.git"
CODE_DIR = "/kaggle/working/code"
OUT_DIR = "/kaggle/working/outputs"
STEPS = ["split", "preprocess", "smote", "train", "evaluate"]


def run(cmd, **kw):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


def main():
    run([sys.executable, "-m", "pip", "install", "-q", "imbalanced-learn"])
    if os.path.isdir(CODE_DIR):
        shutil.rmtree(CODE_DIR)
    run(["git", "clone", "--depth", "1", REPO, CODE_DIR])
    env = {**os.environ, "OUT_DIR": OUT_DIR, "PYTHONUNBUFFERED": "1", "TF_CPP_MIN_LOG_LEVEL": "2"}
    for step in STEPS:
        run([sys.executable, "src/main.py", "--steps", step], cwd=CODE_DIR, env=env)
    # Keep the downloadable output small: drop the large intermediate arrays and image cache
    for name in os.listdir(OUT_DIR):
        if name == "arrays" or name.startswith("preprocessed_"):
            shutil.rmtree(os.path.join(OUT_DIR, name), ignore_errors=True)
    shutil.rmtree(CODE_DIR, ignore_errors=True)
    print("Done. Results are in", OUT_DIR)


if __name__ == "__main__":
    main()
