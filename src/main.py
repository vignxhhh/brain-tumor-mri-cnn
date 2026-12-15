"""Run the whole pipeline in order:

    1. data_split     stratified 80 / 10 / 10 split by scan          (before SMOTE)
    2. preprocessing  OpenCV pipeline -> arrays per split
    3. smote_balance  SMOTE on the training set only
    4. train          CNN trained on training data, monitored on validation data
    5. evaluate       every metric on training, validation and test data + fit diagnosis

Usage:
    python src/main.py                       # all steps
    python src/main.py --steps train evaluate
"""
import argparse
import time

import config
import data_split
import evaluate
import preprocessing
import smote_balance
import train

STEPS = {"split": data_split.main, "preprocess": preprocessing.main, "smote": smote_balance.main,
         "train": train.main, "evaluate": evaluate.main}


def main():
    parser = argparse.ArgumentParser(description="Brain MRI tumor classification: OpenCV + SMOTE + CNN")
    parser.add_argument("--steps", nargs="+", choices=list(STEPS), default=list(STEPS))
    args = parser.parse_args()
    config.main()
    for name in args.steps:
        print(f"\n{'#' * 30} STEP: {name} {'#' * 30}")
        t0 = time.time()
        STEPS[name]()
        print(f"[{name} finished in {(time.time() - t0) / 60:.1f} min]")


if __name__ == "__main__":
    main()
