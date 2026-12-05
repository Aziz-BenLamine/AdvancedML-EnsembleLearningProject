"""Run the standard comparison and save stacking models for the app."""

from .data_loading import SPECS
from .evaluation import run_all
from .predict import train_and_save


def main():
    run_all(tune=False, corrected=True)
    for dataset_id, spec in SPECS.items():
        if spec.binary and spec.status == "included":
            train_and_save(dataset_id, "stacking")


if __name__ == "__main__":
    main()
