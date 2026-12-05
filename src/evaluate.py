"""Run the small GridSearchCV comparison."""

from .evaluation import run_all


def main():
    run_all(tune=True, corrected=True)


if __name__ == "__main__":
    main()
