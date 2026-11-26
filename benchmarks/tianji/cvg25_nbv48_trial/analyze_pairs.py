"""Regenerate the original trial statistics or its figures and formatted report."""
import argparse
from pathlib import Path
import sys

TRIAL = Path(__file__).resolve().parent
sys.path.insert(0, str(TRIAL.parents[2]))
from handeye.paired_report import generate_report, summarize


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true")
    if parser.parse_args().plot:
        print(generate_report(TRIAL))
    else:
        summarize(TRIAL)
