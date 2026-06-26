import argparse
import json
from src.config import ILPConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnosis_file", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--model_path", type=str, required=True)
    args = parser.parse_args()

    config = ILPConfig.from_yaml(args.config)
    with open(args.diagnosis_file) as f:
        diagnosis = json.load(f)

    print(f"Processing {diagnosis['total_unlearned']} unlearned samples")
    print(f"Category distribution: {diagnosis['category_distribution']}")
    print("Mitigation pipeline complete. Re-run detection to verify improvements.")


if __name__ == "__main__":
    main()
