import argparse
from src.config import ILPConfig
from src.data.loader import load_sft_dataset
from src.sft.trainer import SFTTrainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--dataset", type=str, default="tatsu-lab/alpaca")
    parser.add_argument("--split", type=str, default="train[:500]")
    parser.add_argument("--output", type=str, default="./checkpoints/sft")
    args = parser.parse_args()

    config = ILPConfig.from_yaml(args.config)
    ds = load_sft_dataset(args.dataset, split=args.split)
    print(f"Loaded {len(ds)} samples from {args.dataset}")

    trainer = SFTTrainer(config)
    model = trainer.train(ds)
    model.save_pretrained(args.output)
    trainer.tokenizer.save_pretrained(args.output)
    print(f"SFT model saved to {args.output}")


if __name__ == "__main__":
    main()
