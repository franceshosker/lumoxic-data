"""CLI for lumoxic-data."""

import argparse
import json
import sys

from lumoxic_data.config import DataConfig
from lumoxic_data.generator import PhotonDataGenerator
from lumoxic_data.loader import DatasetLoader
from lumoxic_data.statistics import DatasetStats
from lumoxic_data.splits import Splitter


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Lumoxic Data — photon dataset toolkit")
    sub = parser.add_subparsers(dest="command")

    gen = sub.add_parser("generate", help="Generate photon datasets")
    gen.add_argument("--samples", type=int, default=1000)
    gen.add_argument("--bounces", type=int, default=16)
    gen.add_argument("--output", type=str, default="dataset.json")
    gen.add_argument("--format", choices=["json", "csv"], default="json")
    gen.add_argument("--seed", type=int, default=42)

    stats = sub.add_parser("stats", help="Show dataset statistics")
    stats.add_argument("path", type=str)

    split = sub.add_parser("split", help="Split dataset into train/test")
    split.add_argument("path", type=str)
    split.add_argument("--test-ratio", type=float, default=0.2)
    split.add_argument("--output-dir", type=str, default=".")

    cat = sub.add_parser("catalog", help="List datasets in directory")
    cat.add_argument("directory", type=str, default=".", nargs="?")

    args = parser.parse_args(argv)

    if args.command == "generate":
        config = DataConfig(seed=args.seed, max_bounces=args.bounces)
        gen = PhotonDataGenerator(config)
        samples = gen.generate(args.samples, args.bounces)
        if args.format == "csv":
            gen.save_csv(samples, args.output)
        else:
            gen.save(samples, args.output)
        print(f"Generated {len(samples)} samples -> {args.output}")

    elif args.command == "stats":
        samples = DatasetLoader.load_json(args.path)
        s = DatasetStats.summary(samples)
        print(json.dumps(s, indent=2))

    elif args.command == "split":
        samples = DatasetLoader.load_json(args.path)
        train, test = Splitter.train_test(samples, args.test_ratio)
        from pathlib import Path
        out = Path(args.output_dir)
        gen = PhotonDataGenerator()
        gen.save(train, out / "train.json")
        gen.save(test, out / "test.json")
        print(f"Split: {len(train)} train, {len(test)} test")

    elif args.command == "catalog":
        entries = DatasetLoader.catalog(args.directory)
        for e in entries:
            print(f"  {e['name']} ({e['format']}) — {e['samples']} samples")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
