# Lumoxic Data

Dataset toolkit for [Lumoxic AI](https://lumoxicai.me) photon computing research.

Generate, load, preprocess, split, and export photon bounce datasets for training Binary Bounce Engine models.

## Installation

```bash
pip install -e .
```

For development:
```bash
pip install -e ".[dev]"
```

## Quick Start

### Python API

```python
from lumoxic_data import PhotonDataGenerator, DatasetLoader, Preprocessor
from lumoxic_data.splits import Splitter
from lumoxic_data.statistics import DatasetStats

# Generate a dataset
gen = PhotonDataGenerator()
samples = gen.generate(1000, bounces=16)
gen.save(samples, "photon_dataset.json")

# Load and inspect
samples = DatasetLoader.load_json("photon_dataset.json")
print(DatasetStats.summary(samples))

# Preprocess
samples = Preprocessor.normalize_angles(samples)
samples = Preprocessor.pad_bits(samples, 16)
samples = Preprocessor.filter_by_entropy(samples, min_entropy=0.8)

# Split
train, test = Splitter.train_test(samples, test_ratio=0.2)

# Convert to numpy arrays
X_train, y_train = DatasetLoader.to_arrays(train)
```

### CLI

```bash
# Generate dataset
lumoxic-data generate --samples 5000 --bounces 16 --output data.json

# View statistics
lumoxic-data stats data.json

# Split into train/test
lumoxic-data split data.json --test-ratio 0.2 --output-dir splits/

# List available datasets
lumoxic-data catalog datasets/
```

## Architecture

```
lumoxic_data/
├── generator.py       # PhotonDataGenerator — synthetic data creation
├── loader.py          # DatasetLoader — JSON/CSV loading, catalog
├── preprocessor.py    # Preprocessor — normalize, filter, augment
├── transforms.py      # Transforms — bits to bytes/hex/int, feature matrices
├── splits.py          # Splitter — train/test, k-fold, stratified
├── statistics.py      # DatasetStats — summary, histograms, correlation
├── formats.py         # FormatConverter — JSONL, NPZ, binary export
├── config.py          # DataConfig dataclass
└── cli.py             # Command-line interface
```

## Data Format

Each sample contains:
- `wavelength` — photon wavelength in nm (380-780)
- `angle` — initial emission angle in degrees
- `bounces` — list of bounce angles from the Binary Bounce Engine
- `bits` — binary encoding (angle >= 45° → 1, < 45° → 0)
- `label` — majority bit classification (0 or 1)

## Tests

```bash
pytest tests/ -v
```

## License

MIT — Copyright 2026 Lumoxic AI
