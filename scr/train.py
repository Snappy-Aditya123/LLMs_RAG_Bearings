
import numpy as np
import pandas as pd
import gc

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder

import torch
import torch.nn.functional as F


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_PATH = Path(
    r"C:\Users\adity\Desktop\AI\heavy\LLMprojects"
    r"\BAllBearings\Data\paderborn"
)

SEED = 42

# --------------------------------------------------
# 2. Load datasets
# --------------------------------------------------

metadata = pd.read_parquet(
    BASE_PATH / "metadata.parquet",
    columns=["signal_id", "bearing_id", "fault_type"]
)

signals = pd.read_parquet(
    BASE_PATH / "signals" / "part-float64.parquet",
    columns=["signal_id", "signal"]
)

# --------------------------------------------------
# 3. Extract channel from signal_id using regex
# --------------------------------------------------

metadata["channel"] = metadata["signal_id"].str.extract(
    r"/([^/]+)$", expand=False
)

signals["channel"] = signals["signal_id"].str.extract(
    r"/([^/]+)$", expand=False
)

# --------------------------------------------------
# 4. Create metadata lookups
# --------------------------------------------------

label_lookup = dict(zip(
    metadata["signal_id"],
    metadata["fault_type"]
))

bearing_lookup = dict(zip(
    metadata["signal_id"],
    metadata["bearing_id"]
))

# Encode fault labels.
encoder = LabelEncoder()
encoder.fit(metadata["fault_type"])

label_to_id = {
    label: i for i, label in enumerate(encoder.classes_)
}

NUM_CLASSES = len(encoder.classes_)

# --------------------------------------------------
# 5. Create four channel datasets
# --------------------------------------------------

datasets = {
    "vibration": [],
    "current_1": [],
    "current_2": [],
    "operating": []
}

channel_mapping = {
    "vibration": "vibration",
    "phase_current_1": "current_1",
    "phase_current_2": "current_2",
    "force": "operating",
    "speed": "operating",
    "torque": "operating",
    "temperature": "operating"
}

for signal_id, signal, channel in signals[
    ["signal_id", "signal", "channel"]
].itertuples(index=False, name=None):

    if signal_id not in label_lookup:
        continue

    dataset_name = channel_mapping.get(channel)

    if dataset_name is None:
        continue

    fault_type = label_lookup[signal_id]

    sample = {
        "signal_id": signal_id,
        "signal": np.asarray(signal, dtype=np.float32),
        "fault_type": fault_type,
        "label": label_to_id[fault_type]
    }

    datasets[dataset_name].append(sample)

# --------------------------------------------------
# 6. Split by bearing_id: 50 / 10 / 40
# --------------------------------------------------

# Sort for reproducibility.
bearing_ids = np.array(
    sorted(metadata["bearing_id"].unique())
)

splitter = GroupShuffleSplit(
    n_splits=1,
    train_size=0.5,
    random_state=SEED
)

train_idx, remaining_idx = next(
    splitter.split(bearing_ids, groups=bearing_ids)
)

train_bearings = bearing_ids[train_idx]
remaining_bearings = bearing_ids[remaining_idx]

# Validation = 20% of remaining 50%.
splitter = GroupShuffleSplit(
    n_splits=1,
    train_size=0.2,
    random_state=SEED
)

val_idx, test_idx = next(
    splitter.split(
        remaining_bearings,
        groups=remaining_bearings
    )
)

val_bearings = remaining_bearings[val_idx]
test_bearings = remaining_bearings[test_idx]

# Convert to sets for efficient lookup.
train_bearings = set(train_bearings)
val_bearings = set(val_bearings)
test_bearings = set(test_bearings)

assert train_bearings.isdisjoint(val_bearings)
assert train_bearings.isdisjoint(test_bearings)
assert val_bearings.isdisjoint(test_bearings)

# --------------------------------------------------
# 7. Apply identical splits to all four datasets
# --------------------------------------------------

def split_dataset(dataset):
    splits = {
        "train": [],
        "val": [],
        "test": []
    }

    for sample in dataset:
        bearing_id = bearing_lookup[sample["signal_id"]]

        if bearing_id in train_bearings:
            splits["train"].append(sample)

        elif bearing_id in val_bearings:
            splits["val"].append(sample)

        else:
            splits["test"].append(sample)

    return splits

split_datasets = {
    name: split_dataset(dataset)
    for name, dataset in datasets.items()
}

# --------------------------------------------------
# 8. Extract individual datasets
# --------------------------------------------------

vibration_train = split_datasets["vibration"]["train"]
vibration_val = split_datasets["vibration"]["val"]
vibration_test = split_datasets["vibration"]["test"]

current_1_train = split_datasets["current_1"]["train"]
current_1_val = split_datasets["current_1"]["val"]
current_1_test = split_datasets["current_1"]["test"]

current_2_train = split_datasets["current_2"]["train"]
current_2_val = split_datasets["current_2"]["val"]
current_2_test = split_datasets["current_2"]["test"]

operating_train = split_datasets["operating"]["train"]
operating_val = split_datasets["operating"]["val"]
operating_test = split_datasets["operating"]["test"]

# --------------------------------------------------
# 9. Display dataset statistics
# --------------------------------------------------

print("Number of classes:", NUM_CLASSES)
print("Class mapping:", label_to_id)

for name, splits in split_datasets.items():
    print(f"\n{name.upper()}")

    total = sum(len(s) for s in splits.values())

    for split_name, samples in splits.items():
        percentage = 100 * len(samples) / total if total else 0

        print(
            f"{split_name:5s}: "
            f"{len(samples):5d} signals "
            f"({percentage:.1f}%)"
        )


# --------------------------------------------------
# 11. Release original large DataFrame
# --------------------------------------------------

del signals, metadata
gc.collect()

# processing the data using modelProcessing thing
from ModelPreprocessing import pad_high_channels, normalize_signals

def process_high_channel(
    dataset,
    target_length,
    crop_mode="center",
):
    processed_dataset = []

    for sample in dataset:
        signal = sample["signal"]

        # Normalize original signal
        signal = normalize_signals(signal, type="Z_score")

        # Pad or crop
        signal, mask = pad_high_channels(
            signal,
            target_length=target_length,
            crop_mode=crop_mode,
            padding_type="zero",
            pad_side="right",
        )

        processed_dataset.append({
            **sample,
            "signal": signal.astype(np.float32),
            "mask": mask,
        })

    return processed_dataset


HIGH_CHANNELS = ["vibration", "current_1", "current_2"]

# Set these based on your EDA
TARGET_LENGTHS = {
    "vibration": 64000,
    "current_1": 64000,
    "current_2": 64000,
}

processed_splits = {}

for channel in HIGH_CHANNELS:
    processed_splits[channel] = {}

    for split_name in ["train", "val", "test"]:

        dataset = split_datasets[channel][split_name]

        processed_splits[channel][split_name] = process_high_channel(
            dataset,
            target_length=TARGET_LENGTHS[channel],
            crop_mode="center",
        )



def process_operating_channel(dataset, num_windows=4):
    processed_dataset = []

    for sample in dataset:
        signal = sample["signal"]

        channel = sample["signal_id"].rsplit("/", 1)[-1]

        target_length = 1 if channel == "temperature" else 1000

        # Divide signal into four temporal windows
        windows = np.array_split(signal, num_windows)

        # Standardize window lengths using adaptive pooling
        windows = [
            F.adaptive_avg_pool1d(
                torch.as_tensor(
                    window, dtype=torch.float32
                ).reshape(1, 1, -1),
                target_length
            ).flatten().numpy()
            for window in windows
        ]

        processed_dataset.append({
            **sample,
            "signal": np.stack(windows).astype(np.float32)
        })

    return processed_dataset

operating_train = process_operating_channel(operating_train)
operating_val = process_operating_channel(operating_val)
operating_test = process_operating_channel(operating_test)


