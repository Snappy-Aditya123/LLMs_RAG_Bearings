
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder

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
from ModelPreprocessing import normalize_signals, pad_high_channels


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


from torch.utils.data import DataLoader
from utils import BearingDataset

train_dataset = BearingDataset(
    processed_splits, operating_train, "train"
)

val_dataset = BearingDataset(
    processed_splits, operating_val, "val"
)

test_dataset = BearingDataset(
    processed_splits, operating_test, "test"
)

BATCH_SIZE = 8

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# main train code ---------------------------------------------------


from pathlib import Path
from time import perf_counter

from model import BearingFaultModel
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch import nn

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EPOCHS = 50
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-2
PATIENCE = 10

USE_AMP = DEVICE.type == "cuda"

torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

model = BearingFaultModel(
    num_classes=NUM_CLASSES,
    num_tokens=64,
    embed_dim=128
).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=3
)

# Mixed-precision gradient scaler
scaler = torch.amp.GradScaler(
    "cuda",
    enabled=USE_AMP
)

CHECKPOINT_PATH = Path("checkpoints/best_bearing_model.pt")

CHECKPOINT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

print("Training device:", DEVICE)
print("Mixed precision:", USE_AMP)

print(
    "Trainable parameters:",
    f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}"
)

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler
):
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch in loader:

        vibration, current_1, current_2, medium, temp, labels = [
            tensor.to(DEVICE, non_blocking=True)
            for tensor in batch
        ]

        optimizer.zero_grad(set_to_none=True)

        # Mixed-precision forward pass
        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=USE_AMP
        ):

            embeddings, logits = model(
                vibration,
                current_1,
                current_2,
                medium,
                temp,
                return_logits=True
            )

            loss = criterion(logits, labels)

        # Scaled backward pass
        scaler.scale(loss).backward()

        # Unscale before gradient clipping
        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        # Update model parameters
        scaler.step(optimizer)
        scaler.update()

        # Accumulate metrics
        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size

        total_correct += (
            logits.argmax(dim=1) == labels
        ).sum().item()

        total_samples += batch_size

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples
    }


@torch.inference_mode()
def validate(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_predictions = []
    all_labels = []

    for batch in loader:

        vibration, current_1, current_2, medium, temp, labels = [
            tensor.to(DEVICE, non_blocking=True)
            for tensor in batch
        ]

        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=USE_AMP
        ):

            embeddings, logits = model(
                vibration,
                current_1,
                current_2,
                medium,
                temp,
                return_logits=True
            )

            loss = criterion(logits, labels)

        predictions = logits.argmax(dim=1)

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

        all_predictions.extend(
            predictions.cpu().tolist()
        )

        all_labels.extend(
            labels.cpu().tolist()
        )

    return {
        "loss": total_loss / total_samples,

        "accuracy": accuracy_score(
            all_labels,
            all_predictions
        ),

        "f1_macro": f1_score(
            all_labels,
            all_predictions,
            labels=list(range(NUM_CLASSES)),
            average="macro",
            zero_division=0
        ),

        "predictions": all_predictions,
        "labels": all_labels
    }


# main training loop which calls all functions ------------------------------------

history = {
    "train_loss": [],
    "train_accuracy": [],
    "val_loss": [],
    "val_accuracy": [],
    "val_f1": [],
    "learning_rate": []
}

best_val_loss = float("inf")
best_epoch = 0
patience_counter = 0

training_start = perf_counter()

for epoch in range(1, EPOCHS + 1):

    epoch_start = perf_counter()

    # Training
    train_metrics = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer,
        scaler
    )

    # Validation
    val_metrics = validate(
        model,
        val_loader,
        criterion
    )

    current_lr = optimizer.param_groups[0]["lr"]

    # Learning rate scheduling
    scheduler.step(val_metrics["loss"])

    # Store training history
    history["train_loss"].append(train_metrics["loss"])
    history["train_accuracy"].append(train_metrics["accuracy"])

    history["val_loss"].append(val_metrics["loss"])
    history["val_accuracy"].append(val_metrics["accuracy"])
    history["val_f1"].append(val_metrics["f1_macro"])

    history["learning_rate"].append(current_lr)

    epoch_time = perf_counter() - epoch_start

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train Loss: {train_metrics['loss']:.4f} | "
        f"Train Acc: {train_metrics['accuracy']:.2%} | "
        f"Val Loss: {val_metrics['loss']:.4f} | "
        f"Val Acc: {val_metrics['accuracy']:.2%} | "
        f"Val F1: {val_metrics['f1_macro']:.4f} | "
        f"LR: {current_lr:.2e} | "
        f"Time: {epoch_time:.2f}s"
    )

    # Save best model
    if val_metrics["loss"] < best_val_loss:

        best_val_loss = val_metrics["loss"]
        best_epoch = epoch
        patience_counter = 0

        torch.save({
            "epoch": epoch,

            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),

            "val_loss": best_val_loss,
            "val_accuracy": val_metrics["accuracy"],
            "val_f1": val_metrics["f1_macro"],

            "label_to_id": label_to_id,
            "history": history,

            "model_config": {
                "num_classes": NUM_CLASSES,
                "num_tokens": 64,
                "embed_dim": 128
            }

        }, CHECKPOINT_PATH)

        print("  Best model saved.")

    else:

        patience_counter += 1

        if patience_counter >= PATIENCE:

            print("\nEarly stopping triggered.")
            break

total_training_time = perf_counter() - training_start

print("\nTraining completed.")
print(f"Best epoch: {best_epoch}")
print(f"Best validation loss: {best_val_loss:.4f}")
print(f"Total training time: {total_training_time / 60:.2f} minutes")


# eval code  -----------------------------------
import matplotlib.pyplot as plt

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

final_metrics = validate(
    model,
    val_loader,
    criterion
)

print("\nFINAL VALIDATION RESULTS")
print("-" * 50)

print(f"Best epoch: {checkpoint['epoch']}")
print(f"Loss: {final_metrics['loss']:.4f}")
print(f"Accuracy: {final_metrics['accuracy']:.2%}")
print(f"Macro F1: {final_metrics['f1_macro']:.4f}")

class_names = [
    label
    for label, idx in sorted(
        label_to_id.items(),
        key=lambda item: item[1]
    )
]

print("\nClassification Report:")

print(
    classification_report(
        final_metrics["labels"],
        final_metrics["predictions"],
        labels=list(range(NUM_CLASSES)),
        target_names=class_names,
        zero_division=0
    )
)

validation_cm = confusion_matrix(
    final_metrics["labels"],
    final_metrics["predictions"],
    labels=list(range(NUM_CLASSES))
)

print("\nValidation Confusion Matrix:")
print(validation_cm)



from sklearn.metrics import ConfusionMatrixDisplay

fig, ax = plt.subplots(figsize=(7, 6))

ConfusionMatrixDisplay(
    confusion_matrix=validation_cm,
    display_labels=class_names
).plot(
    ax=ax,
    cmap="Blues",
    values_format="d"
)

ax.set_title("Validation Confusion Matrix")

plt.tight_layout()
plt.show()



history_df = pd.DataFrame(history)

history_df.index += 1
history_df.index.name = "epoch"

history_df.to_csv(
    CHECKPOINT_PATH.parent / "training_history.csv"
)