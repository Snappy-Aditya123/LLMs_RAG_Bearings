import numpy as np
import torch
from torch.utils.data import Dataset


class BearingDataset(Dataset):

    def __init__(self, processed_splits, operating_data, split):

        self.vibration = processed_splits["vibration"][split]
        self.current_1 = processed_splits["current_1"][split]
        self.current_2 = processed_splits["current_2"][split]

        self.operating_lookup = {
            sample["signal_id"]: sample["signal"]
            for sample in operating_data
        }

    def __len__(self):
        return len(self.vibration)

    def __getitem__(self, idx):

        sample = self.vibration[idx]

        recording_id = sample["signal_id"].rsplit("/", 1)[0]

        # High-frequency channels
        vibration = torch.from_numpy(
            sample["signal"]
        ).float().reshape(4, 16000)

        current_1 = torch.from_numpy(
            self.current_1[idx]["signal"]
        ).float().reshape(4, 16000)

        current_2 = torch.from_numpy(
            self.current_2[idx]["signal"]
        ).float().reshape(4, 16000)

        # Medium-frequency operating channels
        medium_signals = np.stack([
            self.operating_lookup[f"{recording_id}/force"],
            self.operating_lookup[f"{recording_id}/speed"],
            self.operating_lookup[f"{recording_id}/torque"]
        ], axis=1)

        medium_signals = torch.from_numpy(
            medium_signals
        ).float()

        # Temperature
        temperature = torch.from_numpy(
            self.operating_lookup[
                f"{recording_id}/temperature"
            ]
        ).float()

        label = torch.tensor(
            sample["label"],
            dtype=torch.long
        )

        return (
            vibration,
            current_1,
            current_2,
            medium_signals,
            temperature,
            label
        )