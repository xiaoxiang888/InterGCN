"""Evaluation transforms for NTU two-person interaction sequences."""

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from .bone_pairs import ntu_pairs


def joint_features(sequence):
    """Apply the deterministic test crop and resample to 64 frames."""
    frames = sequence.shape[0]
    joints = sequence.reshape(frames, 2, 25, 3).transpose(3, 0, 2, 1)
    valid = int(np.sum(joints.sum(0).sum(-1).sum(-1) != 0))
    if valid == 0:
        raise ValueError("The sequence contains no valid skeleton frames.")
    margin = int((1 - 0.95) * valid / 2)
    clip = torch.tensor(joints[:, margin:valid - margin], dtype=torch.float32)
    clip = clip.permute(0, 2, 3, 1).contiguous().view(1, 1, 150, valid - 2 * margin)
    clip = F.interpolate(clip, size=(150, 64), mode="bilinear", align_corners=False)
    return clip.view(3, 25, 2, 64).permute(0, 3, 1, 2).contiguous()


def bone_features(joints):
    """Compute the directed NTU bone vectors from a batch of joint features."""
    bones = torch.zeros_like(joints)
    for child, parent in ntu_pairs:
        bones[:, :, :, child - 1] = joints[:, :, :, child - 1] - joints[:, :, :, parent - 1]
    return bones


class TestSequences(Dataset):
    """Read the test split in CTR-GCN NPZ format."""

    def __init__(self, path, classes):
        with np.load(path, allow_pickle=False) as archive:
            labels = archive["y_test"]
            self.sequences = archive["x_test"]
        if self.sequences.ndim != 3 or self.sequences.shape[2] != 150:
            raise ValueError("Expected x_test with shape [samples, frames, 150].")
        if labels.ndim != 2 or len(labels) != len(self.sequences) or not len(labels):
            raise ValueError("Expected one nonempty y_test row for each sequence.")
        if not np.all((labels > 0).sum(axis=1) == 1):
            raise ValueError("Expected one positive class per y_test row.")
        indices = np.where(labels > 0)[1]
        if labels.shape[1] == classes:
            self.labels = indices
        elif (classes, labels.shape[1]) in ((11, 60), (26, 120)):
            ids = list(range(49, 60))
            if classes == 26:
                ids.extend(range(105, 120))
            if not np.isin(indices, ids).all():
                raise ValueError("Use an interaction-only test split.")
            self.labels = np.searchsorted(ids, indices)
        else:
            raise ValueError("Label columns do not match the selected NTU interaction dataset.")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return joint_features(self.sequences[index]), int(self.labels[index])
