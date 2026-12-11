"""Evaluate joint, bone or two-stream InterGCN checkpoints on an NTU interaction split."""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from intergcn.data import TestSequences, bone_features
from intergcn.model import Model


def load_model(path, classes, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    architecture = state.get("architecture", "channel")
    if "state_dict" in state:
        state = state["state_dict"]
    freeze_intra = architecture == "frozen_intra_no_gate"
    use_gate = architecture not in ("no_gate", "frozen_intra_no_gate")
    if architecture == "channel":
        gate, connectivity, first_layer = "channel", "full", 1
    elif architecture == "joint_layer7":
        gate, connectivity, first_layer = "joint", "pair", 7
    elif architecture == "scalar_joint_layer1":
        gate, connectivity, first_layer = "scalar_joint", "full", 1
    elif not use_gate:
        gate, connectivity, first_layer = "channel", "full", 1
        expected_classes = 11 if freeze_intra else 26
        if classes != expected_classes:
            raise ValueError("The selected dataset does not match this ablation checkpoint.")
    else:
        raise ValueError(f"Unknown checkpoint architecture: {architecture}")
    model = Model(num_class=26 if freeze_intra else classes, num_point=25, num_person=2,
                  graph="intergcn.graph.interaction_ntu_rgb_d.Graph",
                  graph_args={"labeling_mode": "spatial", "inter_connect": connectivity},
                  inter_gate=use_gate, freeze_intra=freeze_intra, inter_gate_type=gate, inter_reduction=16,
                  inter_start_layer=first_layer,
                  inter_init="graph" if gate == "channel" else "zero")
    if state and all(name.startswith("module.") for name in state):
        state = {name[len("module."):]: value for name, value in state.items()}
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


@torch.no_grad()
def evaluate(data, joint_model, bone_model, device):
    correct = total = 0
    for joints, labels in data:
        joints = joints.to(device)
        if joint_model is not None:
            scores = joint_model(joints)
        if bone_model is not None:
            bone_scores = bone_model(bone_features(joints))
            scores = bone_scores if joint_model is None else (scores + bone_scores) / 2
        # Use the last index in ascending score order for the top-1 prediction.
        predictions = scores.cpu().numpy().argsort(axis=1)[:, -1]
        correct += int((predictions == labels.numpy()).sum())
        total += len(labels)
    return correct, total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["ntu60", "ntu120"], required=True)
    parser.add_argument("--data", type=Path, required=True, help="Interaction-only test NPZ")
    parser.add_argument("--joint-weights", type=Path)
    parser.add_argument("--bone-weights", type=Path)
    parser.add_argument("--device", default="cpu", help="cpu, cuda:0, etc.")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.joint_weights is None and args.bone_weights is None:
        parser.error("Supply --joint-weights, --bone-weights, or both.")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    classes = 11 if args.dataset == "ntu60" else 26
    joint = load_model(args.joint_weights, classes, args.device) if args.joint_weights else None
    bone = load_model(args.bone_weights, classes, args.device) if args.bone_weights else None
    samples = TestSequences(args.data, classes)
    correct, total = evaluate(DataLoader(samples, batch_size=args.batch_size), joint, bone, args.device)
    print(f"Top-1: {correct}/{total} ({100 * correct / total:.4f}%)")


if __name__ == "__main__":
    main()
