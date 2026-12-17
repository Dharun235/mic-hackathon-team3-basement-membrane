"""Dice + cross-entropy + soft clDice (Shit et al., CVPR 2021) for thin lines.

Adapted from https://github.com/roanenicki/membraneai-mic-hackathon3 (MIT, Copyright (c) 2026 roanenicki)
"""

import torch
import torch.nn.functional as F

from review import IGNORE

CLDICE_WEIGHT = 0.3
SKELETON_STEPS = 10
MEMBRANE_WEIGHT = 3.0


def erode(x: torch.Tensor) -> torch.Tensor:
    return torch.min(-F.max_pool2d(-x, (3, 1), 1, (1, 0)), -F.max_pool2d(-x, (1, 3), 1, (0, 1)))


def opened(x: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(erode(x), 3, 1, 1)


def soft_skeleton(x: torch.Tensor) -> torch.Tensor:
    skeleton = F.relu(x - opened(x))
    for _ in range(SKELETON_STEPS):
        x = erode(x)
        delta = F.relu(x - opened(x))
        skeleton = skeleton + F.relu(delta - skeleton * delta)
    return skeleton


def share(part: torch.Tensor, whole: torch.Tensor) -> torch.Tensor:
    return (part.sum((2, 3)) + 1) / (whole.sum((2, 3)) + 1)


def membrane_loss(logits: torch.Tensor, label: torch.Tensor, use_cldice: bool) -> torch.Tensor:
    """`label` is 1 = membrane, 0 = not membrane, IGNORE = left out of every term."""
    judged = (label != IGNORE).float()
    target = label * judged
    probability = torch.sigmoid(logits) * judged
    dice = 1 - share(2 * probability * target, probability + target).mean()
    weight = torch.tensor([MEMBRANE_WEIGHT], device=logits.device)
    loss = dice + F.binary_cross_entropy_with_logits(logits, target, weight=judged, pos_weight=weight)
    if not use_cldice:
        return loss
    predicted_line, true_line = soft_skeleton(probability), soft_skeleton(target)
    precision = share(predicted_line * target, predicted_line)
    recall = share(true_line * probability, true_line)
    cldice = 1 - (2 * precision * recall / (precision + recall)).mean()
    return (1 - CLDICE_WEIGHT) * loss + CLDICE_WEIGHT * cldice
