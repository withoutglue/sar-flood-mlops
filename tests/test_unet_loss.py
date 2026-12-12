"""The training loss: BCE + Dice on labelled pixels only; label -1 is ignored."""

import torch

from sarflood.train import masked_bce_dice_loss

LABELS = torch.tensor([[[1, 0], [-1, 1]]], dtype=torch.int16)


def loss_and_grad(logits: torch.Tensor, labels: torch.Tensor):
    logits = logits.clone().requires_grad_(True)
    loss = masked_bce_dice_loss(logits, labels)
    loss.backward()
    return loss.item(), logits.grad


def test_ignored_pixels_change_neither_loss_nor_gradient():
    logits = torch.tensor([[[2.0, -1.0], [5.0, 0.5]]])
    other = logits.clone()
    other[0, 1, 0] = -40.0  # the ignored pixel only

    loss, grad = loss_and_grad(logits, LABELS)
    other_loss, other_grad = loss_and_grad(other, LABELS)

    assert loss == other_loss
    assert torch.equal(grad, other_grad)
    assert grad[0, 1, 0] == 0


def test_a_right_prediction_scores_lower_than_a_wrong_one():
    right = torch.tensor([[[8.0, -8.0], [0.0, 8.0]]])
    assert masked_bce_dice_loss(right, LABELS) < masked_bce_dice_loss(-right, LABELS)
    assert masked_bce_dice_loss(right, LABELS) < 0.01


def test_a_patch_with_no_labelled_pixels_gives_zero_loss():
    loss = masked_bce_dice_loss(torch.zeros(1, 2, 2), torch.full((1, 2, 2), -1))
    assert loss.item() == 0.0
