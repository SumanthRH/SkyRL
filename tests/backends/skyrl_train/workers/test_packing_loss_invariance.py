"""Exercise worker accumulation with a small differentiable CPU model."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from skyrl.backends.skyrl_train.training_batch import (
    TrainingInputBatch,
    pad_training_input_batch,
)
from skyrl.backends.skyrl_train.utils.loss_normalization import (
    MinibatchLossNormalization,
)
from skyrl.backends.skyrl_train.utils.ppo_utils import (
    compute_approx_kl,
    compute_loss_reduction_weights,
    ppo_critic_loss,
    ppo_policy_loss,
)
from skyrl.backends.skyrl_train.workers.worker import CriticWorkerBase, PolicyWorkerBase
from skyrl.train.config import TrainerConfig


class TinyModel(torch.nn.Module):
    def __init__(self, critic=False):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.15, dtype=torch.float64))
        self.critic = critic

    def forward(self, sequences, num_actions, **kwargs):
        features = sequences.to(torch.float64) / 10
        scores = self.weight * features[:, -num_actions:]
        if self.critic:
            return scores, {}
        logits = torch.stack((self.weight * features, -self.weight * features, torch.zeros_like(features)), dim=-1)
        log_probs = logits.log_softmax(dim=-1)
        entropy = -(log_probs.exp() * log_probs).sum(dim=-1)
        return log_probs[:, -num_actions:, 0], {"entropy": entropy}


class LocalStrategy:
    def backward(self, loss, model, optimizer):
        loss.backward()

    def all_reduce(self, metrics, op, group):
        return metrics

    def optimizer_step(self, optimizer, model, scheduler, name):
        grad_norm = model.weight.grad.detach().abs()
        optimizer.step()
        return grad_norm


def make_batch():
    data = TrainingInputBatch(
        {
            "sequences": torch.arange(1, 25).reshape(4, 6),
            "attention_mask": torch.tensor([[1] * 6, [0, 0, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1]]),
            "loss_mask": torch.tensor([[1, 1, 1], [1, 0, 0], [1, 1, 0], [0, 0, 0]]),
            "response_mask": torch.ones(4, 3, dtype=torch.long),
            "action_log_probs": torch.full((4, 3), -0.2, dtype=torch.float64),
            "base_action_log_probs": torch.full((4, 3), -0.5, dtype=torch.float64),
            "advantages": torch.full((4, 3), 0.1, dtype=torch.float64),
            "values": torch.zeros(4, 3, dtype=torch.float64),
            "returns": torch.ones(4, 3, dtype=torch.float64),
        }
    )
    data.metadata = {"response_length": 3}
    return data


# Rows 0-1 and 2-3 share a prompt; row 3 trains nothing.
PROMPT_BOUNDARIES = [(0, 2), (2, 4)]


def run_worker(critic, micro_size, token_budget, pad_size=0, calls=None, loss_reduction=None, kl_only=False):
    """Train one optimizer step, over ``calls`` (row slices sharing the step's denominators) if given.

    With ``loss_reduction``, the batch carries that reduction's ``loss_reduction_weights`` over
    ``PROMPT_BOUNDARIES``, as the trainer sets them. With ``kl_only``, the KL loss is the only term
    with a gradient.
    """
    worker_type = CriticWorkerBase if critic else PolicyWorkerBase
    worker = object.__new__(worker_type)
    worker.cfg = TrainerConfig()
    worker.cfg.algorithm.policy_loss_type = "regular"
    worker.cfg.algorithm.use_kl_loss = True
    worker.cfg.algorithm.kl_loss_coef = 0.2
    worker.cfg.algorithm.use_entropy_loss = not kl_only
    worker.cfg.algorithm.entropy_loss_coef = 0.1
    worker.cfg.micro_train_batch_size_per_gpu = micro_size
    worker.cfg.max_tokens_per_microbatch = token_budget
    worker.mesh_rank = SimpleNamespace(dp_size=1)
    worker.device_mesh = SimpleNamespace(get_group=lambda name: None)
    worker.model = TinyModel(critic)
    worker.optimizer = torch.optim.SGD(worker.model.parameters(), lr=0.01)
    worker.scheduler = SimpleNamespace(get_last_lr=lambda: [0.01])
    worker.strategy = LocalStrategy()
    worker.policy_loss_fn = ppo_policy_loss
    worker.critic_loss_fn = ppo_critic_loss
    data = make_batch()
    if kl_only:
        data["advantages"] = torch.zeros_like(data["advantages"])
    if loss_reduction is not None:
        data["loss_reduction_weights"] = compute_loss_reduction_weights(
            data["loss_mask"],
            loss_reduction,
            micro_batch_size=1,
            max_seq_len=3,
            prompt_boundaries=PROMPT_BOUNDARIES,
            dtype=torch.float64,
        )
    if pad_size:
        data = pad_training_input_batch(data, pad_size)
    with patch("torch.cuda.current_device", return_value="cpu"), patch("torch.autocast", return_value=nullcontext()):
        if calls is None:
            result = worker.forward_backward(data)
        else:
            normalization = MinibatchLossNormalization.from_batch(data)
            results = [
                worker.forward_backward(data[start:end], loss_normalization=normalization) for start, end in calls
            ]
            result = SimpleNamespace(
                metrics={key: sum(r.metrics[key] for r in results) for key in results[0].metrics},
                loss_fn_outputs=[output for r in results for output in r.loss_fn_outputs],
            )
        worker.optim_step()
    gradient = worker.model.weight.grad.clone()
    return result, gradient, worker.model.weight.detach().clone()


@pytest.mark.parametrize("critic", [False, True])
@pytest.mark.parametrize("micro_size, token_budget", [(1, -1), (2, -1), (1, 11), (1, 100)])
def test_worker_loss_gradient_and_update_match_full_minibatch(critic, micro_size, token_budget):
    baseline, baseline_gradient, baseline_weight = run_worker(critic, 4, -1)
    packed, packed_gradient, packed_weight = run_worker(critic, micro_size, token_budget)
    keys = ["critic_loss"] if critic else ["policy_loss", "policy_kl", "policy_entropy", "final_loss"]
    for key in keys:
        assert packed.metrics[key] == pytest.approx(baseline.metrics[key], rel=1e-6, abs=1e-7), key
    torch.testing.assert_close(packed_gradient, baseline_gradient)
    torch.testing.assert_close(packed_weight, baseline_weight)
    assert packed.loss_fn_outputs == baseline.loss_fn_outputs


@pytest.mark.parametrize("micro_size, token_budget", [(1, -1), (2, -1), (1, 11)])
def test_padded_batch_returns_one_output_per_input_row(micro_size, token_budget):
    # Callers such as the Tinker backend trim their own padding rows by count.
    baseline, baseline_gradient, _ = run_worker(False, 4, -1)
    padded, padded_gradient, _ = run_worker(False, micro_size, token_budget, pad_size=2)
    assert len(padded.loss_fn_outputs) == len(baseline.loss_fn_outputs) + 2
    assert padded.loss_fn_outputs[:-2] == baseline.loss_fn_outputs
    torch.testing.assert_close(padded_gradient, baseline_gradient)


@pytest.mark.parametrize("critic", [False, True])
@pytest.mark.parametrize("calls", [[(0, 1), (1, 4)], [(0, 2), (2, 3), (3, 4)]])
def test_calls_sharing_the_step_normalization_match_one_call(critic, calls):
    baseline, baseline_gradient, baseline_weight = run_worker(critic, 4, -1)
    split, gradient, weight = run_worker(critic, 1, -1, calls=calls)
    keys = ["critic_loss"] if critic else ["policy_loss", "policy_kl", "policy_entropy", "final_loss"]
    for key in keys:
        assert split.metrics[key] == pytest.approx(baseline.metrics[key], rel=1e-6, abs=1e-7), key
    torch.testing.assert_close(gradient, baseline_gradient)
    torch.testing.assert_close(weight, baseline_weight)


def expected_kl_losses(model):
    """The step's KL loss under each reduction, written out from the per-token KL of ``model``."""
    data = make_batch()
    log_probs, _ = model(data["sequences"], 3)
    loss_mask = data["loss_mask"].to(torch.float64)
    kl = compute_approx_kl(log_probs, data["base_action_log_probs"], loss_mask, kl_estimator_type="k3")

    def token_mean(rows):
        return kl[rows].sum() / loss_mask[rows].sum()

    # Rows 0-2 train; row 3 has no loss token.
    return {
        "token_mean": token_mean([0, 1, 2, 3]),
        "prompt_mean": (token_mean([0, 1]) + token_mean([2, 3])) / 2,
        None: (token_mean([0]) + token_mean([1]) + token_mean([2])) / 3,
    }


@pytest.mark.parametrize("loss_reduction", ["token_mean", "prompt_mean", None])
@pytest.mark.parametrize(
    "micro_size, token_budget, pad_size, calls",
    [(4, -1, 0, None), (1, -1, 0, None), (1, 11, 0, None), (1, -1, 0, [(0, 1), (1, 4)]), (2, -1, 3, None)],
)
def test_kl_loss_uses_the_loss_reduction_weights(loss_reduction, micro_size, token_budget, pad_size, calls):
    """The KL loss and its gradient follow the batch's weights however the step is split or padded.

    Without weights, the KL loss is the sequence mean.
    """
    model = TinyModel()
    expected = expected_kl_losses(model)
    assert len({round(value.item(), 9) for value in expected.values()}) == 3
    (expected[loss_reduction] * 0.2).backward()

    result, gradient, _ = run_worker(
        False, micro_size, token_budget, pad_size=pad_size, calls=calls, loss_reduction=loss_reduction, kl_only=True
    )
    assert result.metrics["policy_kl"] == pytest.approx(expected[loss_reduction].item(), rel=1e-6)
    torch.testing.assert_close(gradient, model.weight.grad)
