"""Train an isotropic noise-conditioned score network on a synthetic 3D Gaussian."""

import json
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
SEED = 0
EVAL_SEED = 1
STEPS = 3_000
BATCH_SIZE = 256
TRAIN_POINTS = 4_096
EVAL_POINTS = 16_384
LEARNING_RATE = 0.001
NOISE_LEVELS = (0.2, 0.4, 0.8, 1.2)
CLEAN_STD = (0.4, 0.65, 1.0)


class ToyScoreNetwork(nn.Module):
    def __init__(self, feature_dim=0):
        super().__init__()
        self.noise_predictor = nn.Sequential(
            nn.Linear(4 + feature_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 3),
        )

    def forward(self, noisy, sigma, features=None):
        inputs = (noisy, sigma.log())
        if features is not None:
            inputs += (features,)
        return self.noise_predictor(torch.cat(inputs, dim=-1))


def train(model, optimizer, levels, clean_std):
    rng = torch.Generator().manual_seed(SEED)
    clean_pool = torch.randn(TRAIN_POINTS, 3, generator=rng) * clean_std
    losses = []
    for _ in range(STEPS):
        rows = torch.randint(TRAIN_POINTS, (BATCH_SIZE,), generator=rng)
        sigma = levels[torch.randint(len(levels), (BATCH_SIZE,), generator=rng)].unsqueeze(1)
        epsilon = torch.randn(BATCH_SIZE, 3, generator=rng)
        noisy = clean_pool[rows] + sigma * epsilon
        prediction = model(noisy, sigma)
        # Predicting epsilon minimizes the sigma-squared weighted score matching loss.
        loss = (prediction - epsilon).square().sum(dim=1).mean()
        if not torch.isfinite(loss):
            raise RuntimeError("Encountered a nonfinite DSM loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


@torch.no_grad()
def evaluate(model, clean_std):
    rng = torch.Generator().manual_seed(EVAL_SEED)
    clean = torch.randn(EVAL_POINTS, 3, generator=rng) * clean_std
    epsilon = torch.randn(EVAL_POINTS, 3, generator=rng)
    scores = []
    for level in NOISE_LEVELS:
        sigma = torch.full((EVAL_POINTS, 1), level)
        variance = sigma.square()
        noisy = clean + sigma * epsilon
        score = -model(noisy, sigma) / sigma
        exact_score = -noisy / (clean_std.square() + variance)

        denoised = noisy + variance * score
        exact_denoised = noisy + variance * exact_score
        noisy_rmse = (noisy - clean).square().mean().sqrt().item()
        denoised_rmse = (denoised - clean).square().mean().sqrt().item()
        scores.append({
            "sigma": level,
            "score_relative_rmse": ((score - exact_score).square().mean()
                                    / exact_score.square().mean()).sqrt().item(),
            "score_mean_cosine": F.cosine_similarity(score, exact_score, dim=-1).mean().item(),
            "noisy_coordinate_rmse": noisy_rmse,
            "denoised_coordinate_rmse": denoised_rmse,
            "oracle_coordinate_rmse": (exact_denoised - clean).square().mean().sqrt().item(),
            "rmse_reduction_pct": 100 * (1 - denoised_rmse / noisy_rmse),
        })
    return scores


def main():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    levels = torch.tensor(NOISE_LEVELS)
    clean_std = torch.tensor(CLEAN_STD)
    model = ToyScoreNetwork()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    run = Path(mkdtemp(dir=runs, prefix="NCSN-iso-toy-"))
    print(f"Run: {run}", flush=True)
    config = {
        "device": "cpu",
        "torch": torch.__version__,
        "seed": SEED,
        "evaluation_seed": EVAL_SEED,
        "training_points": TRAIN_POINTS,
        "evaluation_points": EVAL_POINTS,
        "clean_std_xyz": CLEAN_STD,
        "noise_std_levels": NOISE_LEVELS,
        "noise_parallel_to_perpendicular_ratio": 1.0,
        "model_hidden_widths": [64, 64],
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "steps": STEPS,
        "batch_size": BATCH_SIZE,
    }
    (run / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    start = perf_counter()
    losses = train(model, optimizer, levels, clean_std)
    training_seconds = perf_counter() - start
    model.eval()
    metrics = evaluate(model, clean_std)
    torch.save(model.state_dict(), run / "model.pth")
    results = {
        "training_seconds": training_seconds,
        "first_100_steps_mean_dsm": sum(losses[:100]) / 100,
        "last_100_steps_mean_dsm": sum(losses[-100:]) / 100,
        "levels": metrics,
        "denoising_improved_at_all_levels": all(m["rmse_reduction_pct"] > 0 for m in metrics),
        "checkpoint": "model.pth",
    }
    summary = json.dumps(results, indent=2, allow_nan=False)
    (run / "results.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
