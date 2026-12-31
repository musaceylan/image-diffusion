"""Learn to reverse a Gaussian noise process on tiny geometric images."""
import argparse

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

STEPS = 64
BETA = torch.linspace(.001, .16, STEPS)
ALPHA = 1 - BETA
KEEP = ALPHA.cumprod(0)


def shapes(n):
    y, x = torch.meshgrid(torch.arange(8), torch.arange(8), indexing="ij")
    cx, cy = torch.randint(2, 6, (2, n, 1, 1))
    dx, dy = (x - cx).abs(), (y - cy).abs()
    diamond = dx + dy <= 2
    cross = (dx * dy == 0) & (dx + dy <= 2)
    mask = torch.where(torch.rand(n, 1, 1) < .5, diamond, cross)
    return mask.flatten(1).float() * 2 - 1


def corrupt(clean, t, noise):
    a = KEEP[t, None]
    return a.sqrt() * clean + (1 - a).sqrt() * noise


class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.time = nn.Embedding(STEPS, 16)
        self.layers = nn.Sequential(nn.Linear(80, 192), nn.SiLU(),
                                    nn.Linear(192, 192), nn.SiLU(), nn.Linear(192, 64))

    def forward(self, x, t):
        return self.layers(torch.cat([x, self.time(t)], dim=1))


def train(iterations):
    model = Denoiser()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    for i in range(iterations):
        clean = shapes(128)
        t = torch.randint(STEPS, (len(clean),))
        noise = torch.randn_like(clean)
        loss = F.binary_cross_entropy_with_logits(
            model(corrupt(clean, t, noise), t), (clean + 1) / 2)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if i in (0, iterations - 1):
            print(f"Update {i + 1}: pixel BCE = {loss.item():.3f}")
    return model.eval()


@torch.no_grad()
def sample(model, count):
    x = torch.randn(count, 64)
    for i in reversed(range(STEPS)):
        logits = model(x, torch.full((count,), i))
        # Estimate clean pixels, then use the Gaussian posterior for the previous step.
        clean = 2 * logits.sigmoid() - 1
        if i == 0:
            return clean
        prev = KEEP[i - 1]
        mean = (prev.sqrt() * BETA[i] * clean + ALPHA[i].sqrt() * (1 - prev) * x) / (1 - KEEP[i])
        variance = BETA[i] * (1 - prev) / (1 - KEEP[i])
        x = mean + variance.sqrt() * torch.randn_like(x)


def grid(samples):
    tiles = F.pad(samples.reshape(4, 4, 8, 8), (1, 1, 1, 1), value=-.65)
    pixels = tiles.permute(0, 2, 1, 3).reshape(40, 40)
    return Image.fromarray(((pixels + 1) * 127.5).byte().numpy()).resize(
        (400, 400), Image.Resampling.NEAREST)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", default="samples.png")
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("updates must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    network = train(args.updates)
    torch.manual_seed(args.seed + 1)
    grid(sample(network, 16)).save(args.output)
