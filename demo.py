import argparse
import time

import numpy as np
import torch
import matplotlib.pyplot as plt
from chronos import ChronosPipeline

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="runs/mixed/model")
parser.add_argument("--csv")
parser.add_argument("--actual")
parser.add_argument("--horizon", type=int, default=24)
parser.add_argument("--samples", type=int, default=100)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--output", default="demo.png")
args = parser.parse_args()

np.random.seed(args.seed)
torch.manual_seed(args.seed)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)

if args.csv:
    x = np.loadtxt(args.csv, delimiter=",").reshape(-1)
    y = (
        np.loadtxt(args.actual, delimiter=",").reshape(-1)
        if args.actual else None
    )
else:
    from datasets import load_dataset

    row = load_dataset(
        "autogluon/chronos_datasets",
        "monash_tourism_monthly",
        split="train",
    )[0]

    z = np.asarray(row["target"], dtype=float)
    x = z[:-args.horizon]
    y = z[-args.horizon:]

if y is not None and len(y) != args.horizon:
    raise ValueError("Actual values must match forecast horizon.")

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Model:", args.model)
print("Device:", device)
print("Historical observations:", len(x))
print("Forecast horizon:", args.horizon)
print("Forecast samples:", args.samples)

model = ChronosPipeline.from_pretrained(
    args.model,
    device_map=device,
    torch_dtype=torch.float32,
)

if device == "cuda":
    torch.cuda.synchronize()

start = time.perf_counter()

samples = model.predict(
    torch.tensor(x, dtype=torch.float32),
    prediction_length=args.horizon,
    num_samples=args.samples,
)[0].cpu().numpy()

if device == "cuda":
    torch.cuda.synchronize()

elapsed = time.perf_counter() - start

print("Forecast sample shape:", samples.shape)
print(f"Inference time: {elapsed:.3f} seconds")

q = np.quantile(samples, [0.1, 0.5, 0.9], axis=0)

k = min(100, len(x))
future = np.arange(args.horizon)

fig, ax = plt.subplots(figsize=(11, 5))

ax.plot(
    np.arange(-k, 0),
    x[-k:],
    label="Historical observations",
    color="steelblue",
)

ax.plot(
    future,
    q[1],
    label="Median forecast",
    color="darkorange",
    linewidth=2,
)

ax.fill_between(
    future,
    q[0],
    q[2],
    color="steelblue",
    alpha=0.25,
    label="80% prediction interval",
)

if y is not None:
    ax.plot(
        future,
        y,
        color="green",
        label="Actual observations",
    )

    coverage = np.mean((y >= q[0]) & (y <= q[2]))
    print(f"Empirical interval coverage: {coverage:.2%}")

ax.axvline(-0.5, color="gray", linestyle="--")
ax.set_title("Chronos Reproduction - Probabilistic Forecast")
ax.set_xlabel("Time step")
ax.set_ylabel("Observed value")
ax.legend()
ax.grid(alpha=0.15)

fig.tight_layout()
fig.savefig(args.output, dpi=200)
plt.close(fig)

print(f"Saved {args.output}")
