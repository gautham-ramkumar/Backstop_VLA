"""Can the grasp correction be predicted from what the robot sees?

Trains on approach frames from the perturbed shards and reports error on the clean
shard. Two models, so we know where the information comes from:
`state`: robot state + task only; `vision`: both cameras + state + task.
With WITH_DAGGER=1 it also trains on DIR/dagger/*.npz (vision only). Those frames come
from clean episodes, so its clean-shard numbers are no longer a held-out check.

    uv run python train_probe.py DIR

Reads DIR/probe_{train,clean}.npz and writes DIR/probe_vision[_dagger].pt.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

torch.manual_seed(0)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
N_TASKS = 10


class Probe(nn.Module):
    def __init__(self, vision: bool) -> None:
        super().__init__()
        self.vision = vision
        if vision:

            def block(i, o):
                return nn.Sequential(nn.Conv2d(i, o, 3, 2, 1), nn.BatchNorm2d(o), nn.ReLU())

            self.cnn = nn.Sequential(
                block(6, 32),
                block(32, 64),
                block(64, 128),
                block(128, 128),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
            )
        width = (128 if vision else 0) + 8 + N_TASKS
        self.head = nn.Sequential(nn.Linear(width, 256), nn.ReLU(), nn.Linear(256, 3))

    def forward(self, img, state, task):
        parts = [state, nn.functional.one_hot(task, N_TASKS).float()]
        if self.vision:
            parts.insert(0, self.cnn(img.permute(0, 3, 1, 2).float() / 255.0))
        return self.head(torch.cat(parts, 1))


def tensors(d, idx):
    return (
        torch.from_numpy(d["img"][idx]),
        torch.from_numpy(d["state"][idx]),
        torch.from_numpy(d["task"][idx]).long(),
        torch.from_numpy(d["y"][idx]),
    )


def augment(img):
    # Small shifts and brightness changes, so the model can't memorise exact pixels.
    dx, dy = np.random.randint(-4, 5, 2)
    img = torch.roll(img, shifts=(int(dy), int(dx)), dims=(1, 2)).float()
    return (img * torch.empty(img.shape[0], 1, 1, 1).uniform_(0.8, 1.2)).clamp(0, 255)


def evaluate(model, d, idx, batch=512):
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(idx), batch):
            img, st, tk, _ = tensors(d, idx[s : s + batch])
            out.append(model(img.to(DEV), st.to(DEV), tk.to(DEV)).cpu().numpy())
    return np.concatenate(out)


def report(name, pred, y):
    err = np.linalg.norm(pred - y, axis=1)
    dist = np.linalg.norm(y, axis=1)
    bins = [(0, 3), (3, 6), (6, 10), (10, 99)]
    by = "  ".join(f"{a}-{b}cm: {np.median(err[(dist >= a) & (dist < b)]):4.2f}" for a, b in bins)
    p90 = np.percentile(err, 90)
    return f"{name:22s} median {np.median(err):4.2f} cm  90th {p90:5.2f} | by true distance {by}"


def train(d, vision: bool, epochs: int):
    eps = np.unique(d["shard"].astype(str) + ":" + d["episode"].astype(str))
    rng = np.random.default_rng(0)
    val_eps = set(rng.choice(eps, size=len(eps) // 10, replace=False))
    key = d["shard"].astype(str) + ":" + d["episode"].astype(str)
    val = np.flatnonzero(np.isin(key, list(val_eps)))
    tr = np.flatnonzero(~np.isin(key, list(val_eps)))
    model = Probe(vision).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, 2e-3, total_steps=epochs * (len(tr) // 128 + 1)
    )
    best, best_state = 1e9, None
    for epoch in range(epochs):
        model.train()
        order = tr[rng.permutation(len(tr))]
        for s in range(0, len(tr), 128):
            idx = order[s : s + 128]
            img, st, tk, y = tensors(d, np.sort(idx))
            if vision:
                img = augment(img)
            loss = nn.functional.smooth_l1_loss(
                model(img.to(DEV), st.to(DEV), tk.to(DEV)), y.to(DEV)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        v = np.median(np.linalg.norm(evaluate(model, d, val) - d["y"][val], axis=1))
        if v < best:
            best, best_state = v, {k: t.clone() for k, t in model.state_dict().items()}
        print(
            f"  {'vision' if vision else 'state '} epoch {epoch:2d} val median {v:.2f} cm",
            flush=True,
        )
    model.load_state_dict(best_state)
    return model


def main() -> int:
    root = Path(sys.argv[1])
    tr = dict(np.load(root / "probe_train.npz"))
    dagger = (
        sorted((root / "dagger").glob("dagger_ep*.npz")) if os.environ.get("WITH_DAGGER") else []
    )
    if dagger:
        # Frames the learned nudge itself visited, labelled by the oracle (DAgger). Repeated
        # 3x so the states the nudge causes weigh more than its share of frame count.
        parts = [dict(np.load(f)) for f in dagger]
        new = {
            k: np.concatenate([q[k] for q in parts])
            for k in ("img", "state", "task", "y", "episode")
        }
        n = len(new["y"])
        print(f"adding {n} DAgger frames from {len(dagger)} episodes (x3)")
        for k in ("img", "state", "task", "y"):
            tr[k] = np.concatenate([tr[k]] + [new[k]] * 3)
        tr["episode"] = np.concatenate([tr["episode"]] + [new["episode"]] * 3)
        tr["shard"] = np.concatenate([tr["shard"], np.array(["dagger_clean"] * (3 * n))])
        tr["success"] = np.concatenate([tr["success"], np.zeros(3 * n, bool)])
    te = dict(np.load(root / "probe_clean.npz"))
    all_te = np.arange(len(te["y"]))
    fail = np.flatnonzero(~te["success"])
    lines = [
        report("predict zero (no nudge)", np.zeros_like(te["y"]), te["y"]),
        report("  ...failures only", np.zeros_like(te["y"][fail]), te["y"][fail]),
    ]
    for vision, epochs in ((True, 30),) if dagger else ((False, 30), (True, 30)):
        model = train(tr, vision, epochs)
        pred = evaluate(model, te, all_te)
        name = "vision+state" if vision else "state only"
        lines += [
            report(name, pred, te["y"]),
            report("  ...failures only", pred[fail], te["y"][fail]),
        ]
        if vision:
            tag = "_dagger" if dagger else ""
            torch.save(model.state_dict(), root / f"probe_vision{tag}.pt")
            np.save(root / f"probe_clean_pred{tag}.npy", pred)
    print("\nclean shard:")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
