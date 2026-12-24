"""Matched training, validation checkpointing and paired test evaluation."""
from copy import deepcopy
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def modality_mask(n, probability, rng):
    """TP policy: drop branches independently, restoring one if both disappear."""
    keep = torch.rand(n, 2, generator=rng) >= probability
    empty = torch.where(~keep.any(1))[0]
    keep[empty, torch.randint(0, 2, (len(empty),), generator=rng)] = True
    return keep.float()


@torch.no_grad()
def predict_logits(net, split, batch_size, mask=None):
    net.eval()
    out = []
    for start in range(0, len(split.y), batch_size):
        idx = slice(start, start + batch_size)
        inputs = split.inputs(net.uses_clip, idx)
        out.append(net(*inputs, mask=None if mask is None else mask[idx]))
    return torch.cat(out)


def fit(net, train, valid, cfg, seed, dropout=0.):
    """Keep data order independent of the random draws used by modality dropout."""
    if not 0 <= dropout < 1:
        raise ValueError("Dropout probability must be in [0, 1).")
    order = torch.Generator().manual_seed(seed)
    masks = torch.Generator().manual_seed(seed + 10000)
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=1e-4)
    best_loss, state, history = float("inf"), None, []
    for epoch in range(1, cfg.epochs + 1):
        net.train()
        total = 0.
        for idx in torch.randperm(len(train.y), generator=order).split(cfg.batch_size):
            keep = modality_mask(len(idx), dropout, masks) if dropout else None
            optimizer.zero_grad(set_to_none=True)
            logits = net(*train.inputs(net.uses_clip, idx), mask=keep)
            loss = F.binary_cross_entropy_with_logits(logits, train.y[idx])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        val = predict_logits(net, valid, cfg.batch_size)
        val_loss = F.binary_cross_entropy_with_logits(val, valid.y).item()
        history.append(dict(epoch=epoch, train_loss=total/len(train.y), val_loss=val_loss))
        if val_loss < best_loss:
            state, best_loss, selected = deepcopy(net.state_dict()), val_loss, epoch
    if state is None:
        raise RuntimeError("The validation loss was never finite.")
    net.load_state_dict(state)
    return net.eval(), history, selected


def train_models(data, recipes):
    """recipes maps labels to (model constructor, modality dropout probability)."""
    cfg = data.cfg
    models, costs, logs = {}, [], []
    for seed in cfg.seeds:
        for name, (build, prob) in recipes.items():
            torch.manual_seed(seed)
            t0 = perf_counter()
            net, history, epoch = fit(build(), data.train, data.valid, cfg, seed, prob)
            elapsed = perf_counter() - t0
            models[seed, name] = net
            count = sum(p.numel() for p in net.parameters() if p.requires_grad)
            costs.append(dict(seed=seed, model=name, dropout=prob, trainable=count,
                              train_seconds=elapsed, best_epoch=epoch))
            logs.extend(dict(seed=seed, model=name, **rec) for rec in history)
            print(f"{name} | seed {seed} | best epoch {epoch} | {elapsed:.2f} s", flush=True)
    data.save("losses", pd.DataFrame(logs))
    costs = pd.DataFrame(costs)
    data.save("training_cost", costs)
    return models, costs


def evaluate(data, models, conditions):
    """Conditions yield (type, intensity, test inputs, optional availability mask)."""
    clean, rows = {}, []
    for kind, level, split, mask in conditions:
        if not torch.equal(split.y, data.test.y):
            raise ValueError("Test order or labels changed.")
        for (seed, name), net in models.items():
            labels = predict_logits(net, split, data.cfg.batch_size, mask) > 0
            acc = 100 * (labels == split.y.bool()).double().mean().item()
            if kind == "clean":
                clean[seed, name] = acc
            rows.append(dict(seed=seed, model=name, condition=kind, level=level,
                             accuracy_pct=acc, drop_pp=clean[seed, name] - acc,
                             predicted_0=int((~labels).sum()), predicted_1=int(labels.sum())))
    scores = pd.DataFrame(rows)
    assert np.isfinite(scores.accuracy_pct).all()
    assert not scores.duplicated(["seed","model","condition","level"]).any()
    if (scores.query("condition == 'clean'")[["predicted_0","predicted_1"]] == 0).any().any():
        print("Check the clean counts. At least one model predicted only one class.")
    data.save("scores", scores)
    data.save("extraction", pd.DataFrame(data.encoder.log))
    return scores
