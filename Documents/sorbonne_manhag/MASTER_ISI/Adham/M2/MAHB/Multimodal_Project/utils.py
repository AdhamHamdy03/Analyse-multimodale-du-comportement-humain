"""One generator, one split, shared CLIP cache and paired robustness metrics."""
from dataclasses import dataclass, replace, asdict
from pathlib import Path
from time import perf_counter
import hashlib
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import multimodal_gen as mg

ROOT = Path(__file__).resolve().parent
LEVELS = (.25, .50, .75, 1.)
IMAGE_LEVELS = (.25, .50, .75, 1., 2., 3., 5., 10.)

@dataclass(frozen=True)
class Config:
    quick: bool = True
    batch_size: int = 16
    lr: float = .003
    data_seed: int = 0
    corruption_seed: int = 42

    @property
    def n(self):
        return 100 if self.quick else 5000

    @property
    def seeds(self):
        return (0,) if self.quick else (0, 1, 2)

    @property
    def epochs(self):
        return 10 if self.quick else 12

    @property
    def mode(self):
        return "quick" if self.quick else "full"


def pixels(x):
    # Shared mapping for both classifiers. Work on one mini-batch at a time.
    return ((x + 1.) / 3.).clamp(0, 1)


def load_open_clip():
    # Avoid an optional timm tracker import on environments with old W&B and NumPy 2.
    skip = "wandb" not in sys.modules
    if skip:
        sys.modules["wandb"] = None
    try:
        import open_clip
    finally:
        if skip:
            sys.modules.pop("wandb", None)
    return open_clip


class FeatureCache:
    """Load the frozen model only on a cache miss. Cache by input contents."""
    def __init__(self, cfg):
        self.dir = ROOT / "embeddings"
        self.dir.mkdir(exist_ok=True)
        self.cfg, self.model, self.log = cfg, None, []
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def load(self):
        from huggingface_hub import try_to_load_from_cache
        clip = load_open_clip()
        cached = try_to_load_from_cache("timm/vit_base_patch32_clip_224.openai",
                                        "open_clip_model.safetensors")
        weights = cached if isinstance(cached, str) else "openai"
        self.model = clip.create_model("ViT-B-32", pretrained=weights)
        self.model.requires_grad_(False).eval().to(self.device)
        self.tokenize = clip.get_tokenizer("ViT-B-32")
        self.mean = torch.tensor([.48145466,.4578275,.40821073],device=self.device)[None,:,None,None]
        self.std = torch.tensor([.26862954,.26130258,.27577711],device=self.device)[None,:,None,None]

    @torch.no_grad()
    def encode(self, value, kind):
        start = perf_counter()
        digest = hashlib.sha256(f"ViT-B-32/openai/gray-v1/{kind}".encode())
        if kind == "text":
            digest.update(json.dumps(value).encode())
        else:
            assert value.shape[1:] == (1,224,224)
            digest.update(memoryview(np.ascontiguousarray(value)).cast("B"))
        path = self.dir / f"{kind}_{digest.hexdigest()[:24]}.npy"
        hit = path.is_file()
        if hit:
            z = torch.from_numpy(np.load(path, allow_pickle=False))
        else:
            if self.model is None:
                self.load()
            if kind == "text":
                tokens = self.tokenize(value).to(self.device)
                z = self.model.encode_text(tokens, normalize=True).float().cpu()
            else:
                chunks = []
                for x in torch.from_numpy(value).split(self.cfg.batch_size):
                    rgb = pixels(x.to(self.device)).expand(-1,3,-1,-1)
                    rgb = (rgb-self.mean) / self.std
                    chunks.append(self.model.encode_image(rgb, normalize=True).float().cpu())
                z = torch.cat(chunks)
            temp = path.with_suffix(f".{os.getpid()}.tmp.npy")
            np.save(temp, z.numpy())
            temp.replace(path)
        assert z.shape == (len(value),512) and torch.isfinite(z).all()
        self.log.append(dict(kind=kind, count=len(value), cached=hit, seconds=perf_counter()-start,
                             file=path.name))
        return z


@dataclass
class Split:
    raw: object
    y: torch.Tensor
    ids: torch.Tensor
    image_features: torch.Tensor
    caption_features: torch.Tensor

    def inputs(self, uses_clip, idx):
        if uses_clip:
            return self.image_features[idx], self.caption_features[idx]
        return pixels(torch.from_numpy(self.raw.img)[idx]), self.ids[idx]


class Study:
    """Create the same scenario E benchmark independently in each notebook."""
    def __init__(self, name, cfg):
        torch.set_num_threads(2)
        self.cfg, self.name = cfg, name
        self.results = ROOT / "results" / cfg.mode / name
        self.figures = ROOT / "figures" / cfg.mode / name
        for path in (self.results, self.figures):
            path.mkdir(parents=True, exist_ok=True)
        settings = dict(**asdict(cfg), n=cfg.n, seeds=cfg.seeds, epochs=cfg.epochs,
                        resolution=224, scenario="E", levels=LEVELS, clip="ViT-B-32/openai")
        (self.results/"config.json").write_text(json.dumps(settings, indent=2))
        tr, va, te = mg.split_dataset(
            mg.make_dataset("E", n=cfg.n, img_size=224, seed=cfg.data_seed), seed=cfg.data_seed)
        self.captions = np.unique(tr.text).tolist()
        self.lookup = {s:i for i,s in enumerate(self.captions)}
        if len(self.lookup) < 2 or any(t not in self.lookup for d in (va, te) for t in d.text):
            raise ValueError("The training split must cover the generator's caption vocabulary.")
        self.encoder = FeatureCache(cfg)
        self.bank = self.encoder.encode(self.captions, "text")
        self.train, self.valid, self.test = [self.prepare(d) for d in (tr,va,te)]
        self.reference = pd.DataFrame([{
            "majority_pct": 100*(te.y == (tr.y.mean() >= .5)).mean(),
            "shared_position_oracle_pct": 100*(te.y == (te.obs[:,0] > 0)).mean()
        }])
        self.save("reference", self.reference)
        print(f"{name} | {cfg.mode} | train {len(tr)}, validation {len(va)}, test {len(te)}")
        print(f"{len(self.captions)} captions | {self.results}")

    def prepare(self, d):
        ids = torch.tensor([self.lookup[t] for t in d.text], dtype=torch.long)
        return Split(d, torch.from_numpy(d.y).float(), ids,
                     self.encoder.encode(d.img, "image"), self.bank[ids])

    def save(self, name, frame):
        frame.to_csv(self.results / f"{name}.csv", index=False)

    def corruption(self):
        """One clean condition, four image-noise tests and four wrong-caption tests."""
        yield "clean", 0., self.test, None
        seed = self.cfg.corruption_seed
        for level in IMAGE_LEVELS:
            raw = mg.corrupt(self.test.raw, "img", mode="noise", level=level, seed=seed)
            yield "image noise", level, self.prepare(raw), None
            del raw
        rng = np.random.default_rng(seed)
        n, k = len(self.test.y), len(self.captions)
        order = rng.permutation(n)
        offsets = torch.from_numpy(rng.integers(1, k, size=n))
        for level in LEVELS:
            idx = order[:round(level*n)]
            ids = self.test.ids.clone()
            ids[idx] = (ids[idx] + offsets[idx]) % k
            assert int((ids != self.test.ids).sum()) == len(idx)
            changed = replace(self.test, ids=ids, caption_features=self.bank[ids])
            yield "wrong caption", level, changed, None

    def missing(self):
        """Zero one projected branch on a nested subset, keeping the other intact."""
        yield "clean", 0., self.test, None
        n = len(self.test.y)
        order = np.random.default_rng(self.cfg.corruption_seed).permutation(n)
        for column, condition in enumerate(["missing image", "missing text"]):
            for level in LEVELS:
                keep = torch.ones(n,2)
                keep[order[:round(n*level)],column] = 0
                assert (keep.sum(1) >= 1).all()
                yield condition, level, self.test, keep

    def zero_shot(self):
        # The latent label is a sign, so left/right prompts are a spatial proxy.
        prompts = ["a bright spot on the left of a striped background.",
                   "a bright spot on the right of a striped background."]
        z = self.encoder.encode(prompts, "text")
        pred = (self.test.image_features @ z.T).argmax(1)
        result = pd.DataFrame([dict(zero_shot_left_right_pct=100*(pred == self.test.y).double().mean().item())])
        self.save("zero_shot_proxy", result)
        return result


def summarize(study, scores):
    keys = ["condition","level","model"]
    out = scores.groupby(keys,sort=False).agg(
        accuracy_mean=("accuracy_pct","mean"), accuracy_sd=("accuracy_pct","std"),
        drop_mean_pp=("drop_pp","mean"), drop_sd_pp=("drop_pp","std")).reset_index()
    study.save("summary", out)
    return out.round(3)


def paired(study, scores, comparisons, levels):
    """Average over chosen intensities inside each seed before reporting the SD."""
    data = scores[scores.level.isin(levels)]
    wide = data.pivot_table(index=["condition","seed"],columns="model",values="drop_pp")
    rows = []
    for control, candidate in comparisons:
        effect = wide[control] - wide[candidate]
        rows.append(effect.rename("benefit_pp").reset_index().assign(control=control,candidate=candidate))
    df = pd.concat(rows, ignore_index=True)
    study.save("paired_seeds",df)
    result = df.groupby(["condition","control","candidate"]).benefit_pp.agg(["mean","std","count"]).reset_index()
    study.save("paired_summary",result)
    return result.round(3)


def plot_curves(study, scores):
    descriptions = {"image noise":"Noise SD / original pixel SD", "wrong caption":"Fraction replaced",
                    "missing image":"Fraction with image hidden", "missing text":"Fraction with text hidden"}
    kinds = [s for s in scores.condition.unique() if s != "clean"]
    fig, axes = plt.subplots(1,len(kinds),figsize=(11,4.6),sharey=True,layout="constrained")
    colors = ["#126ca6","#bc4a28","#16836e","#784598"]
    for ax,kind in zip(np.atleast_1d(axes), kinds):
        for j,label in enumerate(scores.model.unique()):
            pick = scores[(scores.model==label) & scores.condition.isin(["clean",kind])]
            stats = pick.groupby("level").accuracy_pct.agg(["mean","std"])
            err = None if study.cfg.quick else stats["std"]
            ax.errorbar(stats.index, stats["mean"], yerr=err, marker="o", color=colors[j],
                        label=label, linewidth=2, capsize=3)
        ax.set(title=kind.capitalize(), xlabel=descriptions[kind],xticks=sorted(pick["level"].unique()), ylim=(0, 102))
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Test accuracy (%)")
    axes[-1].legend(fontsize=8, loc="lower left")
    desc = "Quick check · one seed" if study.cfg.quick else "Mean ± SD across training seeds"
    fig.suptitle(f"{study.name}   /   {desc}")
    fig.savefig(study.figures/"accuracy.png", dpi=160)
    if not os.environ.get("MULTIMODAL_MODE"):
        plt.show()
    plt.close(fig)
