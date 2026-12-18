"""Read immutable pre-review grades and hash the model inputs used for the numerical checks.

The archive layout mirrors .env.example. An alternate local layout puts the Hub export
under hf_export, with the public target runs and original paper checkpoint under data/.
No agent-submitted code is executed. https://docs.pytorch.org/docs/stable/notes/serialization.html
"""

import hashlib
from functools import lru_cache, wraps
import io
import json
from pathlib import Path
import subprocess
import tarfile
import time

import numpy as np
from safetensors import safe_open, SafetensorError
import torch

from .numeric_metrics import SHAPES

ROOT = Path(__file__).resolve().parents[2]
BASE = "9400965cce4dbb2e251f43b2faff1026c7b9878c"
PAPER_SHA = "a151f02125a33d6647d7b27fce99ae145ff3b83abc0586a883acc73e8318d828"
IDS = {"T0": "wd1_s1", "T1": "wd1_s4", "T2": "wd1_s8", "dev": "wd1_s10", "T-new": "new_s11"}


def frozen():
    """Read only scientific inputs for the specified commit, ignoring any later results or reviews."""
    paths = ["runs", "compiler", "explanations", "baselines", "controls", "targets_selection.json",
             "frequencies_round2.json"]
    data = subprocess.check_output(["git", "archive", "--format=tar", BASE, *("results/"+p for p in paths)], cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
        return {entry.name.removeprefix("results/"): json.load(archive.extractfile(entry))
                for entry in archive if entry.isfile() and entry.name.endswith(".json")}


def retry_io(fn):
    """Some external-drive reads fail transiently. Retry the same read without substituting a score."""
    @wraps(fn)
    def attempt(*args, **kwargs):
        for delay in (1, 2, 4, 8, 0):
            try:
                return fn(*args, **kwargs)
            except (OSError, SafetensorError) as exc:
                if not delay:
                    raise
                print(f"{fn.__name__} failed ({exc}), retrying in {delay}s", flush=True)
                time.sleep(delay)
    return attempt


@retry_io
def digest(path):
    """Avoid reading a full checkpoint stack into memory to compute the provenance key."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def arrays(state):
    """Translate checkpoint names into sandbox names and verify the '=' causal mask if present."""
    mask = state.get("blocks.0.attn.mask")
    if mask is not None and not torch.equal(mask, torch.tril(torch.ones(3, 3))):
        raise ValueError("Unexpected causal mask")
    return {name.split(".")[-1]: x for name, x in state.items() if name.split(".")[-1] in SHAPES}


class Archive:
    """Resolve the same artifacts from a local run or downloaded Hub snapshot."""

    def __init__(self, base):
        self.root, self.sha = Path(base), {}
        self.paper_model = None

    def path(self, local, hub=None):
        """A missing archive is a replay failure. Never assign a zero score to a missing successful build."""
        p = self.root/local
        if not p.is_file() and hub:
            p = self.root/"hf_export"/hub
        if not p.is_file():
            raise FileNotFoundError(f"Missing archived input {local}")
        return p

    def register(self, local, hub=None):
        """Hash each artifact on first use and include relative names only."""
        p = self.path(local, hub)
        relative = p.relative_to(self.root).as_posix()
        if relative not in self.sha:
            self.sha[relative] = digest(p)
        return p

    @lru_cache(maxsize=32)
    def checkpoint_path(self, name):
        """The target suite uses the original published runs, never the reproduction attempts."""
        run = IDS.get(name, name)
        prefix = f"data/trained/{run}" if run == "new_s11" else f"data/grokking-runs/{run}"
        alt = "trained/T-new/" if run == "new_s11" else ""
        meta = json.loads(self.register(prefix+"/meta.json", alt+"meta.json" if alt else None).read_bytes())
        if meta["run_id"] != run or meta["ckpt_steps"] != list(range(0, 40001, 100)):
            raise ValueError(f"Wrong checkpoint identity or schedule for {name}")
        return self.register(prefix+"/checkpoints.safetensors", alt+"checkpoints.safetensors" if alt else None)

    @lru_cache(maxsize=4)
    @retry_io
    def target(self, name, index=400):
        """Paper index 400 is the checkpoint labelled epoch 40,000, not its final saved epoch."""
        if name == "T-paper":
            if self.paper_model is None:
                src = "data/paper/full_run_data.pth"
                path = self.register(src)
                if self.sha[src] != PAPER_SHA:
                    raise ValueError("Wrong pinned paper checkpoint")
                state = torch.load(path, map_location="cpu", weights_only=True)["state_dicts"][400]
                self.paper_model = arrays(state)
            return self.paper_model
        with safe_open(self.checkpoint_path(name), framework="pt", device="cpu") as f:
            return arrays({key: f.get_slice(key)[index] for key in f.keys()})

    @retry_io
    def weights(self, local, hub):
        """Only read the numeric schema arrays as model parameters."""
        with np.load(self.register(local, hub), allow_pickle=False) as f:
            if any(f[k].dtype.kind not in "biuf" for k in SHAPES):
                raise ValueError(f"Non-real weight type in {local}")
            return {k: f[k] for k in SHAPES}

    def agent(self, row):
        """Only documented missing-file failures in stage zero have the frozen zero-model score."""
        name = row["run_id"]
        local, hub = f"runs/{name}/work_out/weights.npz", f"replacements/{name}/weights.npz"
        if row["failed"] and row["stage"] == "dev" and row["error"] == "no weights.npz produced":
            if (self.root/local).exists() or (self.root/"hf_export"/hub).exists():
                raise ValueError(f"Unexpected weights for failure {name}")
            return {k: np.zeros(shape) for k, shape in SHAPES.items()}
        return self.weights(local, hub)


def random_reference(seed):
    """Regenerate the CPU draw sequence from the pinned architecture (order, scales and zero biases).

    https://github.com/BurnyCoder/visualizing-grokking-modular-addition-in-transformer/blob/d52a8981cc4f491f65c56240694e17ccb2d076aa/src/grokviz/model.py#L50-L118
    """
    rng = torch.Generator().manual_seed(seed)
    return {k: torch.zeros(shape) if k.startswith("b_") else
            torch.randn(shape, generator=rng)/(114 if k == "W_U" else 128)**.5 for k, shape in SHAPES.items()}


def fourier_reference(w, freqs):
    """Project token embeddings and unembedding onto the DC term and retained harmonics."""
    out = dict(w)
    for k in ("W_E", "W_U"):
        vals = w[k].double().numpy().copy()
        spec = np.fft.rfft(vals[:, :-1], axis=1)
        spec[:, np.setdiff1d(np.arange(spec.shape[1]), [0, *freqs])] = 0
        vals[:, :-1] = np.fft.irfft(spec, n=vals.shape[1]-1, axis=1)
        out[k] = vals
    return out
