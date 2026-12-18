"""Independent full-grid grader, using only the protocol, architecture and public sources.

The readout uses Nanda et al. §§3–5 (https://arxiv.org/pdf/2301.05217) and the matrix
layouts in sandbox_template/ARCHITECTURE.md. No project model, grader or saved activations
are imported. All 113² rows are kept in a·113+b order. Only '=' queries are needed because
there is one layer. The other positions cannot affect '=' after self-attention.
"""

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize_scalar
import torch

P = 113
SITES = ("resid_mid", "mlp_post", "resid_post")
SHAPES = {"W_E": (128, 114), "W_pos": (3, 128), "W_K": (4, 32, 128), "W_Q": (4, 32, 128),
          "W_V": (4, 32, 128), "W_O": (128, 128), "W_in": (512, 128), "b_in": (512,),
          "W_out": (128, 512), "b_out": (128,), "W_U": (128, 114)}


def forward(weights, device, dtype=torch.float64):
    """Precompute each token's contribution, then mix the three values per head for each input pair."""
    w = {k: torch.as_tensor(weights[k], device=device, dtype=dtype) for k in SHAPES}
    for k, shape in SHAPES.items():
        if w[k].shape != shape or not torch.isfinite(w[k]).all():
            raise ValueError(f"Bad shape or nonfinite values in {k}")
    a = torch.arange(P, device=device).repeat_interleave(P)
    b = torch.arange(P, device=device).repeat(P)
    x = w["W_E"].T
    eq = x[P]+w["W_pos"][2]
    query = w["W_Q"] @ eq
    scores, values = [], []
    for pos, index in enumerate((a, b, torch.full_like(a, P))):
        table = x+w["W_pos"][pos]
        keys = table @ w["W_K"].transpose(1, 2)
        scores.append((keys * query[:, None, :]).sum(-1)[:, index])
        values.append((table @ w["W_V"].transpose(1, 2))[:, index])
    attention = (torch.stack(scores, -1) / math.sqrt(32)).softmax(-1)
    mixed = sum(attention[:, :, i:i+1] * v for i, v in enumerate(values))
    middle = eq + mixed.transpose(0, 1).flatten(1) @ w["W_O"].T
    return {"w": w, "attention": attention, "resid_mid": middle, **tail(middle, w)}


def tail(middle, w):
    """The target MLP, skip connection and unembedding, also used to evaluate a stitched state."""
    neurons = torch.relu(middle @ w["W_in"].T + w["b_in"])
    residual = middle + (neurons @ w["W_out"].T + w["b_out"])
    return {"mlp_post": neurons, "resid_post": residual, "logits": residual @ w["W_U"][:, :P]}


def kl(target, replacement):
    """Forward KL in nats, averaging over inputs after summing across classes."""
    return float((target.softmax(-1) * (target.log_softmax(-1)-replacement.log_softmax(-1))).sum()/len(target))


@lru_cache
def fold_rows(grouped=False):
    """Split shuffled row or unordered-pair IDs, distributing any remainder to the first folds."""
    rng = np.random.default_rng(0)
    if not grouped:
        return np.array_split(rng.permutation(P*P), 5)
    # Keep both orientations in the score and assign them the same test fold.
    i, j = np.triu_indices(P)
    return [np.r_[i[r]*P+j[r], (j[r]*P+i[r])[i[r] != j[r]]]
            for r in np.array_split(rng.permutation(len(i)), 5)]


@dataclass
class Blocks:
    """Cache per-site fold statistics once when a replacement is used against many checkpoints."""
    indices: list
    rows: list
    means: list
    factor: torch.Tensor
    variance: torch.Tensor


def ridge_factor(gram):
    """Cholesky factor of each training Gram matrix plus the protocol penalty and implementation floor."""
    diagonals = gram.diagonal(dim1=-2, dim2=-1)
    penalty = 1e-6 * diagonals.mean(-1, keepdim=True) + 1e-12
    regularized = gram + torch.diag_embed(penalty.expand_as(diagonals))
    return torch.linalg.cholesky(regularized)


def split_by_fold(z, folds):
    """Obtain training-only moments by summing contributions from the four non-test blocks."""
    indices = [torch.as_tensor(f, device=z.device) for f in folds]
    rows = [z[i] for i in indices]
    means = [v.mean(0) for v in rows]
    within = [(v-m).T @ (v-m) for v, m in zip(rows, means)]
    training_means, grams, variance = [], [], 0
    for t, test in enumerate(rows):
        train = [j for j in range(len(rows)) if j != t]
        mean = sum(len(rows[j])*means[j] for j in train) / (len(z)-len(test))
        training_means.append(mean)
        # Within-group scatter plus between-group scatter equals the total centered training Gram.
        grams.append(sum(within[j]+len(rows[j])*torch.outer(means[j]-mean, means[j]-mean) for j in train))
        variance = variance + (test-mean).square().sum()
    return Blocks(indices, rows, training_means, ridge_factor(torch.stack(grams)), variance)


def cross_grams(x, y):
    """Cross-scatter of training samples, using the parallel covariance identity as for the marginals."""
    mx, my = ([v.mean(0) for v in part.rows] for part in (x, y))
    within = [(a-c).T @ (b-d) for a, b, c, d in zip(x.rows, y.rows, mx, my)]
    return torch.stack([sum(within[j]+len(x.rows[j])*torch.outer(mx[j]-x.means[t], my[j]-y.means[t])
                            for j in range(len(within)) if j != t) for t in range(len(within))])


def alignment(x, y, cross=None, predict=False):
    """Solve all folds, reconstruct test predictions in original order and pool SSE before clipping."""
    # https://docs.pytorch.org/docs/stable/generated/torch.cholesky_solve.html
    solution = torch.cholesky_solve(cross if cross is not None else cross_grams(x, y), x.factor)
    n = sum(map(len, x.rows))
    fitted = y.rows[0].new_empty((n, y.rows[0].shape[1])) if predict else None
    error = 0
    for i, beta in enumerate(solution):
        pred = (x.rows[i]-x.means[i]) @ beta + y.means[i]
        if predict:
            fitted[x.indices[i]] = pred
        error = error + (y.rows[i]-pred).square().sum()
    score = torch.where(y.variance > n*1e-12, 1-error/y.variance, 0).clamp(0, 1)
    return float(score), fitted


def blocks(model, grouped=False):
    """Allocate only the three required sites for cross-validation."""
    return {s: split_by_fold(model[s], fold_rows(grouped)) for s in SITES}


def hidden(target, replica, stitch=False):
    """Harmonic scores for the two prediction directions and optional cross-fitted stitched activation."""
    sites, stitched = {}, None
    for site in SITES:
        x, y = replica[site], target[site]
        cross = cross_grams(x, y)
        c, pred = alignment(x, y, cross, predict=stitch and site == "resid_mid")
        if pred is not None:
            stitched = pred
        s, _ = alignment(y, x, cross.transpose(-1, -2))
        sites[site] = {"completeness": c, "soundness": s, "harmonic": 2*c*s/(c+s) if c+s else 0.}
    return {"sites": sites, "hs": sum(v["harmonic"] for v in sites.values())/len(sites)}, stitched


def basis_example():
    """Fixed two-column counterexample to equal span implying equal ridge predictions."""
    x = torch.tensor([[1., 0], [-1., 0], [0, 1.], [0, -1.]], dtype=torch.float64)
    def fitted(scale):
        z = x * x.new_tensor([scale, 1])
        return z @ torch.cholesky_solve(z.T @ x, ridge_factor(z.T @ z))
    same, rescaled = fitted(1.), fitted(1e-4)
    return {"ordinary_shrinkage_factor": float(same[0, 0]), "rescaled_shrinkage_factor": float(rescaled[0, 0]),
            "kl_between_predictions": kl(same, rescaled)}


def frequency_power(z):
    """Paired sine/cosine energy via the positive-frequency half of the unitary real DFT.

    https://numpy.org/doc/stable/reference/generated/numpy.fft.rfft.html
    """
    coeff = np.fft.rfft(z.double().cpu().numpy(), axis=0, norm="ortho")[1:]
    return 2 * np.square(abs(coeff)).sum(axis=1)


def spectrum(model):
    """Frequency sets use relative *norm*. Spectral shares use squared norm."""
    w = model["w"]
    energy = frequency_power(w["W_U"][:, :P].T @ w["W_out"])
    embedding = frequency_power(w["W_E"][:, :P].T)
    def peaks(power):
        return (np.flatnonzero(power >= power.max()*.25**2)+1).tolist() if power.max() else []
    return peaks(energy), peaks(embedding), energy, np.sqrt(embedding)


def restricted(logits, frequencies):
    """Project onto constant and paired waves of a+b. Orthogonal on the complete grid.

    Averaging by sum residue followed by a 1D transform gives the same projection as
    keeping the (k,k) and (-k,-k) entries of a 2D transform for each output class.
    """
    p = math.isqrt(len(logits))
    a = torch.arange(p, device=logits.device)
    residues = ((a[:, None]+a) % p).flatten()
    phases = residues.to(torch.float64)[:, None] * logits.new_tensor(frequencies, dtype=torch.float64) * (2*math.pi/p)
    basis = torch.cat([phases.sin(), phases.cos()], dim=1) * (math.sqrt(2)/p)
    return basis @ (basis.T @ logits.double()) + logits.double().mean(0)


def output_metrics(m, r):
    """Evaluate all number classes. Fit the optional scale to *centred* logits, not softmax."""
    ref, build = m["logits"], r["logits"]
    ids = torch.arange(len(ref), device=ref.device)
    truth = (ids//P + ids%P) % P
    x, y = [z-z.mean(1, keepdim=True) for z in (ref, build)]
    def rate(mask):
        return float(mask.double().mean())
    scale = max(0., float((x*y).sum()/y.square().sum())) if y.any() else 0.
    return {"kl_out": kl(ref, build), "argmax_agreement": rate(ref.argmax(1) == build.argmax(1)),
            "target_accuracy": rate(ref.argmax(1) == truth), "accuracy": rate(build.argmax(1) == truth),
            "centred_logit_fvu": float((x-y).square().sum()/x.square().sum()),
            "calibrated_logit_fvu": float((x-scale*y).square().sum()/x.square().sum()), "scale": scale}


def secondary(m, r, stitched):
    """Independently check §4 secondaries, including rescaling and assignment-based matching.

    https://proceedings.mlr.press/v97/kornblith19a/kornblith19a.pdf Table 1
    https://arxiv.org/pdf/2108.01661 eq. 7 (squared here)
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html
    """
    ref, build = m["logits"], r["logits"]
    fit = minimize_scalar(lambda log_scale: kl(ref, build * math.exp(log_scale)),
                          method="bounded", bounds=(-8, 8), options={"xatol": 1e-10})
    a, b = [v["attention"] for v in (m, r)]
    cost = (a[:, None]-b[None, :]).abs().mean((2, 3)).cpu().numpy()
    emb = [spectrum(z)[3] for z in (m, r)]
    norm = np.linalg.norm(emb[0])*np.linalg.norm(emb[1])
    out = {"calibrated_kl": float(fit.fun), "calibration_scale": math.exp(fit.x),
           "stitching_kl": kl(ref, tail(stitched, m["w"])["logits"]),
           "matched_attention_distance": float(cost[linear_sum_assignment(cost)].mean()),
           "embedding_spectrum_cosine": float(emb[0] @ emb[1]/norm) if norm else 0., "cka": {}, "procrustes": {}}
    for site in SITES:
        x, y = (v[site]-v[site].mean(0) for v in (m, r))
        cross = x.T @ y
        denominator = (x.T @ x).norm() * (y.T @ y).norm()
        out["cka"][site] = float(cross.square().sum()/denominator) if denominator else 0.
        norm = x.norm()*y.norm()
        # A small CPU LAPACK SVD avoids intermittent cuSOLVER nonconvergence on rank-deficient maps.
        out["procrustes"][site] = float(2-2*np.linalg.svd((cross/norm).cpu().numpy(), compute_uv=False).sum()) if norm else 2.
        if site == "mlp_post":
            live = x.norm(dim=0)>0
            denom = torch.outer(x.norm(dim=0)[live], y.norm(dim=0))
            corr = torch.where(denom>0, cross[live]/denom, 0.).cpu().numpy()
            match = linear_sum_assignment(corr, maximize=True)
            out["matched_neuron_corr"] = float(corr[match].mean()) if len(corr) else 0.
    return out


def clock_diagnostics(model):
    """Zhong et al. §§4.1.1–2 (https://arxiv.org/abs/2306.17844), independent analytic gradients.

    Apply the chain rule through the skip, ReLU and value path first, then include
    the softmax score term p_i (v_i - attention-weighted mean value) for each token.
    """
    w, logits = model["w"], model["logits"]
    a = torch.arange(P, device=logits.device)
    labels = ((a[:, None]+a)%P).flatten()
    correct = logits.gather(1, labels[:, None]).reshape(P, P)
    diagonals = correct[a[:, None], labels.reshape(P, P)]
    q = diagonals.std(dim=0, correction=0).mean()/correct.std(correction=0)
    i, j, c = torch.as_tensor(np.random.default_rng(0).integers(P, size=(100, 3)), device=a.device).T
    index = i*P+j
    read = w["W_U"][:, c].T
    pre_grad = (read @ w["W_out"]) * (model["mlp_post"][index] > 0)
    mixed_grad = ((read+pre_grad @ w["W_in"]) @ w["W_O"]).reshape(-1, 4, 32).transpose(0, 1)
    attn = model["attention"][:, index]
    inputs = w["W_E"].T[torch.stack([i, j, torch.full_like(i, P)], 1)] + w["W_pos"]
    dot = (mixed_grad @ w["W_V"])
    projections = (dot[:, :, None, :] * inputs[None, :, :, :]).sum(-1)
    score_grad = attn * (projections - (projections*attn).sum(-1, keepdim=True))
    query = w["W_Q"] @ inputs[0, 2]
    key_grad = (query.unsqueeze(1) @ w["W_K"]).squeeze(1)/math.sqrt(32)
    fixed = (attn[..., None]*dot[:, :, None, :]).sum(0)
    full = fixed+(score_grad[..., None]*key_grad[:, None, None, :]).sum(0)
    def cosine(v):
        return float(torch.nn.functional.cosine_similarity(v[:, 0], v[:, 1]).mean())
    return {"distance_irrelevance": float(q), "gradient_symmetricity": cosine(full),
            "gradient_symmetricity_fixed_attention": cosine(fixed)}
