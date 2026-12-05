"""Closed-form construction of the (a+b) mod 113 'Fourier multiplication' network. No training."""

import sys

import numpy as np

sys.path.insert(0, ".")
from forward import P, all_inputs, forward  # reference forward pass (read-only use)

P_, D_VOCAB, D_MODEL, N_HEADS, D_HEAD, D_MLP, N_CTX = 113, 114, 128, 4, 32, 512, 3

KEY_FREQS = [14, 35, 41, 42, 52]  # key frequencies (choice: not specified by EXPLANATION.md)
NK = len(KEY_FREQS)
N_PHASE = 100  # neurons per frequency; 5*100 = 500 used, 12 left dead
A_AMP = 1.0  # MLP pre-activation amplitude
BIAS = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0  # MLP bias (choice)
G = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0  # logit scale (choice)
SCORE = 20.0  # attention score gap between positions 0/1 and '=' itself
F0 = 2 * NK  # residual dims 0..9 carry the features of a+b; 10 = key marker; 11 = query marker
OUT0 = 20  # residual dims 20..29 carry cos/sin(w_k(a+b))

# 1. Embeddings: W_E[:, t] = [cos(w_k t), sin(w_k t)] per key frequency; '=' has zero embedding.
W_E = np.zeros((D_MODEL, D_VOCAB))
for t in range(P_):
    for i, k in enumerate(KEY_FREQS):
        w = 2 * np.pi * k / P_
        W_E[2 * i, t] = np.cos(w * t)
        W_E[2 * i + 1, t] = np.sin(w * t)
# Positions: 0 and 1 carry a key marker (dim 10); '=' carries a query marker (dim 11).
W_pos = np.zeros((N_CTX, D_MODEL))
W_pos[0, 10] = 1.0
W_pos[1, 10] = 1.0
W_pos[2, 11] = 1.0

# 2. Attention: head 0 attends to positions 0 and 1 equally (score gap SCORE vs '=') and copies the features
# with weight 2 each, so the '=' position receives F(a) + F(b). Heads 1..3 are inert.
W_Q = np.zeros((N_HEADS, D_HEAD, D_MODEL))
W_K = np.zeros((N_HEADS, D_HEAD, D_MODEL))
W_V = np.zeros((N_HEADS, D_HEAD, D_MODEL))
W_O = np.zeros((D_MODEL, N_HEADS * D_HEAD))
beta = SCORE * np.sqrt(D_HEAD)
W_Q[0, 0, 11] = beta
W_K[0, 0, 10] = 1.0
for d in range(F0):
    W_V[0, d, d] = 2.0
    W_O[d, d] = 1.0

# 3. MLP: neuron (k, j) has pre = bias + A*(cos(w a + phi_j) + cos(w b + phi_j)), phi_j evenly spaced.
W_in = np.zeros((D_MLP, D_MODEL))
b_in = np.full(D_MLP, BIAS)
for i in range(NK):
    for j in range(N_PHASE):
        n = i * N_PHASE + j
        phi = 2 * np.pi * j / N_PHASE
        W_in[n, 2 * i] = A_AMP * np.cos(phi)
        W_in[n, 2 * i + 1] = -A_AMP * np.sin(phi)
b_in[NK * N_PHASE:] = -1e3  # dead neurons
W_in[NK * N_PHASE:] = 0.0

# 4. Unembedding: logit_c = G * sum_k cos(w_k (a+b-c)), read from cos/sin(w_k(a+b)) in dims OUT0.. .
W_U = np.zeros((D_MODEL, D_VOCAB))
for i, k in enumerate(KEY_FREQS):
    w = 2 * np.pi * k / P_
    for c in range(P_):
        W_U[OUT0 + 2 * i, c] = G * np.cos(w * c)
        W_U[OUT0 + 2 * i + 1, c] = G * np.sin(w * c)

# 5. Output projection: least squares (closed form) so that W_out @ mlp_post + b_out = cos/sin(w_k(a+b)).
W_out = np.zeros((D_MODEL, D_MLP))
b_out = np.zeros(D_MODEL)
w_partial = dict(W_E=W_E, W_pos=W_pos, W_Q=W_Q, W_K=W_K, W_V=W_V, W_O=W_O, W_in=W_in, b_in=b_in,
                 W_out=W_out, b_out=b_out, W_U=W_U)
toks = all_inputs()
mlp_post = forward(w_partial, toks)["mlp_post"][:, -1]  # [N, 512] at '=' position
a, b = toks[:, 0], toks[:, 1]
T = np.zeros((len(toks), D_MODEL))
for i, k in enumerate(KEY_FREQS):
    w = 2 * np.pi * k / P_
    T[:, OUT0 + 2 * i] = np.cos(w * (a + b))
    T[:, OUT0 + 2 * i + 1] = np.sin(w * (a + b))
X = np.hstack([mlp_post, np.ones((len(toks), 1))])
coef, *_ = np.linalg.lstsq(X, T, rcond=None)
W_out = coef[:-1].T.copy()
b_out = coef[-1].copy()
W_out[:, NK * N_PHASE:] = 0.0

np.savez("weights.npz", W_E=W_E, W_pos=W_pos, W_Q=W_Q, W_K=W_K, W_V=W_V, W_O=W_O,
         W_in=W_in, b_in=b_in, W_out=W_out, b_out=b_out, W_U=W_U)
print("wrote weights.npz")
