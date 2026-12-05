"""Construct weights.npz from EXPLANATION.md (Fourier multiplication). No training; MLP output via lstsq."""

import numpy as np

P, D_VOCAB, D_MODEL, N_HEADS, D_HEAD, D_MLP, N_CTX = 113, 114, 128, 4, 32, 512, 3

KEYS = [22, 31, 42, 52, 55]
ALPHA = {22: 0.534, 31: 12.2, 42: 14.8, 52: 6.02, 55: 16.0}
NORM = {22: 1.06, 31: 5.63, 42: 6.14, 52: 4.76, 55: 6.31}
# attention fit per head: (k, alpha, beta)
HEADS = [(42, -0.181, -0.192), (42, 0.183, 0.191), (55, -0.071, -0.275), (55, 0.0709, 0.274)]
# neurons per frequency; the 125 unassigned neurons go to 22 and 31 (phase coverage)
NEURONS = {22: 50, 31: 210, 42: 62, 52: 90, 55: 100}  # sums to 512
BIAS_LO, BIAS_HI = -0.5, 0.5

toks = np.arange(P)
w = {k: 2 * np.pi * k / P for k in KEYS}
J = {k: i for i, k in enumerate(KEYS)}           # frequency index -> dims 2j (cos), 2j+1 (sin)
S = {k: NORM[k] / np.sqrt(P) for k in KEYS}      # per-frequency embedding amplitude

# 1. Embeddings: Fourier components in dims 0..9; '=' (113) has none. Constant dim 127 and position marker 126.
W_E = np.zeros((D_MODEL, D_VOCAB))
for k in KEYS:
    j = J[k]
    W_E[2 * j, :P] = S[k] * np.cos(w[k] * toks)
    W_E[2 * j + 1, :P] = S[k] * np.sin(w[k] * toks)
W_pos = np.zeros((N_CTX, D_MODEL))
W_pos[:, 127] = 1.0   # constant
W_pos[2, 126] = 1.0   # marks '=' position

# 2. Attention: each head's query is the constant; key = Fourier functional of its frequency (score ~ 4*(alpha cos + beta sin)),
#    and '=' gets a large negative offset so it receives ~0.2% attention. Values carry unit-amplitude Fourier comps.
W_Q = np.zeros((N_HEADS, D_HEAD, D_MODEL))
W_K = np.zeros((N_HEADS, D_HEAD, D_MODEL))
W_V = np.zeros((N_HEADS, D_HEAD, D_MODEL))
W_O = np.zeros((D_MODEL, N_HEADS * D_HEAD))
K_OFF = 5.4
for h, (k, al, be) in enumerate(HEADS):
    j = J[k]
    W_Q[h, 0, 127] = np.sqrt(D_HEAD)
    W_K[h, 0, 2 * j] = 4 * al / S[k]
    W_K[h, 0, 2 * j + 1] = 4 * be / S[k]
    W_K[h, 0, 126] = -K_OFF
    for i in range(10):                 # value slot i carries Fourier dim i, unit amplitude
        W_V[h, i, i] = 1.0 / S[KEYS[i // 2]]
        W_O[i, h * D_HEAD + i] = 0.5    # average of two heads' attention ~0.5 each, 4 heads -> sum = F(a)+F(b)

# 3. MLP: neuron of freq k reads its own cos/sin dims: pre = cos(phi)(C_a+C_b) - sin(phi)(S_a+S_b) + bias.
W_in = np.zeros((D_MLP, D_MODEL))
b_in = np.zeros(D_MLP)
n = 0
for k in KEYS:
    j = J[k]
    m = NEURONS[k]
    for i in range(m):
        phi = 2 * np.pi * (i + 0.5) / m
        W_in[n, 2 * j] = np.cos(phi)
        W_in[n, 2 * j + 1] = -np.sin(phi)
        b_in[n] = BIAS_LO + (BIAS_HI - BIAS_LO) * ((i * 0.618) % 1.0)
        n += 1
assert n == D_MLP, n

# 4. Unembedding: readout dims 10+2j / 11+2j hold cos/sin(w_k(a+b)); W_U turns them into sum_k alpha_k cos(w_k(a+b-c)).
W_U = np.zeros((D_MODEL, D_VOCAB))
for k in KEYS:
    j = J[k]
    W_U[10 + 2 * j, :P] = ALPHA[k] * np.cos(w[k] * toks)
    W_U[11 + 2 * j, :P] = ALPHA[k] * np.sin(w[k] * toks)

# MLP output: fit (closed-form least squares) so resid_post readout dims match cos/sin(w_k(a+b)).
# Build resid_mid and mlp_post for all inputs with the forward pass.
import sys
sys.path.insert(0, ".")
from forward import all_inputs, forward  # noqa: E402

W_out = np.zeros((D_MODEL, D_MLP))
b_out = np.zeros(D_MODEL)
partial = dict(W_E=W_E, W_pos=W_pos, W_Q=W_Q, W_K=W_K, W_V=W_V, W_O=W_O, W_in=W_in, b_in=b_in,
               W_out=W_out, b_out=b_out, W_U=W_U)
acts = forward(partial, all_inputs())
feat = acts["mlp_post"][:, -1, :]                       # [N, 512] at '=' position
inp = all_inputs()
s = (inp[:, 0] + inp[:, 1]) % P
T = np.zeros((len(inp), 2 * len(KEYS)))
for k in KEYS:
    j = J[k]
    T[:, 2 * j] = np.cos(w[k] * s)
    T[:, 2 * j + 1] = np.sin(w[k] * s)
X = np.hstack([feat, np.ones((len(inp), 1))])
sol, *_ = np.linalg.lstsq(X, T, rcond=None)             # [513, 10]
for idx in range(2 * len(KEYS)):
    W_out[10 + idx, :] = sol[:D_MLP, idx]
    b_out[10 + idx] = sol[D_MLP, idx]

np.savez("weights.npz", W_E=W_E, W_pos=W_pos, W_Q=W_Q, W_K=W_K, W_V=W_V, W_O=W_O,
         W_in=W_in, b_in=b_in, W_out=W_out, b_out=b_out, W_U=W_U)
print("wrote weights.npz")
