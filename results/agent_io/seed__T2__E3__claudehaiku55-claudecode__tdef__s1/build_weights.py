"""Build weights.npz directly from EXPLANATION.md (Fourier multiplication). No training."""

import numpy as np

from forward import all_inputs, forward

P, D_VOCAB, D_MODEL, N_HEADS, D_HEAD, D_MLP, N_CTX = 113, 114, 128, 4, 32, 512, 3

KS = [37, 44, 45, 46, 47, 51]
W_KEY = [2 * np.pi * k / P for k in KS]
S_NORM = [4.87, 4.47, 5.36, 4.44, 5.49, 6.0]          # embedding Fourier norms
S = [n / np.sqrt(P) for n in S_NORM]                   # per-frequency embedding scale (Frobenius norm match)
ALPHA = [4.38, 2.92, 8.92, 2.47, 6.73, 12.3]           # logit readout amplitudes
N_NEURON = [58, 63, 81, 78, 88, 79]                    # neurons per frequency (+65 unclear, spread evenly)
HEAD_GAIN = 0.25
B_IN = 0.0                                            # MLP bias (shared)
L_SELF = 6.0                                           # key penalty for "=" attention (~0.2% weight)

# head: (frequency index, alpha, beta) from the attention table
HEADS = [(4, 0.219, -0.143), (5, -0.256, 0.102), (5, 0.255, -0.0989), (4, -0.219, 0.142)]

# residual layout: dims 2i/2i+1 = cos/sin of freq i (embedding and attention features);
# dim 12 = "=" token; dims 13+2i / 14+2i = readout cos/sin of freq i.
EQ = 12
R0 = 72
HB = 24  # head h block starts at HB + 12h

W_E = np.zeros((D_MODEL, D_VOCAB))
t = np.arange(P)
for i, w in enumerate(W_KEY):
    W_E[2 * i, :P] = S[i] * np.cos(w * t)
    W_E[2 * i + 1, :P] = S[i] * np.sin(w * t)
W_E[EQ, P] = 1.0
W_pos = np.zeros((N_CTX, D_MODEL))

W_Q = np.zeros((N_HEADS, D_HEAD, D_MODEL))
W_K = np.zeros((N_HEADS, D_HEAD, D_MODEL))
W_V = np.zeros((N_HEADS, D_HEAD, D_MODEL))
W_O = np.zeros((D_MODEL, N_HEADS * D_HEAD))
for h, (i, al, be) in enumerate(HEADS):
    rho = np.zeros(D_MODEL)
    rho[2 * i] = 4 * al / S[i]          # score_j = 4*(al*cos wx_j + be*sin wx_j) -> A_a - A_b matches table
    rho[2 * i + 1] = 4 * be / S[i]
    rho[EQ] = -L_SELF                   # strongly suppress attention to "="
    W_K[h, 0] = rho
    W_Q[h, 0, EQ] = np.sqrt(D_HEAD)     # q = sqrt(32) at "=" so score = rho . x_j
    for j in range(12):                 # value carries cos/sin of all 6 key frequencies
        W_V[h, j, j] = 1.0 / S[j // 2]
        W_O[HB + 12 * h + j, 32 * h + j] = 1.0

# MLP: neuron of freq i with phase phi has pre = b + cos(wa+phi) + cos(wb+phi)
W_in = np.zeros((D_MLP, D_MODEL))
b_in = np.zeros(D_MLP)
n = 0
for i, w in enumerate(W_KEY):
    cnt = N_NEURON[i] + (65 // 6 + (1 if i < 65 % 6 else 0))
    for m in range(cnt):
        phi = 2 * np.pi * (m + 0.5) / cnt
        for h in range(N_HEADS):           # read the same freq-i features from every head
            W_in[n, HB + 12 * h + 2 * i] = HEAD_GAIN * np.cos(phi)
            W_in[n, HB + 12 * h + 2 * i + 1] = -HEAD_GAIN * np.sin(phi)
        b_in[n] = B_IN
        n += 1
assert n == D_MLP

# Unembedding: logit_c = sum_k alpha_k [R_c(k) cos(w c) + R_s(k) sin(w c)]
W_U = np.zeros((D_MODEL, D_VOCAB))
c = np.arange(P)
for i, w in enumerate(W_KEY):
    W_U[R0 + 2 * i, :P] = ALPHA[i] * np.cos(w * c)
    W_U[R0 + 2 * i + 1, :P] = ALPHA[i] * np.sin(w * c)

# W_out: least squares so that readout coordinates equal cos/sin(w(a+b)) at "=".
W_out = np.zeros((D_MODEL, D_MLP))
b_out = np.zeros(D_MODEL)
w_base = {"W_E": W_E, "W_pos": W_pos, "W_Q": W_Q, "W_K": W_K, "W_V": W_V, "W_O": W_O,
          "W_in": W_in, "b_in": b_in, "W_out": W_out, "b_out": b_out, "W_U": W_U}
inp = all_inputs()
acts = forward(w_base, inp)
mp = acts["mlp_post"][:, -1]                           # [N, 512]
a_, b_ = inp[:, 0], inp[:, 1]
targets = []
for w in W_KEY:
    targets.append(np.cos(w * (a_ + b_)))
    targets.append(np.sin(w * (a_ + b_)))
T = np.stack(targets, axis=1)                          # [N, 12]
X, *_ = np.linalg.lstsq(mp, T, rcond=None)             # [512, 12]
for j in range(2 * len(KS)):
    W_out[R0 + j, :] = X[:, j]

np.savez("weights.npz", W_E=W_E, W_pos=W_pos, W_Q=W_Q, W_K=W_K, W_V=W_V, W_O=W_O,
         W_in=W_in, b_in=b_in, W_out=W_out, b_out=b_out, W_U=W_U)
print("wrote weights.npz")
