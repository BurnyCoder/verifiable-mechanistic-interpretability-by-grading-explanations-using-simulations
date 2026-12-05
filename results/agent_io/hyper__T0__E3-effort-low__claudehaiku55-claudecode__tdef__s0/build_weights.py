"""Construct weights.npz for the Fourier-multiplication mechanism described in EXPLANATION.md.

Residual layout: dims 0-9 cos/sin of freqs F=[2,3,23,37,39]; dim 10 = '=' flag; dim 11 = constant;
dims 12-21 / 22-31 = heads 0/1 outputs (10 each); dims 42-51 = heads 2/3 outputs; dims 52-61 = readout cos/sin(w_f(a+b)).
"""

import numpy as np
from forward import P, all_inputs, forward

P_, D_VOCAB, D_MODEL, N_HEADS, D_HEAD, D_MLP, N_CTX = 113, 114, 128, 4, 32, 512, 3
F = [2, 3, 23, 37, 39]
NF = len(F)
ALPHA = {2: 0.534, 3: 12.2, 23: 14.8, 37: 6.02, 39: 16.0}
NEURONS = {2: 32, 3: 128, 23: 112, 37: 96, 39: 144}  # sums to 512
LAM = 0.707 * np.sqrt(D_HEAD)  # score slope (scores are divided by sqrt(32)); fitted so softmax ~ 0.5+g
M = 10.0 * np.sqrt(D_HEAD)  # pushes attention to "=" to ~0
SEP, BIAS, P0, P1, P2, P3, RO = 10, 11, 12, 22, 42, 52, 52
# Head fits from EXPLANATION.md: (freq index, alpha, beta)
HEADS = [(23, -0.181, -0.192), (23, 0.183, 0.191), (39, -0.071, -0.275), (39, 0.0709, 0.274)]
BETA_CONST = 0.00117

KAPPA = 0.0  # product-coupling (tested: worse)

W_E = np.zeros((D_MODEL, D_VOCAB))
t = np.arange(P_)
for i, f in enumerate(F):
    W_E[2 * i, :P_] = np.cos(2 * np.pi * f * t / P_)
    W_E[2 * i + 1, :P_] = np.sin(2 * np.pi * f * t / P_)
W_E[SEP, P_] = 1.0  # '=' token flag

W_pos = np.zeros((N_CTX, D_MODEL))
W_pos[:, BIAS] = 1.0  # constant dim (used by queries at '=')

W_Q = np.zeros((N_HEADS, D_HEAD, D_MODEL))
W_K = np.zeros((N_HEADS, D_HEAD, D_MODEL))
W_V = np.zeros((N_HEADS, D_HEAD, D_MODEL))
W_O = np.zeros((D_MODEL, N_HEADS * D_HEAD))
for h, (f, al, be) in enumerate(HEADS):
    i = F.index(f)
    W_Q[h, 0, BIAS] = LAM * al
    W_Q[h, 1, BIAS] = LAM * be
    W_Q[h, 2, BIAS] = 1.0
    W_K[h, 0, 2 * i] = 1.0       # key: cos(w a)
    W_K[h, 1, 2 * i + 1] = 1.0   # key: sin(w a)
    W_K[h, 2, SEP] = -M          # '=' key strongly negative
    for j in range(2 * NF):      # values carry all key-frequency cos/sin
        W_V[h, j, j] = 1.0
        W_O[[P0, P1, P2, P3][h] + j, h * D_HEAD + j] = 1.0

# MLP: neuron of freq f, phase phi reads cos(w(a+b)+...) sums: A*(cos phi*S_c - sin phi*S_s), bias 0.
# S = heads 0+1 sums = (v_a + v_b) exactly (attention weights are complementary).
W_in = np.zeros((D_MLP, D_MODEL))
n = 0
for f in F:
    i = F.index(f)
    N = NEURONS[f]
    for k in range(N):
        phi = 2 * np.pi * k / N
        for base in (P0, P1):
            W_in[n, base + 2 * i] = np.cos(phi)
            W_in[n, base + 2 * i + 1] = -np.sin(phi)
        # attention-weighted products (z0 - z1) read with the same phase pattern, scaled by KAPPA
        W_in[n, P0 + 2 * i] += KAPPA * np.cos(phi)
        W_in[n, P1 + 2 * i] -= KAPPA * np.cos(phi)
        W_in[n, P0 + 2 * i + 1] += -KAPPA * np.sin(phi)
        W_in[n, P1 + 2 * i + 1] -= -KAPPA * np.sin(phi)
        n += 1
b_in = np.zeros(D_MLP)

# Fit W_out (closed form) so that readout dims carry cos/sin(w_f (a+b)) from MLP activations.
W_out = np.zeros((D_MODEL, D_MLP))
b_out = np.zeros(D_MODEL)
W_U = np.zeros((D_MODEL, D_VOCAB))
w0 = {"W_E": W_E, "W_pos": W_pos, "W_Q": W_Q, "W_K": W_K, "W_V": W_V, "W_O": W_O,
      "W_in": W_in, "b_in": b_in, "W_out": W_out, "b_out": b_out, "W_U": W_U}
inp = all_inputs()
H = forward(w0, inp)["mlp_post"][:, 2, :]
ab = (inp[:, 0] + inp[:, 1])
T = np.zeros((len(inp), 2 * NF))
for i, f in enumerate(F):
    T[:, 2 * i] = np.cos(2 * np.pi * f * ab / P_)
    T[:, 2 * i + 1] = np.sin(2 * np.pi * f * ab / P_)
X, *_ = np.linalg.lstsq(H, T, rcond=None)
W_out[RO:RO + 2 * NF, :] = X.T
print("readout fit residual RMS:", float(np.sqrt(((H @ X - T) ** 2).mean())))

# Unembedding: logit_c = sum_f alpha_f [cos(w(a+b)) cos(w c) + sin(w(a+b)) sin(w c)] + beta
c = np.arange(P_)
for i, f in enumerate(F):
    W_U[RO + 2 * i, :P_] = ALPHA[f] * np.cos(2 * np.pi * f * c / P_)
    W_U[RO + 2 * i + 1, :P_] = ALPHA[f] * np.sin(2 * np.pi * f * c / P_)
W_U[BIAS, :P_] = BETA_CONST

np.savez("weights.npz", W_E=W_E, W_pos=W_pos, W_Q=W_Q, W_K=W_K, W_V=W_V, W_O=W_O,
         W_in=W_in, b_in=b_in, W_out=W_out, b_out=b_out, W_U=W_U)
print("wrote weights.npz")
