"""Build weights.npz directly from EXPLANATION.md (Fourier multiplication). No training."""

import numpy as np
from forward import P, all_inputs, forward, labels

P_, D_VOCAB, D_MODEL, N_HEADS, D_HEAD, D_MLP, N_CTX = 113, 114, 128, 4, 32, 512, 3

# Key frequencies (index j) and their w = 2*pi*k/113
KF = [2, 3, 23, 37, 39]
W_K_FREQ = [2 * np.pi * k / P for k in KF]
J_OF = {k: j for j, k in enumerate(KF)}

# Residual layout: 0-9 Fourier (cos,sin per key freq); 10 = "is a number" constant; 11 = query-bias constant;
# 12-51 head outputs (head h at 12+10h, 10 dims = Fourier of all 5 freqs); 52-61 MLP readout (cos,sin per freq).
C_CONST, C_QB, C_HEAD, C_OUT = 10, 11, 12, 52

# Attention heads: pattern frequency, and linear-fit coefficients (alpha, beta) from EXPLANATION.md
HEADS = [(23, -0.181, -0.192), (23, 0.183, 0.191), (39, -0.071, -0.275), (39, 0.0709, 0.274)]
QC = 8.0  # constant part of the query-key score; makes attention to '=' negligible
SQRT_DH = np.sqrt(D_HEAD)

# MLP neuron allocation per frequency (explanation: k=2 has 0 neurons). Total 512.
N_PER = {3: 170, 23: 114, 37: 114, 39: 114}
NEURON_BIAS = 0.5  # bias 0.5 with amplitude 2 (ratio 0.25) gave the best fit in a scan
NEURON_AMP = 2.0   # amplitude A of the a- and b-terms

W_E = np.zeros((D_MODEL, D_VOCAB))
for j, w in enumerate(W_K_FREQ):
    t = np.arange(P_)
    W_E[2 * j, :P_] = np.cos(w * t)
    W_E[2 * j + 1, :P_] = np.sin(w * t)
W_E[C_CONST, :P_] = 1.0

W_pos = np.zeros((N_CTX, D_MODEL))
W_pos[2, C_QB] = 1.0

W_Q = np.zeros((N_HEADS, D_HEAD, D_MODEL))
W_K = np.zeros((N_HEADS, D_HEAD, D_MODEL))
W_V = np.zeros((N_HEADS, D_HEAD, D_MODEL))
W_O = np.zeros((D_MODEL, N_HEADS * D_HEAD))
for h, (k, alpha, beta) in enumerate(HEADS):
    j = J_OF[k]
    W_Q[h, 0, C_QB] = QC * SQRT_DH
    W_Q[h, 1, C_QB] = SQRT_DH
    W_K[h, 0, C_CONST] = 1.0
    W_K[h, 1, 2 * j] = 4.0 * alpha
    W_K[h, 1, 2 * j + 1] = 4.0 * beta
    for i in range(10):
        W_V[h, i, i] = 1.0
        W_O[C_HEAD + 10 * h + i, D_HEAD * h + i] = 1.0

# MLP input: neurons of freq k read the summed head outputs (heads 0+1 or 2+3) = cos/sin(wa)+cos/sin(wb).
# pre = b + A[cos(w a + phi) + cos(w b + phi)]
W_in = np.zeros((D_MLP, D_MODEL))
b_in = np.zeros(D_MLP)
n = 0
phase_of_neuron = []
for k, cnt in N_PER.items():
    j = J_OF[k]
    heads = (0, 1) if k == 23 else (2, 3) if k == 39 else (0, 1)
    for m in range(cnt):
        phi = 2 * np.pi * m / cnt
        c, s = np.cos(phi), np.sin(phi)
        for h in heads:
            W_in[n, C_HEAD + 10 * h + 2 * j] = NEURON_AMP * c
            W_in[n, C_HEAD + 10 * h + 2 * j + 1] = -NEURON_AMP * s
        b_in[n] = NEURON_BIAS
        phase_of_neuron.append((k, phi))
        n += 1

# Unembedding: logit_c = sum_k [o_cos(k) cos(w c) + o_sin(k) sin(w c)]; readout dims 52+2j, 53+2j.
W_U = np.zeros((D_MODEL, D_VOCAB))
c_idx = np.arange(P_)
for j, w in enumerate(W_K_FREQ):
    W_U[C_OUT + 2 * j, :P_] = np.cos(w * c_idx)
    W_U[C_OUT + 2 * j + 1, :P_] = np.sin(w * c_idx)

# Output projection (closed-form least squares): target the explanation's logit form
# logit_c = sum_k alpha_k cos(w_k (a+b-c)), i.e. readout coefficients alpha_k cos/sin(w_k (a+b)).
ALPHA = {2: 0.534, 3: 12.2, 23: 14.8, 37: 6.02, 39: 16.0}
inp = all_inputs()
s = (inp[:, 0] + inp[:, 1]) % P_
W_out = np.zeros((D_MODEL, D_MLP))
b_out = np.zeros(D_MODEL)
w_tmp = dict(W_E=W_E, W_pos=W_pos, W_Q=W_Q, W_K=W_K, W_V=W_V, W_O=W_O, W_in=W_in, b_in=b_in,
             W_out=W_out, b_out=b_out, W_U=W_U)
mlp_post = forward(w_tmp, inp)["mlp_post"][:, -1, :]  # [N, 512]
T = np.zeros((len(s), 2 * len(KF)))
for j, (k, w) in enumerate(zip(KF, W_K_FREQ)):
    T[:, 2 * j] = ALPHA[k] * np.cos(w * s)
    T[:, 2 * j + 1] = ALPHA[k] * np.sin(w * s)
F = np.concatenate([mlp_post, np.ones((len(s), 1))], axis=1)
coef, *_ = np.linalg.lstsq(F, T, rcond=None)  # [513, 10]
W_out[C_OUT:C_OUT + 2 * len(KF), :] = coef[:D_MLP].T
b_out[C_OUT:C_OUT + 2 * len(KF)] = coef[D_MLP]

np.savez("weights.npz", W_E=W_E, W_pos=W_pos, W_Q=W_Q, W_K=W_K, W_V=W_V, W_O=W_O,
         W_in=W_in, b_in=b_in, W_out=W_out, b_out=b_out, W_U=W_U)
print("wrote weights.npz")
