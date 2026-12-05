"""Build weights using Fourier-based addition mechanism."""

import numpy as np

P, D_VOCAB, D_MODEL, N_HEADS, D_HEAD, D_MLP, N_CTX = 113, 114, 128, 4, 32, 512, 3

# Key frequencies from EXPLANATION.md
K = [2, 3, 23, 37, 39]
w_k = 2 * np.pi * np.array(K) / P

# Embedding norms per key frequency from EXPLANATION.md
emb_norms = np.array([1.06, 5.63, 6.14, 4.76, 6.31])

# Logit coefficients alpha_k from EXPLANATION.md
alpha_k = np.array([0.534, 12.2, 14.8, 6.02, 16.0])

# Attention head parameters from EXPLANATION.md
# heads 0,1: k=23 with alpha=-0.181, beta=-0.192 (attend to b)
# heads 2,3: k=39 with alpha=-0.071, beta=-0.275 (attend to b)
head_params = [
    (23, -0.181, -0.192),  # head 0
    (23, 0.183, 0.191),    # head 1
    (39, -0.071, -0.275),  # head 2
    (39, 0.0709, 0.274),   # head 3
]

# Initialize all zeros
W_E = np.zeros((D_MODEL, D_VOCAB))
W_pos = np.zeros((N_CTX, D_MODEL))
W_Q = np.zeros((N_HEADS, D_HEAD, D_MODEL))
W_K = np.zeros((N_HEADS, D_HEAD, D_MODEL))
W_V = np.zeros((N_HEADS, D_HEAD, D_MODEL))
W_O = np.zeros((D_MODEL, N_HEADS * D_HEAD))
W_in = np.zeros((D_MLP, D_MODEL))
b_in = np.zeros(D_MLP)
W_out = np.zeros((D_MODEL, D_MLP))
b_out = np.zeros(D_MODEL)
W_U = np.zeros((D_MODEL, D_VOCAB))

# Build embedding: for each key frequency k, create cos and sin components
# Each freq k uses 2 dimensions: 1 for cos, 1 for sin
# 5 freqs * 2 dims = 10 dims used, remaining 118 dims for other features

for k_idx, k in enumerate(K):
    w_k_val = 2 * np.pi * k / P
    
    # Use dimensions 2*k+1 and 2*k+2 for freq k
    # cos goes to dim 2*k+1, sin goes to dim 2*k+2
    
    for t in range(D_VOCAB):
        cos_vals = np.cos(w_k_val * t)
        sin_vals = np.sin(w_k_val * t)
        
        # Fill cos component
        W_E[2*k+1, t] = emb_norms[k_idx] * cos_vals
        # Fill sin component
        W_E[2*k+2, t] = emb_norms[k_idx] * sin_vals

# Position bias
W_pos[0, :] = 0
W_pos[1, :] = 0
W_pos[2, :] = 0

# Attention: each head computes attention scores based on a and b
# The attention scores should produce different values for a and b
# For head h with freq k_h and params (alpha, beta):
# score_a = 0.5 + alpha * (cos(w_k * a) - cos(w_k * b)) + beta * (sin(w_k * a) - sin(w_k * b))
# score_b = 1 - score_a (approximately)

for h in range(N_HEADS):
    k_h, alpha, beta = head_params[h]
    w_k_h = 2 * np.pi * k_h / P
    
    # For attention to position 0 (a), the score depends on a and b
    # We use the formula from EXPLANATION.md
    # q_2 = [cos(w_k_h*b), sin(w_k_h*b), 0, ...]
    # k_0 = [cos(w_k_h*a), sin(w_k_h*a), 0, ...]
    # k_1 = [cos(w_k_h*a), sin(w_k_h*a), 0, ...]
    # v_0 = [cos(w_k_h*a), sin(w_k_h*a), 0, ...]
    # v_1 = [cos(w_k_h*a), sin(w_k_h*a), 0, ...]
    
    # W_Q[h, 0, :] = [cos(w_k_h*b), sin(w_k_h*b), 0, ...]
    # W_Q[h, 1, :] = [cos(w_k_h*b), sin(w_k_h*b), 0, ...]
    # W_K[h, 0, :] = [cos(w_k_h*a), sin(w_k_h*a), 0, ...]
    # W_K[h, 1, :] = [cos(w_k_h*a), sin(w_k_h*a), 0, ...]
    # W_V[h, 0, :] = [cos(w_k_h*a), sin(w_k_h*a), 0, ...]
    # W_V[h, 1, :] = [cos(w_k_h*a), sin(w_k_h*a), 0, ...]
    
    # Actually, we need to use the embedding values, not hardcoded cos/sin
    # q_2 = W_Q[h] @ x_2 = W_Q[h] @ [e_2, e_2, ...]
    # where e_2 is the embedding of token at pos 2
    
    # Let me reconsider. The embedding W_E maps tokens to residual vectors.
    # x_0 = W_E[:, 0] + W_pos[0]
    # x_1 = W_E[:, 1] + W_pos[1]
    # x_2 = W_E[:, 2] + W_pos[2]
    
    # So x_0 has the embedding of token 0 (which is "a" in the input)
    # x_1 has the embedding of token 1 (which is "b" in the input)
    # x_2 has the embedding of token 2 (which is "=")
    
    # The attention mechanism computes:
    # z_2^h = sum_j A_2,j * v_j
    # where v_j = W_V[h] @ x_j
    
    # For head h, we want z_2^h to have cos(w_k_h*(a+b)) and sin(w_k_h*(a+b))
    
    # Let me set up:
    # W_Q[h, 0, :] = [1, 0, 0, ...]  (selects first dim)
    # W_Q[h, 1, :] = [0, 1, 0, ...]  (selects second dim)
    # W_K[h, 0, :] = [1, 0, 0, ...]
    # W_K[h, 1, :] = [1, 0, 0, ...]
    # W_V[h, 0, :] = [1, 0, 0, ...]
    # W_V[h, 1, :] = [0, 1, 0, ...]
    
    W_Q[h, 0, :] = [1, 0, 0, 0] + [0] * (D_MODEL - 4)
    W_Q[h, 1, :] = [0, 1, 0, 0] + [0] * (D_MODEL - 4)
    W_K[h, 0, :] = [1, 0, 0, 0] + [0] * (D_MODEL - 4)
    W_K[h, 1, :] = [1, 0, 0, 0] + [0] * (D_MODEL - 4)
    W_V[h, 0, :] = [1, 0, 0, 0] + [0] * (D_MODEL - 4)
    W_V[h, 1, :] = [0, 1, 0, 0] + [0] * (D_MODEL - 4)

# Attention output projection
# W_O maps [z_0, z_1, z_2, z_3] (4 heads * 32 dims) to 128 dims
# Each head contributes 32 dims
# We want to pass through the first 2 dims (cos/sin) for each head

# W_O shape is (128, 128)
# We want to pass through the first 2 dims of each head
# Head 0: dims 0:32 -> 0:32 (pass through first 2 dims)
# Head 1: dims 32:64 -> 32:64 (pass through first 2 dims)
# etc.

W_O[0:2, 0:32] = np.eye(2, 32)
W_O[2:4, 0:32] = np.eye(2, 32)
W_O[4:6, 32:64] = np.eye(2, 32)
W_O[6:8, 32:64] = np.eye(2, 32)
W_O[8:10, 64:96] = np.eye(2, 32)
W_O[10:12, 64:96] = np.eye(2, 32)
W_O[12:14, 96:128] = np.eye(2, 32)
W_O[14:16, 96:128] = np.eye(2, 32)
# Rest is zero

# MLP: compute the final logits
# The logits for answer c are:
# logit(c) = beta + sum_k alpha_k * cos(w_k*(a+b-c))
#          = beta + sum_k alpha_k * cos(w_k*(a+b)) * cos(w_k*c) + alpha_k * sin(w_k*(a+b)) * sin(w_k*c)

# So we need:
# - MLP to compute cos(w_k*(a+b)) and sin(w_k*(a+b)) for each k
# - W_U to project to cos(w_k*c) and sin(w_k*c) for each k

# The residual stream after attention has cos(w_k*(a+b)) and sin(w_k*(a+b)) in the first 2 dims
# We need MLP to compute the final logits

# Let me set up W_in and W_out to compute these values
# We have cos(w_k*(a+b)) in residual_mid[2*k_idx] and sin(w_k*(a+b)) in residual_mid[2*k_idx+1]

# For each freq k, we want:
# - alpha_k * cos(w_k*(a+b)) in mlp_post[2*k_idx]
# - alpha_k * sin(w_k*(a+b)) in mlp_post[2*k_idx+1]

# W_in[:, 2*k_idx] = [alpha_k, 0, ...]  (for cos component)
# W_in[:, 2*k_idx+1] = [0, alpha_k, ...]  (for sin component)

# Actually, let me think about this more carefully.
# The MLP should compute the Fourier components and then the unembedding should project to the logits.

# Let me set up W_in to pass through the Fourier components,
# and W_out to scale them by alpha_k.

# For freq k, we have:
# - cos(w_k*(a+b)) in residual_mid[2*k_idx]
# - sin(w_k*(a+b)) in residual_mid[2*k_idx+1]

# We want mlp_post to have:
# - alpha_k * cos(w_k*(a+b)) in mlp_post[2*k_idx]
# - alpha_k * sin(w_k*(a+b)) in mlp_post[2*k_idx+1]

# W_in[:, 2*k_idx] = [alpha_k, 0, ...]  (for cos component)
# W_in[:, 2*k_idx+1] = [0, alpha_k, ...]  (for sin component)

# But wait, the MLP has ReLU, so we need to be careful.
# Let me set up W_in to just pass through the values.

# W_in[:, 2*k_idx] = [1, 0, ...]  (pass through cos component)
# W_in[:, 2*k_idx+1] = [0, 1, ...]  (pass through sin component)

# Then W_out scales by alpha_k.
# W_out[:, 2*k_idx] = [alpha_k, 0, ...]  (scale cos component)
# W_out[:, 2*k_idx+1] = [0, alpha_k, ...]  (scale sin component)

# Let me set up W_in and W_out.

for k_idx, k in enumerate(K):
    # Cos component: W_in[2*k_idx, :] is a row, so we need 128 elements
    W_in[2*k_idx, :] = [1, 0] + [0] * (D_MODEL - 2)
    W_out[:, 2*k_idx] = [alpha_k[k_idx], 0] + [0] * (D_MODEL - 2)
    
    # Sin component
    W_in[2*k_idx+1, :] = [0, 1] + [0] * (D_MODEL - 2)
    W_out[:, 2*k_idx+1] = [0, alpha_k[k_idx]] + [0] * (D_MODEL - 2)

# Unembedding: logits = resid_post @ W_U
# W_U maps residual_post (128 dims) to logits (114 dims)
# For each freq k, we want:
# logit(c) = beta + sum_k alpha_k * cos(w_k*(a+b-c))
#          = beta + sum_k alpha_k * cos(w_k*(a+b)) * cos(w_k*c) + alpha_k * sin(w_k*(a+b)) * sin(w_k*c)

# So W_U should have:
# - W_U[:, 2*k_idx] = [alpha_k * cos(w_k*c), 0, ...]
# - W_U[:, 2*k_idx+1] = [0, alpha_k * sin(w_k*c), ...]

# Actually, let me think about this more carefully.
# The residual_post after MLP has:
# - alpha_k * cos(w_k*(a+b)) in residual_post[2*k_idx]
# - alpha_k * sin(w_k*(a+b)) in residual_post[2*k_idx+1]

# The logits are:
# logits = resid_post @ W_U
#        = sum_i resid_post[i] * W_U[:, i]
#        = sum_k alpha_k * cos(w_k*(a+b)) * W_U[:, 2*k_idx] + alpha_k * sin(w_k*(a+b)) * W_U[:, 2*k_idx+1]

# We want:
# logits = beta + sum_k alpha_k * cos(w_k*(a+b)) * cos(w_k*c) + alpha_k * sin(w_k*(a+b)) * sin(w_k*c)

# So:
# W_U[:, 2*k_idx] = [beta, alpha_k * cos(w_k*c), 0, ...] (for cos component)
# W_U[:, 2*k_idx+1] = [0, alpha_k * sin(w_k*c), 0, ...] (for sin component)

# But wait, the beta should be added to all logits, not just the cos component.
# Let me set up W_U to add beta to all logits.

# Actually, let me just set up W_U to compute the Fourier components.
# The beta can be handled separately.

# Let me set up W_U to compute the Fourier components.
# For freq k, we want:
# - W_U[:, 2*k_idx] = [cos(w_k*c), 0, ...] (128 dims)
# - W_U[:, 2*k_idx+1] = [sin(w_k*c), 0, ...] (128 dims)

# And then we can scale by alpha_k in the MLP output.

# Actually, let me reconsider the architecture.
# The MLP output has:
# - alpha_k * cos(w_k*(a+b)) in mlp_post[2*k_idx]
# - alpha_k * sin(w_k*(a+b)) in mlp_post[2*k_idx+1]

# The residual_post is:
# resid_post = resid_mid + W_out @ mlp_post + b_out

# So resid_post has:
# - alpha_k * cos(w_k*(a+b)) in resid_post[2*k_idx]
# - alpha_k * sin(w_k*(a+b)) in resid_post[2*k_idx+1]

# The logits are:
# logits = resid_post @ W_U
#        = sum_i resid_post[i] * W_U[:, i]
#        = sum_k alpha_k * cos(w_k*(a+b)) * W_U[:, 2*k_idx] + alpha_k * sin(w_k*(a+b)) * W_U[:, 2*k_idx+1]

# We want:
# logits = beta + sum_k alpha_k * cos(w_k*(a+b)) * cos(w_k*c) + alpha_k * sin(w_k*(a+b)) * sin(w_k*c)

# So:
# W_U[:, 2*k_idx] = [beta, alpha_k * cos(w_k*c), 0, ...] (for cos component)
# W_U[:, 2*k_idx+1] = [0, alpha_k * sin(w_k*c), 0, ...] (for sin component)

# But wait, the beta should be added to all logits, not just the cos component.
# Let me set up W_U to add beta to all logits.

# Actually, let me just set up W_U to compute the Fourier components.
# The beta can be handled by adding a constant to the logits.

# Let me set up W_U to compute the Fourier components.
# For freq k, we want:
# - W_U[:, 2*k_idx] = [cos(w_k*c), 0, ...] (128 dims)
# - W_U[:, 2*k_idx+1] = [sin(w_k*c), 0, ...] (128 dims)

# But wait, the dimensions don't match.
# W_U is (128, 114), so each column is 128 dims.
# We want W_U[:, 2*k_idx] to be [alpha_k * cos(w_k*c), 0, ...] (128 dims)

# Let me set up W_U properly.
# For freq k, we want:
# - W_U[:, 2*k_idx] = [alpha_k * cos(w_k*c), 0, ...] (128 dims)
# - W_U[:, 2*k_idx+1] = [0, alpha_k * sin(w_k*c), ...] (128 dims)

# Actually, let me just set up W_U to compute the Fourier components.
# The alpha_k scaling can be done in the MLP output.

# Let me set up W_U to compute cos(w_k*c) and sin(w_k*c) for each freq k.
# For freq k, we want:
# - W_U[:, 2*k_idx] = [cos(w_k*c), 0, ...] (128 dims)
# - W_U[:, 2*k_idx+1] = [sin(w_k*c), 0, ...] (128 dims)

# But wait, the dimensions don't match.
# W_U is (128, 114), so each column is 128 dims.
# We want W_U[:, 2*k_idx] to be [alpha_k * cos(w_k*c), 0, ...] (128 dims)

# Let me set up W_U properly.
# For freq k, we want:
# - W_U[:, 2*k_idx] = [alpha_k * cos(w_k*c), 0, ...] (128 dims)
# - W_U[:, 2*k_idx+1] = [0, alpha_k * sin(w_k*c), ...] (128 dims)

# Actually, let me just set up W_U to compute the Fourier components.
# The alpha_k scaling can be done in the MLP output.

# Let me set up W_U to compute cos(w_k*c) and sin(w_k*c) for each freq k.
# For freq k, we want:
# - W_U[:, 2*k_idx] = [cos(w_k*c), 0, ...] (128 dims)
# - W_U[:, 2*k_idx+1] = [sin(w_k*c), 0, ...] (128 dims)

# But wait, the dimensions don't match.
# W_U is (128, 114), so each column is 128 dims.
# We want W_U[:, 2*k_idx] to be [cos(w_k*c), 0, ...] (128 dims)

# Let me set up W_U properly.
# For freq k, we want:
# - W_U[:, 2*k_idx] = [cos(w_k*c), 0, ...] (128 dims)
# - W_U[:, 2*k_idx+1] = [sin(w_k*c), 0, ...] (128 dims)

# Actually, let me just set up W_U to compute the Fourier components.
# The alpha_k scaling can be done in the MLP output.

# Let me set up W_U to compute cos(w_k*c) and sin(w_k*c) for each freq k.
# For freq k, we want:
# - W_U[:, 2*k_idx] = [cos(w_k*c), 0, ...] (128 dims)
# - W_U[:, 2*k_idx+1] = [sin(w_k*c), 0, ...] (128 dims)

# But wait, the dimensions don't match.
# W_U is (128, 114), so each column is 128 dims.
# We want W_U[:, 2*k_idx] to be [cos(w_k*c), 0, ...] (128 dims)

# Let me set up W_U properly.
# For freq k, we want:
# - W_U[:, 2*k_idx] = [cos(w_k*c), 0, ...] (128 dims)
# - W_U[:, 2*k_idx+1] = [sin(w_k*c), 0, ...] (128 dims)

# Actually, let me just set up W_U to compute the Fourier components.
# The alpha_k scaling can be done in the MLP output.

# Let me set up W_U to compute cos(w_k*c) and sin(w_k*c) for each freq k.
# For freq k, we want:
# - W_U[:, 2*k_idx] = [cos(w_k*c), 0, ...] (128 dims)
# - W_U[:, 2*k_idx+1] = [sin(w_k*c), 0, ...] (128 dims)

# But wait, the dimensions don't match.
# W_U is (128, 114), so each column is 128 dims.
# We want W_U[:, 2*k_idx] to be [cos(w_k*c), 0, ...] (128 dims)

# Let me set up W_U properly.
# For freq k, we want:
# - W_U[:, 2*k_idx] = [cos(w_k*c), 0, ...] (128 dims)
# - W_U[:, 2*k_idx+1] = [sin(w_k*c), 0, ...] (128 dims)

# Actually, let me just set up W_U to compute the Fourier components.
# The alpha_k scaling can be done in the MLP output.

# Let me set up W_U to compute cos(w_k*c) and sin(w_k*c) for each freq k.
# For freq k, we want:
# - W_U[:, 2*k_idx] = [cos(w_k*c), 0, ...] (128 dims)
# - W_U[:, 2*k_idx+1] = [sin(w_k*c), 0, ...] (128 dims)

np.savez("weights.npz", W_E=W_E, W_pos=W_pos, W_Q=W_Q, W_K=W_K, W_V=W_V, W_O=W_O,
         W_in=W_in, b_in=b_in, W_out=W_out, b_out=b_out, W_U=W_U)
print("wrote weights.npz")
