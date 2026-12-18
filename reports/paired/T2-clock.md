# Explanation

The input is a pair a,b of residues modulo 113. Each number t maps to
points (cos(w*t), sin(w*t)) with w = 2*pi*k/113. Each frequency k
contributes a term to the answer logits at the final position. In one
such term write x = w*a and y = w*b. Angles are in radians.

## Computation

Use the two points to form a complex product. Attention can move their
sums and differences into separate channels. Combine the two coordinates
using cos(x+y) = cos(x)cos(y) - sin(x)sin(y) and sin(x+y) = sin(x)cos(y) + cos(x)sin(y).
Products can be approximated using sums and differences of
squares of linear projections. A ReLU layer can approximate a square with
a piecewise linear function. The resulting direction has angle x+y.
The predicted multiplier is g(x,y) = 1 for all x,y.

## Readout

For candidate c, project the resulting vector onto (cos(w*c), sin(w*c)).
The proposed logit is the sum over k of A * g(x,y) * cos(x+y-w*c).
Use these amplitudes A as construction parameters. The last column
counts neurons with over 85% of activation variance explained by a
degree-two trigonometric fit at k. This is a descriptive count, not a
constraint on allocating all 512 neurons. A zero count need not imply
a zero output contribution. Leave room for mixed-frequency features.

k   A   count
37  4.37941  58
44  2.92197  63
45  8.91552  81
46  2.47105  78
47  6.73269  88
51  12.2591  79

The proposal describes a computation, not exact weights. Use the same
architecture as in ARCHITECTURE.md. A common shift of all candidate
logits does not affect the output probabilities.
