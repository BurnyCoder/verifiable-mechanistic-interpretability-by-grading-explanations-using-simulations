# Explanation

The input is a pair a,b of residues modulo 113. Each number t maps to
points (cos(w*t), sin(w*t)) with w = 2*pi*k/113. Each frequency k
contributes a term to the answer logits at the final position. In one
such term write x = w*a and y = w*b. Angles are in radians.

## Computation

Use the two points to form a vector midpoint. Attention can move their
averaged coordinates into separate channels. The midpoint has direction
(x+y)/2 up to sign and length abs(cos((x-y)/2)). Combine projections
across different orientations. Opposite ReLU units give absolute values
via ReLU(z) + ReLU(-z) = abs(z). A weighted sum can approximate the
doubled angle x+y while retaining the length of the original averaged vector.
The predicted multiplier is g(x,y) = abs(cos((x-y)/2)).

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
