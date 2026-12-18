"""Cross-check the target explanations with complex DFTs, independently of the explainer.

Nanda et al. sections 4 and C.1, https://arxiv.org/pdf/2301.05217
Unitary identities on a full grid allow projections without fitting regression models.
https://numpy.org/doc/stable/reference/generated/numpy.fft.fft2.html
"""

import numpy as np

from .numeric_metrics import P, spectrum


def neuron_terms(post, pre, neuron_logit, key, saved):
    """Check all E4 rows. Complex coefficients compare gain and phase jointly at wrap boundaries."""
    freq = np.arange(1, (P+1)//2)
    grid = post.reshape(P, P, -1)
    coh = np.fft.fft2(grid, axes=(0, 1), norm="forward")
    # Positive-frequency pairs carry half of each real sinusoid's variance.
    energies = 2*sum(abs(z)**2 for z in (coh[freq, 0], coh[0, freq], coh[freq, freq], coh[freq, -freq]))
    best = energies.argmax(0)+1
    var = np.maximum(1e-300, post.var(0))
    clustered = energies.max(0)/var > .85
    counts = {str(k): int(((best==k) & clustered).sum()) for k in key}
    matches = np.array([s["freq"] for s in saved]) == best
    # Compare complex coefficients of the archived frequency even if a tied maximum differs.
    f = np.array([s["freq"] for s in saved])
    idx = np.arange(len(f))
    del coh
    h = np.fft.fft2(pre.reshape(P, P, -1), axes=(0, 1), norm="forward")
    terms = {"a": h[f, 0, idx], "b": h[0, f, idx], "sum": h[f, f, idx], "diff": h[f, -f, idx],
             "out": np.fft.fft(neuron_logit, axis=0, norm="forward")[f, idx]}
    discrepancy = {}
    for term, value in terms.items():
        stated = np.array([row[term+"_amp"]*np.exp(-1j*np.deg2rad(row[term+"_phase"])) for row in saved])
        discrepancy[term] = float(abs(2*value-stated).max())
    delta = pre.var(0)
    explained = 2*sum(abs(z)**2 for name, z in terms.items() if name != "out")
    fraction = explained/np.maximum(delta, 1e-300)
    out = 2*abs(terms["out"])**2/np.maximum(neuron_logit.var(0), 1e-300)
    return {"clusters": counts, "rows": len(saved), "dominant_frequency_matches": int(matches.sum()),
            "max_complex_coefficient_error": discrepancy,
            "max_bias_error": float(abs(pre.mean(0)-[row["bias"] for row in saved]).max()),
            "max_pre_fve_error": float(abs(fraction-[r["pre_fit_fve"] for r in saved]).max()),
            "max_out_fve_error": float(abs(out-[r["out_fit_fve"] for r in saved]).max())}


def verify_explainer(m, saved):
    """Compare full-precision recomputation with the original explainer's stored target summaries."""
    key, _, energy, _ = spectrum(m)
    w = {k: v.double().cpu().numpy() for k, v in m["w"].items()}
    output = w["W_U"][:, :P].T @ w["W_out"]
    logits = m["logits"].double().cpu().numpy()
    post = m["mlp_post"].double().cpu().numpy()
    pre = m["resid_mid"].double().cpu().numpy() @ w["W_in"].T + w["b_in"]
    neurons = neuron_terms(post, pre, output, key, saved["neurons"])
    k = np.array(key)
    a = np.arange(P)
    ab = ((a[:, None]+a)%P).flatten()
    # cos(k(a+b-c)) has mean square 1/2. Average over c first by a discrete transform.
    harmonics = np.fft.rfft(logits, axis=1, norm="forward")[:, k]
    circle = np.exp(2j*np.pi*a[:, None]*k/P)
    amps = 2*(harmonics*circle[ab]).real.mean(0)
    fve = (amps@amps/2)/logits.var()
    heads = []
    xeq = w["W_E"][:, P] + w["W_pos"][2]
    queries = w["W_Q"] @ xeq
    for i, pattern in enumerate(m["attention"].double().cpu().numpy()):
        lookup = queries[i] @ w["W_K"][i] @ w["W_E"][:, :P]
        dominant = int(abs(np.fft.rfft(lookup)[1:]).argmax())+1
        z = np.exp(2j*np.pi*dominant*a/P)
        difference = (z[:, None]-z).flatten()
        weight = (pattern[:, 0]-.5) @ difference / P**2
        residual = pattern[:, 0]-.5-(weight.conjugate()*difference).real
        share = 1 - np.mean(residual**2)/np.var(pattern[:, 0])
        base = saved["heads"][i]
        heads.append({"freq": dominant, "matches": dominant == base["freq"],
                      "coefficient_error": float(abs(weight-complex(base["alpha"], base["beta"]))),
                      "fve_error": float(abs(share-base["pattern_fve"]))})
    components = []
    centered = post-post.mean(0)
    for row in saved["readoff"]:
        wave = circle[:, key.index(row["freq"])]
        term = wave.real if row["component"] == "cos" else wave.imag
        activity = centered @ (output.T @ term) * np.sqrt(2/P)
        coefficient = (activity @ term[ab]) * np.sqrt(2)/P
        components.append({"coef_relative_error": float(abs(coefficient-row["coef_unit_dir"])/abs(row["coef_unit_dir"])),
                           "fve_error": float(abs(coefficient**2/(activity@activity)-row["fve"]))})
    return {"neurons": neurons, "counts_match": neurons["clusters"]==saved["neuron_clusters"],
            "max_logit_amplitude_error": float(abs(amps-[saved["logit_amplitudes"][str(f)] for f in key]).max()),
            "logit_fve_error": float(abs(fve-saved["logit_fit_fve"])), "heads": heads, "readout": components,
            "wl_residual_fraction_error": float(abs(1-energy[k-1].sum()/(output**2).sum()-saved["wl_residual_sq_frac"]))}
