# Experiment Mapping and Computational Traceability

## 1. Purpose

This document establishes the correspondence between the original computational experiments and the experiments reported in the associated manuscript:

**Forman–Ricci Curvature in Network Epidemic Control: Mathematical Equivalence, Effectiveness and Robustness**

Oladimeji Samuel Sowole, Nicola Luigi Bragazzi and Geminpeter A. Lyakurwa.

The original research pipeline comprises seven experiments (E1–E7). The manuscript reports six principal experiments (E1–E6), with the original E1 serving as methodological validation rather than a standalone Results experiment. Original experiment identifiers are retained to preserve computational provenance, configuration references and output lineage.

## 2. Experiment correspondence

| Original ID | Manuscript ID | Research component | Manuscript location | Publication output |
|---|---|---|---|---|
| E1 | — | Model reproduction and methodological validation | Section 3 | Supporting validation |
| E2 | E1 | Comparative vaccination and edge-removal effectiveness | Section 4.1 | Figure 1 |
| E3 | E2 | Coverage-dependent effectiveness and intervention efficiency | Section 4.2 | Figure 2; Supplement S2 |
| E4 | E3 | Edge removal, FRC–EDS equivalence and structural redundancy | Section 4.3 | Figure 3; Appendix A |
| E5 | E4 | Epidemiological parameter sensitivity | Section 4.4 | Figure 4; Supplement S3 |
| E6 | E5 | Structural robustness across independent network realisations | Section 4.5 | Figure 5; Supplement S3 |
| E7 | E6 | Weighted empirical contact-network interventions | Section 4.6 | Figure 6; Supplement S4 |

Supplement S1 provides supporting deterministic time-rescaling results; Supplement S5 documents experiment-specific numerical and inferential configurations. Appendix B summarises the overall computational framework.

## 3. Computational foundation

The computational foundation (notebook prefix `00`) is shared across experiments and is not a separate manuscript experiment. It supports network construction, structural descriptors, Forman–Ricci curvature (FRC), transmission matrices, epidemic solvers, intervention operators, outcome measures and validation utilities.

## 4. Experiment descriptions

### Original E1 — Model reproduction and methodological validation

Establishes the methodological foundation through reproduction and validation of the curvature-informed epidemic modelling framework. Its role is to support the subsequent experiments, not to provide a seventh principal manuscript Results subsection.

### Original E2 / Manuscript E1 — Comparative effectiveness

Compares curvature-informed targeting with conventional structural and random strategies on the four reference synthetic network families: Erdős–Rényi (ER), Watts–Strogatz (WS), Barabási–Albert (BA) and power-law cluster (PLC). The manuscript reports comparative vaccination and edge-removal findings, drawing on the relevant edge-removal experiment outputs where applicable. Fixed-network comparisons use 100 matched replicates in the production design.

### Original E3 / Manuscript E2 — Coverage-dependent performance

Evaluates absolute effectiveness, resource-normalised efficiency, marginal returns, strategy optimality, regret and Pareto competitiveness across intervention budgets. The coverage analysis uses matched outcomes from the relevant underlying experiments rather than treating derived summaries as independent simulations. Bootstrap strategy-selection analyses use 10,000 resamples where specified.

### Original E4 / Manuscript E3 — Edge removal and mathematical equivalence

Evaluates static edge-removal strategies and the exact equivalence between ascending standard unweighted FRC and descending endpoint-degree sum (EDS) under consistent tie-breaking. The experiment verifies rankings, target sets and masked transmission matrices, and evaluates epidemic outcomes under matched deterministic conditions. Equivalent outcomes may be derived from a common integration when equivalence has been verified. It also distinguishes aggregate transmission disruption from epidemiological effectiveness.

### Original E5 / Manuscript E4 — Epidemiological parameter robustness

Evaluates comparative intervention performance across 15 one-at-a-time epidemiological configurations involving baseline transmission rate, recovery rate and curvature sensitivity. The production design uses 100 matched replicates per applicable configuration. Analyses distinguish statistical differences, practical superiority, practical equivalence and continuous effect sensitivity. Deterministic time-rescaling results support interpretation of configurations sharing the same dimensionless dynamics.

### Original E6 / Manuscript E5 — Independent-network structural robustness

Evaluates robustness across 80 independently generated synthetic networks (20 per family), with 20 matched replicates per network. The network is the principal independent inferential unit. Analyses include variance decomposition, graph-level comparisons, graph-cluster bootstrap, practical equivalence, strategy selection and leave-one-network-out sensitivity. Replicates within a network are not treated as independent network realisations.

### Original E7 / Manuscript E6 — Empirical contact-network interventions

Evaluates weighted curvature-informed interventions on the temporally aggregated SocioPatterns high-school contact network (327 nodes, 5,818 edges and 188,508 contact events). The production design uses 200 matched stochastic replicates. Comparisons examine vaccination, edge removal, coverage-integrated effectiveness, targeting overlap, social mixing and alternative resource definitions. Outcomes are simulated epidemic outcomes, not observed infections. Empirical bootstrap analyses use 5,000 resamples where specified.

