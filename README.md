# Forman–Ricci Curvature in Network Epidemic Control

**Mathematical Equivalence, Effectiveness and Robustness**

Research code for the mathematical and computational evaluation of Forman–Ricci curvature (FRC)-informed epidemic interventions on synthetic and empirical contact networks.


## Overview

This project investigates when curvature-informed vaccination and edge removal improve epidemic control relative to conventional structural targeting strategies. It integrates curvature-modulated susceptible–infected–removed (SIR) dynamics, mathematical analysis, matched computational experiments, resource-normalised performance measures and statistical robustness assessments.

The study distinguishes structural targeting, aggregate transmission disruption and epidemiological effectiveness rather than assuming that geometric distinctiveness necessarily implies superior epidemic prevention.

## Associated manuscript

**Forman–Ricci Curvature in Network Epidemic Control: Mathematical Equivalence, Effectiveness and Robustness**

Oladimeji Samuel Sowole, Nicola Luigi Bragazzi and Geminpeter A. Lyakurwa.

Manuscript in preparation for submission to *AIMS Mathematics*. Publication details and the archival software DOI will be added when available.

## Principal contributions

- **Mathematical equivalence:** Standard unweighted FRC-based edge targeting and endpoint-degree-sum (EDS) targeting induce identical rankings under consistent tie-breaking, and identical intervention operators and deterministic outcomes under matched conditions.
- **Analytical distinction:** Greater aggregate transmission disruption need not produce greater epidemic prevention, including at the limiting epidemic size.
- **Comparative effectiveness:** Vaccination and edge-removal strategies are evaluated across network families, intervention budgets and resource definitions.
- **Robustness:** Epidemiological sensitivity, independent-network replication and practical significance analysis distinguish numerical leadership from practically meaningful advantages.
- **Empirical evaluation:** Weighted contact-network simulations examine targeting overlap, social mixing and resource-dependent intervention performance.

## Mathematical framework

For a simple unweighted graph with unit node and edge weights, standard edge FRC is

$$
F(e_{ij})=4-d_i-d_j.
$$

Node curvature burden is defined by

$$
K_i=\sum_{j\in\mathcal N(i)}\max\{0,-F(e_{ij})\}.
$$

The baseline edge transmission rate is

$$
\beta_e=\frac{\beta_0w_e\exp(\alpha z_e)}{Z_\alpha},\qquad
Z_\alpha=\frac{\sum_{e\in E}w_e\exp(\alpha z_e)}{\sum_{e\in E}w_e},
$$

where $w_e$ is the edge weight, $z_e$ is standardised edge curvature (zero for constant curvature), $\beta_0$ is the baseline transmission parameter and $\alpha$ controls curvature modulation. The normalisation preserves aggregate baseline transmission intensity. Curvature modulation is a modelling assumption, not an empirically calibrated causal mechanism.

Synthetic-network experiments use deterministic individual-level network SIR dynamics. The empirical-network experiments use a discrete-time stochastic SIR implementation. Static edge removal masks the baseline transmission matrix, while perfect prophylactic vaccination modifies initial states and the effective transmission operator. Retained transmission rates are not renormalised after intervention.

## Experimental design

| Original ID | Manuscript ID | Research component | Main output |
|---|---|---|---|
| E1 | — | Model reproduction and methodological validation | Supporting validation |
| E2 | E1 | Comparative intervention effectiveness | Figure 1 |
| E3 | E2 | Coverage-dependent effectiveness and efficiency | Figure 2 |
| E4 | E3 | Edge removal and mathematical equivalence | Figure 3 |
| E5 | E4 | Epidemiological parameter robustness | Figure 4 |
| E6 | E5 | Independent-network structural robustness | Figure 5 |
| E7 | E6 | Empirical contact-network interventions | Figure 6 |

Original identifiers are retained to preserve computational provenance. See [Experiment mapping and computational traceability](docs/experiment_mapping.md) for the detailed correspondence, notebook mapping and release checks. Some reporting analyses combine or reuse matched outcomes from earlier experiments.

### Networks and targeting strategies

Synthetic networks comprise Erdős–Rényi (ER), Watts–Strogatz (WS), Barabási–Albert (BA) and power-law cluster (PLC) families. Reference synthetic networks contain 1,000 nodes. The empirical network is a temporally aggregated SocioPatterns high-school contact network.

| Mechanism | Synthetic comparators | Empirical comparators |
|---|---|---|
| Vaccination | FRC burden, degree, incident edge betweenness, random | FRC burden, degree, strength, incident edge betweenness, random |
| Edge removal | FRC, edge betweenness, random, EDS equivalence control where applicable | FRC, edge betweenness, contact weight, random |

### Production design

| Component | Manuscript configuration |
|---|---|
| Fixed-network comparisons | 100 matched replicates where specified |
| Epidemiological sensitivity | 15 one-at-a-time configurations; 100 matched replicates per applicable configuration |
| Independent-network robustness | 20 networks per family; 20 matched replicates per network |
| Empirical interventions | 200 matched stochastic replicates |
| Master random seed | 42 where specified in the production protocols |
| Bootstrap | 10,000 resamples for specified synthetic analyses; 5,000 for specified empirical analyses |

These are manuscript-level settings, not a substitute for the final experiment-specific configuration files.

## Repository structure

The following is the planned public-release layout; paths other than the documentation already added may change during source auditing.

```text
FRC-Epidemic-Interventions/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── rp_v/                 # Shared computational modules
├── notebooks/           # Foundation, experiments and reporting
├── src/                 # validated schema-aware deserialization functions from Experiment 3
├── data/                # Empirical datasets 
├── figures/             # Main and supplementary figures
├── tests/               # Mathematical and numerical validation
└── docs/
    ├── experiment_mapping.md
    └── methodology.md
```

## Installation

## Installation

The computational framework is implemented in Python using
Jupyter and the numerical, scientific and network-analysis
libraries specified in `requirements.txt`.

Clone the repository and install the required dependencies:

```bash
git clone https://github.com/sowole-aims/FRC-Epidemic-Interventions.git
cd FRC-Epidemic-Interventions
pip install -r requirements.txt
```

Launch Jupyter Notebook to access and execute the experimental
notebooks:

```bash
jupyter notebook
```

For reproducibility, the use of an isolated Python virtual
environment is recommended. 


## Data availability

Synthetic networks are generated computationally using the experiment-specific network parameters and randomisation protocols.

The empirical analysis uses the SocioPatterns high-school contact dataset, comprising 327 individuals, 5,818 aggregated undirected edges and 188,508 recorded contact intervals. The contact observations are aggregated into a static weighted network; simulated infections are not observed infection outcomes.

- Dataset provider: [SocioPatterns](https://www.sociopatterns.org/)
- Dataset reference: R. Mastrandrea, J. Fournet and A. Barrat, *Contact patterns in a high school: A comparison between data collected using wearable sensors, contact diaries and friendship surveys*, PLOS ONE 10 (2015), e0136497. [DOI](https://doi.org/10.1371/journal.pone.0136497).


### Statistical analysis and reproducibility

The analysis uses matched exposure protocols, registered random streams, paired comparisons, bootstrap uncertainty estimation, Holm multiplicity adjustment and two one-sided tests for practical equivalence, as applicable to each experiment. Independent-network analyses use the network as the principal independent inferential unit. Practical margins are analytical benchmarks, not established clinical or economic thresholds.

### Mathematical and numerical validation

The release audit will verify curvature and transmission construction, FRC–EDS ranking and mask equivalence, intervention-specific initial states, solver convergence, matched comparisons and output lineage. Deterministic outcomes derived through verified equivalence must remain distinguishable from independently simulated outcomes.

## Reproducing figures and tables

Main Figures 1–6 correspond to the six manuscript experiments listed above. Supplementary outputs provide additional efficiency, sensitivity, empirical-network and configuration details. Reporting scripts, input manifests and expected output filenames will be documented during release preparation.

## Computational requirements

Full production runs are more demanding than reduced-profile checks, especially the independent-network and stochastic empirical experiments. 

## Citation

If using this work, please cite the associated manuscript and the exact software release once available. Until publication and archival metadata are assigned, the provisional reference is:

> Sowole, O. S., Bragazzi, N. L., and Lyakurwa, G. A. Forman–Ricci Curvature in Network Epidemic Control: Mathematical Equivalence, Effectiveness and Robustness. Manuscript in preparation.


## Authors and affiliations

- **Oladimeji Samuel Sowole** — The Nelson Mandela African Institution of Science and Technology (NM-AIST), Arusha, Tanzania; African Institute for Mathematical Sciences, Research and Innovation Centre (AIMS RIC), Kigali, Rwanda.
- **Nicola Luigi Bragazzi** — AIMS RIC, Kigali, Rwanda.
- **Geminpeter A. Lyakurwa** — NM-AIST, Arusha, Tanzania.

## Acknowledgements

We acknowledge the SocioPatterns collaboration for making the high-school contact data available. 

## Licence

The source code developed for this study is released under the
[MIT Licence](https://github.com/sowole-aims/FRC-Epidemic-Interventions/blob/main/LICENSE),
which permits use, modification, distribution and reproduction,
subject to the conditions specified in the licence.

Third-party datasets, software libraries and dependencies remain
subject to their respective licences and terms of use.

