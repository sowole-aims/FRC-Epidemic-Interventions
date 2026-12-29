# Scientific and computational methodology

**Associated manuscript:** Forman–Ricci Curvature in Network Epidemic Control: Mathematical Equivalence, Effectiveness and Robustness  
**Authors:** Oladimeji Samuel Sowole, Nicola Luigi Bragazzi and Geminpeter A. Lyakurwa

[Repository](https://github.com/sowole-aims/FRC-Epidemic-Interventions) · [Experiment mapping](experiment_mapping.md) · [Reproduction guide](reproduction_guide.md) · [Validation](computational_validation.md)

> Status: manuscript-level methodology; final source reconciliation pending. Original experiment IDs are retained in code. Manuscript IDs are explicitly distinguished below.

## 1. Research design

The study compares static curvature-informed vaccination and edge removal with conventional structural and random targeting. It distinguishes ranking equivalence, intervention-operator equivalence, aggregate transmission disruption and epidemic effectiveness. Curvature modulation is a modelling assumption, not a calibrated causal mechanism. All infection outcomes are simulated.

## 2. Contact networks

Synthetic networks are simple, undirected and unweighted, with 1,000 nodes each.

| Family | Generator settings | Reference edges |
|---|---|---:|
| Erdős–Rényi (ER) | p = 0.003 | 1,469 |
| Watts–Strogatz (WS) | k = 10, p = 0.1 | 5,000 |
| Barabási–Albert (BA) | m = 3 | 2,991 |
| Power-law cluster (PLC) | m = 3, p = 0.05 | 2,991 |

One reference graph per family supports fixed-network experiments; 20 additional realisations per family support independent-network robustness. Density is not matched across families. Generator seeds, node ordering and connectivity policies must follow the original configurations.

The empirical network aggregates SocioPatterns high-school proximity observations: 327 individuals, 5,818 undirected edges, 188,508 contact intervals at 20-second resolution, and 3,770,160 seconds of cumulative contact duration. If $n_{ij}$ is the interval count, $D_{ij}=20n_{ij}$ and $w_{ij}=D_{ij}/\max_{e\in E}D_e$. Synthetic edge weights equal one. The empirical graph is static, not a temporal contact process.

Data reference: Mastrandrea, Fournet and Barrat (2015), *Contact patterns in a high school*, [PLOS ONE, e0136497](https://doi.org/10.1371/journal.pone.0136497).

## 3. Structural geometry and transmission

For positive edge weights and unit node weights, define

$$
h_i=\sum_{j\in N(i)}w_{ij}^{-1/2},\qquad F(e_{ij})=4-\sqrt{w_{ij}}(h_i+h_j).
$$

For unit edge weights this reduces to $F(e_{ij})=4-d_i-d_j$. Node curvature burden is

$$K_i=\sum_{j\in N(i)}\max(0,-F(e_{ij})).$$

Standardise curvature across the intact edge set using its population mean and standard deviation; set all standardised scores $z_e$ to zero when curvature is constant. For a nonempty graph with positive edge weights,

$$Z_\alpha=\frac{\sum_e w_e\exp(\alpha z_e)}{\sum_e w_e},\qquad \beta_e=\frac{\beta_0w_e\exp(\alpha z_e)}{Z_\alpha}.$$

The symmetric transmission matrix $B$ has entries $\beta_e$ on edges and zero elsewhere. Normalisation preserves $\sum_e\beta_e=\beta_0\sum_e w_e$, not the spectral radius or epidemic size. At $\alpha=0$, transmission is uniform on unweighted edges and proportional to weight on weighted edges.

## 4. Epidemic dynamics

### Deterministic synthetic model

$$\dot S_i=-S_i\sum_j B_{ij}I_j,\quad \dot I_i=S_i\sum_j B_{ij}I_j-\gamma I_i,\quad \dot R_i=\gamma I_i.$$

Initial states lie on the compartment simplex. The reference configuration is $(\beta_0,\gamma,\alpha)=(0.30,0.10,1)$. The documented edge-removal and independent-network protocols use adaptive RK45, relative tolerance $10^{-8}$, absolute tolerance $10^{-11}$ and initial horizon 300. The reference edge-removal reporting interval is 0.2, not the adaptive integration step. Terminal checks use a 50-unit window and infectious-fraction and incidence tolerances of $10^{-6}$; use the experiment-specific definitions and extension policy in production code. Original E4 and E6 permit up to two extensions; E6 uses horizons 300, 600 and 900.

### Stochastic empirical model

For susceptible node $i$, $\lambda_i=\sum_j B_{ij}\mathbf{1}_{\{X_j=I\}}$. Infection and recovery probabilities are $1-e^{-\lambda_i\Delta t}$ and $1-e^{-\gamma\Delta t}$, respectively. Synchronous updates use beginning-of-step states; newly infected individuals cannot recover in the same step. This is a discrete-time hazard model, not exact continuous-time simulation.

The empirical configuration is $(1.20,0.08,1)$, with $\Delta t=1$ and extinction stopping subject to 2,000 steps. Transmission and recovery streams are separate.

## 5. Interventions and matching

| Mechanism | Targeting scores and direction |
|---|---|
| Vaccination | Descending FRC burden, degree, incident edge betweenness, random ordering; weighted strength additionally for empirical data |
| Edge removal | Ascending FRC, descending edge betweenness, random ordering; descending EDS as unweighted equivalence control; descending contact weight additionally for empirical data |

Incident edge betweenness sums edge betweenness over incident edges; it is not node betweenness. Preserve the original shortest-path conventions, tie-breaking and random-ordering protocol.

Each matched exposure set contains six distinct nodes. Perfect prophylactic vaccination sets vaccinated nodes to $(S,I,R)=(0,0,1)$, removes them from the exposure set without replacement, and uses the effective operator $QBQ$, where $Q$ is the diagonal unvaccinated-node indicator. Remaining exposures start infectious and other unvaccinated nodes susceptible. Edge removal uses $B\odot L$, where $L$ zeros both directions of selected edges. No post-intervention curvature recomputation or transmission renormalisation is performed.

Principal nominal vaccination coverage: 1, 2, 3, 4, 5, 7.5, 10, 15, 20%. Principal edge coverage: 1, 2.5, 5, 10, 15, 20%. Robustness coverage: 5, 10, 20%. Use realised integer budgets and realised fractions; preserve registered rounding and nested ranking prefixes. Zero coverage is the matched baseline. Master seed 42 and registered separate random streams support matching; preserve actual stream keys rather than relying on a global seed alone.

## 6. Outcomes and efficiency

$$C(t)=I_\Sigma(t)+R_\Sigma(t)-R_\Sigma(0)=N-S_\Sigma(t)-R_\Sigma(0).$$

This includes initial infections but excludes prophylactic immunity. For matched baseline and intervention terminal counts, $A_{q,r}(b)=C_{0,r}-C_{q,r}(b)$. Retain negative values. Relative effectiveness is $100A/C_0$ when $C_0>0$. Efficiency is $A/b$ for $b>0$. Marginal benefit is $(A(b_k)-A(b_{k-1}))/(b_k-b_{k-1})$, anchored at $A(0)=0$.

Coverage-integrated effectiveness is the trapezoidal integral of cases averted over realised coverage, divided by maximum coverage. It is average cases averted, not cases per resource. Strategy selection, regret and Pareto competitiveness use the experiment-specific registered objectives and tie tolerances.

For removed edges $T$, define $Q_w=\sum_{e\in T}w_e/\sum_e w_e$ and $Q_\beta=\sum_{e\in T}\beta_e/\sum_e\beta_e$. Alternative efficiencies are $A/(100Q_w)$ and $A/(100Q_\beta)$, in cases per percentage point removed. Use only nonzero denominators. Preserve mean-of-ratios versus ratio-of-means distinctions. These are not economic costs.

## 7. Equivalence and robustness

Unweighted FRC satisfies $-F(e)=d_i+d_j-4$. Thus ascending FRC and descending EDS give identical weak orderings and, with consistent ties, identical target sets. For a common baseline matrix, identical masks, initial states and recovery rate imply identical deterministic trajectories by uniqueness. Reuse requires verified matching conditions and numerical provenance. Equal aggregate disruption does not imply equal masks or epidemic outcomes; greater disruption need not imply greater prevention.

Original E5 / manuscript E4 varies one factor at a time: beta0 in {0.10, 0.20, 0.30, 0.40, 0.50, 0.60}; gamma in {0.05, 0.10, 0.15, 0.20}; alpha in {0, 0.25, 0.50, 0.75, 1, 1.50, 2}. Removing duplicate reference settings gives 15 configurations. For fixed alpha, structural modifiers and initial/intervention states, equal beta0/gamma implies equal dimensionless deterministic trajectories in time $\tau=\gamma t$, not necessarily equal physical-time trajectories. This does not establish parameter interactions.

Original E6 / manuscript E5 uses 80 independent graphs and 20 matched exposures per graph. Average paired effects within graph before family-level inference. Estimate within-network variance by averaging sample variances and between-network variance by subtracting within-network variance divided by 20 from the variance of graph means, truncating at zero. ICC is between variance divided by total variance when defined. Leave-one-network-out analysis and within-family Spearman correlations are descriptive sensitivity analyses.

Original E7 / manuscript E6 additionally examines weighted target overlap (Jaccard), class-level mixing and alternative resource denominators. These associations do not identify causal pathways.

## 8. Statistical methodology

The paired contrast is $D=A_{FRC}-A_q=C_q-C_{FRC}$; positive favours FRC. Equal-budget efficiency contrasts divide by budget. Principal tests are two-sided paired t-tests, with supporting Wilcoxon signed-rank tests where specified. Fixed-network inference is conditional on the graph; independent-network inference uses graph means (20 per family), not 400 pooled replicates. Empirical inference uses matched stochastic replicates, not independent schools.

Use matched percentile bootstrap intervals (pointwise, not simultaneous), preserving whole budget profiles and graph clusters where applicable. Documented resample counts are 10,000 for specified synthetic analyses and 5,000 for empirical analyses. Holm adjustment uses registered hypothesis families at nominal 0.05.

Formal practical tests use margin $\delta=0.10$ cases averted per resource, with alternatives 0.01, 0.05 and 0.20. Directional superiority tests assess mean contrast above $\delta$ or below $-\delta$. TOST equivalence requires both one-sided tests to reject, using the maximum component p-value before adjustment. Non-significance is not equivalence. Classify using adjusted tests, not pointwise bootstrap intervals. Earlier exploratory classifications are not formal TOST; empirical E7 does not establish formal practical equivalence. Margins are analytical benchmarks, not validated clinical or economic thresholds.

See [validation](computational_validation.md) for multiplicity registries and release checks.

## 9. Scope and limitations

Results concern the specified model, graphs, budgets and epidemiological settings. FRC is structurally redundant with EDS for standard unweighted edge targeting; weighted curvature and node burden may yield different rankings without establishing independent causal geometric effects. Family differences also reflect generator settings and density. The empirical analysis is a single aggregated contact network, not observed infection data. Full production lineage and independent end-to-end reproduction remain to be reconciled.

