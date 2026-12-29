"""RP V configuration migrated from original cells 9, 12–21 and 28.
Legacy solver settings are recorded, not certified for extended simulations.
"""
import os
import math
from pathlib import Path
import numpy as np
import pandas as pd
SEED = 42
PUBLISHED_N_REPS = 10
AVAILABLE_CPUS = os.cpu_count() or 1
RUN_PROFILES = {'quick': {'fixed_network_reps': 3, 'independent_networks': 2, 'reps_per_network': 3, 'empirical_reps': 5, 'n_jobs': 1}, 'development': {'fixed_network_reps': 20, 'independent_networks': 5, 'reps_per_network': 10, 'empirical_reps': 30, 'n_jobs': min(4, max(1, AVAILABLE_CPUS - 1))}, 'full': {'fixed_network_reps': 100, 'independent_networks': 20, 'reps_per_network': 20, 'empirical_reps': 200, 'n_jobs': max(1, AVAILABLE_CPUS - 1)}}
RUN_MODE = "quick"
RUN_CONFIG = RUN_PROFILES[RUN_MODE].copy()

PUBLISHED_CONFIG = {'n_nodes': 1000, 'network_families': ['ER', 'WS', 'BA', 'PLC'], 'network_parameters': {'ER': {'p': 0.003}, 'WS': {'k': 10, 'p': 0.1}, 'BA': {'m': 3}, 'PLC': {'m': 3, 'p': 0.05}}, 'beta0': 0.3, 'gamma': 0.1, 'alpha': 1.0, 'transmission_mechanism': 'FRC', 'curvature_mapping': 'exponential', 'curvature_standardisation': True, 't_max': 100.0, 'n_time_points': 500, 'solver': 'explicit_euler', 'n_initial_infected': 6, 'n_reps': PUBLISHED_N_REPS, 'seed': SEED, 'vaccination_budgets': [0, 10, 20, 30, 40, 50, 75, 100, 150, 200], 'vaccination_strategies': ['FRC', 'EdgeBetweenness'], 'vaccine_efficacy': 1.0, 'seed_selection': 'negative_frc_maxmin', 'transmission_calibration': 'original_notebook', 'outcome_metric': 'terminal_recovered_fraction', 'clip_negative_cases_averted': True, 'uncertainty_measure': 'standard_deviation'}

PUBLISHED_CONFIG['dt'] = PUBLISHED_CONFIG['t_max'] / (PUBLISHED_CONFIG['n_time_points'] - 1)

NETWORK_FAMILIES = ['ER', 'WS', 'BA', 'PLC']

NETWORK_FULL_NAMES = {'ER': 'Erdos-Renyi', 'WS': 'Watts-Strogatz', 'BA': 'Barabasi-Albert', 'PLC': 'Power-Law Cluster'}

NETWORK_IDS = {'ER': 0, 'WS': 1, 'BA': 2, 'PLC': 3, 'HighSchool': 4}

N_NODES = 1000

NETWORK_CONFIG = {'ER': {'n': N_NODES, 'p': 0.003}, 'WS': {'n': N_NODES, 'k': 10, 'p': 0.1}, 'BA': {'n': N_NODES, 'm': 3}, 'PLC': {'n': N_NODES, 'm': 3, 'p': 0.05}}

NETWORK_REALISATION_CONFIG = {'fixed_network_realisations': 1, 'independent_network_realisations': RUN_CONFIG['independent_networks'], 'preserve_all_nodes': True, 'force_connected': False, 'allow_self_loops': False, 'directed': False, 'weighted': False}

EPIDEMIC_CONFIG = {'beta0': 0.3, 'gamma': 0.1, 'alpha': 1.0, 'n_initial_infected': 6, 'reference_mechanism': 'FRC', 'curvature_mapping': 'exponential', 'standardise_features': True, 'transmission_normalisation': 'mean_edge_modifier', 'solver': 'deterministic', 't_max': 300.0, 'dt': 0.1, 'extend_if_active': True, 'extension_interval': 300.0, 'maximum_horizon': 1800.0, 'max_extensions': 5, 'method': 'RK45', 'epsilon': 1e-12, 'mass_conservation_tolerance': 1e-08, 'nonnegativity_tolerance': 1e-9, 'infection_extinction_threshold': 1e-06, 'exclude_initial_immunity': True, 'include_active_infections': True, 'clip_negative_cases_averted': False, 'store_node_trajectories': False, 'store_population_trajectories': True}

EPIDEMIC_CONFIG['n_time_points'] = int(round(EPIDEMIC_CONFIG['t_max'] / EPIDEMIC_CONFIG['dt'])) + 1

VACCINATION_STRATEGIES = ['FRC', 'EdgeBetweenness', 'Degree', 'Random']

EDGE_REMOVAL_STRATEGIES = ['FRC', 'EdgeBetweenness', 'EndpointDegree', 'Random']

EMPIRICAL_VACCINATION_STRATEGIES = ['FRC', 'EdgeBetweenness', 'Degree', 'Strength', 'Random']

EMPIRICAL_EDGE_REMOVAL_STRATEGIES = ['FRC', 'EdgeBetweenness', 'ContactWeight', 'Random']

STRATEGY_IDS = {'Baseline': 0, 'FRC': 1, 'EdgeBetweenness': 2, 'Degree': 3, 'Random': 4, 'Strength': 5, 'EndpointDegree': 6, 'ContactWeight': 7}

INTERVENTION_CONFIG = {'vaccination_timing': 'pre_outbreak', 'vaccine_efficacy': 1.0, 'ranking_policy': 'static', 'tie_breaking': 'canonical_order', 'edge_removal_policy': 'static', 'recompute_curvature_after_removal': False, 'renormalise_after_edge_removal': False, 'preserve_remaining_transmission_rates': True, 'nested_intervention_budgets': True, 'include_no_intervention_baseline': True, 'seed_policy': 'common_exposure_allow_blocking'}

PUBLISHED_VACCINATION_BUDGETS = list(PUBLISHED_CONFIG['vaccination_budgets'])

VACCINATION_COVERAGE = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1, 0.15, 0.2]

EDGE_REMOVAL_COVERAGE = [0.0, 0.01, 0.025, 0.05, 0.1, 0.15, 0.2]

PRINCIPAL_VACCINATION_COVERAGE = [0.05, 0.1, 0.2]

PRINCIPAL_EDGE_REMOVAL_COVERAGE = [0.05, 0.1, 0.2]

def coverage_to_budget(coverage: float, population_size: int) -> int:
    """
    Convert an intervention coverage fraction into an
    integer number of nodes or edges.

    Uses floor rounding, consistent with extended interventions.
    """
    if not np.isfinite(coverage):
        raise ValueError('Coverage must be finite.')
    if not 0.0 <= coverage <= 1.0:
        raise ValueError('Coverage must lie between 0 and 1.')
    if not isinstance(population_size, (int, np.integer)) or population_size < 0:
        raise ValueError('Population size must be a non-negative integer.')
    from decimal import Decimal
    budget = int(Decimal(str(coverage)) * int(population_size))
    return min(population_size, budget)

VACCINATION_BUDGETS = [coverage_to_budget(coverage, N_NODES) for coverage in VACCINATION_COVERAGE]

BETA0_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]

GAMMA_GRID = [0.05, 0.1, 0.15, 0.2]

ALPHA_GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]

BASE_PARAMETERS = {'beta0': EPIDEMIC_CONFIG['beta0'], 'gamma': EPIDEMIC_CONFIG['gamma'], 'alpha': EPIDEMIC_CONFIG['alpha']}

SENSITIVITY_CONFIG = {'design': 'one_parameter_at_a_time', 'beta0_grid': BETA0_GRID, 'gamma_grid': GAMMA_GRID, 'alpha_grid': ALPHA_GRID, 'vaccination_coverage': PRINCIPAL_VACCINATION_COVERAGE, 'edge_removal_coverage': PRINCIPAL_EDGE_REMOVAL_COVERAGE, 'n_reps': RUN_CONFIG['fixed_network_reps'], 'calibrate_beta0_at_each_grid_point': False, 'preserve_reference_network': True, 'use_matched_infection_seeds': True}

def build_oat_parameter_grid(base_parameters: dict, parameter_grids: dict) -> pd.DataFrame:
    """
    Construct a one-parameter-at-a-time sensitivity grid.

    The principal configuration is included only once.
    """
    records = [{'Parameter': 'Baseline', 'Value': np.nan, **base_parameters}]
    for parameter, values in parameter_grids.items():
        if parameter not in base_parameters:
            raise ValueError(f'Unknown parameter: {parameter}')
        for value in values:
            if np.isclose(value, base_parameters[parameter]):
                continue
            parameters = base_parameters.copy()
            parameters[parameter] = float(value)
            records.append({'Parameter': parameter, 'Value': float(value), **parameters})
    return pd.DataFrame(records)

sensitivity_parameter_df = build_oat_parameter_grid(BASE_PARAMETERS, {'beta0': BETA0_GRID, 'gamma': GAMMA_GRID, 'alpha': ALPHA_GRID})

REFERENCE_MECHANISMS = ['Uniform', 'FRC', 'Degree', 'EdgeBetweenness', 'Eigenvector']

REFERENCE_MECHANISM_IDS = {'Uniform': 0, 'FRC': 1, 'Degree': 2, 'EdgeBetweenness': 3, 'Eigenvector': 4, 'ContactWeighted': 5, 'WeightedFRC': 6}

REFERENCE_FEATURE_CONFIG = {'Uniform': {'feature': 'constant', 'standardise': False}, 'FRC': {'feature': 'forman_ricci_curvature', 'standardise': True}, 'Degree': {'feature': 'log_endpoint_degree_product', 'standardise': True}, 'EdgeBetweenness': {'feature': 'edge_betweenness', 'standardise': True}, 'Eigenvector': {'feature': 'endpoint_eigenvector_sum', 'standardise': True}}

GENERALISABILITY_CONFIG = {'reference_mechanisms': REFERENCE_MECHANISMS, 'empirical_reference_mechanisms': ['ContactWeighted', 'WeightedFRC'], 'transmission_normalisation': 'mean_edge_modifier', 'empirical_normalisation': 'contact_weighted_mean', 'vaccination_strategies': VACCINATION_STRATEGIES, 'edge_removal_strategies': EDGE_REMOVAL_STRATEGIES, 'vaccination_coverage': PRINCIPAL_VACCINATION_COVERAGE, 'edge_removal_coverage': PRINCIPAL_EDGE_REMOVAL_COVERAGE, 'beta0': BASE_PARAMETERS['beta0'], 'gamma': BASE_PARAMETERS['gamma'], 'alpha': BASE_PARAMETERS['alpha'], 'n_reps': RUN_CONFIG['fixed_network_reps'], 'use_matched_infection_seeds': True, 'include_no_intervention_baseline': True}

EMPIRICAL_CONFIG = {'dataset': 'SocioPatterns High School 2013', 'contact_path': None, 'metadata_path': None, 'expected_nodes': 327, 'expected_edges': 5818, 'expected_contact_events': 188508, 'observation_days': 5, 'contact_resolution_seconds': 20, 'directed': False, 'weighted': True, 'aggregation': 'static', 'weight_attribute': 'w_dur_norm', 'weight_normalisation': 'maximum_contact_duration', 'beta0': 1.2, 'gamma': 0.08, 'alpha': 1.0, 'dt': 1.0, 'max_steps': 2000, 'n_initial_infected': 6, 'solver': 'stochastic_network_sir', 'curvature_mapping': 'exponential', 'transmission_normalisation': 'contact_weighted_mean', 'n_reps': RUN_CONFIG['empirical_reps'], 'epsilon': 1e-06, 'vaccination_strategies': EMPIRICAL_VACCINATION_STRATEGIES, 'edge_removal_strategies': EMPIRICAL_EDGE_REMOVAL_STRATEGIES, 'vaccination_coverage': VACCINATION_COVERAGE, 'edge_removal_coverage': EDGE_REMOVAL_COVERAGE, 'evaluate_removed_contact_weight': True, 'exclude_initial_immunity': True, 'clip_negative_cases_averted': False, 'use_matched_infection_seeds': True, 'use_common_random_numbers': True}

UNCERTAINTY_CONFIG = {'published_reps': PUBLISHED_N_REPS, 'fixed_network_reps': RUN_CONFIG['fixed_network_reps'], 'independent_networks': RUN_CONFIG['independent_networks'], 'reps_per_network': RUN_CONFIG['reps_per_network'], 'empirical_reps': RUN_CONFIG['empirical_reps'], 'principal_seed_policy': 'uniform_random', 'secondary_seed_policy': 'negative_frc_maxmin', 'sample_without_replacement': True, 'use_matched_seed_sets': True, 'random_intervention_policy': 'independent_ordering_per_replicate', 'nested_random_budgets': True, 'confidence_level': 0.95, 'significance_level': 0.05, 'multiple_testing_correction': 'holm', 'paired_t_test': True, 'wilcoxon_signed_rank': True, 'bootstrap_reps': 100 if RUN_MODE == 'quick' else 1000 if RUN_MODE == 'development' else 5000, 'aggregate_within_network': True, 'independent_analysis_unit': 'network_realisation', 'report_effect_sizes': True, 'report_confidence_intervals': True, 'report_standard_deviations': True}

EXPERIMENT_CONFIGS = {'E1': {'name': 'Reproduction and Methodological Correction', 'network_families': NETWORK_FAMILIES, 'n_reps': PUBLISHED_N_REPS, 'vaccination_budgets': PUBLISHED_VACCINATION_BUDGETS, 'strategies': ['FRC', 'EdgeBetweenness'], 'outcome_versions': ['Published', 'Corrected'], 'preserve_original_solver': True, 'preserve_original_seed_selection': True, 'evaluate_unique_seed_sets': True}, 'E2': {'name': 'Comparative Targeted Vaccination', 'network_families': NETWORK_FAMILIES, 'strategies': VACCINATION_STRATEGIES, 'coverage': VACCINATION_COVERAGE, 'n_reps': RUN_CONFIG['fixed_network_reps'], 'evaluate_ranking_correlation': True, 'evaluate_target_overlap': True}, 'E3': {'name': 'Vaccination Budget Sensitivity', 'source_experiment': 'E2', 'reuse_existing_simulations': True, 'coverage': VACCINATION_COVERAGE, 'evaluate_cases_averted': True, 'evaluate_relative_reduction': True, 'evaluate_intervention_efficiency': True, 'evaluate_marginal_benefit': True}, 'E4': {'name': 'Targeted Edge Removal', 'network_families': NETWORK_FAMILIES, 'strategies': EDGE_REMOVAL_STRATEGIES, 'coverage': EDGE_REMOVAL_COVERAGE, 'n_reps': RUN_CONFIG['fixed_network_reps'], 'preserve_remaining_transmission_rates': True, 'evaluate_frc_degree_equivalence': True, 'evaluate_network_fragmentation': True}, 'E5': {'name': 'Epidemiological Parameter Sensitivity', 'network_families': NETWORK_FAMILIES, 'vaccination_strategies': VACCINATION_STRATEGIES, 'edge_removal_strategies': EDGE_REMOVAL_STRATEGIES, 'vaccination_coverage': PRINCIPAL_VACCINATION_COVERAGE, 'edge_removal_coverage': PRINCIPAL_EDGE_REMOVAL_COVERAGE, 'parameter_configurations': len(sensitivity_parameter_df), 'n_reps': RUN_CONFIG['fixed_network_reps']}, 'E6': {'name': 'Uncertainty and Structural Robustness', 'network_families': NETWORK_FAMILIES, 'n_networks': RUN_CONFIG['independent_networks'], 'reps_per_network': RUN_CONFIG['reps_per_network'], 'vaccination_strategies': VACCINATION_STRATEGIES, 'edge_removal_strategies': EDGE_REMOVAL_STRATEGIES, 'vaccination_coverage': PRINCIPAL_VACCINATION_COVERAGE, 'edge_removal_coverage': PRINCIPAL_EDGE_REMOVAL_COVERAGE, 'network_level_inference': True}, 'E7': {'name': 'Empirical Contact Network Interventions', 'network': 'HighSchool', 'vaccination_strategies': EMPIRICAL_VACCINATION_STRATEGIES, 'edge_removal_strategies': EMPIRICAL_EDGE_REMOVAL_STRATEGIES, 'vaccination_coverage': VACCINATION_COVERAGE, 'edge_removal_coverage': EDGE_REMOVAL_COVERAGE, 'n_reps': RUN_CONFIG['empirical_reps'], 'evaluate_removed_contact_weight': True}, 'E8': {'name': 'Intervention Generalisability', 'network_families': NETWORK_FAMILIES, 'reference_mechanisms': REFERENCE_MECHANISMS, 'vaccination_strategies': VACCINATION_STRATEGIES, 'edge_removal_strategies': EDGE_REMOVAL_STRATEGIES, 'vaccination_coverage': PRINCIPAL_VACCINATION_COVERAGE, 'edge_removal_coverage': PRINCIPAL_EDGE_REMOVAL_COVERAGE, 'n_reps': RUN_CONFIG['fixed_network_reps'], 'normalise_transmission': True}}

RNG_STREAM_IDS = {'network_generation': 101, 'outbreak_seeding': 102, 'random_vaccination': 103, 'random_edge_removal': 104, 'stochastic_epidemic': 105, 'bootstrap': 106, 'visualisation': 107, 'curvature_shuffle': 108}

def derive_seed(family: str, realisation_id: int=0, replicate_id: int=0, stream: str='network_generation') -> int:
    """
    Derive a reproducible 32-bit seed from the master
    seed and stable experimental identifiers.
    """
    if family not in NETWORK_IDS:
        raise ValueError(f'Unknown network family: {family}')
    if stream not in RNG_STREAM_IDS:
        raise ValueError(f'Unknown random stream: {stream}')
    if realisation_id < 0 or replicate_id < 0:
        raise ValueError('Identifiers must be non-negative.')
    seed_sequence = np.random.SeedSequence([int(SEED), int(NETWORK_IDS[family]), int(realisation_id), int(replicate_id), int(RNG_STREAM_IDS[stream])])
    return int(seed_sequence.generate_state(1, dtype=np.uint32)[0])

def make_rng(family: str, realisation_id: int=0, replicate_id: int=0, stream: str='outbreak_seeding'):
    """
    Construct an independent NumPy random generator.
    """
    return np.random.default_rng(derive_seed(family=family, realisation_id=realisation_id, replicate_id=replicate_id, stream=stream))

from copy import deepcopy

def get_run_profile(mode="quick", *, n_jobs=1):
    """Return independent profile; serial default protects limited RAM."""
    if mode not in RUN_PROFILES:
        raise ValueError(f"Unknown mode: {mode}")
    if not isinstance(n_jobs, int) or n_jobs < 1:
        raise ValueError("n_jobs must be positive")
    profile = deepcopy(RUN_PROFILES[mode])
    profile["n_jobs"] = n_jobs
    return profile
