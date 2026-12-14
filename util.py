from __future__ import annotations

from pathlib import Path

import numpy as np
import random
import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.patches
import matplotlib.pyplot as plt
from scipy.optimize import isotonic_regression, minimize
from scipy.stats import chi2

from graph_state import GROVER_4_ELEMENT_ANGLES
from squidasm.run.stack.config import (
    GenericQDeviceConfig,
    LinkConfig,
    StackConfig,
    StackNetworkConfig,
)

PI = np.pi
# Success rates at which hardware thresholds are reported. 50% is the best a classical strategy can do with one
# oracle query on four elements (1/4 + 3/4 * 1/3); 90% is a stricter target, close to the ideal 100%.
TARGET_SUCCESS_RATES = (0.5, 0.9)

# Absolute, so that runs work from any directory (e.g. an IDE starting in the repository root)
CONFIG_DIR = Path(__file__).resolve().parent / "config"
RESULTS_DIR = Path(__file__).resolve().parent / "measurement_results"


def result_path(filename: str) -> Path:
    """Path of a file in ``measurement_results``, creating the folder if it does not exist."""
    RESULTS_DIR.mkdir(exist_ok=True)
    return RESULTS_DIR / filename


def generate_random_angles(num_qubits, is_blind=False) -> list[float]:
    """
    Populates the given list with random angles that are multiples of pi/4
    within the range [0, 7*pi/4].
    """
    theta = []
    if is_blind:
        possible_angles = [i * (PI / 4) for i in range(8)]
        for i in range(num_qubits):
            theta.append(random.choice(possible_angles))
    else:
        for i in range(num_qubits):
            theta.append(0.0)

    return theta


def generate_random_key(num_qubits, is_blind=False) -> list[int]:
    """
    Populates the given list with random key where r[i]: {0, 1}.
    """
    r = []

    if is_blind:
        possible_bits = [0, 1]
        for i in range(num_qubits):
            r.append(random.choice(possible_bits))
    else:
        for i in range(num_qubits):
            r.append(0)

    return r


def get_phi_values(tagged_state: str) -> list[float]:
    """
    Returns the phi values based on the given tagged_state.

    Parameters:
        tagged_state (str): A binary string representing the tagged state ("00", "01", "10", "11").

    Returns:
        list[float]: A list of phi values corresponding to the given tagged_state.
    """

    if tagged_state == "no_calc":
        return [0.0] * 10
    return list(GROVER_4_ELEMENT_ANGLES[tagged_state])



def get_average(num_times, fs):
    sum = np.sum(fs)
    avg = sum/num_times
    return avg


def create_network(
    node_names: list[str] = None, link_noise: float = 0, qdevice_noise: float = 0
) -> StackNetworkConfig:

    node_names = ["client", "server"] if node_names is None else node_names
    assert len(node_names) == 2

    qdevice_cfg = GenericQDeviceConfig.perfect_config()
    qdevice_cfg.num_qubits = 8
    stacks = [
        StackConfig(name=name, qdevice_typ="generic", qdevice_cfg=qdevice_cfg)
        for name in node_names
    ]

    link = LinkConfig.perfect_config(
        stack1=node_names[0], stack2=node_names[1]
    )
    return StackNetworkConfig(stacks=stacks, links=[link])


def print_results_default(success_rate, num_times, tagged_state):
    print("Number of runs:", num_times)
    print(f"Number of |{tagged_state}> outcomes:", int(success_rate*num_times))
    print("Success rate:", success_rate)


def _isotonic_crossing(x: np.ndarray, rates: np.ndarray, increasing: bool, target: float):
    """Monotone (isotonic) fit of ``rates`` and the x where it crosses ``target`` (None if it does not)."""
    fitted = isotonic_regression(rates, increasing=increasing).x
    levels = np.unique(fitted)
    if not levels[0] < target < levels[-1]:
        return fitted, None
    # Interpolate between the centres of the fitted plateaus
    centres = [x[fitted == level].mean() for level in levels]
    return fitted, float(np.interp(target, levels, centres))


def estimate_threshold(x, results, num_times: int, target: float, log_x: bool = False,
                       num_bootstrap: int = 1000, seed: int = 0, increasing: bool | None = None):
    """Estimate the parameter value at which the success rate crosses ``target``.

    Assumes only that the success rate is monotone in the parameter, not a particular curve: it
    saturates at 25% (random guessing), so a straight line fitted to the whole sweep is biased.

    Returns ``(threshold, (low, high), fitted)``, where ``(low, high)`` is a 95% bootstrap interval
    for ``num_times`` runs per point. Threshold and interval are None if ``target`` is never crossed.
    ``log_x`` interpolates in log10(x), for logarithmically spaced sweeps.
    ``increasing``: whether the success rate rises with ``x``; inferred from the data if None.
    """
    results = np.asarray(results, dtype=float)
    positions = np.asarray(x, dtype=float)
    if log_x:
        positions = np.log10(positions)
    if increasing is None:
        increasing = bool(np.polyfit(positions, results, 1)[0] > 0)

    fitted, threshold = _isotonic_crossing(positions, results, increasing, target)
    if threshold is None:
        return None, None, fitted

    rng = np.random.default_rng(seed)
    samples = rng.binomial(num_times, np.clip(fitted, 0, 1), size=(num_bootstrap, len(fitted))) / num_times
    crossings = [_isotonic_crossing(positions, sample, increasing, target)[1] for sample in samples]
    low, high = np.percentile([c for c in crossings if c is not None], [2.5, 97.5])
    if log_x:
        threshold, low, high = 10 ** threshold, 10 ** low, 10 ** high
    return threshold, (float(low), float(high)), fitted


def _noise_model(params: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Success rate for noise strengths ``x`` and ``y``: decays from 1 to the 25% of random guessing."""
    a, b, c, shape = np.exp(params)
    return 0.25 + 0.75 * np.exp(-(a * x + b * y + c * x * y) ** shape)


def fit_map_thresholds(x: np.ndarray, y: np.ndarray, rates: np.ndarray, num_times: int, rows: np.ndarray,
                       target: float, num_bootstrap: int = 200, seed: int = 0):
    """Thresholds in ``x`` from one smooth curve fitted to all cells of a map (maximum likelihood).

    Uses the whole map, so it is steadier than ``estimate_threshold``, which sees one row at a time, but it
    assumes a curve: ``rate = 1/4 + 3/4 exp(-L^shape)`` with ``L = a x + b y + c x y`` and a, b, c >= 0.
    ``x``, ``y``: noise strengths of every cell, 0 being ideal (e.g. error probability, 1 / T2).
    ``rows``: noise strengths in y at which the threshold is wanted.

    Returns ``(threshold, low, high, p_value)``. The first three have one entry per row: the threshold (NaN if
    ``target`` is out of reach even for x = 0) and its 95% bootstrap interval. ``p_value`` belongs to a
    chi-squared goodness-of-fit test: below about 0.01 the curve does not describe the map.
    """
    x_scale, y_scale = np.max(x), np.max(y)
    x, y, rows = x / x_scale, y / y_scale, np.asarray(rows) / y_scale
    bounds = [(-15, 12)] * 3 + [(np.log(0.5), np.log(2))]

    def fit(observed, starts):
        def loss(params):
            p = np.clip(_noise_model(params, x, y), 1e-6, 1 - 1e-6)
            return -np.mean(observed * np.log(p) + (1 - observed) * np.log(1 - p))
        fits = [minimize(loss, start, method='L-BFGS-B', bounds=bounds, options={'ftol': 1e-12}) for start in starts]
        return min(fits, key=lambda result: result.fun).x

    def crossing(params):
        a, b, c, shape = np.exp(params)
        strength = (-np.log((target - 0.25) / 0.75)) ** (1 / shape)
        return x_scale * (strength - b * rows) / (a + c * rows)

    best = fit(rates, [(a, b, c, 0) for a in (-1, 2) for b in (-1, 2) for c in (-10, 0, 6)])
    expected = _noise_model(best, x, y)
    rng = np.random.default_rng(seed)
    samples = rng.binomial(num_times, expected, size=(num_bootstrap, len(expected))) / num_times
    crossings = np.clip([crossing(fit(sample, [best])) for sample in samples], 0, None)
    low, high = np.percentile(crossings, [2.5, 97.5], axis=0)

    variance = expected * (1 - expected) / num_times
    usable = variance * num_times ** 2 > 2  # the test needs a few expected failures per cell
    statistic = np.sum((rates - expected)[usable] ** 2 / variance[usable])
    p_value = float(chi2.sf(statistic, usable.sum() - len(best)))

    threshold = crossing(best)
    missing = threshold <= 0
    return tuple(np.where(missing, np.nan, values) for values in (threshold, low, high)) + (p_value,)


# Colour, line style and marker of every target. On the maps the 50% line runs through light cells and the 90% line
# through dark ones.
TARGET_STYLES = dict(zip(TARGET_SUCCESS_RATES, [('black', '-', 'o'), ('tab:orange', '--', 'D')]))


def plot_sweep(results: list, x: np.ndarray, xlabel: str, title: str, num_times: int, log_x: bool = False,
               show: bool = False) -> None:
    """Plot a sweep with binomial standard errors and the estimated threshold of every target success rate."""
    results = np.asarray(results, dtype=float)
    estimates = [estimate_threshold(x, results, num_times, target, log_x=log_x) for target in TARGET_SUCCESS_RATES]
    fitted = estimates[0][2]  # the same for every target

    fig, ax = plt.subplots()
    errors = np.sqrt(results * (1 - results) / num_times)
    ax.errorbar(x, results, yerr=errors, fmt='o', markersize=4, label=f'Measurement results ({num_times} runs)')
    ax.plot(x, fitted, color='red', label='Monotone fit')

    for target, (threshold, interval, _) in zip(TARGET_SUCCESS_RATES, estimates):
        color, linestyle, _ = TARGET_STYLES[target]
        ax.axhline(y=target, color='gray', linestyle=linestyle, linewidth=1)
        if threshold is None:
            print(f"{title}: success rate does not cross {target:.0%} in the swept range")
            continue
        low, high = interval
        print(f"{title}: x = {threshold:.4g} at {target:.0%} success (95% interval {low:.4g} to {high:.4g})")
        ax.axvspan(low, high, color=color, alpha=0.2, linewidth=0)
        ax.axvline(x=threshold, color=color, linestyle=linestyle,
                   label=f'{target:.0%} at x ≈ {threshold:.4g} (95% interval)')

    if log_x:
        ax.set_xscale('log', base=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Success rate')
    ax.grid()
    ax.legend()
    if show:
        plt.show()
    else:
        fig.savefig(result_path(f"{title}_vs_success.png"))
    plt.close(fig)


def _cell_edges(values: np.ndarray, log: bool) -> np.ndarray:
    """Edges of heatmap cells centred on ``values`` (centred in log10 if ``log``)."""
    centres = np.log10(values) if log else np.asarray(values, dtype=float)
    middle = (centres[1:] + centres[:-1]) / 2
    edges = np.concatenate([[2 * centres[0] - middle[0]], middle, [2 * centres[-1] - middle[-1]]])
    return 10 ** edges if log else edges


def plot_threshold_map(success: np.ndarray, x: np.ndarray, y: np.ndarray, thresholds: dict, fitted: dict,
                       xlabel: str, ylabel: str, title: str, num_times: int, log_x: bool = False,
                       log_y: bool = False) -> None:
    """Heatmap of ``success[row of y, column of x]`` with the thresholds in x of every row.

    ``thresholds`` (estimated row by row) and ``fitted`` (from the curve fitted to the whole map) hold, for every
    target success rate, ``(y, threshold, low, high)`` of the rows that cross it. NaN cells were not simulated.
    """
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.set_facecolor('0.85')  # shows through the NaN cells
    mesh = ax.pcolormesh(_cell_edges(x, log_x), _cell_edges(y, log_y), np.ma.masked_invalid(success),
                         cmap='Blues', vmin=0.2, vmax=1.0, edgecolors='white', linewidth=0.5)
    fig.colorbar(mesh, ax=ax, label=f'Success rate ({num_times} runs per cell)')

    for target, (color, linestyle, marker) in TARGET_STYLES.items():
        if thresholds[target]:
            rows, centre, low, high = np.array(thresholds[target]).T
            # the bootstrap interval is not guaranteed to contain the estimate
            errors = np.clip([centre - low, high - centre], 0, None)
            ax.errorbar(centre, rows, xerr=errors, color=color, marker=marker, markersize=6, linestyle='none',
                        markeredgecolor='white', label=f'{target:.0%} threshold, row by row (95% interval)')
        if fitted[target]:
            rows, centre, low, high = np.array(fitted[target]).T
            ax.fill_betweenx(rows, low, high, color=color, alpha=0.25, linewidth=0)
            ax.plot(centre, rows, color=color, linestyle=linestyle, linewidth=2,
                    label=f'{target:.0%} threshold, whole-map fit (95% band)')
    handles, _ = ax.get_legend_handles_labels()
    if np.isnan(success).any():
        handles.append(matplotlib.patches.Patch(color='0.85', label='Not simulated (T2 > T1)'))
    if handles:
        fig.legend(handles=handles, loc='upper center', ncols=2, frameon=False, fontsize='small')

    if log_x:
        ax.set_xscale('log', base=10)
    if log_y:
        ax.set_yscale('log', base=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.savefig(result_path(f"{title}_map.png"), dpi=150)
    plt.close(fig)
