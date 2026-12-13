from __future__ import annotations

from pathlib import Path

import numpy as np
import random
import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
from scipy.optimize import isotonic_regression

from graph_state import GROVER_4_ELEMENT_ANGLES
from squidasm.run.stack.config import (
    GenericQDeviceConfig,
    LinkConfig,
    StackConfig,
    StackNetworkConfig,
)

PI = np.pi
MIN_SUCCESS_RATE = 0.75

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


def estimate_threshold(x, results, num_times: int, target: float = MIN_SUCCESS_RATE, log_x: bool = False,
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


def plot_sweep(results: list, x: np.ndarray, xlabel: str, title: str, num_times: int, log_x: bool = False,
               show: bool = False) -> None:
    """Plot a sweep with binomial standard errors and the estimated 75% threshold."""
    results = np.asarray(results, dtype=float)
    threshold, interval, fitted = estimate_threshold(x, results, num_times, log_x=log_x)

    fig, ax = plt.subplots()
    errors = np.sqrt(results * (1 - results) / num_times)
    ax.errorbar(x, results, yerr=errors, fmt='o', markersize=4, label=f'Measurement results ({num_times} runs)')
    ax.plot(x, fitted, color='red', label='Monotone fit')
    ax.axhline(y=MIN_SUCCESS_RATE, color='gray', linestyle='--', label=f'y = {MIN_SUCCESS_RATE}')

    if threshold is None:
        print(f"{title}: success rate does not cross {MIN_SUCCESS_RATE} in the swept range")
    else:
        low, high = interval
        print(f"{title}: x = {threshold:.4g} at y = {MIN_SUCCESS_RATE} (95% interval {low:.4g} to {high:.4g})")
        ax.axvspan(low, high, color='purple', alpha=0.15, label='95% interval')
        ax.axvline(x=threshold, color='purple', linestyle='--', label=f'x ≈ {threshold:.4g}')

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
