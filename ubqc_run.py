from __future__ import annotations

import matplotlib
matplotlib.use('Qt5Agg')
import csv
import math
import os
from typing import Callable, NamedTuple
import matplotlib.pyplot as plt
from networkx import Graph
import numpy as np
import netsquid as ns

from squidasm.run.stack.run import run
from squidasm.sim.stack.common import LogManager
from client_program import ClientProgram
from server_program import ServerProgram
from squidasm.run.stack.config import StackNetworkConfig, DepolariseLinkConfig, LinkConfig, HeraldedLinkConfig

from flow import get_dependencies
import graph_state
import util


# Run Universal Blind Quantum Computation application.
PI = math.pi
PI_OVER_2 = math.pi / 2


def success_rate(
    cfg: StackNetworkConfig,
    num_times: int,
    number_of_qubits: int,
    tagged_state: str,
    phi: list,
    dependency: dict,
    output: set,
    graph: Graph,
    theta: list,
    r: list,
    plot = False,
    **_kwargs
) -> float:

    alice_program = ClientProgram(
        num_qubits=number_of_qubits,
        phi=phi,
        trap=False,
        dummy=0,
        theta=theta,
        r=r,
        dependencies=dependency,
        graph=graph,
        output=output
    )
    bob_program = ServerProgram(graph=graph)
    client_results, server_results = run(config=cfg, programs={"client": alice_program, "server": bob_program}, num_times=num_times)

    measurement_outcome = [result["measurement_outcome"] for result in client_results]
    success_count = sum(1 for m in measurement_outcome if m == tagged_state)
    success = success_count/num_times

    # Plot the distribution of outcomes for analysis
    if plot:
        outcome_counts = [m for m in measurement_outcome]
        unique, counts = np.unique(outcome_counts, return_counts=True)
        plt.bar(unique, counts)
        plt.xlabel("Final Measurement Outcomes")
        plt.ylabel("Frequency")
        plt.title(f"Outcome Distribution for Grover’s Amplified State |{tagged_state}>")
        plt.savefig(util.result_path(f"outcomes{tagged_state}.png"))

    return success


def coherence_time_sweep(
    cfg: StackNetworkConfig,
    graph: Graph,
    dependency: dict,
    phi: list,
    theta: list,
    r: list,
    coherence_times: np.ndarray,
    num_times: int = 50,
    mode: str = 'T1',
    node: tuple = (1, 'server'),
    **kwargs
) -> None:

    if coherence_times is None:
        coherence_times = np.logspace(start=1, stop=10, num=50, base=10, dtype=int)

    node_key = node[0]
    if node[1] != cfg.stacks[node_key].name:
        return
    node_name = cfg.stacks[node_key].name

    results = []
    print(cfg.stacks[node_key].name)

    for coherence in coherence_times:
        if mode == 'T1':
            cfg.stacks[node_key].qdevice_cfg['T1'] = coherence
            cfg.stacks[node_key].qdevice_cfg['T2'] = coherence*0.1
            print(f"T1: {cfg.stacks[node_key].qdevice_cfg['T1']}    T2: {cfg.stacks[node_key].qdevice_cfg['T2']}")
        else:
            cfg.stacks[node_key].qdevice_cfg['T2'] = coherence
            cfg.stacks[node_key].qdevice_cfg['T1'] = 1e99
            print(cfg.stacks[node_key].qdevice_cfg['T2'])

        success = success_rate(
            cfg=cfg,
            num_times=num_times,
            phi=phi,
            dependency=dependency,
            graph=graph,
            r=r,
            theta=theta,
            **kwargs
        )
        results.append(success)

    xlabel = f"Longitudinal relaxation time for {node_name} [ns]"
    if mode == 'T2':
        xlabel = f"Transverse relaxation time for {node_name} [ns]"

    util.plot_sweep(results, coherence_times, xlabel, f"{node_name}_{mode}", num_times, log_x=True)


def noise_model_sweep(
        cfg: StackNetworkConfig,
        graph: Graph,
        dependency: dict,
        phi: list,
        theta: list,
        r: list,
        num_times: int = 100,
        noise: str = 'single_qubit_gate_depolar_prob',
        node: tuple = (1, 'server'),
        noise_prob: np.ndarray= None,
        **kwargs
) -> None:

    if noise_prob is None:
        noise_prob = np.arange(start=0.0, stop=0.05, step=0.001)

    results = []
    node_key = node[0]
    node_name = node[1]
    print(cfg.stacks[node_key])

    for n in noise_prob:
        if noise == 'single_qubit_gate_depolar_prob':
            cfg.stacks[node_key].qdevice_cfg['single_qubit_gate_depolar_prob'] = n
            print(cfg.stacks[node_key].qdevice_cfg['single_qubit_gate_depolar_prob'])
        else:
            cfg.stacks[node_key].qdevice_cfg['two_qubit_gate_depolar_prob'] = n
            print(cfg.stacks[node_key].qdevice_cfg['two_qubit_gate_depolar_prob'])


        success = success_rate(
            cfg=cfg,
            num_times=num_times,
            phi=phi,
            dependency=dependency,
            graph=graph,
            r=r,
            theta=theta,
            **kwargs
        )

        results.append(success)

    xlabel = f"Single qubit gate depolarisation probability for {node_name}"
    if noise == 'two_qubit_gate_depolar_prob':
        xlabel = f"Two qubit gate depolarisation probability for {node_name}"
    title = f"{node_key}_{noise}"
    util.plot_sweep(results, noise_prob, xlabel, title, num_times)


def channel_fidelity_sweep(
        cfg: StackNetworkConfig,
        graph: Graph,
        dependency: dict,
        phi: list,
        theta: list,
        r: list,
        num_times: int = 1,
        link_type: str = 'depolarise',
        **kwargs
) -> None:

    link_fidelity_list =  np.linspace(0.75, 1.0, 26)

    results = []
    link_config = DepolariseLinkConfig.from_file(str(util.CONFIG_DIR / "depolarise_link_config.yaml"))
    link = LinkConfig(stack1="client", stack2="server", typ="depolarise", cfg=link_config)

    # Replace link from YAML file with new depolarise link
    cfg.links = [link]
    channel_type = cfg.links[0].typ
    print(channel_type)

    for fidelity in link_fidelity_list:
        link_config.fidelity = fidelity

        print(cfg.links[0].cfg)

        success = success_rate(
            cfg=cfg,
            num_times=num_times,
            phi=phi,
            dependency=dependency,
            graph=graph,
            r=r,
            theta=theta,
            **kwargs
        )

        results.append(success)

    xlabel = f"Fidelity of the {channel_type} quantum channel"

    util.plot_sweep(results, link_fidelity_list, xlabel, f"{link_type}_link_fidelity", num_times)


def channel_length_sweep(
        cfg: StackNetworkConfig,
        graph: Graph,
        dependency: dict,
        phi: list,
        theta: list,
        r: list,
        channel_length: np.ndarray | None,
        num_times: int = 100,
        **kwargs
) -> None:

    if channel_length is None:
        channel_length = np.arange(0, 200, step=1)

    results = []
    link_config = HeraldedLinkConfig.from_file(str(util.CONFIG_DIR / "heralded_link_config.yaml"))

    link = LinkConfig(stack1="client", stack2="server", typ="heralded", cfg=link_config)

    # Replace link from YAML file with new depolarise link
    cfg.links = [link]
    channel_type = cfg.links[0].typ
    print(channel_type)

    for distance in channel_length:
        link_config.length = distance

        print(cfg.links[0].cfg)

        success = success_rate(
            cfg=cfg,
            num_times=num_times,
            phi=phi,
            dependency=dependency,
            graph=graph,
            r=r,
            theta=theta,
            **kwargs
        )

        results.append(success)

    xlabel = f"Length of the {channel_type} quantum channel [km]"
    util.plot_sweep(results, channel_length, xlabel, f"heralded_link_", num_times)


def _identity(value):
    return value


def _one_minus(value):
    return 1 - value


def _inverse(value):
    return 1 / value


class MapParameter(NamedTuple):
    """Hardware parameter that can be an axis of a threshold map."""
    label: str
    apply: Callable[[StackNetworkConfig, float], None]
    higher_is_better: bool
    log: bool = False
    noise: Callable = _identity  # parameter <-> noise strength (0 = ideal); must be its own inverse


def _qdevice_setter(node_key: int, *names: str) -> Callable[[StackNetworkConfig, float], None]:
    def apply(cfg: StackNetworkConfig, value: float) -> None:
        for name in names:
            cfg.stacks[node_key].qdevice_cfg[name] = value
    return apply


def _set_server_gate_fidelity(cfg: StackNetworkConfig, value: float) -> None:
    MAP_PARAMETERS["server_gate_error"].apply(cfg, 1 - value)


def _set_epr_fidelity(cfg: StackNetworkConfig, value: float) -> None:
    cfg.links[0].cfg.fidelity = value


def _set_channel_infidelity(cfg: StackNetworkConfig, value: float) -> None:
    _set_epr_fidelity(cfg, 1 - value)


def _set_latency(cfg: StackNetworkConfig, value: float) -> None:
    cfg.clinks[0].cfg["delay"] = value


# The client only prepares and measures single qubits, so its only gate error is the single-qubit one.
MAP_PARAMETERS = {
    "server_two_qubit_error": MapParameter(
        "Server two-qubit gate depolarisation probability",
        _qdevice_setter(1, "two_qubit_gate_depolar_prob"), higher_is_better=False),
    "server_gate_error": MapParameter(
        "Server depolarisation probability (one- and two-qubit gates)",
        _qdevice_setter(1, "single_qubit_gate_depolar_prob", "two_qubit_gate_depolar_prob"), higher_is_better=False),
    "server_gate_fidelity": MapParameter(
        "Server gate fidelity (1 - depolarisation probability, all gates)",
        _set_server_gate_fidelity, higher_is_better=True, noise=_one_minus),
    "client_gate_error": MapParameter(
        "Client single-qubit gate depolarisation probability",
        _qdevice_setter(0, "single_qubit_gate_depolar_prob"), higher_is_better=False),
    "channel_infidelity": MapParameter(
        "Infidelity of the depolarise quantum channel", _set_channel_infidelity, higher_is_better=False),
    "epr_fidelity": MapParameter(
        "EPR pair fidelity", _set_epr_fidelity, higher_is_better=True, noise=_one_minus),
    "server_T1": MapParameter("Server T1 [ns]", _qdevice_setter(1, "T1"), higher_is_better=True, log=True,
                              noise=_inverse),
    "server_T2": MapParameter("Server T2 [ns]", _qdevice_setter(1, "T2"), higher_is_better=True, log=True,
                              noise=_inverse),
    "latency": MapParameter("One-way classical latency [ns]", _set_latency, higher_is_better=False, log=True),
}


def threshold_map(
        cfg: StackNetworkConfig,
        graph: Graph,
        dependency: dict,
        phi: list,
        theta: list,
        r: list,
        x_name: str,
        y_name: str,
        x_values: np.ndarray,
        y_values: np.ndarray,
        num_times: int = 200,
        **kwargs
) -> np.ndarray:
    """Success rate over a grid of two hardware parameters (names from ``MAP_PARAMETERS``).

    Grid points are written to ``measurement_results`` as they are simulated; the thresholds and the figure
    are then made by ``analyse_threshold_map``.
    Returns ``success[row of y, column of x]``; cells with T2 > T1, which NetSquid rejects, are NaN.
    """
    x_param, y_param = MAP_PARAMETERS[x_name], MAP_PARAMETERS[y_name]
    title = f"{x_name}_vs_{y_name}"
    success = np.full((len(y_values), len(x_values)), np.nan)

    with open(util.result_path(f"{title}_map.csv"), "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([y_name, x_name, "success_rate", "num_times", "run_duration_ns"])
        for i, y in enumerate(y_values):
            for j, x in enumerate(x_values):
                y_param.apply(cfg, float(y))
                x_param.apply(cfg, float(x))
                if any(float(s.qdevice_cfg["T2"]) > float(s.qdevice_cfg["T1"]) for s in cfg.stacks):
                    continue
                success[i, j] = success_rate(
                    cfg=cfg,
                    num_times=num_times,
                    phi=phi,
                    dependency=dependency,
                    graph=graph,
                    r=r,
                    theta=theta,
                    **kwargs
                )
                duration = ns.sim_time() / num_times  # mean simulated time of one protocol run [ns]
                writer.writerow([y, x, success[i, j], num_times, duration])
                file.flush()
                print(f"{y_name} = {y:.4g}, {x_name} = {x:.4g}: success rate {success[i, j]}")

    analyse_threshold_map(x_name, y_name)
    return success


def analyse_threshold_map(x_name: str, y_name: str) -> None:
    """Estimate the thresholds of a saved map (``*_map.csv``) and plot it; runs no simulation.

    For every success rate in ``util.TARGET_SUCCESS_RATES`` and every y value, the x threshold is estimated twice: from that row alone, and from one smooth curve
    fitted to the whole map (``fitted_*``; the steadier one, and the one to quote if ``fit_p_value`` is not
    tiny). Thresholds outside the simulated x range of their row are left out, and the fitted intervals are
    cut off at the edge of the swept range.
    """
    x_param, y_param = MAP_PARAMETERS[x_name], MAP_PARAMETERS[y_name]
    title = f"{x_name}_vs_{y_name}"
    cells = np.loadtxt(util.result_path(f"{title}_map.csv"), delimiter=",", skiprows=1)
    num_times = int(cells[0, 3])
    y_values, rows = np.unique(cells[:, 0], return_inverse=True)
    x_values, columns = np.unique(cells[:, 1], return_inverse=True)
    success = np.full((len(y_values), len(x_values)), np.nan)
    duration = np.full_like(success, np.nan)
    success[rows, columns] = cells[:, 2]
    duration[rows, columns] = cells[:, 4]

    def fit(y, target):
        *noise, p_value = util.fit_map_thresholds(
            x_param.noise(cells[:, 1]), y_param.noise(cells[:, 0]), cells[:, 2], num_times, y_param.noise(y), target)
        with np.errstate(divide="ignore"):  # 1 / T = 0 for an interval that reaches ideal hardware
            threshold, *interval = [x_param.noise(value) for value in noise]
        low, high = np.clip(np.sort(interval, axis=0), x_values[0], x_values[-1])
        return threshold, low, high, p_value

    def in_range(y, threshold):
        simulated = x_values[~np.isnan(success[np.searchsorted(y_values, y, side="right") - 1])]
        return simulated[0] <= threshold <= simulated[-1]  # False for NaN

    space = np.geomspace if y_param.log else np.linspace
    y_line = space(y_values[0], y_values[-1], 200)
    thresholds, fitted_lines = {}, {}
    with open(util.result_path(f"{title}_thresholds.csv"), "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["target_success_rate", y_name, f"{x_name}_threshold", "low_95", "high_95",
                         "fitted_threshold", "fitted_low_95", "fitted_high_95",
                         "run_duration_at_fitted_threshold_ns", "fit_p_value"])
        for target in util.TARGET_SUCCESS_RATES:
            thresholds[target] = []
            *fitted_rows, p_value = fit(y_values, target)
            print(f"{title}, {target:.0%} success: p-value of the fitted curve {p_value:.2g}")
            for y, rates, durations, *fitted in zip(y_values, success, duration, *fitted_rows):
                simulated = ~np.isnan(rates)
                row_estimate = fitted_estimate = [""] * 3
                storage = ""
                if simulated.sum() > 1:
                    threshold, interval, _ = util.estimate_threshold(
                        x_values[simulated], rates[simulated], num_times, target, log_x=x_param.log,
                        increasing=x_param.higher_is_better)
                    if threshold is not None:
                        row_estimate = [threshold, *interval]
                        thresholds[target].append((y, threshold, *interval))
                if in_range(y, fitted[0]):
                    fitted_estimate = fitted
                    storage = np.interp(fitted[0], x_values[simulated], durations[simulated])
                    print(f"{y_name} = {y:.4g}: {x_name} threshold {fitted[0]:.4g} "
                          f"(95% interval {fitted[1]:.4g} to {fitted[2]:.4g}), run duration {storage:.4g} ns")
                else:
                    print(f"{y_name} = {y:.4g}: success rate does not cross {target:.0%} in the swept range")
                writer.writerow([target, y, *row_estimate, *fitted_estimate, storage, p_value])
            fitted_lines[target] = [point for point in zip(y_line, *fit(y_line, target)[:3]) if in_range(*point[:2])]

    util.plot_threshold_map(success, x_values, y_values, thresholds, fitted_lines, x_param.label, y_param.label, title,
                            num_times, log_x=x_param.log, log_y=y_param.log)


if __name__ == "__main__":
    LogManager.set_log_level("WARNING")
    ns.set_qstate_formalism(ns.qubits.qformalism.QFormalism.KET)
    config = "config/generic_config.yaml"
    cfg_file = os.path.join(os.path.dirname(__file__), config)
    cfg = StackNetworkConfig.from_file(cfg_file)

    num_times = 100
    tagged_state = "11"
    G, inputs, outputs = graph_state.grover_4_element()

    number_of_qubits = len(G.nodes)
    phi = util.get_phi_values(tagged_state)
    theta = None  # fresh secret keys are drawn by the client for every run
    r = None

    dependency, correction = get_dependencies(G, phi, inputs, outputs)

    success = success_rate(
        cfg=cfg,
        num_times=num_times,
        number_of_qubits=number_of_qubits,
        tagged_state=tagged_state,
        phi=phi,
        dependency=dependency,
        graph=G,
        outputs=outputs,
        r=r,
        theta=theta,
        output=outputs,
        plot=False
    )

    util.print_results_default(success, num_times, tagged_state)

