import graphix
from networkx import Graph
from graphix.command import CommandKind
import graph_state
import numpy as np


PI = np.pi


def _build_pattern(graph: Graph, angles: list, inputs: set, outputs: set):
    """Deterministic pattern for the open graph, for both the older (<0.3, ``graphix.generator``)
    and newer (``graphix.opengraph.OpenGraph``) graphix APIs.

    graphix expresses angles in units of pi, so the radian angles used by the protocol are divided
    by pi here. The flow, and hence the dependency domains, do not depend on the angles."""
    meas_angles = {i: angles[i] / PI for i in range(len(angles))}
    try:
        from graphix.generator import generate_from_graph
    except ImportError:
        generate_from_graph = None
    if generate_from_graph is not None:
        return generate_from_graph(graph, angles=meas_angles, inputs=inputs, outputs=outputs)

    from graphix.measurements import Measurement
    from graphix.opengraph import OpenGraph
    measurements = {i: Measurement.XY(a) for i, a in meas_angles.items() if i not in outputs}
    return OpenGraph(graph, sorted(inputs), sorted(outputs), measurements).to_pattern()


def get_dependencies(graph: Graph, angles: list, inputs: set, outputs: set, draw_pattern: bool = False):
    pattern = _build_pattern(graph, angles, inputs, outputs)

    pattern.standardize()
    pattern.shift_signals()
    if draw_pattern:
        pattern.draw_graph(flow_from_pattern=False, show_measurement_planes=False, show_local_clifford=True)

    dependency_set = {}
    correction_set = {}
    correction_X = {}
    correction_Z = {}

    pattern_seq = getattr(pattern, "_Pattern__seq", None) or list(pattern)
    for c in pattern_seq:
        if c.kind == CommandKind.M:
            dependency_set.update({c.node: {"s": set(c.s_domain), "t": set(c.t_domain)}})
        if c.kind == CommandKind.X:
            correction_X.update(({c.node: {"s": set(c.domain)}}))
        if c.kind == CommandKind.Z:
            correction_Z.update(({c.node: {"t": set(c.domain)}}))

    # Output nodes are also measured in UBQC: use their X/Z correction domains as s/t dependencies.
    for node in set(outputs):
        s_dom = correction_X.get(node, {"s": set()})["s"]
        t_dom = correction_Z.get(node, {"t": set()})["t"]
        dependency_set.update({node: {"s": s_dom, "t": t_dom}})
        correction_set.update({node: {"s": s_dom, "t": t_dom}})

    return dependency_set, correction_set


if __name__ == "__main__":
    G, inputs, outputs = graph_state.deutsch_jozsa()
    #phi = [0.0, 0.0, 0.0, 0.0, PI, PI, 0.0, 0.0, PI, PI]
    phi = [0.0 for i in range(G.number_of_nodes())]
    print(phi)

    dependency, correction = get_dependencies(G, phi, inputs, outputs, True)
    print(dependency)
    print(correction)
