from __future__ import annotations

import random
from typing import Any, Dict, Generator, Iterable, Optional

import networkx

from pydynaa import EventExpression

from squidasm.sim.stack.csocket import ClassicalSocket
from squidasm.sim.stack.program import Program, ProgramContext, ProgramMeta

import protocol_logic as pl


class ClientProgram(Program):
    """Alice: remote state preparation over EPR pairs, then adaptive, masked measurement instructions.

    ``theta``/``r``: pass ``None`` (recommended) to draw fresh, independent keys for EVERY run.
    Fixed lists (theta in radians, multiples of pi/4; r bits) are only meant for tests; reusing
    keys across runs weakens blindness.
    ``zero_state_inputs``: graph nodes whose logical input is |0> (prepared by a Z-basis RSP).
    Defaults to ``graph.graph["zero_state_inputs"]`` if present, otherwise all nodes are |+_theta>.
    """
    PEER = "server"

    def __init__(
            self,
            num_qubits: int,
            phi: list,
            trap: bool,
            dummy: int,
            theta: Optional[list],
            r: Optional[list],
            dependencies: dict,
            graph: networkx.Graph,
            output: set,
            zero_state_inputs: Optional[Iterable[int]] = None,
            seed: Optional[int] = None,
    ):
        self._num_qubits = num_qubits
        self._phi = phi
        self._trap = trap
        self._dummy = dummy
        self._theta = theta
        self._r = r
        self._dependencies = dependencies
        self._graph = graph
        self._output = output
        if zero_state_inputs is None:
            zero_state_inputs = graph.graph.get("zero_state_inputs", ())
        self._zero_state_inputs = set(zero_state_inputs)
        self._rng = random.Random(seed) if seed is not None else random.SystemRandom()

    @property
    def meta(self) -> ProgramMeta:
        return ProgramMeta(
            name="client_program",
            csockets=[self.PEER],
            epr_sockets=[self.PEER],
            max_qubits=self._num_qubits,
        )

    def _keys_for_this_run(self):
        theta, r = pl.draw_keys(self._rng, self._num_qubits)
        if self._theta is not None:
            theta = [pl.angle_to_label(t) for t in self._theta]
        if self._r is not None:
            r = [int(b) for b in self._r]
        return theta, r

    def run(
            self, context: ProgramContext
    ) -> Generator[EventExpression, None, Dict[str, Any]]:
        conn = context.connection
        epr_socket = context.epr_sockets[self.PEER]
        csocket: ClassicalSocket = context.csockets[self.PEER]

        theta, r = self._keys_for_this_run()
        dummies = {self._dummy - 1} if self._trap else set()
        client = pl.ClientState(
            self._phi, self._dependencies,
            {v: list(self._graph.neighbors(v)) for v in self._graph.nodes},
            theta, r, zero_state_inputs=self._zero_state_inputs, dummies=dummies,
        )

        # Step 1: remote state preparation. Regular node: rot_Z(theta), H, measure -> Bob holds
        # |+_(theta + m pi)>. |0>-input (or dummy) node: Z measurement -> Bob holds X^m |0>.
        csocket.send_int(self._num_qubits)
        p = []
        for i in range(self._num_qubits):
            q = epr_socket.create_keep()[0]
            pl.apply_gates(q, client.preparation_gates(i))
            p.append(q.measure())

        yield from conn.flush()
        client.set_preparation_outcomes([int(m) for m in p])

        # Step 2: send canonical delta labels (delta = label * pi / 4), collect outcomes.
        for i in range(self._num_qubits):
            csocket.send_int(client.next_delta(i))
            csocket.send("delta sent")
            msg = yield from csocket.recv()
            assert msg == "delta received"

            # Not part of UBQC: the simulator-only fidelity probe at Bob needs no handshake, and each
            # ping/pong added two one-way classical delays per qubit to the server's storage time.
            # csocket.send("ping")
            # msg = yield from csocket.recv()
            # assert msg == "pong"

            msg = yield from csocket.recv()
            assert msg == "qubit measured"
            b = yield from csocket.recv_int()
            client.record_outcome(i, b)

        return {
            "measurement_outcome": client.outcome_string(self._output),
            "signals": [client.signals[i] for i in range(self._num_qubits)],
        }
