from __future__ import annotations

from typing import Any, Dict, Generator

import networkx
from netqasm.qlink_compat import BellState
from netqasm.sdk.qubit import Qubit

from netsquid.qubits.dmutil import dm_fidelity
from netsquid.qubits import ketstates, ketutil

from pydynaa import EventExpression

from squidasm.sim.stack.csocket import ClassicalSocket
from squidasm.sim.stack.program import Program, ProgramContext, ProgramMeta
from squidasm.util import get_qubit_state

import protocol_logic as pl


class ServerProgram(Program):
    PEER = "client"
    def __init__(
            self,
            graph: networkx.Graph
    ):
        self._graph = graph
    @property
    def meta(self) -> ProgramMeta:
        return ProgramMeta(
            name="server_program",
            csockets=[self.PEER],
            epr_sockets=[self.PEER],
            max_qubits=10,
        )

    def run(
            self, context: ProgramContext
    ) -> Generator[EventExpression, None, Dict[str, Any]]:
        conn = context.connection
        epr_socket = context.epr_sockets[self.PEER]
        csocket: ClassicalSocket = context.csockets[self.PEER]
        self.use_callbacks = True

        num_qubits = yield from csocket.recv_int()

        brickwork = [Qubit]
        pair_info = []
        measurement = []
        fidelity = []

        # Receive EPR Pairs
        for i in range(num_qubits):
            # NetQASM 2.0 applies its own Bell-state corrections to virtual qubit 0 whichever pair they
            # belong to, so they are switched off here and done below.
            qubits, info = epr_socket.recv_keep_with_info(expect_phi_plus=False)
            pair_info.append(info[0])
            if i == 0:
                brickwork[0] = qubits[0]
            else:
                brickwork.append(qubits[0])


        yield from conn.flush()

        # Heralded links deliver Psi+ or Psi-; rotate every pair to Phi+, which the protocol assumes
        for qubit, info in zip(brickwork, pair_info):
            if info.bell_state in (BellState.PSI_PLUS, BellState.PSI_MINUS):
                qubit.X()
            if info.bell_state in (BellState.PHI_MINUS, BellState.PSI_MINUS):
                qubit.Z()

        # Prepare brickwork state from received qubits
        for edge in self._graph.edges:
            k, l = edge
            brickwork[k].cphase(brickwork[l])
        yield from conn.flush()

        # Step 3: Measure and compute
        for i in range(num_qubits):

            # listen on csocket, progress if delta received (canonical label: delta = label * pi / 4)
            delta_label = yield from csocket.recv_int()
            msg = yield from csocket.recv()
            assert msg == "delta sent"
            csocket.send("delta received")

            # XY-plane measurement at angle delta: Rz(-delta), H, then Z measurement
            pl.apply_gates(brickwork[i], pl.bob_measurement_gates(delta_label))

            yield from conn.flush()
            # msg = yield from csocket.recv()  # ping/pong disabled, see client_program.py
            # assert msg == "ping"

            epr_server = get_qubit_state(brickwork[i], "server")

            fidelity.append(float(
                dm_fidelity(epr_server, ketutil.reduced_dm(ketstates.b00, [0]))
            ))
            # csocket.send("pong")

            m = brickwork[i].measure()
            yield from conn.flush()
            csocket.send("qubit measured")
            measurement.append(int(m))
            csocket.send_int(measurement[i])

        return {"measurement": measurement, "fidelity": fidelity}
