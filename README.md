# Universal Blind Quantum Computing over a Simulated Quantum Network

This project implements and simulates a Universal Blind Quantum Computing (UBQC) protocol over a two-node quantum network based on the works of [Broadbent et al.][1] and of [Gustiani and DiVincenzo][2].. The primary goal is to enable a client with limited quantum capabilities to securely delegate a quantum computation to a powerful, but untrusted, quantum server.

## Key Concepts

### Universal Blind Quantum Computing (UBQC)
UBQC is a cryptographic protocol that allows a client (who may only be able to prepare and send single qubits) to run a quantum algorithm on a remote quantum server without revealing their input, the computation being performed, or the output. This provides a pathway for a secure quantum cloud, where users can leverage the power of quantum computers without compromising their privacy.

The "blind" nature of the computation is achieved by the client sending qubits in a state that is randomized in a way only they know. The client then sends classical instructions to the server on how to measure these qubits. The server performs the measurements and returns the classical outcomes to the client, who can then correct for the initial randomization to obtain the final result of the computation.

### Measurement-Based Quantum Computing (MBQC)
This project is built upon the Measurement-Based Quantum Computing (MBQC) model. Unlike the more common circuit-based model where sequences of quantum gates are applied to qubits, MBQC performs computations through a series of single-qubit measurements on a highly entangled initial state, known as a cluster state or graph state.

The sequence of measurements and the choice of measurement bases determine the computation being performed. The outcomes of earlier measurements can influence the bases of later measurements, allowing for universal quantum computation.

## How It Works
The simulation involves a two-node network consisting of a **Client** and a **Server**:

1.  **Client-Side Preparation:** The client has a quantum computation they wish to perform. They encode this computation into a series of EPR (entangled) states with specific measurement angles. To ensure blindness, these angles are "hidden" by the client using a secret key.

2.  **Quantum Communication:** The client sends one half of the prepared EPR states to the server over a simulated quantum channel.

3.  **Server-Side Entanglement and Measurement:** The server receives the qubits from the client and entangles them to create a graph state. Following the client's classical instructions, the server measures the qubits in the specified bases. The server then returns the classical measurement outcomes to the client.

4.  **Client-Side Correction:** The client uses the server's measurement outcomes and their secret key to correct for the initial randomization and determine the result of their quantum computation.

## Protocol correction (after the thesis, commit a8b1b32)
The thesis-era implementation did not perform measurement-based quantum computation:
* Alice measured her EPR half in the Z basis, so Bob received |m>, not |+_(theta + m pi)>, and theta had no effect.
* Bob measured `H Rz(delta) H` + Z, which is the YZ plane, not the XY plane.
* The CZ layer therefore acted on computational-basis states, and the "correct" Grover output was a classical parity of the angles.
* Angles were sent as raw floats (e.g. `0.0` vs `6.283185307179586`), which revealed the oracle to the server.

The corrected protocol (`protocol_logic.py`, used by `client_program.py` and `server_program.py`):
* Regular node: Alice applies `rot_Z(theta)`, `H`, then measures, so Bob holds |+_(theta + m pi)>. She applies `rot_Z` for theta = 0 too; skipping it would make the next pair arrive 1 us earlier and reveal theta = 0 to the server.
* Inputs whose logical state is |0> (the Grover graph's nodes 0 and 1, per Gustiani & DiVincenzo Fig. 6; declared with `G.graph["zero_state_inputs"]`) are prepared by a Z-basis RSP. Their X^m byproduct is propagated as Z^m to the neighbours.
* `delta = phi' + theta + (m XOR r) pi` is sent as an integer label k (`delta = k pi / 4`). Bob measures in the XY plane: `rot_Z(-delta)`, `H`, then a Z measurement.
* theta and r are drawn fresh for every run, unless fixed lists are passed (tests only).

Regression tests:
* `test_protocol_logic.py` needs no NetSquid. It runs the same recipes through an independent statevector model (`ideal_emulator.py`) and checks them against an unblinded MBQC reference.
* `test_protocol_corrections.py` runs end-to-end in SquidASM and is skipped if NetSquid is missing.

Success on the Table 6.1 angles alone is not evidence of MBQC, because those angles make the computation Clifford. The tests also check that intermediate outcomes are random and compare non-Clifford patterns against the reference.

## Simulators Used
This project leverages two key open-source Python libraries for simulation:

*   [**SquidASM**](https://www.squidasm.org/): Developed by QuTech, SquidASM is a powerful Software Development Kit (SDK) for simulating quantum networks. It allows for the detailed simulation of quantum applications running on different nodes connected by quantum channels. In this project, it is used to simulate the two-node (client-server) quantum network.

*   [**Graphix**](https://graphix.readthedocs.io/en/latest/): Graphix is a library specifically designed for the compilation, optimization, and simulation of Measurement-Based Quantum Computing. It provides tools to translate quantum circuits into MBQC measurement patterns and can optimize these patterns to reduce the required quantum resources.

## Implemented Measurements
The simulated measurements are collected in the `test_measurement.py` file.
The following measurements are implemented to test the application's success rates for given parameters:
### Proof-of-Concept:
* Success rate for every tagged state of 2-qubit Grover's search on a fixed graph.
* Success rate of the Deutsch-Jozsa algorithm for a balanced function.
* Creation of arbitrary brickwork states with testing for maximally mixed state.

### QDevice:
* server side: 
  * single qubit depolarisation probability
  * two qubit depolarisation probability
  * energy relaxation (T1) time - (T2 is also swept as model has T1 > T2 constraint)
  * (The thesis-era observation that T2 is irrelevant above a critical T1 was an artefact of the old implementation, whose server qubits were never in superposition; see *Protocol correction* below. Sweep results from before the correction should not be read as UBQC requirements.)
* client side:
  * single qubit depolarisation probability
  * (client only prepares and measures her half of the Bell pairs -> no measurement for two qubit gates are needed)
  * (T1: qubits not kept in memory for long enough to be relevant)
  * (T2: qubits not kept in memory for long enough to be relevant)

### Quantum Channel:
* effect of fidelity of a depolarising channel

### Combined thresholds:
`test_threshold_map` sweeps two parameters at once, with everything else ideal (`generic_config.yaml`, depolarising channel of fidelity 1, no classical latency), and estimates for every row of the map where the success rate crosses 50% and 90% (`util.TARGET_SUCCESS_RATES`). 50% is the best a classical strategy can do with one oracle query on four elements (1/4 + 3/4 * 1/3); 90% is a stricter target. The maps:
* server two-qubit gate error and channel infidelity
* server T2 and T1 (T2 <= T1 only, as required by the simulator)
* classical latency and server T2 (the run duration at the threshold is the maximum feasible storage duration)
* server gate fidelity and EPR pair fidelity
* client and server gate error

Each map is saved as a figure (`*_map.png`), its grid points (`*_map.csv`) and its thresholds (`*_thresholds.csv`). The thresholds are estimated row by row and, more precisely, from one smooth curve fitted to the whole map (`fitted_*` columns, black line for 50%, dashed orange line for 90%; `fit_p_value` below about 0.01 means that the curve does not describe the map). `ubqc_run.analyse_threshold_map(x_name, y_name)` redoes this step from a saved `*_map.csv` without simulating. The maps are independent, so they can run in parallel, e.g. `pytest "test_measurements.py::test_threshold_map[T2_vs_T1]"`.

### Trapped-ion setup:
`test_trapped_ion_realistic_pair_generation` runs the computation with all errors of `trapped_ions.yaml` at once and a heralded link, so that the server stores the first pairs while the remaining ones are generated. The result is saved in `trapped_ion_realistic.csv`.

Heralded links deliver Psi+ or Psi- pairs. NetQASM 2.0 applies the corrections of every pair to the first qubit, so `server_program.py` does them itself; heralded-link results from before this fix are not valid.

## Future plans:
Implement measurements to examine the effects of:
* distance between server and client
* parameters of a heralded channel

Make the application platform independent as it only works on SquidASM's trapped-ion quantum device model (extend to nitrogen vacancy centre model).
Test the validity and scalability of the application for different algorithms and graph states.

## Getting Started

To get started with this project, you will need to have Python 3 installed.
1. **Install SquidASM:**
For information on the installation of SquidASM refer to https://github.com/QuTech-Delft/squidasm. Note that the simulator only supports Unix-based OS, hence for Windows users [Windows Subsystem for Linux (WSL)](https://learn.microsoft.com/en-us/windows/wsl/install) is recommended.
2. **Clone the repository:**
    ```bash
    git clone https://github.com/eszter-b/ubqc.git
    cd ubqc
    ```

3. **Install graphix:**
    It is recommended to use a virtual environment.
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows use `venv\Scripts\activate`
    pip install graphix
    ```


[1]: https://arxiv.org/abs/0807.4154  "Broadbent et al"
[2]: https://journals.aps.org/pra/abstract/10.1103/PhysRevA.104.062422  "Gustiani and DiVincenzo"
