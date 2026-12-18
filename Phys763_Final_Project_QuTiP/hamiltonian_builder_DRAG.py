import qutip as qt
import numpy as np
from pulse_functions_DRAG import *
import warnings
import itertools


def make_fock_basis_states(num_qubits: int, dim_atom: int):
    """
    Generate all Fock basis states for a multi-qubit system in a multi-dimensional list.
    
    Parameters:
    ----------
    num_qubits : int
        Number of qubits
    dim_atom : int
        Dimension of each atom's Hilbert space
    
    Returns:
    -------
    basis_states : nested list of Qobj
        Multi-dimensional list of shape (dim_atom, dim_atom, ..., dim_atom) with num_qubits dimensions
        e.g., for 2 qubits and dim_atom=3: 
        [
          [|00>, |01>, |02>],
          [|10>, |11>, |12>],
          [|20>, |21>, |22>]
        ]
        Access via basis_states[i][j][k]... for state |ijk...>
    """
    # First generate all states in a flat list
    flat_list = []
    for indices in itertools.product(range(dim_atom), repeat=num_qubits):
        # Create tensor product of single-atom basis states
        cur_ket = qt.basis(dim_atom, indices[0])
        for qIdx in range(1, num_qubits):
            cur_ket = qt.tensor(cur_ket, qt.basis(dim_atom, indices[qIdx]))
        flat_list.append(cur_ket)
    
    # Reshape into multi-dimensional nested list
    shape = [dim_atom] * num_qubits
    basis_states = np.array(flat_list, dtype=object).reshape(shape).tolist()
    
    return basis_states


def make_transmon_operators(n_levels):
    """Return oscillator operators and level projectors in a dictionary.
    """
    a = qt.destroy(n_levels)
    return {
        "a": a,
        "ad": a.dag(),
        "nop": a.dag() * a,
        "identity": qt.qeye(n_levels),
        "projectors": [qt.basis(n_levels, k).proj() for k in range(n_levels)],
    }


def make_lindblad_operators(qubit_params, operators):
    a, ad, nop = operators["a"], operators["ad"], operators["nop"]
    T1, Tphi, n_photon = qubit_params["T1"], qubit_params["Tphi"], qubit_params["n_photon"]

    Lminus = np.sqrt((n_photon + 1) / T1) * a
    Lplus = np.sqrt(n_photon / T1) * ad
    Lphi = np.sqrt(2 / Tphi) * nop

    return [Lminus, Lplus, Lphi]


def construct_single_qubit_hamiltonian(qubit_params):
    """
      Constructs the Hamiltonian for a single-atom system ( time-independent ).

      Returns:
      - Qobj: The total Hamiltonian operator for the single-atom system.
    """
    # basis for a single qubit
    n_levels = qubit_params['n_levels']

    # some basic operators for convenience
    operators = make_transmon_operators(n_levels)
    lindblad_operators = make_lindblad_operators(qubit_params, operators)

    # construct Hamiltonian
    H0 = qubit_params['detuning'] * operators["nop"] + qubit_params['alpha'] / 2 * operators["nop"] * (operators["nop"] - operators["identity"])
    raising = np.exp(-1j * qubit_params['drive_phase']) * operators["ad"]
    HI = (raising + raising.dag()) / 2
    HQ = 1j * (raising - raising.dag()) / 2
    
    return H0, HI, HQ, lindblad_operators