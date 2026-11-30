"""Matrix-product-state (MPS) simulator: the SVD at the heart of the project.

The idea
--------
A state of n qubits has 2**n amplitudes. An MPS stores it instead as a chain of
n small tensors, one per qubit:

    A[0] -- A[1] -- A[2] -- ... -- A[n-1]

Tensor A[i] has shape (left_bond, 2, right_bond). The middle index is the
qubit's value (0 or 1); the bond indices connect neighbours. An amplitude is a
product of matrices: <b0 b1 ... b_{n-1}|psi> = A[0][:, b0, :] @ A[1][:, b1, :] @ ...

The bond dimension (the size of the bond indices) measures how much
entanglement the state carries across each cut. This is the same SVD as in
`entanglement.py`: the number of nonzero Schmidt coefficients across a cut is
the bond dimension needed there. A product state needs bond 1 everywhere; a
generic n-qubit state needs up to 2**(n/2) in the middle. When entanglement is
low, an MPS needs far less memory than 2**n numbers, so 30-50+ qubits fit.

How gates work
--------------
* One-qubit gate on qubit i: multiply A[i] along its middle index. Bonds
  don't change.
* Two-qubit gate on neighbours (i, i+1): merge A[i] and A[i+1] into one tensor,
  apply the 4x4 gate, then split it back into two tensors with an SVD. The SVD
  is where truncation happens: keep at most `max_bond` singular values and drop
  any smaller than `cutoff`. The squared weight of what is dropped is
  recorded in `truncation_error`, an estimate of the infidelity it causes.
* Truncating by SVD is only the *best* approximation when the rest of the chain
  is in "canonical form" (left tensors are isometries from the left, right
  tensors from the right). We keep track of an orthogonality centre and move it
  with QR decompositions before each two-qubit gate, so every truncation is
  locally optimal.

Scope (kept small on purpose): noiseless, nearest-neighbour two-qubit gates
only (non-neighbour gates would need SWAP networks), no sampling. Qubit 0 is
the most significant bit, exactly as in `StatevectorSimulator`, so the two can
be compared amplitude by amplitude.
"""

from typing import List

import numpy as np

from .circuit import Circuit

# SWAP exchanges two qubits; used to apply a gate listed as (i+1, i).
_SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)


class MPSSimulator:
    def __init__(self, max_bond: int = 64, cutoff: float = 1e-12):
        """max_bond: the largest bond dimension kept after any SVD.
        cutoff:   singular values smaller than this are always dropped."""
        self.max_bond = max_bond
        self.cutoff = cutoff

    # ------------------------------------------------------------------ public
    def run(self, circuit: Circuit) -> "MPS":
        """Apply every gate of a (noiseless) circuit and return the final MPS."""
        mps = MPS.zero_state(circuit.n_qubits)
        for op in circuit.ops:
            if op.kind == "idle":
                continue                                     # no noise in this backend
            if op.kind != "gate":
                raise ValueError(f"MPSSimulator does not support '{op.kind}' ops")
            if len(op.qubits) == 1:
                mps.apply_one(op.matrix, op.qubits[0])
            elif len(op.qubits) == 2:
                mps.apply_two(op.matrix, *op.qubits, max_bond=self.max_bond,
                              cutoff=self.cutoff)
            else:
                raise ValueError("only one- and two-qubit gates are supported")
        return mps

    def statevector(self, circuit: Circuit) -> np.ndarray:
        """Same interface as StatevectorSimulator.statevector (small n only)."""
        return self.run(circuit).to_statevector()


class MPS:
    """A chain of tensors A[i] with shape (left_bond, 2, right_bond)."""

    def __init__(self, tensors: List[np.ndarray]):
        self.tensors = tensors
        self.center = 0                  # every tensor left of this is left-canonical,
        #                                  every tensor right of it is right-canonical
        self.truncation_error = 0.0      # total squared weight discarded by SVDs

    @staticmethod
    def zero_state(n: int) -> "MPS":
        """|00...0>: a product state, so every bond has dimension 1."""
        tensors = []
        for _ in range(n):
            a = np.zeros((1, 2, 1), dtype=complex)
            a[0, 0, 0] = 1.0
            tensors.append(a)
        return MPS(tensors)

    @property
    def n_qubits(self) -> int:
        return len(self.tensors)

    @property
    def bond_dims(self) -> List[int]:
        """Bond dimension at each of the n-1 cuts between neighbouring qubits."""
        return [a.shape[2] for a in self.tensors[:-1]]

    # ------------------------------------------------------------------- gates
    def apply_one(self, u: np.ndarray, q: int) -> None:
        # new[l, s, r] = sum_t u[s, t] * old[l, t, r]
        self.tensors[q] = np.einsum("st,ltr->lsr", u, self.tensors[q])

    def apply_two(self, u: np.ndarray, q1: int, q2: int, max_bond: int, cutoff: float) -> None:
        if abs(q1 - q2) != 1:
            raise ValueError(f"MPS gates must act on neighbours, got qubits {q1}, {q2}")
        if q1 > q2:                       # gate listed as (i+1, i): swap its qubit order
            u = _SWAP @ u @ _SWAP
            q1, q2 = q2, q1
        i = q1
        self._move_center(i)

        a, b = self.tensors[i], self.tensors[i + 1]
        left, right = a.shape[0], b.shape[2]
        # 1. Merge the two tensors over their shared bond: theta[l, s1, s2, r].
        theta = np.einsum("lsm,mtr->lstr", a, b)
        # 2. Apply the gate to the two physical indices (s1 is the more
        #    significant bit, matching the 4x4 gate convention).
        g = u.reshape(2, 2, 2, 2)                         # g[out1, out2, in1, in2]
        theta = np.einsum("abst,lstr->labr", g, theta)
        # 3. Split back into two tensors with an SVD of the (left*2) x (2*right) matrix.
        m = theta.reshape(left * 2, 2 * right)
        U, s, Vh = np.linalg.svd(m, full_matrices=False)
        # 4. Truncate: keep at most max_bond values, and none below cutoff.
        keep = min(max_bond, int(np.sum(s > cutoff)))
        keep = max(keep, 1)
        total = np.sum(s ** 2)
        self.truncation_error += float(np.sum(s[keep:] ** 2) / total)
        U, s, Vh = U[:, :keep], s[:keep], Vh[:keep, :]
        s = s / np.linalg.norm(s) * np.sqrt(total)        # renormalise what's kept
        # 5. U is left-canonical; the singular values go to the right tensor,
        #    which becomes the new orthogonality centre.
        self.tensors[i] = U.reshape(left, 2, keep)
        self.tensors[i + 1] = (s[:, None] * Vh).reshape(keep, 2, right)
        self.center = i + 1

    # -------------------------------------------------------- canonical form
    def _move_center(self, target: int) -> None:
        """Shift the orthogonality centre to `target` using QR decompositions.

        Moving right: write A[c] = Q R, keep Q (an isometry) at site c, push R
        into site c+1. Moving left is the mirror image (QR of the transpose).
        This changes how the state is written, not the state itself."""
        while self.center < target:
            c = self.center
            a = self.tensors[c]
            l, _, r = a.shape
            q, rmat = np.linalg.qr(a.reshape(l * 2, r))
            self.tensors[c] = q.reshape(l, 2, q.shape[1])
            self.tensors[c + 1] = np.einsum("km,msr->ksr", rmat, self.tensors[c + 1])
            self.center += 1
        while self.center > target:
            c = self.center
            a = self.tensors[c]
            l, _, r = a.shape
            q, rmat = np.linalg.qr(a.reshape(l, 2 * r).T)    # A^T = Q R  ->  A = R^T Q^T
            self.tensors[c] = q.T.reshape(q.shape[1], 2, r)
            self.tensors[c - 1] = np.einsum("lsm,mk->lsk", self.tensors[c - 1], rmat.T)
            self.center -= 1

    # ------------------------------------------------------------- read-outs
    def to_statevector(self, max_qubits: int = 22) -> np.ndarray:
        """Contract the whole chain into a 2**n vector (qubit 0 = most
        significant bit). Exponential in n, so only for checking small cases."""
        if self.n_qubits > max_qubits:
            raise ValueError(f"{self.n_qubits} qubits is too many for a full state vector")
        psi = self.tensors[0]                               # shape (1, 2, r)
        for a in self.tensors[1:]:
            psi = np.einsum("...m,msr->...sr", psi, a)      # append one qubit axis
        return psi.reshape(-1)

    def memory(self) -> int:
        """Number of complex numbers stored (compare with 2**n)."""
        return sum(a.size for a in self.tensors)
