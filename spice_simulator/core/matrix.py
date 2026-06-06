import numpy as np
from typing import List, Tuple, Optional

class SparseMatrix:
    def __init__(self, size: int):
        self.size = size
        self.rows: List[int] = []
        self.cols: List[int] = []
        self.data: List[complex] = []

    def add(self, row: int, col: int, value: complex) -> None:
        self.rows.append(row)
        self.cols.append(col)
        self.data.append(value)

    def to_dense(self) -> np.ndarray:
        matrix = np.zeros((self.size, self.size), dtype=complex)
        for r, c, v in zip(self.rows, self.cols, self.data):
            matrix[r, c] += v
        return matrix

    def clear(self) -> None:
        self.rows.clear()
        self.cols.clear()
        self.data.clear()

def solve_linear(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.solve(matrix, rhs)
    except np.linalg.LinAlgError as e:
        raise SingularMatrixError(f"矩阵奇异，无法求解: {e}")

class SingularMatrixError(Exception):
    pass

class ConvergenceError(Exception):
    pass
