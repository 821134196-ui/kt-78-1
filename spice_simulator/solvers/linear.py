import numpy as np
from typing import Tuple
from ..core.matrix import SingularMatrixError

def solve_linear_system(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.solve(matrix, rhs)
    except np.linalg.LinAlgError as e:
        cond = np.linalg.cond(matrix) if matrix.size > 0 else float('inf')
        raise SingularMatrixError(f"线性系统求解失败: {e}, 条件数: {cond:.2e}")

def solve_linear_system_lu(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    try:
        lu, piv = np.linalg.lu_factor(matrix)
        return np.linalg.lu_solve((lu, piv), rhs)
    except np.linalg.LinAlgError as e:
        raise SingularMatrixError(f"LU分解失败: {e}")

def check_singularity(matrix: np.ndarray, tol: float = 1e-10) -> Tuple[bool, float]:
    if matrix.size == 0:
        return True, float('inf')

    try:
        cond = np.linalg.cond(matrix)
        return cond > 1.0 / tol, cond
    except:
        return True, float('inf')
