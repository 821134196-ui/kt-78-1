import numpy as np
from typing import Callable, Tuple, Optional
from ..core.matrix import SingularMatrixError, ConvergenceError
from .linear import solve_linear_system

def newton_raphson(
    residual_func: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]],
    x0: np.ndarray,
    tol: float = 1e-6,
    max_iter: int = 100,
    rel_tol: float = 1e-6,
    verbose: bool = False
) -> Tuple[np.ndarray, bool, int]:
    x = x0.copy()
    converged = False

    for iteration in range(max_iter):
        try:
            matrix, rhs = residual_func(x)
            dx = solve_linear_system(matrix, rhs)
        except SingularMatrixError as e:
            raise ConvergenceError(f"迭代 {iteration + 1}: {e}")

        x_new = x + dx

        abs_error = np.max(np.abs(dx))
        rel_error = abs_error / (np.max(np.abs(x_new)) + 1e-12) if np.max(np.abs(x_new)) > 0 else abs_error

        if verbose:
            print(f"迭代 {iteration + 1}: |dx|={abs_error:.2e}, rel_err={rel_error:.2e}")

        if abs_error < tol or rel_error < rel_tol:
            converged = True
            x = x_new
            break

        x = _damp_update(x, x_new, residual_func)

    return x, converged, iteration + 1

def _damp_update(x_old: np.ndarray, x_new: np.ndarray,
                 residual_func: Callable) -> np.ndarray:
    alpha = 1.0
    best_x = x_new
    best_norm = float('inf')

    for _ in range(5):
        x_test = x_old + alpha * (x_new - x_old)
        try:
            _, rhs = residual_func(x_test)
            norm = np.linalg.norm(rhs)
            if norm < best_norm:
                best_norm = norm
                best_x = x_test
        except:
            pass
        alpha *= 0.5

    return best_x

def newton_raphson_with_stepping(
    residual_func: Callable[[np.ndarray, float], Tuple[np.ndarray, np.ndarray]],
    x0: np.ndarray,
    param_start: float,
    param_end: float,
    num_steps: int = 10,
    tol: float = 1e-6,
    max_iter: int = 100
) -> Tuple[np.ndarray, bool, int]:
    x = x0.copy()
    total_iter = 0
    converged = True

    param_steps = np.linspace(param_start, param_end, num_steps)

    for param in param_steps:
        def current_residual(x_val):
            return residual_func(x_val, param)

        x, step_converged, iters = newton_raphson(
            current_residual, x, tol, max_iter
        )
        total_iter += iters
        converged = converged and step_converged

        if not converged:
            break

    return x, converged, total_iter
