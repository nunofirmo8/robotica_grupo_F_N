"""LW3 - C.1: verificação do Jacobiano por diferenças finitas.

Para várias configurações q (aleatórias, dentro das gamas de junta, e ao longo
de C1) e velocidades de junta dq aleatórias, compara:

    parte linear:   (p(q + dq*h) - p(q - dq*h)) / (2h)          com  (J(q) dq)[:3]
    parte angular:  log(R(q + dq*h) R(q - dq*h)^T) / (2h)        com  (J(q) dq)[3:]

(diferenças centradas, h = 1e-6 s). Não precisa do Gazebo:

    python3 ~/shared/lw3_verificar_jacobiano.py
"""
import math

import numpy as np

from lite6_kinematics.forward_kinematics import forward_kinematics
from lite6_ik.inverse_kinematics import JOINT_LIMITS, inverse_kinematics, select_solution
from lite6_velocity.velocity_control import circle_reference, jacobian, load_circle, rotation_vector

H = 1e-6
rng = np.random.default_rng(0)


def check(q, dq):
    """Erros (linear, angular) entre J dq e a derivada numérica da FK."""
    T_p = forward_kinematics(q + dq * H)
    T_m = forward_kinematics(q - dq * H)
    v_num = (T_p[:3, 3] - T_m[:3, 3]) / (2 * H)
    w_num = rotation_vector(T_p[:3, :3] @ T_m[:3, :3].T) / (2 * H)
    V = jacobian(q) @ dq
    return np.linalg.norm(V[:3] - v_num), np.linalg.norm(V[3:] - w_num), np.linalg.norm(V)


def main():
    lo, hi = JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1]

    # 1) 1000 configurações aleatórias dentro das gamas
    errs = np.array([check(rng.uniform(lo, hi), rng.uniform(-1, 1, 6)) for _ in range(1000)])
    print('1000 configurações aleatórias (|dq_i| <= 1 rad/s):')
    print(f'   máx erro linear  = {errs[:, 0].max():.2e} m/s')
    print(f'   máx erro angular = {errs[:, 1].max():.2e} rad/s')
    print(f'   (|J dq| típico   = {np.median(errs[:, 2]):.2f})')

    # 2) ao longo de C1, com a velocidade de junta que a lei (2) pediria
    c, r = load_circle('C1')
    q_prev, worst = np.zeros(6), [0.0, 0.0]
    for k in range(100):
        T_d, V_d = circle_reference(k * 0.04, c, r, math.pi / 2)
        q = select_solution(inverse_kinematics(T_d), q_prev)
        dq = np.linalg.solve(jacobian(q), V_d)
        e_lin, e_ang, _ = check(q, dq)
        worst = [max(worst[0], e_lin), max(worst[1], e_ang)]
        q_prev = q
    print('C1, 100 pontos, dq = J^-1 V_d:')
    print(f'   máx erro linear  = {worst[0]:.2e} m/s   (|v_d| = {r * math.pi / 2:.4f} m/s)')
    print(f'   máx erro angular = {worst[1]:.2e} rad/s')


if __name__ == '__main__':
    main()