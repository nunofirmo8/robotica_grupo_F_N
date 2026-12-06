import math
import numpy as np
from lite6_kinematics.forward_kinematics import forward_kinematics
from lite6_ik.inverse_kinematics import inverse_kinematics, select_solution
from lite6_velocity.velocity_control import circle_reference, jacobian, load_circle

ALPHA_DOT = math.pi / 2
N = 360                                   # pontos por volta
T_VOLTA = 2 * math.pi / ALPHA_DOT

def verificar(c, r, q_inicial):
    q_ant = np.asarray(q_inicial, dtype=float)
    maior_salto, sigma_min = 0.0, math.inf
    for k in range(N + 1):
        t = k * T_VOLTA / N
        T_d, _ = circle_reference(t, c, r, ALPHA_DOT)
        q = select_solution(inverse_kinematics(T_d), q_ant)
        if q is None:
            return f'sem solução executável em t = {t:.3f} s (sigma_min até aqui = {sigma_min:.4g})'
        if k > 0:
            maior_salto = max(maior_salto, np.max(np.abs(q - q_ant)))
        erro_fk = np.linalg.norm(forward_kinematics(q) - T_d)   # passo 5
        sigma_min = min(sigma_min, np.linalg.svd(jacobian(q), compute_uv=False).min())  # passo 6
        q_ant = q
    return f'maior salto entre pontos = {maior_salto:.4f} rad, sigma_min = {sigma_min:.4g}'

for nome in ('C1', 'C2', 'C3'):
    c, r = load_circle(nome)
    print(nome, verificar(c, r, q_inicial=np.zeros(6)))

print('Nossa', verificar(np.array([0.24, -0.03, 0.22]), 0.03, q_inicial=np.zeros(6)))