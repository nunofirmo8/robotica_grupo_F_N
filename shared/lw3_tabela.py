"""LW3 - tabela-resumo de vários registos (para a E.2 e o relatório).

Lê todos os CSV de ~/shared/registos (ou os que se indicarem) e imprime, para
cada um, o estado final e os máximos de |e_r|, |e_z|, e_theta, e_s e |dq_i|.
Usa as funções do LW3_analise.py, que tem de estar na mesma pasta.

    python3 ~/shared/lw3_tabela.py                       # todos os registos
    python3 ~/shared/lw3_tabela.py ~/shared/registos/e2_*.csv

O centro e o raio de cada circunferência são estimados a partir da referência
gravada (servem para C1, C2, C3 e para a vossa).
"""
import glob
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from LW3_analise import analyse, fit_circle, fix_coarse_times, load  # noqa: E402


def main():
    paths = sys.argv[1:] or sorted(glob.glob(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'registos', '*.csv')))
    head = (f'{"registo":28s} {"estado":>10s} {"t run":>6s} {"|e_r|":>7s} {"|e_z|":>6s} '
            f'{"e_th":>6s} {"e_s":>6s} {"|dq|":>6s}')
    print(head)
    print(f'{"":28s} {"":>10s} {"(s)":>6s} {"(mm)":>7s} {"(mm)":>6s} {"(°)":>6s} {"(mm)":>6s} {"rad/s":>6s}')
    print('-' * len(head))
    for p in paths:
        name = os.path.splitext(os.path.basename(p))[0]
        try:
            status, d = load(p)
            fix_coarse_times(d)
            ok = ~np.isnan(d['xd'])
            cx, cy, r = fit_circle(d['xd'][ok], d['yd'][ok])
            c = np.array([cx, cy, float(np.mean(d['zd'][ok]))])
            m = analyse(status, d, c, r)
        except (SystemExit, KeyError, ValueError, IndexError) as e:
            print(f'{name:28s}  (não analisado: {e})')
            continue
        print(f'{name:28s} {m["final"]:>10s} {m["t"][-1]:6.2f} '
              f'{np.nanmax(np.abs(m["e_r"])) * 1e3:7.3f} {np.nanmax(np.abs(m["e_z"])) * 1e3:6.3f} '
              f'{np.nanmax(m["e_th"]):6.3f} {np.nanmax(m["e_s"]) * 1e3:6.2f} '
              f'{np.nanmax(np.abs(m["dq"])):6.3f}')


if __name__ == '__main__':
    main()