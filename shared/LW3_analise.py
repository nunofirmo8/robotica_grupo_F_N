"""LW3 - Partes C, D e E: métricas da Tabela 3 a partir de um registo do lw3_gravar.py.

Não precisa do ROS nem do Gazebo: lê só o CSV. Uso, dentro do contentor:

    python3 ~/shared/lw3_analisar.py ~/shared/registos/C1_fechada.csv --circle C1
    python3 ~/shared/lw3_analisar.py ~/shared/registos/nossa.csv --center 0.20 -0.15 0.22 --radius 0.05
    python3 ~/shared/lw3_analisar.py ~/shared/registos/C1_real.csv --circle C1 --real

Sem --circle nem --center/--radius, o centro e o raio são estimados a partir da
referência gravada (ajuste de uma circunferência).

Durante 'running', para cada amostra, com p = (x, y, z) e R MEDIDOS:
    e_r      = sqrt((x - cx)^2 + (y - cy)^2) - r        erro radial
    e_z      = z - cz                                   erro de altura
    e_theta  = ângulo da rotação R_d^T R                erro de orientação
    e_s      = || p(t) - p_d(t) ||                      erro de seguimento
    dq_i                                                velocidades de junta medidas

Imprime os máximos (e compara-os com os limiares P3.1-P3.3), e_r e e_z no fim de
cada volta (análise E.1), e grava os gráficos (PNG) ao lado do CSV:
    <nome>_cima.png    trajetória vista de cima
    <nome>_erros.png   e_r, e_z, e_theta, e_s em função do tempo
    <nome>_dq.png      as seis velocidades de junta em função do tempo
"""

import argparse
import csv
import math
import os

import numpy as np

# limiares e alvos dos requisitos de desempenho (m, m, graus, m)
THRESHOLDS = {
    'gazebo': {'er': (2e-3, 1e-3), 'ez': (2e-3, 1e-3), 'eth': (0.5, 0.2), 'es': (10e-3, 7e-3)},
    'real':   {'er': (4e-3, 2e-3), 'ez': (4e-3, 2e-3), 'eth': (1.0, 0.5), 'es': None},
}


# =============================================================================
# leitura
# =============================================================================
def load(path):
    """Lê o CSV e devolve (estados, dicionário coluna -> array float)."""
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f'{path} está vazio')
    status = np.array([r['status'] for r in rows])
    cols = {k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k != 'status'}
    return status, cols


def fix_coarse_times(d):
    """Registos do robô gravados com a 1.ª versão do gravador: t_pose e t_ref
    ficaram arredondados a ~10 s (tempo do sistema ~1.8e9 s escrito com 9
    algarismos). Nesse caso usa-se o tempo da linha, t, que está correto."""
    n = len(d['t'])
    if len(np.unique(d['t_pose'])) < 0.05 * n:
        print('(aviso: t_pose/t_ref sem resolução neste registo - a usar o tempo t de cada linha)')
        d['t_pose'] = d['t'].copy()
        # a referência mudou nas linhas em que xd mudou: esse é o seu instante
        new_ref = np.r_[True, np.diff(np.nan_to_num(d['xd'])) != 0]
        t_ref = np.where(new_ref, d['t'], np.nan)
        # propaga para a frente o instante da última referência
        last = np.nan
        for i in range(n):
            if not np.isnan(t_ref[i]):
                last = t_ref[i]
            t_ref[i] = last if not np.isnan(d['xd'][i]) else np.nan
        d['t_ref'] = t_ref


def rot_from_quat(qx, qy, qz, qw):
    """Matrizes de rotação (N, 3, 3) a partir de quaterniões (N,)."""
    n = np.sqrt(qx**2 + qy**2 + qz**2 + qw**2)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    R = np.empty((len(x), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - z * w)
    R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w)
    R[:, 2, 1] = 2 * (y * z + x * w)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def fit_circle(x, y):
    """Centro (cx, cy) e raio de uma circunferência ajustada a pontos (mínimos quadrados)."""
    A = np.column_stack([x, y, np.ones_like(x)])
    b = -(x**2 + y**2)
    D, E, F = np.linalg.lstsq(A, b, rcond=None)[0]
    cx, cy = -D / 2, -E / 2
    return cx, cy, math.sqrt(cx**2 + cy**2 - F)


# =============================================================================
# métricas
# =============================================================================
def analyse(status, d, c, r):
    """Métricas da Tabela 3 nas amostras em 'running'. Devolve um dicionário."""
    run = status == 'running'
    if not run.any():
        raise SystemExit("o registo não tem amostras em 'running'")
    t0 = d['t'][run][0]                         # instante em que começou a circunferência

    t = d['t_pose'][run] - t0                   # tempo de cada medição, desde t = 0
    x, y, z = d['x'][run], d['y'][run], d['z'][run]

    # e_r e e_z: só precisam da pose medida e da circunferência
    e_r = np.hypot(x - c[0], y - c[1]) - r
    e_z = z - c[2]

    # pose desejada: as referências gravadas (sem repetições), ordenadas no tempo
    ok = ~np.isnan(d['t_ref'])
    t_ref, idx = np.unique(d['t_ref'][ok], return_index=True)
    ref = {k: d[k][ok][idx] for k in ('xd', 'yd', 'zd', 'qxd', 'qyd', 'qzd', 'qwd')}
    t_ref = t_ref - t0
    inside = (t >= t_ref[0]) & (t <= t_ref[-1])     # medições cobertas pela referência

    # e_s: p_d no MESMO instante da medição (interpolação entre referências vizinhas)
    pd = np.column_stack([np.interp(t, t_ref, ref[k]) for k in ('xd', 'yd', 'zd')])
    e_s = np.linalg.norm(np.column_stack([x, y, z]) - pd, axis=1)
    e_s[~inside] = np.nan

    # e_theta: ângulo de R_d^T R, com R_d a referência mais próxima no tempo
    R = rot_from_quat(d['qx'][run], d['qy'][run], d['qz'][run], d['qw'][run])
    j = np.clip(np.searchsorted(t_ref, t), 0, len(t_ref) - 1)
    Rd = rot_from_quat(ref['qxd'][j], ref['qyd'][j], ref['qzd'][j], ref['qwd'][j])
    tr = np.einsum('nji,nji->n', Rd, R)          # traço de Rd^T R
    e_th = np.degrees(np.arccos(np.clip((tr - 1) / 2, -1.0, 1.0)))

    # velocidades de junta: as medidas; se o /joint_states não as tiver, derivar os ângulos
    dq = np.column_stack([d[f'dq{i}'][run] for i in range(1, 7)])
    if np.isnan(dq).all():
        q = np.column_stack([d[f'q{i}'][run] for i in range(1, 7)])
        dq = np.gradient(q, d['t'][run], axis=0)

    return dict(t=t, x=x, y=y, z=z, e_r=e_r, e_z=e_z, e_s=e_s, e_th=e_th, dq=dq,
                pd=pd, final=status[-1])


def per_lap(m, lap_time):
    """e_r e e_z no fim de cada volta completa (análise E.1)."""
    out = []
    k = 1
    while k * lap_time <= m['t'][-1] + 0.1:        # 0.1 s de tolerância no fim
        i = int(np.argmin(np.abs(m['t'] - k * lap_time)))
        out.append((k, m['t'][i], m['e_r'][i], m['e_z'][i]))
        k += 1
    return out


# =============================================================================
# relatório e gráficos
# =============================================================================
def check(value, limits):
    """'ok (alvo)', 'ok' ou 'FALHA' face a (limiar, alvo)."""
    if limits is None:
        return ''
    threshold, target = limits
    if value < target:
        return 'ok (alvo atingido)'
    return 'ok (limiar)' if value < threshold else 'FALHA'


def report(m, c, r, lap_time, real, qdot_max):
    th = THRESHOLDS['real' if real else 'gazebo']
    er, ez = np.nanmax(np.abs(m['e_r'])), np.nanmax(np.abs(m['e_z']))
    eth, es = np.nanmax(m['e_th']), np.nanmax(m['e_s'])
    dqmax = np.nanmax(np.abs(m['dq']), axis=0)

    print(f'circunferência: c = ({c[0]:.4f}, {c[1]:.4f}, {c[2]:.4f}) m, r = {r:.4f} m')
    print(f"estado final: {m['final']}   |   duração em running: {m['t'][-1]:.2f} s   "
          f"|   {len(m['t'])} amostras")
    print()
    print(f'  máx |e_r|     = {er * 1e3:7.3f} mm    {check(er, th["er"])}')
    print(f'  máx |e_z|     = {ez * 1e3:7.3f} mm    {check(ez, th["ez"])}')
    print(f'  máx e_theta   = {eth:7.3f} graus  {check(eth, th["eth"])}')
    print(f'  máx e_s       = {es * 1e3:7.3f} mm    {check(es, th["es"])}')
    print('  máx |dq_i|    = ' + '  '.join(f'{v:.3f}' for v in dqmax)
          + f'  rad/s  (maior: {dqmax.max():.3f})')
    if qdot_max is not None:
        print(f'  alguma |dq_i| medida acima de qdot_max = {qdot_max}?  '
              f'{"SIM" if dqmax.max() > qdot_max else "não"}')
    laps = per_lap(m, lap_time)
    if laps:
        print()
        print('  fim de cada volta (E.1):')
        for k, t, e_r, e_z in laps:
            print(f'    volta {k}  (t = {t:5.2f} s)   e_r = {e_r * 1e3:+7.3f} mm   e_z = {e_z * 1e3:+7.3f} mm')


def plots(m, c, r, base, qdot_max):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('\n(matplotlib não está instalado: sem gráficos)')
        return

    # 1) vista de cima
    a = np.linspace(0, 2 * math.pi, 400)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(c[0] + r * np.cos(a), c[1] + r * np.sin(a), 'k--', lw=1, label='desejada')
    ax.plot(m['x'], m['y'], lw=1, label='medida')
    ax.plot(c[0], c[1], 'k+')
    ax.set_aspect('equal')
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.set_title('Trajetória vista de cima')
    ax.legend()
    fig.tight_layout()
    fig.savefig(base + '_cima.png', dpi=150)
    plt.close(fig)

    # 2) erros
    fig, axs = plt.subplots(4, 1, figsize=(8, 8), sharex=True)
    for axi, (key, scale, label) in zip(axs, [('e_r', 1e3, 'e_r (mm)'), ('e_z', 1e3, 'e_z (mm)'),
                                               ('e_th', 1.0, 'e_θ (graus)'), ('e_s', 1e3, 'e_s (mm)')]):
        axi.plot(m['t'], m[key] * scale, lw=1)
        axi.set_ylabel(label)
        axi.grid(alpha=0.3)
    axs[-1].set_xlabel('t (s)')
    fig.tight_layout()
    fig.savefig(base + '_erros.png', dpi=150)
    plt.close(fig)

    # 3) velocidades de junta
    fig, ax = plt.subplots(figsize=(8, 4))
    for i in range(6):
        ax.plot(m['t'], m['dq'][:, i], lw=1, label=f'junta {i + 1}')
    if qdot_max is not None:
        for s in (1, -1):
            ax.axhline(s * qdot_max, color='k', ls='--', lw=1)
    ax.set_xlabel('t (s)')
    ax.set_ylabel('dq (rad/s)')
    ax.grid(alpha=0.3)
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(base + '_dq.png', dpi=150)
    plt.close(fig)
    print(f'\ngráficos: {base}_cima.png, {base}_erros.png, {base}_dq.png')


def main():
    p = argparse.ArgumentParser(description='Métricas da Tabela 3 (LW3) a partir de um registo.')
    p.add_argument('csv', help='registo gravado pelo lw3_gravar.py')
    p.add_argument('--circle', help='C1, C2 ou C3 (lê config/lw3_circles.yaml)')
    p.add_argument('--center', nargs=3, type=float, metavar=('CX', 'CY', 'CZ'))
    p.add_argument('--radius', type=float)
    p.add_argument('--alpha-dot', type=float, default=math.pi / 2, help='rad/s (pi/2)')
    p.add_argument('--qdot-max', type=float, default=None, help='desenha/verifica este limite')
    p.add_argument('--real', action='store_true', help='usar os limiares do robô (P3.3)')
    p.add_argument('--tcp-offset', type=float, default=0.0,
                   help='SÓ para registos do robô gravados ANTES da correção do TCP: '
                        'offset Z (m) a descontar da pose medida, por ex. 0.0836')
    p.add_argument('--no-plots', action='store_true')
    args = p.parse_args()

    status, d = load(args.csv)
    fix_coarse_times(d)
    if args.tcp_offset:
        # p_eef = p_tcp - R [0, 0, d]   (3.ª coluna de R, da orientação medida)
        R = rot_from_quat(d['qx'], d['qy'], d['qz'], d['qw'])
        for k, axis in (('x', 0), ('y', 1), ('z', 2)):
            d[k] = d[k] - R[:, axis, 2] * args.tcp_offset

    if args.circle:
        from lite6_velocity.velocity_control import load_circle
        c, r = load_circle(args.circle)
    elif args.center is not None and args.radius is not None:
        c, r = np.array(args.center), args.radius
    else:
        ok = ~np.isnan(d['xd'])
        cx, cy, r = fit_circle(d['xd'][ok], d['yd'][ok])
        c = np.array([cx, cy, float(np.mean(d['zd'][ok]))])
        print('(centro e raio estimados a partir da referência gravada)')

    m = analyse(status, d, c, r)
    report(m, c, r, 2 * math.pi / args.alpha_dot, args.real, args.qdot_max)
    if not args.no_plots:
        plots(m, c, r, os.path.splitext(args.csv)[0], args.qdot_max)


if __name__ == '__main__':
    main()
    