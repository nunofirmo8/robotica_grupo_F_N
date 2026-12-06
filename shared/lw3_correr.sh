#!/usr/bin/env bash
# LW3 - corre, no Gazebo, todas as execuções da Parte C e da E.1/E.2, uma a seguir
# à outra, cada uma gravada com o LW3_dados.py em ~/shared/registos/<nome>.csv.
#
# Antes: noutro terminal do contentor, `lab sim-lite` a correr.
# Uso:   bash ~/shared/lw3_correr.sh            (tudo, ~6-8 min)
#        bash ~/shared/lw3_correr.sh e2         (só a grelha da E.2)
# No fim: python3 ~/shared/lw3_tabela.py
#
# Para editar a lista, mude as linhas "corre ..." em baixo:
#   corre <nome do registo> <parâmetros do vel_node>

set -u
set -m          # controlo de jobs: os processos em 2.º plano aceitam Ctrl+C (SIGINT)
DIR="$(cd "$(dirname "$0")" && pwd)"
SO="${1:-tudo}"

corre() {
    local nome="$1"; shift
    echo
    echo "=================== ${nome}:  $* ==================="
    # gravador em segundo plano; desiste ao fim de 120 s se o nó nunca terminar
    timeout -s INT 120 python3 "${DIR}/LW3_dados.py" "${nome}" &
    local grav=$!
    sleep 2                                   # o gravador tem de estar pronto antes do nó
    # o vel_node fica "vivo" depois de parar (só deixa de enviar alvos), por isso
    # corre em segundo plano e é fechado quando o gravador termina
    ros2 run lite6_velocity vel_node --ros-args -p use_sim_time:=true "$@" &
    local node=$!
    wait "${grav}"                            # o gravador termina ~1 s depois do estado final
    kill -INT "${node}" 2>/dev/null           # fecha o vel_node (como um Ctrl+C)
    wait "${node}" 2>/dev/null
    sleep 1
}

# Ctrl+C no script fecha também o que estiver a correr em segundo plano
trap 'kill -INT $(jobs -p) 2>/dev/null; exit 1' INT

if [ "${SO}" = "tudo" ] || [ "${SO}" = "c" ]; then
    # Parte C e E.1
    corre C1_fechada_3v      -p circle:=C1 -p law:=closed -p laps:=3
    corre C1_fechada_5v      -p circle:=C1 -p law:=closed -p laps:=5
    corre C1_aberta_5v       -p circle:=C1 -p law:=open   -p laps:=5
    corre C3_fechada         -p circle:=C3 -p law:=closed -p laps:=3
    corre nossa_fechada_3v   -p center:="[0.24, -0.03, 0.22]" -p radius:=0.03 -p law:=closed -p laps:=3
fi

if [ "${SO}" = "tudo" ] || [ "${SO}" = "e2" ]; then
    # E.2: 3 Kp x 3 dt em C1 (Kp*dt de 0.02 a 1.6), mais pares para a zona instável
    for kp in 2 5 8; do
        for dt in 0.01 0.02 0.04; do
            corre "e2_kp${kp}_dt${dt}" -p circle:=C1 -p law:=closed -p laps:=3 -p kp:=${kp}.0 -p dt:=${dt}
        done
    done
    corre e2_kp20_dt0.04     -p circle:=C1 -p law:=closed -p laps:=3 -p kp:=20.0 -p dt:=0.04
    corre e2_kp20_dt0.08     -p circle:=C1 -p law:=closed -p laps:=3 -p kp:=20.0 -p dt:=0.08
    corre e2_kp40_dt0.05     -p circle:=C1 -p law:=closed -p laps:=3 -p kp:=40.0 -p dt:=0.05
fi

echo
echo "Feito. Resumo:  python3 ${DIR}/lw3_tabela.py"