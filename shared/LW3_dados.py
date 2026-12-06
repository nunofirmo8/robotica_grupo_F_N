"""LW3 - Parte C: gravador de uma execução do vel_node (registo bruto em CSV).

Corre AO MESMO TEMPO que o vel_node, num terminal à parte, dentro do contentor.
Grava, a cada 1/rate segundos (relógio do ROS), desde o primeiro estado
publicado pelo vel_node até ele parar:

    * a pose MEDIDA de link_eef em link_base:
        - Gazebo: pelo tf (link_base -> link_eef);
        - robô (--real): pela pose reportada pelo controlador, /ufactory/robot_states;
    * a pose DESEJADA mais recente, publicada pelo vel_node em /lite6_vel/reference;
    * os ângulos e as velocidades de junta medidos em /joint_states;
    * o estado do vel_node (/lite6_vel/status).

Uso (Gazebo), ANTES de lançar o vel_node:

    python3 ~/shared/lw3_gravar.py C1_fechada

e depois, noutro terminal, o vel_node com use_sim_time. O ficheiro fica em
~/shared/registos/C1_fechada.csv. O gravador termina sozinho cerca de 1 s depois
de o vel_node publicar done / singular / too_fast / unreachable (ou com Ctrl+C).

No robô:   python3 ~/shared/lw3_gravar.py C1_real --real

No robô, a pose de /ufactory/robot_states é a do TCP configurado no UFACTORY
Studio (offset Z = 83.6 mm); o gravador desconta-o para gravar a pose de
link_eef. Se o offset mudar: --tcp-offset <metros>.
"""

import argparse
import csv
import math
import os
import sys

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import String

JOINT_NAMES = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']
BASE_FRAME, EEF_FRAME = 'link_base', 'link_eef'
FINAL_STATES = {'done', 'singular', 'too_fast', 'unreachable'}
EXTRA_TIME = 1.0        # s gravados depois do estado final

COLUMNS = (['t', 'status', 't_pose', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw',
            't_ref', 'xd', 'yd', 'zd', 'qxd', 'qyd', 'qzd', 'qwd']
           + [f'q{i}' for i in range(1, 7)] + [f'dq{i}' for i in range(1, 7)])


def quat_from_rpy(roll, pitch, yaw):
    """Quaternião (x, y, z, w) de roll-pitch-yaw (R = Rz(yaw) Ry(pitch) Rx(roll))."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy)


def rot_from_rpy(roll, pitch, yaw):
    """Matriz de rotação R = Rz(yaw) Ry(pitch) Rx(roll), como lista 3x3."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr]]


def stamp_s(stamp):
    """builtin_interfaces/Time -> segundos (float)."""
    return stamp.sec + stamp.nanosec * 1e-9


class Gravador(Node):

    def __init__(self, path, real, rate, tcp_offset):
        # Gazebo: relógio da simulação, o mesmo que o vel_node usa.
        super().__init__('lw3_gravar', parameter_overrides=[
            Parameter('use_sim_time', Parameter.Type.BOOL, not real)])
        self.real = real
        self.tcp_offset = tcp_offset  # m, offset do TCP ao longo de z da ferramenta (só --real)
        self.status = None          # último estado do vel_node
        self.t_final = None         # instante em que chegou o estado final
        self.finished = False
        self.ref = None             # (t_ref, x, y, z, qx, qy, qz, qw)
        self.q = [math.nan] * 6
        self.dq = [math.nan] * 6
        self.robot_pose = None      # (t, x, y, z, qx, qy, qz, qw), só com --real
        self.rows = 0

        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.file = open(path, 'w', newline='')
        self.writer = csv.writer(self.file)
        self.writer.writerow(COLUMNS)
        self.path = path

        status_qos = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, '/lite6_vel/status', self.on_status, status_qos)
        self.create_subscription(PoseStamped, '/lite6_vel/reference', self.on_reference, 10)
        self.create_subscription(JointState, '/joint_states', self.on_joint_state, 10)
        if real:
            from xarm_msgs.msg import RobotMsg
            self.create_subscription(RobotMsg, '/ufactory/robot_states', self.on_robot_state, 10)
        else:
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_timer(1.0 / rate, self.on_timer)
        self.get_logger().info(f'a gravar em {path} - à espera do vel_node ...')

    # ---------------- subscrições: guardam o valor mais recente ----------------
    def on_status(self, msg):
        if msg.data != self.status:
            self.get_logger().info(f'estado do vel_node: {msg.data}')
        self.status = msg.data
        if msg.data in FINAL_STATES and self.t_final is None:
            self.t_final = self.now()

    def on_reference(self, msg):
        p, o = msg.pose.position, msg.pose.orientation
        self.ref = (stamp_s(msg.header.stamp), p.x, p.y, p.z, o.x, o.y, o.z, o.w)

    def on_joint_state(self, msg):
        pos = dict(zip(msg.name, msg.position))
        vel = dict(zip(msg.name, msg.velocity)) if len(msg.velocity) == len(msg.name) else {}
        if all(n in pos for n in JOINT_NAMES):
            self.q = [pos[n] for n in JOINT_NAMES]
            self.dq = [vel.get(n, math.nan) for n in JOINT_NAMES]

    def on_robot_state(self, msg):
        # RobotMsg.pose = [x, y, z (mm), roll, pitch, yaw (rad)] do TCP em link_base.
        # O robô tem um TCP offset configurado (UFACTORY Studio: Z = 83.6 mm, sem
        # rotação). Para medir link_eef, como pede o enunciado, desconta-se esse
        # offset ao longo do eixo z da ferramenta:  p_eef = p_tcp - R * [0, 0, d].
        x, y, z, roll, pitch, yaw = list(msg.pose)[:6]
        R = rot_from_rpy(roll, pitch, yaw)
        d = self.tcp_offset
        x = x / 1000.0 - R[0][2] * d
        y = y / 1000.0 - R[1][2] * d
        z = z / 1000.0 - R[2][2] * d
        self.robot_pose = (self.now(), x, y, z, *quat_from_rpy(roll, pitch, yaw))

    # ---------------- amostragem ----------------
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def measured_pose(self):
        """(t_pose, x, y, z, qx, qy, qz, qw) medida, ou None se ainda não houver."""
        if self.real:
            return self.robot_pose
        if not self.tf_buffer.can_transform(BASE_FRAME, EEF_FRAME, Time()):
            return None
        tf = self.tf_buffer.lookup_transform(BASE_FRAME, EEF_FRAME, Time())
        p, o = tf.transform.translation, tf.transform.rotation
        return (stamp_s(tf.header.stamp), p.x, p.y, p.z, o.x, o.y, o.z, o.w)

    def on_timer(self):
        if self.status is None:                     # o vel_node ainda não arrancou
            return
        t = self.now()
        pose = self.measured_pose()
        if pose is None:
            return
        ref = self.ref if self.ref is not None else (math.nan,) * 8
        # tempos com 6 casas decimais (no robô são ~1.8e9 s: '.9g' perdia os segundos)
        self.writer.writerow([f'{t:.6f}', self.status]
                             + [f'{pose[0]:.6f}'] + [f'{v:.9g}' for v in pose[1:]]
                             + [f'{ref[0]:.6f}'] + [f'{v:.9g}' for v in ref[1:]]
                             + [f'{v:.9g}' for v in self.q]
                             + [f'{v:.9g}' for v in self.dq])
        self.rows += 1
        if self.t_final is not None and t - self.t_final >= EXTRA_TIME:
            self.finished = True

    def close(self):
        self.file.close()
        self.get_logger().info(f'{self.rows} amostras gravadas em {self.path}')


def main():
    parser = argparse.ArgumentParser(description='Grava uma execução do vel_node (LW3, Parte C).')
    parser.add_argument('nome', help='nome do registo, por ex. C1_fechada (fica registos/<nome>.csv)')
    parser.add_argument('--real', action='store_true',
                        help='robô real: pose de /ufactory/robot_states e relógio do sistema')
    parser.add_argument('--rate', type=float, default=100.0, help='amostras por segundo (100)')
    parser.add_argument('--tcp-offset', type=float, default=0.0836,
                        help='só --real: offset Z do TCP em metros, a descontar (0.0836 = 83.6 mm)')
    args, ros_args = parser.parse_known_args()

    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'registos')
    path = os.path.join(folder, args.nome if args.nome.endswith('.csv') else args.nome + '.csv')

    rclpy.init(args=[sys.argv[0]] + ros_args)
    node = Gravador(path, args.real, args.rate, args.tcp_offset)
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()