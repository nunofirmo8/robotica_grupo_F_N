"""Labwork 3 - velocity control of the UFACTORY Lite 6 along a circle, as a ROS 2 node.

THIS IS THE ONLY FILE YOU EDIT IN LABWORK 3.

Implement the following, replacing every ``raise NotImplementedError``:

    Part A - the task
        circle_reference(t, c, r, alpha_dot)      desired pose and velocity at time t

    Part B - the control
        jacobian(q)                               the 6x6 Jacobian of {6} in {0}
        open_loop_step(q, V_d)                    joint velocities, open loop
        closed_loop_step(q, T_d, V_d, kp)         joint velocities, closed loop
        VelocityNode                              the node that moves the arm

    The constants KP, DT, QDOT_MAX and SIGMA_MIN below are chosen by the group
    (Part B and analysis E.2).

Run the node with ``ros2 run lite6_velocity vel_node`` (in Gazebo add
``--ros-args -p use_sim_time:=true``).

``pose_error``, ``rotation_vector``, ``load_circle``, ``JOINT_NAMES``,
``TRAJECTORY_TOPIC`` and ``main`` below are PROVIDED: already implemented, do
not edit them.

Keep the function and class names, arguments and return types exactly as they
are: the instructor's grader uses them by name.

Conventions - those of Labworks 1 and 2:

    * Frame {0} coincides with the ROS frame ``link_base``; frame {6} with
    ``link_eef``.
    * Joint angles in RADIANS, in the controller's convention, as published on
    /joint_states; joint velocities in rad/s.
    * Lengths in METRES, linear velocities in m/s, angular velocities in rad/s,
    time in seconds.

Allowed imports: ``numpy`` and ``math`` for the maths; ``forward_kinematics``
from your own Labwork 1 and ``inverse_kinematics`` and ``select_solution``
from your own Labwork 2 (already imported below); and, for the node,
``rclpy``, ``sensor_msgs``, ``geometry_msgs``, ``std_msgs``,
``trajectory_msgs`` and ``builtin_interfaces`` (already imported below).
Nothing else - no MoveIt, no kinematics library, no URDF parser, no tf.
"""

import math
import os

import numpy as np

from lite6_kinematics.forward_kinematics import forward_kinematics
from lite6_ik.inverse_kinematics import inverse_kinematics, select_solution

try:
    import rclpy
    from builtin_interfaces.msg import Duration
    from geometry_msgs.msg import PoseStamped
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
except ImportError:         # the maths also runs without ROS
    rclpy = None
    Node = object

JOINT_NAMES = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']
BASE_FRAME = 'link_base'
TRAJECTORY_TOPIC = '/lite6_traj_controller/joint_trajectory'

# --- chosen by the group (Part B, analysis E.2): replace each None ------------
KP = 6.0               # 1/s   gain of the closed loop
DT = 0.2              # s     control period
QDOT_MAX = 0.9         # rad/s largest joint velocity the node may command
SIGMA_MIN =  0.05      # smallest singular value of J below which the node stops


# =============================================================================
# PROVIDED - do not edit
# =============================================================================
def rotation_vector(R) -> np.ndarray:
    """Rotation vector phi(R) = theta * u of a 3x3 rotation matrix.

    u is the unit axis of the rotation and theta in [0, pi] its angle, so the
    result has norm theta; the zero vector for the identity. Expressed in the
    frame in which R is expressed.
    """
    R = np.asarray(R, dtype=float)
    v = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = np.linalg.norm(v)                   # sin(theta)
    c = 0.5 * (np.trace(R) - 1.0)           # cos(theta)
    theta = math.atan2(s, c)
    if s > 1e-6 or (s > 0.0 and c > 0.0):
        return (theta / s) * v
    if c > 0.0:                             # R is the identity
        return v
    M = 0.5 * (R + np.eye(3))               # theta = pi: R = 2 u u^T - I
    i = int(np.argmax(np.diag(M)))
    u = M[:, i] / math.sqrt(M[i, i])
    return math.pi * u


def pose_error(T_c, T_d) -> np.ndarray:
    """Error between a current pose T_c and a desired pose T_d, both (4, 4) in {0}.

    Returns the (6,) array [p_d - p_c ; phi(R_d R_c^T)]: the vector from the
    current to the desired position (m), then the rotation vector (rad) of the
    rotation that takes the current orientation to the desired one, expressed
    in {0}.
    """
    T_c = np.asarray(T_c, dtype=float)
    T_d = np.asarray(T_d, dtype=float)
    e = np.zeros(6)
    e[:3] = T_d[:3, 3] - T_c[:3, 3]
    e[3:] = rotation_vector(T_d[:3, :3] @ T_c[:3, :3].T)
    return e


def load_circle(name):
    """(c, r) of circle ``name`` in config/lw3_circles.yaml: centre (3,) in m, radius in m."""
    import yaml
    try:
        from ament_index_python.packages import get_package_share_directory
        path = os.path.join(get_package_share_directory('lite6_velocity'), 'config', 'lw3_circles.yaml')
    except Exception:       # outside ROS: the source tree
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            'config', 'lw3_circles.yaml')
    with open(path) as f:
        circles = yaml.safe_load(f)['circles']
    if name not in circles:
        raise KeyError(f'circle {name!r} is not in {path}: {sorted(circles)}')
    return np.asarray(circles[name]['center'], dtype=float), float(circles[name]['radius'])


# =============================================================================
# Part A - the task
# =============================================================================
def circle_reference(t, c, r, alpha_dot):
    c = np.asarray(c, dtype=float)

    alpha = alpha_dot * t

    p_d = c + r * np.array([math.cos(alpha), math.sin(alpha), 0.0])

    # orientação desejada: roll=π, pitch=0, yaw=0  ->  ferramenta para baixo
    R_d = np.array([[1.0,  0.0,  0.0],
                    [0.0, -1.0,  0.0],
                    [0.0,  0.0, -1.0]])

    T_d = np.eye(4)
    T_d[:3, :3] = R_d
    T_d[:3, 3] = p_d

    v_d = r * alpha_dot * np.array([-math.sin(alpha), math.cos(alpha), 0.0])

    w_d = np.zeros(3)

    V_d = np.concatenate([v_d, w_d])   # vetor de 6: [v; w]
    return T_d, V_d
    # TODO (LW3, Part A)


# =============================================================================
# Part B - the control
# =============================================================================
def jacobian(q) -> np.ndarray:
    """The Jacobian J(q) of {6}, expressed in {0}.

    Args:
        q: six joint angles (rad), order joint1..joint6.

    Returns:
        (6, 6) array J such that, for the joint velocities dq (rad/s),
        [v; w] = J(q) @ dq, where v (rows 0-2) is the linear velocity (m/s) of
        the origin of {6} and w (rows 3-5) its angular velocity (rad/s), both
        expressed in {0}. How J is obtained is the group's choice.
    """
    frames = forward_kinematics(q, all_frames=True)   # [0T0, 0T1, ..., 0T6]
    p6 = frames[6][:3, 3]                             # posição da ferramenta em {0}
    J = np.zeros((6, 6))
    for i in range(1, 7):                             # juntas 1..6
        z = frames[i][:3, 2]                          # eixo da junta i, em {0}
        p = frames[i][:3, 3]                          # ponto sobre esse eixo, em {0}
        J[:3, i - 1] = np.cross(z, p6 - p)            # parte linear
        J[3:, i - 1] = z                              # parte angular
    return J



def open_loop_step(q, V_d) -> np.ndarray:
    """Joint velocities of the open-loop law of Part B.

    Args:
        q:   six joint angles (rad), the current configuration.
        V_d: (6,) desired velocity [v; w] in {0} (m/s, rad/s).

    Returns:
        (6,) joint velocities (rad/s).
    """
    J = jacobian(q)                                   # J(q_k)
    V_d = np.asarray(V_d, dtype=float)
    return np.linalg.solve(J, V_d)


def closed_loop_step(q, T_d, V_d, kp) -> np.ndarray:
    """Joint velocities of the closed-loop law of Part B.

    Args:
        q:   six joint angles (rad), the current configuration.
        T_d: (4, 4) desired pose of {6} in {0}.
        V_d: (6,) desired velocity [v; w] in {0} (m/s, rad/s).
        kp:  gain (1/s).

    Returns:
        (6,) joint velocities (rad/s). The error is pose_error(), which is
        provided.
    """
    J = jacobian(q)                                
    T_c = forward_kinematics(q)                   
    e = pose_error(T_c, T_d)                          # erro: onde devia estar - onde está
    V_d = np.asarray(V_d, dtype=float)

    return np.linalg.solve(J, V_d + kp * e)


# =============================================================================
# Part B - the node
# =============================================================================
class VelocityNode(Node):
    """Moves the end-effector along a circle by velocity control.

    ROS parameters (name, default):
        circle      'C1'        a circle of config/lw3_circles.yaml (load_circle())
        center      [0, 0, 0]   centre (m) of a circle of the group's own; used,
        radius      0.0         with radius (m), when radius > 0
        alpha_dot   pi/2        rad/s
        law         'closed'    'open' or 'closed'
        kp          KP          1/s
        dt          DT          s, the control period
        laps        3
        qdot_max    QDOT_MAX    rad/s
        sigma_min   SIGMA_MIN
        start_time  5.0         s, duration of the motion to the start of the circle

    Subscribes   /joint_states         sensor_msgs/JointState (joints picked by name)
    Publishes    TRAJECTORY_TOPIC      trajectory_msgs/JointTrajectory
                 /lite6_vel/reference  geometry_msgs/PoseStamped, frame BASE_FRAME
                 /lite6_vel/status     std_msgs/String, durability TRANSIENT_LOCAL

    Behaviour, with every time taken from the node's clock:
        1. When the first joint angles are received, it selects, with the
           group's Labwork 2 functions, the solution for the start of the
           circle (t = 0) nearest to the current angles, sends it as a
           trajectory of one point reached in start_time, and publishes the
           status 'moving_to_start'. With no executable solution it publishes
           'unreachable' and does nothing more.
        2. Once start_time has elapsed and every joint is within 1e-2 rad of
           that solution, it publishes 'running'; t = 0 is that instant.
        3. Every dt seconds, with q the latest angles received on
           /joint_states: it publishes T_d(t) on /lite6_vel/reference;
           if the smallest singular value of jacobian(q) is below sigma_min it
           publishes 'singular' and stops; it computes the joint velocities
           dq with the law chosen; if any |dq_i| exceeds qdot_max it publishes
           'too_fast' and stops; otherwise it sends q + dt * dq as a trajectory
           of one point reached in dt.
        4. After laps full turns of the circle it publishes 'done' and stops.
    Stopping means sending nothing more: the controller holds the last target.
    """

    def __init__(self):
        super().__init__('vel_node')

        # ---------------------------------------------------------------
        # 1) Parâmetros (o que se escreve com -p na linha de comando)
        # ---------------------------------------------------------------
        self.declare_parameter('circle', 'C1')
        self.declare_parameter('center', [0.0, 0.0, 0.0])
        self.declare_parameter('radius', 0.0)
        self.declare_parameter('alpha_dot', math.pi / 2)
        self.declare_parameter('law', 'closed')
        self.declare_parameter('kp', float(KP))
        self.declare_parameter('dt', float(DT))
        self.declare_parameter('laps', 3)
        self.declare_parameter('qdot_max', float(QDOT_MAX))
        self.declare_parameter('sigma_min', float(SIGMA_MIN))
        self.declare_parameter('start_time', 5.0)

        par = lambda name: self.get_parameter(name).value
        radius = float(par('radius'))
        if radius > 0.0:                                # circunferência do grupo
            self.c = np.asarray(par('center'), dtype=float)
            self.r = radius
        else:                                           # C1, C2 ou C3 do yaml
            self.c, self.r = load_circle(par('circle'))
        self.alpha_dot = float(par('alpha_dot'))
        self.law = str(par('law'))
        self.kp = float(par('kp'))
        self.dt = float(par('dt'))
        self.laps = int(par('laps'))
        self.qdot_max = float(par('qdot_max'))
        self.sigma_min = float(par('sigma_min'))
        self.start_time = float(par('start_time'))
        if self.law not in ('open', 'closed','ik'):  # foi necessario adicionar ik
            raise ValueError(f"law must be 'open' or 'closed', not {self.law!r}")

        # duração total: laps voltas, cada uma com 2*pi / alpha_dot segundos
        self.t_total = self.laps * 2.0 * math.pi / self.alpha_dot

        # ---------------------------------------------------------------
        # 2) Estado interno
        # ---------------------------------------------------------------
        self.q = None             # últimos ângulos recebidos em /joint_states
        self.state = 'waiting'    # waiting -> moving_to_start -> running -> parado
        self.q_start = None       # solução da IK para o ponto inicial (t = 0)
        self.t_sent = None        # instante em que se mandou ir para o início (s)
        self.t0 = None            # instante em que começou o 'running' (s)

        # ---------------------------------------------------------------
        # 3) Tópicos: 1 subscritor, 3 publicadores
        # ---------------------------------------------------------------
        self.create_subscription(JointState, '/joint_states', self.on_joint_state, 10)
        self.pub_traj = self.create_publisher(JointTrajectory, TRAJECTORY_TOPIC, 10)
        self.pub_ref = self.create_publisher(PoseStamped, '/lite6_vel/reference', 10)
        status_qos = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_status = self.create_publisher(String, '/lite6_vel/status', status_qos)

        # ---------------------------------------------------------------
        # 4) Timer: chama self.on_timer a cada dt segundos (relógio do nó)
        # ---------------------------------------------------------------
        self.timer = self.create_timer(self.dt, self.on_timer)

        self.get_logger().info(
            f'circle c={self.c.tolist()} r={self.r} | law={self.law} kp={self.kp} '
            f'dt={self.dt} laps={self.laps} qdot_max={self.qdot_max} '
            f'sigma_min={self.sigma_min}')

    # =================================================================
    # Callbacks
    # =================================================================
    def on_joint_state(self, msg):
        """Guarda os últimos ângulos, escolhidos pelo NOME (a ordem pode variar)."""
        angles = dict(zip(msg.name, msg.position))
        if all(name in angles for name in JOINT_NAMES):
            self.q = np.array([angles[name] for name in JOINT_NAMES], dtype=float)

    def on_timer(self):
        """Corre a cada dt: faz a fase em que o nó estiver."""
        if self.q is None:                              # ainda não sabemos onde está o robô
            return
        now = self.now()

        # ---------- Fase 1: ir para o início da circunferência ----------
        if self.state == 'waiting':
            T_0, _ = circle_reference(0.0, self.c, self.r, self.alpha_dot)
            self.q_start = select_solution(inverse_kinematics(T_0), self.q)
            if self.q_start is None:
                self.stop('unreachable')
                return
            self.send_target(self.q_start, self.start_time)
            self.t_sent = now
            self.state = 'moving_to_start'
            self.publish_status('moving_to_start')
            return

        # ---------- Fase 2: esperar que chegue ----------
        if self.state == 'moving_to_start':
            elapsed = now - self.t_sent
            close = np.max(np.abs(self.q - self.q_start)) < 1e-2
            if elapsed >= self.start_time and close:
                self.t0 = now                           # t = 0 da circunferência
                self.state = 'running'
                self.publish_status('running')
            return

        # ---------- Fase 3: ciclo de controlo ----------
        if self.state == 'running':
            t = now - self.t0

            # Fase 4: terminou as voltas?
            if t >= self.t_total:
                self.stop('done')
                return

            q = self.q.copy()                           # q_k: últimos ângulos medidos
            T_d, V_d = circle_reference(t, self.c, self.r, self.alpha_dot)
            self.publish_reference(T_d)

            # segurança 1: perto de uma singularidade?
            sigma = np.linalg.svd(jacobian(q), compute_uv=False).min()
            if sigma < self.sigma_min:
                self.get_logger().warn(f'sigma(J) = {sigma:.4f} < {self.sigma_min} at t = {t:.3f} s')
                self.stop('singular')
                return

            if self.law == 'open':
                dq = open_loop_step(q, V_d)
            elif self.law == 'closed':
                dq = closed_loop_step(q, T_d, V_d, self.kp)
            else:
                # E.3: em vez da lei de velocidade, a solução da IK para T_d(t_k)
                q_ik = select_solution(inverse_kinematics(T_d), q)
                if q_ik is None:
                    self.stop('unreachable')
                    return
                dq = (q_ik - q) / self.dt       # velocidade implícita: de q a q_ik em dt

            # segurança 2: velocidade de junta excessiva?
            if np.max(np.abs(dq)) > self.qdot_max:
                self.get_logger().warn(
                    f'max |dq| = {np.max(np.abs(dq)):.3f} rad/s > {self.qdot_max} at t = {t:.3f} s')
                self.stop('too_fast')
                return

            # atuar: alvo q + dt*dq, a atingir em dt
            self.send_target(q + self.dt * dq, self.dt)

    # =================================================================
    # Auxiliares
    # =================================================================
    def now(self) -> float:
        """Tempo atual do relógio do nó, em segundos (simulado com use_sim_time)."""
        return self.get_clock().now().nanoseconds * 1e-9

    def stop(self, status):
        """Publica o estado final e deixa de enviar alvos (desliga o timer)."""
        self.state = status
        self.publish_status(status)
        self.timer.cancel()
        self.get_logger().info(f'stopped: {status}')

    def publish_status(self, text):
        msg = String()
        msg.data = text
        self.pub_status.publish(msg)
        self.get_logger().info(f'status: {text}')

    def send_target(self, q_target, duration):
        """Envia um JointTrajectory com UM ponto, q_target, a atingir em `duration` s."""
        point = JointTrajectoryPoint()
        point.positions = [float(v) for v in q_target]
        sec = int(duration)
        point.time_from_start = Duration(sec=sec, nanosec=int(round((duration - sec) * 1e9)))
        traj = JointTrajectory()
        traj.joint_names = list(JOINT_NAMES)
        traj.points = [point]                           # stamp a zero = executar já
        self.pub_traj.publish(traj)

    def publish_reference(self, T_d):
        """Publica T_d como PoseStamped em BASE_FRAME (posição + quaternião)."""
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = BASE_FRAME
        msg.pose.position.x = float(T_d[0, 3])
        msg.pose.position.y = float(T_d[1, 3])
        msg.pose.position.z = float(T_d[2, 3])
        qx, qy, qz, qw = self.quaternion(T_d[:3, :3])
        msg.pose.orientation.x = qx
        msg.pose.orientation.y = qy
        msg.pose.orientation.z = qz
        msg.pose.orientation.w = qw
        self.pub_ref.publish(msg)

    @staticmethod
    def quaternion(R):
        """Quaternião (x, y, z, w) de uma matriz de rotação 3x3 (só numpy/math)."""
        R = np.asarray(R, dtype=float)
        tr = R[0, 0] + R[1, 1] + R[2, 2]
        if tr > 0.0:
            s = 2.0 * math.sqrt(tr + 1.0)
            w, x = 0.25 * s, (R[2, 1] - R[1, 2]) / s
            y, z = (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            w, x = (R[2, 1] - R[1, 2]) / s, 0.25 * s
            y, z = (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            w, x = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s
            y, z = 0.25 * s, (R[1, 2] + R[2, 1]) / s
        else:
            s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            w, x = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s
            y, z = (R[1, 2] + R[2, 1]) / s, 0.25 * s
        return float(x), float(y), float(z), float(w)



def main(args=None):
    """PROVIDED. Entry point of ``ros2 run lite6_velocity vel_node``."""
    if rclpy is None:
        raise RuntimeError('ROS 2 (rclpy) is not available')
    rclpy.init(args=args)
    node = VelocityNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
