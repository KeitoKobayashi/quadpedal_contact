import time
import math
import threading
import numpy as np
import torch
import os
import argparse
import csv
import yaml
import sys
import select
import tty
import termios

from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowState_
from unitree_sdk2py.utils.crc import CRC
from unitree_sdk2py.utils.thread import RecurrentThread

from actor_model import ActorModel

csv_file_name = "test.csv"

# pygameオプション
try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False
    print("pygame not found. Using basic keyboard input (headless).")

def load_yaml(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def convert_motorids(ids_map, values, w2w):
    """
    ids_map: list or dict
      - listの場合: RL順 -> motor_id の対応 [motor_id0, motor_id1, ...]
      - dict の場合: {motor_id: rl_idx}
    values: RL順 or motor順の配列
    w2w: "m2i" または "i2m"
    """
    converted_values = [0.0] * len(values)
    if w2w == "m2i":
        # motor順 -> RL順
        if isinstance(ids_map, dict):
            for motor_id, rl_idx in ids_map.items():
                converted_values[rl_idx] = values[motor_id]
        else:
            # list の場合: ids_map[rl_idx] = motor_id
            for rl_idx, motor_id in enumerate(ids_map):
                converted_values[rl_idx] = values[motor_id]
    elif w2w == "i2m":
        # RL順 -> motor順
        if isinstance(ids_map, dict):
            # dict は {motor_id: rl_idx}
            for motor_id, rl_idx in ids_map.items():
                converted_values[motor_id] = values[rl_idx]
        else:
            # list は ids_map[rl_idx] = motor_id
            for rl_idx, motor_id in enumerate(ids_map):
                converted_values[motor_id] = values[rl_idx]
    else:
        raise ValueError("w2w must be 'm2i' or 'i2m'")
    return converted_values

class GamepadKeyboardHandler:
    """pygame使用版のキーボードハンドラー（ウィンドウにフォーカス必須）"""
    def __init__(self):
        if not PYGAME_AVAILABLE:
            raise ImportError("pygame is required for real-time key input")
        pygame.init()
        pygame.display.set_mode((320, 120))
        pygame.display.set_caption("Go2 Controller - Focus this window and hold keys")

        self.pressed_keys = set()
        self.running = True
        self.lock = threading.Lock()

        self.key_map = {
            pygame.K_w: 'w',
            pygame.K_s: 's',
            pygame.K_a: 'a',
            pygame.K_d: 'd',
            pygame.K_f: 'f',
            pygame.K_g: 'g',
            pygame.K_r: 'r',
            pygame.K_SPACE: 'space',
            pygame.K_ESCAPE: 'esc'
        }
        self.thread = threading.Thread(target=self._pygame_thread, daemon=True)
        self.thread.start()

    def _pygame_thread(self):
        clock = pygame.time.Clock()
        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                    break
                elif event.type == pygame.KEYDOWN:
                    if event.key in self.key_map:
                        key = self.key_map[event.key]
                        if key == 'esc':
                            self.running = False
                            break
                        with self.lock:
                            self.pressed_keys.add(key)
                elif event.type == pygame.KEYUP:
                    if event.key in self.key_map:
                        key = self.key_map[event.key]
                        with self.lock:
                            if key in self.pressed_keys:
                                self.pressed_keys.remove(key)
            clock.tick(120)

    def get_pressed_keys(self):
        with self.lock:
            return self.pressed_keys.copy()

    def is_key_pressed(self, key):
        with self.lock:
            return key in self.pressed_keys

    def cleanup(self):
        self.running = False
        if PYGAME_AVAILABLE:
            pygame.quit()

class KeyboardHandler:
    """
    ヘッドレス/ターミナル用のキーハンドラ。
    “長押し”を安定させるため、最後に見えた時刻で押下状態を保持する。
    """
    def __init__(self):
        self.running = True
        self.lock = threading.Lock()
        self.key_last_seen = {}   # {key: last_seen_time}
        self.hold_timeout = 0.25  # この秒数以内に再入力があれば押下扱い

        self.old_settings = termios.tcgetattr(sys.stdin)
        tty.setraw(sys.stdin.fileno())
        self.thread = threading.Thread(target=self._linux_key_thread, daemon=True)
        self.thread.start()

    def _linux_key_thread(self):
        while self.running:
            if select.select([sys.stdin], [], [], 0.01)[0]:
                key = sys.stdin.read(1).lower()
                if key and ord(key) == 27:  # ESC
                    self.running = False
                    break
                now = time.time()
                with self.lock:
                    self.key_last_seen[key] = now
            time.sleep(0.005)

    def get_pressed_keys(self):
        now = time.time()
        with self.lock:
            alive = {k: t for k, t in self.key_last_seen.items() if now - t <= self.hold_timeout}
            self.key_last_seen = alive
            return set(alive.keys())

    def is_key_pressed(self, key):
        now = time.time()
        with self.lock:
            t = self.key_last_seen.get(key, 0.0)
            return (now - t) <= self.hold_timeout

    def cleanup(self):
        self.running = False
        try:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.old_settings)
        except Exception:
            pass

class Go2SdkRLController:
    def __init__(self, model_path="", domain_id=1, interface="lo", yamldir="", state=""):
        # init SDK
        ChannelFactoryInitialize(domain_id, interface)
        deploy_yaml_file = os.path.join(yamldir, "deploy.yaml")
        agent_yaml_file  = os.path.join(yamldir, "agent.yaml")
        env_yaml_file    = os.path.join(yamldir, "env.yaml")

        deploy_config = load_yaml(deploy_yaml_file)
        agent_config  = load_yaml(agent_yaml_file)
        # env_config    = load_yaml(env_yaml_file)  # 必要なら使用

        # acquire params from yaml files
        self.joint_ids_map = deploy_config['joint_ids_map']  # 例: [0,1,2,...] or {motor_id: rl_idx}
        self.stiffness = deploy_config['stiffness']
        self.damping = deploy_config['damping']
        self.default_joint_pos = deploy_config['default_joint_pos']  # RL順
        # FIX: i2m（RL順 -> motor順）
        self.default_joint_pos_m = convert_motorids(self.joint_ids_map, self.default_joint_pos, "i2m")
        self.stiffness_motor_order = convert_motorids(self.joint_ids_map, self.stiffness, "i2m")
        self.damping_motor_order = convert_motorids(self.joint_ids_map, self.damping, "i2m")

        self.action_scales = deploy_config['actions']['JointPositionAction']['scale']
        self.action_offsets = deploy_config['actions']['JointPositionAction']['offset']
        self.base_ang_vel_scales = deploy_config['observations']['base_ang_vel']['scale']
        self.projected_gravity_scales = deploy_config['observations']['projected_gravity']['scale']
        self.velocity_commands_scales = deploy_config['observations']['velocity_commands']['scale']
        self.joint_pos_rel_scales = deploy_config['observations']['joint_pos_rel']['scale']
        self.joint_vel_rel_scales = deploy_config['observations']['joint_vel_rel']['scale']
        self.last_action_scales = deploy_config['observations']['last_action']['scale']

        self.actor_hidden_layers = agent_config['policy']['actor_hidden_dims']
        self.critic_hidden_layers = agent_config['policy']['critic_hidden_dims']

        # self.obs_history_length = env_config['observations']['policy']['history_length']
        self.obs_history_length = 5
        # control / inference frequency
        self.control_frequency = 200  # Hz
        self.inference_frequency = 50  # Hz

        # robot state
        self.low_cmd = unitree_go_msg_dds__LowCmd_()
        self.low_state = None

        # threads & sync
        self.lowCmdWriteThreadPtr = None
        self.rlInferenceThreadPtr = None
        self.keyUpdateThreadPtr = None
        self.rl_action_lock = threading.Lock()

        self.act_size = 12
        self.actor_obs_size = 225
        self.critic_obs_size = 225
        self.target_pos = np.zeros(self.act_size)
        self.scaled_action = np.zeros(self.act_size)

        self.buf_base_ang = np.zeros((self.obs_history_length, 3), dtype=np.float32)
        self.buf_gravity  = np.zeros((self.obs_history_length, 3), dtype=np.float32)
        self.buf_cmd      = np.zeros((self.obs_history_length, 3), dtype=np.float32)
        self.buf_q_rel    = np.zeros((self.obs_history_length, self.act_size), dtype=np.float32)
        self.buf_dq_rel   = np.zeros((self.obs_history_length, self.act_size), dtype=np.float32)
        self.buf_last_act = np.zeros((self.obs_history_length, self.act_size), dtype=np.float32)

        self.crc = CRC()
        self.current_rl_action = np.zeros(self.act_size, dtype=np.float32)

        self.firstRun = True
        if state.lower() == "standing":
            self.standing = True
            self.sitting = False
        elif state.lower() == "sitting":
            self.standing = False
            self.sitting = True

        self.startPos =[0.0] * self.act_size

        # RL model
        self.rl_mode = False
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy_model = None
        self.model_path = model_path

        print(f"Using device: {self.device}")
        print(f"Looking for model file: {self.model_path}")
        print(f"Motor control frequency: {self.control_frequency} Hz")
        print(f"Inference frequency: {self.inference_frequency} Hz")
        print(f"default_joint_pos (RL order): {self.default_joint_pos}")



        # try load once if file exists
        try:
            if os.path.exists(self.model_path):
                print(f"Model file exists: {self.model_path}")
                self.init_policy_model()
                print(f"Successfully loaded policy model from {self.model_path}")
            else:
                print(f"Model file not found: {self.model_path}")
                print("Press 'R' to try loading when enabling RL mode.")
        except Exception as e:
            print(f"Failed to load policy model: {e}")
            print("You can press 'R' to retry later.")

        # velocity command (vx, vy, yawrate) ※ここではvx, vyのみ使用
        self.velocity_commands = np.zeros(3, dtype=np.float32)
        self.max_velocity = 0.5

        self.prev_action = np.zeros(self.act_size, dtype=np.float32)
        self.running = True

        # observation history for policy
        self.single_obs_size = 9 + self.act_size * 3  # base_ang_vel(3) + gravity(3) + velocity_commands(3) + joint_pos_rel(29) + joint_vel_rel(29) + last_action(29)
        self.obs_history = np.zeros((self.obs_history_length, self.single_obs_size), dtype=np.float32)
        self.obs_history_lock = threading.Lock()

        # keyboard
        self.keyboard_handler = None
        self._prev_pressed_keys = set()

    def init_policy_model(self):
        """ initialize model """
        self.policy_model = ActorModel(
            actor_obs_size=self.actor_obs_size,
            critic_obs_size=self.critic_obs_size,
            act_size=self.act_size,
            actor_hidden_layers=self.actor_hidden_layers,
            critic_hidden_layers=self.critic_hidden_layers
        ).to(self.device)

        checkpoint = torch.load(self.model_path, map_location=self.device)
        print("Checkpoint keys:", checkpoint.keys() if isinstance(checkpoint, dict) else "not a dict")

        if isinstance(checkpoint, dict):
            if "model_state_dict" in checkpoint:
                self.policy_model.load_state_dict(checkpoint["model_state_dict"])
                print("Loaded model from checkpoint format (contains model_state_dict).")
            else:
                self.policy_model.load_state_dict(checkpoint)
                print("Loaded model from raw state_dict.")
        else:
            raise ValueError("Unknown model format")

        self.policy_model.eval()
        print("Model set to eval().")

    # initialize communication
    def Init(self):
        self.InitLowCmd()
        self.lowcmd_publisher = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.lowcmd_publisher.Init()
        self.lowstate_subscriber = ChannelSubscriber("rt/lowstate", LowState_)
        self.lowstate_subscriber.Init(self.LowStateMessageHandler, 10)
        print("SDK communication initialized - connected to MuJoCo sim")

    def InitLowCmd(self):
        self.low_cmd.head[0] = 0xFE
        self.low_cmd.head[1] = 0xEF
        self.low_cmd.level_flag = 0xFF
        self.low_cmd.gpio = 0
        for i in range(20):
            self.low_cmd.motor_cmd[i].mode = 0x01
            self.low_cmd.motor_cmd[i].q = 0
            self.low_cmd.motor_cmd[i].dq = 0
            self.low_cmd.motor_cmd[i].kp = 0
            self.low_cmd.motor_cmd[i].kd = 0
            self.low_cmd.motor_cmd[i].tau = 0

    # start control threads
    def Start(self):
        # 少し待ってからバッファを初期化
        import time
        time.sleep(0.1)  # low_stateが更新されるまで待機
        self.init_observation_buffers()
        
        self.lowCmdWriteThreadPtr = RecurrentThread(
            interval=1/self.control_frequency, target=self.LowCmdWrite, name="writebasiccmd"
        )
        self.lowCmdWriteThreadPtr.Start()

        self.rlInferenceThreadPtr = RecurrentThread(
            interval=1/self.inference_frequency, target=self.RLInferenceUpdate, name="rlinference"
        )
        self.rlInferenceThreadPtr.Start()

        self.keyUpdateThreadPtr = RecurrentThread(
            interval=0.02, target=self.update_velocity_from_keys, name="keyupdate"  # 50Hz
        )
        self.keyUpdateThreadPtr.Start()

        print("Control threads started.")

    def LowStateMessageHandler(self, msg: LowState_):
        self.low_state = msg
        if self.firstRun and self.low_state is not None:
            for i in range(self.act_size):
                self.startPos[i] = self.low_state.motor_state[i].q
                # print(self.startPos)
            # self.firstRun = False
            

    def quaternion_multiply(self, q1, q2):
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2
        w = w1*w2 - x1*x2 - y1*y2 - z1*z2
        x = w1*x2 + x1*w2 + y1*z2 - z1*y2
        y = w1*y2 - x1*z2 + y1*w2 + z1*x2
        z = w1*z2 + x1*y2 - y1*x2 + z1*w2
        return np.array([w, x, y, z])

    def quaternion_rotate(self, vector, quaternion):
        q = np.array(quaternion)
        v = np.array([0.0, vector[0], vector[1], vector[2]])
        q_conj = np.array([q[0], -q[1], -q[2], -q[3]])
        temp = self.quaternion_multiply(q, v)
        result = self.quaternion_multiply(temp, q_conj)
        return result[1:4]

    def rotate_world_to_body(self, v, q):
        w,x,y,z = q
        q_conj = np.array([w, -x, -y, -z], dtype=np.float32)
        vq = np.array([0.0, *v], dtype=np.float32)
        tmp = self.quaternion_multiply(q_conj, vq)
        res = self.quaternion_multiply(tmp, q)
        return res[1:4]

    def _roll(self, buf, newrow):
        buf[:-1] = buf[1:]
        buf[-1]  = newrow

    def init_observation_buffers(self):
        """観測バッファを現在の状態で初期化"""
        if self.low_state is None:
            print("Warning: Cannot initialize buffers - no low_state available")
            return
        
        print("Initializing observation buffers with current robot state...")
        
        # 現在の観測値を計算
        quaternion = np.array([
            self.low_state.imu_state.quaternion[0],
            self.low_state.imu_state.quaternion[1],
            self.low_state.imu_state.quaternion[2],
            self.low_state.imu_state.quaternion[3]
        ])
        
        # 各観測要素を現在の値で計算
        current_ang_vel = self.rotate_world_to_body(
            np.array(self.low_state.imu_state.gyroscope), quaternion
        ) * np.array(self.base_ang_vel_scales, dtype=np.float32)
        
        current_gravity = self.rotate_world_to_body([0, 0, -1], quaternion) * \
                         np.array(self.projected_gravity_scales, dtype=np.float32)
        
        current_vel_cmd = self.velocity_commands * np.array(self.velocity_commands_scales, dtype=np.float32)
        
        # 関節位置（相対）
        current_joint_pos = np.zeros(self.act_size, dtype=np.float32)
        for m_idx, i_idx in enumerate(self.joint_ids_map):
            current_joint_pos[m_idx] = (self.low_state.motor_state[i_idx].q - 
                                      self.default_joint_pos[m_idx]) * self.joint_pos_rel_scales[m_idx]
        
        # 関節速度
        current_joint_vel = np.zeros(self.act_size, dtype=np.float32) 
        for m_idx, i_idx in enumerate(self.joint_ids_map):
            current_joint_vel[m_idx] = self.low_state.motor_state[i_idx].dq * self.joint_vel_rel_scales[m_idx]
        
        # 最後のアクション（初期は0でも良い、または初期姿勢への指令値）
        current_last_action = np.zeros(self.act_size, dtype=np.float32)
        
        # 全ての履歴を現在の値で初期化
        for i in range(self.obs_history_length):
            self.buf_base_ang[i] = current_ang_vel
            self.buf_gravity[i] = current_gravity
            self.buf_cmd[i] = current_vel_cmd
            self.buf_q_rel[i] = current_joint_pos
            self.buf_dq_rel[i] = current_joint_vel
            self.buf_last_act[i] = current_last_action
        
        print("Observation buffers initialized successfully")
        print(f"  Angular velocity: {current_ang_vel[:3]}")
        print(f"  Gravity: {current_gravity}")
        print(f"  Joint pos (first 5): {current_joint_pos[:5]}")

    def get_observation(self):
        if self.low_state is None:
            return np.zeros(self.actor_obs_size, dtype=np.float32)

        quaternion = np.array([
            self.low_state.imu_state.quaternion[0],
            self.low_state.imu_state.quaternion[1],
            self.low_state.imu_state.quaternion[2],
            self.low_state.imu_state.quaternion[3]
        ])
        q = self.low_state.imu_state.quaternion
        g = self.quaternion_rotate([0,0,-1], q)
        # print("gravity:", g)
        # 現在の単一観測値を計算
        single_obs = np.zeros(self.single_obs_size, dtype=np.float32)

        # 0:3 angular velocity (rotated)
        # ang_vel = np.array(self.low_state.imu_state.gyroscope, dtype=np.float32)
        ang_vel = self.rotate_world_to_body(self.low_state.imu_state.gyroscope, quaternion)
        single_obs[0] = ang_vel[0] * self.base_ang_vel_scales[0]
        single_obs[1] = ang_vel[1] * self.base_ang_vel_scales[1]
        single_obs[2] = ang_vel[2] * self.base_ang_vel_scales[2]

        # 3:6 gravity vector (rotate [0,0,-1])
        gravity = self.rotate_world_to_body([0, 0, -1], quaternion)
        single_obs[3] = gravity[0] * self.projected_gravity_scales[0]
        single_obs[4] = gravity[1] * self.projected_gravity_scales[1]
        single_obs[5] = gravity[2] * self.projected_gravity_scales[2]

        # 6:9 velocity commands (scaled)
        single_obs[6] = self.velocity_commands[0] * self.velocity_commands_scales[0]
        single_obs[7] = self.velocity_commands[1] * self.velocity_commands_scales[1]
        single_obs[8] = self.velocity_commands[2] * self.velocity_commands_scales[2]

        # 9:38 joint positions (relative to default), RL順で格納する
        # joint_ids_map は RL順 -> motor_id の対応と仮定
        for m_idx, i_idx in enumerate(self.joint_ids_map):
            single_obs[9 + m_idx] = (self.low_state.motor_state[i_idx].q - self.default_joint_pos[m_idx]) * self.joint_pos_rel_scales[m_idx]

        # 38:67 joint velocities
        for m_idx, i_idx in enumerate(self.joint_ids_map):
            single_obs[9 + self.act_size + m_idx] = self.low_state.motor_state[i_idx].dq * self.joint_vel_rel_scales[m_idx]

        # 67:96 last action
        single_obs[9 + self.act_size * 2 : 9 + self.act_size * 3] = self.prev_action * self.last_action_scales

        self._roll(self.buf_base_ang, single_obs[0:3])
        self._roll(self.buf_gravity , single_obs[3:6])
        self._roll(self.buf_cmd     , single_obs[6:9])
        self._roll(self.buf_q_rel   , single_obs[9:9+self.act_size])
        self._roll(self.buf_dq_rel  , single_obs[9+self.act_size:9+2*self.act_size])
        self._roll(self.buf_last_act, single_obs[9+2*self.act_size:9+3*self.act_size])

        obs = np.concatenate([
            self.buf_base_ang.reshape(-1),
            self.buf_gravity.reshape(-1),
            self.buf_cmd.reshape(-1),
            self.buf_q_rel.reshape(-1),
            self.buf_dq_rel.reshape(-1),
            self.buf_last_act.reshape(-1),
        ], axis=0).astype(np.float32)
        # print(obs)

        # with self.obs_history_lock:
        #     # 履歴をシフト（古いデータを削除、新しいデータを追加）
        #     self.obs_history[:-1] = self.obs_history[1:]
        #     self.obs_history[-1] = single_obs

        #     obs = self.obs_history.flatten()
            # print(obs)

        return obs

    def update_velocity_from_keys(self):
        if not self.keyboard_handler:
            return

        pressed_keys = self.keyboard_handler.get_pressed_keys()

        new_velocity = np.zeros(3, dtype=np.float32)
        if 'w' in pressed_keys:
            new_velocity[0] += self.max_velocity
        if 's' in pressed_keys:
            new_velocity[0] -= self.max_velocity
        if 'd' in pressed_keys:
            new_velocity[1] -= self.max_velocity
        if 'a' in pressed_keys:
            new_velocity[1] += self.max_velocity
        if 'f' in pressed_keys:
            new_velocity[2] += self.max_velocity
        if 'g' in pressed_keys:
            new_velocity[2] -= self.max_velocity    
        self.velocity_commands = new_velocity

        # RLトグル（新規押下）
        if 'r' in pressed_keys and 'r' not in self._prev_pressed_keys:
            self.toggle_rl_mode()

        # 非RLモードで速度入力がある場合は注意喚起
        if np.any(new_velocity != 0) and not self.rl_mode:
            print("[INFO] Velocity inputs are ignored unless RL mode is ON (press 'R').")

        self._prev_pressed_keys = pressed_keys

    def rl_inference(self):
        try:
            obs = self.get_observation()
            import csv

            with open(csv_file_name, 'a') as f:
                writer = csv.writer(f)
                writer.writerow(obs)

            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=self.device)

            with torch.no_grad():
                if hasattr(self.policy_model, 'get_action'):
                    action_tensor = self.policy_model.get_action(obs_tensor)
        
                else:
                    action_tensor = self.policy_model(obs_tensor)

                action = action_tensor.detach().cpu().numpy()

            self.prev_action = action
            # print(action)

            return action

        except Exception as e:
            print(f"Error in RL inference: {e}")
            return np.zeros(self.act_size, dtype=np.float32)

    def RLInferenceUpdate(self):
        if not self.rl_mode or self.policy_model is None:
            # RL無効時はゼロで更新（安全側）
            with self.rl_action_lock:
                self.current_rl_action = np.zeros(self.act_size, dtype=np.float32)
            return

        rl_action = self.rl_inference()
        with self.rl_action_lock:
            self.current_rl_action = rl_action

    def LowCmdWrite(self):
        # print(f"standing:{self.standing}")
        if self.firstRun:
            if not self.standing and self.sitting:

                running_time = 0
                dt = 0.002
                while running_time < 3.0:
                    step_start = time.perf_counter()

                    running_time += dt
                        
                    # Total time for standing up or standing down is about 1.2s
                    phase = np.tanh(running_time / 1.2)
                    for i in range(self.act_size):
                        self.low_cmd.motor_cmd[i].q = phase * self.default_joint_pos_m[i] + (1 - phase) * self.startPos[i]
                        self.low_cmd.motor_cmd[i].kp = phase * 50.0 + (1 - phase) * 20.0
                        self.low_cmd.motor_cmd[i].dq = 0.0
                        self.low_cmd.motor_cmd[i].kd = 3.5
                        self.low_cmd.motor_cmd[i].tau = 0.0
                    print(running_time)
                    self.low_cmd.crc = self.crc.Crc(self.low_cmd)
                    self.lowcmd_publisher.Write(self.low_cmd)  

                # else:
                self.standing = True
                self.sitting = False
                self.firstRun = False
                print("Standing position reached! Ready for commands...")

            else:
                self.firstRun = False

        else:
            if self.rl_mode:
                with self.rl_action_lock:
                    rl_action = self.current_rl_action.copy()

                # RL出力を motor順に適用（rl_actionはRL順）
                # default_joint_pos（RL順） + rl_action（RL順） → motor順へ
                target_rl = self.action_offsets + rl_action * self.action_scales
                target_motor_order = convert_motorids(self.joint_ids_map, target_rl, "i2m")


                for motor_id in range(self.act_size):
                    self.low_cmd.motor_cmd[motor_id].q  = target_motor_order[motor_id]
                    self.low_cmd.motor_cmd[motor_id].dq = 0
                    self.low_cmd.motor_cmd[motor_id].kp = self.stiffness_motor_order[motor_id]
                    self.low_cmd.motor_cmd[motor_id].kd = self.damping_motor_order[motor_id]
                    self.low_cmd.motor_cmd[motor_id].tau = 0
            else:
                # 既定姿勢維持（motor順）
                for motor_id in range(self.act_size):
                    self.low_cmd.motor_cmd[motor_id].q  = self.default_joint_pos_m[motor_id]
                    self.low_cmd.motor_cmd[motor_id].dq = 0
                    self.low_cmd.motor_cmd[motor_id].kp = self.stiffness_motor_order[motor_id]
                    self.low_cmd.motor_cmd[motor_id].kd = self.damping_motor_order[motor_id]
                    self.low_cmd.motor_cmd[motor_id].tau = 0
                # print("Keep default joint position")

        self.low_cmd.crc = self.crc.Crc(self.low_cmd)
        self.lowcmd_publisher.Write(self.low_cmd)

    def toggle_rl_mode(self):
        if not self.rl_mode:
            # ONにする前にモデル読み込み確認/トライ
            if self.policy_model is None:
                print("Trying to load policy model...")
                try:
                    self.init_policy_model()
                    print("Successfully loaded policy model.")
                except Exception as e:
                    print(f"Failed to load policy model: {e}")
                    print("RL mode cannot be enabled without a model.")
                    return
        self.rl_mode = not self.rl_mode
        print(f"RL control mode: {'ON' if self.rl_mode else 'OFF'}")
        if self.rl_mode:
            print("W/A/S/D: hold to set velocity commands (vx, vy).")
            print("Make sure your policy uses velocity_commands in observation [6:9].")

        if not self.rl_mode:
            self.velocity_commands = np.zeros(3, dtype=np.float32)

    def cleanup(self):
        if self.lowCmdWriteThreadPtr is not None:
            self.lowCmdWriteThreadPtr.Stop()
        if self.rlInferenceThreadPtr is not None:
            self.rlInferenceThreadPtr.Stop()
        if self.keyUpdateThreadPtr is not None:
            self.keyUpdateThreadPtr.Stop()
        if self.keyboard_handler:
            self.keyboard_handler.cleanup()
        print("Cleanup complete.")

def main():
    parser = argparse.ArgumentParser(description='Run Go2 RL control with MuJoCo through SDK')
    parser.add_argument('--model', type=str, default='', help='Path to the RL model file')
    parser.add_argument('--domain', type=int, default=1, help='DDS domain ID (default: 1)')
    parser.add_argument('--interface', type=str, default='lo', help='Network interface (default: lo)')
    parser.add_argument('--yamldir', type=str, default='', help='Directory of yaml files')
    parser.add_argument('--state', type=str, default='', help='state of robots (standing/sitting)')
    args = parser.parse_args()

    print("Go2 SDK RL Controller - Real-time Key Control")
    print("--------------------------------------------")
    print(f"Model path: {args.model}")
    print(f"Domain ID: {args.domain}")
    print(f"Interface: {args.interface}")
    print(f"yaml-dir: {args.yamldir}")
    print(f"State: {args.state}")

    controller = Go2SdkRLController(
        model_path=args.model,
        domain_id=args.domain,
        interface=args.interface,
        yamldir=args.yamldir,
        state=args.state
    )

    try:
        print("\nInitializing keyboard handler...")
        if PYGAME_AVAILABLE:
            try:
                controller.keyboard_handler = GamepadKeyboardHandler()
                print("Real-time keyboard control ready! (pygame)")
                print("Controls: W/A/S/D (hold), R (toggle RL), ESC (quit)")
            except Exception as e:
                print(f"Failed to initialize pygame: {e}")
                print("Falling back to headless keyboard input.")
                controller.keyboard_handler = KeyboardHandler()
                print("Controls: W/A/S/D (hold), R (toggle RL), ESC (quit)")
        else:
            controller.keyboard_handler = KeyboardHandler()
            print("Headless keyboard input ready.")
            print("Controls: W/A/S/D (hold), R (toggle RL), ESC (quit)")

        controller.Init()
        controller.Start()

        print("\nController started.")
        print("Press 'R' to enable RL mode, then hold W/A/S/D to send velocity commands.")
        print("If nothing moves: confirm LowState is streaming and the policy consumes velocity_commands.")

        while controller.running and controller.keyboard_handler.running:
            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\nInterrupted, stopping...")
        controller.running = False
    except Exception as e:
        print(f"Error during execution: {e}")
        import traceback
        traceback.print_exc()
    finally:
        controller.cleanup()
        print("Controller stopped.")

if __name__ == "__main__":
    main()
