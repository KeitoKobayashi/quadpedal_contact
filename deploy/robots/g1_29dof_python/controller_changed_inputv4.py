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
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
from unitree_sdk2py.utils.crc import CRC
from unitree_sdk2py.utils.thread import RecurrentThread

from actor_model import ActorModel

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
        pygame.display.set_caption("G1 Controller - Focus this window and hold keys")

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
    "長押し"を安定させるため、最後に見えた時刻で押下状態を保持する。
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

class G1SdkRLController:
    def __init__(self, model_path="", domain_id=1, interface="lo", yamldir="", state=""):
        # init SDK
        ChannelFactoryInitialize(domain_id, interface)
        deploy_yaml_file = os.path.join(yamldir, "deploy.yaml")
        agent_yaml_file  = os.path.join(yamldir, "agent.yaml")
        env_yaml_file    = os.path.join(yamldir, "env.yaml")

        deploy_config = load_yaml(deploy_yaml_file)
        agent_config  = load_yaml(agent_yaml_file)

        # acquire params from yaml files
        self.joint_ids_map = deploy_config['joint_ids_map']
        self.stiffness = deploy_config['stiffness']
        self.damping = deploy_config['damping']
        self.default_joint_pos = deploy_config['default_joint_pos']  # RL順
        
        # Motor順に変換
        self.default_joint_pos_m = convert_motorids(self.joint_ids_map, self.default_joint_pos, "i2m")
        self.stiffness_motor_order = convert_motorids(self.joint_ids_map, self.stiffness, "i2m")
        self.damping_motor_order = convert_motorids(self.joint_ids_map, self.damping, "i2m")

        # FIX: action_scalesとaction_offsetsを配列として保存
        self.action_scales = np.array(deploy_config['actions']['JointPositionAction']['scale'], dtype=np.float32)
        self.action_offsets = np.array(deploy_config['actions']['JointPositionAction']['offset'], dtype=np.float32)
        
        # 観測のスケール
        self.base_ang_vel_scales = np.array(deploy_config['observations']['base_ang_vel']['scale'], dtype=np.float32)
        self.projected_gravity_scales = np.array(deploy_config['observations']['projected_gravity']['scale'], dtype=np.float32)
        self.velocity_commands_scales = np.array(deploy_config['observations']['velocity_commands']['scale'], dtype=np.float32)
        self.joint_pos_rel_scales = np.array(deploy_config['observations']['joint_pos_rel']['scale'], dtype=np.float32)
        self.joint_vel_rel_scales = np.array(deploy_config['observations']['joint_vel_rel']['scale'], dtype=np.float32)
        self.last_action_scales = np.array(deploy_config['observations']['last_action']['scale'], dtype=np.float32)

        self.actor_hidden_layers = agent_config['policy']['actor_hidden_dims']
        self.critic_hidden_layers = agent_config['policy']['critic_hidden_dims']

        # 履歴長
        self.obs_history_length = 5

        # control / inference frequency
        self.control_frequency = 200  # Hz (物理シミュレーション)
        self.inference_frequency = 50  # Hz (ポリシー実行)

        # robot state
        self.low_cmd = unitree_hg_msg_dds__LowCmd_()
        self.low_state = None

        # threads & sync
        self.lowCmdWriteThreadPtr = None
        self.rlInferenceThreadPtr = None
        self.keyUpdateThreadPtr = None
        self.rl_action_lock = threading.Lock()

        self.act_size = 29
        self.actor_obs_size = 480  # (3+3+3+29+29+29) * 5
        self.critic_obs_size = 480

        # FIX: 履歴バッファを正しく初期化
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

        self.startPos = [0.0] * self.act_size

        # RL model
        self.rl_mode = False
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy_model = None
        self.model_path = model_path

        print(f"Using device: {self.device}")
        print(f"Looking for model file: {self.model_path}")
        print(f"Motor control frequency: {self.control_frequency} Hz")
        print(f"Inference frequency: {self.inference_frequency} Hz")
        print(f"Observation size: {self.actor_obs_size}")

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

        # velocity command
        self.velocity_commands = np.zeros(3, dtype=np.float32)
        self.max_velocity = 0.5  # FIX: deploy.yamlと一致させる
        
        # FIX: prev_actionは未スケールのアクション（ポリシー出力）を保存
        self.prev_action = np.zeros(self.act_size, dtype=np.float32)
        
        self.running = True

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

    def Init(self):
        self.InitLowCmd()
        self.lowcmd_publisher = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.lowcmd_publisher.Init()
        self.lowstate_subscriber = ChannelSubscriber("rt/lowstate", LowState_)
        self.lowstate_subscriber.Init(self.LowStateMessageHandler, 10)
        print("SDK communication initialized")

    def InitLowCmd(self):
        for i in range(35):
            self.low_cmd.motor_cmd[i].mode = 0x01
            self.low_cmd.motor_cmd[i].q = 0
            self.low_cmd.motor_cmd[i].dq = 0
            self.low_cmd.motor_cmd[i].kp = 0
            self.low_cmd.motor_cmd[i].kd = 0
            self.low_cmd.motor_cmd[i].tau = 0

    def Start(self):
        # 少し待ってからバッファを初期化
        time.sleep(0.1)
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
            interval=0.02, target=self.update_velocity_from_keys, name="keyupdate"
        )
        self.keyUpdateThreadPtr.Start()

        print("Control threads started.")

    def LowStateMessageHandler(self, msg: LowState_):
        self.low_state = msg
        if self.firstRun and self.low_state is not None:
            for i in range(self.act_size):
                self.startPos[i] = self.low_state.motor_state[i].q

    def quaternion_multiply(self, q1, q2):
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2
        w = w1*w2 - x1*x2 - y1*y2 - z1*z2
        x = w1*x2 + x1*w2 + y1*z2 - z1*y2
        y = w1*y2 - x1*z2 + y1*w2 + z1*x2
        z = w1*z2 + x1*y2 - y1*x2 + z1*w2
        return np.array([w, x, y, z])

    def rotate_world_to_body(self, v, q):
        """ワールド座標 -> ボディ座標への変換"""
        w, x, y, z = q
        q_conj = np.array([w, -x, -y, -z], dtype=np.float32)
        vq = np.array([0.0, *v], dtype=np.float32)
        tmp = self.quaternion_multiply(q_conj, vq)
        res = self.quaternion_multiply(tmp, q)
        return res[1:4]

    def _roll(self, buf, newrow):
        """履歴バッファを更新（oldest to newest順）"""
        buf[:-1] = buf[1:]
        buf[-1] = newrow

    def init_observation_buffers(self):
        """観測バッファを現在の状態で初期化"""
        if self.low_state is None:
            print("Warning: Cannot initialize buffers - no low_state available")
            return

        print("Initializing observation buffers with current robot state...")

        quaternion = np.array([
            self.low_state.imu_state.quaternion[0],
            self.low_state.imu_state.quaternion[1],
            self.low_state.imu_state.quaternion[2],
            self.low_state.imu_state.quaternion[3]
        ])

        # 現在の観測値を計算（スケーリング適用前）
        current_ang_vel = self.rotate_world_to_body(
            np.array(self.low_state.imu_state.gyroscope), quaternion
        )
        
        current_gravity = self.rotate_world_to_body([0, 0, -1], quaternion)
        
        current_vel_cmd = self.velocity_commands.copy()

        # 関節位置（相対）
        current_joint_pos = np.zeros(self.act_size, dtype=np.float32)
        for m_idx, i_idx in enumerate(self.joint_ids_map):
            current_joint_pos[m_idx] = self.low_state.motor_state[i_idx].q - self.default_joint_pos[m_idx]

        # 関節速度
        current_joint_vel = np.zeros(self.act_size, dtype=np.float32)
        for m_idx, i_idx in enumerate(self.joint_ids_map):
            current_joint_vel[m_idx] = self.low_state.motor_state[i_idx].dq

        # 最後のアクション（初期は0）
        current_last_action = np.zeros(self.act_size, dtype=np.float32)

        # 全ての履歴を現在の値で初期化（スケーリングは後で適用）
        for i in range(self.obs_history_length):
            self.buf_base_ang[i] = current_ang_vel
            self.buf_gravity[i] = current_gravity
            self.buf_cmd[i] = current_vel_cmd
            self.buf_q_rel[i] = current_joint_pos
            self.buf_dq_rel[i] = current_joint_vel
            self.buf_last_act[i] = current_last_action

        print("Observation buffers initialized successfully")
        print(f"  Angular velocity: {current_ang_vel}")
        print(f"  Gravity: {current_gravity}")
        print(f"  Joint pos (first 5): {current_joint_pos[:5]}")

    def get_observation(self):
        """
        観測を取得
        処理順序:
        1. 生データ取得
        2. スケーリング適用
        3. 履歴バッファに追加
        4. 履歴をフラット化して連結
        """
        if self.low_state is None:
            return np.zeros(self.actor_obs_size, dtype=np.float32)

        quaternion = np.array([
            self.low_state.imu_state.quaternion[0],
            self.low_state.imu_state.quaternion[1],
            self.low_state.imu_state.quaternion[2],
            self.low_state.imu_state.quaternion[3]
        ])

        # === 1. 生データ取得 ===
        ang_vel = self.rotate_world_to_body(
            np.array(self.low_state.imu_state.gyroscope), quaternion
        )
        
        gravity = self.rotate_world_to_body([0, 0, -1], quaternion)
        
        vel_cmd = self.velocity_commands.copy()

        # 関節位置（相対）- RL順
        joint_pos_rel = np.zeros(self.act_size, dtype=np.float32)
        for m_idx, i_idx in enumerate(self.joint_ids_map):
            joint_pos_rel[m_idx] = self.low_state.motor_state[i_idx].q - self.default_joint_pos[m_idx]

        # 関節速度 - RL順
        joint_vel = np.zeros(self.act_size, dtype=np.float32)
        for m_idx, i_idx in enumerate(self.joint_ids_map):
            joint_vel[m_idx] = self.low_state.motor_state[i_idx].dq

        # === 2. スケーリング適用 ===
        ang_vel_scaled = ang_vel * self.base_ang_vel_scales
        gravity_scaled = gravity * self.projected_gravity_scales
        vel_cmd_scaled = vel_cmd * self.velocity_commands_scales
        joint_pos_scaled = joint_pos_rel * self.joint_pos_rel_scales
        joint_vel_scaled = joint_vel * self.joint_vel_rel_scales
        last_action_scaled = self.prev_action * self.last_action_scales

        # === 3. 履歴バッファに追加（oldest to newest順） ===
        self._roll(self.buf_base_ang, ang_vel_scaled)
        self._roll(self.buf_gravity, gravity_scaled)
        self._roll(self.buf_cmd, vel_cmd_scaled)
        self._roll(self.buf_q_rel, joint_pos_scaled)
        self._roll(self.buf_dq_rel, joint_vel_scaled)
        self._roll(self.buf_last_act, last_action_scaled)

        # === 4. 履歴をフラット化して連結 ===
        # IsaacLabと同じ順序: base_ang_vel, gravity, vel_cmd, joint_pos, joint_vel, last_action
        obs = np.concatenate([
            self.buf_base_ang.reshape(-1),    # 15
            self.buf_gravity.reshape(-1),     # 15
            self.buf_cmd.reshape(-1),         # 15
            self.buf_q_rel.reshape(-1),       # 145
            self.buf_dq_rel.reshape(-1),      # 145
            self.buf_last_act.reshape(-1),    # 145
        ], axis=0).astype(np.float32)  # 合計480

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

        # RLトグル
        if 'r' in pressed_keys and 'r' not in self._prev_pressed_keys:
            self.toggle_rl_mode()

        if np.any(new_velocity != 0) and not self.rl_mode:
            print("[INFO] Velocity inputs are ignored unless RL mode is ON (press 'R').")

        self._prev_pressed_keys = pressed_keys

    def rl_inference(self):
        try:
            obs = self.get_observation()
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=self.device)

            with torch.no_grad():
                if hasattr(self.policy_model, 'get_action'):
                    action_tensor = self.policy_model.get_action(obs_tensor)
                else:
                    action_tensor = self.policy_model(obs_tensor)

                action = action_tensor.detach().cpu().numpy()

            # FIX: prev_actionは未スケールのアクション（ポリシーの生出力）
            self.prev_action = action.copy()
            
            return action

        except Exception as e:
            print(f"Error in RL inference: {e}")
            import traceback
            traceback.print_exc()
            return np.zeros(self.act_size, dtype=np.float32)

    def RLInferenceUpdate(self):
        if not self.rl_mode or self.policy_model is None:
            with self.rl_action_lock:
                self.current_rl_action = np.zeros(self.act_size, dtype=np.float32)
            return

        rl_action = self.rl_inference()
        with self.rl_action_lock:
            self.current_rl_action = rl_action

    def LowCmdWrite(self):
        if self.firstRun:
            if not self.standing and self.sitting:
                running_time = 0
                dt = 0.002
                while running_time < 3.0:
                    running_time += dt
                    
                    phase = np.tanh(running_time / 1.2)
                    for i in range(self.act_size):
                        self.low_cmd.motor_cmd[i].q = phase * self.default_joint_pos_m[i] + (1 - phase) * self.startPos[i]
                        self.low_cmd.motor_cmd[i].kp = phase * 50.0 + (1 - phase) * 20.0
                        self.low_cmd.motor_cmd[i].dq = 0.0
                        self.low_cmd.motor_cmd[i].kd = 3.5
                        self.low_cmd.motor_cmd[i].tau = 0.0
                    
                    self.low_cmd.crc = self.crc.Crc(self.low_cmd)
                    self.lowcmd_publisher.Write(self.low_cmd)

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

                # FIX: 正しいアクションの適用
                # 1. スケーリング: action * scale
                # 2. オフセット追加: offset + scaled_action
                scaled_action = rl_action * self.action_scales
                target_rl = self.action_offsets + scaled_action
                
                # RL順 -> motor順
                target_motor_order = convert_motorids(self.joint_ids_map, target_rl, "i2m")

                for motor_id in range(self.act_size):
                    self.low_cmd.motor_cmd[motor_id].q = target_motor_order[motor_id]
                    self.low_cmd.motor_cmd[motor_id].dq = 0
                    self.low_cmd.motor_cmd[motor_id].kp = self.stiffness_motor_order[motor_id]
                    self.low_cmd.motor_cmd[motor_id].kd = self.damping_motor_order[motor_id]
                    self.low_cmd.motor_cmd[motor_id].tau = 0
            else:
                # 既定姿勢維持
                for motor_id in range(self.act_size):
                    self.low_cmd.motor_cmd[motor_id].q = self.default_joint_pos_m[motor_id]
                    self.low_cmd.motor_cmd[motor_id].dq = 0
                    self.low_cmd.motor_cmd[motor_id].kp = self.stiffness_motor_order[motor_id]
                    self.low_cmd.motor_cmd[motor_id].kd = self.damping_motor_order[motor_id]
                    self.low_cmd.motor_cmd[motor_id].tau = 0

        self.low_cmd.crc = self.crc.Crc(self.low_cmd)
        self.lowcmd_publisher.Write(self.low_cmd)

    def toggle_rl_mode(self):
        if not self.rl_mode:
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
            print("F/G: yaw rotation")
        else:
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
    parser = argparse.ArgumentParser(description='Run G1 RL control')
    parser.add_argument('--model', type=str, default='', help='Path to the RL model file')
    parser.add_argument('--domain', type=int, default=1, help='DDS domain ID (default: 1)')
    parser.add_argument('--interface', type=str, default='lo', help='Network interface (default: lo)')
    parser.add_argument('--yamldir', type=str, default='', help='Directory of yaml files')
    parser.add_argument('--state', type=str, default='', help='state of robots (standing/sitting)')
    args = parser.parse_args()

    print("G1 SDK RL Controller")
    print("=" * 50)
    print(f"Model path: {args.model}")
    print(f"Domain ID: {args.domain}")
    print(f"Interface: {args.interface}")
    print(f"YAML dir: {args.yamldir}")
    print(f"State: {args.state}")
    print("=" * 50)

    controller = G1SdkRLController(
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
            except Exception as e:
                print(f"Failed to initialize pygame: {e}")
                controller.keyboard_handler = KeyboardHandler()
        else:
            controller.keyboard_handler = KeyboardHandler()

        print("Controls: W/A/S/D/F/G (hold), R (toggle RL), ESC (quit)")

        controller.Init()
        controller.Start()

        print("\nController started.")
        print("Press 'R' to enable RL mode, then hold W/A/S/D to send velocity commands.")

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