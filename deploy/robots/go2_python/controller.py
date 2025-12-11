import time
import math
import threading
import numpy as np
import torch
import os
import argparse
import csv
import yaml

from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowState_
from unitree_sdk2py.utils.crc import CRC
from unitree_sdk2py.utils.thread import RecurrentThread

# from actor_critic_model_flat import ActorCriticModel
from actor_model import ActorModel

"""
The joint ids is different between isaacab and mujoco.

mujoco: FR(hip, thigh, calf), FL(hip, thigh, calf), RR(hip, thigh, calf), RL(hip, thigh, calf)
"""



def load_yaml(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)
    


def convert_motorids(ids_map, values, w2w):
    """モーターIDからRL順序へのマッピングを作成"""
    converted_values = [0.0] * len(values)
    if w2w == "m2i":
        for motor_id, rl_idx in ids_map.items():
            converted_values[rl_idx] = values[motor_id]
    else:  # m2i
        for rl_idx, motor_id in enumerate(ids_map):
            converted_values[motor_id] = values[rl_idx] 
    return converted_values

class Go2SdkRLController:
    def __init__(self, model_path="", domain_id=1, interface="lo", yamldir=""):
        # init SDK
        ChannelFactoryInitialize(domain_id, interface)
        deploy_yaml_file = yamldir + "deploy.yaml"
        agent_yaml_file = yamldir + "agent.yaml"
        env_yaml_file = yamldir + "env.yaml"

        deploy_config = load_yaml(deploy_yaml_file)
        agent_config = load_yaml(agent_yaml_file)
        # env_config = load_yaml(env_yaml_file)

        # acquire params from yaml files
        self.joint_ids_map = deploy_config['joint_ids_map']
        self.stiffness = deploy_config['stiffness']
        self.damping = deploy_config['damping']
        self.default_joint_pos = deploy_config['default_joint_pos']
        self.default_joint_pos_m = convert_motorids(self.joint_ids_map, self.default_joint_pos, "i2")
        self.action_scales = deploy_config['actions']['JointPositionAction']['scale']
        self.action_offsets = deploy_config['actions']['JointPositionAction']['offset']
        self.base_ang_vel_scales = deploy_config['observations']['base_ang_vel']['scale']
        self.projected_gravity_scales = deploy_config['observations']['projected_gravity']['scale']
        self.velocity_commands_scales = deploy_config['observations']['velocity_commands']['scale']
        self.joint_pos_rel_scales = deploy_config['observations']['joint_pos_rel']['scale']
        self.joint_vel_rel_scales = deploy_config['observations']['joint_vel_rel']['scale']
        self.last_action_scales = deploy_config['observations']['last_action']['scale']
        print(f"===={self.default_joint_pos}====")

        self.actor_hidden_layers = agent_config['policy']['actor_hidden_dims']
        self.critic_hidden_layers = agent_config['policy']['critic_hidden_dims']

        # self.control_frequency = 1/env_config['sim']['dt']
        # self.inference_frequency = self.control_frequency/env_config['decimation']
        self.control_frequency = 200
        self.inference_frequency = 50

        # robot state
        self.low_cmd = unitree_go_msg_dds__LowCmd_()  
        self.low_state = None
        self.firstRun = True
                             
        
        
        # thread 
        self.lowCmdWriteThreadPtr = None
        self.rlInferenceThreadPtr = None
        self.rl_action_lock = threading.Lock()

        self.crc = CRC()
        self.current_rl_action = np.zeros(12, dtype=np.float32)
        
        # RL model
        self.rl_mode = False
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy_model = None
        self.model_path = model_path
        print(f"Using device: {self.device}")
        print(f"Looking for model file: {self.model_path}")
        print(f"Current directory: {os.getcwd()}")
        print(f"Motor control frequency: {self.control_frequency} Hz")
        print(f"Inference frequency: {self.inference_frequency} Hz")

        self.actor_obs_size = 45
        self.critic_obs_size = 60
        self.act_size = 12
        self.target_pos = np.zeros(self.act_size)
        self.scaled_action = np.zeros(self.act_size)
        
        # check pt file existence
        try:
            if os.path.exists(self.model_path):
                print(f"Model file exists: {self.model_path}")
                self.init_policy_model()
                print(f"Successfully loaded policy model from {self.model_path}")
            else:
                print(f"Model file not found: {self.model_path}")
                print("Will try again when RL mode is enabled.")
        except Exception as e:
            print(f"Failed to load policy model: {e}")
            print("Will try again when RL mode is enabled.")
            self.policy_mode = False

        self.velocity_commands = np.zeros(3, dtype=np.float32)
        self.max_velocity = 0.5 


        self.prev_action = np.zeros(self.act_size, dtype=np.float32)
        
        self.running = True
        

        
    def init_policy_model(self):
        """ initialize model """
        # instance
        self.policy_model = ActorModel(
            actor_obs_size = self.actor_obs_size,
            critic_obs_size = self.critic_obs_size,  
            act_size = self.act_size,
            actor_hidden_layers = self.actor_hidden_layers,
            critic_hidden_layers = self.critic_hidden_layers).to(self.device)
        
        # load model
        try:
            checkpoint = torch.load(self.model_path, map_location=self.device)
            print("Checkpoint keys:", checkpoint.keys() if isinstance(checkpoint, dict) else "モデルは辞書形式ではありません")

            if isinstance(checkpoint, dict):
                if "model_state_dict" in checkpoint:
                    self.policy_model.load_state_dict(checkpoint["model_state_dict"])
                    print("Loaded model from checkpoint format (contains model_state_dict)")
                else:
                    self.policy_model.load_state_dict(checkpoint)
                    print("Loaded model from standard state_dict format")
            else:
                raise ValueError("Unknown model format")
                
            self.policy_model.eval()
            print("Model successfully loaded and set to eval mode")
            
        except Exception as e:
            print(f"Error loading model: {e}")
            raise

    # initialize communication
    def Init(self):
        self.InitLowCmd()

        # set publisher
        self.lowcmd_publisher = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.lowcmd_publisher.Init()

        # set subscriber
        self.lowstate_subscriber = ChannelSubscriber("rt/lowstate", LowState_)
        self.lowstate_subscriber.Init(self.LowStateMessageHandler, 10)

        print("SDK communication initialized - connected to MuJoCo sim")

    def InitLowCmd(self):
        """LowCmdメッセージの初期化"""
        self.low_cmd.head[0] = 0xFE
        self.low_cmd.head[1] = 0xEF
        self.low_cmd.level_flag = 0xFF
        self.low_cmd.gpio = 0
        for i in range(20):
            self.low_cmd.motor_cmd[i].mode = 0x01  # (PMSM) mode
            self.low_cmd.motor_cmd[i].q = 0  # PosStopF
            self.low_cmd.motor_cmd[i].dq = 0  # VelStopF
            self.low_cmd.motor_cmd[i].kp = 0
            self.low_cmd.motor_cmd[i].kd = 0
            self.low_cmd.motor_cmd[i].tau = 0

    # start control threads
    def Start(self):
        # control thread
        self.lowCmdWriteThreadPtr = RecurrentThread(
            interval=1/self.control_frequency, target=self.LowCmdWrite, name="writebasiccmd"
        )
        self.lowCmdWriteThreadPtr.Start()
        
        # inference thread
        self.rlInferenceThreadPtr = RecurrentThread(
            interval=1/self.inference_frequency, target=self.RLInferenceUpdate, name="rlinference"
        )
        self.rlInferenceThreadPtr.Start()
        
        print("Control threads started")



    def LowStateMessageHandler(self, msg: LowState_):
        """MuJoCoシミュレーションからのLowStateメッセージを受信"""
        self.low_state = msg
        
    def quaternion_multiply(self, q1, q2):
        """二つのクォータニオンの積を計算する"""
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2
        
        # 四元数の積の計算
        w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
        x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
        y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
        z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
        
        return np.array([w, x, y, z])

    def quaternion_rotate(self, vector, quaternion):
        """クォータニオンを使用してベクトルを回転させる"""
        # quat = [w, x, y, z]
        q = np.array(quaternion)
        v = np.array([0.0, vector[0], vector[1], vector[2]])  # 純四元数として表現
        
        # qvq^*の計算
        q_conj = np.array([q[0], -q[1], -q[2], -q[3]])  # 共役四元数
        
        # 四元数の積の計算（最初の積）
        temp = self.quaternion_multiply(q, v)
        
        # 2つ目の積（temp * q_conj）
        result = self.quaternion_multiply(temp, q_conj)
        
        # ベクトル部分（虚部）を取り出す
        return result[1:4]

    def get_observation(self):
        """
        45次元の観測値を取得する
        - angular_velocity (3): ロール/ピッチ/ヨーの角速度
        - gravity_vector (3): 重力方向ベクトル
        - velocity_commands (3): 現在の指示値3次元
        - joint_positions (12): 関節位置
        - joint_velocities (12): 関節角速度
        - previous_action (12): 一つ前の行動
        """
        if self.low_state is None:
            return np.zeros(self.actor_obs_size, dtype=np.float32)
        
        # IMUのクォータニオンを取得
        quaternion = np.array([
            self.low_state.imu_state.quaternion[0],  # w
            self.low_state.imu_state.quaternion[1],  # x
            self.low_state.imu_state.quaternion[2],  # y
            self.low_state.imu_state.quaternion[3]   # z
        ])
        # 観測値の初期化
        obs = np.zeros(self.actor_obs_size, dtype=np.float32)
        
        # 1. angular_velocity（ロール/ピッチ/ヨーの角速度）[0:3]
        ang_vel = self.quaternion_rotate(self.low_state.imu_state.gyroscope, quaternion)
        obs[0] = ang_vel[0]* self.base_ang_vel_scales[0]  # ロール角速度
        obs[1] = ang_vel[1]* self.base_ang_vel_scales[1]  # ピッチ角速度
        obs[2] = ang_vel[2]* self.base_ang_vel_scales[2]  # ヨー角速度

        # 2. gravity_vector（重力方向ベクトル）[3:6]
        # クォータニオンからの重力方向ベクトル計算
        
        # z軸の単位ベクトル[0,0,-1]をクォータニオンで回転
        gravity = self.quaternion_rotate([0, 0, -1], quaternion)
        obs[3] = gravity[0] * self.projected_gravity_scales[0]  # x方向の重力成分
        obs[4] = gravity[1] * self.projected_gravity_scales[1]  # y方向の重力成分
        obs[5] = gravity[2] * self.projected_gravity_scales[2]  # z方向の重力成分

        # 3. velocity_commands（現在の指示値）[6:9] - 強調倍率を適用
        obs[6] = self.velocity_commands[0] * self.velocity_commands_scales[0]
        obs[7] = self.velocity_commands[1] * self.velocity_commands_scales[1]
        obs[8] = self.velocity_commands[2] * self.velocity_commands_scales[2]

        # 4. joint_positions（関節位置）[9:21] - モーターID→RL順序に変換
        for m_idx, i_idx in enumerate(self.joint_ids_map):
            obs[9 + m_idx] = (self.low_state.motor_state[i_idx].q - self.default_joint_pos[m_idx]) * self.joint_pos_rel_scales[m_idx]

        # 5. joint_velocities（関節角速度）[21:33] - モーターID→RL順序に変換
        for m_idx, i_idx in enumerate(self.joint_ids_map):
            obs[21 + m_idx] = self.low_state.motor_state[i_idx].dq * self.joint_vel_rel_scales[m_idx]

        # 6. 一つ前のaction [33:45]
        obs[33:45] = self.prev_action * self.last_action_scales

        return obs

    def set_velocity_command(self, cmd_type):
        """速度コマンドを設定する"""
        # 速度コマンドをリセット
        self.velocity_commands = np.zeros(3, dtype=np.float32)

        if cmd_type == "w":  # 前進
            self.velocity_commands[0] = self.max_velocity
            self.walking_mode = True
            print(f"Command: Forward ({self.max_velocity} m/s) - Walking mode: ON")
        elif cmd_type == "s":  # 後退
            self.velocity_commands[0] = -self.max_velocity
            self.walking_mode = True
            print(f"Command: Backward ({self.max_velocity} m/s) - Walking mode: ON")
        elif cmd_type == "d":  # 右方向
            self.velocity_commands[1] = self.max_velocity
            self.walking_mode = True
            print(f"Command: Right ({self.max_velocity} m/s) - Walking mode: ON")
        elif cmd_type == "a":  # 左方向
            self.velocity_commands[1] = -self.max_velocity
            self.walking_mode = True
            print(f"Command: Left ({self.max_velocity} m/s) - Walking mode: ON")

    def rl_inference(self):
        """強化学習モデルによる推論を実行"""
        try:
            # obs ids is isaaclab order
            obs = self.get_observation()
            obs_tensor = torch.tensor(obs, dtype=torch.float32).to(self.device)
            
            # モデルによる推論
            with torch.no_grad():
                if hasattr(self.policy_model, 'get_action'):
                    action_tensor = self.policy_model.get_action(obs_tensor)
                else:
                    action_tensor = self.policy_model(obs_tensor)

                action = action_tensor.cpu().numpy()

            self.prev_action = action

            self.scaled_action = action * self.action_scales

            # isaac order
            return self.scaled_action
        
        except Exception as e:
            print(f"Error in RL inference: {e}")
            return np.zeros(self.act_size, dtype=np.float32)

    def RLInferenceUpdate(self):
        """強化学習の推論を更新する（50Hz）"""
        rl_action = self.rl_inference()
        
        # スレッド間で共有するデータを更新
        with self.rl_action_lock:
            self.current_rl_action = rl_action

    def LowCmdWrite(self):
        if self.rl_mode:
            # RLモードが有効の場合は共有されたRLの行動を適用
            with self.rl_action_lock:
                rl_action = self.current_rl_action.copy()

            for m_idx, i_idx in enumerate(self.joint_ids_map):
                # 現在位置からのオフセットとして使用
                self.target_pos[i_idx] = self.default_joint_pos[m_idx] + rl_action[m_idx]
                self.low_cmd.motor_cmd[i_idx].q = self.target_pos[i_idx]
                self.low_cmd.motor_cmd[i_idx].dq = 0
                self.low_cmd.motor_cmd[i_idx].kp = self.stiffness[m_idx]
                self.low_cmd.motor_cmd[i_idx].kd = self.damping[m_idx]
                self.low_cmd.motor_cmd[i_idx].tau = 0
        else:
            # 通常モード（立ち姿勢維持）
            for i in range(12):
                self.low_cmd.motor_cmd[i].q = self.default_joint_pos_m[i]
                self.low_cmd.motor_cmd[i].dq = 0
                self.low_cmd.motor_cmd[i].kp = self.stiffness[i]
                self.low_cmd.motor_cmd[i].kd = self.damping[i]
                self.low_cmd.motor_cmd[i].tau = 0

        # Send cmd
        self.low_cmd.crc = self.crc.Crc(self.low_cmd)
        self.lowcmd_publisher.Write(self.low_cmd)

         
    def toggle_rl_mode(self):
        """強化学習モードの切り替え"""
            
        # RL モードをオンにする前にモデルが読み込まれているか確認
        if not self.rl_mode:
            print("Trying to load policy model...")
            try:
                self.init_policy_model()
                print("Successfully loaded policy model")
            except Exception as e:
                print(f"Failed to load policy model: {e}")
                print("RL mode cannot be enabled without a model")
                return
        
        self.rl_mode = not self.rl_mode
        print(f"RL control mode: {'ON' if self.rl_mode else 'OFF'}")
        print(f"Using pure RL output without walking pattern offsets")
        
        # RLモードがオフになったら速度指示と歩行モードをリセット
        if not self.rl_mode:
            self.velocity_commands = np.zeros(3, dtype=np.float32)
            self.walking_mode = False
            

    def process_key_command(self, key_cmd):
        """キーコマンドを処理する"""
        if key_cmd == 'w':
            self.set_velocity_command('w')  # 前進
        elif key_cmd == 's':
            self.set_velocity_command('s')  # 後退
        elif key_cmd == 'd':
            self.set_velocity_command('d')  # 右方向
        elif key_cmd == 'a':
            self.set_velocity_command('a')  # 左方向
        elif key_cmd == 'r':
            self.toggle_rl_mode()  # RLモード切り替え
            return True  # 終了コマンド
        return False  # 継続

    def cleanup(self):
        """リソースを解放する"""
        # スレッドを停止
        if self.lowCmdWriteThreadPtr is not None:
            self.lowCmdWriteThreadPtr.Stop()
            
        if self.rlInferenceThreadPtr is not None:
            self.rlInferenceThreadPtr.Stop()
        
        print("Cleanup complete")

def main():
    parser = argparse.ArgumentParser(description='Run Go2 RL control with MuJoCo through SDK')
    parser.add_argument('--model', type=str, default='',
                        help='Path to the RL model file')
    parser.add_argument('--domain', type=int, default=1,
                        help='DDS domain ID (default: 1)')
    parser.add_argument('--interface', type=str, default='lo',
                        help='Network interface (default: lo for loopback)')
    parser.add_argument('--yamldir',type=str, default='',
                        help='Directory of yaml files')
    
    args = parser.parse_args()
    
    # 設定があればログをクリア
    os.system('clear')
    
    print("Go2 SDK RL Controller - Pure RL Mode")
    print("------------------------------------")
    print(f"Model path: {args.model}")
    print(f"Domain ID: {args.domain}")
    print(f"Interface: {args.interface}")
    print(f"yaml-dir: {args.yamldir}")
    
    # コントローラーの初期化
    controller = Go2SdkRLController(
        model_path=args.model,
        domain_id=args.domain,
        interface=args.interface,
        yamldir=args.yamldir
    )

    try:
        # 初期化と開始
        controller.Init()
        controller.Start()
        
        print("\nController started. Enter commands:")
        print("  w - Forward")
        print("  s - Backward")
        print("  d - Right") 
        print("  a - Left")
        print("  r - Toggle RL control mode (uses pure RL output)")

        
        # コマンド待機ループ
        while controller.running:
            try:
                cmd = input("> ")
                if controller.process_key_command(cmd):
                    # qコマンドで伏せると、LowCmdWriteスレッド側で自動的にrunningがFalseになる
                    print("Exiting command loop...")
                    
            except KeyboardInterrupt:
                print("\nInterrupted, stopping...")
                controller.running = False
                break
                
                
    except Exception as e:
        print(f"Error during execution: {e}")
    finally:
        # 終了処理
        controller.cleanup()
        print("Controller stopped")

if __name__ == "__main__":
    main()

