import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm  # 進捗バー表示用 (なければ pip install tqdm)

# 前回作成したシミュレータクラスが必要
# 同じファイル内にある場合はimport不要ですが、別ファイルならimportしてください
# from simulator import ToyThermalSimulator 

# --- シミュレータクラス定義 (念のため再掲) ---
class ToyThermalSimulator:
    def __init__(self, dt=0.1):
        self.dt = dt
        self.num_zones = 3
        self.chiller_temp = 23.0
        self.cooling_coef = 0.1 
        self.K_heat = 0.5 
        self.tau = np.array([20.0, 20.0, 20.0])
        self.coupling = 0.05 
        self.Kp = 0.8  
        self.Ki = 0.1  
        self.Kd = 1.0  
        self.reset()

    def reset(self):
        initial_temp = 100.0
        self.temp = np.full(self.num_zones, initial_temp)
        self.integral = np.zeros(self.num_zones)
        self.prev_temp = np.full(self.num_zones, initial_temp)
        return self.temp

    def step(self, setpoints):
        setpoints = np.array(setpoints)
        current_temp = self.temp
        error = setpoints - current_temp
        p_term = self.Kp * error
        d_pv = (current_temp - self.prev_temp) / self.dt
        d_term = -self.Kd * d_pv
        for i in range(self.num_zones):
            new_integral = self.integral[i] + error[i] * self.dt
            u_temp = p_term[i] + self.Ki * new_integral + d_term[i]
            if u_temp > 100 and error[i] > 0: pass 
            elif u_temp < 0 and error[i] < 0: pass
            else: self.integral[i] = new_integral
        i_term = self.Ki * self.integral
        u = np.clip(p_term + i_term + d_term, 0, 100)
        self.prev_temp = current_temp.copy()
        next_temp = np.zeros_like(current_temp)
        for i in range(self.num_zones):
            heating = self.K_heat * u[i]
            cooling = -self.cooling_coef * (current_temp[i] - self.chiller_temp)
            left  = self.coupling * (current_temp[i-1] - current_temp[i]) if i > 0 else 0
            right = self.coupling * (current_temp[i+1] - current_temp[i]) if i < self.num_zones - 1 else 0
            delta_temp = (heating + cooling + left + right) * self.dt
            next_temp[i] = current_temp[i] + delta_temp
        self.temp = next_temp
        return self.temp, u
# -------------------------------------------

def generate_aprbs_trajectory(steps, n_zones=3, min_val=50, max_val=200):
    """
    APRBS (Amplitude Modulated Pseudo-Random Binary Sequence) を生成
    ランダムな高さのステップ入力を、ランダムな期間保持する波形
    """
    trajectory = np.zeros((steps, n_zones))
    
    for z in range(n_zones):
        current_step = 0
        while current_step < steps:
            # ランダムな目標温度 (50度〜200度)
            target_val = np.random.uniform(min_val, max_val)
            
            # ランダムな保持期間 (30秒〜150秒相当。dt=0.1なので300~1500ステップ)
            duration = np.random.randint(300, 1500)
            
            end_step = min(current_step + duration, steps)
            trajectory[current_step:end_step, z] = target_val
            current_step = end_step
            
    return trajectory

def run_data_collection(num_episodes=50):
    """
    シミュレータを回して学習用データを収集する
    """
    print(f"Generating data with {num_episodes} episodes...")
    
    dt = 0.1
    duration_sec = 600 # 1エピソードあたり10分
    steps_per_episode = int(duration_sec / dt)
    
    all_inputs = []  # Setpoints (SP)
    all_outputs = [] # Actual Temps (PV)
    
    sim = ToyThermalSimulator(dt=dt)

    for ep in tqdm(range(num_episodes)):
        # 1. ランダムな目標軌道を生成
        # ヒーター間の独立性を高めるため、ゾーンごとに完全にバラバラに動かす
        sp_seq = generate_aprbs_trajectory(steps_per_episode)
        
        sim.reset()
        
        ep_sp = []
        ep_pv = []
        
        for t in range(steps_per_episode):
            sp = sp_seq[t]
            pv, _ = sim.step(sp)
            
            ep_sp.append(sp.copy())
            ep_pv.append(pv.copy())
            
        all_inputs.append(ep_sp)
        all_outputs.append(ep_pv)
        
    # numpy配列に変換 [Episodes, Time, Channels]
    X_data = np.array(all_inputs)  # 入力: 目標温度
    Y_data = np.array(all_outputs) # 出力: 実温度
    
    print(f"Data Generation Complete.")
    print(f"Input shape: {X_data.shape}, Output shape: {Y_data.shape}")
    
    return X_data, Y_data

# --- メイン実行部 ---
if __name__ == "__main__":
    # データを生成 (エピソード数は50程度あれば十分)
    X_train, Y_train = run_data_collection(num_episodes=50)
    
    # データの保存 (後で学習に使うため)
    np.save("train_setpoints.npy", X_train)
    np.save("train_temperatures.npy", Y_train)
    
    # 生成データの確認（最初の1エピソードを可視化）
    plt.figure(figsize=(12, 6))
    time_axis = np.arange(X_train.shape[1]) * 0.1
    
    plt.plot(time_axis, X_train[0, :, 0], 'r--', label='SP Zone 1')
    plt.plot(time_axis, Y_train[0, :, 0], 'r', label='PV Zone 1')
    
    plt.plot(time_axis, X_train[0, :, 1], 'g--', label='SP Zone 2')
    plt.plot(time_axis, Y_train[0, :, 1], 'g', label='PV Zone 2')
        
    plt.plot(time_axis, X_train[0, :, 2], 'b--', label='SP Zone 3')
    plt.plot(time_axis, Y_train[0, :, 2], 'b', label='PV Zone 3')
    
    plt.title("Sample Generated Data (Episode 0)")
    plt.xlabel("Time [sec]")
    plt.ylabel("Temperature [deg C]")
    plt.legend()
    plt.grid(True)
    plt.show()