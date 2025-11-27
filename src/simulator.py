import numpy as np
import matplotlib.pyplot as plt

class ToyThermalSimulator:
    def __init__(self, dt=0.1):
        self.dt = dt
        self.num_zones = 3
        
        # --- 物理パラメータ ---
        self.chiller_temp = 23.0
        self.cooling_coef = 0.1 
        self.K_heat = 0.5 
        
        self.tau = np.array([20.0, 20.0, 20.0])
        self.coupling = 0.05 

        # --- PIDゲイン ---
        self.Kp = 0.8  
        self.Ki = 0.1  
        self.Kd = 1.0  
        
        self.reset()

    def reset(self):
        # 修正: 初期温度を100度に設定（冷却余地を作るため）
        initial_temp = 100.0
        self.temp = np.full(self.num_zones, initial_temp)
        self.integral = np.zeros(self.num_zones)
        self.prev_temp = np.full(self.num_zones, initial_temp)
        return self.temp

    def step(self, setpoints):
        setpoints = np.array(setpoints)
        current_temp = self.temp
        
        # --- PID制御器 ---
        error = setpoints - current_temp
        p_term = self.Kp * error
        d_pv = (current_temp - self.prev_temp) / self.dt
        d_term = -self.Kd * d_pv
        
        # 条件付き積分更新 (アンチワインドアップ)
        for i in range(self.num_zones):
            new_integral = self.integral[i] + error[i] * self.dt
            u_temp = p_term[i] + self.Ki * new_integral + d_term[i]
            
            if u_temp > 100 and error[i] > 0:
                pass 
            elif u_temp < 0 and error[i] < 0:
                pass
            else:
                self.integral[i] = new_integral

        i_term = self.Ki * self.integral
        u = np.clip(p_term + i_term + d_term, 0, 100)
        
        self.prev_temp = current_temp.copy()

        # --- 物理プラント ---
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

def run_simulation_base100():
    dt = 0.1
    duration_sec = 400
    steps = int(duration_sec / dt)
    
    sim = ToyThermalSimulator(dt=dt)
    
    # 2. テスト軌道: ベースラインを100度に変更
    setpoints_history = np.zeros((steps, 3))
    setpoints_history[:, :] = 100.0 
    
    # Zone 1: 100度一定 (隣の干渉を受けてどうなるか見る)
    # Zone 3: 100度一定 (同上)
    
    # Zone 2: 途中から 180度 へ昇温 (干渉源)
    t_100 = int(100 / dt)
    t_300 = int(300 / dt)
    setpoints_history[t_100:t_300, 1] = 180.0

    # 3. 実行
    pv_history = []
    u_history = []
    time_axis = np.arange(0, duration_sec, dt)
    
    # 最初の数ステップを安定させるために空回ししても良いが、
    # 初期値=目標値=100度なので、最初からPIDが釣り合うはず
    
    for t in range(steps):
        sp = setpoints_history[t]
        pv, u = sim.step(sp)
        pv_history.append(pv.copy())
        u_history.append(u.copy())
    
    pv_history = np.array(pv_history)
    u_history = np.array(u_history)

    # 4. 可視化
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    plt.subplots_adjust(hspace=0.3)
    colors = ['r', 'g', 'b']
    
    for i in range(3):
        ax1 = axes[i]
        
        ln1 = ax1.plot(time_axis, setpoints_history[:, i], linestyle='--', color='gray', alpha=0.7, label='Target')
        ln2 = ax1.plot(time_axis, pv_history[:, i], color=colors[i], linewidth=2, label='Actual')
        ax1.set_ylabel('Temp [deg C]')
        ax1.grid(True, linestyle=':', alpha=0.6)
        
        ax2 = ax1.twinx()
        ln3 = ax2.plot(time_axis, u_history[:, i], color='orange', linestyle='-', alpha=0.8, linewidth=1, label='Heater %')
        ax2.fill_between(time_axis, u_history[:, i], color='orange', alpha=0.2)
        ax2.set_ylabel('Heater [%]')
        ax2.set_ylim(0, 100) # 見やすくするため100で固定
        
        lines = ln1 + ln2 + ln3
        labels = [l.get_label() for l in lines]
        ax1.legend(lines, labels, loc='upper left')
        ax1.set_title(f'Zone {i+1} Response')

    axes[-1].set_xlabel('Time [sec]')
    plt.suptitle('Base Temp 100C: Checking Disturbance Rejection', fontsize=16)
    plt.show()

if __name__ == "__main__":
    run_simulation_base100()