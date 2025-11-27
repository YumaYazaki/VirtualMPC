import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm  # 進捗状況をプログレスバーで表示するライブラリ

# ==========================================
# 1. ハイパーパラメータと設定
# ==========================================
# 過去何ステップ分のデータを見て、次の値を予測するか
# 60ステップ = 0.1秒刻み × 60 = 過去6秒間の履歴を入力とする
SEQ_LEN = 60       

# 1回の学習（重み更新）に使うデータの数。大きいほど計算は速いがメモリを食う
BATCH_SIZE = 64    

# データセット全体を何回繰り返して学習するか
EPOCHS = 20        

# 学習率（Learning Rate）。大きいと発散し、小さいと学習が進まない
LEARNING_RATE = 1e-3

# GPUが使えるならGPUを、なければCPUを使う設定
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# ==========================================
# 2. データセット定義 (スライディングウィンドウ処理)
# ==========================================
class ThermalDataset(Dataset):
    """
    時系列データを学習可能な形（入力と正解のペア）に変換するクラス
    """
    def __init__(self, sp_data, pv_data, seq_len):
        """
        sp_data: 目標温度データ (Episodes, Time_Steps, 3)
        pv_data: 実温度データ   (Episodes, Time_Steps, 3)
        seq_len: 入力系列長
        """
        self.samples = [] # 入力データ (X) を格納するリスト
        self.targets = [] # 正解ラベル (Y) を格納するリスト
        
        num_episodes, time_steps, _ = sp_data.shape
        
        # エピソードごとに処理
        for ep in range(num_episodes):
            sp = sp_data[ep] # shape: (6000, 3)
            pv = pv_data[ep] # shape: (6000, 3)
            
            # スライディングウィンドウ:
            # 時刻 t の値を予測するために、t-seq_len から t-1 までのデータを使う
            for t in range(seq_len, time_steps):
                # 入力データ作成:
                # 過去 seq_len 分の SP と PV を結合する
                # sp[...]: (seq_len, 3), pv[...]: (seq_len, 3)
                # np.hstack -> (seq_len, 6) になる (入力チャンネル数=6)
                input_window = np.hstack([sp[t-seq_len:t], pv[t-seq_len:t]])
                
                # 正解データ:
                # まさにその時刻 t の PV (実温度) 3つ
                target_val = pv[t]
                
                self.samples.append(input_window)
                self.targets.append(target_val)

        # リストをNumPy配列に変換し、型をfloat32（PyTorchの標準）にする
        self.samples = np.array(self.samples, dtype=np.float32)
        self.targets = np.array(self.targets, dtype=np.float32)
        
    def __len__(self):
        # データセットの総数を返す（DataLoaderが使う）
        return len(self.samples)

    def __getitem__(self, idx):
        # 指定されたインデックスのデータを返す
        # ここで重要な形状変換を行う
        
        # self.samples[idx] の形状は (seq_len, 6) つまり (時間, チャンネル)
        # しかし PyTorchのConv1d は (チャンネル, 時間) を入力に要求する
        # そのため転置 (transpose) を行う
        x = self.samples[idx].transpose(1, 0) # (6, seq_len) になる
        y = self.targets[idx]
        return x, y

# ==========================================
# 3. モデル定義 (TCN / 1D-CNN)
# ==========================================
class SurrogateTCN(nn.Module):
    def __init__(self, num_inputs=6, num_outputs=3):
        super().__init__()
        # nn.Sequential: レイヤーを順番に積み重ねるコンテナ
        self.net = nn.Sequential(
            # --- 第1層: 特徴抽出 ---
            # 入力: 6ch (SPx3, PVx3), 出力: 32ch (特徴マップ)
            # padding=1 なので、時系列の長さは変わらない
            nn.Conv1d(in_channels=num_inputs, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),           # 活性化関数（非線形性を入れる）
            nn.BatchNorm1d(32),  # バッチ正規化（学習を安定させる）
            
            # --- 第2層: 受容野の拡大 (Dilation) ---
            # dilation=2: データを1つ飛ばしで見る。
            # これにより、より広い範囲（過去）の情報を取り込める。
            nn.Conv1d(32, 64, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            
            # --- 第3層: さらに拡大 ---
            # dilation=4: データを3つ飛ばしで見る。
            # 熱のような「遅れ」があるシステムでは、このDilationが重要。
            nn.Conv1d(64, 64, kernel_size=3, padding=4, dilation=4),
            nn.ReLU(),
            nn.BatchNorm1d(64),
        )
        
        # --- 出力層 ---
        # 抽出された64個の特徴量から、最終的な3つの温度値を予測する全結合層
        self.fc = nn.Linear(64, num_outputs)

    def forward(self, x):
        # x の形状: (Batch_Size, 6, Seq_Len)
        
        # 畳み込み層を通す
        features = self.net(x) 
        # features の形状: (Batch_Size, 64, Seq_Len)
        
        # 時系列の「一番最後（最新の時刻）」の特徴量だけを取り出す
        # [:, :, -1] は、全バッチ、全チャンネルの、最後の時刻 を意味する
        last_feature = features[:, :, -1] 
        # last_feature の形状: (Batch_Size, 64)
        
        # 全結合層を通して予測値を出力
        out = self.fc(last_feature)
        # out の形状: (Batch_Size, 3)
        return out

# ==========================================
# 4. メイン学習プロセス
# ==========================================
def run_training():
    # --- 4.1 データの読み込み ---
    print("Loading data...")
    # Step 2.1 で作成したnpyファイルを読み込む
    sp_raw = np.load("train_setpoints.npy")    # Shape: (50, 6000, 3)
    pv_raw = np.load("train_temperatures.npy") # Shape: (50, 6000, 3)
    
    # --- 4.2 正規化 (Normalization) ---
    # ニューラルネットは入力が 0.0〜1.0 付近であることを好む。
    # 20℃〜200℃ のままだと学習がうまくいかないため、スケーリングする。
    # ここでは簡易的に 0〜250℃ を 0.0〜1.0 にマップする。
    MAX_VAL = 250.0
    MIN_VAL = 0.0
    
    sp_norm = (sp_raw - MIN_VAL) / (MAX_VAL - MIN_VAL)
    pv_norm = (pv_raw - MIN_VAL) / (MAX_VAL - MIN_VAL)
    
    # --- 4.3 データ分割 (Train / Validation) ---
    # 全50エピソードのうち、
    # 最初〜45エピソード目までを「学習用」
    # 最後の5エピソードを「検証用（テスト用）」に分ける
    train_sp = sp_norm[:-5]
    train_pv = pv_norm[:-5]
    val_sp = sp_norm[-5:]
    val_pv = pv_norm[-5:]
    
    # Datasetインスタンスを作成
    train_dataset = ThermalDataset(train_sp, train_pv, SEQ_LEN)
    val_dataset = ThermalDataset(val_sp, val_pv, SEQ_LEN)
    
    # DataLoader: データをバッチサイズごとにまとめて取り出すイテレータ
    # shuffle=True: 学習時はデータをシャッフルして、偏りをなくす
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # --- 4.4 モデル・損失関数・最適化手法の準備 ---
    model = SurrogateTCN().to(DEVICE) # モデルをGPU(またはCPU)に転送
    criterion = nn.MSELoss()          # 損失関数: 平均二乗誤差 (Mean Squared Error)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE) # 最適化手法: Adam
    
    # --- 4.5 学習ループ (Epoch Loop) ---
    train_losses = []
    val_losses = []
    
    print("Start Training...")
    for epoch in range(EPOCHS):
        # ---------------------------
        # 1. 学習フェーズ (Training)
        # ---------------------------
        model.train() # モデルを学習モードにする (Dropout等が有効になる)
        batch_losses = []
        
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE) # データをGPUへ転送
            
            optimizer.zero_grad()   # 1. 勾配をリセット
            pred = model(x)         # 2. 推論 (順伝播)
            loss = criterion(pred, y) # 3. 誤差計算
            loss.backward()         # 4. 誤差逆伝播 (勾配計算)
            optimizer.step()        # 5. パラメータ更新
            
            batch_losses.append(loss.item())
            
        train_loss = np.mean(batch_losses)
        train_losses.append(train_loss)
        
        # ---------------------------
        # 2. 検証フェーズ (Validation)
        # ---------------------------
        model.eval() # モデルを評価モードにする
        val_batch_losses = []
        
        with torch.no_grad(): # 勾配計算をオフにする (メモリ節約・高速化)
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                pred = model(x)
                loss = criterion(pred, y)
                val_batch_losses.append(loss.item())
                
        val_loss = np.mean(val_batch_losses)
        val_losses.append(val_loss)
        
        print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
        
    # --- 4.6 学習結果の保存 ---
    # 重みパラメータをファイルに保存する
    torch.save(model.state_dict(), "surrogate_model.pth")
    print("Model saved to surrogate_model.pth")
    
    # --- 4.7 Lossカーブの表示 ---
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Train Loss (学習データ)")
    plt.plot(val_losses, label="Val Loss (未知データ)")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss (正規化後)")
    plt.legend()
    plt.title("Training History")
    plt.grid(True)
    plt.show()

    # --- 4.8 予測精度の視覚的確認 ---
    # 検証用データの最初のエピソードを使って、予測が合っているかプロットしてみる
    model.eval()
    
    test_ep_idx = 0
    sp_test = val_sp[test_ep_idx] # (6000, 3)
    pv_test = val_pv[test_ep_idx] # (6000, 3)
    
    preds = []
    targets = []
    
    # 最初の1000ステップ分だけ確認
    with torch.no_grad():
        for t in range(SEQ_LEN, 1000):
            # 入力データ作成 (Datasetと同じ処理を手動で行う)
            input_window = np.hstack([sp_test[t-SEQ_LEN:t], pv_test[t-SEQ_LEN:t]])
            
            # テンソル化 & 次元追加 (Batch次元とTranspose)
            # shape: (1, 6, Seq_Len)
            x_tensor = torch.tensor(input_window, dtype=torch.float32).T.unsqueeze(0).to(DEVICE)
            
            # 予測実行
            pred_norm = model(x_tensor).cpu().numpy()[0]
            
            preds.append(pred_norm)
            targets.append(pv_test[t])
            
    preds = np.array(preds)
    targets = np.array(targets)
    
    # 正規化を元に戻す (逆変換)
    preds_real = preds * (MAX_VAL - MIN_VAL) + MIN_VAL
    targets_real = targets * (MAX_VAL - MIN_VAL) + MIN_VAL
    
    # グラフ表示 (Zone 1のみ)
    plt.figure(figsize=(12, 6))
    plt.plot(targets_real[:, 0], label="Actual (Simulated)", alpha=0.7)
    plt.plot(preds_real[:, 0], label="AI Prediction", linestyle="--")
    plt.title("AI Prediction Accuracy Test (Zone 1)")
    plt.legend()
    plt.grid()
    plt.show()

if __name__ == "__main__":
    run_training()