# Parallel Particle Filtering: Resampling Algorithms on Multicore CPUs

C++17 + OpenMP 實作：2D 目標追蹤的 bootstrap particle filter，比較
平行 loop / reduction / prefix scan / 三種 ancestor lookup（L1、L2、L3，加上 L3 的兩種負載平衡版本 L3d、L4）
與 multinomial vs. systematic resampling 的效能與追蹤精度。

## 專案結構

```
include/pf/
  common.hpp      計時、pfor（static 分割）、timed_blocks / timed_dynamic（記錄每個 thread 忙碌時間 → imbalance）
  rng.hpp         Counter-based RNG：SplitMix64(seed, stream, step, idx, draw) + Box–Muller
  simulator.hpp   2D 等速目標 + 圓周上 M 個 landmark 的雜訊距離量測
  resample.hpp    scan_seq / scan_par、樣本產生、L1/L2/L3/L3d/L4 lookup、gather
  filter.hpp      SoA 粒子、predict / weight / normalize、run_filter（逐 stage 計時）
src/              以上的實作
apps/
  pf_main.cpp           端到端實驗（輸出 CSV，每個 seed × rep 一列）
  bench_resample.cpp    resampling 微基準（固定權重 uniform/peaked/skewed/gap、預先產生的樣本）
  test_correctness.cpp  平行版本 vs. 循序參考版本的正確性檢查
scripts/
  env.sh                 OMP_PROC_BIND=close、OMP_PLACES=cores、偵測實體核心數
  run_scaling.sh         研究問題 Q1/Q2/Q3/Q4（端到端）
  run_resample_bench.sh  Q3/Q4（微基準）
  run_accuracy.sh        多 seed 的 RMSE
  plot.py                所有圖 → results/figs/
  slurm_job.sh           Slurm 範本（若伺服器使用排程系統）
```

## 編譯與測試

```bash
make                 # 需要 g++ >= 7（C++17、OpenMP）
make test            # 預設 4 threads；全部 PASS 才開始做實驗
```

## 單次執行範例

```bash
# 循序參考版本（systematic → L2 merge walk，scan 為 seq）
./build/pf_main --mode seq --method systematic --N 1e6 --T 100

# OpenMP 版本，8 threads，平行 scan + L3 parallel merge walk
OMP_PROC_BIND=close OMP_PLACES=cores OMP_NUM_THREADS=8 \
  ./build/pf_main --mode omp --method systematic --lookup L3 --scan par --N 1e6 --T 100 --reps 5 --warmup 1

# 每步都 resample（固定排程，量測 resampling 成本）
./build/pf_main --mode omp --policy always --N 1e5

./build/pf_main --help    # 全部參數
```

## Ground truth 軌跡（`--traj`）

| `--traj` | 形狀 | 真實軌跡 | filter 預設 process noise（q_pos, q_vel） |
|---|---|---|---|
| `cv`（預設） | 等速直線＋隨機擾動 | 從 (10,10)、速度 (0.6,0.4) 依式 (1) 加雜訊前進 | (0.05, 0.02)，與真實雜訊相同，沒有模型誤差 |
| `u` | U 字 | (25,80) 直線往下 → 半徑 25 的半圓經過 (50,20) → 往上到 (75,80)，定速 | (0.1, 0.2) |
| `heart` | 愛心 | x=16 sin³θ, y=13cosθ−5cos2θ−2cos3θ−cos4θ，縮放到邊長 60、置中 (50,50)，從上方凹點順時針繞一圈，定速 | (0.5, 0.5) |

- `u`、`heart` 的形狀是確定的（不同 seed 只改變量測雜訊與 filter 的亂數），依弧長等距取 T+1 點，所以目標速率固定、只有方向改變；速度取相鄰點差分。
- filter 一律使用等速模型 (1)，轉彎只能靠較大的 process noise 吸收。預設值是在 20 個 seed、N=1e3/1e4 下調出的：U 的 q_vel ≤ 0.05、愛心的 q_vel ≤ 0.1 會跟丟。可用 `--q-pos`、`--q-vel` 覆寫。
- CSV 多了 `traj,q_pos,q_vel` 三欄；trace 檔第一行是 `# traj=... start=x,y landmarks=...`（`pandas.read_csv(..., comment="#")`）。

```bash
./build/pf_main --traj heart --N 1e4 --seeds 10 --trace results/trace_heart_systematic_N10000.csv
```

## 完整實驗

```bash
bash scripts/run_scaling.sh          # → results/e2e.csv
bash scripts/run_resample_bench.sh   # → results/resample.csv
bash scripts/run_accuracy.sh         # → results/accuracy.csv + trace_<traj>_<method>_N<N>.csv（cv、u、heart 三種）
python3 scripts/plot.py              # → results/figs/*.png, speedup_table.csv
```

可用環境變數縮小範圍，例如：
`NS="1000 10000" T=50 REPS=3 POLICIES=always THREAD_LIST="1 2 4" bash scripts/run_scaling.sh`

`run_scaling.sh` 預設 `TRAJ=cv`（效能幾乎不受形狀影響，只有 resample 次數不同），可設 `TRAJ=heart`；
`run_accuracy.sh` 預設 `TRAJS="cv u heart"`。e2e.csv 若混了多種形狀，`plot.py` 會分開畫並在檔名加 `_<traj>`。

## 研究問題與對應輸出

| 問題 | 圖 / 資料 |
|---|---|
| Q1 端到端 speedup | `speedup_{always,ess}.png`、`speedup_table.csv` |
| Q2 各 stage 時間占比 vs N | `stage_breakdown_*.png` |
| Q3 multinomial vs systematic、L1/L2/L3、load balance | `lookup_variants_*.png`、`lookup_microbench.png`、`rmse_boxplot.png`（每種軌跡一格）、`trajectory_{cv,u,heart}.png` |
| Q3 延伸：L3 的負載平衡（L3d、L4） | `scripts/plot_balance.py` → `balance_*.png`（見 `docs/experiment_plan.md` E8） |
| Q4 平行 vs 循序 prefix scan、crossover | `scan_crossover.png`、`scan_gain_e2e_*.png` |

## 設計重點

- **公平的 speedup 基準**：speedup 一律對「同一方法」的循序版本計算；systematic 的基準是 O(N) 的 L2 merge walk，避免多做工的 L1 獲得虛假的 speedup。
- **可重現的亂數**：每個亂數是 `(seed, stream, step, particle, draw)` 的雜湊，與哪個 thread 計算無關，因此 seq 與 omp 的 prediction / log-weight 位元級相同（`test_correctness` 第 1 項）。
- **數值容忍度**：OpenMP reduction 依 thread 到達順序合併部分和，平行 scan 的加總順序也不同，因此 normalization 與 CDF 以容忍度比較，resampling 以 offspring counts 與 RMSE 驗證，而非逐一比對 ancestor index。
- **load imbalance**：`timed_blocks` 讓每個 thread 處理一個連續區塊並記錄忙碌時間 T_q，回報 `max T_q / mean T_q`；skewed / peaked 權重會讓 L3 的 walk 長度不均。L3d 把 L3 切成更多段並動態分配（`timed_dynamic`）；L4（Merge Path）把「前進＋寫出」的總步數平均分給每個 thread，與權重無關。
- **log-weight**：權重以 log 形式儲存並先減去最大值再取 exp，避免 underflow；未 resample 的步驟會把已正規化的 log w 帶到下一步。
