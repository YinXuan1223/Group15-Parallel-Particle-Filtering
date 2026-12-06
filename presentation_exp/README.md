# presentation_exp：一步步把 particle filter 加速（期末報告用）

這個資料夾是**獨立於主實驗**的簡化版本，給期末報告「帶同學看怎麼一步步加速」用。
主實驗（`apps/`、`scripts/`、`docs/experiment_plan.md`）完全沒有改動；這裡只重用 `src/` 裡各 stage 的函式。

## 為什麼要另外寫一個 driver

主實驗的 `pf_main --mode seq|omp` 是「全部 stage 一起」切換 seq / OpenMP。報告的敘事需要**一次只平行化一個 stage**，
所以 `pf_present.cpp` 把 `run_filter` 的主迴圈重寫一份，每個 stage 有自己的開關：

```bash
./build/pf_present --par predict,weight --method multinomial --lookup L1 --N 1e5
```

`--par` 沒列到的 stage 就是普通的循序迴圈（不會開 parallel region）。stage 的 kernel 本身（`predict`、`weight`、
`normalize`、`scan_seq/scan_par`、`samples_*`、`lookup_L1/L2/L3`、`gather`）與主實驗是同一份程式碼。

## 固定的控制變因

| 項目 | 值 | 理由 |
|---|---|---|
| N | 1e5 | 資料（約 6 MB）放得進 12 MB L3，scaling 最乾淨，不會被記憶體頻寬蓋掉 |
| T | 100 | 時間以「每個 filter step 幾 ms」呈現，與 T 無關 |
| policy | always（每步 resample） | 每一步工作量相同，resampling 的成本每次都算得到 |
| threads | 12（整台 node，`THREADS=6` 可改成只用實體核心） | 與主實驗的 headline 數字（p = 12）一致 |
| 軌跡 | cv，seed = 1 | 所有 step 看到同一組觀測值 |
| 重複 | warmup 2 次 + 20 次，取 median | |

## 步驟設計（每一步只改一件事）

| step | method + lookup | 平行化的 stage | 要講的重點 |
|---|---|---|---|
| **S0** | multinomial + L1 | 無 | 全循序的教科書版 SIR。先看各 stage 佔比 → 決定先平行化誰 |
| **S1a** | multinomial + L1 | predict | Act 1：每個粒子獨立的迴圈，最容易平行 |
| **S1b** | multinomial + L1 | + weight | |
| **S1c** | multinomial + L1 | + normalize | 需要 reduction（max、sum），每次 reduction 多一次同步 |
| **S2** | multinomial + L1 | + scan | Act 2：prefix sum 有 loop-carried dependency，改成 block-based 三階段 scan |
| **S3a** | multinomial + L1 | + sample、gather | Act 3 前置：把剩下的「獨立」迴圈平行化，lookup 仍然循序，凸顯它是瓶頸 |
| **S3b** | multinomial + L1 | + lookup | 每個樣本獨立 binary search，O(N log N)，隨機存取 |
| **S3c** | systematic + L1 | 全部 | 樣本排序過 → 相同的 binary search，但 cache 命中率高 |
| **S3d** | systematic + L2 | 全部（lookup 循序） | O(N) merge walk，但只能循序：工作量少 vs 可平行 |
| **S3e** | systematic + L3 | 全部 | 平行 merge walk，O(N + p log N)：兩者兼得 |
| R0 | systematic + L2 | 無 | 參考線：全循序的「最佳」循序版本（公平 speedup 的分母） |

- S0 → S3b 的 method 都固定為 multinomial + L1，所以 Act 1、Act 2 的每一步只改變「哪個 stage 平行」。
  Act 3 才換 resampling 方法與 lookup。
- **Act 1 的順序要依 S0 的實測佔比決定**。若叢集上量到的佔比順序不同（例如 weight 比 predict 重），
  就改 `run_steps.sh` 裡 `P1`、`P2`、`P3` 的順序。也可以把 S1a～S1c 合併成一步。
- 報告中要提醒：speedup 一律對 S0 計算（同一個 multinomial 起點）；但 S3c～S3e 換成 systematic 後，
  公平的比較對象是 R0（同一方法的最佳循序版本）。`fig4` 的灰色虛線就是 R0 的 lookup 時間。
- `rmse` 欄位可以當正確性的 sanity check：S0～S3b 的 RMSE 完全相同（counter-based RNG，與 thread 無關）；
  S3c～S3e、R0 換成 systematic，RMSE 只會差一點點。

## 執行

在 login node、`presentation_exp/` 資料夾內：

```bash
cd presentation_exp
run -c 12 -- make EXTRA="-march=native"   # 在 compute node 上編譯一次
sbatch slurm_job.sh                       # 約 2～3 分鐘，結果 → results/steps.csv
python3 plot_steps.py                     # → results/figs/
```

本機或想縮小範圍：

```bash
make
REPS=5 THREADS=4 bash run_steps.sh                 # 全部步驟
STEPS="S0 S1a" bash run_steps.sh                   # 只跑部分步驟（會附加到同一個 CSV）
THREADS=6 OUT=results/steps_p6.csv sbatch slurm_job.sh   # 只用實體核心的版本
python3 plot_steps.py --csv results/steps_p6.csv --outdir results/figs_p6
```

CSV 是附加寫入，重跑前先刪掉舊的 `results/steps.csv`。

時間估計（循序約 87 ns × N × T ≈ 0.9 s / run，S0 的 multinomial L1 lookup 會再多一些）：
循序的 S0、R0 各約 25 s，其餘每步幾秒，整個 job 3 分鐘以內，遠低於 QoS 的 30 分鐘。

## 輸出

| 檔案 | 內容 | 報告中的用途 |
|---|---|---|
| `fig0_baseline_breakdown.png` | S0 各 stage 佔比 | 開場：時間花在哪裡 → 先平行化誰 |
| `fig1_all_steps.png` | 所有步驟的堆疊長條，標總時間與相對 S0 的 speedup | 總覽 / 結尾 |
| `fig2_act1_per_particle.png` | S0～S1c：左邊總時間，右邊 predict/weight/normalize 前後比較 | Act 1 |
| `fig3_act2_scan.png` | S1c → S2：總時間與 scan 時間 | Act 2 |
| `fig4_act3_resampling.png` | S3a～S3e 的 lookup 時間（標 imbalance）與總時間 | Act 3 |
| `steps_summary.csv` | 每步的 median 時間、IQR、speedup（vs S0、vs 前一步）、各 stage 時間、RMSE | 表格 |

`plot_steps.py` 會印出 IQR / median 超過 5% 的步驟，那些步驟要重跑或在報告中註明。

## 預期會看到的故事

- **S0**：predict（hash + Box–Muller 的 log/sqrt/sin/cos）和 weight（M = 6 個 sqrt）是主要成本；
  multinomial + L1 的 lookup 也不小（N 次隨機 binary search）。scan、sample、gather 很小。
- **Act 1**：佔比最高的幾個 stage 平行化後，總時間大幅下降；之後原本很小的 lookup 佔比變大（Amdahl）。
- **Act 2**：N = 1e5 時平行 scan 本身會快幾倍，但因為 scan 只佔一點點，總時間只改善幾個百分點。
  這一步的重點是「值得平行化的地方，要看它佔總時間多少」，以及 scan 需要額外一次讀寫的代價。
- **Act 3**：lookup 成為最後的瓶頸。multinomial L1 → systematic L1（cache 友善）→ L2（工作量少但循序）
  → L3（工作量少且平行）。預期 S3e 最快；S3d 會顯示「演算法更省」與「能平行」之間的取捨。
