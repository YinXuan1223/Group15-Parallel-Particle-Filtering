# presentation_exp：一步步把 particle filter 加速（期末報告用）

這個資料夾是**獨立於主實驗**的簡化版本，給期末報告「帶同學看怎麼一步步加速」用。
主實驗（`apps/`、`scripts/`、`docs/experiment_plan.md`）完全沒有改動；這裡只重用 `src/` 裡各 stage 的函式。

## 為什麼要另外寫一個 driver

主實驗的 `pf_main --mode seq|omp` 是「全部 stage 一起」切換 seq / OpenMP。報告的敘事需要**一次只平行化一個 stage**，
所以 `pf_present.cpp` 把 `run_filter` 的主迴圈重寫一份，每個 stage 有自己的開關：

```bash
./build/pf_present --par predict,weight,normalize --method systematic --lookup L2 --N 1e5
```

`--par` 沒列到的 stage 就是普通的循序迴圈（不會開 parallel region）。stage 的 kernel 本身（`predict`、`weight`、
`normalize`、`scan_seq/scan_par`、`samples_*`、`lookup_L1/L2/L3`、`gather`）與主實驗是同一份程式碼。

## 固定的控制變因

| 項目 | 值 | 理由 |
|---|---|---|
| N | 1e5（另跑 1e4、1e6 比較） | 資料（約 6 MB）放得進 12 MB L3，scaling 最乾淨，不會被記憶體頻寬蓋掉 |
| T | 100 | 時間以「每個 filter step 幾 ms」呈現，與 T 無關 |
| policy | always（每步 resample） | 每一步工作量相同，resampling 的成本每次都算得到 |
| threads | 12（整台 node，`THREADS=6` 可改成只用實體核心） | 與主實驗的 headline 數字（p = 12）一致 |
| 軌跡 | cv，seed = 1 | 所有 step 看到同一組觀測值 |
| 重複 | warmup 2 次 + 20 次，取 median | |

## 步驟設計：照 pipeline 的順序，每一步多平行化一個 stage

主線 S0 → S7 全部用 **systematic resampling**。S0 是全循序的 systematic + L2，也就是最快的循序版本，
所以每一步的 speedup 都是對公平的基準算的。

| step | method + lookup | 這一步改了什麼 | 平行化策略 | 要講的重點 |
|---|---|---|---|---|
| **S0** | systematic + L2 | 全循序 | — | 各 stage 佔比 → 決定先平行化誰 |
| **S1** | systematic + L2 | + predict | `parallel for` | 每個粒子互相獨立；counter-based RNG 讓結果與 thread 無關 |
| **S2** | systematic + L2 | + weight | `parallel for` | 同上，計算量比 predict 小 |
| **S3** | systematic + L2 | + normalize | reduction（max、sum） | 每次 reduction 多一次同步 |
| **S4** | systematic + L2 | + scan | 三階段 block scan | loop-carried dependency；要多掃一次 C |
| **S5** | systematic + L2 | + sample | `parallel for` | systematic 的樣本只是 (k + u₀)/N |
| **S6** | systematic + **L3** | lookup：L2 → L3 | 每個 thread 先 binary search 起點再 merge walk | O(N + p log N)，可平行又不多做工 |
| **S7** | systematic + L3 | + gather | `parallel for` | 最終版本 |

lookup 那一步的其他選項（分支，都和 S5 比較；gather 仍是循序）：

| step | method + lookup | 和 S5 的差別 | 要講的重點 |
|---|---|---|---|
| S5 本身 | systematic + **L2** | — | O(N) merge walk，但只能循序 |
| **B6-L1** | systematic + **L1** | lookup 改成平行 binary search | 可以平行，但工作量 O(N log N) |
| **B6-M** | **multinomial** + L1 | 樣本改成 multinomial（未排序，只能用 L1） | 隨機存取的 binary search；ancestor 也是亂的 |
| **B7-M** | multinomial + L1 | B6-M + 平行 gather | 和 S6 → S7 對照：gather 讀亂序 vs 排序過的 ancestor |

- 每一步只改一件事，所以「這一步的加速」就是「這個 stage 換成這個策略的效果」。
- `rmse` 欄位可以當正確性的 sanity check：S0～S7 和 B6-L1 的 RMSE 完全相同（counter-based RNG，與 thread 無關，
  L1/L2/L3 找到的 ancestor 也相同）；B6-M、B7-M 換成 multinomial，RMSE 只會差一點點。

## 執行

在 login node、`presentation_exp/` 資料夾內：

```bash
cd presentation_exp
run -c 12 -- make EXTRA="-march=native"   # 在 compute node 上編譯一次
sbatch slurm_job.sh                       # 約 3 分鐘，結果 → results/steps.csv
python3 plot_steps.py                     # → results/figs/
```

本機或想縮小範圍：

```bash
make
REPS=5 THREADS=4 bash run_steps.sh                 # 全部步驟
STEPS="S0 S1" bash run_steps.sh                    # 只跑部分步驟（會附加到同一個 CSV）
THREADS=6 OUT=results/steps_p6.csv sbatch slurm_job.sh   # 只用實體核心的版本
python3 plot_steps.py --csv results/steps_p6.csv --outdir results/figs_p6
```

CSV 是附加寫入，重跑前先刪掉舊的 `results/steps.csv`。
本機（Windows）的計時解析度很粗，數字只能拿來確認程式能跑，報告一律用叢集上的結果。

### 比較 N = 1e4、1e5、1e6，並跑最終版本的 thread scaling

```bash
bash submit_steps.sh --dry-run    # 先看會送哪些 job
bash submit_steps.sh              # 送出 4 個 job（已完成或排隊中的會略過）
# 全部完成後（accuracy.csv 來自主實驗的 accuracy job）：
python3 plot_steps.py --csv results/steps_N*.csv --scaling results/scaling_N1e5.csv \
    --accuracy ../results_from_server/accuracy.csv --acc-N 1e5
```

| job | 參數 | 預估 |
|---|---|---|
| `steps_N1e4` | T = 100，REPS = 20 | 約 1 分鐘 |
| `steps_N1e5` | T = 100，REPS = 20 | 約 3 分鐘 |
| `steps_N1e6` | T = 100，REPS = 5 | 約 6～10 分鐘 |
| `scaling_N1e5` | T = 100，REPS = 10，S7 在 p = 1、2、3、4、6、8、10、12；S0 跑一次當參考 | 約 2 分鐘 |

- 主線改用別的 N 時，scaling job 也要跟著改：`MAIN_N=1e6 bash submit_steps.sh`，
  畫圖時改成 `--scaling results/scaling_N1e6.csv --acc-N 1e6`。
- 每個 N 一個子資料夾 `results/figs/N1e4/`、`N1e5/`、`N1e6/`，另外還有 `results/figs/fig5_compare_N.png` 和 `compare_N.csv`。
- job 失敗或 TIMEOUT：刪掉那個 CSV，再執行一次 `submit_steps.sh`，它只會補送缺少的 job。

## 輸出

每個 N 的資料夾（`results/figs/N1e5/` 等；只給一個 N 時直接在 `results/figs/`）：

| 檔案 | 內容 |
|---|---|
| `fig0_baseline_breakdown.png` | S0 各 stage 佔比 |
| `fig1_all_steps.png` | 主線 S0～S7 的堆疊長條，標總時間與相對 S0 的 speedup |
| `reveal/fig1_reveal_01_S0.png` … `08_S7.png` | fig1 的漸進版：第 k 張只畫前 k 根長條，座標軸每張都一樣 |
| `fig2_act1_per_particle.png` | S0～S3：左邊總時間，右邊 predict/weight/normalize 前後比較 |
| `fig2b_step_gains.png` | **每一步的理由與效果**：左邊是該 stage 在前一步佔多少時間，右邊是 stage 本身的 speedup 與整體的加速 |
| `fig3_act2_scan.png` | S3 → S4：總時間與 scan 時間 |
| `fig4_lookup_alternatives.png` | S5（L2）、B6-L1、B6-M、S6（L3）的 lookup 時間（標 imbalance）與總時間 |
| `fig4b_gather.png` | gather：排序過的 ancestor（S6 → S7）vs 亂序的 ancestor（B6-M → B7-M），循序 vs 平行 |
| `steps_summary.csv` | 每步的 median 時間、IQR、各 stage 時間、RMSE，以及下面幾欄 |

`steps_summary.csv` 中說明「每一步值不值得」的欄位：

| 欄位 | 意義 |
|---|---|
| `prev_step`、`changed_stage` | 這一步和哪一步比較、改了哪個 stage |
| `prev_share` | 改之前，這個 stage 佔總時間的比例（為什麼要先處理它） |
| `stage_speedup` | 這個 stage 本身快了幾倍 |
| `gain_vs_prev` | 整個 filter 因為這一步快了幾倍 |
| `amdahl_bound` | 把這個 stage 的時間壓到 0，整體最多能快幾倍 = 1 / (1 − prev_share) |
| `speedup_vs_S0` | 累積到這一步，相對全循序的 speedup |

`results/figs/` 底下：

| 檔案 | 內容 |
|---|---|
| `fig5_compare_N.png`、`compare_N.csv` | 三個 N 的累積 speedup 與每一步的加速 |
| `fig6_rmse_N1e5.png` | 主實驗 accuracy.csv 中 N = 1e5、cv 的 RMSE：multinomial vs systematic，同 seed 成對比較（有 scipy 時附 Wilcoxon p 值） |
| `fig7_thread_scaling.png`、`scaling_summary.csv` | S7 在 p = 1～12 的 speedup，分別對 S7(p=1) 和 S0；標出 p = 6 |

`plot_steps.py` 會印出 IQR / median 超過 5% 的步驟，那些步驟要重跑或在報告中註明。

## 投影片與圖的對應

主線 N 以 1e5 為例；若看完 `fig5` 改用別的 N，把 `N1e5/` 換成對應的資料夾。

| # | 投影片 | 圖 |
|---|---|---|
| 1 | Particle filter 在做什麼 | 主實驗的 `results_from_server/figs/trajectory_cv.png` |
| 2 | 演算法流程（stage 顏色與長條圖一致） | 投影片內自己畫 |
| 3 | 時間花在哪裡 | `N1e5/fig0_baseline_breakdown.png` |
| 4～6 | predict、weight、normalize | `N1e5/reveal/fig1_reveal_02～04`、`N1e5/fig2_act1_per_particle.png` |
| 7 | 平行 scan | `N1e5/reveal/fig1_reveal_05_S4.png`、`N1e5/fig3_act2_scan.png` |
| 8 | scan 為什麼要看 N | 主實驗的 `results_from_server/figs/scan_crossover.png`、本資料夾的 `fig5_compare_N.png` |
| 9 | sample | `N1e5/reveal/fig1_reveal_06_S5.png` |
| 10 | lookup：L1、L2、L3、multinomial | `N1e5/fig4_lookup_alternatives.png`、`N1e5/reveal/fig1_reveal_07_S6.png` |
| 11 | gather 與 cache | `N1e5/fig4b_gather.png`、`N1e5/reveal/fig1_reveal_08_S7.png` |
| 12 | 每一步的理由與效果（總表） | `N1e5/fig2b_step_gains.png` |
| 13 | 換成 systematic 會不會變不準 | `fig6_rmse_N1e5.png` |
| 14 | 換成別的 N 會怎樣 | `fig5_compare_N.png` |
| 15（備用） | 最終版本的 thread scaling | `fig7_thread_scaling.png` |

- fig6 的 accuracy 是主實驗用 `policy=ess`（只在 ESS < 0.5N 時 resample）跑的，主線的時間量測則是 `always`。
  投影片上要註明；精度比較本來就該在實際使用的 policy 下做。

## 預期會看到的故事

以下的數字取自主實驗（`results_from_server/`，N = 1e5、p = 12，全部 stage 一起平行化），只是預期值，
報告請用這個資料夾的實測結果。

- **S0**：predict 約佔 70%，weight 約 10%，normalize 約 8%，lookup（L2）約 6%，gather 約 3%，scan 約 1%。
- **S1～S3**：predict 約 7×、weight 約 5×、normalize 約 5×。三步做完，整體大約從 8.4 降到 2 ms/step，
  剩下循序的 resampling 變成總時間的一半左右（Amdahl）。
- **S4**：scan 本身約快 6×，但它只佔約 5%，整體只改善幾個百分點。N = 1e6 時 scan 幾乎不會變快
  （平行 scan 要多掃一次 C，頻寬又已經飽和），這就是要另外比較 N 的原因。
- **S5**：systematic 的 sample 很便宜，這一步的效果很小。
- **S6**：lookup 是剩下最大的循序 stage。L2 開再多 thread 也不會變快；L1 可以平行但工作量多；
  multinomial + L1 是隨機存取，最慢；L3 約比 L2 快 7×。
- **S7**：gather 讀的是排序過的 ancestor，幾乎是連續存取。B6-M 的循序 gather 會比 S6 慢不少
  （主實驗 N = 1e5 約 2.2×，N = 1e6 約 4.8×），這就是「連續存取 cache miss 少」的證據。
  N ≥ 2e5 時，systematic 的 gather 平行化幾乎沒有加速（單一 thread 就用到大部分頻寬）。
