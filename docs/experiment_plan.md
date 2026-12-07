# Final Report 實驗計畫

對應 proposal 的四個研究問題（Q1–Q4）與目前的程式實作。所有指令都在 login node（tcsh）上執行，
送到 `class_nodes` 的 GTX 1060 compute node（i5-10500 主機上的 KVM 虛擬機，12 vCPU = 6 實體核心 × 2 HT，
11 GiB RAM）。

---

## 0. 實驗環境與量測方法（報告「Experimental Setup」直接用）

| 項目 | 內容 |
|---|---|
| 硬體 | Intel Core i5-10500（6C/12T，L2 256 KB/核，L3 12 MB 共用），KVM guest 看到 12 vCPU；11 GiB RAM；單一 NUMA node |
| 軟體 | Debian 12，g++-12，`-O3 -std=c++17 -fopenmp -march=native` |
| 執行方式 | Slurm `sbatch -c 12`，每個 job 佔整台 node 的所有 vCPU，因此不會和別的工作共用核心、L3、記憶體頻寬 |
| Thread 綁定 | `OMP_PROC_BIND=close`、`OMP_PLACES=cores`；thread 數 p ∈ {1, 2, 3, 4, 6, 8, 10, 12} |
| 計時 | 每個 stage 前後各呼叫一次 `omp_get_wtime()`，再累加到整個 run（`src/filter.cpp`）；每個 stage 的時間都包含 OpenMP 結尾的隱含 barrier，所以量到的是最慢那個 thread 的時間 |
| 重複 | 每個設定先跑 1 次 warmup，再正式跑 REPS 次（小 N 20 次、大 N 3～10 次），報告 median，並附上 IQR |
| Speedup 基準 | 同一個方法的循序版本。systematic 的基準是 O(N) 的 L2 merge walk |
| 負載不均 | `timed_blocks` 記錄每個 thread 的忙碌時間 T_q，imbalance = max T_q / mean T_q |
| 輸入 | 同一個 seed 會產生相同的 ground truth 和觀測值；亂數用 counter-based RNG，跟由哪個 thread 計算無關 |

報告必須寫明：12 顆 vCPU 中只有 6 顆是實體核心，p > 6 時多出來的是 HT。i5-10500 有 Turbo Boost，單核時頻率較高，
所以 p = 1 的基準會稍微「占便宜」，speedup 會被低估一些。

---

## 1. 實驗總覽

| # | 實驗 | 對應問題 | 資料來源 | 主要圖表 |
|---|---|---|---|---|
| E0 | 正確性驗證 | 前提 | `make test` | 表格（PASS 清單） |
| E1 | 端到端 strong scaling | Q1 | `e2e.csv` | `speedup_{always,ess}.png`（含 IQR 誤差線）、`speedup_table.csv`、`spread.csv` |
| E2 | 各 stage 時間占比與各 stage speedup | Q2 | `e2e.csv` | `stage_breakdown_*.png`、`stage_speedup_*.png`、`stage_speedup.csv` |
| E3 | Ancestor lookup（L1/L2/L3）成本與負載平衡 | Q3（效能） | `e2e.csv`、`resample.csv` | `lookup_variants_*.png`、`lookup_microbench.png` |
| E4 | 追蹤精度：multinomial vs systematic | Q3（精度） | `accuracy.csv`、trace | `rmse_boxplot.png`、`rmse_summary.csv`、`trajectory_*.png` |
| E5 | Prefix scan：平行 vs 循序、crossover | Q4 | `resample.csv`、`e2e.csv` | `scan_crossover.png`、`scan_gain_e2e_*.png` |
| E6 | （補充）實體核心 vs HT | Q1/Q2 延伸 | `e2e.csv` | 由 E1/E2 的圖解讀 p = 6 前後的變化 |
| E7 | （補充）ESS 觸發 vs 每步 resample | Q2 延伸 | `e2e.csv` | `resample_count`、兩種 policy 的總時間比較 |
| E8 | （延伸）L3 的負載平衡改良：L3d（dynamic 細切）、L4（Merge Path） | Q3 延伸 | `balance_resample_*.csv`、`balance_e2e_*.csv` | `balance_threads_*.png`、`balance_speedup_vs_N.png`、`balance_chunks_*.png`、`balance_e2e_always.png` |

E1、E2、E3（e2e 部分）、E6、E7 都來自同一批 `run_scaling.sh` 的資料，不需要另外跑。
**實際要送的只有三類 job：scaling、resample、accuracy。** 課程叢集的 QoS（`pp_qos`）規定每個 job 最多跑 30 分鐘，
所以每一類再依 N、policy、method、scan 拆成多個小 job（共 21 個），每個預估 20 分鐘以內。
QoS 也限制每個人同時能送出的 job 數，所以這 21 個 job 要分批送。

---

## 2. 要送的指令

在 login node 上、專案資料夾內執行。job 由 `scripts/submit_jobs.sh` 送出，tcsh 也能直接執行：

```bash
bash scripts/submit_jobs.sh                    # 送一輪：能送幾個就送幾個，到上限就停
bash scripts/submit_jobs.sh --loop             # 每 2 分鐘送一輪，直到全部完成
nohup bash scripts/submit_jobs.sh --loop >& results/submit.log &   # 在背景持續送（tcsh 語法），登出也繼續
```

- 被 QoS 的數量上限拒絕時，腳本會停止這一輪，剩下的等前面的 job 結束後再送。`--loop` 會自動重複這個過程。
- job 依重要性排序：先送 proposal 原本的 N 範圍（≤ 1e6）和 accuracy，最後才送 3e6、1e7。
- 每個 job 寫到自己的 CSV（`results/e2e_*.csv`、`results/resample_*.csv`、`results/accuracy.csv`）。
- CSV 已經有資料、或同名的 job 還在排隊或執行中，該 job 就會被略過。所以可以重複執行這支腳本，它只會補送缺少的 job。
- 用 `nohup` 在背景跑時，用 `tail -f results/submit.log` 看進度。如果 login node 會在登出時結束你的程序，改在 `tmux` 或 `screen` 裡執行。
- 某個 job 失敗或被中斷時，**先刪除它寫了一半的 CSV**，再執行一次 `submit_jobs.sh`。CSV 都是附加寫入，不刪會留下重複或不完整的資料。

job 的拆法（時間以實測的 seq ≈ 87 ns × N × T 推算）：

| 類別 | job | 參數 | 預估 |
|---|---|---|---|
| scaling | `e2e_small` | N = 1e3、3e3、1e4、3e4，REPS = 20，兩種 policy | 約 10 分鐘 |
| | `e2e_1e5`、`e2e_2e5` | REPS = 10，兩種 policy | 約 8、15 分鐘 |
| | `e2e_5e5_{always,ess}` | REPS = 5，每種 policy 一個 job | 約 12、9 分鐘 |
| | `e2e_1e6_{policy}_{method}` | REPS = 5，policy × method 共 4 個 job | 最長約 18 分鐘 |
| | `e2e_3e6_*` | T = 100，REPS = 3，只跑 always；multinomial 一個，systematic 依 scan 分兩個 | 約 17～19 分鐘 |
| | `e2e_1e7_*` | **T = 30**，REPS = 3，只跑 always；拆法同 3e6 | 約 17～19 分鐘 |
| resample | `resample_small`、`resample_1e6`、`resample_3e6` | N ≤ 3e5 一個 job；1e6、3e6 各一個 | 各 15 分鐘以內 |
| | `resample_1e7_{a,b}` | REPS = 7，thread 分成 1～4 和 6～12 兩組 | 約 15～20 分鐘 |
| accuracy | `accuracy` | 只用 cv，N = 1e3～1e6，20 個 seed | 約 5 分鐘 |

- systematic 依 scan 拆開時，scan = par 那一半設 `RUN_SEQ=0`，不重複跑 seq 基準。
- N = 1e7 用 T = 30，讓單次執行的時間和 3e6 × T = 100 相同。speedup 和各 stage 的佔比都和 T 無關，
  因為總時間大約等於 T 乘上每步時間，seq 和 omp 用的是同一個 T。只有 init 的佔比會稍微變大（init 只做一次），報告中要註明。

確認是否完成：

```bash
squeue -u $USER
sacct -u $USER -S today --format=JobID,JobName%32,State,Elapsed,ExitCode
```

`State` 是 `TIMEOUT` 的 job，表示超過 30 分鐘被中斷了：刪除它的 CSV，再把那個 job 拆得更小（例如減少 REPS 或 THREAD_LIST）。

E0 已經做過（`run -c 4 -- make test` 全部 PASS）。報告附上那份輸出即可。

---

## 3. 合併與畫圖

```bash
bash scripts/merge_results.sh    # e2e_*.csv → e2e.csv，resample_*.csv → resample.csv，並列出每個檔案的列數
python3 scripts/plot.py          # → results/figs/*.png、speedup_table.csv、stage_speedup.csv、spread.csv、rmse_summary.csv
```

`merge_results.sh` 會合併 `results/` 底下所有的 `e2e_*.csv`，所以**不屬於這次實驗的舊檔案要先刪除**。

login node 若沒有 pandas 或 matplotlib，就把 `results/` 整個資料夾複製回自己的電腦，在本機執行 `plot.py`。

---

## 4. 各實驗：目的、分析方法、理論預期、不符合預期時的可能原因

### E0　正確性驗證

- **目的**：先確認所有平行版本和循序版本算出相同的結果，後面的 speedup 才有意義。
- **分析**：列出 `test_correctness` 的 7 組檢查。
  - prediction 和 log-weight 要逐位元相同，這是 counter-based RNG 帶來的性質。
  - normalization 和 CDF 的誤差在 1e-15 等級，原因是 reduction 和 scan 的加總順序不同。
  - L1、L2、L3 找到的 ancestor 完全相同，offspring counts 一致，RMSE 一致。
- **報告重點**：說明為什麼 resampling 要比對 offspring counts，而不是逐一比對 ancestor index（proposal 3.5 節）。

---

### E1　端到端 strong scaling（Q1）

- **目的**：在 6 核（12 HT）CPU 上，OpenMP 能讓整個 filter 快多少？speedup 和效率怎麼隨 N 和 p 變化？
- **看什麼**：
  - `speedup_ess.png`：實際使用情境，只在 ESS < 0.5N 時 resample。
  - `speedup_always.png`：每一步都 resample，工作量固定。
  - `speedup_table.csv`：S(p) = T_seq / T_p，E(p) = S(p) / p，以及 `speedup_q25`、`speedup_q75`（用平行版總時間的四分位數算出的 speedup，即圖上的誤差線）。
  - `spread.csv`：每個設定的執行次數和 IQR / median。`plot.py` 執行時會印出有幾個設定超過 5%。
  - 比較的組合是 multinomial（L1、平行 scan）和 systematic（L3、平行 scan），分母都是同一方法的循序版本。
- **理論預期**（括號內是你已經實測到的 p = 12 結果）：
  - **N = 1e3**：每步的循序計算量只有約 87 µs，但每一步有十幾個 parallel region 和 barrier，各要幾 µs，
    所以 S(p) 約 1～2，p 越大反而可能越慢，E(p) 很低。這就是 proposal 說的「小工作量被同步開銷主導」。
  - **N = 1e4～1e5**（資料放得進 12 MB L3，約 N ≤ 1.2e5）：scaling 最好，p ≤ 6 時接近線性；
    p = 6→12 靠 HT 再多一些，大約 S(12) ≈ 6～7（實測 6.1×、6.7×）。
  - **N ≥ 1e6**：受記憶體頻寬限制，S(p) 在 p ≈ 4～6 就趨平，大約 4×（實測 4.2×、4.1×）。
  - **ESS 和 always 的比較**：ESS policy 下 resample 的比例較低，而 resample 是 scaling 較差的部分，
    所以 ESS 的 speedup 應該等於或略高於 always。
  - **multinomial 和 systematic 的比較**：multinomial 的 L1 本身就容易平行，相對自己的循序版本 speedup 可能較高，
    但絕對時間比 systematic + L3 慢（見 E3）。
- **不符合預期時的可能原因**：
  - **S(p) 遠低於預期，或同一設定的結果差很多**：KVM 主機上同時有別的 VM 在搶實體核心，或剛好遇到別的 job。
    看 `spread.csv` 裡 `iqr_rel` 大的設定，必要時重跑；可以在報告中註明是哪一台 node。
  - **p = 8、10 時比 p = 6 還慢**：有些實體核心上跑兩個 thread、有些只跑一個，static 分割卻讓每個 thread 的工作量一樣，
    最慢的 thread 拖累整體。這也會表現在 imbalance 變大。
  - **S(1) 明顯小於 1**：OpenMP 版本在 p = 1 時還是要付 parallel region 的開銷，L3 也多做 p 次 binary search。
    小 N 時這是正常的。
  - **大 N 時 S(p) 比 4 還低**：記憶體頻寬比預期更早飽和，或 vCPU 的排程讓 thread 在不同實體核心之間搬移。
  - **小 N 的 speedup 跳動很大**：單次執行只有幾毫秒，計時雜訊佔比高。要看 median 和 IQR，必要時把 REPS 加大。

---

### E2　各 stage 時間占比與各 stage speedup（Q2）

- **目的**：prediction、weighting、normalization、resampling（scan、sample、lookup、gather）各佔多少時間？
  佔比怎麼隨 N 和 p 變化？哪個 stage 是瓶頸？
- **看什麼**：
  - `stage_breakdown_always.png`：每個 N 各兩根堆疊長條，分別是 seq 和 omp（p = 12），內容是各 stage 佔總時間的比例。
    用 always 是因為每一步都 resample，各 stage 才能直接比較。
  - `stage_speedup_{policy}.png`：前 7 格是各 stage 的 T_stage,seq / T_stage,p（seq L2 對 omp L3 + 平行 scan，每個 N 一條線）；
    數值也寫在 `stage_speedup.csv`。這張圖最能直接回答 proposal 第 6 節的預期。
  - **gather 的實際頻寬**：每個粒子每次 resample 讀 ancestor index 4 B、讀 4 個 double、寫 4 個 double，
    gather 的計時區間裡還包含把 logw 和 w 重設（寫 2 個 double），合計約 84 B。
    頻寬 = 84 × N × resample_count / gather 時間，畫在 `stage_speedup_{policy}.png` 的第 8 格（`stage_speedup.csv` 中 stage = `gather_GBps`）。
    如果 p 增加時頻寬不再上升，就是 memory-bound 的直接證據。
- **理論預期**：
  - **weight 佔比最大**：對 M = 6 個 landmark 各做一次 sqrt 和平方，屬於計算密集。
    **predict 次之**：SplitMix64 雜湊加 Box–Muller 的 log、sqrt、sin、cos，也是計算密集。
    這兩個 stage 的 speedup 最高，p = 6 時接近 6，HT 還能再多一些。
  - **normalize**：exp 加上三個 reduction，scaling 不錯，但每次 reduction 都有一次同步。
  - **scan、gather**：以讀寫記憶體為主，大 N 時 speedup 只有 2～4。
    平行 scan 要掃過 C 兩次，記憶體流量比循序版多，所以上限更低（見 E5）。
  - **sample**：systematic 只算 u₀ + k/N，幾乎只是寫記憶體；multinomial 每個樣本都要產生亂數，較重，但容易平行。
  - **lookup**：systematic + L3 是循序掃過記憶體，屬於 memory-bound；multinomial + L1 是隨機存取的 binary search（見 E3）。
  - **整體趨勢**：p 越大，predict 和 weight 縮得越多，resampling 相關的 stage 佔比就越高。這正是 Amdahl 定律：
    剩下來不容易平行的部分，決定了整體的上限。N 越大，memory-bound 的 stage 佔比也越高。
- **不符合預期時的可能原因**：
  - **predict 比 weight 還重**：sin、cos、log 比 sqrt 貴；`-march=native` 讓 sqrt 被向量化，但 libm 的 sin 和 cos 沒有。
    這不算錯，照實寫並解釋即可。
  - **各 stage 加總明顯小於 total**：差值是估計值計算、計時本身和迴圈的開銷。小 N 時差值的比例會比較大。
  - **normalize 的 speedup 特別低**：normalize 內有多個 parallel region 和 reduction，小 N 時同步開銷佔了大部分時間。
  - **gather 在 p > 6 時變慢**：HT 的兩個 thread 共用 load/store 單元和 L1/L2，對 memory-bound 的 stage 沒有幫助，
    甚至會互相干擾。

---

### E3　Ancestor lookup 成本與負載平衡（Q3 效能部分）

- **目的**：
  - multinomial 的樣本未排序，只能用 L1；systematic 的樣本已排序，可以用 L2 或 L3。這個差異對 lookup 成本、
    scalability 和 load balance 有什麼影響？
  - 「做比較多工作的平行版本（L1），即使 scale 得好，也不一定比較快」能不能被觀察到？
- **看什麼**：
  - `lookup_variants_{policy}.png`：e2e、最大的 N。左圖是 L1、L3 在各 p 下的 lookup 時間，灰色虛線是 seq L1 和 L2；
    右圖是 `imb_lookup`。
  - `lookup_microbench.png`：固定權重，分 uniform、peaked、skewed 三種分佈，最大的 N。上排是各種 variant 的 median 時間，
    下排是 imbalance。
  - `resample.csv`：同一個 N、同一個 p 下，`L1-par-multinomial` 和 `L1-par-systematic` 的比較。
- **理論預期**：
  - **循序版本**：L1 的工作量是 O(N log N)，L2 是 O(N)，所以 L1 慢好幾倍以上。
  - **systematic 和 multinomial 都用 L1 時**：systematic 的查詢值是排序過的，相鄰的 binary search 走過相同的路徑，
    cache 命中率高；multinomial 的查詢值是隨機的，N 大時（CDF 超過 L2，甚至超過 L3）每次查詢都會 cache miss。
    所以 multinomial 的 L1 明顯更慢。
  - **L3**：p = 1 時約等於 L2（只多一次 binary search）。p 增加時會加速，但大 N 時受記憶體頻寬限制。
  - **L1 的平行版本**：相對 L1 自己的循序版本 speedup 很好，因為每個查詢互相獨立，又是受記憶體延遲限制，HT 也有幫助。
    但它的絕對時間在每個 p 下都比 L3 慢。這就是 proposal 要求「speedup 要對同一方法的最佳循序版本計算」的原因。
  - **負載不均（micro-benchmark）**：
    - uniform：imbalance ≈ 1.0。
    - skewed（權重 ∝ e^(−10i/N)，質量集中在前面）：負責最後一塊輸出的 thread 要走過整條長尾，imbalance 明顯大於 1，
      p 越大越嚴重。
    - peaked（90% 的質量集中在 N/2 附近的窄峰）：負責第一塊和最後一塊輸出的 thread 各要走過約 N/2 個 CDF 項目，
      其他 thread 只在窄峰裡走。粗估 p = 12 時 max/mean 約 3～4。
    - L1 對三種分佈的 imbalance 都接近 1，因為每個 thread 處理固定數量的查詢，每個查詢的成本差不多。
  - **e2e 裡的 `imb_lookup`**：filter 內的權重分佈介於 uniform 和 peaked 之間，所以 imbalance 介於兩者之間。
- **不符合預期時的可能原因**：
  - **uniform 在 p = 8、10 時 imbalance 大於 1**：部分 thread 和另一個 thread 共用同一個實體核心（HT），跑得比較慢。
    這不是演算法造成的不平衡。報告要把這和權重分佈造成的不平衡分開解釋：看 p ≤ 6 的資料。
  - **L1 multinomial 和 L1 systematic 差不多快**：N 太小，CDF 整個放得進 L2，隨機存取也不會 miss。
    要看大 N（≥ 1e6）的結果。
  - **L3 在 peaked 或 skewed 時沒有明顯變慢**：imbalance 只影響 lookup 這一個 stage，在總時間裡佔比很小；
    而且每個 thread 都要寫 N/p 個輸出，這部分是平均分配的，稀釋了 walk 長度的差異。
  - **L3 比 L2 還慢**：N 很小，或 p 很大但每個 thread 分到的工作太少，parallel region 的開銷蓋過了加速。

---

### E4　追蹤精度：multinomial vs systematic（Q3 精度部分）

- **目的**：比較便宜、容易平行的 systematic resampling，追蹤精度會不會比 multinomial 差？
  同時檢查 RMSE 怎麼隨 N 變化。只使用 cv（等速直線＋隨機擾動）軌跡：filter 的運動模型和真實軌跡一致、
  沒有模型誤差，兩種 resampling 方法的差異最不會被其他誤差蓋過。
- **看什麼**：
  - `rmse_boxplot.png`：各個 N 下兩種方法的 RMSE 分佈（20 個 seed）。
  - `rmse_summary.csv`：median、mean、std、max。
  - `trajectory_cv.png`：真實軌跡和估計軌跡畫在一起，旁邊是 ESS 隨時間的變化，並標出哪些步驟有 resample。
  - **成對比較**：同一個 seed 下兩種方法看到的觀測值完全相同，所以應該用成對差值 RMSE_sys − RMSE_multi 來比，
    例如 Wilcoxon signed-rank test（第 5 節有程式碼，`plot.py` 沒有做這項）。
- **理論預期**：
  - **RMSE 隨 N 增加而下降，接著趨平**：N 小時 Monte Carlo 誤差佔主導；N 大時誤差主要來自量測雜訊和模型誤差，
    再增加粒子也不會更準。1e5 和 1e6 的 RMSE 應該差不多。
  - **systematic ≈ multinomial**：通常 systematic 略好或相同，因為 resample 時引入的變異比較小。差異應該遠小於不同 seed
    之間的差異（正確性測試中，cv 是 0.5455 對 0.5456）。這支持 proposal 的論點：選比較便宜的方法，不會犧牲精度。
  - **ESS**：每次 resample 後 ESS 跳回 N，然後逐漸下降，低於 0.5N 時再次 resample。
- **不符合預期時的可能原因**：
  - **RMSE 不隨 N 下降**：誤差已經被量測雜訊或模型誤差主導，N = 1e3 就夠了。這本身也是一個結果。
  - **某個 seed 的 RMSE 特別大（boxplot 有離群值）**：N 小時粒子太少，偶爾整群偏離真實位置後要好幾步才追回來。
    要用 median 而不是 mean 來比較，並在報告中說明。
  - **systematic 明顯比 multinomial 差**：先檢查是否有 bug，例如 u₀ 的範圍錯誤，導致樣本全部偏向一側。
    如果程式沒有錯，就是 Douc et al. 提到的情況：systematic 不保證變異比 multinomial 小。
  - **兩種方法的 RMSE 完全一樣**：檢查是否不小心都跑成同一種方法，看 CSV 的 `method` 欄位。

---

### E5　Prefix scan：平行 vs 循序（Q4）

- **目的**：block-based 平行 scan 什麼時候比循序 scan 快？crossover 落在哪個 N？平行 scan 對整個 filter 的總時間有多少影響？
- **看什麼**：
  - `scan_crossover.png`：micro-benchmark，uniform 權重。橫軸是 N，縱軸是 T_seq / T_par，每個 p 一條線；高於 1 代表平行版較快。
  - `scan_gain_e2e_{policy}.png`：filter 內的 scan 時間比，systematic + L3。
  - **Amdahl 計算**：用 E2 的 scan 佔比計算「把 scan 換成平行版，總時間最多能省多少」。
- **理論預期**：
  - **N ≤ 3e3**：平行版較慢，比值小於 1。整個 scan 只要幾 µs，但平行 scan 要開一個 parallel region，還有兩次 barrier。
  - **crossover 約在 N = 1e4～3e4**：當循序 scan 的時間超過平行的固定開銷（約數 µs 到十幾 µs）時。
  - **N = 1e5～5e5**（w 和 C 都放得進 L3）：gain 最大。
  - **N ≥ 1e6**：gain 下降，大約只有 1.5～3×。平行 scan 要掃過 C 兩次（第 1 階段寫入，第 3 階段讀出再寫回），
    記憶體流量比循序版多；而且循序 scan 本身已經接近單核的頻寬，多核能提升的頻寬有限。
  - **p 的影響**：p 越大，crossover 的 N 越大，因為同步開銷越大；但大 N 時 p 大的 gain 也越大，直到頻寬飽和。
  - **對總時間的影響**：scan 只佔一小部分（E2），所以即使 scan 快了 3 倍，總時間可能只改善幾個百分點。
    這是 Q4 的重要結論：值得平行化的地方，要看它佔總時間多少。
- **不符合預期時的可能原因**：
  - **crossover 比預期高很多**：VM 喚醒 thread 的成本較高，或 OpenMP thread 在 parallel region 之間進入睡眠。
    可以加跑一組 `OMP_WAIT_POLICY=active` 比較。
  - **大 N 時平行版比循序版還慢**：多出來的那次掃過 C 的記憶體流量，加上頻寬已經飽和，抵消了平行化的好處。
    這本身就是有價值的觀察。
  - **e2e 的比值和 micro-benchmark 不一致**：在 filter 內執行 scan 時，cache 裡還留著前一個 stage 的資料（w 剛被寫過），
    micro-benchmark 則是重複對同一份資料做 scan。兩者的 cache 狀態不同。

---

### E6　（補充）實體核心 vs HT

- **目的**：說明 p = 6 以後多出來的 thread 是 HT，不是真的核心，並分析哪些 stage 能從 HT 得到好處。
- **分析**：從 E1 和 E2 的資料，比較 p = 6 和 p = 12 的總時間與各 stage 時間。
- **預期**：
  - 計算密集的 predict 和 weight：HT 可以利用一個核心的閒置執行單元，再提升約 10～30%。
  - memory-bound 的 scan 和 gather：沒有幫助，甚至會變慢。
  - 效率 E(p) 在 p > 6 後明顯下降。報告中要另外算以實體核心數為分母的效率：S(p) / min(p, 6)。

### E7　（補充）ESS 觸發 vs 每步 resample

- **目的**：resample 的頻率會隨資料變化。比較兩種 policy 的成本差異和 speedup 差異。
- **分析**：
  - `resample_count / T` 表示 ESS policy 下多常 resample。
  - 比較同一個 N、同一個 p 下 always 和 ESS 的總時間。
  - E1 兩張 speedup 圖的差異。
- **預期**：
  - ESS policy 下只有一部分步驟會 resample。正確性測試（cv，T = 60）是 29/60 次；
    實際比例以 `resample_count` 為準。
  - ESS policy 的總時間較短；因為 scaling 較差的 resample 佔比也較低，speedup 會略高。

### E8　（延伸）L3 的負載平衡改良：L3d 與 L4

E3 發現 L3 在偏斜權重下不平衡（伺服器 N = 1e6：6 thread 2.01、12 thread 3.04，加速從均勻的 4.0× 掉到 2.5×）。
原因是 L3 平均分配的是**樣本點 u**，但每個 thread 的工作是「寫 N/p 個 a[k]」加上「i 往前走 W_q 步」，
W_q 由權重決定。E8 比較兩種改法，**原本的 L1/L2/L3 都保留**，新 kernel 是另外加的：

| 名稱 | 程式 | 怎麼分工作 | 額外成本 | 能處理的不平衡 |
|---|---|---|---|---|
| L3 | `lookup_L3` | p 段等長的 k，static | p 次二分搜尋 | 無 |
| L3d | `lookup_L3d(…, c)` | c·p 段等長的 k，`schedule(dynamic, 1)`；預設 c = 16 | c·p 次二分搜尋＋每段一次排程同步 | 分散在多段的長走訪；HT／慢核心（動態分配會自動少給慢的 thread） |
| L4 | `lookup_L4` | 把 L2 的 2N−1 **步**（N−1 次前進＋N 次寫出）平均分給 p 個 thread；每個 thread 在自己的起點對角線 d 上二分搜尋最大的 k 使 u[k−1] < C[d−k] | p 次二分搜尋；迴圈每步多一個分支 | 任何權重分佈（每個 thread 的步數相差 ≤ 1）；**不處理**硬體速度不一（HT） |

- **正確性（E0 新增）**：`test_correctness` 的 [4b]：L3d（1/16/1000 段）、L4 在 filter 的 CDF 上和 L2 逐位元相同；
  1800 個壓力測試（N = 1～1e5、5 種權重形狀含全零區段與長間隙、U ∈ {0, 0.5, 0.999}、1～16 thread）；
  u_k 剛好等於 C_i 的平手情況在 1～15 thread（涵蓋所有切點對角線）；filter 用 L3/L3d/L4 的 RMSE 相同。
  已用兩個刻意改錯的版本確認測試抓得到錯：L4 切點條件 `<` 改 `<=`、walk 條件 `<=` 改 `<`，都會 FAIL。
- **新的權重分佈 `gap`**（只給 E8 用，`--dist all` 仍是原本三種）：前 1% 粒子 37% 質量、後 1% 粒子 63%，
  中間 98% 粒子共 0.1%。u = 0.37 對 p ≤ 12 都不在 thread 邊界上，所以 L3 會有**一個 thread 走過約 0.98N 步**；
  L3d 也一樣，因為整段間隙落在**同一段**裡。這是區分 L3d 和 L4 的關鍵分佈。

**要送的 job**（`bash scripts/submit_jobs.sh --loop balance`，四個 job，都遠小於 30 分鐘）：

| job | 內容 | 預估 |
|---|---|---|
| `balance_resample_small` | micro-benchmark，`--set balance`：L2、L3、L3d（c = 4、16、64）、L4；4 種權重；N = 1e3～3e5；REPS = 21 | 約 2 分鐘 |
| `balance_resample_large` | 同上，N = 1e6、3e6、1e7，REPS = 11 | 約 3 分鐘 |
| `balance_e2e_cv` | filter，systematic、平行 scan、policy = always，lookup = L3／L3d／L4，N = 1e5、1e6，REPS = 5（含 seq 基準） | 約 10 分鐘 |
| `balance_e2e_heart` | 同上，heart 軌跡（過程雜訊較大，權重退化程度不同） | 約 10 分鐘 |

畫圖：`python3 scripts/plot_balance.py`（另可加 `--N 1e6 --chunks 16`）→ `results/figs/balance_*.png`、
`balance_summary_micro.csv`、`balance_summary_e2e.csv`。這些檔案名稱不符合 `merge_results.sh` 的 `e2e_*`／`resample_*`，
所以不會混進主實驗的資料。

- **目的**：
  1. L3 的不平衡能不能靠演算法消除？兩種方法各消除哪一種不平衡？
  2. 消除不平衡之後，偏斜權重的加速能不能回到均勻權重的水準？
  3. 均勻權重（本來就平衡）時，新方法的額外成本多大？
  4. 在真正的 filter 裡值不值得換？
- **看什麼**：
  - `balance_threads_N1e6.png`：四種權重 × thread 數。上排是時間（灰色虛線 = L2 單 thread），下排是 imbalance。
  - `balance_speedup_vs_N.png`：p = 6、12 時，相對 L2 的加速隨 N 的變化（虛線 = 理想 p 倍）。
  - `balance_chunks_N1e6.png`：L3d 的段數 c = 4、16、64 對加速的影響，L3、L4 當參考線。
  - `balance_e2e_always.png`：filter 裡的 lookup 加速、`imb_lookup`、整體加速。
  - `balance_summary_micro.csv`：每個設定的 `speedup_vs_L2` 與 `speedup_vs_L3`。
- **理論預期**：
  - **uniform**：L3 本來就平衡，三者時間相近。L4 每一步多一個分支（L3 是緊湊的 while 迴圈），可能慢 0～15%；
    L3d 在小 N 時（例如 N = 1e4、p = 12、c = 16，每段只有約 50 個元素）排程成本明顯，大 N 時可忽略。
  - **peaked、skewed**：L4 的 imbalance 應降到約 1.0～1.1，加速接近 uniform 的曲線
    （N = 1e6、6 thread 從約 2.5× 回到約 4×）。L3d 應介於 L3 和 L4 之間，c 越大越接近 L4。
  - **gap**：
    - L3：時間約為 0.98N（走間隙）+ N/p（寫出），相對 L2 的 2N 步，加速上限約 2 ⁄ (0.98 + 1/p) ≈ 1.7～1.9。
    - L3d：**幾乎沒有改善**，因為整段間隙在同一段裡，那一段的成本不會變。
    - L4：imbalance ≈ 1，加速接近 uniform。這是 L4 相對 L3d 最明確的優勢。
  - **p = 8、10（HT 不對稱）**：有些核心跑 2 個 thread、有些跑 1 個。L4 的步數相等，但慢的 thread 還是慢，
    所以 **uniform 權重下 L4 的 imbalance 在 p = 8 也會大於 1，這部分是純硬體造成的**。L3d 的動態分配能吸收，
    imbalance 應最低。用這一點把「演算法造成的不平衡」和「硬體造成的不平衡」分開。
  - **大 N（≥ 1e6，超過 L3 cache）**：三者都受記憶體頻寬限制，絕對加速都會降。但不平衡時只有一個 thread 在工作，
    用不滿頻寬，所以平衡後仍應有改善。
  - **段數 c**：c 越大，平衡越好、排程與二分搜尋成本越高。預期 c = 16 在大 N 是好的折衷，小 N 時 c = 4 較好。
  - **filter 內**：E3 量到 `imb_lookup` 只有 1.02～1.06，lookup 約占總時間 4%，
    所以 L3d/L4 的 lookup 時間應和 L3 相差 5% 以內，整體時間差 < 1%。heart 軌跡的權重較集中，差距可能稍大，但仍很小。
- **本機 smoke test 的初步觀察**（只看 imbalance；本機是 Intel Core 5 120U，2 個 P-core + 8 個 E-core 的混合架構，
  而且 MinGW 的計時器解析度只有 1 ms，**時間數字不可信**）：N = 1e7、12 thread 時，
  skewed 的 imbalance：L3 2.44 → L3d16 1.72 → L4 1.09；gap：L3 3.21 → L3d16 2.56 → L4 1.10，和預期方向一致。
  uniform 下 L4 的 imbalance 卻有 1.3，正是混合架構下「步數相等、核心速度不同」的效果。
- **不符合預期時的可能原因**：
  - **L4 在 uniform 明顯比 L3 慢（> 15%）**：每步的分支預測失敗。可以改寫成「先用 L3 式的 while 走到下一個寫出點」
    的混合迴圈，但要小心不能超過分到的步數。
  - **L4 平衡了，但偏斜權重的時間沒有變短**：走訪（前進）和寫出的成本不同（前進只讀 C，寫出還要讀 u、寫 a），
    步數相等不代表時間相等。看 imbalance 是否真的接近 1；若是，問題在記憶體頻寬而不是平衡。
  - **L3d 在 gap 也有改善**：間隙剛好被段的邊界切開了（例如改了 c 或 p）。用 `--chunks` 換別的值確認。
  - **小 N 時 L3d、L4 比 L3 慢很多**：額外的二分搜尋和排程成本相對工作量太大，這是預期中的，報告要說明交叉點。
  - **p = 8 時 L3d 沒有比 L4 好**：`OMP_PROC_BIND=close` 讓 thread 的位置固定，動態分配仍能補償；
    若沒有，檢查 `results/machine_info.txt` 確認 HT 的配置。
- **延伸（沒有實作）**：gap 這種情況，L3d 若把 while 換成 galloping search（1、2、4、8… 往前跳再二分），
  長走訪的成本從 W 降到約 2 log W，可以和 L3d 搭配。

---

## 5. 補充分析用的程式碼

IQR、各 stage speedup、gather 頻寬已經由 `plot.py` 產生（`spread.csv`、`stage_speedup*.png/csv`）。
下面 (a)～(c) 只是想直接在終端機看數字時用的；(d) 的成對檢定 `plot.py` 沒有做，需要另外執行（要有 scipy）。

```python
import pandas as pd
d = pd.read_csv("results/e2e.csv")
k = ["mode", "method", "lookup", "scan", "policy", "N", "threads"]

# (a) 量測的穩定度：IQR / median，超過 5% 的設定要注意或重跑
g = d.groupby(k).total
spread = ((g.quantile(.75) - g.quantile(.25)) / g.median()).rename("iqr_rel")
print(spread.describe()); print(spread[spread > 0.05])

# (b) 各 stage 的 speedup（systematic, L3, parallel scan, policy=always）
st = ["predict", "weight", "normalize", "scan_t", "sample", "lookup_t", "gather"]
m = d[d.policy == "always"].groupby(k, as_index=False)[st + ["resample_count"]].median()
seq = m[(m["mode"] == "seq") & (m.method == "systematic")].set_index("N")[st]
omp = m[(m["mode"] == "omp") & (m.method == "systematic") & (m.lookup == "L3") & (m.scan == "par")]
for p, gp in omp.groupby("threads"):
    print(f"--- p={p}\n", (seq / gp.set_index("N")[st]).round(2))

# (c) gather 的實際頻寬（GB/s），每個粒子每次 resample 約 84 B
omp = omp.assign(gather_GBs=84 * omp.N * omp.resample_count / omp.gather / 1e9)
print(omp.pivot_table(index="N", columns="threads", values="gather_GBs").round(1))
```

```python
# (d) 精度：同一個 seed 下 systematic 與 multinomial 的成對比較
import pandas as pd
from scipy.stats import wilcoxon
a = pd.read_csv("results/accuracy.csv")
for (tr, N), g in a.groupby(["traj", "N"]):
    p = g.pivot_table(index="seed", columns="method", values="rmse")
    diff = p.systematic - p.multinomial
    print(tr, N, f"median diff={diff.median():+.4f}", f"p={wilcoxon(diff).pvalue:.3f}")
```

---

## 6. 報告章節對應

| 報告章節 | 內容 |
|---|---|
| Experimental Setup | 第 0 節的表格、thread 綁定、計時方法、重複次數與 median/IQR |
| Correctness | E0 |
| Q1 End-to-end speedup | E1（兩張 speedup 圖、speedup 表）＋E6 |
| Q2 Stage breakdown | E2（breakdown 圖、per-stage speedup 表、gather 頻寬）＋E7 |
| Q3 Resampling methods | E3（lookup 圖、micro-benchmark、imbalance）＋E4（RMSE boxplot、軌跡圖、成對檢定）＋E8（L3 的負載平衡改良） |
| Q4 Prefix scan | E5（crossover 圖、e2e scan gain、Amdahl 計算） |
| Discussion / Limitations | VM 與 HT、Turbo Boost、小 N 的計時雜訊、proposal 中沒有做的部分（stratified resampling、offspring count 統計） |
