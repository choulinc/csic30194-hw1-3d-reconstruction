# HW1 — 3D Scene Reconstruction

學號：**B123245028**。

本套件包含指定重建函式、自製 ICP、真實 RGB-D 實驗流程、資料驗證、英文報告與繳交打包工具。**實測數據、成功及失敗的介入比較、兩層重建圖均以 `report.pdf` 為準。** 報告產生器保留所有 run history；缺少必要證據時會明確標示草稿，打包器也只允許 `DRAFT` 檔名。

程式以課程提供的 [HW1 scaffold](https://github.com/HCIS-Lab/physicalai26-hw/tree/main/hw1) 為基礎，來源 commit：`dcf1909d9a083e9e2d8075d0bfd1eabe5f3a994f`。保留官方 `load.py`、`api.py`、ontology 與 simulator；補完 `utils.py`，並在 `reconstruct.py` 增加可追溯的實測結果 JSON、參數與時間紀錄。

## 環境

如果 agent 的沙箱無法連外，請在共用此工作目錄的 Ubuntu 一般終端機執行：

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends libgl1
python3 /home/ubuntu/hw1_3d_reconstruction/scripts/prepare_downloads.py --replica
```

`libgl1` 提供 OpenCV 與 Open3D 均需要的 `libGL.so.1`。此腳本會先檢查系統函式庫，再建立本專案的 `.venv`、安裝重建套件、下載並驗證第一層資料與 Replica 場景，保留壓縮檔的資料夾結構。它不改系統 DNS 或路由、不覆蓋既有資料。完成後可讓 agent 使用 `.venv/bin/python` 接著跑第一層；第二層的 Habitat 環境與擷取仍依下述課程流程建立。

完整資料擷取需要 Linux、Habitat-Sim、Replica 場景。依課程方式建立原始 checkout，再把本套件覆蓋到其 `hw1/`：這會保留 Pixi 使用的 Habitat-Lab submodule。

```bash
git clone --recurse-submodules https://github.com/HCIS-Lab/physicalai26-hw.git
cd physicalai26-hw/hw1
# 將本套件的檔案覆蓋到這個 hw1 目錄，再執行：
pixi install -e habitat
pixi run -e habitat smoke
pixi run -e habitat fetch-replica
```

若只重建既有 RGB-D capture，不需要 Habitat：

```bash
# Ubuntu 的 graphics loader（OpenCV/Open3D/Habitat 需要）：
sudo apt-get update
sudo apt-get install -y --no-install-recommends libgl1 libegl1 libegl-mesa0 libopengl0
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reconstruction.txt
```

下方指令使用課程 Pixi；使用獨立環境時把 `pixi run -e habitat python` 換成 `.venv/bin/python`。另可由正常可連網的終端執行 `python3 scripts/prepare_downloads.py`，建立重建環境並下載題目資料。這次真實配準使用 `.venv` 的 Open3D 0.19.0；擷取使用獨立 `.habitat` 的 Habitat-Sim 0.3.3。環境、資料與 `.deps` 均不放入 ZIP。

## 實作

- 讀取 capture 自己的 `intrinsics.json`，手動以 NumPy 完成 pinhole depth unprojection；不呼叫 Open3D 投影函式。
- Voxel downsampling，法向量半徑 `2v`／最多 30 鄰點，FPFH 半徑 `5v`／最多 100 鄰點。
- Seeded FPFH RANSAC 初始化；required backend 為 Open3D point-to-plane ICP。
- 逐幀估計 current → previous 變換，按順序相乘取得第一個處理影格座標中的軌跡與地圖。
- GT 僅用於評估與顯示；以第一個評估姿態及固定軸轉換統一座標，不以 GT 擬合旋轉、平移或尺度。Mean L2 是逐影格歐氏距離的平均。
- 估計軌跡紅色、GT 黑色；裁切天花板僅作用於顯示地圖。無視窗環境可儲存 Matplotlib 圖。
- 額外的 `my_local_icp_algorithm`：nearest neighbours、距離門檻、Kabsch SVD／reflection correction、自行更新與收斂；不取代 required backend。

預設 registration voxel 為 `0.05 m`，RANSAC／ICP correspondence gate 為 `1.5v`。ICP 最多 100 iterations。`--map-voxel-size 0.03` 僅減少輸出地圖的點數，不改變估計軌跡。精確參數與原始碼雜湊記錄於每次 run JSON。

## 第一層：基線、檢視、介入

從[題目指定連結](https://drive.google.com/file/d/17dnyifA0LOi6CXWGOYgl3db1WSuOOHbl/view?usp=sharing)下載 `first_floor.zip`（90,853,792 bytes），保留原資料夾結構解壓縮。真正 capture 目錄須直接包含 `rgb/`、`depth/`、`intrinsics.json`、`GT_pose.npy`；若壓縮檔多包一層，`--data-dir` 應指向內層 capture。

本次第一層 capture 實際位於 `eval/first_floor/first_floor`，共有 **191** 個影格，檔名編號 **1–191**。它與題目參考圖的 152 影格不是同一影格數；以下以實際下載內容評估。

```bash
pixi run -e habitat python api.py declare \
  --name floor1_v005 --data-dir eval/first_floor/first_floor --floor 1
```

**先編輯** `experiments/floor1_v005/floor1_v005.ttl` 的 label 與 `PREDICTION` 註解，寫下重建前的假設，再執行：

```bash
pixi run -e habitat python reconstruct.py \
  --experiment experiments/floor1_v005 --voxel-size 0.05 --seed 0 --no-vis
pixi run -e habitat python api.py explore experiments/floor1_v005
pixi run -e habitat python scripts/export_verification_plots.py \
  experiments/floor1_v005
```

基線會測量每影格的 `RawPointCount`、`VoxelizedPointYield`，以及每相鄰對的 RANSAC／ICP fitness、RMSE、correspondence count，共八項。完整性檢查通過後才封存，並記錄 baseline run。`api.py explore` 另產生互動 HTML；靜態 PNG 可由 exporter 與報告產生器讀取封存量測輸出。沒有先驗 Pass/Fail 門檻。

檢視圖表與重建失敗片段後，再用觀察到的值帶產生查詢。例如下方 `500`、`0.10` 只是指令格式示範，**必須以實際證據決定，不能宣稱是已驗證最佳值**：

```bash
pixi run -e habitat python scripts/create_selection_query.py \
  --experiment-name floor1_v005 \
  --first-frame 1 --min-yield 500 --min-fitness 0.10 \
  --reason "Replace with the observed baseline factor pattern and hypothesis" \
  --out experiments/floor1_v005/queries/support_v1.rq
pixi run -e habitat python api.py query experiments/floor1_v005 \
  --query-file experiments/floor1_v005/queries/support_v1.rq
pixi run -e habitat python reconstruct.py \
  --experiment experiments/floor1_v005 \
  --selection-query experiments/floor1_v005/queries/support_v1.rq \
  --no-vis --write --run-note "Replace with the evidence-backed intervention reason"
```

`--first-frame` 應填實際 capture 最早的數字檔名。保留它可維持共同參考。刪除影格會產生較大的橋接位移，必須重新配準；原始相鄰對量測維持不變。**封存後 rerun 預設不寫入，selected run 要加 `--write`。** 改 voxel／backend 等處理方式請建立新 experiment；不要改封存 declaration。不能用 GT 數值挑選影格。

## 第二層：自行擷取後重複同一工作流程

```bash
pixi run -e habitat python load.py \
  --config configs/second_floor.yaml \
  --output-root eval/_data/second_floor/B123245028
```

`w/s` 前後移動、`a/d` 轉向、`c` 或空白鍵擷取、`q` 或 Esc 結束。以短步伐維持影格重疊，覆蓋主要房間、走道、轉角並記錄路線；避免只重建一小塊區域。保留原始不確定性設定，除非另有清楚宣告的比較實驗。

本次另以 `scripts/collect_second_floor.py` 自行建立第二層導覽路線，沒有重播外來 GT 軌跡。它使用場景 navmesh 確認上層高度、選取空間分散的 waypoint，並由 Habitat 的 follower 執行設定中的 0.2 m 移動／6° 轉向。保留課程 `Engine`、`ZoneScheduler`、深度雜訊及空間不確定性處理；感測器姿態只儲存為事後評估 GT。路線、實際影格數、進入各區域次數與未到達 waypoint 都記錄於 `capture_route.json`，報告會交代覆蓋限制。

```bash
# 正常可連網終端安裝獨立 headless Habitat-Sim 環境：
python3 scripts/prepare_habitat.py
.habitat/bin/python scripts/collect_second_floor.py \
  --config configs/second_floor.yaml \
  --output eval/_data/second_floor/B123245028_auto \
  --seed 28 --max-frames 320 --software-rendering
```

有 GPU/EGL 時可省略 `--software-rendering`。程式拒絕覆蓋既有 capture；以新輸出路徑重新收集。自動擷取仍是本次實際 simulation observation，並非以點雲或 GT 合成重建結果。

針對原 capture 的近牆幾何退化，另收集廣角版本，將 HFOV 從 90° 改為 120°、waypoint stand-off 從 0.35 m 改為 0.9 m；雜訊模型、空間區域、相機外參及動作幅度維持原設定：

```bash
.habitat/bin/python scripts/collect_second_floor.py \
  --config configs/second_floor_wide.yaml \
  --output eval/_data/second_floor/B123245028_wide \
  --seed 28 --max-frames 400 --goal-radius 0.9 --software-rendering
```

原始與廣角 capture 的實際路線／區域暴露不同，不能把所有差異單獨歸因於 HFOV。兩組資料各自建立 experiment、baseline、selection，所有嘗試保留於比較表。

另外的 `scripts/reconstruct_planar.py` 是**獨立實驗處理**，不改動 `utils.py` 的預設 six-DoF 方法。它保留 FPFH/RANSAC 與 native point-to-plane ICP，測試 coarse／identity 兩個初始值，再投影至 yaw-only、零垂直位移並重新計算 fitness/RMSE。每對影格的 0.35 m／20° 物理界限來自 level camera、平坦上層及擷取動作設定，不讀取 GT。只允許完整連續 capture；有 gap、錯誤 calibration，或兩個候選都違反界限時會明確停止。這個 prior 不適用於任意 six-DoF 相機移動。

```bash
# 先依一般方式宣告一個新 experiment，並在封存前寫明 planar prior 與 bounds。
.venv/bin/python scripts/reconstruct_planar.py \
  --experiment experiments/floor2_wide_planar \
  --acquisition-config configs/second_floor_wide.yaml \
  --voxel-size 0.08 --seed 0 --no-vis
```

此處的 selected run 使用「保留全部影格」查詢作為控制，檢查同一 treatment 的可重現性；不能宣稱是影格篩選帶來的改善。所選候選及投影前後真實 metrics 另存診斷檔供本機檢查。

使用實際輸出 capture 路徑執行 `api.py declare --name floor2_v005 --floor 2 ...`，再重複 baseline、plots、介入與 `--write` selected。記錄 capture 路徑、路線、影格數。可用另一個新 experiment 測試 `0.03` 或 `0.08 m` voxel；`my_icp` 比較也必須在 declaration 記錄 backend，詳見 [官方流程說明](docs/e2e-workflow.md)。

## 報告與繳交

每次執行產生 `experiments/<name>/results_<mode>_<timestamp>.json` 與對應圖片；包含實測 Mean L2、影格數、runtime、參數、來源與 query 雜湊。報告產生器預設讀取這些 JSON，加入真實圖片與八項 factor timeline。尚無真實結果時會明確輸出草稿，絕不補上虛構數字。

完成實驗後建立 `analysis.json`，放入以下自行根據證據撰寫的內容：

```json
{
  "observed_findings": [],
  "limitations": [],
  "phase2_capture": {"path": "", "route": "", "frame_count": 0},
  "implementation_checks": []
}
```

`observed_findings` 要解釋介入理由、前後差異、失敗片段與兩層比較；`phase2_capture` 填實際紀錄。可使用多個 `--run PATH` 或 `--runs 'GLOB'` 明確選擇要比較的測試；同時討論 retained fraction、覆蓋範圍與跨 gap 的配準風險。

`run_labels` 可依 run JSON 檔名提供簡短表格名稱；`figure_runs` 指定要展示的 run JSON 檔名，所有被讀入的嘗試仍保留於數據表。`verification_experiments` 可指定要展示 factor plots 的實驗名稱。報告優先使用 `artifacts/bonus_icp_full.json` 的完整 191-frame ICP 比較；較早的 `artifacts/bonus_icp.json` 32-frame prefix 僅留作本機探索記錄。相同輸入、voxel、seed、map 設定與完全相同的 RANSAC 初始值下，比較 Open3D point-to-plane 與自製 Kabsch point-to-point ICP。重做完整比較可執行：

```bash
.venv/bin/python scripts/benchmark_icp.py \
  --capture eval/first_floor/first_floor --frame-count 191 \
  --voxel-size 0.08 --seed 0 --build-cloud \
  --out artifacts/bonus_icp_full.json
```

```bash
pixi run -e habitat python scripts/build_report.py \
  --student-id B123245028 --analysis analysis.json
pixi run -e habitat python scripts/package_submission.py --student-id B123245028
```

完整性尚不足時，以 `--draft` 產生 `B123245028_hw1_DRAFT.zip`。完成版檔名為 `B123245028_hw1.zip`。打包器保留必要 source、設定、說明與 report，確保 ZIP 根目錄直接包含 `load.py`、`reconstruct.py`、`utils.py`、`api.py`、`ontology/hw1.ttl`、`report.pdf`、`README.md`；排除 captures、Replica、experiment Turtle、診斷輸出、`.deps` 與 cache。

## 驗證範圍

```bash
.venv/bin/python tests/run_validation.py
# 完整環境可用：
pixi run -e habitat python -m unittest discover -s tests -p 'test_*.py'
```

本次完整環境驗證 **24/24 通過、0 skip**。合約測試檢查手動幾何、座標、pose composition、callbacks、資料比例、影格索引、空影格及自製 ICP；部分使用 Open3D／OpenCV test doubles。另有真正 Open3D 的 unprojection／FPFH／point-to-plane ICP smoke test，以及真正 RDFLib 的封存／SPARQL／run roundtrip／plot exporter 檢查。這些 synthetic fixture 測試不能當作 apartment_0 的品質證明；真實配準品質另以報告中的實測 run 評估。
