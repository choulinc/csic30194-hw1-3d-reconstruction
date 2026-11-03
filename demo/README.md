# HW1 3D Reconstruction Demo

展示第二層 **304 張 RGB-D 影像**的實際重建結果，Mean L2 為 **0.303180 公尺**。
紅線是估計軌跡，黑線是僅供評估的 Ground Truth。

## 旋轉看完整場景

![第二層點雲與軌跡旋轉展示](floor2_rotation.gif)

[下載 MP4 影片](floor2_rotation.mp4?raw=true)

## RGB／深度影像如何累積成地圖

左上是原始 RGB，左下是深度，右側逐步顯示估計姿態所形成的點雲與軌跡。

![RGB-D 影像與逐步累積的重建地圖](floor2_pipeline.gif)

這是已儲存配準結果的加速重播。所有 304 張輸入影像都參與地圖，動畫顯示其中
60 個時間點；原本完整執行時間為 **628.99 秒**。展示點雲為播放而降採樣並移除天花板，
仍可見漂移與未觀測表面。

## 自己拖曳、縮放

[下載互動 3D 展示 ZIP](floor2_interactive.zip?raw=true)，解壓後用瀏覽器開啟
`floor2_interactive.html`。拖曳可旋轉、滾輪可縮放，也能切換俯視與斜視、隱藏軌跡。
HTML 內含繪圖程式與展示資料，不需要安裝 Python，也不需要連網載入額外函式庫。

這份 demo 對應主要 304 張影像的結果；後續 578 張補拍資料與覆蓋核對另見
[完整英文報告](../report.pdf)。

## 重建展示檔案

本機保留原始 capture、配準診斷和 run JSON 時，可執行：

```bash
.venv/bin/python scripts/build_demo.py
```

另外需要 Plotly 才能產生互動 HTML；GIF 使用 Matplotlib 和 Pillow。
來源與顯示設定記錄於 [metadata.json](metadata.json)。
互動繪圖參考 [Plotly 官方文件](https://plotly.com/python/3d-scatter-plots/)。
