# Voice2txt

Windows 本機麥克風語音轉文字，使用 [faster-whisper](https://github.com/SYSTRAN/faster-whisper)，辨識全程在本機執行，**執行時不需連網**。

## 免安裝 Python（推薦）
到 [Releases](../../releases) 下載：
1. `Voice2txt-app.zip`（程式，解壓縮）
2. `Voice2txt-model-small.zip`（模型，只需下載一次；解壓縮後把 `models` 資料夾放進 `Voice2txt` 資料夾（內含 `small` 子資料夾））
3. 雙擊 `Voice2txt\Voice2txt.exe`

模型沒放的話，第一次辨識會自動下載（需連網）。

**更新**：程式內按「檢查更新」，只會下載小的 `Voice2txt.exe`，不必重載模型。

## 從原始碼執行
1. 安裝 Python 3.10+（勾選 Add to PATH）
2. 雙擊 `run.bat`（首次會安裝套件並於第一次辨識時下載模型，之後可完全離線）
3. 選模型／語言／麥克風 → 按「開始錄音」
4. 文字即時顯示，並自動存到 `transcripts/時間.txt`（UTF-8）

## 完全離線部署
在有網路的電腦跑過一次，把 `models/` 資料夾連同程式複製到目標電腦即可。

## 模型
| 模型 | 大小 | 速度 | 準確度 |
|---|---|---|---|
| tiny | ~75MB | 最快 | 低 |
| base | ~150MB | 快 | 中 |
| small | ~480MB | 中（建議） | 佳 |
| medium | ~1.5GB | 慢 | 最佳 |

## 打包 exe（選用）
先執行過 `run.bat`，再執行 `build_exe.bat`。

## 轉錄 YouTube／影片聲音
「來源」選「系統音訊(YouTube等)」，即可直接擷取電腦播放的聲音，戴耳機也可用，不需麥克風。
