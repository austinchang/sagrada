繁體中文 | [English](en/qwen4-gaudi3.md)

# Qwen4-35B-A3B-FP8 在一張 Gaudi 3 上

2026-12-26 實測。一張 HL-338（128 GB）、驅動 1.24.1、FP8 權重、128K 上下文、最多同時 16 個請求、只測文字。計算混用 FP8、BF16 和少量 FP32。

## 結果

壓測：輸入 1,024、輸出 256 tokens。

| 同時人數 | rc2（32K） | 現在（128K） | 每個 token | 等第一個字（中位數） |
|---|---|---|---|---|
| 1 | 32.8 tok/s | **68.9** | 14.0 ms | 0.16 秒 |
| 4 | 55.6 | **170.0** | 21.9 ms | 0.43 秒 |
| 8 | 68.8 | **229.1** | 32.6 ms | 0.61 秒 |
| 16 | 188.2 | **252.5** | 60.0 ms | 0.95 秒 |

| 檢查 | 結果 |
|---|---|
| 長文找字 | 32K 4/4、128K 4/4 |
| 壓測 128 個請求 | 0 失敗 |
| 簡答 | 7/8 |
| 寫程式、工具呼叫、多輪對話、中文長文 | 正常 |
| 12 人同時問乘法 | 24/24 |
| `doctor` | 35 過、5 警告、0 失敗 |
| 啟動時間 | 約 14–15 分鐘 |

## 修了什麼

「這次修改」指 0.2.0rc3.post1。

| 問題 | 原因 | 修法 | 效果 | 來源 |
|---|---|---|---|---|
| 人少時慢 | 每步都算過全部 256 個專家；「只取選中專家」的舊寫法又更慢 | 只取選中的專家，改成「橫列 × 轉置矩陣」，用 BF16 | 每層 0.83 → 0.06 ms（1 token） | 這次修改 |
| DeltaNet 慢 | 卷積狀態最內層只有 3–4 個數，向量引擎吃不滿 | 通道放最後一維 | 每層 0.94 → 0.37 ms（批次 16） | 這次修改 |
| 128K 記憶體不足 | prefill 每塊太大 | 上下文越長，每塊越小 | 128K 能啟動 | rc3 |
| 專家評分同分 | BF16 精度不夠 | 改用 FP32 | 沒單獨量 | rc3 |

整步 decode（ms）：

| 批次 | 1 | 2 | 4 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|
| rc3 原版 | 41.33 | 44.14 | 46.61 | 44.16 | 61.65 | 73.63 |
| 修改後 | 13.98 | 17.71 | 21.64 | 31.57 | 51.53 | 58.77 |

### 程式改了哪裡

只動 2 個檔案，共 +33／−10 行。

| 檔案 | 位置 | 原本 | 改成 |
|---|---|---|---|
| `sagrada/backend/hpu_kernels.py` | 新增 `HpuKernels.moe_by_token` | 沿用通用版：矩陣 × 直行 | Gaudi 專用版：橫列 × 轉置矩陣，資料用 BF16 |
| `sagrada/model/layers.py` | `MoE.FEW` | `0.0`，一律算全部專家 | `0.5`，選中的專家數不超過總數一半時，只取選中的 |
| `sagrada/model/layers.py` | `DeltaNet.conv_shape` | （通道, 3） | （3, 通道） |
| `sagrada/model/layers.py` | `DeltaNet.prefill` | 讀寫卷積狀態時各轉置一次 | 不用轉置，直接接上 |
| `sagrada/model/layers.py` | `DeltaNet.decode` | 沿最後一維（4 個數）加總 | 沿時間那一維加總，向量引擎沿通道運算 |

**`moe_by_token` 的步驟：**

1. 用 `index_select` 只取出每個 token 選中的 8 個專家，FP8 權重轉成 BF16。
2. 同一個 token 的 8 個專家併成一個大矩陣，一次乘完 gate 和 up。
3. 乘回 FP8 的縮放倍率，做 activation，再乘 down。
4. 依專家權重用 FP32 加總，最後轉回原本的型別。

**`FEW = 0.5` 的意思：** 256 個專家、每個 token 選 8 個，所以一步 16 個 token 以內（16 × 8 = 128）走新路徑，超過就走原本的融合運算。32 個 token 時新路徑仍較快，但工作記憶體要兩倍，所以停在 0.5。

**兩項修改都不改變模型的算法**，只改計算的方式和資料排列。新的 `moe_by_token` 相對誤差最多 0.0002，自檢上限是 0.02。

### 各段計時

MoE 單獨計時（ms／層）：

| tokens | 1 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|
| 舊的只取選中專家 | 0.338 | 2.041 | 3.326 | 2.865 | – | 5.152 |
| **新的只取選中專家** | **0.063** | **0.322** | **0.519** | **0.641** | 1.450 | 1.271 |
| 融合運算（全部專家） | 0.828 | 0.804 | 0.982 | 1.313 | 1.884 | 2.419 |

DeltaNet mixer 單獨計時（ms／層）：

| 批次 | 1 | 4 | 8 | 16 |
|---|---|---|---|---|
| 舊排列 | 0.129 | 0.232 | 0.553 | 0.936 |
| **新排列** | **0.080** | **0.121** | **0.220** | **0.366** |

**試過但沒用的：**

- 整段用 FP8 算選中的專家：16 tokens 時更快，但誤差約 0.044，超過自檢上限 0.02。
- attention 切片：比較省記憶體，但 128K prefill 由 35.57 秒變成 38.29 秒。

向量引擎的說明：[Gaudi TPC Programming Model](https://docs.habana.ai/en/latest/TPC/TPC_User_Guide/TPC_Programming_Model.html)

## 設定

`deploy/.env` 裡和預設不同的部分。`MODULES` 用 `./sagradactl cards` 查，`BASE_IMAGE` 要和驅動同版：

```ini
MODULES=7
MODEL_ROOT=/data/models
MODEL=Qwen4-35B-A3B-FP8
SERVED_NAME=qwen4-35b-a3b
MAX_MODEL_LEN=131072
MAX_NUM_SEQS=16
EXTRA_ARGS=--language-model-only
BASE_IMAGE=intel/gaudi-pytorch-installer:1.24.1-482-ptfork-2.11.0-ubuntu24.04
```

第一次先用 `MAX_MODEL_LEN=32768`，成功了再改成 131072。步驟見 [rc-test.md](rc-test.md)。

## 已知問題

- 和 CPU FP32 參考答案對照的 6 題，有 3 題在 16 個 token 內就不同。其中一題 700 token 的 prompt，逐 token 生成和整段重算的結果不一致，原因還沒找到。
- `doctor` 35 項通過、5 個警告、0 失敗。警告是 `prompt_attention` 搭配 attention sinks 的誤差超標（2 個），和 `operators` 沒檢查成（3 個）。
- 單元測試 5 項失敗：`test_a_constraint_that_never_gets_ready_fails_alone[2]` 和 `gpt-oss` 的 HuggingFace 對照在 0.2.0rc3 也失敗；兩項 `test_on_a_simulated_card` 需要先建模擬裝置；`test_vllm_metrics` 時好時壞，0.2.0rc3 也一樣。
- 還沒測：多卡、圖片輸入、長時間穩定度。
- `MoE.FEW = 0.5` 只對這個模型和單卡量過，換模型或卡數要重新量。
