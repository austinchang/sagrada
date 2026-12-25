# Sagrada 怎麼運作

這份文件從零講起，不需要先懂 vLLM。看完你會知道一個請求從進來到回答經過哪些地方，以及每個設計是為了解決什麼問題。

## 先認識四個詞

| 詞 | 意思 |
| --- | --- |
| token | 模型眼中的「字」。中文一個字大約是一個 token |
| prefill | 把整段 prompt 一次讀進模型。計算量大，一個請求只做一次 |
| decode | 一次產生一個 token，要做幾百次，每次計算量很小 |
| KV cache | 模型讀過每個 token 後留下的筆記。有它，decode 才不用每次重讀全文 |

推論引擎要解決的就是一件事：prefill 和 decode 的脾氣完全不同，KV cache 又很占記憶體，怎麼讓很多請求一起跑，卡還不會閒著。

## 整體長相

![一個請求經過三層程序](img/overview.svg)

為什麼要拆成這麼多程序？Python 同一時間只有一個執行緒在跑。如果切 token、組 JSON 和排程擠在同一個程序，每多一個使用者，卡就多等一點。拆開之後，前面再忙也不會拖到引擎。

任何一層死掉，整個服務就結束並由 Docker 重啟。半死不活的服務最難查，所以不留。

## 連續批次：不要讓位子空著

![連續批次](img/batching.svg)

固定批次像包場：四個人一起進場，最慢的走了才放下一批。連續批次像迴轉壽司：誰吃完誰走，位子馬上給下一位。

排程器每一步都做同樣的事（`core/scheduler.py`）：

1. 正在 decode 的請求，每個都往前一個 token。
2. 剩下的預算（預設 4,096 token）拿來做 prefill。長 prompt 會切段，分好幾步讀完，別人的回答不會因此停頓。
3. KV 記憶體不夠時，請最晚進來的先讓位，等有空間再接著算。它的結果不會變，只是晚一點。

## PagedAttention：筆記本用多少借多少

![KV cache 切成小區塊](img/paged.svg)

如果替每個請求預留最長的空間，記憶體大多是浪費的。所以把 KV 記憶體切成 128 token 一塊，需要時才借。

開頭相同的請求（例如同一段系統提示）直接共用區塊，這就是 **prefix cache**。每一塊有一個指紋，由「前一塊的指紋＋這一塊的 token」算出來；指紋相同，就代表從頭到這裡都一樣，不用重算。請求結束後區塊先留著，真的缺空間才回收最久沒用的。

混合架構（Qwen3.5 起）的線性注意力層沒有 KV，而是一個固定大小的狀態。狀態沒辦法像 KV 那樣只取前半段，所以引擎會在區塊邊界另存快照，下次從快照接著算。

## 分桶：Gaudi 不喜歡沒看過的形狀

![長度補到固定尺寸](img/buckets.svg)

Gaudi 的計算圖是替「固定的張量形狀」編譯的，每張圖都要花時間編。上線之後才編，使用者就會感覺到卡頓。

做法是開機時先把所有會用到的形狀編好，之後每一批都補到最接近的那一格。格子越密，浪費越少，但開機越久。`core/buckets.py` 保證一件事：排程器可能排出來的每一批，都有對應的格子。

| 設定（其餘為預設） | 形狀數 | 適合 |
| --- | --- | --- |
| 預設：32K context、32 個請求 | 378 | 一般情況 |
| `--max-model-len 8192` | 287 | 不需要長文 |
| `--bucket-padding 0.5 --context-bucket-padding 1.0` | 190 | 想縮短開機，接受多一點補白 |
| `--max-num-seqs 128` | 471 | 同時人數很多 |

萬一還是碰到沒編過的形狀，引擎會記錄警告，並把 `graphs_compiled_after_warmup` 加一，不會悄悄變慢。

## 重疊排程：卡不等主機

![重疊排程](img/overlap.svg)

主機準備一步估計要幾毫秒，小模型在卡上算一步也差不多是這個量級，兩邊輪流等就很浪費。重疊排程讓主機在卡計算第 N 步時，先把第 N+1 步準備好。

有些請求要在主機上取樣：限制輸出、penalty、logprobs。這種請求在場時會退回一步一步來，因為下一步要先知道上一個 token 是什麼。

## 多卡：每張卡算一部分，再加起來

每一層的矩陣切成 N 份，各卡算自己那份，再用 HCCL 加總。詞嵌入表和輸出層每張卡都放完整一份，以 80 億參數的模型來說約占一張卡的 3%，換來每一步少兩次卡間通訊。

選卡有一個很容易踩到的坑：

![卡有兩種編號](img/modules.svg)

## GPT-OSS：4 位元的專家、可以不看的注意力

![MXFP4](img/mxfp4.svg)

除了權重格式，它還有三個地方和別的模型不同：

- **Attention sink。** 每個頭多一個假想的 key，它的 value 是零。頭找不到值得看的內容時，可以把注意力放在那裡，等於什麼都不看。分塊計算時，這個 key 一個請求只能算一次，所以每塊各帶 n 分之一。
- **專家有自己的閘門。** gate 和 data 兩種列在權重裡交錯排列，而且有偏移量。分數先挑出前幾名，再做 softmax。
- **回答分頻道。** 模型用特殊 token 標記每一段是思考、給工具的呼叫，還是給使用者的答案。引擎看的是 token 編號，不是文字，所以答案裡剛好提到這些標記也不會被誤認。

## GLM-5：壓縮的 KV 與稀疏注意力

![壓縮筆記](img/latent.svg)

壓縮筆記解決了記憶體，但前文很長時，每個 token 還是要和全部前文比一次。GLM-5 的第二招是先挑重點：

![稀疏注意力](img/sparse.svg)

專家的選法也不同：每個專家各自打分數（sigmoid），加上一個學來的修正值再挑前 8 名；修正值只影響挑誰，不影響權重。

檔案裡編號排在最後一層之後的那一層，是一次猜好幾個 token 用的（MTP）。Sagrada 沒有這個功能，會略過它。

## Gaudi 專屬的部分，以及為什麼要自檢

一般 PyTorch 寫法在 Gaudi 上能跑，但不快。Intel 提供「融合運算」，把一整段計算合成一個指令，例如注意力、RMSNorm、旋轉位置編碼、專家混合、FP8 矩陣乘法。

問題是融合運算的行為會隨軟體版本改變，而且算錯時不會報錯，只會讓回答變差。所以每次開機都先驗一次：

![開機自檢](img/selfcheck.svg)

自檢分兩類，失敗時的處理不同：

| 檢查 | 失敗時 |
| --- | --- |
| 融合運算和取樣 | 換成一般寫法，正確但較慢 |
| 圖與圖之間的資料：寫進去的有沒有留下來、只讀的有沒有被改掉 | 沒有替代品，引擎拒絕啟動並說明原因 |

## 從 Intel 的 vLLM 學到什麼

Intel 在 GitHub 維護的 [vllm-gaudi](https://github.com/vllm-project/vllm-gaudi) 是 vLLM 的 Gaudi 外掛。Sagrada 沒有搬它的程式碼，但平台知識大多從它的原始碼註解讀來，那是 Intel 工程師在實機上踩過的坑。以 0.33.0 版（commit `0a9322b`）為準，下表的檔名除了 `docs/` 開頭的，都在它的 `vllm_gaudi/` 底下。

**會算錯的：**

| 卡或編譯器的問題 | 出處 | Sagrada 的做法 |
| --- | --- | --- |
| 編譯後的整數 `torch.where` 結果是錯的，也不報錯 | `ops/causal_conv1d_pytorch.py` | 整數一律用乘加來選 |
| 圖裡用 int64 算索引會讀到 0；int64 的 gather 編不過 | `ops/granite_causal_conv1d.py`、`ops/hpu_sparse_attn_indexer.py` | 圖裡只用 int32 |
| `transpose` 的結果離開圖時會遺失 | `ops/hpu_gdn_pytorch.py` | 改用 `permute` |
| 編譯器把還要用的輸入記憶體拿去當暫存 | `platform.py` | 關掉 `PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE` |
| 遮罩的一個平面達到 2 GiB，注意力變成 NaN | `extension/ops.py` | 把 query 切成幾段分開算 |
| key 長度剛好是 65,536 以上的 2 的次方，部分結果錯誤 | `extension/utils.py` | 補一塊看不見的內容，避開那個長度 |
| 某一列全部被遮住，注意力變成 NaN | `extension/utils.py` | 補白的位置至少看得到自己 |
| 融合注意力要求 key 和 value 一樣寬 | `attention/backends/hpu_attn.py` | 窄的補零，算完再切掉 |
| 融合的區塊合併，過了滑動視窗後會出錯 | `extension/features.py` | 有滑動視窗的層用一般寫法 |
| 程序裡第一次多執行緒 `cos` 會算錯；卡上的 `sin`、`cos` 在大角度失準 | `ops/hpu_rotary_embedding.py` | 位置表在主機上用 numpy 算 |
| 0 乘 NaN 還是 NaN，清不掉壞掉的狀態 | `ops/causal_conv1d_pytorch.py` | 用選取，不用乘零 |
| 混合架構的狀態用 BF16 計算會壞掉 | `ops/hpu_gdn_pytorch.py` | 全程 FP32 |

**會變慢的：**

| 問題 | 出處 | Sagrada 的做法 |
| --- | --- | --- |
| 主機的檔案快取變多，就被當成記憶體不足，編好的圖被丟掉 | `v1/worker/hpu_weight_page_cache.py` | 門檻調到 100，並計算重新編譯的次數 |
| 混合架構的圖編譯很慢 | `docs/configuration/env_variables.md` | 自動打開 Intel 建議的兩個開關 |
| 編譯器不支援的運算會被拆到圖外執行 | `models/utils.py` | `doctor` 會列出是哪些運算 |

這些都是讀來的，我們沒有在實機上重現過。為了不讓後來的修改再踩進去，測試用的模擬編譯器看到這些寫法會直接報錯。

## 一個請求壞掉，不拖累別人

同一批裡的請求共用一次矩陣乘法。只要其中一個出現 NaN，0 乘 NaN 還是 NaN，整批都會壞。Sagrada 的處理：

1. 合併區塊時跳過壞掉的部分，並記下是哪個請求。那個請求回報錯誤，其他的結果一個 token 都不變。
2. 它用過的 KV 區塊不留在 prefix cache，清成零之後才給下一個請求。
3. 補白用的空間永遠保持為零。

## 限制輸出怎麼做到一定合格

要求 JSON schema 時，引擎不是「拜託」模型，而是在每一步把會違反格式的 token 直接禁掉。

1. API 程序檢查 schema，寫錯就馬上回 400。
2. 取樣端在背景把 schema 編譯成 token 遮罩，這段時間請求在排隊，不影響別人。
3. 每一步套上遮罩再取樣。

兩個細節：會思考的模型，限制從 `</think>` 之後才生效；JSON 裡連續空白最多 40 個，避免模型一直換行到長度用完。

## 想改程式，從哪裡下手

| 想改什麼 | 檔案 | 改完跑哪個測試 |
| --- | --- | --- |
| 排程策略 | `core/scheduler.py` | `tests/test_scheduler.py`，用假裝置跑幾萬步，幾秒就有結果 |
| 加模型 | `model/spec.py`、`model/layers.py` | `tests/test_model_parity.py`，和 HuggingFace 逐 token 比 |
| 換融合運算 | `backend/hpu_kernels.py`、`backend/selfcheck.py` | `tests/test_hpu_path.py`，再上機跑 `doctor` |
| 加 API 欄位 | `server/protocol.py`、`server/app.py` | `tests/test_server.py` |
| 加指標 | `server/metrics.py` | `tests/test_server.py` |
