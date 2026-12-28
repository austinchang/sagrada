繁體中文 | [English](en/operations.md)

# 日常操作

## 設定檔（deploy/.env）

| 設定 | 說明 | 什麼時候改 |
| --- | --- | --- |
| `MODULES` | 用哪幾張卡，填 module id | 換卡、改用多卡 |
| `MODEL_ROOT`、`MODEL` | 模型根目錄、模型目錄名稱。`MODEL_ROOT` 指到 HuggingFace 的快取（`.../hub`）時，`MODEL` 可以直接寫 `Qwen/Qwen3-8B` | 換模型 |
| `SERVED_NAME` | 用戶端用的名稱 | 換模型 |
| `PORT`、`BIND` | 對外的埠與位址 | 埠衝突 |
| `SAGRADA_API_KEY` | API 金鑰，可用逗號分隔多把 | 對外開放前一定要設 |
| `MAX_MODEL_LEN` | 最長 context | 越長，開機越久，也越占 KV 記憶體 |
| `MAX_NUM_SEQS` | 同時產生的請求數上限 | 見下面的「調校」 |
| `MAX_NUM_BATCHED_TOKENS` | 每一步最多 prefill 幾個 token | 見下面的「調校」 |
| `MEMORY_UTILIZATION` | 載入模型後，剩餘記憶體可用的比例 | 記憶體不足時調低 |
| `EXTRA_ARGS` | 其他 `sagrada serve` 參數 | 例如 `--quantization fp8` |

改完執行 `./sagradactl up`，它會重建容器並重新確認一次。服務會中斷，直到模型重新就緒。

完整的參數清單：

```bash
docker run --rm --entrypoint sagrada sagrada:0.2.0rc3.post1 serve --help
```

## 從 vLLM 搬過來

| 現有的東西 | 能不能直接用 |
| --- | --- |
| 啟動參數 | 名稱和意思都照 vLLM，寫成 `--max_model_len` 或 `--max-model-len 32K` 也可以 |
| 在這裡沒有意義的參數，例如 `--swap-space`、`--download-dir`、`--distributed-executor-backend` | 可以留著，啟動時會在記錄裡寫明 `has no effect here` 和原因 |
| 會改變結果、但這裡做不到的參數，例如 `--quantization inc`、`--speculative-config`、`--pipeline-parallel-size 2` | 啟動時直接報錯，不會假裝有效 |
| `VLLM_API_KEY` | 可以，和 `SAGRADA_API_KEY` 意思一樣 |
| 其他 `VLLM_` 開頭的環境變數，例如分桶設定 | 沒有作用，啟動時會列出來 |
| 用戶端程式（OpenAI 函式庫、LiteLLM） | 改 base URL 就好 |
| Grafana 面板、警報、自動擴縮 | `/metrics` 同時提供 vLLM 的指標名稱（`vllm:num_requests_waiting` 等 19 個） |

## GPT-OSS-120B 與 GLM-5.3 的設定

| 模型 | `MODULES` | `EXTRA_ARGS` | 每張卡的權重 | 剩下約可放多少 KV |
| --- | --- | --- | --- | --- |
| GPT-OSS-120B | 1 張 | `--quantization mxfp4` | 62 GiB | 75 萬 token |
| GPT-OSS-120B，解成 BF16 | 2 張 | 不用加 | 111 GiB | 35 萬 token |
| GLM-5.3（官方 FP8 檔） | 8 張 | 不用加 | 93 GiB | 30 萬 token |

記憶體是照檔案內容和公式算的，實際以啟動記錄裡 `KV cache` 那一行為準。放不下時，載入前就會報錯並說明差多少，不會等讀完幾百 GB 才失敗。

- **`MAX_MODEL_LEN` 要自己設。** 兩個模型都支援很長的 context，但越長，開機要編的圖越多。先用 32768 確認能跑，再往上調。
- **思考強度**用請求的 `reasoning_effort` 決定：GPT-OSS 是 `low`、`medium`、`high`；GLM-5.3 是 `low`、`high`、`max`，不寫就是 `max`。
- **回答格式**會照 chat template 自動選。要自己指定，名稱和 vLLM 相同：GPT-OSS 用 `--reasoning-parser openai_gptoss --tool-call-parser openai`，GLM 用 `glm45` 或 `glm47`。

## 前面有 nginx 時

nginx 的預設值有兩個會出問題：請求超過 1 MB 會被它擋成 413，非串流的請求等超過 60 秒會被切斷。這份設定實際測過：

```nginx
upstream sagrada {
    server 127.0.0.1:8010;
    keepalive 32;
}
server {
    listen 8080;
    client_max_body_size 32m;
    location / {
        proxy_pass http://sagrada;
        proxy_http_version 1.1;
        proxy_set_header Connection "";
        proxy_set_header Host $host;
        proxy_set_header X-Request-Id $request_id;
        proxy_read_timeout 600s;
    }
}
```

- 串流不用另外關掉緩衝，服務會在回應裡告訴 nginx。排隊久的串流每 15 秒會收到一行註解，不會被當成斷線。
- 要放在子路徑底下，例如 `/llm/`，在 `EXTRA_ARGS` 加 `--root-path /llm`。
- 每個回應都帶 `X-Request-Id`，用上面的設定就會和 nginx 記錄裡的編號相同。

## 出問題時會發生什麼

| 狀況 | 服務怎麼做 |
| --- | --- |
| 卡或編譯器卡住不動 | 60 秒沒有進度，`/health` 改回 503 `stalled`。300 秒後把每個程序停在哪一行寫進記錄，再結束，由 Docker 重啟。用 `--stall-timeout` 調整 |
| 引擎或某張卡的程序死掉 | 進行中的請求收到錯誤，服務結束，由 Docker 重啟 |
| 請求太多 | 排隊超過 1,024 個就回 503，並附上 `Retry-After`。用 `--max-waiting` 調整 |
| 用戶端斷線或不再接收 | 斷線馬上釋放位子；完全不收資料的連線 300 秒後關掉 |
| JSON schema 或 regex 太複雜 | 編譯超過 30 秒就拒絕這個請求，其他人不受影響 |
| 請求內容有問題 | 回 400 和原因。單一請求不會影響引擎 |
| 收到停止信號 | 不再接新請求，進行中的最多再跑 60 秒。用 `--shutdown-timeout` 調整 |

## 調校

| 現象 | 先看 | 可以試 |
| --- | --- | --- |
| 第一個字很慢 | `requests_waiting` 是否大於 0 | 有人在排隊：調高 `MAX_NUM_SEQS`，或加卡 |
| 有長 prompt 進來時，別人的字會停頓 | `time_per_output_token_seconds` | 調低 `MAX_NUM_BATCHED_TOKENS`，例如 2048 |
| 總吞吐量不夠 | `batch_efficiency_ratio` | 低於 0.7：把 `--bucket-padding` 調小 |
| `preemptions` 一直增加 | `kv_cache_usage_ratio` 是否接近 1 | KV 不夠：調低 `MAX_NUM_SEQS` 或 `MAX_MODEL_LEN`，或加卡 |
| 開機太久 | 記錄裡的 warm-up 秒數 | `--bucket-padding 0.5 --context-bucket-padding 1.0`，形狀數約減半 |

改之前先跑一次 `./sagradactl bench` 留底，改完再跑一次比較。

正式開放前，掛著跑一晚。它混合長短 prompt、串流、中途離開、JSON 輸出和錯誤請求，最後檢查答案有沒有變、記憶體有沒有一直長、速度有沒有變慢：

```bash
./sagradactl soak --hours 8
```

## 監控

`http://主機:埠/metrics` 是 Prometheus 格式，不需要金鑰。名稱前面都有 `sagrada_`；同樣的數字也用 vLLM 的名稱（`vllm:` 開頭）再列一次。

| 指標 | 意思 | 正常值 |
| --- | --- | --- |
| `requests_running`、`requests_waiting` | 正在跑、在排隊的請求 | 排隊長期大於 0 代表容量不夠 |
| `kv_cache_usage_ratio` | KV 記憶體使用率 | 長期超過 0.9 就會開始讓位 |
| `graphs_compiled_after_warmup` | 開機後才編譯的圖，包括編好又被丟掉、重新編譯的 | 0 |
| `preemptions` | 被要求讓位的累計次數 | 緩慢增加可以接受 |
| `batch_efficiency_ratio` | 每一批裡真正有用的 token 比例 | 0.7 以上 |
| `engine_stalled_seconds` | 有工作卻沒有進度的時間 | 接近 0；設警報的話，30 秒是合理的門檻 |
| `time_to_first_token_seconds` | 等到第一個字的時間，等於排隊（`queue_time_seconds`）加讀 prompt（`prefill_time_seconds`） | 依你的需求 |
| `token_gap_seconds` | 兩個字之間的間隔，看得出停頓 | 依你的需求 |
| `time_per_output_token_seconds` | 每個請求平均的字間隔 | 依你的需求 |
| `host_memory_bytes` | API、引擎、每張卡的程序各用多少主機記憶體 | 開始的幾小時會長一點，之後持平 |
| `prompt_tokens_cached_total` | prefix cache 省下的 token | 有共用系統提示時應持續增加 |
| `requests_total{reason="error"}` | 失敗的請求 | 0 |

`/health` 只有在能服務時才回 200，適合給負載平衡器用。其他時候回 503，內容是 `loading`（載入中）、`stalled`（卡住）或 `failed`（已經失敗，正要結束）。

## 疑難排解

| 訊息或現象 | 原因 | 處理 |
| --- | --- | --- |
| `belongs to the running container ...` | 卡被另一個容器占用 | `./sagradactl cards` 找空的卡，改 `MODULES` |
| `MiB in use by a process outside of the containers` | 有不在容器裡的程式占著卡 | 在主機上用 `sudo hl-smi` 看是誰 |
| `different releases` | 驅動和映像版本不同 | 照它印出的那一行改 `BASE_IMAGE`，換新標籤重建 |
| `is not supported by Gaudi` | 兩張或四張卡的組合不在支援範圍 | 照訊息列出的組合選 |
| `The card numbering has probably changed` | 重開機後 index 變了 | 再執行一次 `./sagradactl up` |
| `kernel check ... DISABLED` | 某個融合運算在這張卡上不正確 | 服務仍然正確但較慢；把 doctor 報告留下來 |
| `compiled graphs do not behave as the engine needs` | 編好的圖會弄丟或弄壞圖外的資料，答案會是錯的，所以不啟動 | 跑 `doctor` 留報告；急用時加 `--enforce-eager`，會慢很多 |
| `the bridge has compiled N graphs again` | 主機記憶體不足，編好的圖被丟掉又重編 | 看主機剩多少記憶體；確認沒有把 `PT_HPU_HOST_MEMORY_THRESHOLD_PERCENT` 設成別的值 |
| 請求失敗，`the model produced non-finite logits` | 這個請求的計算出現 NaN，只有它受影響 | 偶發可以重試；同一個 prompt 每次都這樣，留下 prompt 來查 |
| 部署後的提問出現 `gave no answer within 300 s` | 服務在跑，但太慢 | 看記錄裡有沒有 `DISABLED`，以及 `graphs_compiled_after_warmup` 是不是 0 |
| `This user cannot reach Docker` | 目前的使用者不能執行 `docker` | 加 `sudo`，或請管理員把你加進 `docker` 群組 |
| `only N KV blocks fit` | 模型載入後剩下的記憶體不夠 | 調低 `MAX_MODEL_LEN`、改用 FP8，或加卡 |
| `was not covered by warm-up` | 碰到沒編過的形狀 | 不影響正確性；記下訊息中的形狀，那是引擎的錯，值得修 |
| 請求回 503 `overloaded` | 排隊超過 `--max-waiting`，預設 1,024 | 用戶端稍後重試，或提高上限 |
| 記錄出現 `no progress for`，服務重啟 | 引擎卡住超過 300 秒 | 訊息後面是每個程序停住的位置，連同 `dmesg` 一起留下來 |
| 請求回 400 `the constraints of this request together allow no token` | 請求自己的條件互相矛盾，例如禁止了所有的字 | 檢查 `stop_token_ids`、`min_tokens`、`logit_bias` 的組合 |
| `has links to files outside of MODEL_ROOT` | 模型目錄裡是連結，指向容器看不到的地方 | 把 `MODEL_ROOT` 改成同時包含兩邊的目錄；HuggingFace 快取請指到 `hub` |
| 請求回 400 `maximum context length` | prompt 太長 | 縮短 prompt，或提高 `MAX_MODEL_LEN` |

看記錄：`./sagradactl logs`。時間是 UTC，加 8 小時才是台灣時間。要更詳細，在 `.env` 設 `LOG_LEVEL=DEBUG` 再 `up`。

## 安全

- 沒設 `SAGRADA_API_KEY` 時，任何連得到這個埠的人都能使用。
- `/health`、`/metrics`、`/version`、`/docs` 永遠不需要金鑰，不要直接對外網開放。
- 模型目錄以唯讀方式掛載。引擎不會連外網，也不會執行模型附帶的程式碼，除非加上 `--trust-remote-code`。
- 請求裡自帶的聊天範本預設會被拒絕，因為範本等於是在伺服器上執行的程式。
