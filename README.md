繁體中文 | [English](README.en.md)

# Sagrada：自己的 Gaudi 3 推論引擎

Sagrada 做的事和 vLLM 一樣：把 HuggingFace 模型變成 OpenAI 相容的 API，同時服務很多人。差別是它從零寫起，只為 Intel Gaudi 3 設計，整個引擎約 9,700 行 Python，一個人讀得完、改得動。名字取自高第（Gaudí）的聖家堂。

> **目前狀態（0.2.0rc3.post1，測試版）**
> 測試版，不是正式發行。**Qwen4-35B-A3B-FP8 已在一張 Gaudi 3 上以 128K 上下文實際跑過**（只測文字）：1、4、8、16 個請求同時進行時，輸出 69、170、229、252 tokens/s。做法、數字和已知問題見 [docs/qwen4-gaudi3.md](docs/qwen4-gaudi3.md)。0.1.0 另外跑過 Qwen3.8-27B-FP8。
> GPT-OSS、GLM-5、圖片輸入和多卡只在 CPU 和模擬裝置上驗過，**還沒在真正的 Gaudi 3 上跑過**。
> 所以第一次部署一定要先跑 `sagradactl doctor`，它會在你的卡上把該確認的事一次確認完。做了哪些驗證見 [docs/verification.md](docs/verification.md)。

引擎是自己寫的，沒有搬 vLLM 的程式碼。Gaudi 平台的知識（融合運算怎麼呼叫、哪些寫法會算錯）主要讀自 Intel 維護的 [vllm-gaudi](https://github.com/vllm-project/vllm-gaudi)，每一條和它的出處都列在 [docs/architecture.md](docs/architecture.md#從-intel-的-vllm-學到什麼)。

![一個請求經過三層程序](docs/img/overview.svg)

| 想做的事 | 看哪裡 |
| --- | --- |
| 把服務架起來 | 下面的「部署」 |
| 了解它怎麼運作 | [docs/architecture.md](docs/architecture.md) |
| 調參數、看監控、排除問題 | [docs/operations.md](docs/operations.md) |
| 知道哪些驗證過、哪些沒有 | [docs/verification.md](docs/verification.md) |

## 部署

### 需要什麼

| 項目 | 需求 |
| --- | --- |
| 卡 | Gaudi 3，一次用 1、2、4 或 8 張 |
| 驅動 | 1.24.3。1.23.0 到 1.24.2 也可以試，但只在對應的 PyTorch 上用 CPU 測過 |
| 主機 | Docker 與 compose v2、habana container runtime、`hl-smi`、`curl`；目前的使用者要能執行 `docker` |
| 網路 | 建置映像時要連得到基底映像的來源和 PyPI；執行時不用 |
| 模型 | 本機的 HuggingFace 目錄，safetensors 格式 |

### 步驟

1. **放到主機上**，位置隨意，例如家目錄：

   ```bash
   tar xzf sagrada-0.2.0rc3.post1.tar.gz        # 拿到的是 zip 時：python3 -m zipfile -e sagrada-0.2.0rc3.post1.zip .
   cd sagrada-0.2.0rc3.post1/deploy
   chmod +x sagradactl
   ```

2. **看哪張卡是空的。** 記下 module 那一欄，不是 index。最後一行是這個驅動要用的 `BASE_IMAGE`，也記下來：

   ```bash
   ./sagradactl cards
   ```

3. **填設定。** 至少要改 `MODULES`、`MODEL_ROOT`、`MODEL`、`SERVED_NAME`、`PORT`；驅動不是 1.24.3 時，還要改 `BASE_IMAGE`：

   ```bash
   cp .env.example .env
   vi .env
   ```

4. **檢查與建置。** `check` 不會改任何東西；卡被別的容器占用時會直接擋下：

   ```bash
   ./sagradactl check
   ./sagradactl build
   ```

5. **上機驗收。** 先快速看一次版本與融合運算，再跑完整的。完整的會用一個小模型走過 `.env` 裡那個模型需要的每一種計算，要編譯很多圖，先預留一小時。兩次最後都要看到 `0 failed`：

   ```bash
   ./sagradactl doctor --quick
   ./sagradactl doctor
   ```

   最後一行是報告的位置，在 `deploy/reports/`。有 `FAIL` 就先停在這裡：那份 JSON 已經包含初步的原因（例如「關掉圖編譯就正確」），留著給幫忙的人看。

6. **啟動：**

   ```bash
   ./sagradactl up
   ```

   它會等到模型就緒，再自動問幾題。第一次要編譯所有圖，會比較久；編好的圖會存起來，之後重啟快很多。

![部署順序](docs/img/deploy.svg)

### 確認有沒有成功

`up` 最後會印出 `xxx answers at http://...`。之後隨時可以再確認：

```bash
./sagradactl status     # 狀態與主要指標
./sagradactl smoke      # 再問一次那幾題
curl http://127.0.0.1:8010/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen3-8b", "messages": [{"role": "user", "content": "你好"}]}'
```

`status` 裡的 `graphs_compiled_after_warmup` 應該是 0。不是 0 代表有請求碰到沒編過的形狀，那一步會卡住幾秒。

### 回復

| 情況 | 做法 |
| --- | --- |
| 新設定或新版本有問題 | `./sagradactl rollback`，會先列出差異並詢問，再回到上一份可用設定 |
| 想整個停掉 | `./sagradactl down`，只移除自己的容器；映像、設定、編好的圖都留著 |
| 想完全移除 | `down` 之後自行刪除：`docker volume rm sagrada-recipes`、`docker rmi sagrada:0.2.0rc3.post1`、專案目錄 |

`sagradactl` 只動自己的容器。原本的 vLLM 服務不會被碰到，把 LiteLLM 指回去就回到原狀。

### 從舊版升級

新舊版放在不同目錄，把設定帶過來，映像用新的標籤。舊映像留著，`rollback` 才回得去。第一行改成你現在的版本：

```bash
OLD=~/sagrada-0.1.1/deploy
cd ~/sagrada-0.2.0rc3.post1/deploy && chmod +x sagradactl
cp -a "$OLD/.env" . && cp -a "$OLD/.state" . 2>/dev/null
sed -i 's/^SAGRADA_IMAGE=.*/SAGRADA_IMAGE=sagrada:0.2.0rc3.post1/' .env
./sagradactl check && ./sagradactl build && ./sagradactl up
```

服務會中斷到新版就緒為止。沒有改到的圖不用重編，會比第一次開機快。

### 接到 LiteLLM

```yaml
model_list:
  - model_name: qwen3-8b
    litellm_params:
      model: openai/qwen3-8b            # openai/ 後面接 .env 的 SERVED_NAME
      api_base: http://<Gaudi 主機>:8010/v1
      api_key: os.environ/SAGRADA_API_KEY   # 沒設金鑰就填任意字串
```

## 支援範圍

| 模型家族 | `config.json` 裡的 architectures |
| --- | --- |
| Llama 2 / 3.x、Mistral | `LlamaForCausalLM`、`MistralForCausalLM` |
| Qwen2 / 2.5 / 3 | `Qwen2ForCausalLM`、`Qwen3ForCausalLM` |
| Qwen3 MoE | `Qwen3MoeForCausalLM` |
| Qwen3.5 起的混合架構（線性注意力＋注意力） | `Qwen3_5ForCausalLM`、`Qwen3_5MoeForCausalLM`、對應的 `ForConditionalGeneration` |
| Qwen3-VL 的文字部分 | `Qwen3VLForConditionalGeneration`、`Qwen3VLMoeForConditionalGeneration` |
| GPT-OSS 20B / 120B | `GptOssForCausalLM`。MXFP4 的專家可以不解開直接跑 |
| GLM-5、5.1、5.2、5.3 | `GlmMoeDsaForCausalLM`。官方的 FP8 檔，含稀疏注意力 |
| Qwen4 | `Qwen4ForCausalLM`、`Qwen4MoeForCausalLM`、對應的 `ForConditionalGeneration`、`Qwen4Exp…`。官方的 FP8 檔。測試中 |

| 功能 | 狀態 |
| --- | --- |
| 連續批次、PagedAttention、prefix cache、長 prompt 分段 | 有 |
| 多卡 tensor parallel（1、2、4、8 張） | 有 |
| BF16；載入時動態量化成 FP8；直接讀 FP8 檔；專家用 MXFP4（GPT-OSS） | 有 |
| 串流、`n` 個答案、logprobs、停止字串、各種 penalty | 有 |
| 工具呼叫（hermes、qwen3_coder、GLM、GPT-OSS 的格式）、思考內容分離 | 有 |
| 限制輸出：JSON、JSON schema、regex、grammar、choice | 有 |
| 圖片輸入（Qwen3-VL、3.5、Qwen4；只收 `data:` 內嵌圖片） | 測試中 |
| 影片輸入、LoRA、speculative decoding（含 MTP）、跨主機、embedding | 沒有 |
| DeepSeek、GLM-5.3-Flash | 沒有 |

## 什麼時候用它，什麼時候用官方 vLLM

| | Sagrada | [vllm-gaudi](https://github.com/vllm-project/vllm-gaudi) |
| --- | --- | --- |
| 適合 | 想完全掌握引擎、要改排程或加自己的指標、當教材 | 正式環境、模型種類多、需要圖片或 LoRA |
| 模型與功能 | 上面那幾種 | 多很多 |
| 實機驗證 | 要靠你跑 `doctor` | Intel 持續在做 |
| 程式量 | 約 9,700 行，自己的 | 大型專案，跟著上游走 |

兩邊可以用同一支工具比速度，看數字再決定：

```bash
./sagradactl bench --concurrency 1 8 32                                   # 自己
./sagradactl bench --url http://127.0.0.1:8005 --concurrency 1 8 32       # 現有的 vLLM
```

GPT-OSS-120B 和 GLM-5.3 要用幾張卡、設定怎麼填，見 [docs/operations.md](docs/operations.md#gpt-oss-120b-與-glm-53-的設定)。啟動參數、指標名稱和用戶端程式怎麼搬過來，見 [docs/operations.md](docs/operations.md#從-vllm-搬過來)。

## 專案裡有什麼

```
sagrada/
  cli.py            指令：serve、doctor、smoke、bench、soak
  server/           HTTP API、聊天範本、串流、工具與思考內容解析、監控指標
  core/             引擎：排程、KV 區塊、分桶、多程序執行
  model/            模型結構與權重載入
  runner/           在一張卡上執行步驟計畫、取樣
  backend/          Gaudi 專屬：融合運算、裝置、HCCL、開機自檢
  tools/            doctor、smoke、bench、soak
deploy/             Dockerfile、compose、sagradactl、設定範本
tests/              測試，包含模擬的 Gaudi 裝置
docs/               說明文件；圖由 docs/figures.py 產生
```

## 改了程式之後

在任何有 PyTorch 2.14 的 Linux 上都能測，不需要 Gaudi：

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install torch==2.14.1 && pip install -e '.[test]'
bash tests/sim/build.sh        # 選用：編譯模擬的 Gaudi 裝置，約兩分鐘
pytest
```

沒有執行 `build.sh` 時，需要模擬裝置的測試會自動略過。

## 授權

Apache-2.0，見 [LICENSE](LICENSE) 與 [NOTICE](NOTICE)。
