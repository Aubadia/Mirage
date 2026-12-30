# 從資料庫的一筆呼叫到可測的函數

[回總覽](README.md) · 下一步看[微分判定](comparison.md)

以 `torch.abs(x)` 為例，NablaFuzz 需要知道怎麼呼叫它、哪些輸入可以求導，以及如何造出新的 `x`。它從資料庫拿到前兩者的線索，實際數值留到測試時才生成。**變異**指在生成前改動這份參數描述。程式還會嘗試從其他呼叫抽出同名參數來替換原值，下文稱為「借值」。

## 資料庫裡有什麼

MongoDB 把一筆有欄位的資料稱為**文件**，一組文件稱為**集合**。隨附的 [torch 備份](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/dump/torch/) 每個集合都有一個 `.bson` 檔，裡面是二進位編碼的文件，另有 `.metadata.json` 記集合名稱和索引等設定。

以下數量按備份逐檔統計。測試以集合名開頭為 `torch.` 的 **1,094 個 API** 為目標，其中 439 個是 `torch.Tensor.*` 方法。

| 集合 | 文件數 | 一筆存什麼 | 測試何時讀 |
| --- | ---: | --- | --- |
| `torch.*`，每個 API 一個集合 | 25,287 | 一次呼叫的參數，有時還有輸出描述 | 處理一個 API 前讀完它的紀錄，再從記憶體抽樣 |
| `api_args` | 1,583 | `api` 及依序排列的 `args`，每個參數有名稱、是否選填、是否須具名、型別、預設值和說明 | 建立 `TorchAPI` 時，決定怎麼把紀錄填進函數 |
| `signature` | 1,574 | `api` 及依序排列的參數名稱 `args` | 從資料庫借值時，將參數位置與名稱互換 |
| `similarity` | 1,601 | 以 `(api, arg)` 查候選 API 陣列 `APIs` 及對應抽樣機率 `probs` | 決定去哪個集合借值，共涵蓋 456 個 API |
| `argVS` | 465 | 按 API 和參數分組的歷史值陣列 | 這條測試路徑沒有讀取 |

**三種呼叫的真實例子**如下，均取自各檔第一筆，省略資料庫識別碼 `_id`。`shape` 是每個維度的長度，`dtype` 是元素型別。表中用 `T(a,b)` 表示形狀 `[a,b]`、型別 `torch.float32` 的張量描述。

| API | 紀錄欄位 | 生成的呼叫形式 |
| --- | --- | --- |
| [torch.abs](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/dump/torch/torch.abs.bson) | `parameter:0 = T(3312,3312)`，`output_signature = T(3312,3312)` | `torch.abs(input)` |
| [torch.Tensor.abs](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/dump/torch/torch.Tensor.abs.bson) | `_input_tensor = T(3312,3312)` | `_input_tensor.abs()` |
| [torch.nn.Linear](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/dump/torch/torch.nn.Linear.bson) | `parameter:0 = 64`，`parameter:1 = 64`，`input_signature = [T(2708,64)]`，輸出為 `T(2708,64)` | 先建 `layer = torch.nn.Linear(64,64,device='cpu')`，再呼叫 `layer(input_0)` |

`parameter:i` 表示按位置傳入的第 `i` 個參數，從 0 開始。具名參數直接以名字存放。類別把「建立物件時的參數」和「之後呼叫物件時的輸入」分開，後者放在 `input_signature`。生成程式會丟掉 `output_signature`，因為新的輸入可能連形狀都不同。

來源見 [資料庫讀取](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/database.py#L96-L115)、[目標清單](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/database.py#L160-L177)、[參數欄位](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/argdef.py#L7-L29)及[紀錄轉換](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_api.py#L1128-L1135)。

## 如何選參數、借值與變異

```mermaid
flowchart TD
    A["一筆呼叫紀錄"] --> C["依位置或名稱把參數綁到定義"]
    B["api_args 參數定義"] --> C
    C --> D["隨機選一個欄位，可重複選"]
    D --> E["有 20% 機會嘗試改型別"]
    E --> F{"本輪嘗試從資料庫借值嗎？"}
    F -->|"20%"| G["signature 找參數名，similarity 選來源"]
    G -->|"抽到同名或對應位置的值"| H["替換參數字典的項目"]
    G -->|"查無可用值"| I["修改原參數的值或範圍"]
    F -->|"80%"| I
    H --> J["完成本輪"]
    I --> J
    J -->|"尚有輪次"| D
    J -->|"輪次用完"| K["生成函數與張量建立程式"]
```

```text
PrepareCase(api, record):
    args ← convert tensor descriptions, scalars and containers to mutable objects
    bind positional and named arguments using api_args
    reserve the first slot for _input_tensor on tensor methods

    n ← number of fields in args
    if mutation is enabled and n > 0:
        rounds ← choose an integer uniformly from 1 to n
        repeat rounds times:
            k ← choose a random key from args
            with probability 20%:
                mutate the type of args[k] in place
            independently, with probability 20%:
                name ← resolve k using signature
                source ← sample an API using similarity.probs
                find the position of name in source
                sample a call containing name or that position
                if a value was found:
                    replace args[k] with the new argument, preferring the named value
                    continue
            mutate the value of args[k] in place
    generate code from the bound arguments
```

- **值變異。** 數字可能改用預設候選或加一個 −4 到 3 的整數，布林值反轉，容器逐項處理。張量改的是隨機填值的上下界。
- **型別變異。** 對張量而言，進入這個分支後才有 10% 機會嘗試增減維度、每一維各有 50% 機會調整長度、30% 機會重選元素型別。即使抽中也可能維持原狀。
- **借值有兩層限制。** 候選可以包含原 API，也可能為空。更重要的是，綁定後的 `arg_def.case` 和 `args[k]` 起初指向同一物件。直接修改物件兩邊都看得到，但成功借值只換掉 `args[k]`，一般參數產生程式仍讀原本的 `arg_def.case`。類別的 `input_signature` 才直接從 `args` 取出。因此不能把 20% 當成新值真正進入被測 API 的比例。

對照 [綁定與變異](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_api.py#L379-L457)、[查詢與抽樣](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/database.py#L23-L84)、[機率](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/utils/probability.py)、[一般參數](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/argument.py#L71-L144)和[張量變異](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_api.py#L154-L216)。

## 生成器交給測試器的三樣東西

**可求導輸入**在這裡指生成器挑出來、準備嘗試求導的浮點或複數張量。API 是否真的支援，留到執行時判定。一般函數與張量方法看最外層的參數，類別只看 `input_signature` 的各項。建構參數、整數、開關和其他固定值在 `get_fn()` 內先準備好，讓多次呼叫 `fn` 可以共用。為了重建同一串隨機數，生成器也記下 PyTorch 產生隨機數所用的起始值，稱為**隨機種子**。

| 產物 | `torch.abs` 的簡化示例 | 用途 |
| --- | --- | --- |
| `fn_code` | 設定 PyTorch 隨機種子，定義 `fn(input) = torch.abs(input)` | 固定這次要測的運算和隨機數起點 |
| `inv_code` | 建立 `input_tensor`，形狀 `[1,1]`，在選好的區間均勻填值 | 建立實際的求導輸入 |
| `input_list` | `["input_tensor"]` | 告訴測試器依什麼順序取變數傳給 `fn` |

為什麼會變成 `[1,1]`？每個張量從最後一維往前算累積元素數。乘上某一維會超過 1,024，就把**整個維度的長度改成 1**。因此 `[3312,3312] → [1,1]`，而 `[4,32,32] → [1,32,32]`。這段會直接修改形狀串列，同一子行程重抽該筆時可能讀到縮小後的形狀，沒有回寫資料庫。

生成器只留下可求導張量的建立與填值程式，拆出的複製、轉換和開啟求導等語句沒有一併交出。測試器會按各自需求複製輸入。沒有可求導輸入就跳過該例。

對照 [形狀與填值](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_api.py#L91-L127)、[張量描述轉換](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_api.py#L304-L325)、[生成函數](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_api.py#L822-L993)、[拆分程式](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_api.py#L1038-L1058)及[執行入口](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_adtest.py#L229-L247)。

## 如果想追溯資料怎麼收集

隨附的備份已可供測試讀取。以下兩段是另附的資料準備程式，批次實驗不會呼叫它們。

1. **收集呼叫。** 在原函數外加一層紀錄程式，稱為**插樁**。[清單與入口](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/instrumentation/torch/__init__.py)依名稱替換函數或類別。[函數](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/instrumentation/torch/decorate_func.py#L100-L111)在成功回傳後記參數和輸出，[類別](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/instrumentation/torch/decorate_cls.py#L95-L111)分兩次收集建構參數與呼叫資料。[寫入器](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/instrumentation/torch/write_tools.py)以 `torch.` 加名稱作為集合名。
2. **計算借值機率。** [前處理程式](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/preprocess/process_data.py#L20-L108)從 API 定義文字擷取參數名，找出紀錄中有對應參數的候選。把兩行定義文字相互轉換所需的最少插入、刪除與替換次數，除以較長那行的長度，再以 1 減去這個比例，得到相似分數。每個分數取指數後除以所有指數的總和，得到總和為 1 的抽樣機率，存入 `similarity`。

**重建限制。** 插樁入口匯入的 `decorate_function` 與 `decorate_class` 和實際檔名不一致，寫入的庫名是 `freefuzz-torch`，測試讀的是 `torch`。[前處理入口](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/preprocess/process_data.py#L174-L195)只啟用 `write_API_signature`，寫相似度的呼叫已註解，前面還固定讀取未隨附的 `../data/tf_APIdef.txt`。無法只靠這些腳本原樣重建隨附的 PyTorch 資料庫。
