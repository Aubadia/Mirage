# NablaFuzz 如何測試 PyTorch 的導數

假設 `torch.abs(x)` 算對了絕對值，PyTorch 算出的斜率也一定對嗎？NablaFuzz 用三種方法算導數，檢查它們是否一致。它也檢查開啟求導後，原本能跑的呼叫是否仍能跑、算出的函數值是否改變。

這裡的 **API** 是被測的函數、方法或類別。**張量**是多維數值陣列。NablaFuzz 從過去的 API 呼叫紀錄出發，隨機改動參數來造新案例，這個動作稱為**變異**。它對同一個新案例做多種計算，歷史紀錄只負責提供起點。

| 想知道什麼 | 從哪裡讀 |
| --- | --- |
| 如何從資料庫的一筆紀錄得到可以執行的程式？ | [資料庫與案例生成](generation.md) |
| 三種算法怎麼比？何時再對導數求導？ | [微分判定與篩選](comparison.md) |
| 怎麼啟動、哪裡省時間、如何從結果檔追查一次異常？ | [實驗腳本、成本與結果](experiments.md) |
| 已經有檔名，想直接讀這個檔案的英文虛擬碼？ | [PyTorch 逐檔索引](files.md) |

## 架構圖

PyTorch 能沿著程式的運算步驟自動算導數，稱為**自動微分**。從輸入往輸出算稱為**前向**，從輸出往輸入回推稱為**反向**。第三種方法直接稍微改動輸入，用輸出差估計導數，稱為**數值微分**。對原函數求導是**一階**，再對導數求導是**二階**。

把一個數值對各輸入元素的偏導數排成陣列，就得到**梯度**。二階檢查把計算梯度的程式當成新的待測函數。

圖中的 MongoDB 是存放歷史呼叫的資料庫系統，`TorchAPI` 是把呼叫描述轉成測試程式的類別。控制整批實驗的程式稱為**父行程**，它為每個 API 啟動一個獨立執行的**子行程**。

```mermaid
flowchart TD
    A["隨附的呼叫紀錄與參數定義"] --> B[("MongoDB 資料庫 torch")]
    B -->|"列出 API 名稱"| C["torch_test.py 逐一啟動子行程"]
    C -->|"每次處理一個 API"| D["torch_adtest.py 抽紀錄、改參數"]
    B -->|"讀定義與案例，必要時借用參數"| D
    D --> E["TorchAPI 產生函數與輸入"]
    E --> F["一階檢查函數值與導數"]
    F -->|"兩個方向都通過"| G["重新產生輸入，對梯度函數做二階檢查"]
    F --> H["按分類存程式，按 API 累計次數"]
    G --> H
    C --> I["記錄耗時、逾時與異常退出"]
    H -->|"另行啟動，只讀導數不一致的檔案"| J["torch-diff-filter.py 檢查數值是否穩定"]
    J --> K["逐檔註記與四份統計表"]
```

每個案例都先記一階結果。只有反向和前向都通過，才會追加二階結果。

## 主流程虛擬碼

```text
for api in selected APIs sorted by name:
    run one child process with an 800-second budget:
        load argument definitions and all recorded calls for api
        repeat num times (default 1,000):
            record ← choose a random call
            case ← bind and mutate the arguments in record
            f, x ← generate code and inputs from case
            result ← test and log f at x
            if result = (PASS, PASS):
                f, x ← regenerate code and inputs from the same case
                test and log Grad(f, x) at x
        append first-order and second-order counts
    record elapsed time and save the last script on timeout or abnormal exit

run the filter separately:
    for each case in grad-rev-fwd or grad-nd at either order:
        rebuild f and x, then classify the case
```

## 跟一筆 `torch.abs` 走一遍

1. **起點來自備份。** [第一筆紀錄](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/dump/torch/torch.abs.bson)描述了一個 `3312 × 3312` 的 32 位元浮點張量，沒有保存每個元素的值。
2. **實際輸入小得多。** 假設不變異，每個張量仍有 1,024 個元素的預算。程式從最右邊檢查，每一維單獨就超過預算，所以兩維都改成 1，再隨機填值。
3. **判定看三種算法。** 假設唯一的元素是 `-2`，函數值應為 `2`，兩種自動微分算出的斜率都應為 `-1`，在 `-2` 左右取樣估出的斜率也應接近 `-1`。這段是手算示例。
4. **讀結果要看兩個方向。** 假設反向通過，前向與數值微分不符，這一例就同時進入 `pass/` 與 `grad-nd/`，而且不會進入二階。光數 `pass/` 裡的檔案，會高估兩個方向都過關的案例數。

## 閱讀範圍

依據 [NablaFuzz 原始碼](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/) 的 `b65693b0` 版本與隨附備份整理。主線從 [torch_test.py](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_test.py#L73-L144) 到 [torch_adtest.py](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_adtest.py#L158-L205)，後處理另從 [torch-diff-filter.py](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch-diff-filter.py#L238-L285) 啟動。下文的數量來自檔案統計，未實際重跑實驗。
