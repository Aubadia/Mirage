# 批次實驗、分類與共用工具

[逐檔索引](files.md) · [總覽](README.md) · [實驗指令與輸出範例](experiments.md)

一批實驗分成三個層次。`torch_test.py` 決定測哪些 API，`torch_adtest.py` 為單一 API 造案例、求導並記錄，`torch-diff-filter.py` 事後讀取差異檔做[第二次篩選](derivatives.md#torch-diff-filterpy)。以下先追前兩支腳本，再看它們讀取哪些設定、使用哪些工具。

## `torch_test.py`

[批次入口](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_test.py)是控制整批實驗的父行程。它依序為每個 API 啟動一個子行程，整個 API 的所有案例共用一次計時。`OUT` 代表本批輸出目錄。

```text
RunBatch(num = 1000, max_api = -1, output = "output-ad", suffix = ""):
    OUT ← ../<output>/torch/union with "-<suffix>" appended if suffix is not empty
    if --clean was requested and OUT exists: remove OUT and its contents
    create OUT/run-timeout and OUT/run-crash
    names ← sorted collection names starting with "torch." in database "torch"

    for position, api in names numbered from 1:
        if max_api ≠ -1 and position > max_api: break
        start timer
        run torch_adtest.py --api api --num num --dir OUT with an 800-second timeout
        if timed out:
            append api to test-run-timeout.txt
            copy temp.py to run-timeout/<api>.py
        else if exit code is nonzero:
            append api to test-run-crash.txt
            append api, stdout and stderr to crash.log
            copy temp.py to run-crash/<api>.py
        else:
            print stdout
        append api and elapsed seconds to time.csv
```

這裡的 `--device` 和 `--db` 都沒有傳進子行程。若想跳過變異，必須直接呼叫下一支腳本。

## `torch_adtest.py`

[單一 API 入口](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_adtest.py#L268-L298)有兩層執行邏輯。`testAPI` 管理多次嘗試，`testrun` 執行一次指定階數的測試。**一階**測原函數的導數，**二階**把計算梯度的函數再拿來求導。`PASS` 表示一個方向通過，`SKIP` 表示略過。

```text
mutate ← true unless --db was passed directly to torch_adtest.py
testAPI(api, num, output_dir, mutate):
    limit each tensor to 1,024 elements
    keep scalar float candidates whose absolute values are below 1,024
    load argument definitions and all records for api
    create separate counters for first and second order

    for k from 0 to num − 1:
        if not mutate:
            if k ≥ number of records: break
            bind records[k] without mutation
        else:
            bind one random record and mutate its arguments
        result ← testrun(api, first order)
        if result = (PASS, PASS): testrun(api, second order)

    append both sets of nonzero counts to log.txt
    append both complete sets of counts in ResType order to log.csv

testrun(api, order):
    function_code, input_code, names ← api.to_differential_fn_code()
    overwrite temp.py with the import, both code blocks and names
    if names is empty or executing either code block raises an exception:
        result ← SKIP
    else:
        try:
            x ← inputs in the order given by names
            target ← fn for first order, Grad(fn, x) for second order
            result ← Test(target, x)
        on exception: result ← CRASH
    merge labels for logging, update counts and save the case
    return result after any merge
```

追一次案例可依序看[產生程式](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_api.py#L822-L841)、[判定函數與梯度函數](comparison.md)、[合併與寫檔](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_adtest.py#L209-L265)。只有兩路同時通過才得到 `(PASS, PASS)`。某一路通過、另一路失敗時，也可能寫入 `pass/`，但不進二階。

## `utils/probability.py`

[機率工具](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/utils/probability.py)每被呼叫一次就重新抽一個介於 0 和 1 之間的均勻隨機數。各項機率表示**已經走到這項判斷**時的機率。例如只有先決定改變維度數量，才會再選擇增加或減少。

```text
Choose(event):
    p ← probability for this event:
        choose_from_list, do_type_mutation, do_select_from_db → 0.20
        change_tensor_dimension                              → 0.10
        add_tensor_dimension                                 → 0.20
        change_tensor_shape                                  → 0.50
        change_tensor_dtype                                  → 0.30
    return a fresh uniform draw in [0, 1) < p
```

## `constant/returntypes.py`

[主實驗的結果分類](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/constant/returntypes.py)用 `ResType` 固定 18 個標籤的順序。兩階分開計數，[實驗頁](experiments.md)列出每一欄的意義。直接執行這個檔案只會列印標籤，寫入統計表的是 `torch_adtest.py`。

```text
labels ← ResType members in declaration order, from RANDOM through ND_FAIL
if run as a script: print the comma-separated labels

for each order in [first, second]:
    initialize one zero counter per label
    increment the corresponding counter for each logged label
write one row: api, first-order counts in label order, second-order counts in label order
```

## `utils/loader.py`

[讀檔工具](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/utils/loader.py)複製失敗現場時保留原文。篩選時只去掉空白行，保留其他行的縮排，方便把程式重新組起來。

```text
load_data(path, multiline = false):
    text ← read the entire file
    if not multiline: return text
    return all nonblank lines of text in their original order
```

## `utils/printer.py`

[寫檔工具](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/utils/printer.py)預設覆寫。呼叫端明確選擇追加模式，才會保留先前的紀錄。

```text
dump_data(content, path, mode = "w"):
    open path in the requested mode
    write content unchanged and close the file

overwrite temp.py before each test
append to the main logs as each API finishes
reset the filter logs at the start of a filtering run, then append results
```

## `config/demo.conf`

[示範設定](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/config/demo.conf)有資料庫、輸出、判定方式與變異四區。前處理腳本若能執行到讀設定的步驟，只會取資料庫區段。批次測試直接使用自己的預設值，所以改 `each_api_run_times = 10` 不會改變主實驗的次數。

```text
in process_data.py when the target is torch:
    settings ← read the mongodb section of ./config/demo.conf
    connect to settings.host and settings.port
    select settings.torch_database

in torch_test.py and torch_adtest.py:
    connect to 127.0.0.1:27017 and select "torch"
    use command-line arguments and script defaults for the experiment
```

## `constant/enum.py`

除了微分測試，還有一組供 [`TorchLibrary.test_with_oracle`](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_library.py#L18-L115) 選用的檢查。**Oracle** 在這裡指用來判斷結果是否可疑的規則。**CUDA** 是在 NVIDIA 圖形處理器上執行運算的平台。[此檔](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/constant/enum.py)只定義選項，呼叫端依下列方式使用。

```text
select a check by OracleType:
    CRASH     → run a single call and inspect exceptions
    CUDA      → compare CPU and GPU execution
    PRECISION → compare the running times of lower and higher precision calls
```

## `constant/keys.py`

[欄位名稱](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/constant/keys.py)讓產生的程式與執行器以相同的鍵存取結果。這些欄位用於另一組檢查，主實驗的 `log.csv` 依 `ResType` 排列。

```text
use "results" as the shared dictionary name
initialize the error slots used by TorchLibrary.run_code to None
for the selected check:
    CUDA      → store values in res_cpu and res_gpu, errors in err_cpu and err_gpu
    PRECISION → store elapsed times in time_low and time_high
keep separate keys for paired calls, their gradients and function/check errors
```

## `utils/backward.py`

[這份獨立工具](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/utils/backward.py)從輸出往輸入傳回導數，稱為**反向傳播**。`grad_fn` 表示張量保留了產生它的運算紀錄。主實驗使用 [helper_torch.py 裡的同名函數](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/helper_torch.py#L43-L54)。

```text
backward(output):
    inspect a single output or the top-level items of a list or tuple
    for each item in order:
        if item is a tensor with grad_fn:
            run backward on the sum of its elements
            stop
```

## `utils/ad_helper.py`

[這組工具](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/utils/ad_helper.py)使用另一套 12 種分類 `ResultType`，和主實驗的 18 種 `ResType` 分開。它也能把程式整段轉成註解。

```text
count_results(results, keys):
    start at zero for every ResultType name
    count each result by name
    if keys is empty: return all counts
    return the counts for the requested names

comment_code(code):
    prefix every line with "# " and join the lines with a final newline
```

## `utils/skip.py`

[略過清單工具](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/utils/skip.py)在匯入時就需要兩份文字檔。本版沒有附上這兩份檔案。主實驗直接列出資料庫裡的目標，沒有匯入這個工具。

```text
on import:
    load names from config/skip_torch.txt and config/skip_tf.txt
    if either file is missing, loading the module fails

need_skip_torch(api):
    return whether api exactly matches a name in the PyTorch list
```
