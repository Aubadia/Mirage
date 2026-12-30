# 從 PyTorch 呼叫收集資料，到測試時讀取資料

[逐檔索引](files.md) · [總覽](README.md) · [資料庫欄位與案例](generation.md)

以下把可呼叫的 PyTorch 函數或類別稱為 **API**。MongoDB 是儲存呼叫紀錄的資料庫系統，每筆資料稱為**文件**，一組文件稱為**集合**。

- **離線收集**在原 API 外加一層紀錄程式，稱為**插樁**。下列八個 `instrumentation/torch/` 檔案描述這個步驟。
- **離線前處理**從 API 定義整理參數名稱與抽樣機率。這些資料讓測試器可以從其他呼叫取得同名參數的值，以下簡稱**借值**。
- **主實驗**直接讀已還原的資料庫。若只想看測試器如何選 API、抽紀錄與借值，直接看本頁最後的 `classes/database.py`。

## `instrumentation/torch/README.md`

[收集說明](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/instrumentation/torch/README.md)描述如何讓既有程式在呼叫 PyTorch 時留下紀錄。以下是上游預期的安裝流程，隨附檔案有匯入問題，見下一節。

```text
SetUpCollection():
    locate the installed torch package
    copy the collection files except __init__.py into that package
    append the collection entry point to the package's __init__.py
    configure MongoDB in write_tools.py
    run a program that calls the selected APIs
```

## `instrumentation/torch/__init__.py`

[插樁入口](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/instrumentation/torch/__init__.py)從 `torch` 開始，逐段查找名稱。例如 `nn.Linear` 先找到 `torch.nn`，再替換其中的 `Linear`。入口匯入的是 `decorate_function` 和 `decorate_class`，還把它們當函數呼叫。實際檔名卻是 `decorate_func.py` 和 `decorate_cls.py`，原樣照抄無法保證啟動。

```text
hijack(path, mode):
    owner, name ← follow path from torch up to the last component
    original ← owner[name]
    if mode is automatic:
        choose class mode for a class, function mode for another callable
        leave other objects unchanged
    if mode is class:    owner[name] ← decorate_class(original, path)
    if mode is function: owner[name] ← decorate_function(original, path)

process torch.txt, torch.nn.txt and torch.nn.functional.txt in that order
```

三份清單共 630 個不同名稱。只有第一份套用略過清單，實際命中 5 個。即使三份清單都能讀完，也只會嘗試處理 625 個名稱。是否留下紀錄取決於插樁是否成功，以及被測程式是否真的呼叫並成功執行該 API。

## `instrumentation/torch/torch.txt`

[一般 API 清單](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/instrumentation/torch/torch.txt)有 352 行。略過清單裡的 `jit` 沒有出現在這份檔案。

```text
skip ← {enable_grad, get_default_dtype, load, tensor, no_grad, jit}
for name in torch.txt:
    if name is not in skip: hijack(name, function)
```

## `instrumentation/torch/torch.nn.txt`

[神經網路 API 清單](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/instrumentation/torch/torch.nn.txt)有 173 行。類別與函數混在同一份清單，依實際物件選擇記錄方式。

```text
for name in torch.nn.txt:
    hijack(name, automatic)
```

## `instrumentation/torch/torch.nn.functional.txt`

[函數清單](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/instrumentation/torch/torch.nn.functional.txt)有 105 行。每行已經包含從 `torch` 往下的路徑，例如 `nn.functional.conv2d`。

```text
for name in torch.nn.functional.txt:
    hijack(name, function)
```

## `instrumentation/torch/decorate_func.py`

[函數記錄器](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/instrumentation/torch/decorate_func.py#L7-L111)先執行原函數，成功後才整理參數。張量是多維數值陣列，這裡用每一維的長度 `shape` 和元素型別 `dtype` 描述它。位置參數依序放在 `parameter:0`、`parameter:1` 等欄位，具名參數沿用名稱。

```text
decorate_function(original, path):
    if original is not callable: return original
    return a function that runs these steps on each call:
        output ← original(*args, **kwargs)
        params ← encode positional and named arguments
        keep JSON-compatible values and describe tensors by shape and dtype
        for other objects, use names, nested tensor descriptions or class names
        output_description ← describe each element of a list, or the entire non-list output
        write_fn(path, params, None, output_description)
        return output
```

## `instrumentation/torch/decorate_cls.py`

[類別記錄器](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/instrumentation/torch/decorate_cls.py#L89-L111)將建立物件時的設定和日後呼叫物件時的輸入合併成一筆。後者只記按位置傳入的值，具名輸入仍會傳給原方法。

```text
decorate_class(cls, path):
    if cls has no __call__: return cls
    save its original __init__ and __call__
    share one constructor-argument record across instances of cls

    on construction:
        replace the shared record with encoded constructor arguments
        run the original __init__

    on invocation:
        inputs ← describe each positional input
        output ← run the original __call__ with all arguments
        output_description ← describe each list or tuple element, or the whole single output
        write_fn(path, copy of the shared record, inputs, output_description)
        return output
```

共用紀錄有個限制。若先建立兩個同類別物件 A、B，再呼叫 A，儲存的建構參數可能來自 B。

## `instrumentation/torch/write_tools.py`

[寫入器](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/instrumentation/torch/write_tools.py)每次新增一筆文件。一般函數的輸入已放在參數欄位，故 `input_signature` 為空值。類別則用這個欄位另存呼叫物件時的輸入。

```text
write_fn(path, params, inputs, output):
    db ← MongoDB at localhost:27017, database "freefuzz-torch"
    record ← copy of params
    record.input_signature ← inputs
    record.output_signature ← output
    insert record into db["torch." + path]
```

這裡預設寫入 `freefuzz-torch`，主實驗讀取的是 `torch`。兩個庫名不同，新增紀錄不會自動出現在主實驗中。

## `preprocess/process_data.py`

[前處理入口](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/preprocess/process_data.py#L174-L195)預期把參數名稱依順序存進 `signature`。程式在解析命令列前就[固定讀取](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/preprocess/process_data.py#L108)未附帶的 `../data/tf_APIdef.txt`。即使指定 `torch`，也可能先在讀檔時停止。

```text
loadAPIs("../data/tf_APIdef.txt"):
    read each definition and its argument text, rejecting malformed lines
    keep only the first definition of each API

main(target):
    accept only "torch" or "tf"
    connect to the database selected in config/demo.conf
    for each collection whose name starts with target:
        split its argument text on commas, skip empty entries and "*"
        remove default values and keep the names in order
        insert (api, names) into signature, using [] if the definition is missing
```

[另附的相似度計算](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/preprocess/process_data.py#L45-L105)用定義文字來決定借值機率。兩行文字之間的最少插入、刪除及替換次數稱為**編輯距離**。距離除以較長行的長度後，再用 1 減去這個比例，就得到相似分數。

```text
write_similarity(target):  # disabled in main
    for each API of target and each argument name in its signature:
        candidates ← APIs whose argument text contains the name
        keep only APIs with a stored call containing the name or its position
        if candidates is empty: probabilities ← []
        else:
            scores ← compare the full API definition with each candidate definition
            weights ← exp(scores − max(scores))
            probabilities ← weights / sum(weights)
        insert (api, name, candidates, probabilities) into similarity
```

[寫入相似度的呼叫](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/preprocess/process_data.py#L194-L195)已註解。這支程式也沒有建立測試器需要的完整參數定義 `api_args`，所以不能單靠它重建備份。

## `classes/database.py`

[資料庫介面](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/database.py#L96-L115)負責讀取整批呼叫和參數定義。[批次腳本](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_test.py#L83-L101)先按集合名稱選 API，再由[單一 API 腳本](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_adtest.py#L167-L181)一次讀完該 API 的紀錄。每筆文件由資料庫指定的識別碼 `_id` 不會傳入待測函數。

```text
database_config(host, port, name): connect to the requested MongoDB database

get_api_list():
    return sorted collection names starting with "torch." in database "torch"

get_argdef(api):
    definitions ← find the api_args document for api
    if missing: append the error to db-error.txt and stop with an assertion
    return definitions.args

get_all_records(api):
    if the collection is missing: return []
    return all documents for api without _id
```

[借值查詢](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/database.py#L23-L84)先選來源 API，再從該來源抽一筆呼叫。找不到必要資料時，呼叫端會改用[原參數的值變異](generation.md)，也就是直接修改原參數的值或填值範圍。

```text
select_rand_over_db(api, key):
    if the collection or signature is missing: return (None, false)
    name ← resolve a positional key through signature, or keep a named key
    if the position is out of range: return (None, false)
    row ← look up (api, name) in similarity
    if row is missing or has no candidates: return (None, false)
    source ← sample one API using row.APIs and row.probs
    position ← index_name(source, name) using the source signature
    if position is missing: return (None, false)
    call ← sample one source document containing name or its positional key
    if no call was found: return (None, false)
    value ← call[name] if present, otherwise call[position]
    return (value, true)
```

[其他讀寫方法](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/database.py#L86-L158)供單筆查詢或維護資料庫使用。主實驗已傳入抽好的紀錄，不會再透過 `get_rand_record` 查詢每一例。

```text
get_rand_record(api): sample one document, require a result and remove _id
get_signature(api): return the ordered names or fail if absent
add_record(api, record): insert a copy, appending failures to database-log.txt
add_records(api, records): insert the batch into the API collection
add_signature / add_argdef: insert a copy of the names or definitions for this API
delete_all_argdef(api): remove every api_args document for this API
```
