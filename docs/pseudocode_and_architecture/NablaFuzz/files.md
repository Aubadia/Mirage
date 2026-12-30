# PyTorch 逐檔虛擬碼索引

[回總覽](README.md) · [從資料庫追一筆案例](generation.md) · [比較導數](comparison.md) · [讀實驗結果](experiments.md)

如果手上有檔名，直接點表格左欄就能跳到該檔的英文虛擬碼。若只想先理解測試如何運作，從 [`torch_test.py`](runtime.md#torch_testpy) 進入 [`torch_adtest.py`](runtime.md#torch_adtestpy)，再看 [`helper_torch.py`](derivatives.md#helper_torchpy) 如何取得導數。

## 原始碼與共用檔案

下列路徑從 [NablaFuzz-PyTorch-Jax/src/](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/) 算起。這裡收錄 **26 個 Python 檔與 5 個配套檔案**，包括 PyTorch 專用程式與共用模組。每個檔案都有一段以上虛擬碼。純 JAX、TensorFlow 和 OneFlow 程式不在範圍內。對於只定義常數或列出名稱的檔案，虛擬碼說明呼叫端如何使用這些資料。

### 實驗入口、求導與結果

| 檔案與英文虛擬碼 | 讀這一段可以了解什麼 |
| --- | --- |
| [`torch_test.py`](runtime.md#torch_testpy) | 批次選取 API、計時與保留失敗案例 |
| [`torch_adtest.py`](runtime.md#torch_adtestpy) | 逐案執行一階與二階測試、記錄結果 |
| [`classes/torch_api.py`](operators.md#classestorch_apipy) | 還原呼叫、變異並生成測試函數 |
| [`helper_torch.py`](derivatives.md#helper_torchpy) | 執行各種求導方式、建立梯度函數、排除數值不穩定 |
| [`gradcheck.py`](derivatives.md#gradcheckpy) | 建立偏導矩陣、做數值差分，另有快速檢查分支 |
| [`torch-diff-filter.py`](derivatives.md#torch-diff-filterpy) | 另行掃描已儲存的導數差異，逐檔篩選 |
| [`constant/returntypes.py`](runtime.md#constantreturntypespy) | 決定一階與二階統計欄位順序 |
| [`utils/loader.py`](runtime.md#utilsloaderpy) | 讀取整份程式或非空白行 |
| [`utils/printer.py`](runtime.md#utilsprinterpy) | 覆寫暫存檔或追加日誌 |

### 資料庫、參數和生成程式

| 檔案與英文虛擬碼 | 讀這一段可以了解什麼 |
| --- | --- |
| [`classes/database.py`](collection.md#classesdatabasepy) | 列出目標、載入歷史呼叫、抽取同名參數 |
| [`classes/api.py`](operators.md#classesapipy) | 組合程式片段與例外處理 |
| [`classes/argdef.py`](operators.md#classesargdefpy) | 還原參數定義，另有參數配對評分 |
| [`classes/argument.py`](operators.md#classesargumentpy) | 產生和修改一般 Python 參數 |
| [`utils/probability.py`](runtime.md#utilsprobabilitypy) | 各次變異的抽樣機率 |
| [`classes/library.py`](operators.md#classeslibrarypy) | 為每個目錄獨立編號並儲存程式 |
| [`classes/torch_library.py`](operators.md#classestorch_librarypy) | 主流程的數值比較，另有裝置、時間與例外檢查 |

### 收集與前處理

| 檔案與英文虛擬碼 | 讀這一段可以了解什麼 |
| --- | --- |
| [`instrumentation/torch/README.md`](collection.md#instrumentationtorchreadmemd) | 說明如何準備呼叫紀錄工具 |
| [`instrumentation/torch/__init__.py`](collection.md#instrumentationtorch__init__py) | 依名稱尋找原始物件並加上紀錄功能 |
| [`instrumentation/torch/torch.txt`](collection.md#instrumentationtorchtorchtxt) | 選擇頂層函數並排除指定項目 |
| [`instrumentation/torch/torch.nn.txt`](collection.md#instrumentationtorchtorchnntxt) | 分辨神經網路類別與函數 |
| [`instrumentation/torch/torch.nn.functional.txt`](collection.md#instrumentationtorchtorchnnfunctionaltxt) | 選擇神經網路函數 |
| [`instrumentation/torch/decorate_func.py`](collection.md#instrumentationtorchdecorate_funcpy) | 記錄函數的輸入與輸出描述 |
| [`instrumentation/torch/decorate_cls.py`](collection.md#instrumentationtorchdecorate_clspy) | 分別記錄物件建構與使用時的參數 |
| [`instrumentation/torch/write_tools.py`](collection.md#instrumentationtorchwrite_toolspy) | 決定資料庫與集合名稱，寫入呼叫紀錄 |
| [`preprocess/process_data.py`](collection.md#preprocessprocess_datapy) | 建立參數名稱清單與借值機率，標出未啟用的步驟 |
| [`config/demo.conf`](runtime.md#configdemoconf) | 前處理讀取的設定及批次實驗的實際預設值 |

### 主實驗未使用的檢查與工具

| 檔案與英文虛擬碼 | 讀這一段可以了解什麼 |
| --- | --- |
| [`constant/enum.py`](runtime.md#constantenumpy) | 供其他檢查選擇執行模式 |
| [`constant/keys.py`](runtime.md#constantkeyspy) | 其他檢查用來存取執行結果的欄位 |
| [`utils/ad_helper.py`](runtime.md#utilsad_helperpy) | 另一套分類統計與程式碼註解工具 |
| [`utils/backward.py`](runtime.md#utilsbackwardpy) | 獨立的反向傳播工具 |
| [`utils/skip.py`](runtime.md#utilsskippy) | 依名稱排除 API，所需清單未附 |

## 上游說明、相依套件與結果表

以下三個檔案位於 [NablaFuzz 根目錄](../../../baseline/NablaFuzz/)。說明文件與套件清單描述執行前的準備，結果表則是作者事後整理的資料。

### README.md

[上游操作說明](../../../baseline/NablaFuzz/README.md)的 PyTorch 流程如下。篩選參數依[實際腳本](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch-diff-filter.py#L268-L285)整理，批次測試可傳入 `--num` 和 `--max_api`，篩選腳本只接受 `--target`。

```text
prepare the Python environment and start MongoDB
restore NablaFuzz-PyTorch-Jax/dump with mongorestore
enter NablaFuzz-PyTorch-Jax/src
run torch_test.py with the chosen number of attempts and API limit
run torch-diff-filter.py separately with the matching --target directory name
```

### requirements.txt

[相依套件清單](../../../baseline/NablaFuzz/requirements.txt)跨框架共用。上游建議以 Python 3.9 搭配指定的 PyTorch 版本。此處只解釋備份版本的準備方式，不會改動 Mirage 的環境。

```text
for each entry in requirements.txt:
    if the entry pins a version: request that exact version
    otherwise: let the installer resolve a compatible version
the shared list pins torch to 1.11.0 and tensorflow to 2.9.1
```

### PyTorch-confirmed-bugs.csv

[已確認問題表](../../../baseline/NablaFuzz/PyTorch-confirmed-bugs.csv)首欄為問題回報網址，`Count` 是作者分配給該列的數量。以下是核對這份表的方法，批次實驗不會自行產生這張表。

```text
read the rows after the header
reports ← rows with a nonempty issue URL
summary ← the final row with an empty URL
count distinct URLs in reports                         → 60
sum Count over reports and compare with summary.Count   → 77 = 77
```

## 資料庫備份

[`dump/torch/`](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/dump/torch/) 每組對應一個資料集合。`.bson` 以二進位儲存一筆筆紀錄，`.metadata.json` 記載集合名稱與索引設定。**1,098 組共 2,196 個檔案**使用同一套還原方式。下方先說明如何配對，再依集合名稱指出資料的用途。

```text
for each <name>.bson in dump/torch:
    pair it with <name>.metadata.json
    check that collectionName equals <name>

restore the dump once with mongorestore
for each restored collection in torch:
    if name starts with "torch.": use its records as candidate calls
    if name is "api_args":        use the definitions to bind arguments
    if name is "signature":       map argument positions to names and back
    if name is "similarity":      sample a source API by its stored probability
    if name is "argVS":           no lookup in the PyTorch test loop
```

配對檢查針對隨附檔案。測試時由 [classes/database.py](collection.md#classesdatabasepy) 查詢已還原的資料庫。1,094 組 API 紀錄與 4 組輔助資料的筆數和具體欄位見[資料庫結構](generation.md)。
