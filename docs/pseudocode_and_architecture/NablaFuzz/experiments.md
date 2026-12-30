# 實驗怎麼跑，結果怎麼讀

[回總覽](README.md) · [資料庫與案例生成](generation.md) · [微分判定與篩選](comparison.md)

先分清三個數量。**一次嘗試**是從一筆歷史呼叫產生一個案例。**一筆分類紀錄**是測試器為某個結果記一次數，同一案例可以有多筆。**已確認問題**由作者另外整理，一個問題回報連結也可能對應多個計數。三者不能直接換算。

## 三支腳本各做什麼

上游 [安裝說明](../../../baseline/NablaFuzz/README.md#L18-L36)建議 Python 3.9，[相依套件](../../../baseline/NablaFuzz/requirements.txt)指定 PyTorch 1.11.0。下列指令用來對照參數及工作目錄，假設有獨立的上游環境與本機 MongoDB。資料還原只需做一次，指令會一併載入備份內的 JAX 資料。生成與篩選都會執行動態程式碼，應在隔離環境使用可信的備份及案例檔。

```bash
# 從 baseline/NablaFuzz/ 開始
mongorestore NablaFuzz-PyTorch-Jax/dump
cd NablaFuzz-PyTorch-Jax/src

# 批次示例，取排序後的前 3 個 API，每個嘗試 20 次
python torch_test.py --num 20 --max_api 3 --suffix demo

# 另行篩選這一批的導數差異
python torch-diff-filter.py --target union-demo
```

若只想追 [`torch.abs` 範例](generation.md)，可以直接從同一個 `src/` 目錄執行單一 API。下例取資料庫回傳的第一筆，跳過變異，仍會限制形狀並重新填值。資料庫的回傳次序未明確排序，無法保證與備份檔順序相同。

```bash
python torch_adtest.py --api torch.abs --num 1 --db --dir ../output-ad/torch/union-abs
```

| 入口 | 實際參數與效果 |
| --- | --- |
| [`torch_test.py`](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_test.py#L19-L116) 批次 | `--num` 預設 1,000。`--max_api -1` 取全部，`0` 不啟動任何 API，正數取名稱排序後的前幾個。`--output` 預設 `output-ad`，`--suffix demo` 把末層 `union` 改成 `union-demo`。**`--clean` 會遞迴刪除所選輸出目錄**。 |
| [`torch_adtest.py`](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_adtest.py#L268-L298) 單一 API | `--api` 指定名稱。`--dir` 預設 `../output-ad/torch`，少了批次的 `union`。直接給 `--db` 才會依序取紀錄，至多 `min(num, 紀錄數)` 筆。沒給時則隨機抽樣並變異，同一筆可被重複抽到。 |
| [`torch-diff-filter.py`](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch-diff-filter.py#L268-L285) 篩選 | 只接受 `--target` 選目標，預設讀 `../output-ad/torch/union`。上游 [README 的篩選範例](../../../baseline/NablaFuzz/README.md#L90-L102)帶的 `--num`、`--max_api` 會被參數解析器拒絕。 |

批次腳本雖接受 `--db`，傳給子行程的那一行已註解。兩支腳本的 `--db` 說明都提到二階檢查，實際上是否做二階只看一階兩個方向是否同時通過。兩個測試入口都直接指定 `127.0.0.1:27017` 的 `torch` 資料庫，沒有從 [demo.conf](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/config/demo.conf) 讀取這些實驗設定。

## 誰負責計時和處理失敗

父行程是批次腳本。它每次啟動一個執行單一 API 的子行程，等待結束後才繼續。下文以 `OUT` 表示這批結果的根目錄，預設為 `../output-ad/torch/union`。

```text
for api in selected APIs:
    start timer
    run torch_adtest.py with api, num and OUT, allowing 800 seconds
    if the child process times out:
        append api to test-run-timeout.txt
        copy temp.py to run-timeout/<API>.py
    else if the exit code is nonzero:
        append api to test-run-crash.txt
        append api, stdout and stderr to crash.log
        copy temp.py to run-crash/<API>.py
    else:
        print the child's stdout
    append api and elapsed seconds to time.csv
```

800 秒是整個 API 的預算，涵蓋所有嘗試與二階檢查。`temp.py` 在每次執行生成程式前覆寫。若子行程在第一次覆寫前退出，這個檔可能仍屬於上一例，甚至不存在。父行程複製時沒有檢查檔案是否存在，複製失敗也可能中斷後續計時與批次。

單一案例內被捕捉的錯誤另有分類。沒有可求導輸入，或執行已生成的函數定義與輸入建立碼時發生例外，記 `SKIP`。執行判定時冒出未在內層處理的例外，記 `CRASH`。上述情況下子行程仍可能繼續跑下一例。產生程式碼本身在這段例外處理之外，失敗時可能中止整個子行程。單一 API 的統計在迴圈結束後才寫，因此中斷時可能只剩部分案例檔。

來源見 [父行程與錯誤紀錄](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_test.py#L11-L16)、[逐 API 計時](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_test.py#L83-L144)及[逐例執行](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_adtest.py#L209-L247)。

## 加速與成本限制

前向求導會逐一改變輸入座標，數值微分則要在座標兩側各算一次函數。對長度為 `n` 的實數向量，若逐一將每個座標加減一小步，用兩側的函數值估計導數（中央差分），就約需 `2n` 次額外函數求值。這解釋了為何縮小張量能省下大量運算。

| 實際措施 | 省下的工作與代價 |
| --- | --- |
| 每個 API 一次讀完紀錄 | 多次抽樣不用反覆查詢主集合，代價是記憶體用量。借參數仍要查資料庫。 |
| 每個張量最多 1,024 個元素 | 壓低逐座標計算與儲存矩陣的成本，可能改變輸入形狀、參數間的尺寸關係，甚至使呼叫失效。 |
| 有條件地繼續 | 結果不穩時提早返回，兩方向導數相異就省去數值檢查。一階兩路都通過才測二階，事後只篩四個差異目錄。 |
| 每個 API 有整體時限 | 限制單一 API 佔用的時間，未完成的嘗試可能缺少統計。 |

**這條路徑沒有並行調度或 GPU 加速。** `--device` 只被解析，子行程沒有收到這個選項，複製輸入預設使用 CPU。隨附的 `gradcheck.py` 雖有快速模式，主流程沒有啟用它。程式也把浮點候選限制在絕對值小於 1,024，目的是減少數值誤報，現有候選本來就符合。

對照 [成本設定](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_adtest.py#L158-L185)、[浮點候選](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/argument.py#L40-L51)、[輸入複製](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/helper_torch.py#L240-L256)、[逐座標計算](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/gradcheck.py#L461-L490)及[差分](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/gradcheck.py#L217-L255)。

## 目錄、編號與重建

```text
OUT/
├── time.csv   log.txt   log.csv   temp.py
├── test-run-timeout.txt   run-timeout/<API>.py
├── test-run-crash.txt     run-crash/<API>.py   crash.log
├── <API>/                           例如 torch.abs/
│   ├── all/                         一階每次記錄的程式
│   ├── pass/   random/   nan/   …   一階各分類
│   ├── grad-rev-fwd/   grad-nd/     一階的兩種導數差異
│   └── grad/                         二階各分類，沒有 all/
│       ├── pass/   skip/   …
│       └── grad-rev-fwd/   grad-nd/
├── filter-grad-rev-fwd.csv          一階反向與前向差異
├── filter-grad-nd.csv               一階與數值微分差異
├── filter-second-grad-rev-fwd.csv   二階反向與前向差異
└── filter-second-grad-nd.csv        二階與數值微分差異
```

各分類目錄有結果才建立。每次寫檔時，程式掃描**該目錄**的數字檔名，忽略 `diff-` 開頭的檔案，取最大編號加一，從 `1.py` 起算。不同目錄的 `1.py` 不一定對應同一例。檔案越多，每次掃描的成本也越高。

每個案例檔依序保存 `import torch`、張量描述註解、PyTorch 隨機種子、函數定義、輸入生成程式，末行是輸入變數名稱列表。它可用於重建函數和輸入，沒有保存實際觀測值、完整測試呼叫或二階的 `Grad` 包裝。單獨執行這個檔案只會完成準備工作。

來源見 [輸出目錄](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_adtest.py#L111-L156)、[檔案內容](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_adtest.py#L209-L230)和[編號方式](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/library.py#L29-L41)。

## 從一個案例算出日誌裡的數字

先看一個假設結果。`torch.abs` 一階反向通過，前向與數值微分不一致，得到 `(PASS, ND_GRAD)`。程式會將同一份內容各寫入 `pass/` 和 `grad-nd/` 一次，並在 `all/` 寫兩次。這一例對 `log.csv` 的貢獻是 `PASS + 1`、`ND_GRAD + 1`，二階全部加零。

```text
LogResult(result):
    if result is a single label: log it once
    else if result = (REV_STATUS, FWD_STATUS): log STATUS once
    else if both labels are identical: log the shared label once
    else: log each label except SKIP

log(label):
    increment counts[label]
    if label has a directory: write the case there
    if this is a first-order test: also write the case to all/
```

一階 `SKIP` 仍可計數並寫到 `all/`，沒有獨立 `skip/`。程式原本另有合併 `VALUE` 的分支，但條件重複了前一個 `STATUS` 判斷，所以 `REV_VALUE` 和 `FWD_VALUE` 同時出現時仍會分開記錄。

`log.txt` 每個 API 追加三行，依序是名稱、一階非零計數和二階非零計數。`log.csv` 無表頭，每列共 37 欄，先放 API 名稱，再放一階 18 欄，最後放二階同序 18 欄。下表的序號從每組第一欄算起。

| 組內位置 | 依序出現的分類 | 對應目錄或意義 |
| --- | --- | --- |
| 1–3 | `RANDOM`, `STATUS`, `VALUE` | `random/` 是直接呼叫不穩定，`status/`、`value/` 為合併類別 |
| 4–7 | `REV_STATUS`, `REV_VALUE`, `FWD_STATUS`, `FWD_VALUE` | `status-rev/`、`value-rev/`、`status-fwd/`、`value-fwd/`，分方向記成敗或值差異 |
| 8–9 | `REV_FWD_GRAD`, `ND_GRAD` | `grad-rev-fwd/`、`grad-nd/`，兩種導數差異 |
| 10–12 | `PASS`, `CRASH`, `SKIP` | `pass/`、`crash/`、`skip/`，通過、判定例外、略過 |
| 13–16 | `DIRECT_CRASH`, `REV_CRASH`, `FWD_CRASH`, `ND_CRASH` | `crash-direct/`、`crash-rev/`、`crash-fwd/`、`crash-nd/`，各階段偵測到內部斷言失敗 |
| 17–18 | `NAN`, `ND_FAIL` | `nan/` 是直接比較遇到無效數值，`nd-fail/` 是數值檢查的其他失敗 |

對照 [合併條件](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_adtest.py#L249-L265)、[日誌格式](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_adtest.py#L187-L206)與[欄位順序](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/constant/returntypes.py#L4-L22)。

## 篩選後去哪裡找結果

篩選器掃描上圖四種導數差異目錄，跳過以 `diff-` 開頭的檔案。它讀取原檔末行的名稱列表，加上[篩選呼叫](comparison.md)，在目前行程執行，再把執行狀態和分類或錯誤訊息附在同目錄的 `diff-<原檔名>`。例如 `grad-nd/7.py` 對應 `grad-nd/diff-7.py`。

每次啟動篩選會清空工作目錄中的 `torch-filter.log` 和 `OUT` 下的四份篩選統計表。這與主測試追加日誌的方式不同。若重用同一目錄，新一輪篩選會把先前留下的案例也算進去。

四份表皆無表頭，每個存在的目標目錄寫一列，欄序如下。

```text
API, Timeout, Success, Fail, NaN, Precision, Non-Diff, Pass, NaN-error
```

`Success` 表示篩選程式執行成功，其後的五種分類合計應等於 `Success`。`Fail` 表示執行篩選時出錯。主路徑未呼叫另附的 60 秒子行程函數，因此 `Timeout` 只是保留欄。`Pass` 表示這一例通過數值穩定性篩選，原差異仍需另外重現。

來源見 [執行方式](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch-diff-filter.py#L24-L46)及[逐檔與統計表寫入](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch-diff-filter.py#L189-L285)。

## 上游實際附了哪些實驗結果

[PyTorch-confirmed-bugs.csv](../../../baseline/NablaFuzz/PyTorch-confirmed-bugs.csv) 是作者整理的已確認問題清單。去除標題與最後一列後，共有 **60 個不同的問題回報網址，`Count` 加總為 77**。例如第一列回報編號 `75733` 的 `Count` 為 5。最後一列網址為空的 `77` 是總計，不能再加一次。

這份版本沒有隨附 PyTorch 的 `output-ad/` 原始執行紀錄。僅憑這張清單無法還原每例的分類、耗時、篩選通過率或實測加速倍數。[上游總覽](../../../baseline/NablaFuzz/README.md#L11-L16)的 173 個發現與 144 個確認涵蓋四個框架。
