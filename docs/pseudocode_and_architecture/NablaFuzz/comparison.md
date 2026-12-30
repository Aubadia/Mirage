# 同一個函數怎麼判定對錯

[回總覽](README.md) · [上一頁：案例生成](generation.md) · [下一頁：實驗與結果](experiments.md)

測試器收到函數 `f` 和一組輸入 `x`。先看直接呼叫是否穩定，再回答兩個問題。開啟求導是否改變原本的執行結果？不同算法算出的導數是否一致？

## 四種執行方式

若輸出有多個數，把每個輸出對每個輸入的偏導數排成矩陣，就得到**雅可比矩陣**（Jacobian，以下寫 `J`）。輸出只有一個數時，相應的偏導數構成**梯度**。PyTorch 能沿運算步驟自動求導，稱為**自動微分**。判定器會另外用微小的輸入變化估算導數，作為交叉檢查。

| 做法 | 實際執行 | 拿什麼來比 |
| --- | --- | --- |
| 直接呼叫 `DirectInv` | 複製輸入，直接算 `f(x)` | 成敗狀態和原始函數值 |
| 反向自動微分 `RevInv` | 從輸出往輸入回推。先取第一個帶有求導紀錄的輸出張量，將其元素加總並嘗試反傳，再用另一份輸入算 `J` | 成敗、原值、反向 `J` |
| 前向自動微分 `FwdInv` | 從輸入往輸出傳遞變化。先附加隨機變化方向執行，再逐一改用各座標方向算 `J` | 成敗、原值、前向 `J` |
| 數值微分檢查 `NDCheck` | 以 `[f(x+h) − f(x−h)] / (2h)` 估算一個實數方向的導數，逐方向檢查自動微分 | 是否通過及錯誤文字 |

[第一次反傳](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/helper_torch.py#L43-L54)只處理一個輸出張量。兩種自動微分都另用[隨附的 `get_jacobians`](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/gradcheck.py#L2237-L2366) 組出偏導矩陣。拿來互比的是這些矩陣，不能只看第一次反傳的加總結果或隨機方向的斜率。數值檢查則由 [`NDCheck`](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/helper_torch.py#L323-L345) 呼叫 PyTorch 內建的 `torch.autograd.gradcheck`，每次只開一種方向。

## 一次判定的順序

`PASS` 代表某個方向目前通過，`SKIP` 代表略過。`NaN` 是浮點運算用來表示無有效數值的特殊值。分類名稱中的 `REV`、`FWD`、`ND` 分別指反向、前向和數值微分，`GRAD` 表示導數差異。若 PyTorch 自己檢查的必要條件不成立，就可能回報「內部斷言失敗」。

```mermaid
flowchart TD
    A["直接呼叫，最多共 10 次"] --> B{"首輪內部斷言失敗、結果不穩或含 NaN？"}
    B -->|"是"| C["記單一分類並返回"]
    B -->|"否"| D["先反向、再前向，各自與直接呼叫比成敗及函數值"]
    D --> E{"兩路都通過，且兩份偏導矩陣不一致？"}
    E -->|"是"| F["記 REV_FWD_GRAD 並返回"]
    E -->|"否"| G["只對目前通過的方向做數值檢查"]
    G --> H["返回一對結果，反向在前"]
    H -->|"僅一階兩路最終都通過"| I["對梯度函數再走一次相同判定"]
```

```text
判定(f, x)：
    基準 ← 直接呼叫(f, x)
    若基準錯誤含內部斷言失敗，回傳 DIRECT_CRASH
    最多再直接呼叫 9 次，每次都和基準比較：
        若成敗不同，或允許同位置 NaN 後仍不相等，回傳 RANDOM
        若改成不允許同位置 NaN 才不相等，回傳 NAN

    分別執行反向和前向，對每一路依序取第一個符合的分類：
        與基準成敗不同且錯誤不在允許清單 → 該方向的 STATUS
        內部斷言失敗 → 該方向的 CRASH
        其餘執行失敗 → SKIP
        與基準函數值不同 → 該方向的 VALUE
        其餘 → PASS

    若兩路都 PASS 且兩份 J 不相等，回傳 REV_FWD_GRAD
    對每條仍為 PASS 的路，分別做數值檢查：
        通過 → 保持 PASS
        內部斷言失敗 → ND_CRASH
        允許的錯誤 → SKIP
        其他失敗 → 錯誤文字含 Jacobian 時記 ND_GRAD，否則記 ND_FAIL
    回傳 (反向結果, 前向結果)
```

例如反向不支援某種操作而被略過，前向仍可能接受數值檢查。兩份 `J` 若已直接互相矛盾，測試到此結束，這一例不再做數值檢查。

**如何讀「不同」。** 浮點張量先看形狀，再逐元素要求 `|a − b| ≤ 0.1 + 0.001 × |b|`。前者是固定的絕對容許誤差，後者隨參考值大小改變。型別不同時，程式會嘗試往較低精度轉換。複數分實部、虛部比較，整數張量要求完全相等。數值檢查先把求導輸入升到 `float64` 或 `complex128`，用 `h = 10⁻⁶` 和上述兩個容許誤差。

**如何讀「失敗」。** 允許清單靠錯誤訊息片段辨識未支援、不可微等情形。內部斷言也靠 `INTERNAL ASSERT FAILED` 字串辨識。分類順序會影響結果，例如某方向先命中成敗不一致，就不會再被歸入該方向的內部斷言類。

原始碼見 [判定順序](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_adtest.py#L24-L95)、[允許清單與四種執行](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/helper_torch.py#L210-L345)、[比較函數](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_library.py#L152-L246)及[前向逐座標計算](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/gradcheck.py#L461-L490)。

## 二階檢查換了什麼

**二階導數**描述一階導數如何隨輸入改變。只有一階回傳完整的 `(PASS, PASS)` 才會進入這一步。程式沿用同一份變異後的 API 描述，再生成一次程式和輸入，重新抽取用來決定隨機數序列的起始值（隨機種子），因此兩階的實際輸入值可能不同。

```text
建立梯度函數(f, 新輸入)：
    先跑一次 f，為每個輸出建立同形狀的固定權重（上下界都設成 1）
    定義 g(x)：
        取 f(x) 中可求導的輸出
        用固定權重把輸出合成一個求導目標
        對 x 求梯度，保留計算步驟以便再次求導，移除沒有梯度的項目
    回傳 g

二階結果 ← 判定(建立梯度函數(f, 新輸入), 新輸入)
```

以實數函數 `f(x) = x²` 為例，一階比較得到的導數應是 `2x`，二階改測 `g(x) = 2x`，期待導數為 `2`。對多輸出函數，這條路徑檢查固定權重組合後的梯度，不能推論它已分別驗證每個輸出的所有二階偏導。

對照 [進入條件](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_adtest.py#L173-L185)、[實際呼叫](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_adtest.py#L229-L245)、[`Grad`](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/helper_torch.py#L348-L402)和[重抽種子](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_api.py#L822-L841)。

## 導數不一致後，如何排除數值因素

以絕對值為例，`x = 0` 的左斜率是 `−1`，右斜率是 `1`。左右差分卻會算出 `0`。在這類點附近，即使出現差異，也不能據此認定 PyTorch 有缺陷。

另行啟動的篩選器只讀兩種差異：反向和前向不一致（`grad-rev-fwd`），以及自動微分與數值檢查不一致（`grad-nd`）。一階、二階各有這兩個目錄。篩選器按照以下順序取第一個符合的結果。

```text
篩選(f, x, 來源目錄)：
    重跑反向和前向
    若兩路各自都拿不到梯度或含 NaN，回傳 NaN
    若兩路都有梯度且僅一側含 NaN，回傳 NaN-error

    若來自 grad-nd，將輸入升精度後重算函數值
    否則優先用反向的函數值，缺少時用前向的值
    若有輸出精度低於任一輸入，回傳 Precision

    計算輸入 x 的函數值和數值偏導矩陣
    最多抽 5 個鄰近點，每個元素獨立加上 −0.0001 到 0.0001 的均勻擾動
        若函數值或數值偏導矩陣與 x 處的結果相差太多，回傳 Non-Diff
    回傳 Pass
```

函數值仍用絕對誤差 `0.1`、相對誤差 `0.001`。鄰近點的偏導矩陣比較用位置參數傳入 `torch.allclose`，實際變成絕對誤差 `0.001`、相對誤差 `0.1`。`Non-Diff` 表示附近觀測不穩定，這個抽樣檢查無法證明數學上不可微。

**篩選的 `Pass` 只代表通過以上檢查。** 腳本沒有要求原先的導數差異再次出現。即使檔案來自二階的 `grad/`，它仍呼叫 `Filter(fn, ...)`，沒有重建梯度函數 `Grad(fn, ...)`。所以讀二階候選時，要另外確認二階差異能否重現。

原始碼見 [篩選器如何執行存檔](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch-diff-filter.py#L189-L228)、[篩選順序](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/helper_torch.py#L425-L480)、[鄰近點檢查](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/helper_torch.py#L94-L131)及[數值差分](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/gradcheck.py#L198-L255)。
