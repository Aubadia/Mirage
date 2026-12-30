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
Test(f, x):
    base ← DirectInv(f, x)
    if base reports an internal assertion failure: return DIRECT_CRASH
    repeat 9 times:
        run ← DirectInv(f, x)
        if run.status ≠ base.status: return RANDOM
        if values differ even when matching NaNs count as equal: return RANDOM
        if values differ when matching NaNs count as unequal: return NAN

    for mode in [REV, FWD]:
        run ← invoke f at x in mode
        result[mode] ← first matching label:
            status differs from base and error is not allowed → mode_STATUS
            internal assertion failure                        → mode_CRASH
            any other failure                                 → SKIP
            value differs from base                           → mode_VALUE
            otherwise                                         → PASS

    if both modes pass and their Jacobians differ: return REV_FWD_GRAD
    for each mode still marked PASS:
        check ← NDCheck(f, x, mode)
        result[mode] ← first matching label:
            check succeeded            → PASS
            internal assertion failure → ND_CRASH
            allowed error              → SKIP
            error contains "Jacobian"  → ND_GRAD
            otherwise                  → ND_FAIL
    return (result[REV], result[FWD])
```

例如反向不支援某種操作而被略過，前向仍可能接受數值檢查。兩份 `J` 若已直接互相矛盾，測試到此結束，這一例不再做數值檢查。

**如何讀「不同」。** 浮點張量先看形狀，再逐元素要求 `|a − b| ≤ 0.1 + 0.001 × |b|`。前者是固定的絕對容許誤差，後者隨參考值大小改變。型別不同時，程式會嘗試往較低精度轉換。複數分實部、虛部比較，整數張量要求完全相等。數值檢查先把求導輸入升到 `float64` 或 `complex128`，用 `h = 10⁻⁶` 和上述兩個容許誤差。

**如何讀「失敗」。** 允許清單靠錯誤訊息片段辨識未支援、不可微等情形。內部斷言也靠 `INTERNAL ASSERT FAILED` 字串辨識。分類順序會影響結果，例如某方向先命中成敗不一致，就不會再被歸入該方向的內部斷言類。

原始碼見 [判定順序](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_adtest.py#L24-L95)、[允許清單與四種執行](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/helper_torch.py#L210-L345)、[比較函數](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_library.py#L152-L246)及[前向逐座標計算](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/gradcheck.py#L461-L490)。

## 二階檢查換了什麼

**二階導數**描述一階導數如何隨輸入改變。只有一階回傳完整的 `(PASS, PASS)` 才會進入這一步。程式沿用同一份變異後的 API 描述，再生成一次程式和輸入，重新抽取用來決定隨機數序列的起始值（隨機種子），因此兩階的實際輸入值可能不同。

```text
Grad(f, new_inputs):
    outputs ← f(new_inputs)
    weights ← fixed tensors of ones matching the output shapes

    function g(x):
        y ← differentiable outputs of f(x)
        gradients ← differentiate the weighted sum of y with respect to x
                    while retaining the computation for further differentiation
        return gradients with missing entries removed

    return g

second_order_result ← Test(Grad(f, new_inputs), new_inputs)
```

以實數函數 `f(x) = x²` 為例，一階比較得到的導數應是 `2x`，二階改測 `g(x) = 2x`，期待導數為 `2`。對多輸出函數，這條路徑檢查固定權重組合後的梯度，不能推論它已分別驗證每個輸出的所有二階偏導。

對照 [進入條件](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_adtest.py#L173-L185)、[實際呼叫](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_adtest.py#L229-L245)、[`Grad`](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/helper_torch.py#L348-L402)和[重抽種子](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_api.py#L822-L841)。

## 導數不一致後，如何排除數值因素

以絕對值為例，`x = 0` 的左斜率是 `−1`，右斜率是 `1`。左右差分卻會算出 `0`。在這類點附近，即使出現差異，也不能據此認定 PyTorch 有缺陷。

另行啟動的篩選器只讀兩種差異：反向和前向不一致（`grad-rev-fwd`），以及自動微分與數值檢查不一致（`grad-nd`）。一階、二階各有這兩個目錄。篩選器按照以下順序取第一個符合的結果。

```text
Filter(f, x, source_dir):
    rev ← RevInv(f, x)
    fwd ← FwdInv(f, x)
    if each gradient is either missing or contains NaN: return "NaN"
    if both gradients exist and only one contains NaN: return "NaN-error"

    if source_dir is grad-nd:
        x ← raise the precision of x
        output ← f(x)
    else:
        output ← rev.value if available, otherwise fwd.value
    if any output has lower precision than any input: return "Precision"

    value, J ← f(x) and its numerical Jacobian
    repeat 5 times:
        x' ← add independent uniform noise in [−0.0001, 0.0001] to each element of x
        if f(x') is not close to value: return "Non-Diff"
        if the numerical Jacobian at x' is not close to J: return "Non-Diff"
    return "Pass"
```

函數值仍用絕對誤差 `0.1`、相對誤差 `0.001`。鄰近點的偏導矩陣比較用位置參數傳入 `torch.allclose`，實際變成絕對誤差 `0.001`、相對誤差 `0.1`。`Non-Diff` 表示附近觀測不穩定，這個抽樣檢查無法證明數學上不可微。

**篩選的 `Pass` 只代表通過以上檢查。** 腳本沒有要求原先的導數差異再次出現。即使檔案來自二階的 `grad/`，它仍呼叫 `Filter(fn, ...)`，沒有重建梯度函數 `Grad(fn, ...)`。所以讀二階候選時，要另外確認二階差異能否重現。

原始碼見 [篩選器如何執行存檔](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch-diff-filter.py#L189-L228)、[篩選順序](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/helper_torch.py#L425-L480)、[鄰近點檢查](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/helper_torch.py#L94-L131)及[數值差分](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/gradcheck.py#L198-L255)。
