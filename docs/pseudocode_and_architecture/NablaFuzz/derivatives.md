# 求導與篩選的逐檔虛擬碼

[逐檔索引](files.md) · [總覽](README.md) · [判定順序與篩選規則](comparison.md)

把每個輸出元素對每個輸入元素的偏導數排成矩陣，稱為**雅可比矩陣**（`J`）。從輸入追蹤變化到輸出稱為**前向**，從輸出回推到輸入稱為**反向**。兩者都沿著程式的運算步驟自動求導。稍微改變輸入、用輸出差估計導數則稱為**數值微分**。

| 想追哪個結果 | 實際呼叫 |
| --- | --- |
| 反向與前向的兩份 `J` | `helper_torch.py` 兩次呼叫隨附的 `gradcheck.py` 裡的 `get_jacobians` |
| 自動求導能否通過數值檢查 | `NDCheck` 呼叫安裝的 PyTorch 內建 `torch.autograd.gradcheck` |
| 差異在附近是否穩定 | `torch-diff-filter.py` 執行 `Filter`，經 `is_differentiable` 呼叫隨附的 `get_numerical_jacobian` |

## `helper_torch.py`

### 主測試如何收集觀測值

[執行函數](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/helper_torch.py#L240-L345)拿到同一組輸入後，各自複製張量。張量的 `requires_grad` 表示需要追蹤求導，`grad_fn` 指向產生它的運算所對應的反向函數。只記錄非零項等少數座標及其值的張量稱為**稀疏張量**。

```text
DirectInv(f, x):
    return the status, value and error from calling f on a copy of x

RevInv(f, x):
    y ← f(copy of x with gradient tracking)
    if y or one of its top-level elements has a grad_fn:
        run backward on the sum of the first such tensor
    J ← get_jacobians(f, fresh tracked copy of x, backward_ad=True)
    return status, y, J and error

FwdInv(f, x):
    pair each tracked input copy with a random direction of the same shape
    y ← run f with these pairs and collect the output values
    J ← get_jacobians(f, fresh tracked copy of x, backward_ad=False)
    return status, y, J and error

NDCheck(f, x, mode):
    z ← copy x with gradient tracking and double precision
    run torch.autograd.gradcheck on (f, z) with only mode enabled
        use step 1e-6, absolute tolerance 0.1 and relative tolerance 0.001
        enable sparse checks if any input has is_sparse set
    return status and error
```

兩個方向都把第一次執行的輸出與另一次求出的 `J` 交回判定器。若求導中途失敗，已取得的函數值可能仍在，矩陣則可能為空。判定器按[錯誤訊息片段](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/helper_torch.py#L210-L237)辨識允許的錯誤與內部斷言失敗。二階用的 [`Grad`](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/helper_torch.py#L348-L402) 和逐例篩選的 [`Filter`](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/helper_torch.py#L443-L480) 虛擬碼見[微分判定與篩選](comparison.md)。

### 篩選時的精度規則與其他工具

`Filter` 以[元素型別的等級](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/helper_torch.py#L405-L440)找出可能損失精度的輸出。下列 `is_grad_differentiable` 是[另一個檢查梯度在附近是否穩定的工具](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/helper_torch.py#L134-L207)，目前篩選腳本沒有呼叫它。

```text
is_high_to_low_precision(inputs, output):
    rank integer and boolean < bfloat16 < float16 < float32 = complex64
         < float64 = complex128
    return whether any output tensor ranks below any input tensor

is_grad_differentiable(f, x):
    if not is_differentiable(f, x): return false
    w ← random output weights in [−1, 1] with gradient tracking
    define g(x, w) as the nonmissing gradients of f with output weights w
    return is_differentiable(g, (x, w))
```

[診斷工具](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/helper_torch.py#L22-L91)另可判斷輸出是否帶求導資訊、摘要張量形狀與型別，以及逐元素找最大絕對差、相對差和各自位置。`get_res_info` 遇到列表或元組時先把它重設為空列表，所以這個分支回傳的摘要是 `[]`。主測試比較數值時使用 `TorchLibrary.is_equal`。

## `gradcheck.py`

### 兩個方向如何組成完整矩陣

假設 `f` 有兩個實數輸入和三個實數輸出。前向每次只讓一個輸入方向變動，要走兩個方向。反向每次只選一個輸出往回推，要走三個方向，程式還會重做一次來檢查是否穩定。

```text
get_jacobians(f, x, backward_ad):
    evaluate f(x) and check the supported output layouts
    if inputs or outputs are complex:
        collect blocks for the imaginary parts, then for the real parts
    else:
        collect one set of blocks
    return only tensors from the collected blocks

CollectBlocks(f, x, outputs):
    if no output requires gradients: return []
    if backward_ad:
        for each tracked output:
            twice, select one output coordinate at a time and backpropagate
            stack input gradients, filling missing entries with zeros
            compare the two runs and keep the first set of matrices
    else:
        for each tracked input:
            activate one coordinate at a time and evaluate f
            collect output derivatives, filling missing entries with zeros
            reset the active coordinate after each evaluation
```

[反向](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/gradcheck.py#L748-L824)把重跑一致性等檢查結果另存為布林值。[`get_jacobians`](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/gradcheck.py#L2237-L2366) 只保留張量，這些布林值不會傳到判定器。反向先按輸出再按輸入收集矩陣，[前向](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/gradcheck.py#L400-L492)則先按輸入再按輸出。若輸入和輸出各有多個張量，直接逐項比較兩份列表時，矩陣的對應順序可能不同。

### 篩選用的數值矩陣

每次只改動一個座標，比較左右兩側的輸出，稱為**中央差分**。左右距離各為 `h`，所以分母是 `2h`。篩選器傳入 `h = 10⁻⁶`。以座標與值成對儲存的稀疏格式稱為 `COO`。

```text
get_numerical_jacobian(f, x, h):
    split complex outputs into real and imaginary functions if needed
    for each function and each input requiring gradients:
        for each coordinate, visiting only stored entries for sparse COO inputs:
            save the original value
            evaluate f at the coordinate minus h and plus h
            restore the original value
            require both outputs to have matching shapes and types
            store (right − left) / (2h) at the coordinate's flattened index
            for complex inputs, also perturb the imaginary component
    return the assembled matrices
```

程式[從儲存位置算出完整陣列中的索引](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/gradcheck.py#L74-L132)，再[組裝矩陣](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/gradcheck.py#L344-L375)。[差分核心](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/gradcheck.py#L198-L283)也可只取左側或右側，這時另一側改用原輸出，分母改為 `h`。

### 另附的完整檢查、快速模式與二階檢查

以下是隨附檔案內的[獨立檢查入口](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/gradcheck.py#L1999-L2074)。主實驗的 `NDCheck` 和 `Grad` 都沒有走這條路。快速模式用一個隨機輸入方向 `u` 來估計輸出變化 `Ju`。反向再選一組輸出權重 `v`，把多個輸出合成一個數，就能比較兩種算法得到的同一個加權值。

```text
gradcheck(f, x, options):
    validate requested modes, gradient tracking and supported tensor layouts
    for each requested mode:
        split complex outputs for reverse mode or complex inputs for forward mode
        if fast_mode is off:
            compare complete numerical and automatic derivative matrices
            if no outputs require gradients, check for zero numerical derivatives
        else:
            sample a unit direction u and estimate Ju by finite differences
            forward: compare this estimate with the forward derivative along u
            reverse: compare dot(v, estimate) with dot(reverse_gradient(v), u)
            if the comparison fails, recompute full matrices for diagnostics
        if requested, compare batched derivatives with two separate evaluations
        if requested, check how missing derivatives are handled
    for reverse mode, check that zero output weights produce zero or absent gradients
    report success or a check failure

gradgradcheck(f, x, w):
    if w is absent, generate random weights matching the outputs
    define g(x, w) as the tracked input gradients of f with output weights w
    run local gradcheck on g with both x and w as inputs
```

- [逐元素模式](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/gradcheck.py#L1550-L1616)檢查每個偏導數。[快速模式](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/gradcheck.py#L1765-L1910)只檢查抽到的方向，並依方向與權重調整容許誤差。上面描述其設計。這版[呼叫處](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/gradcheck.py#L565-L594)將 `is_forward_ad` 傳入 `outputs` 的位置，又把 `kind` 和 `outputs` 的順序與[函數定義](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/gradcheck.py#L529-L545)對調，不能據此認定快速模式可正常工作。
- [批次檢查](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/gradcheck.py#L995-L1115)把兩個方向合成一次運算，再與分開算的結果比較。[缺失導數檢查](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/gradcheck.py#L1173-L1323)測試省略方向或權重時的行為。
- [`gradgradcheck`](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/gradcheck.py#L2145-L2234)把輸出權重也當作輸入。主實驗的 `Grad` 則把權重固定在函數內。

## `torch-diff-filter.py`

反向與前向的導數差異存在 `grad-rev-fwd/`，與數值微分的差異存在 `grad-nd/`。每個目錄有一階、二階兩種位置，對應四份統計表。[腳本入口](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch-diff-filter.py#L238-L285)決定讀哪些檔案，實際數值分類交給 `helper_torch.Filter`。

```text
filter(target = "union"):
    clear torch-filter.log and all four summary tables
    for each torch.* directory in sorted order under ../output-ad/torch/<target>:
        for each existing discrepancy directory at either order:
            reset execution and classification counts
            for each file whose name does not start with "diff-":
                read nonempty lines and evaluate the last line as input names
                append a call to Filter(fn, inputs, is_ND = directory is grad-nd)
                run the combined code in this process
                save code, status and label or error as diff-<filename>
                log the result and count its execution status
                if execution succeeded: count the returned label
            append one row to the corresponding summary table
```

[逐檔執行](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch-diff-filter.py#L189-L236)時，讀取末行的步驟在 [`run_code` 的例外處理](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch-diff-filter.py#L24-L34)之外，格式錯誤可能中止整輪篩選。二階檔也會把原函數 `fn` 傳給 `Filter`。各欄如何解讀見[實驗與結果](experiments.md)。

下列[輔助函數](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch-diff-filter.py#L37-L186)沒有接上這個入口。`NaN` 是浮點運算中代表無效數值的標記，字串搜尋只能找出程式文字中的特定寫法。

```text
run(file):
    launch Python with a 60-second timeout
    return Timeout, Fail or Success with captured output on success

Code inspection helpers:
    locate the function definition, random seed and tensor descriptions
    collect tensor creation lines and the lines that enable gradients
    search the code for textual NaN patterns
    compare input and output precision using type descriptions

analyze_api(api, results):
    for each successful result with no NaN, no precision loss and stable derivatives:
        append api and the case ID to the output file
    return the counts of selected and rejected cases
```
