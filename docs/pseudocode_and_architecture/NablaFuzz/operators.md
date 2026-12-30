# 從呼叫紀錄產生程式，從執行結果寫出案例

[逐檔索引](files.md) · [總覽](README.md) · [案例生成範例](generation.md)

這裡的 API 是被測的函數、方法或類別，張量是用來儲存多維數值的陣列。以 `torch.abs(x)` 為例，`input` 是函數定義裡的參數名，`x` 是這次呼叫提供的值。把兩者配對稱為**綁定**。下表列出六個檔案的分工。文中「主流程」指 [torch_adtest.py](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_adtest.py#L167-L185) 實際執行的測試。

| 步驟 | 誰處理 | 交給下一步的東西 |
| --- | --- | --- |
| 描述呼叫 | `API`、`ArgDef` | 被測函數名與每個參數的定義 |
| 準備參數 | `Argument`、`TorchArgument` | 可以隨機改動的值或張量描述 |
| 產生程式 | `TorchAPI` | 函數定義、輸入建立碼、輸入變數名 |
| 比較與存檔 | `TorchLibrary`、`Library` | 是否相等，以及各分類目錄中的案例檔 |

## `classes/api.py`

[API](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/api.py#L7-L48) 保存目標名稱，負責把 Python 片段排成正確縮排。主流程用 `indent_code` 組合函數。其他產生器還能用 `try_except_code` 把錯誤收進指定變數。下文的 `emit` 都指寫出程式文字，執行發生在另一個步驟。

```text
indent_code(block, depth):
    prefix each nonempty line with 4 × depth spaces
    return the indented lines with line breaks

try_except_code(body, error_target, on_success, on_error):
    emit a try block containing the indented body
    emit an exception handler that saves the error text to error_target
    append on_error inside that handler if supplied
    if on_success exists, emit it in an else block
```

這個基底類別的 `mutate`、`to_code`、`to_dict` 與 `generate_args_from_record` 都是空方法。PyTorch 路徑的實作要看下方的 `TorchAPI`。

## `classes/argdef.py`

[ArgDef](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/argdef.py#L7-L29) 描述參數的規則。`case` 是這次綁定的物件，每換一筆紀錄就會重設。`api_args` 是資料庫裡存放這些規則的集合。

```text
ArgDef.new(record):
    copy the name, optional flag, keyword requirement, default and description
    collect allowed types into a set
    case ← None
    ignore ← false
    return the definition
```

另有[參數配對工具](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/argdef.py#L31-L91)。它計算兩個參數名互換所需的最少字元編輯次數，除以較長名稱的長度，再用 1 減去這個比例，作為名稱相似度。主流程從資料庫抽取其他呼叫的參數時，使用[預先算好的機率](generation.md)，沒有執行這套評分。

```text
similarity(A, B):
    for each pair of definitions a = A[i], b = B[j]:
        treat "_input_tensor" as "input" when comparing names
        score ← normalized name similarity
        if a has allowed types:
            add the fraction of a's types also accepted by b
        if neither list starts with "_input_tensor":
            add 1 − abs(i − j) / max(length(A), length(B))
        store score at [i, j]
    return the score matrix
```

`perfect_match` 另要求原始名稱相同、可接受型別有交集。`args_similar` 傳入了 `arg_similar` 不接受的兩個權重，直接用它處理非空清單會出錯。

## `classes/argument.py`

[Argument](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/argument.py#L23-L176) 表示單一參數。隨機改動參數稱為**變異**。值變異保留原型別，型別變異則重選型別並設定相應的初始值。

```text
mutate(argument, operation):
    if argument is a list or tuple:
        apply the same operation to each element and return
    if changing the type of a number, string or boolean:
        choose another type from integer, float, string and boolean
        initialize a value of that type and return
    if changing the value:
        number  → with 20% probability pick a preset, otherwise add an integer from −4 to 3
        string  → with 20% probability pick a preset, otherwise keep the string
        boolean → invert it
        None    → leave it unchanged
    apply any supplied integer bounds
```

`to_code` 把數字、字串、布林值和 `None` 寫成賦值語句。容器與張量的程式生成、`None` 的型別變異由下一個檔案接手。`get_type` 先辨識布林值再辨識整數，避免把 Python 的 `True` 當成整數。

## `classes/torch_api.py`

### 從紀錄還原一個參數

[辨識輸入型別](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_api.py#L258-L355)時，`TorchArgument` 用 `shape` 記住張量各維度的長度，用 `dtype` 記住元素型別。形狀與型別能描述如何重新造一個張量，實際元素值則重新生成。

```text
generate_arg_from_signature(field):
    if field is a list or tuple: decode each item recursively
    if field describes a tensor:
        require shape and dtype for a dictionary
        use a 2 × 2 float32 tensor for the generic tensor marker or a nonsequence shape
        otherwise resolve dtype and sample a compatible value range
    else decode a PyTorch type, device, memory format or ordinary value
    return the argument object

mutate_tensor(t):
    for a value mutation: resample the range used to fill t
    for a type mutation:
        with 10% probability, try changing the number of dimensions:
            append a dimension of size 1 with probability 20%, otherwise drop the last if present
        for each dimension, with 50% probability change its length, bounded below by zero
        with 30% probability resample dtype and the value range
```

[範圍選擇](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_api.py#L154-L256)限制布林張量只能用 0 或 1，無符號 8 位元整數的下界固定為 0。`to_record` 可把參數轉回紀錄格式，張量只留下形狀與型別。另有一個命名落差，`None` 的型別變異讀的是 `_support_types`，PyTorch 自訂清單卻叫 `_supported_types`，所以此處實際抽到的是基底類別的型別。

### 從參數物件到可測的函數

[TorchAPI](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_api.py#L373-L457) 先載入定義，對每個案例重做綁定，預設會變異參數。類別的 `input_signature` 存放呼叫物件時要傳入的參數，`output_signature` 是過去的輸出描述。下列虛擬碼補充 [PrepareCase](generation.md) 中的綁定與生成步驟，說明[程式產生器](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_api.py#L822-L993)如何決定哪些張量要交給測試器求導。**稀疏張量**指以位置與對應數值儲存部分元素的張量。為了重現隨機數列，程式會記下數列的起始值，稱為**隨機種子**。

```text
get_invocation(record):
    clear previous bindings and decode all fields except output_signature
    bind numbered arguments in order, skipping the receiver slot for tensor methods
    bind known named arguments unless ignored, keeping input_signature separate

to_differential_fn_code():
    for each argument definition in order:
        if it specifies the device: use the chosen device and continue
        skip unbound or ignored arguments
        pass optional arguments by name and omit the receiver from the argument list
    if testing a class:
        construct the instance once and inspect the items in input_signature
    else inspect the bound arguments, including the receiver of a tensor method

    for each inspected top-level argument:
        if it is a floating-point or complex tensor:
            add its name to the function inputs and emit tensor creation code
        else prepare it once as a fixed value
    emit a function calling the instance, tensor method or ordinary function
    prepend tensor descriptions and a PyTorch random seed
    return the function code, tensor creation code and ordered input variable names
```

對接受任意數量位置參數的 `*shape` 等欄位，[原始迴圈](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_api.py#L393-L404)每次都取同一個索引，可能把第一個剩餘值重複多次。另請留意 `device` 由產生器指定，預設為 CPU，即使該欄未綁定也會填入。

```text
TorchArgument.to_code(tensor):
    size ← 1
    for each dimension from last to first:
        if size × length exceeds the element limit: set length to 1
        size ← size × length
    if a new tensor is needed:
        emit uniform samples for floats or complex values, random integers otherwise
    emit a separate line to clone, detach, move to the device
        and optionally convert to sparse storage or enable differentiation
```

[張量建立碼](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_api.py#L64-L132)可寫出上述兩部分，但主流程用 [split_tensor_code](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_api.py#L1038-L1058) 只取出求導輸入的建立與填值部分。因此即使某個位置標為稀疏，也不能只靠這個標記斷定最終輸入真的採用稀疏儲存。

### 主流程沒有呼叫的產生器

對各輸出與各輸入配對計算偏導數，排成的矩陣稱為**雅可比矩陣**。針對單一數值輸出，把它對各輸入的偏導數排成陣列，就得到**梯度**。從輸入向輸出計算導數叫前向，從輸出回推叫反向。下面的[額外產生器](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_api.py#L542-L820)把不同檢查寫進測試程式。主流程另由 [torch_adtest.py](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/torch_adtest.py#L229-L245) 執行判定。

```text
BuildSeparateCheck(kind):
    prepare fixed arguments, a function and candidate inputs
    if no input can be differentiated: return an empty script
    choose the intended check:
        to_forward_pass_code → call with gradient tracking off and on
        to_fb_compare_code   → collect reverse and forward Jacobians separately
        to_gradcheck_code    → check first derivatives using float64 or complex128 inputs
        to_gradgradcheck_code → check derivatives of gradients using the same type choices
    for the last two checks, first test whether the output supports differentiation
    emit the chosen calls and their exception handlers
```

以上描述產生器的設計。`to_forward_pass_code` 在設定 `code` 前就對它做加法，另兩個數值檢查產生的程式會匯入這份版本未附的 `helper` 模組。不能假設這些片段都可以直接執行。

[一般呼叫](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_api.py#L470-L540)與[第二次呼叫](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_api.py#L995-L1035)還可供下節的裝置和精度測試使用。[呼叫選項](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_api.py#L1061-L1125)控制錯誤處理、計時和求導。

```text
BuildCall(options):
    to_code      → prepare arguments and emit the original call
    to_diff_code → reuse tensor copies on the graphics processor or cast them to the recorded dtype
    if exception handling is enabled:
        capture the error text on failure
        if requested after success, differentiate the sum of outputs and collect input gradients
    if timing is enabled: replace the result with elapsed time
```

## `classes/torch_library.py`

主流程用 [is_equal](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_library.py#L151-L246) 比較函數值和偏導矩陣。`atol` 是固定的容許誤差，`rtol` 是隨數值大小調整的容許比例。`NaN` 代表無有效數值，檢查重複執行是否穩定時可選擇接受同位置的 `NaN`。

```text
is_equal(x, y, atol = 0.1, rtol = 0.001):
    if one is a tensor and the other a list or tuple:
        return whether the tensor matches any element
    if their argument kinds differ: return false
    if both are tensors:
        reject different shapes and copy both to the CPU
        if element types differ, reject or convert to a common lower precision
        expand sparse tensors to dense form
        compare integer and boolean tensors exactly
        compare floating values within tolerance, testing complex parts separately
    if both are lists or both are tuples:
        require equal lengths and recursively compare corresponding elements
    if both are scalar floats: return abs(x − y) < atol + rtol × abs(x)
    otherwise return x = y
    on a comparison exception: return false
```

另有[三種獨立的判定規則](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_library.py#L18-L149)，程式稱作 **oracle**。`CUDA` 指用 NVIDIA 圖形處理器（GPU）運算的路徑。這裡的 `PRECISION` 比較兩次執行耗時。主流程沒有呼叫 `test_with_oracle`。

```text
test_with_oracle(api, mode):
    generate the script, save temp.py and execute the code in this process
    if mode is CRASH:
        flag an internal assertion, fail on other errors, otherwise succeed
    if mode is CUDA:
        compare the CPU and GPU runs
        flag an internal assertion or an error on exactly one device
        if both devices succeed: flag unequal outputs
        if both report ordinary errors: count as success
        fail on other unhandled execution errors
    if mode is PRECISION:
        read the elapsed times labeled time_low and time_high
        fail on execution errors or missing floating-point timings
        flag the case if time_low > 10 × time_high and time_high > 0.001 seconds
    save the script under potential-bug, fail or success
```

精度測試的預設門檻取自 [TorchLibrary 建構式](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_library.py#L9-L16)。[原始呼叫](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/torch_api.py#L487-L522)只把降低精度的選項傳給類別的 `input_signature`，一般參數沒有收到此選項。兩次產生程式使用的變數名稱也可能不相符，因此計時欄位的名稱無法保證兩次執行的實際精度不同。

## `classes/library.py`

[Library](../../../baseline/NablaFuzz/NablaFuzz-PyTorch-Jax/src/classes/library.py#L7-L41) 提供各目錄獨立編號的寫檔方法，主流程透過 `TorchLibrary.write_to_dir` 使用它。獨立判定規則使用的目錄則在建立物件時另外準備。

```text
write_to_dir(directory, code):
    if output is disabled: return
    parse each .py filename as a number, skipping the extension and diff- files
    id ← 1 + largest number, using 0 when empty
    write code to directory / "<id>.py"
    return id as text

Library(directory):
    for each of crash-oracle, cuda-oracle and precision-oracle:
        create success, potential-bug and fail subdirectories
```

同一編號在不同目錄代表各自的寫入順序。如何從分類追查原始案例，見[實驗與結果](experiments.md)。
