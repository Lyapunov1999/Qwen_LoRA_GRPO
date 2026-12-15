# 第四轮：当前 SFT 的六条真实监督样本

样本由实际训练 CSV 选取，每个表达式形状取第一条。显式 prompt 只含 user 消息；system 来自固定版本 tokenizer 的 chat template，原样展示。以下 token IDs 来自实际 Trainer collator 中非 -100 的 labels。Token pieces 中换行和空格分别标记为 \n 与 ␠。

## train_0000 · hard

原始表达式：33 * 50 - 83　原始答案：1567。

System、user prompt 与 assistant completion 的完整渲染：

```text
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
Calculate 33 * 50 - 83.
End your response with a separate line in the format FINAL: <integer>.<|im_end|>
<|im_start|>assistant
FINAL: 1567<|im_end|>
```

最后一个 <|im_end|> 后还有换行。Loss token IDs：[151644, 77091, 198, 98848, 25, 220, 16, 20, 21, 22, 151645, 198]。

Loss token 序列：`<|im_start|>` | `assistant` | `\n` | `FINAL` | `:` | `␠` | `1` | `5` | `6` | `7` | `<|im_end|>` | `\n`。

## train_0001 · medium

原始表达式：54 + 5 * 9　原始答案：99。

System、user prompt 与 assistant completion 的完整渲染：

```text
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
Calculate 54 + 5 * 9.
End your response with a separate line in the format FINAL: <integer>.<|im_end|>
<|im_start|>assistant
FINAL: 99<|im_end|>
```

最后一个 <|im_end|> 后还有换行。Loss token IDs：[151644, 77091, 198, 98848, 25, 220, 24, 24, 151645, 198]。

Loss token 序列：`<|im_start|>` | `assistant` | `\n` | `FINAL` | `:` | `␠` | `9` | `9` | `<|im_end|>` | `\n`。

## train_0002 · easy

原始表达式：66 - 41　原始答案：25。

System、user prompt 与 assistant completion 的完整渲染：

```text
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
Calculate 66 - 41.
End your response with a separate line in the format FINAL: <integer>.<|im_end|>
<|im_start|>assistant
FINAL: 25<|im_end|>
```

最后一个 <|im_end|> 后还有换行。Loss token IDs：[151644, 77091, 198, 98848, 25, 220, 17, 20, 151645, 198]。

Loss token 序列：`<|im_start|>` | `assistant` | `\n` | `FINAL` | `:` | `␠` | `2` | `5` | `<|im_end|>` | `\n`。

## train_0003 · easy

原始表达式：69 + 92　原始答案：161。

System、user prompt 与 assistant completion 的完整渲染：

```text
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
Calculate 69 + 92.
End your response with a separate line in the format FINAL: <integer>.<|im_end|>
<|im_start|>assistant
FINAL: 161<|im_end|>
```

最后一个 <|im_end|> 后还有换行。Loss token IDs：[151644, 77091, 198, 98848, 25, 220, 16, 21, 16, 151645, 198]。

Loss token 序列：`<|im_start|>` | `assistant` | `\n` | `FINAL` | `:` | `␠` | `1` | `6` | `1` | `<|im_end|>` | `\n`。

## train_0007 · medium

原始表达式：47 * 4　原始答案：188。

System、user prompt 与 assistant completion 的完整渲染：

```text
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
Calculate 47 * 4.
End your response with a separate line in the format FINAL: <integer>.<|im_end|>
<|im_start|>assistant
FINAL: 188<|im_end|>
```

最后一个 <|im_end|> 后还有换行。Loss token IDs：[151644, 77091, 198, 98848, 25, 220, 16, 23, 23, 151645, 198]。

Loss token 序列：`<|im_start|>` | `assistant` | `\n` | `FINAL` | `:` | `␠` | `1` | `8` | `8` | `<|im_end|>` | `\n`。

## train_0015 · hard

原始表达式：(59 - 58) * 5　原始答案：5。

System、user prompt 与 assistant completion 的完整渲染：

```text
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
Calculate (59 - 58) * 5.
End your response with a separate line in the format FINAL: <integer>.<|im_end|>
<|im_start|>assistant
FINAL: 5<|im_end|>
```

最后一个 <|im_end|> 后还有换行。Loss token IDs：[151644, 77091, 198, 98848, 25, 220, 20, 151645, 198]。

Loss token 序列：`<|im_start|>` | `assistant` | `\n` | `FINAL` | `:` | `␠` | `5` | `<|im_end|>` | `\n`。
