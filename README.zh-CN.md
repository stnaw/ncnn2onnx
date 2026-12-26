# ncnn2onnx

[English](README.md) | 简体中文

把 NCNN 模型转换至 ONNX 模型。

> 实验性工具，请自行验证转换结果。欢迎提交 PR。

## 兼容版本

- **NCNN**：`.param`（magic `7767517`）+ `.bin`（FP32 / FP16 / INT8），已在 ncnn `1.0.20260526` 验证
- **导出 ONNX**：ONNX Opset 17（IR Version 8，FP32）

## 精度与性能

- **推理速度**：相比原模型推理耗时约 `0.96× – 1.05×`（GPU）
- **输出误差**：原生 `.param/.bin` 转换最大绝对误差 `1e-6 – 4e-6`（`cos = 1.0000`）；往返测试常规误差 `0 – 5e-4`（余弦相似度 `0.9968 – 1.0000`）

## 使用方式

告诉你的 agent：

```text
使用 https://github.com/stnaw/ncnn2onnx 把 NCNN 模型转换为 ONNX
```
