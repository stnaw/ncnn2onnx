# ncnn2onnx

English | [简体中文](README.zh-CN.md)

Convert NCNN models to ONNX models.

> Experimental tool — please validate converted outputs before use. PRs welcome.

## Compatibility

- **NCNN**: `.param` (magic `7767517`) + `.bin` (FP32 / FP16 / INT8), verified on ncnn `1.0.20260526`
- **Exported ONNX**: ONNX Opset 17 (IR Version 8, FP32)

## Accuracy & Performance

- **Inference Speed**: Steady-state latency is roughly `0.96× – 1.05×` (GPU) compared to the original model
- **Output Error**: Native `.param/.bin` conversion max absolute error is `1e-6 – 4e-6` (`cos = 1.0000`); round-trip tests typically fall within `0 – 5e-4` (cosine similarity `0.9968 – 1.0000`)

## Usage

Tell your agent:

```text
Use https://github.com/stnaw/ncnn2onnx to convert NCNN models to ONNX.
```
