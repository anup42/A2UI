# Step-6,400 Gemma 3 270M W8 LiteRT-LM on Galaxy Z Flip8

The Windows conversion used the trained Hugging Face checkpoint and a matching portable LiteRT-LM graph. It materialized 127 per-row INT8 matrices, including the tied embedding/output weight, and 109 FP32 RMS normalization vectors. Independent readback verified all 236 stored checkpoint tensors, their quantization parameters and the tokenizer. The package requests FP32 GPU activations. The graph and tokenizer sections match the earlier portable export byte for byte.

| Artifact | SHA-256 |
|---|---|
| Step-6,400 model.safetensors | `96cd453c03ef304d90f1ca488e045898aa11ca6e5babef96e90b17f4357c5f46` |
| New portable LiteRT-LM, 285,594,512 bytes | `74f44024287f1073d53de486f0befd7eb9abf5b93ad2df1e86d0416af64b1bd4` |
| Existing step-6,400 Qualcomm AOT package | `d45e4dadbe63622ba05cd20dcf415d9c610a6cb2cfcfba8ae4eca20cbda80446` |

This was a manual conversion using a verified graph template. The original training pipeline's provenance check on the template failed because its preparation was bound to the original training config and the checkpoint came from a resumed run. The weight readback above is independent evidence. A fresh SM8850 ahead-of-time export requires the Linux x86-64 Qualcomm compiler and the original prepared calibration data. Neither was available on this Windows PC. See the [SM8850 export procedure](../../../training/docs/SM8850_NPU_EXPORT.md).

On Flip8 the portable file is under `/sdcard/Download/A2UI_270M_step6400_LiteRTLM/step6400_w8_fp32_cpu_gpu.litertlm`. GenUICraft can read the matching app-scoped copy at `/sdcard/Android/data/com.samsung.genuicraft/files/sdk_models/step6400-w8fp32/gemma-3-270m-a2ui-express-int8.litertlm`. Both copies were checksum-verified.

## On-device test

Native Android processes ran on one Galaxy Z Flip8 (SM-F776U, SM8850), with MTP off. The fixed-length test processed 512 input tokens and forced 256 output tokens. Each reported median uses two measured turns after one discarded warmup. The 0.18.1 Java harness and 0.19.1 C harness used different synthetic input content and host execution settings. The phone's thermal state varied across runs.

The quality check used Bixby50 weather case BXP-001, its frozen 382-token training prompt and the raw v5.4 scorer. Response times cover prompt processing through completed output, excluding engine load and UI rendering. Different backends generated different numbers of tokens. The weather harnesses allowed 600 tokens in Java and 768 in C. All measured weather outputs ended before those limits. A 5,120-token session has room for the longest frozen Bixby50 prompt (967 tokens) and the intended 4,000-token production output allowance. These single-case scores do not estimate full-suite accuracy.

| Backend and runtime | Session tokens | Fixed median decode, tok/s | Weather decode, tok/s | Weather response | Raw weather v5.4 and strict validity |
|---|---:|---:|---:|---:|---|
| CPU, portable W8, 0.18.1 | 8,192 | 37.69 | 45.89 | 6.59 s | 0.00, failed |
| CPU, portable W8, 0.19.1 | 8,192 | 25.02 | 21.11 | 14.38 s | 0.00, failed |
| GPU, portable W8, 0.18.1 | 8,192 | 8.08 | 41.43 | 6.87 s | 94.40, passed |
| GPU, portable W8, 0.18.1 | 5,120 | 19.57 | 14.35 | 20.17 s | 94.40, passed |
| GPU, portable W8, 0.19.1 | 8,192 | 11.99 | 11.51 | 25.35 s | 94.40, passed |
| NPU, existing SM8850 AOT, 0.19.1 | 8,192 | 31.78 | 30.96 | 6.82 s | 0.00, failed |

The GPU used OpenCL. Its three weather outputs were byte-identical. At 5,120 the Java runtime recorded updating the cache shapes for both prefill and decode. The shorter session delivered 2.42× the fixed-length throughput of the 8,192-token Java run. The phone's thermal status was 3 throughout the shorter fixed test and rose from 2 to 4 during the longer one. The shorter-context weather test began at status 4 and took longer, so these timings do not isolate the effect of cache size.

The CPU's 274-token Java output preserved three days of forecast values but referenced an undefined list. Qualcomm HTP dispatch was confirmed for the compiled model. Its 199-token weather response had malformed root syntax. The GPU finished after 269 tokens.

We also sent the same weather prompt to the **new portable file** with the NPU explicitly selected. The on-device Qualcomm compiler partitioned prefill into 20 groups and decode into two. Engine initialization took 160.28 s. At the first invocation the dispatch delegate reported `Failed to find Qualcomm options in LiteRtOptions`, and the run exited before producing a response. This test yielded no decode timing for the portable file on NPU. The NPU rate in the table belongs to the separate AOT build from the same checkpoint.

The same checkpoint's earlier llama.cpp Hexagon Q8_0 run reached 99.08 decode tokens/s on the 512/256 workload. On this particular weather request it generated 377 tokens at 129.27 tokens/s in 2.98 s, received 0 raw and scored 88.90 after Android repair. Across all 50 cases it scored 69.11 raw. Those figures come from a separate run of the GGUF with different kernels and thermal conditions.

See [individual timings and output hashes](measurements.json) and the [earlier GGUF and LiteRT-LM Bixby50 comparison](../20261203_flip8_270m_hexagon/README.md).
