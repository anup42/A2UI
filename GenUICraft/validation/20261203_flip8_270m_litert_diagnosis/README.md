# Why the step-6,400 LiteRT-LM results differ on Flip8

The [six-way Bixby50 test](../20261203_flip8_270m_cool_comparison/README.md) used the same trained Gemma 3 270M checkpoint on Galaxy Z Flip8 (SM-F776U, SM8850), with MTP off. Three effects matter when interpreting those scores.

| Backend | GGUF / LiteRT-LM raw v5.4 | What the checkpoint replay showed |
|---|---:|---|
| CPU | 70.62 / 65.93 | At 38 first disagreements, GGUF chose the reference token 24 times and LiteRT-LM 11 times. |
| GPU | 72.44 / 67.81 | 27 responses were byte-identical. For every one of the other 23, LiteRT-LM chose the W8 checkpoint's preferred token at the first observable disagreement. The median margin between the reference's two best tokens was 0.098. |
| NPU | 69.11 / 25.01 | At 46 evaluable first disagreements, GGUF chose the reference token 38 times and the Qualcomm LiteRT-LM package did so three times. On 27 of these, the NPU choice was more than one logit below the best choice. |

The raw scorer assigns zero to invalid Express. Four GPU responses were strict-valid only with GGUF, and one only with LiteRT-LM. Among the 36 GPU prompts where both were strict-valid, their scores contributed just 0.055 points to the overall 4.64-point gap. On NPU, 26 answers were strict-valid only with GGUF and two only with LiteRT-LM. The gap is already present in the generated text before Android repair. [Replay, per-case token IDs and limits](teacher_trace/README.md)

## GenUICraft prompt correction

The demo selected its legacy instructions and travel-checklist example for the step-6,400 portable package. The updated CPU/GPU provider identifies this exact W8 artifact by size and SHA-256, shares the compact prompt formatter with the GGUF provider and checks the rendered prompt before generation. All 50 Bixby50 prompt hashes match the training format. The app reserves a 6,144-token context because the SDK estimates fit from UTF-8 byte length and adds a safety margin. The generation limit stays at 4,000.

Two instrumented runs per backend on Flip8 exercised the normal demo provider with BXP-001. All processed the same 382 training-format tokens and produced strict-valid three-day weather tables. The regression verified the four columns and all twelve data cells against the original source. The GPU text was byte-identical to the standalone GPU response. The CPU text differed from the standalone CPU response. The app bundles LiteRT-LM 0.16.1 with GenUICraft SDK 0.6.46. The standalone harness uses LiteRT-LM 0.18.1.

| Corrected app provider | Raw weather v5.4 | Decode tokens/s on this response |
|---|---:|---:|
| CPU | 92.71 | 34.1–34.3 |
| GPU | 94.40 | 43.9–44.4 |

These are single-case checks through the app, measured with Android thermal status 0. The earlier standalone Bixby50 runs already used the frozen prompts. [App outputs and measurements](app_weather.json)

## What reduced decode speed

The earlier synthetic 512-input/256-output test suppressed EOS and end-of-turn tokens to force exactly 256 generated tokens. To isolate that setting, we ran three warm-engine trials per profile on the *same* 382-token weather prompt under LiteRT-LM 0.18.1. Each completed exactly 128 output tokens. Each of the six GPU FP32 outputs had the same SHA-256. No timed trial paused or reported throttling.

| Portable W8 settings | Median decode tokens/s | Observation |
|---|---:|---|
| GPU FP32, normal greedy | 50.62 | Full weather answer also reproduced at 51.88 tokens/s. |
| GPU FP32, stop tokens suppressed | 30.47 | Same 128 output tokens. The additional sampler work lowers the benchmark rate. |
| GPU FP16 activation override | 67.36 | Generated padding. The full request exhausted the 4,000-token limit. |
| CPU, native default / 4 / 6 threads | 59.10 / 60.84 / 59.47 | The complete weather answers were identical across the three thread settings. |

The demo already uses natural stopping. The 66% difference between the two GPU timing protocols is a measurement correction. In the earlier cool, matched natural-response subset, GGUF GPU still decoded at a median 108.82 tokens/s versus 57.19 for portable LiteRT-LM. Native logs showed that OpenCL handled all 802 GPU decode graph nodes. The sampler reported a fallback and a TopK channel-alignment error. XNNPACK delegated 644 of 802 CPU decode nodes across 220 partitions. These logs identify execution differences. They do not isolate the cost of each operation. [Per-trial timings, output hashes and thermal readings](litert_trials.csv)

## Qualcomm export and acceptance

The tested NPU artifact (`d45e4dad…`) is an older v2 build, with an 8,192-slot compiled cache. We changed only four token IDs in the second 128-token prefill chunk of a weather control, replacing 31°C / 20°C with 42°C / 16°C. The NPU emitted both replacement values. Both runs used all 382 input tokens and stayed at thermal status 0. This rules out wholesale loss of that chunk for this example. The free-running trace shows substantial divergence after generation begins. It does not identify a single faulty compiler operation.

Use the v3 QAT-bound exporter with `--cache-length auto` to compile a fresh SM8850 package. On this checkpoint the longest of the 50 frozen prompts is 967 tokens and the longest selected calibration example is 2,501 tokens including its answer. The resulting physical cache is **4,992 slots**, 39.1% fewer than 8,192, with the full 4,000-token generation budget. Changing an engine flag on the existing compiled file cannot resize its graph.

The on-device evaluator now requires all 50 bound prompts, at least 37 strict-valid raw answers and a mean raw score within five points below the same-checkpoint GPU control (67.8061). The old NPU scores fail that comparison. The existing checkpoint, split-graph, W8/A16, execution and per-case gates still apply. Recompilation requires the Linux x86-64 Qualcomm toolchain. A measured speed or accuracy improvement for the smaller NPU graph requires testing the resulting file on Flip8. [Export and device commands](../../../training/docs/SM8850_NPU_EXPORT.md)
