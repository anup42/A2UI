# Gemma 3 270M step 6,400 on a cool Galaxy Z Flip8

3 December 2026. All six runs used the same trained Hugging Face checkpoint on the SM-F776U (SM8850). Native backend execution was verified and MTP was off. The speed comparison used fixed token counts. The quality comparison used the 50 frozen Bixby50 prompts.

GGUF on CPU had the fastest decode (144.5 tokens/s) and the highest score after Android repair (93.36/100). GGUF on GPU had the highest raw score (72.44/100). NPU showed the largest difference between formats, with GGUF ahead by 44.10 raw points.

| Backend | Runtime and format | Raw v5.4 / 100 | Strict raw / 50 | After Android repair / 100 | Strict repaired / 50 | Median decode tok/s | Median prefill tok/s | Median 512+256 latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CPU | llama.cpp Q8_0 GGUF | 70.62 | 38 | 93.36 | 50 | 144.53 | 1333 | 2.17 s |
| CPU | LiteRT-LM portable W8 | 65.93 | 36 | 93.01 | 50 | 60.90 | 998 | 4.72 s |
| GPU | llama.cpp Q8_0 GGUF | 72.44 | 40 | 92.74 | 50 | 126.39 | 2192 | 2.27 s |
| GPU | LiteRT-LM portable W8 | 67.81 | 37 | 92.71 | 50 | 30.50 | 1468 | 8.75 s |
| NPU | llama.cpp Q8_0 GGUF | 69.11 | 38 | 93.04 | 50 | 109.85 | 5698 | 2.42 s |
| NPU | LiteRT-LM W8 SM8850 AOT | 25.01 | 14 | 77.33 | 47 | 31.20 | 2263 | 8.55 s |

## Differences on matched prompts

| Backend | GGUF minus LiteRT-LM, raw v5.4 points | GGUF higher / lower / tied, of 50 | Byte-identical outputs / 50 | GGUF / LiteRT-LM decode rate |
|---|---:|---:|---:|---:|
| CPU | +4.69 | 15 / 10 / 25 | 12 | 2.37× |
| GPU | +4.64 | 8 / 1 / 41 | 27 | 4.14× |
| NPU | +44.10 | 33 / 5 / 12 | 1 | 3.52× |

## Natural Bixby response speed

The fixed-length LiteRT-LM test above suppresses stop tokens. A controlled Flip8 follow-up on an identical weather prefix measured **30.47 tokens/s with suppression and 50.62 with normal stopping** on GPU. Use the natural-response table below for application comparisons. [Sampler experiment and checkpoint replay](../20261203_flip8_270m_litert_diagnosis/README.md)

For each backend, this subset includes only prompts freshly measured in both formats, starting at or below 38.3 °C skin, with no cooling pause and thermal status 0 throughout. Each format generated a natural answer and could stop at a different length. The medians describe these matched prompts. Longer requests that needed cooling are represented in the quality scores and in the individual timing records.

| Backend | Matched cases | GGUF median decode tok/s | LiteRT-LM median decode tok/s | GGUF median response | LiteRT-LM median response |
|---|---:|---:|---:|---:|---:|
| CPU | 13 | 138.53 | 56.12 | 3.38 s | 7.65 s |
| GPU | 13 | 108.82 | 57.19 | 3.80 s | 6.40 s |
| NPU | 2 | 109.82 | 34.68 | 2.77 s | 11.31 s |

## Bixby weather example (BXP-001)

All six configurations processed the same 382-token Bengaluru weather input. GGUF on GPU returned the three-day forecast table with distinct element IDs. GGUF on CPU also returned the table, but defined both forecastNote and forecastList twice, which failed strict validation. The LiteRT-LM NPU output contained stray text after its root declaration and omitted two days of forecasts. All six requests ran without a cooling pause.

| Format / backend | Generated tokens | Decode tok/s | Response time | Raw weather v5.4 |
|---|---:|---:|---:|---:|
| GGUF / CPU | 321 | 146.49 | 2.47 s | 0.00 |
| LiteRT-LM / CPU | 274 | 62.40 | 4.74 s | 0.00 |
| GGUF / GPU | 257 | 126.21 | 2.23 s | 96.26 |
| LiteRT-LM / GPU | 269 | 56.58 | 5.02 s | 94.40 |
| GGUF / NPU | 377 | 109.09 | 3.55 s | 0.00 |
| LiteRT-LM / NPU | 199 | 32.64 | 6.40 s | 0.00 |

## Timing and temperature

Each measured turn processed 512 input tokens (BOS plus 511 identical tokens) and generated exactly 256 tokens. Three turns per format and backend followed an untimed warmup. The table gives medians of native decode and prefill counters. Across the 18 accepted turns the live skin sensor ranged from 37.5 to 38.8 °C, the HAL battery sensor peaked at 35.6 °C, and Android thermal status stayed at 0. None of those turns paused. Latency excludes engine load and UI rendering. The GGUF request used a USB-forwarded loopback connection and the LiteRT-LM timer covered the native send call.

The display was off for the measurements. A device-side guard sampled the live thermal HAL approximately once per second, started speed trials at or below 38.3 °C skin and 39.0 °C battery, and paused the benchmark at 39.7 °C skin, 40.0 °C battery, any nonzero thermal status or a competing llama-server. It resumed only after three cool readings. During the longer accuracy suites the skin estimate briefly kept rising after work paused, so later accuracy runs used an earlier preventive pause at 38.7 °C. Natural response times include cooling waits. Of the 212 newly captured Bixby responses, 103 spanned a pause. The peak skin sensor reading during those request windows, including cooldown, was 40.7 °C.

After the final run the phone returned three consecutive cool readings with thermal overrides disabled. At 2026-12-03 00:08:44 UTC its skin sensor read 37.8 °C, the battery sensor read 34.9 °C, and Android thermal status was 0.

## Accuracy and backend verification

All profiles consumed the frozen training-format prompts, used greedy generation, a fresh conversation or disabled prompt reuse, and a 4,000-token output limit. The raw v5.4 score grades the generated UI against its source on a 0–100 scale and includes malformed output. Strict validity counts responses that passed schema validation. The repaired columns apply the same offline Android repair bridge to each saved answer. CPU and GPU results are fresh 50-case suites. Each NPU suite combines fresh results (6/50 for GGUF and 6/50 for LiteRT-LM) with archived answers from the same artifact. Every repeated NPU answer matched its archive byte for byte. The per-case evidence records the source of each answer.

GGUF used four host threads, zero layers offloaded in the CPU run, and 19/19 layers assigned to Adreno OpenCL or Hexagon HTP0 in the GPU and NPU runs. LiteRT-LM used Android 0.18.1 with XNNPACK on the default CPU thread configuration, OpenCL on GPU, or the Qualcomm HTP delegate on NPU. Qualcomm dispatch covered both prefill and decode. The portable W8 model requested FP32 GPU activations. The NPU used the separate QAIRT 2.50 ahead-of-time artifact with an 8,192-token cache. Every other configuration used a 5,120-token session. The tested formats differ in weight layouts, kernels and context allocation.

| Artifact | SHA-256 |
|---|---|
| Trained checkpoint | `96cd453c03ef304d90f1ca488e045898aa11ca6e5babef96e90b17f4357c5f46` |
| Q8_0 GGUF | `ddd679f11c798e10d394e04c83ec761c74d7edd8b15ca25e8792529ebe35b6bf` |
| Portable W8 LiteRT-LM | `74f44024287f1073d53de486f0befd7eb9abf5b93ad2df1e86d0416af64b1bd4` |
| SM8850 AOT LiteRT-LM | `d45e4dadbe63622ba05cd20dcf415d9c610a6cb2cfcfba8ae4eca20cbda80446` |
| Frozen Bixby50 prompts and token IDs | `039e66b779370617ebe7304dbb0bfa24ec893f5350e768c5df09404051f77f2c` |

The [Bixby50 scores](bixby_scores.csv) identify each answer by hash and distinguish fresh and archived results. The [fixed-length timing trials](fixed_speed.csv) record native speeds, latency and temperatures. The [fresh per-prompt timings](per_case.csv) flag thermal pauses. See also the [checkpoint conversion](../20261203_flip8_270m_litertlm/README.md) and [earlier NPU suite](../20261203_flip8_270m_hexagon/README.md).
