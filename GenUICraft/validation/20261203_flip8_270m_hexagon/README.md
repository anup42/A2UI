# Gemma 3 270M step 6,400 on Flip8 Hexagon

3 December 2026. The step-6,400 full-QAT checkpoint was converted on Windows to a 291,546,112-byte Q8_0 GGUF and evaluated on a Galaxy Z Flip8 (SM-F776U, SM8850) using llama.cpp. All 50 frozen Bixby50 prompts matched their training-tokenizer IDs on the phone. Both mobile runs used greedy decoding, MTP off and a 4,000-token output allowance. GGUF used a 5,120-token context, with frozen prompt lengths of 239–967 tokens.

| Same checkpoint on Bixby50 | Raw v5.4 / 100 | Strict raw | After Android repair | Strict repaired | Decode tok/s | Mean response time |
|---|---:|---:|---:|---:|---:|---:|
| Dense QAT, training-host evaluation | 73.84 | 39/50 | — | — | — | — |
| Flip8 LiteRT-LM 0.18.1, QAIRT 2.50, 8,192-cache | 25.01 | 14/50 | 77.33 | 47/50 | 32.11 | 34.20 s |
| Flip8 llama.cpp, Hexagon Q8_0 | 69.11 | 38/50 | 93.04 | 50/50 | 106.75 | 5.26 s |

Raw v5.4 scores the model's untouched answer against the benchmark. The repaired columns apply the same Android repair implementation offline to each saved mobile response. GGUF latency measures one local USB-forwarded request through completion, excluding model load and offline repair. The earlier LiteRT-LM run timed native prefill through decode. Differences in generated output length affect response latency. See [scores and timing for all 50 prompts](bixby50.csv).

The GGUF generated 27,276 tokens across 50 requests, with 0 responses reaching the output limit and zero prompt-cache hits. Median latency was 4.70 s and P90 was 8.06 s. The runtime assigned all 18 decoder layers and the output layer to HTP0, opened the Hexagon V81 FastRPC session, and used Hexagon weight, KV and compute buffers. CPU-side execution includes host work such as tokenization and sampling. Thermal status went from 0 to 4 over the full run and subsequent speed probes.

Three follow-up probes each processed 512 prompt tokens and forced 256 output tokens. Decode rates were 99.10, 99.08, 97.14 tokens/s (median 99.08). These probes used a Bixby prompt prefix immediately after the full suite. The earlier trained LiteRT-LM 0.19.1 greedy 512/256 timing was 33.67 tokens/s on a synthetic input starting at thermal status 0. Changing artifact, runtime, quantization and context together prevents attributing the improvement to cache length alone.

## Artifact verification

The conversion reapplied the training repository's per-row W8 quantization to 126 projections and the tied embedding/output matrix, then encoded them as GGUF Q8_0 blocks. Independent readback checked all 127 matrices, all 109 FP32 normalization vectors with Gemma's scale offset, the training vocabulary of 262,145 tokens, and the saved chat template. The full-suite runner sent the original token IDs directly.

| File | SHA-256 |
|---|---|
| Step-6,400 model.safetensors | `96cd453c03ef304d90f1ca488e045898aa11ca6e5babef96e90b17f4357c5f46` |
| Trained Q8_0 GGUF | `ddd679f11c798e10d394e04c83ec761c74d7edd8b15ca25e8792529ebe35b6bf` |
| Earlier trained LiteRT-LM | `d45e4dadbe63622ba05cd20dcf415d9c610a6cb2cfcfba8ae4eca20cbda80446` |

The GGUF runs in the llama.cpp Hexagon backend. GenUICraft's LiteRT-LM loader requires a separate LiteRT-LM package. A separate three-case check of the existing package on LiteRT-LM 0.20.0 and QAIRT 2.52 measured 2.76 decode tokens/s and 0/3 strict passes. The full LiteRT-LM comparison above uses the 0.18.1 package evaluation.
