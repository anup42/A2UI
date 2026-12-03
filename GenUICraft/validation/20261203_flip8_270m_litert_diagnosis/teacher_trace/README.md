# Where GGUF and LiteRT-LM first disagree

On the GPU, **LiteRT-LM reproduced the checkpoint reference's greedy choice at all 23 observed first token disagreements**. The remaining 27 answers were byte-identical. The median gap between the reference's best and second-best logits was 0.098 on the 23 disagreements. GGUF's higher average Bixby50 reward on these prompts can coexist with less faithful reproduction of the checkpoint at these decisions.

| Backend | Identical texts | Evaluable first disagreements | GGUF chose reference top-1 | LiteRT-LM chose reference top-1 | Median LiteRT-LM deficit in reference logits | LiteRT-LM deficit >1 |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 12 | 38 | 24 | 11 | 0.204 | 6 |
| GPU | 27 | 23 | 0 | 23 | 0.000 | 0 |
| NPU | 1 | 46 | 38 | 3 | 1.129 | 27 |

The NPU produced substantially different decisions. The first observable disagreements occurred after 10–102 shared generated tokens, with a median of 14. On BXP-039, after 102 shared generated tokens, GGUF chose “ businesses”, the reference's top token. The compiled LiteRT-LM NPU chose “ and”, 19.62 reference logits lower. On BXP-008 its choice of “ in” was 18.44 below “ restaurants”. These measurements locate divergence in generation before UI parsing or repair. They do not identify a particular Qualcomm kernel.

Strict schema failures account for most of the raw reward gap. On GPU, four prompts were valid only with GGUF, one only with LiteRT-LM, 36 were valid with both, and nine failed with both. The 36 mutually valid prompts contributed just 0.055 points to the 4.64-point difference in the 50-case mean. On NPU, 26 outputs were valid only with GGUF, two only with LiteRT-LM, 12 with both, and ten with neither. An invalid raw answer receives zero on this benchmark.

## Reference and measurement

1. Load the original step-6,400 FP32 checkpoint (`96cd453c…`). Apply its training `fake_quantize_weight` to the 127 matrices in 1,024-row chunks using the saved W8 QAT config. Keep the 109 normalization vectors and tied embedding/output relationship. Hash the resulting float32 tensor bytes with the original safetensors header and layout. The verified digest is `693b4e4d279e6e15b35402cf11daa03b16c1be756d37a792593d81a7a190d1d1`. An already materialized checkpoint with that digest is also accepted.
2. Use the frozen Bixby50 **training tokenizer prompt IDs**, the checkpoint tokenizer and the saved raw Android outputs. Validate all 300 raw response hashes against the [six-way benchmark](../../20261203_flip8_270m_cool_comparison/bixby_scores.csv).
3. Canonically re-encode each pair of output strings with special-token insertion disabled. Append their common token prefix to the original prompt. Run the Hugging Face reference once on that shared history and record the logits for the two competing next tokens. The deficit is the reference maximum logit minus its logit for the runtime's choice. The CSV gives zero-based generated-token offsets and numerical token IDs.

These are **reference** logits. We compare the first observable fork in re-tokenized text. Portable LiteRT-LM and the GGUF CPU/GPU captures did not save the original sampling IDs. Alternative segmentations can give the same text. For Hexagon GGUF we additionally checked the recorded sampling IDs through the differing token and excluded three cases with noncanonical segmentation. A match at one prefix does not establish full-sequence logit parity. The CPU FP32 reference uses materialized W8 weights, SDPA and no KV cache. It represents the explicit W8/FP32 deployment target. The original training used BF16 mixed precision on the GPU.

## Reproduce

The local replay used Python 3.12, PyTorch 2.13.0+cpu with three host threads, Transformers 5.16.1 and the repository training quantizer. The inputs are the source checkpoint, the frozen request JSONL, the per-backend raw captures, and the two NPU archives from the six-way benchmark. Execute from the repository root and choose a new output filename.

```bash
python GenUICraft/validation/20261203_flip8_270m_litert_diagnosis/teacher_trace/replay.py \
  --checkpoint "$STEP_6400_HF" \
  --requests "$FROZEN_BIXBY50_REQUESTS" \
  --results "$SIX_WAY_RAW_RESULTS" \
  --gguf-npu-archive "$HEXAGON_GGUF_RAW_RESULTS" \
  --litert-npu-archive "$SM8850_LITERT_RAW_RESULTS" \
  --output teacher_forks_replay.csv
```

The [150 per-case records](first_forks.csv) include all matches and exclusions.
