# Export trained Gemma checkpoints for the Fold8 and Flip8 NPU

This is a separate deployment command for Qualcomm SM8850. It starts from the selected **270M full-QAT checkpoint** or the **merged E2B retained-scale QAT LoRA checkpoint**. Each export produces one target-only `model.litertlm` for both SM8850 phones. The native Bixby50 run uses greedy decoding and explicitly disables MTP.

The exporter reconstructs each trained inference path in memory. For 270M it applies training's per-row W8 quantizer to 126 projections and the tied token embedding/output matrix. The Qualcomm quantizer protects the floating-point normalizer and residual operations covered by its precision-preserving recipe. For E2B the exporter reads the 205 trained W2/W4 code buffers from the verified retained-scale GPU package, restores their per-channel scales, and applies the published A8 input and output scales to those 205 projections and 70 frozen projections. Projection fusion is disabled where it would skip the A8 operations.

The SM8850 compiler receives a static W8/A16 target with W8 token lookups. Calibration uses 32 distinct training examples and teacher-forces up to 128 tokens at both the opening and tail of each supervised answer. Longer answers supply their real preceding tokens for the tail window. Golden and Bixby inputs are reserved for verification. [Google’s NPU conversion guide](https://developers.google.com/edge/litert/conversion/pytorch/genai) · [LiteRT-LM on Android NPU](https://developers.google.com/edge/litert/next/litert_lm_npu).

## 1. Set up the export environment

Run from the repository root on Linux x86-64 with Python 3.12. Keep the original trained checkpoint, bound training YAML and prepared data accessible. Allow disk and RAM for the dense checkpoint, floating-point intermediate graphs, calibration, and compiler outputs. Use a fresh output directory for each export or test.

```bash
git pull --ff-only origin new_ir_changes_20260331
python3.12 -m venv .venvs/sm8850-qairt250
NPU_PY=.venvs/sm8850-qairt250/bin/python
"$NPU_PY" -m pip install --upgrade pip
"$NPU_PY" -m pip install torch==2.11.0 torchao==0.17.0 --index-url https://download.pytorch.org/whl/cpu
"$NPU_PY" -m pip install -r training/requirements-sm8850-npu.txt
"$NPU_PY" -m pip check
```

## 2. Export the two checkpoints

Replace the two run directory values with your actual runs. For the 270M GPT30K launcher, the deployment manifest records the underlying training directory. For E2B, `merged_best_hf` is produced by the official LoRA merge stage.

```bash
RUN270=runs/gemma270m-deployment
RUN_E2B=runs/e2b-official-mobile
TRAIN270=$("$NPU_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["plan"]["training"]["options"]["output_dir"])' "$RUN270/deployment_manifest.json")

"$NPU_PY" training/scripts/gemma_sm8850_npu.py export --profile 270m \
  --checkpoint "$TRAIN270/fit/training/best_golden_checkpoint" \
  --cache-length auto \
  --output-dir outputs/npu-qairt250-v3/270m

"$NPU_PY" training/scripts/gemma_sm8850_npu.py export --profile e2b \
  --checkpoint "$RUN_E2B/merged_best_hf" \
  --retained-export-report "$RUN_E2B/retained_scale_export/gemma4_retained_scale_code_only_report.json" \
  --output-dir outputs/npu-qairt250-v3/e2b
```

If the 270M checkpoint is already located, pass that directory directly to `--checkpoint`. For a relocated training YAML, pass `--training-config path/to/training_config.yaml` to either command. Its bytes must match the training receipt and its prepared-data path must resolve.

For E2B keep the original GPU LiteRT-LM beside its export report. The exporter verifies its SHA-256, the merge receipt, the W2/W4 buffer hashes and the scale sidecar. If the mobile seed has moved, add `--mobile-qparams path/to/mobile_qparams.json` and keep the matching scale safetensors beside it.

Each scored response can generate **up to 4,000 new tokens** and can end earlier at a stop token. For the 270M Bixby50 build above, `--cache-length auto` compiles the smallest multiple of 128 that fits both the longest of the 50 tokenized prompts plus 4,000 and the longest full calibration example, including its supervised answer. For step 6,400, all 50 original prompts and token IDs were reproduced from the compact template. The longest has 967 tokens. The 32 receipt-selected GPT30K calibration rows reach 2,501 tokens including their supervised answers. This selects 4,992 slots, 39.1% fewer than the 8,192-slot build. Other checkpoints can require a different size. The bound training context must accommodate the final size. Read `compiled_cache_length` in `export.json` for the resulting static capacity and use that value for the Android engine. An application with longer inputs can request an explicit larger multiple of 128 at export. Omitting the option selects 8,192.

The GenUI reference app also requests 4,000 new tokens for Stage 3 when NPU is selected. Its model-specific context and output limits still apply.

The exporter checks rotary position encodings at every cache position, compares the first two weather logits on identical token histories, and generates complete greedy responses for BXP-001, BXP-017 and BXP-033. It runs these checks on the QAT-aware checkpoint, the split graph and the static W8/A16 graph. Each stage must open an Express block, finish within the generation budget, preserve every strict-valid reference response and stay within five mean raw v5.4 points of the QAT reference. At least one reference response must pass strict validation. For these two deployments, recorded GPU controls also require preservation of strict validity and at most five raw points of loss per recorded case. The 270M controls come from the earlier Fold8 FP32-GPU release on identical prompts. The E2B weather control comes from the identical merge on Flip8. [GPU controls](../configs/export/sm8850_gpu_quality_controls.json) · [270M GPU run](../../GenUICraft/validation/20261125_compact_qat_fold8/PROVENANCE.md).

`checkpoint_parity.json` stores the full smoke responses, greedy token IDs, raw scores and first divergent token indices. A successful export publishes a v3 receipt. If a stage fails, the command writes `<output-name>-failed-*.json` beside the requested directory. A checkpoint failure identifies a source-forward problem. A float-split failure points to graph conversion or a lookup table. A W8/A16 failure isolates static quantization. Keep the failure JSON for diagnosis.

Keep each export directory together. It contains the compiled package, `export.json` with the package and parity hashes and compiler identity, the 50 rendered requests and their token IDs, and the bound scoring split. Re-export older QAIRT 2.47 packages on Linux. An upstream SM8850 reproducer found a compiled attention-mask operation returned incorrect values with QAIRT 2.47 and passed after compilation with 2.50. [Upstream compiler investigation](https://github.com/google-ai-edge/litert-torch/issues/1184).

## 3. Build the Android runner once

Use Linux x86-64 with Git LFS, Bazelisk, the Android SDK, Android platform tools (`adb`), and NDK r28b or later. Set `ANDROID_HOME` to your SDK installation. The build uses LiteRT-LM v0.18.1, the matching Qualcomm dispatch library and QAIRT 2.50.0.260828, including the Android arm64 libraries and Hexagon V81 skeleton. If the phones connect to a separate host, copy the complete runtime and export directories there.

```bash
export ANDROID_NDK_HOME="$ANDROID_HOME/ndk/28.2.13676358"
export PATH="$ANDROID_HOME/platform-tools:$PATH"
export QAIRT_ROOT=$("$NPU_PY" -c 'from ai_edge_litert_sdk_qualcomm import get_sdk_path; print(get_sdk_path())')
bash training/scripts/build_sm8850_npu_probe.sh tools/sm8850-runtime-qairt250
adb devices -l
```

## 4. Test Bixby50 on each phone

The Fold8 SM-F971B and Flip8 SM-F776U listed below both reported `ro.soc.model=SM8850`. Replace the serials when using other units. The runner checks the reported SoC and arm64 ABI before transferring the package.

```bash
for serial in R37L20059SY R3GL203AKSF; do
  for profile in 270m e2b; do
    "$NPU_PY" training/scripts/gemma_sm8850_npu.py bixby50 \
      --export-dir "outputs/npu-qairt250-v3/$profile" --runtime-dir tools/sm8850-runtime-qairt250 \
      --serial "$serial" --output-dir "outputs/npu-results-v3/$serial/$profile" || exit 1
  done
done
```

The device first runs a separate one-token weather check and compares the returned text with the checkpoint's detokenized first token. A mismatch stops the run and saves the observed text and native log. The scored Bixby50 run then starts fresh sessions with the 4,000-token budget. Read `aggregate_metrics.json` for the v5.4 score and latency, `scored_predictions.jsonl` for per-source scores and `predictions.jsonl` for raw completions and timings. Latency runs from native prefill through decode. The evaluator checks exact device/host prompt IDs, compiled Qualcomm dispatch in both prefill and decode, and the loaded Qualcomm dispatch and HTP runtime in the Android process. The phone caches each model by SHA-256.

After scoring all 50, the evaluator writes `native_quality_vs_host.json` with each smoke case's first differing text position and both raw scores. A strict-validity regression or a loss greater than five points on a smoke case against the host W8/A16 graph or its recorded GPU control fails the device check. The full Bixby50 results remain available.

For the step-6,400 270M checkpoint and its frozen prompts, the device evaluator also writes `native_bixby50_vs_gpu.json`. It requires at least 37 strict-valid raw outputs and a mean raw v5.4 score within five points below the 67.8061 Flip8 W8 GPU baseline. Both requirements apply across all 50 cases. [Same-checkpoint GPU evidence](../../GenUICraft/validation/20261203_flip8_270m_cool_comparison/README.md)
