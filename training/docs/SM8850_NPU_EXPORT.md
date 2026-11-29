# Export trained Gemma checkpoints for the Fold8 and Flip8 NPU

This is a separate deployment command for Qualcomm SM8850. It starts from the selected **270M full-QAT checkpoint** or the **merged E2B retained-scale QAT LoRA checkpoint**. Each export produces one target-only `model.litertlm` for both SM8850 phones. The native Bixby50 run uses greedy decoding and explicitly disables MTP.

The compiler starts from the trained dense weights, calibrates the main graph using 32 distinct training prompts and up to 32 decode steps per prompt, and compiles the prefill and decode graphs for SM8850. The Qualcomm recipe uses static INT8 weights and INT16 activations. Token lookup tables use weight-only INT8, including the E2B per-layer embeddings. The existing E2B mixed-precision GPU package and the 270M W8 GPU package have their own export commands. Accuracy, peak memory, and latency for these NPU exports require measurement on the phones. [Google’s NPU conversion guide](https://developers.google.com/edge/litert/conversion/pytorch/genai) · [LiteRT-LM on Android NPU](https://developers.google.com/edge/litert/next/litert_lm_npu).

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
  --output-dir outputs/npu-qairt250/270m

"$NPU_PY" training/scripts/gemma_sm8850_npu.py export --profile e2b \
  --checkpoint "$RUN_E2B/merged_best_hf" \
  --output-dir outputs/npu-qairt250/e2b
```

If the 270M checkpoint is already located, pass that directory directly to `--checkpoint`. For a relocated training YAML, pass `--training-config path/to/training_config.yaml` to either command. Its bytes must match the training receipt and its prepared-data path must resolve.

Each scored response can generate **up to 4,000 new tokens** and can end earlier at a stop token. The default compiled cache holds 8,192 prompt and output tokens combined. Every frozen prompt must fit its training prompt limit and leave 4,000 slots in the cache. The exporter checks the actual token IDs for all 50 prompts. A larger `--cache-length` must be a multiple of 128 within the trained model context.

The GenUI reference app also requests 4,000 new tokens for Stage 3 when NPU is selected. Its model-specific context and output limits still apply.

The exporter computes the rotary position encodings from the original floating-point helper at every cache position. It verifies both serialized INT16 lookup signatures against that reference. On the BXP-001 weather prompt, it compares the selected checkpoint's first two greedy tokens with the split LiteRT graph before and after static quantization. The second step uses the checkpoint's first token as history for every comparison. The full vocabulary is compared and the top five scores per step are saved in `checkpoint_parity.json`. A disagreement stops publication and writes a diagnostic JSON beside the requested output directory. The Bixby prompt is used only for verification. Calibration uses training sources.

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
      --export-dir "outputs/npu-qairt250/$profile" --runtime-dir tools/sm8850-runtime-qairt250 \
      --serial "$serial" --output-dir "outputs/npu-results-qairt250/$serial/$profile" || exit 1
  done
done
```

The device first runs a separate one-token weather check and compares the returned text with the checkpoint's detokenized first token. A mismatch stops the run and saves the observed text and native log. The scored Bixby50 run then starts fresh sessions with the 4,000-token budget. Read `aggregate_metrics.json` for the v5.4 score and latency, `scored_predictions.jsonl` for per-source scores and `predictions.jsonl` for raw completions and timings. Latency runs from native prefill through decode. The evaluator checks exact device/host prompt IDs, compiled Qualcomm dispatch in both prefill and decode, and the loaded Qualcomm dispatch and HTP runtime in the Android process. The phone caches each model by SHA-256.
