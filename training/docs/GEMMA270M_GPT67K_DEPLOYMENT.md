# Gemma 3 270M GPT67K compact-prompt QAT deployment

The [dataset parts](../data/train/gemma270m_gpt67k/) reconstruct the verified GPT67K ZIP. The archive contains **66,732 training pairs** and **400 separate validation pairs** with accepted GPT-generated A2UI Express labels. Both splits were screened for duplicate sources and overlap with Golden32, Golden35, Bixby50, and historical Golden sources. The archive includes its manifest and per-row lineage.

The compact recipe uses full-parameter W8 QAT for one epoch at a learning rate of `5e-6`, microbatch 1, and a 5,120-token sequence limit. The archived Gemma tokenizer fits 66,721 training rows and all 400 validation rows. The launcher checks the actual model tokenizer and reports the rows filtered during preparation. The 11 longer training rows remain in the archive.

## Pull and restore on the GPU host

Run from the A2UI repository root in Bash. The restore checks the eight parts, the assembled ZIP, and the extracted files.

```bash
set -euo pipefail
git switch new_ir_changes_20260331
git pull --ff-only origin new_ir_changes_20260331

GPT67K_PARTS=training/data/train/gemma270m_gpt67k
GPT67K_NAME=a2ui_gpt67k_compact_qat_20261202
GPT67K_ROOT=datasets/gpt67k
GPT67K_ARCHIVE="$GPT67K_ROOT/$GPT67K_NAME.zip"
GPT67K_DATA="$GPT67K_ROOT/$GPT67K_NAME"
mkdir -p "$GPT67K_ROOT"
(cd "$GPT67K_PARTS" && sha256sum --check SHA256SUMS)
(
  GPT67K_TMP=$(mktemp "${GPT67K_ARCHIVE}.XXXXXXXX")
  trap 'rm -f -- "$GPT67K_TMP"' EXIT
  cat "$GPT67K_PARTS/$GPT67K_NAME.zip.part-"{00..07} > "$GPT67K_TMP"
  read -r GPT67K_SHA _ < "$GPT67K_PARTS/$GPT67K_NAME.zip.sha256"
  printf '%s  %s\n' "$GPT67K_SHA" "$GPT67K_TMP" | sha256sum --check -
  mv -- "$GPT67K_TMP" "$GPT67K_ARCHIVE"
)
unzip -n "$GPT67K_ARCHIVE" -d "$GPT67K_ROOT"
(cd "$GPT67K_DATA" && sha256sum --check SHA256SUMS)
```

## Train, export W8, and run the three tests

Activate the CUDA training environment and set the local dense 270M checkpoint and isolated Python interpreters. Native GPU tests require the pinned LiteRT-LM runtime and NVIDIA Vulkan on the training host. Use the interpreter path inside each virtual environment. [Environment setup](DEPLOYMENT_EXPORT_ENVIRONMENT.md)

```bash
GPT67K_MODEL=models/gemma-3-270m-it
GPT67K_RUN=runs/gemma270m-gpt67k-compact-qat-w8
EXPORT_PY="$PWD/.venv-export/bin/python"
RUNTIME_PY="$PWD/.venv-litert/bin/python"

python -u training/scripts/run_gemma270m_gpt67k_deployment.py \
  --model-dir "$GPT67K_MODEL" --input-dir "$GPT67K_DATA" --output-dir "$GPT67K_RUN" \
  --exporter-python "$EXPORT_PY" --runtime-python "$RUNTIME_PY" --execute
```

Golden32 runs every 100 optimizer steps and selects the checkpoint. The launcher evaluates the Hugging Face checkpoints, exports the selected model to W8 LiteRT-LM, and tests the exported model on Golden32, Golden35, and Bixby50. Read `deployment_scorecard.json` and `deployment/variants/w8/model.litertlm` under the run directory. The training output referenced by `deployment_manifest.json` contains `prepared/shared_prompt.json` for inference parity.

Omit `--execute` to validate the data checksums and print the plan. For post-training recovery, use the same command and output directory with `--resume-run` added.
