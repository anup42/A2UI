# Flip8 Bixby50 in the GenUICraft app with llama.cpp Hexagon

This benchmark runs the trained Gemma 3 270M step-6,400 Q8_0 GGUF on the Galaxy Z Flip8 (SM-F776U, SM8850). Each case uses the same ViewModel, provider selection and SDK conversion as **Generate UI** in the demo. The app starts its own llama.cpp b12079 worker, checks for a Hexagon V81 FastRPC session, HTP0 model memory and 19 offloaded layers (18 decoder layers plus output), then sends the prompt to that worker. Tokenization and sampling also have host-side work.

## Bixby50 results

The installed app used the repository's SDK **0.6.46**. On BXP-001 it rendered Bengaluru weather cards with 382 prompt tokens and 377 generated tokens in one attempt. During the screen-recorded demo its native decode rate was **66.86 tokens/s** and the SDK reported **6.63 s** for the conversion. The same installed build and case previously measured **126.51 tokens/s** and **3.83 s** after a 15 s cooldown, with Android thermal status 2 at the start and end. The demo and the cooled run were separate observations. These runs do not isolate individual causes of the speed difference.

| Run | Raw v5.4 / 100 (strict) | Generated-only repair v5.4 (strict) | App-published v5.4 (strict) | Mean latency | Decode tok/s |
|---|---:|---:|---:|---:|---:|
| Flip8 standalone llama.cpp, prior run | 69.11 (38/50) | 93.04 (50/50) | — | 5.26 s | 106.75 |

The SDK 0.6.46 suite saved ten cases before it was stopped for the interactive demo. The earlier SDK 0.6.47 continuous run saved 31 before Samsung's device-health service stopped the app. Neither partial run is used for a Bixby50 app average. The device logged a Hexagon V81 FastRPC session, HTP0 model memory and 19/19 offloaded layers, with the native worker running as a child of GenUICraft under the same app UID. APK SHA-256 for SDK 0.6.46 was `0576e9d9da197342a7ea96fbfd6266dc597942fc0357655ef3326a194ee01b08`.

**Timing.** The app's SDK conversion timer includes generation and document conversion. The first conversion starts a fresh worker. The other 49 reuse that worker, with prompt caching disabled. The scorer reports the first conversion, mean of the remaining 49, overall mean, median and P90 separately. Screen drawing and model import are outside this timer. Decode tok/s divides timed decode tokens across the suite by summed native decode seconds. The standalone latency measures a USB-forwarded request with the model already loaded. [Previous standalone results and per-case evidence](../20261203_flip8_270m_hexagon/README.md)

**Thermals.** The instrumented benchmark keeps the test activity awake and checks Android thermal status before every conversion. At status 3 (severe) or higher, it waits up to ten minutes for status 2 (moderate) or lower. The report records each wait separately, including total cooldown across the suite, and omits those waits from conversion latency. An earlier development run on SDK 0.6.47 stopped after 31 cases when the device-health service force-stopped the app at thermal status 4. It provides no complete Bixby50 score.

**Scoring.** For each frozen source, the host computes the repository's training v5.4 reward and strict schema validity three times. The inputs are the raw model text, the SDK's repair of that text with no source supplied, and the Express document actually published by the app. The scorer retains empty outputs and checks the checkpoint, ordered corpus, prompt-token hashes, offloaded layers and EOS/output-limit evidence for all 50 cases. A strict pass indicates valid output structure. [Scorer](../../tools/score_hexagon_bixby50.py)

## Reproduce on Flip8

1. Build the SDK and both debug APKs from the repository root on an Android build host. Use the repository revision and SDK version for the desired row. The app's standard native packaging includes the Hexagon worker.

   ```powershell
   .\GenUICraft\gradlew.bat -p GenUICraft :genuicraft:publishReleasePublicationToLocalBuildRepository
   .\android\gradlew.bat -p android :app:assembleDebug :app:assembleDebugAndroidTest
   adb devices -l
   $serial = 'R3GL203AKSF'
   adb -s $serial shell getprop ro.product.model
   adb -s $serial install -r -t android/app/build/outputs/apk/debug/app-debug.apk
   adb -s $serial install -r -t android/app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk
   ```

2. In the GenUICraft SDK demo, choose **Gemma 270M**, open **Model setup**, select **Hexagon NPU · GGUF**, and use **Import GGUF** to pick the file on the phone. The importer verifies 291,546,112 bytes and SHA-256 `ddd679f11c798e10d394e04c83ec761c74d7edd8b15ca25e8792529ebe35b6bf`. The LiteRT-LM CPU and GPU options use their own model path.

3. Run all 50 cases. The checkpoint's training prompt starts with a compact instruction, a worked “Travel Checklist” example, and a new user turn containing `Create A2UI Express v1 GenUI IR for this response:`, two newlines and the unmodified Bixby source. It appends the Gemma model-turn marker. The benchmark checks that the actual token IDs match the training-tokenizer IDs for every case and sends those IDs directly to generation. Prompt lengths span 239–967 tokens. Decoding is greedy with MTP off, a 5,120-token context and a 4,000-token output limit. [Exact prompt prefix](../../../android/app/src/main/assets/gemma270m_step6400_compact_prefix.txt) · [Frozen references](../../../android/app/src/androidTest/assets/gemma270m_step6400_bixby50_prompt_ids.tsv)

   ```powershell
   $run = 'flip8_270m_hexagon_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
   $model = '/sdcard/Android/data/com.samsung.genuicraft/files/sdk_models/gemma270m-step6400-ddd679f11c79.gguf'
   adb -s $serial shell am instrument -w -r `
       -e class com.samsung.genuicraft.HexagonGgufBixby50Test `
       -e runId $run -e modelPath $model `
       com.samsung.genuicraft.test/androidx.test.runner.AndroidJUnitRunner
   ```

4. After instrumentation reports success, pull the byte-exact JSONL and score it from the repository root in the existing training/evaluation Python environment. Each run ID names a fresh directory. The command writes `summary.json` and `cases.csv` alongside the saved outputs.

   ```powershell
   $out = New-Item -ItemType Directory -Path "tmp/$run"
   python -c "import pathlib,subprocess,sys; pathlib.Path(sys.argv[3]).write_bytes(subprocess.check_output(['adb','-s',sys.argv[1],'exec-out','run-as','com.samsung.genuicraft','cat','files/hexagon_bixby50/'+sys.argv[2]+'/results.jsonl']))" $serial $run "$out/results.jsonl"
   python GenUICraft/tools/score_hexagon_bixby50.py "$out/results.jsonl" "$out"
   ```
