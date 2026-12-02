# GenUICraft test app Hexagon runtime

The arm64 test APK includes llama.cpp's Snapdragon build **b12079**. The packaged worker runs under the app UID, binds an authenticated loopback endpoint, loads the selected app-readable GGUF, and selects HTP0. Startup verifies the Hexagon V81 FastRPC session, HTP model memory and all 19 Gemma 270M layers. Closing the engine terminates the worker. The launcher also requests a kernel parent-death signal.

`runtime-b12079.zip` contains the server dependencies and V81 DSP library from the [upstream Snapdragon release](https://github.com/ggml-org/llama.cpp/releases/tag/b12079), plus the small Android launcher built from `launcher.c`. The release archive SHA-256 is `1873210bfd4b88034fbdb573ab777182c1770adebb0e8b64015d4c67de6d6bc6`. The APK ships the [upstream license and dependency notices](../../src/main/assets/licenses/llama-cpp-hexagon.txt).

To rebuild the package on an Android NDK host, use Python 3.11+ and NDK 28.2.13676358 from the repository root.

```sh
curl -fLO https://github.com/ggml-org/llama.cpp/releases/download/b12079/llama-b12079-bin-android-arm64-snapdragon.tar.gz
python android/app/third_party/llama-hexagon/package_runtime.py \
  llama-b12079-bin-android-arm64-snapdragon.tar.gz "$ANDROID_NDK_HOME"
```

Normal app builds unpack the native files into the APK and install them under the application's native library directory. The existing `genUiSdkOnlyNative` acceptance build continues to rely on the SDK's native dependencies. The GGUF model is imported separately.
