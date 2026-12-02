package com.samsung.genuicraft.inference

import android.content.Context
import android.os.Build
import android.os.SystemClock
import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.net.HttpURLConnection
import java.net.InetAddress
import java.net.Proxy
import java.net.ServerSocket
import java.net.URL
import java.util.UUID
import kotlin.concurrent.thread
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException

internal data class HexagonCompletion(
    val text: String,
    val inputTokens: Int,
    val outputTokens: Int,
    val decodeTokensPerSecond: Double,
    val elapsedMillis: Long,
    val promptTokenIds: List<Int>,
    val offloadedLayers: Int,
    val decodeMillis: Double,
    val eosTokenId: Int?,
    val promptMillis: Double,
)

/** App-owned SM8850 runtime for the trained Gemma 3 270M Q8_0 GGUF. */
internal class HexagonGgufEngine(context: Context, private val model: File) : AutoCloseable {
    private val app = context.applicationContext
    private val inference = Mutex()
    private val lifecycle = Any()
    @Volatile private var worker: Worker? = null
    private var closed = false

    private class Worker(val process: Process, val port: Int, val key: String) {
        @Volatile var layers = 0
        @Volatile var htpSession = false
        @Volatile var htpBuffer = false
        @Volatile var listening = false
        @Volatile var ready = false
        @Volatile var diagnostic = ""
    }

    suspend fun generate(renderedPrompt: String, maxOutputTokens: Int = 4000): HexagonCompletion =
        withContext(Dispatchers.IO) {
            inference.withLock {
                require(maxOutputTokens in 1..4000)
                val current = synchronized(lifecycle) {
                    check(!closed) { "Hexagon engine is closed" }
                    worker?.takeIf { it.process.isAlive } ?: start().also { worker = it }
                }
                try {
                    awaitReady(current)
                    val started = SystemClock.elapsedRealtime()
                    val tokens = exchange(current, "/tokenize", JSONObject()
                        .put("content", renderedPrompt).put("add_special", false).put("parse_special", true))
                        .getJSONArray("tokens")
                    val ids = List(tokens.length()) { tokens.getInt(it) }
                    require(ids.firstOrNull() == 2) { "The rendered Gemma prompt must include its BOS" }
                    require(ids.size + maxOutputTokens <= 5120) { "Prompt and output budget exceed the 5120-token context" }
                    val response = exchange(current, "/completion", JSONObject()
                        .put("prompt", tokens).put("n_predict", maxOutputTokens).put("temperature", 0)
                        .put("top_k", 1).put("repeat_penalty", 1.0).put("seed", 0).put("cache_prompt", false)
                        .put("return_tokens", true).put("stream", false))
                    val timings = response.getJSONObject("timings")
                    val count = response.getInt("tokens_predicted")
                    check(!response.getBoolean("truncated") && response.getInt("tokens_evaluated") == ids.size)
                    check(timings.getInt("prompt_n") == ids.size && timings.optInt("cache_n") == 0)
                    check(count in 1..maxOutputTokens && count == timings.getInt("predicted_n"))
                    val generated = response.getJSONArray("tokens")
                    check(generated.length() == count)
                    val eos = when (response.getString("stop_type")) {
                        "eos" -> generated.getInt(count - 1).also { check(it == 1 || it == 106) { "Unexpected Gemma stop ID $it" } }
                        "limit" -> { check(count == maxOutputTokens); null }
                        else -> error("Unexpected Hexagon generation stop")
                    }
                    HexagonCompletion(response.getString("content"), ids.size, count,
                        timings.getDouble("predicted_per_second"), SystemClock.elapsedRealtime() - started,
                        ids, current.layers, timings.getDouble("predicted_ms"), eos, timings.getDouble("prompt_ms"))
                } catch (error: Throwable) {
                    // Aborting the caller's HTTP request alone would leave native decode active.
                    synchronized(lifecycle) {
                        current.process.destroyForcibly()
                        if (worker === current) worker = null
                    }
                    throw error
                }
            }
        }

    private fun start(): Worker {
        check(Build.VERSION.SDK_INT >= 31 && Build.SOC_MODEL.equals("SM8850", ignoreCase = true)) {
            "This Hexagon runtime requires a Qualcomm SM8850 device"
        }
        require(model.isFile && model.canRead() && model.extension.equals("gguf", true)) { "GGUF model is unavailable" }
        val native = app.applicationInfo.nativeLibraryDir
        val executable = File(native, "libgenuicraft-llama-worker.so")
        check(executable.canExecute() && File(native, "libggml-htp-v81.so").isFile) {
            "This APK does not contain the arm64 Hexagon V81 runtime"
        }
        val port = ServerSocket(0, 1, InetAddress.getByName("127.0.0.1")).use { it.localPort }
        val key = UUID.randomUUID().toString()
        val process = ProcessBuilder(
            executable.path, android.os.Process.myPid().toString(), "--device", "HTP0", "-ngl", "99",
            "--fit", "off", "-lv", "4", "-c", "5120", "-np", "1", "-b", "256", "-ub", "128", "-t", "4",
            "--no-cache-prompt", "--no-webui", "--no-jinja", "--host", "127.0.0.1", "--port", port.toString(),
            "-m", model.absolutePath,
        ).apply {
            directory(app.cacheDir)
            environment()["LD_LIBRARY_PATH"] = "$native:/system/lib64:/vendor/lib64"
            environment()["ADSP_LIBRARY_PATH"] = native
            environment()["LLAMA_API_KEY"] = key
            redirectErrorStream(true)
        }.start()
        val current = Worker(process, port, key)
        process.outputStream.close()
        thread(name = "GenUi-Hexagon-log", isDaemon = true) {
            runCatching {
                process.inputStream.bufferedReader().useLines { lines ->
                    lines.forEach { line ->
                        when {
                            line.trimEnd().endsWith("listening on http://127.0.0.1:${current.port}") ->
                                current.listening = true
                            line.contains("HTP0 new session") && line.contains("libggml-htp-v81.so") -> {
                                current.htpSession = true
                                Log.i(TAG, "App worker opened Hexagon V81 FastRPC session")
                            }
                            line.contains("HTP0 model buffer size") -> current.htpBuffer = true
                            line.contains("offloaded 19/19 layers") -> {
                                current.layers = 19
                                Log.i(TAG, "App worker offloaded 19/19 layers")
                            }
                        }
                        if (!current.ready && STARTUP_FAILURE.containsMatchIn(line)) {
                            current.diagnostic = line.replace(key, "<redacted>").takeLast(280)
                        }
                    }
                }
            }
        }
        return current
    }

    private suspend fun awaitReady(current: Worker) {
        if (current.ready) return
        val end = SystemClock.elapsedRealtime() + 90_000
        while (current.process.isAlive && SystemClock.elapsedRealtime() < end) {
            val health = if (current.listening) {
                try { exchange(current, "/health", null, authenticate = false) } catch (_: IOException) { null }
            } else null
            if (health?.optString("status") == "ok" && current.htpSession && current.htpBuffer && current.layers == 19) {
                // This intentionally invalid body cannot generate tokens if authentication is misconfigured.
                val deniesUnauthenticated = try {
                    exchange(current, "/completion", JSONObject().put("prompt", JSONObject()), authenticate = false)
                    false
                } catch (e: WorkerHttpException) {
                    e.status == HttpURLConnection.HTTP_UNAUTHORIZED
                }
                check(deniesUnauthenticated) { "Hexagon worker did not require authentication on /completion" }
                Log.i(TAG, "App worker rejected unauthenticated /completion with HTTP 401")
                current.ready = true
                return
            }
            delay(100)
        }
        val status = if (current.process.isAlive) "timed out" else "exit ${current.process.exitValue()}"
        error("Hexagon startup $status (listening=${current.listening}, V81=${current.htpSession}, HTP buffer=${current.htpBuffer}, " +
            "layers=${current.layers}/19). ${current.diagnostic}")
    }

    private class WorkerHttpException(path: String, val status: Int) : IOException("Hexagon $path returned HTTP $status")

    private suspend fun exchange(
        current: Worker, path: String, body: JSONObject?, authenticate: Boolean = true,
    ): JSONObject =
        suspendCancellableCoroutine { result ->
            check(current.process.isAlive) { "Hexagon worker exited before $path" }
            val url = URL("http://127.0.0.1:${current.port}$path")
            val conn = url.openConnection(Proxy.NO_PROXY) as HttpURLConnection
            result.invokeOnCancellation { conn.disconnect() }
            try {
                conn.connectTimeout = 2000
                conn.readTimeout = if (body == null) 1000 else 300_000
                conn.instanceFollowRedirects = false
                if (authenticate) conn.setRequestProperty("Authorization", "Bearer ${current.key}")
                if (body != null) {
                    conn.requestMethod = "POST"
                    conn.doOutput = true
                    conn.setRequestProperty("Content-Type", "application/json")
                    conn.outputStream.use { it.write(body.toString().toByteArray(Charsets.UTF_8)) }
                }
                if (conn.responseCode != 200) throw WorkerHttpException(path, conn.responseCode)
                val json = conn.inputStream.bufferedReader(Charsets.UTF_8).use { JSONObject(it.readText()) }
                result.resume(json)
            } catch (e: Exception) {
                result.resumeWithException(e)
            } finally {
                conn.disconnect()
            }
        }

    override fun close() {
        synchronized(lifecycle) {
            closed = true
            worker?.process?.destroyForcibly()
            worker = null
        }
    }

    private companion object {
        const val TAG = "GenUiHexagon"
        val STARTUP_FAILURE = Regex("error|failed|cannot link|dlopen|not found|denied|unknown argument", RegexOption.IGNORE_CASE)
    }
}
