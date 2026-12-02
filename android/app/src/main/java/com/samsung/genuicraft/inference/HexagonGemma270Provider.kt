package com.samsung.genuicraft

import android.content.Context
import android.net.Uri
import com.samsung.genuicraft.inference.HexagonCompletion
import com.samsung.genuicraft.inference.HexagonGgufEngine
import com.samsung.genuicraft.sdk.GenUiGenerationMetrics
import com.samsung.genuicraft.sdk.GenUiModelOutput
import com.samsung.genuicraft.sdk.GenUiPrompt
import com.samsung.genuicraft.sdk.GenUiProvider
import java.io.File
import java.io.InputStream
import java.io.OutputStream
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext

internal const val HEXAGON_ACCELERATOR = "HEXAGON"
internal const val GEMMA270_GGUF_SHA256 = "ddd679f11c798e10d394e04c83ec761c74d7edd8b15ca25e8792529ebe35b6bf"
private const val GGUF_BYTES = 291_546_112L
internal const val GEMMA270_GGUF_PREFIX_ASSET = "gemma270m_step6400_compact_prefix.txt"

internal fun hexagonModelFile(context: Context) =
    File(context.getExternalFilesDir(null) ?: context.filesDir, "sdk_models/gemma270m-step6400-ddd679f11c79.gguf")

internal fun hexagonModelReadiness(file: File): LocalModelReadiness {
    val present = file.isFile && file.canRead() && file.length() == GGUF_BYTES
    return LocalModelReadiness(present, if (present) "Step 6,400 GGUF found" else "Import the trained step-6,400 Q8_0 GGUF.")
}

/** Verify on import and again before creating an engine from an externally staged app file. */
private suspend fun verifyGguf(input: InputStream, copyTo: OutputStream? = null) {
    val hash = MessageDigest.getInstance("SHA-256")
    val buffer = ByteArray(128 * 1024)
    var bytes = 0L
    while (true) {
        currentCoroutineContext().ensureActive()
        val n = input.read(buffer)
        if (n < 0) break
        bytes += n
        require(bytes <= GGUF_BYTES) { "Selected file exceeds the step-6,400 GGUF size." }
        hash.update(buffer, 0, n)
        copyTo?.write(buffer, 0, n)
    }
    require(bytes == GGUF_BYTES && hexDigest(hash.digest()) == GEMMA270_GGUF_SHA256) {
        "The selected file does not match the trained step-6,400 Q8_0 GGUF."
    }
}

internal suspend fun importHexagonModel(context: Context, uri: Uri) = withContext(Dispatchers.IO) {
    val file = hexagonModelFile(context)
    val dir = requireNotNull(file.parentFile)
    check(dir.isDirectory || dir.mkdirs() || dir.isDirectory) { "Cannot create the model directory." }
    val temp = File.createTempFile("gemma270-", ".partial", dir)
    try {
        requireNotNull(context.contentResolver.openInputStream(uri)) { "Cannot open the selected file." }.use { input ->
            temp.outputStream().use { dest -> verifyGguf(input, dest) }
        }
        Files.move(temp.toPath(), file.toPath(), StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
    } finally {
        temp.delete()
    }
}

private fun hexDigest(bytes: ByteArray) = bytes.joinToString("") { "%02x".format(it) }

internal class HexagonGemma270Provider(
    context: Context,
    private val model: File,
    private val enableMetrics: Boolean = true,
) : GenUiProvider {
    override val id = "gemma3_270m_step6400_hexagon"
    private val app = context.applicationContext
    private val engine = HexagonGgufEngine(app, model)
    private val prefix by lazy {
        app.assets.open(GEMMA270_GGUF_PREFIX_ASSET).bufferedReader(Charsets.UTF_8).use { it.readText() }
            .replace("\r\n", "\n")
    }
    private var verified = false
    var lastCompletion: HexagonCompletion? = null
        private set

    fun renderPrompt(prompt: GenUiPrompt): String {
        require(prompt.user.startsWith("Create A2UI Express v1 GenUI IR for this response:\n\n")) {
            "Select the trained Gemma 3 270M GenUICraft conversion profile."
        }
        return prefix + prompt.user.trim() + "<end_of_turn>\n<start_of_turn>model\n"
    }

    override suspend fun generate(prompt: GenUiPrompt): GenUiModelOutput = withContext(Dispatchers.IO) {
        lastCompletion = null
        if (!verified) {
            model.inputStream().use { verifyGguf(it) }
            verified = true
        }
        val rendered = renderPrompt(prompt)
        val result = engine.generate(rendered, maxOutputTokens = 4000)
        lastCompletion = result
        GenUiModelOutput(
            text = result.text,
            runtime = "llama.cpp · Hexagon NPU · Q8_0",
            outputTokens = result.outputTokens,
            metrics = if (enableMetrics) GenUiGenerationMetrics(
                inputTokens = result.inputTokens, outputTokens = result.outputTokens,
                decodeTokensPerSecond = result.decodeTokensPerSecond,
                prefillTokensPerSecond = result.promptMillis.takeIf { it.isFinite() && it > 0.0 }
                    ?.let { result.inputTokens * 1000.0 / it },
            ) else null,
            renderedPromptSha256 = hexDigest(MessageDigest.getInstance("SHA-256").digest(rendered.toByteArray(Charsets.UTF_8))),
        )
    }

    override fun close() = engine.close()
}
