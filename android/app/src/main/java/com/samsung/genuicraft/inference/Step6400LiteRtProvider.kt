package com.samsung.genuicraft

import android.content.Context
import com.samsung.genuicraft.sdk.GenUiModelOutput
import com.samsung.genuicraft.sdk.GenUiModelProfiles
import com.samsung.genuicraft.sdk.GenUiPrompt
import com.samsung.genuicraft.sdk.GenUiProvider
import com.samsung.genuicraft.sdk.provider.Gemma4Provider
import java.io.File
import java.security.DigestInputStream
import java.security.MessageDigest

internal const val STEP6400_OUTPUT_TOKENS = 4000
// The SDK checks ceil(prompt UTF-8 bytes/3) + output + 256. Frozen Bixby inputs need up to
// 5771 by that estimate, even though the largest measured input is 967 tokens.
internal const val STEP6400_APP_CONTEXT = 6144
private const val STEP6400_W8_SIZE = 285_594_512L
private const val STEP6400_W8_SHA256 = "74f44024287f1073d53de486f0befd7eb9abf5b93ad2df1e86d0416af64b1bd4"
// Matches the native standalone comparison. LiteRT inserts BOS once at session start.
private const val LITERAL_MESSAGE_TEMPLATE =
    "{%- for m in messages -%}{%- if m.content is string -%}{{m.content}}{%- else -%}" +
    "{%- for p in m.content -%}{%- if p.type == 'text' -%}{{p.text}}{%- endif -%}" +
    "{%- endfor -%}{%- endif -%}{%- endfor -%}"

internal fun isStep6400PortableModel(file: File): Boolean {
    if (!file.isFile || file.length() != STEP6400_W8_SIZE) return false
    val digest = MessageDigest.getInstance("SHA-256")
    DigestInputStream(file.inputStream(), digest).use { stream ->
        val buffer = ByteArray(256 * 1024)
        while (stream.read(buffer) != -1) { /* Hash the model without retaining its weights. */ }
    }
    return digest.digest().joinToString("") { "%02x".format(it) } == STEP6400_W8_SHA256
}

internal fun renderStep6400Prompt(prefix: String, prompt: GenUiPrompt): String {
    require(prefix.startsWith("<bos><start_of_turn>user\n"))
    require(prompt.user.startsWith("Create A2UI Express v1 GenUI IR for this response:\n\n")) {
        "Select the trained Gemma 3 270M GenUICraft conversion profile."
    }
    return prefix + prompt.user.trim() + "<end_of_turn>\n<start_of_turn>model\n"
}

internal fun compactStep6400Request(prefix: String, prompt: GenUiPrompt): GenUiPrompt {
    val rendered = renderStep6400Prompt(prefix, prompt)
    return prompt.copy(
        system = "",
        initialMessages = emptyList(),
        user = rendered.removePrefix("<bos>"),
        expectedRenderedPrompt = rendered,
        chatTemplateOverride = LITERAL_MESSAGE_TEMPLATE,
        maxOutputTokens = STEP6400_OUTPUT_TOKENS,
    )
}

/** Bind the demo's portable step-6400 W8 export to its frozen training format. */
internal class Step6400LiteRtProvider private constructor(
    private val delegate: GenUiProvider,
    private val prefix: String,
) : GenUiProvider by delegate {
    constructor(context: Context, modelPath: String, metrics: Boolean, accelerator: String) : this(
        Gemma4Provider(GenUiModelProfiles.trainedGemma270M(modelPath, metrics, accelerator).copy(
            maxContextTokens = STEP6400_APP_CONTEXT,
            maxOutputTokens = STEP6400_OUTPUT_TOKENS,
        )),
        context.assets.open(GEMMA270_GGUF_PREFIX_ASSET).bufferedReader(Charsets.UTF_8)
            .use { it.readText() }.replace("\r\n", "\n"),
    )

    override val id = "gemma3_270m_step6400_litert"

    override suspend fun generate(prompt: GenUiPrompt): GenUiModelOutput =
        identify(delegate.generate(compactStep6400Request(prefix, prompt)))

    override suspend fun generate(prompt: GenUiPrompt, onPartialText: (String) -> Unit): GenUiModelOutput =
        identify(delegate.generate(compactStep6400Request(prefix, prompt), onPartialText))

    private fun identify(output: GenUiModelOutput) =
        output.copy(runtime = output.runtime.replace("LiteRT-LM/Gemma4/", "LiteRT-LM/Gemma3-270M/"))
}
