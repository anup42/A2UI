package com.samsung.genuicraft

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.samsung.genuicraft.pipeline.A2uiCanonicalGraph
import com.samsung.genuicraft.pipeline.A2uiExpressCodec
import com.samsung.genuicraft.sdk.GenUiPrompt
import com.samsung.genuicraft.sdk.provider.Gemma4GpuPrecision
import java.io.File
import kotlinx.coroutines.runBlocking
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeNotNull
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class Step6400LiteRtOnDeviceTest {
    @Test
    fun frozenWeatherThroughDemoProvider(): Unit = runBlocking {
        val args = InstrumentationRegistry.getArguments()
        val accelerator = args.getString("accelerator")
        assumeNotNull(accelerator)
        require(accelerator == "CPU" || accelerator == "GPU")
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        val model = args.getString("modelPath") ?: File(ctx.getExternalFilesDir(null),
            "sdk_models/step6400-w8fp32/gemma-3-270m-a2ui-express-int8.litertlm").absolutePath
        val source = ctx.assets.open("genuicraft_bixby50.jsonl").bufferedReader().use { JSONObject(it.readLine()) }
        assertEquals("BXP-001", source.getString("id"))
        val provider = createSdkDemoProvider(ctx, E2bModelChoice.TRAINED_GEMMA3_270M, model,
            true, false, Gemma4GpuPrecision.MODEL_DEFAULT, requireNotNull(accelerator))
        try {
            assertEquals("gemma3_270m_step6400_litert", provider.id)
            val output = provider.generate(GenUiPrompt("unused legacy instructions",
                "Create A2UI Express v1 GenUI IR for this response:\n\n" + source.getString("text"),
                stopAtCompleteExpress = true))
            assertEquals("6b8fd080a8a649c516a348fe51d2c55ba49d7c98f844588c85cc672fee14008e", output.renderedPromptSha256)
            assertEquals(382, requireNotNull(output.metrics?.inputTokens))
            assertTrue(requireNotNull(output.outputTokens) in 1..4000)
            assertTrue(output.runtime.contains("/$accelerator"))
            val graph = A2uiExpressCodec.decode(output.text)
            val validation = A2uiCanonicalGraph.validate(graph)
            assertTrue(validation.error, validation.isValid)
            val table = graph.getAsJsonObject("elements").entrySet().map { it.value.asJsonObject }
                .single { it.get("type").asString == "Table" }.getAsJsonObject("props")
            val sourceTable = source.getString("text").lineSequence().takeWhile { it.startsWith("|") }
                .map { line -> line.trim('|').split('|').map(String::trim) }.toList()
            assertEquals(sourceTable.first(), table.getAsJsonArray("columns").map { it.asString })
            val expectedForecast = sourceTable.drop(2) // header and Markdown separator
            assertEquals(3, expectedForecast.size)
            assertEquals(expectedForecast, table.getAsJsonArray("rows").map { row ->
                row.asJsonArray.map { it.asString }
            })
            args.getString("runId")?.let { label ->
                require(Regex("[A-Za-z0-9_-]{1,80}").matches(label))
                val dir = File(ctx.filesDir, "step6400_litert")
                check(dir.isDirectory || dir.mkdirs())
                val file = File(dir, "$label.json")
                check(file.createNewFile()) { "Choose a fresh runId." }
                file.writeText(JSONObject().put("id", "BXP-001").put("runtime", output.runtime)
                    .put("raw", output.text).put("prompt_sha256", output.renderedPromptSha256)
                    .put("input_tokens", output.metrics?.inputTokens).put("output_tokens", output.outputTokens)
                    .put("decode_tps", output.metrics?.decodeTokensPerSecond).toString())
            }
            Log.i("Step6400LiteRt", "runtime=${output.runtime} prefill=${output.metrics?.inputTokens} " +
                "decode=${output.outputTokens} tok/s=${output.metrics?.decodeTokensPerSecond} sha=${output.renderedPromptSha256}")
        } finally {
            provider.closeAndAwait()
        }
    }
}
