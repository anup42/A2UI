package com.samsung.genuicraft

import com.google.gson.JsonParser
import com.samsung.genuicraft.sdk.GenUiPrompt
import java.io.File
import java.security.MessageDigest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class Step6400LiteRtPromptTest {
    private fun sha(value: String) = MessageDigest.getInstance("SHA-256")
        .digest(value.toByteArray(Charsets.UTF_8)).joinToString("") { "%02x".format(it) }

    @Test
    fun allFrozenBixbySourcesRenderAsInTrainingAndFitTheSdkPreflight() {
        val assets = File("src/main/assets")
        val prefix = File(assets, GEMMA270_GGUF_PREFIX_ASSET).readText().replace("\r\n", "\n")
        val hashes = File(assets, "genuicraft_bixby50.jsonl").readLines().filter(String::isNotBlank).map {
            val row = JsonParser.parseString(it).asJsonObject
            val legacy = GenUiPrompt("old instructions", "Create A2UI Express v1 GenUI IR for this response:\n\n" + row["text"].asString)
            val compact = compactStep6400Request(prefix, legacy)
            val rendered = requireNotNull(compact.expectedRenderedPrompt)
            assertEquals("<bos>" + compact.user, rendered)
            assertEquals(renderStep6400Prompt(prefix, legacy), rendered)
            assertTrue(compact.system.isEmpty() && compact.initialMessages.isEmpty())
            assertEquals(4000, compact.maxOutputTokens)
            assertTrue((compact.user.toByteArray().size + 2) / 3 + 256 + 4000 <= STEP6400_APP_CONTEXT)
            row["id"].asString + " " + sha(rendered) + "\n"
        }
        assertEquals(50, hashes.size)
        // Derived from the step-6,400 export's frozen training-tokenizer requests.
        assertEquals("e1f373cb5de86271b65cfa8159cdc00f8eb269ad2bff7a0dcd39f305817bc740", sha(hashes.joinToString("")))
    }

    @Test
    fun unrelatedModelWithFamiliarFilenameKeepsLegacyProfile() {
        val other = File.createTempFile("step6400_w8_fp32_cpu_gpu", ".litertlm")
        try {
            other.writeText("another model")
            assertFalse(isStep6400PortableModel(other))
        } finally {
            other.delete()
        }
    }
}
