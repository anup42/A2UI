package com.samsung.genuicraft

import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import android.view.WindowManager
import androidx.lifecycle.ViewModelProvider
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.filters.SdkSuppress
import androidx.test.platform.app.InstrumentationRegistry
import com.samsung.genuicraft.inference.HexagonCompletion
import com.samsung.genuicraft.sdk.GenUiCompiler
import java.io.File
import java.security.MessageDigest
import org.json.JSONObject
import org.junit.Test
import org.junit.runner.RunWith

/** Run the test app's normal Generate UI action on the frozen compact-QAT Bixby50 sources. */
@RunWith(AndroidJUnit4::class)
class HexagonGgufBixby50Test {
    @Test
    @SdkSuppress(minSdkVersion = 29)
    fun generateInSdkDemo() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext.applicationContext
        val args = InstrumentationRegistry.getArguments()
        val label = requireNotNull(args.getString("runId"))
        require(Regex("[A-Za-z0-9_-]{1,80}").matches(label))
        val model = File(requireNotNull(args.getString("modelPath"))).canonicalFile
        val modelHash = model.inputStream().buffered().use { stream ->
            val digest = MessageDigest.getInstance("SHA-256")
            val buffer = ByteArray(256 * 1024)
            while (true) {
                val n = stream.read(buffer)
                if (n < 0) break
                digest.update(buffer, 0, n)
            }
            digest.digest().toHex()
        }
        require(modelHash == "ddd679f11c798e10d394e04c83ec761c74d7edd8b15ca25e8792529ebe35b6bf") {
            "Bixby50 token parity is bound to the step-6400 Q8_0 GGUF."
        }
        val rows = context.assets.open("genuicraft_bixby50.jsonl").bufferedReader().useLines { lines ->
            lines.filter(String::isNotBlank).map(::JSONObject).toList()
        }
        val references = instrumentation.context.assets.open("gemma270m_step6400_bixby50_prompt_ids.tsv")
            .bufferedReader().useLines { lines ->
                lines.drop(1).map { it.split('\t') }.associateBy { it.first() }
            }
        check(rows.size == 50 && references.keys == rows.map { it.getString("id") }.toSet())
        val count = args.getString("firstCases", "50")!!.toInt()
        require(count in 1..rows.size)
        val root = File(context.filesDir, "hexagon_bixby50/$label")
        check(!root.exists() && root.mkdirs()) { "Choose a fresh runId: $root" }
        val results = File(root, "results.jsonl")
        val power = requireNotNull(context.getSystemService(PowerManager::class.java))
        ActivityScenario.launch(GenUiSdkDemoActivity::class.java).use { scenario ->
            scenario.onActivity { it.window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON) }
            rows.take(count).forEachIndexed { index, row ->
                val id = row.getString("id")
                val source = row.getString("text")
                val reference = references.getValue(id)
                check(source.sha256() == reference[1])
                val initialThermal = power.currentThermalStatus
                var readyThermal = initialThermal
                var cooldownMs = 0L
                if (initialThermal >= PowerManager.THERMAL_STATUS_SEVERE) {
                    val waitStarted = SystemClock.elapsedRealtime()
                    Log.i("HexagonBixby50", "$id cooldown start thermal=$initialThermal")
                    while (readyThermal > PowerManager.THERMAL_STATUS_MODERATE && cooldownMs < 600_000L) {
                        SystemClock.sleep(minOf(5000L, 600_000L - cooldownMs))
                        readyThermal = power.currentThermalStatus
                        cooldownMs = SystemClock.elapsedRealtime() - waitStarted
                    }
                    Log.i("HexagonBixby50", "$id cooldown end thermal=$readyThermal elapsed=${cooldownMs}ms")
                    check(readyThermal <= PowerManager.THERMAL_STATUS_MODERATE) {
                        "$id thermal cooldown timed out after ${cooldownMs}ms at status $readyThermal"
                    }
                }
                val started = SystemClock.elapsedRealtime()
                var previous: HexagonCompletion? = null
                scenario.onActivity { activity ->
                    val vm = ViewModelProvider(activity)[GenUiSdkDemoViewModel::class.java]
                    check(!vm.working)
                    previous = vm.lastHexagonCompletion
                    vm.generate(
                        source = source,
                        e2bModelChoiceForRun = E2bModelChoice.TRAINED_GEMMA3_270M,
                        modelPathForRun = model.path,
                        metricsForRun = true,
                        mtpForRun = false,
                        gemma270AcceleratorForRun = HEXAGON_ACCELERATOR,
                    )
                }
                var result: JSONObject? = null
                while (result == null) {
                    check(SystemClock.elapsedRealtime() - started < 600_000) { "$id timed out" }
                    SystemClock.sleep(40)
                    scenario.onActivity { activity ->
                        val vm = ViewModelProvider(activity)[GenUiSdkDemoViewModel::class.java]
                        if (!vm.working) {
                            val trace = vm.generationTrace
                            val native = checkNotNull(vm.lastHexagonCompletion) { "$id: ${trace.error}" }
                            check(native !== previous) { "$id did not generate: ${trace.error}" }
                            val idsHash = native.promptTokenIds.joinToString(",").sha256()
                            check(idsHash == reference[2]) { "$id compact prompt token IDs differ: $idsHash" }
                            check(native.offloadedLayers == 19 && native.inputTokens == native.promptTokenIds.size)
                            check(native.outputTokens in 1..4000)
                            check(native.eosTokenId in listOf(1, 106) || native.outputTokens == 4000)
                            val attempt = trace.attempts.single()
                            check(attempt.complete && native.text == attempt.rawText)
                            result = JSONObject()
                                .put("id", id).put("model_sha256", modelHash).put("source_sha256", reference[1])
                                .put("prompt_token_ids_sha256", idsHash).put("offloaded_layers", native.offloadedLayers)
                                .put("input_tokens", native.inputTokens).put("output_tokens", native.outputTokens)
                                .put("native_decode_tok_s", native.decodeTokensPerSecond)
                                .put("native_decode_ms", native.decodeMillis).put("native_prompt_ms", native.promptMillis)
                                .put("native_request_ms", native.elapsedMillis).put("first_request", index == 0)
                                .put("conversion_ms", checkNotNull(vm.generationMetrics).conversionElapsedMs)
                                .put("thermal_before_cooldown", initialThermal).put("thermal_before", readyThermal)
                                .put("thermal_after", power.currentThermalStatus).put("cooldown_ms", cooldownMs)
                                .put("eos_id", native.eosTokenId ?: JSONObject.NULL)
                                .put("raw", attempt.rawText)
                                .put("published_express", vm.document?.express ?: "")
                                .put("published_repair_kind", trace.repairKind?.name ?: JSONObject.NULL)
                                .put("app_error", trace.error ?: JSONObject.NULL)
                        }
                    }
                }
                val measured = checkNotNull(result)
                // Also score the generated-only repair used by the standalone benchmark.
                // The production UI can additionally reconcile the document with source text.
                val repaired = runCatching {
                    GenUiCompiler.compileWithRepair(measured.getString("raw"), null, false, true)
                }
                measured.put("generated_only_repaired", repaired.getOrNull()?.document?.express ?: "")
                results.appendText(measured.toString() + "\n")
                android.util.Log.i("HexagonBixby50", "$id ${index + 1}/$count conversion=${measured.getLong("conversion_ms")} ms")
            }
        }
    }

    private fun ByteArray.toHex() = joinToString("") { "%02x".format(it) }
    private fun String.sha256() = MessageDigest.getInstance("SHA-256").digest(toByteArray(Charsets.UTF_8)).toHex()
}
