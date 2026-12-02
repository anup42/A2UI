package com.samsung.genuicraft

import android.content.Intent
import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import com.google.gson.JsonParser
import com.samsung.genuicraft.inference.OnDeviceModelCatalog
import com.samsung.genuicraft.inference.SdkGemmaModelDownload
import com.samsung.genuicraft.sdk.*
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch

private const val PREFERENCE_TOKEN_METRICS_ENABLED = "token_metrics_enabled"
private const val PREFERENCE_GEMMA_MODEL_SOURCE = "gemma_model_source"
internal const val PREFERENCE_STREAMING_UI_ENABLED = "streaming_ui_enabled"
internal const val PREFERENCE_STREAMING_VIEW_MODE = "streaming_view_mode"

/** The demo uses the published SDK AAR; it does not call the app's legacy pipeline. */
class GenUiSdkDemoActivity : ComponentActivity() {
    private val screen by lazy { ViewModelProvider(this)[GenUiSdkDemoViewModel::class.java] }
    private var document: GenUiDocument?
        get() = screen.document
        set(value) { screen.document = value }
    private var status: String
        get() = screen.status
        set(value) { screen.status = value }
    private var working: Boolean
        get() = screen.working
        set(value) { screen.working = value }
    private var editorVisible: Boolean
        get() = screen.editorVisible
        set(value) { screen.editorVisible = value }
    private var generationMetrics: GenerationMetricsUiState?
        get() = screen.generationMetrics
        set(value) { screen.generationMetrics = value }
    private var lastRuntime: String?
        get() = screen.lastRuntime
        set(value) { screen.lastRuntime = value }
    private var generationTrace: SdkGenerationTrace
        get() = screen.generationTrace
        set(value) { screen.generationTrace = value }
    private var tokenMetricsEnabled by mutableStateOf(true)
    private var managedModelState by mutableStateOf<SdkGemmaModelDownload.State>(SdkGemmaModelDownload.State.Idle)
    private lateinit var managedModelDownload: SdkGemmaModelDownload

    internal fun generationTraceForTest(): SdkGenerationTrace = generationTrace
    internal fun runtimeForTest(): String? = lastRuntime
    internal fun renderedDocumentForTest(): GenUiDocument? = document
    internal fun renderSnapshotForTest(): GenUiRenderSnapshot? = screen.renderSnapshot
    internal fun generationMetricsForTest(): GenerationMetricsUiState? = generationMetrics
    internal fun statusForTest(): String = status

    /** Optional host override used by integration tests; default opens approved web links. */
    var onSdkAction: ((GenUiAction) -> Unit)? = null

    fun showDocument(value: GenUiDocument, message: String = "A2UI rendered by GenUICraft AAR") =
        screen.showDocument(value, message)

    /** Test/demo hook for displaying measurements already captured by the SDK. */
    fun showGenerationMetrics(outputs: List<GenUiModelOutput>, elapsedMs: Long) =
        screen.showGenerationMetrics(outputs, elapsedMs)

    @OptIn(ExperimentalLayoutApi::class)
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val cases = assets.open("genuicraft_bixby50.jsonl").bufferedReader().useLines { lines ->
            lines.filter(String::isNotBlank).map { JsonParser.parseString(it).asJsonObject }.toList()
        }
        val preferences = getSharedPreferences("genuicraft_sdk_demo", MODE_PRIVATE)
        tokenMetricsEnabled = preferences.getBoolean(PREFERENCE_TOKEN_METRICS_ENABLED, true)
        managedModelDownload = SdkGemmaModelDownload(this)
        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                launch { managedModelDownload.state.collect { managedModelState = it } }
                while (isActive) {
                    managedModelState = managedModelDownload.inspect()
                    delay(1_000)
                }
            }
        }
        setContent {
            GenUiCraftTheme {
                var settingsVisible by rememberSaveable { mutableStateOf(false) }
                var mtpEnabled by rememberSaveable {
                    mutableStateOf(preferences.getBoolean(PREFERENCE_E2B_MTP_ENABLED, true))
                }
                var streamingUiEnabled by rememberSaveable {
                    mutableStateOf(preferences.getBoolean(PREFERENCE_STREAMING_UI_ENABLED, true))
                }
                var streamingViewMode by rememberSaveable {
                    mutableStateOf(SdkStreamingViewMode.fromPreference(
                        preferences.getString(PREFERENCE_STREAMING_VIEW_MODE, null)
                    ))
                }
                val selectStreamingViewMode: (SdkStreamingViewMode) -> Unit = { mode ->
                    streamingViewMode = mode
                    preferences.edit().putString(PREFERENCE_STREAMING_VIEW_MODE, mode.name).apply()
                }
                var trainedGpuPrecision by rememberSaveable {
                    mutableStateOf(InferenceBackendSettings.getTrainedE2bGpuPrecision(this@GenUiSdkDemoActivity))
                }
                var caseIndex by rememberSaveable { mutableIntStateOf(0) }
                var source by rememberSaveable { mutableStateOf(cases.first().get("text").asString) }
                var gemmaModelSource by rememberSaveable {
                    mutableStateOf(
                        GemmaModelSource.fromPreference(
                            preferences.getString(PREFERENCE_GEMMA_MODEL_SOURCE, null)
                        )
                    )
                }
                var e2bModelChoice by rememberSaveable {
                    mutableStateOf(
                        E2bModelChoice.fromPreference(
                            preferences.getString(PREFERENCE_E2B_MODEL_CHOICE, null)
                        )
                    )
                }
                var officialModelPath by rememberSaveable {
                    mutableStateOf(
                        preferences.getString(
                            PREFERENCE_OFFICIAL_E2B_MODEL_PATH,
                            java.io.File(
                                getExternalFilesDir(null),
                                "sdk_models/gemma-4-E2B-it.litertlm",
                            ).absolutePath,
                        ).orEmpty()
                    )
                }
                var trainedModelPath by rememberSaveable {
                    mutableStateOf(
                        preferences.getString(
                            PREFERENCE_TRAINED_E2B_W4_MODEL_PATH,
                            OnDeviceModelCatalog.entries.first { it.id == "gemma4_e2b_a2ui_mobile" }
                                .localFile(this@GenUiSdkDemoActivity).absolutePath,
                        ).orEmpty()
                    )
                }
                var previousTrainedModelPath by rememberSaveable {
                    mutableStateOf(
                        preferences.getString(
                            PREFERENCE_TRAINED_E2B_PREVIOUS_R64_MODEL_PATH,
                            OnDeviceModelCatalog.entries.first { it.id == "gemma4_e2b_a2ui_previous_r64" }
                                .localFile(this@GenUiSdkDemoActivity).absolutePath,
                        ).orEmpty()
                    )
                }
                var trainedModelCheckRevision by rememberSaveable { mutableIntStateOf(0) }
                var gemma270ModelPath by rememberSaveable {
                    mutableStateOf(preferences.getString(
                        PREFERENCE_GEMMA270_MODEL_PATH,
                        OnDeviceModelCatalog.entries.first { it.id == "gemma3_270m_a2ui_express_int8" }
                            .localFile(this@GenUiSdkDemoActivity).absolutePath,
                    ).orEmpty())
                }
                var gemma270Accelerator by rememberSaveable {
                    mutableStateOf(preferences.getString(PREFERENCE_GEMMA270_ACCELERATOR, "CPU")
                        ?.takeIf { it in setOf("CPU", "GPU", HEXAGON_ACCELERATOR) } ?: "CPU")
                }
                val useHexagon = gemma270Accelerator == HEXAGON_ACCELERATOR
                val ggufFile = remember { hexagonModelFile(this@GenUiSdkDemoActivity) }
                var importingGguf by remember { mutableStateOf(false) }
                var ggufImportError by rememberSaveable { mutableStateOf<String?>(null) }
                val importScope = rememberCoroutineScope()
                val ggufPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
                    if (uri != null) {
                        importingGguf = true
                        ggufImportError = null
                        importScope.launch {
                            try {
                                importHexagonModel(this@GenUiSdkDemoActivity, uri)
                                trainedModelCheckRevision++
                            } catch (e: kotlinx.coroutines.CancellationException) {
                                throw e
                            } catch (e: Exception) {
                                ggufImportError = e.message ?: "GGUF import failed."
                            } finally {
                                importingGguf = false
                            }
                        }
                    }
                }
                val gemma270Readiness = remember(useHexagon, gemma270ModelPath, trainedModelCheckRevision) {
                    if (useHexagon) hexagonModelReadiness(ggufFile) else gemma270ModelReadiness(gemma270ModelPath)
                }
                var modelSetupVisible by rememberSaveable { mutableStateOf(false) }
                val selectedTrainedModelPath = if (
                    e2bModelChoice == E2bModelChoice.TRAINED_E2B_PREVIOUS_R64
                ) previousTrainedModelPath else trainedModelPath
                val trainedModelSelection = remember(
                    selectedTrainedModelPath,
                    trainedGpuPrecision,
                    trainedModelCheckRevision,
                ) {
                    selectTrainedE2bModel(selectedTrainedModelPath, trainedGpuPrecision)
                }
                val trainedModelReadiness = trainedModelSelection.readiness
                val pageScroll = rememberScrollState()
                val selectedCase = cases[caseIndex]
                val customInput = source != selectedCase.get("text").asString
                val structuredInput = remember(source) { GenUiStructuredInput.recognizes(source) }
                val generationCase = screen.generationSourceText?.let { submittedText ->
                    cases.firstOrNull { it.get("text").asString == submittedText }
                } ?: selectedCase.takeIf { screen.generationSourceText == null && !customInput }
                Surface(modifier = Modifier.fillMaxSize()) {
                    Column(
                        Modifier.fillMaxSize()
                            .safeDrawingPadding()
                            .verticalScroll(pageScroll)
                            .testTag("sdk_page_scroll")
                            .semantics { contentDescription = "SDK page" }
                            .padding(horizontal = 16.dp, vertical = 12.dp),
                        verticalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Column(Modifier.weight(1f)) {
                                Text("GenUICraft SDK", style = MaterialTheme.typography.headlineSmall)
                                Text(
                                    "Markdown to an interactive A2UI experience",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                            }
                            TextButton(
                                onClick = { settingsVisible = true },
                                modifier = Modifier.testTag("sdk_settings_button"),
                            ) { Text("Settings") }
                        }
                        Surface(
                            modifier = Modifier.fillMaxWidth(),
                            shape = MaterialTheme.shapes.medium,
                            color = when (generationTrace.phase) {
                                SdkGenerationPhase.FAILED -> MaterialTheme.colorScheme.errorContainer
                                SdkGenerationPhase.CANCELLED -> MaterialTheme.colorScheme.tertiaryContainer
                                SdkGenerationPhase.COMPLETE -> MaterialTheme.colorScheme.primaryContainer
                                else -> MaterialTheme.colorScheme.surfaceVariant
                            },
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(10.dp),
                            ) {
                                Column(Modifier.weight(1f)) {
                                    Text(
                                        status,
                                        style = MaterialTheme.typography.bodyMedium,
                                        color = when (generationTrace.phase) {
                                            SdkGenerationPhase.FAILED -> MaterialTheme.colorScheme.onErrorContainer
                                            SdkGenerationPhase.CANCELLED -> MaterialTheme.colorScheme.onTertiaryContainer
                                            SdkGenerationPhase.COMPLETE -> MaterialTheme.colorScheme.onPrimaryContainer
                                            else -> MaterialTheme.colorScheme.onSurfaceVariant
                                        },
                                    )
                                    lastRuntime?.let {
                                        Text(
                                            "Active runtime · $it",
                                            style = MaterialTheme.typography.labelSmall,
                                            modifier = Modifier.testTag("sdk_last_runtime"),
                                        )
                                    }
                                    screen.lastModel?.let {
                                        Text(it, style = MaterialTheme.typography.labelSmall,
                                            modifier = Modifier.testTag("sdk_last_model"))
                                    }
                                    screen.lastPrecision?.let { precision ->
                                        Text(
                                            precision,
                                            style = MaterialTheme.typography.labelSmall,
                                            modifier = Modifier.testTag("sdk_last_precision"),
                                        )
                                    }
                                    if (tokenMetricsEnabled) generationMetrics?.let { metrics ->
                                        val decodeRate = metrics.weightedNativeDecodeTokensPerSecond
                                        Text(
                                            "${formatTokenCount(metrics.totalInputTokens)} in · " +
                                                "${formatTokenCount(metrics.totalOutputTokens)} out · " +
                                                if (decodeRate != null) {
                                                    "${formatTokensPerSecond(decodeRate)} decode"
                                                } else {
                                                    "${formatTokensPerSecond(metrics.requestAverageTokensPerSecond)} request average"
                                                },
                                            style = MaterialTheme.typography.labelSmall,
                                            modifier = Modifier.testTag("sdk_metrics_summary"),
                                        )
                                    }
                                }
                                when {
                                    working -> OutlinedButton(
                                        onClick = {
                                            screen.cancelGeneration()
                                        },
                                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp),
                                    ) { Text("Cancel") }
                                    !editorVisible -> TextButton(
                                        onClick = { editorVisible = true },
                                    ) { Text("Edit input") }
                                }
                            }
                        }
                        if (working) LinearProgressIndicator(Modifier.fillMaxWidth())
                        if (!editorVisible && generationTrace.phase != SdkGenerationPhase.IDLE) {
                            Text(
                                if (generationCase == null) {
                                    "Custom input"
                                } else {
                                    "${generationCase.get("id").asString} · " +
                                        generationCase.get("query").asString
                                },
                                style = MaterialTheme.typography.labelMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                maxLines = 1,
                                overflow = androidx.compose.ui.text.style.TextOverflow.Ellipsis,
                            )
                        }
                        Surface(
                            modifier = Modifier.fillMaxWidth()
                                .testTag("sdk_streaming_view_selector"),
                            shape = MaterialTheme.shapes.medium,
                            color = MaterialTheme.colorScheme.surfaceVariant,
                        ) {
                            Column(
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
                            ) {
                                Text(
                                    if (working) "Live generation view" else "View for next generation",
                                    style = MaterialTheme.typography.titleSmall,
                                )
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                                ) {
                                    FilterChip(
                                        selected = streamingViewMode == SdkStreamingViewMode.TEXT,
                                        onClick = {
                                            selectStreamingViewMode(SdkStreamingViewMode.TEXT)
                                        },
                                        modifier = Modifier.weight(1f)
                                            .testTag("sdk_streaming_text_option"),
                                        label = { Text("Streaming text") },
                                    )
                                    FilterChip(
                                        selected = streamingViewMode == SdkStreamingViewMode.UI,
                                        onClick = {
                                            selectStreamingViewMode(SdkStreamingViewMode.UI)
                                            if (!working && !streamingUiEnabled) {
                                                streamingUiEnabled = true
                                                preferences.edit()
                                                    .putBoolean(PREFERENCE_STREAMING_UI_ENABLED, true)
                                                    .apply()
                                            }
                                        },
                                        modifier = Modifier.weight(1f)
                                            .testTag("sdk_streaming_ui_option"),
                                        label = { Text("Streaming UI") },
                                    )
                                }
                                if (working && !generationTrace.streamingRenderingEnabled) {
                                    Text(
                                        "This run started without live previews. The final UI " +
                                            "will appear when generation finishes.",
                                        style = MaterialTheme.typography.bodySmall,
                                        color = MaterialTheme.colorScheme.onSecondaryContainer,
                                    )
                                } else if (!working && !streamingUiEnabled) {
                                    Text(
                                        "Live previews are off in Settings. Tap Streaming UI " +
                                            "before starting to enable switching during the run.",
                                        style = MaterialTheme.typography.bodySmall,
                                        color = MaterialTheme.colorScheme.onSecondaryContainer,
                                    )
                                }
                            }
                        }
                        val managedReadyFile =
                            (managedModelState as? SdkGemmaModelDownload.State.Ready)?.file
                        val actionAvailability = sdkDemoActionAvailability(
                            working = working,
                            e2bModelChoice = e2bModelChoice,
                            officialModelSource = gemmaModelSource,
                            managedOfficialModelReady = managedReadyFile != null,
                            trainedModelReady = trainedModelReadiness.usable,
                            gemma270ModelReady = gemma270Readiness.usable && !(useHexagon && importingGguf),
                            structuredInput = structuredInput,
                        )
                        if (editorVisible) {
                            OutlinedCard(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .testTag("sdk_input_editor"),
                            ) {
                                Column(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .padding(14.dp),
                                    verticalArrangement = Arrangement.spacedBy(10.dp),
                                ) {
                                    Row(
                                        modifier = Modifier.fillMaxWidth(),
                                        verticalAlignment = Alignment.CenterVertically,
                                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                                    ) {
                                        OutlinedButton(
                                            enabled = !working,
                                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 7.dp),
                                            onClick = {
                                                caseIndex = (caseIndex + cases.size - 1) % cases.size
                                                source = cases[caseIndex].get("text").asString
                                            },
                                        ) { Text("Previous") }
                                        Text(
                                            if (customInput) "Custom input" else "${caseIndex + 1} / ${cases.size}",
                                            modifier = Modifier.weight(1f).testTag("sdk_case_position"),
                                            style = MaterialTheme.typography.labelLarge,
                                            textAlign = androidx.compose.ui.text.style.TextAlign.Center,
                                        )
                                        OutlinedButton(
                                            enabled = !working,
                                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 7.dp),
                                            onClick = {
                                                caseIndex = (caseIndex + 1) % cases.size
                                                source = cases[caseIndex].get("text").asString
                                            },
                                        ) { Text("Next") }
                                    }
                                    Text(
                                        if (customInput) {
                                            "Edited text · use Previous or Next to load a Bixby50 sample."
                                        } else {
                                            "${selectedCase.get("id").asString} · " +
                                                selectedCase.get("query").asString
                                        },
                                        style = MaterialTheme.typography.bodySmall,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                                        maxLines = 2,
                                        overflow = androidx.compose.ui.text.style.TextOverflow.Ellipsis,
                                    )
                                    OutlinedTextField(
                                        source,
                                        { source = it },
                                        modifier = Modifier.fillMaxWidth().testTag("sdk_source_text"),
                                        label = { Text("Markdown, text, Bixby View or A2UI Express") },
                                        supportingText = {
                                            Text("Paste an answer, or use a Bixby50 example above.")
                                        },
                                        minLines = 3,
                                        maxLines = 5,
                                    )
                                    TextButton(
                                        enabled = !working,
                                        modifier = Modifier.testTag("sdk_mysore_place_demo"),
                                        onClick = {
                                            source = assets.open("genuicraft_examples/mysore_view.json")
                                                .bufferedReader().use { it.readText() }
                                            screen.generate(
                                                source = source,
                                                e2bModelChoiceForRun = e2bModelChoice,
                                                modelPathForRun = "",
                                                metricsForRun = tokenMetricsEnabled,
                                                mtpForRun = false,
                                                streamingRenderingForRun = streamingUiEnabled,
                                            )
                                        },
                                    ) { Text("Try Mysore place cards · captured Bixby answer") }
                                    if (structuredInput) Text(
                                        "Uses the supplied place details and photos. No model download is needed.",
                                        style = MaterialTheme.typography.bodySmall,
                                        color = MaterialTheme.colorScheme.primary,
                                    )
                                    Text("Generation model", style = MaterialTheme.typography.titleSmall)
                                    FlowRow(
                                        modifier = Modifier.fillMaxWidth(),
                                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                                    ) {
                                        FilterChip(
                                            selected = e2bModelChoice == E2bModelChoice.OFFICIAL_E2B,
                                            onClick = {
                                                e2bModelChoice = E2bModelChoice.OFFICIAL_E2B
                                                preferences.edit()
                                                    .putString(
                                                        PREFERENCE_E2B_MODEL_CHOICE,
                                                        E2bModelChoice.OFFICIAL_E2B.preferenceValue,
                                                    ).apply()
                                            },
                                            enabled = !working,
                                            modifier = Modifier.testTag("e2b_model_official"),
                                            label = { Text("Official E2B") },
                                        )
                                        FilterChip(
                                            selected = e2bModelChoice == E2bModelChoice.TRAINED_E2B_V10_W4,
                                            onClick = {
                                                e2bModelChoice = E2bModelChoice.TRAINED_E2B_V10_W4
                                                preferences.edit()
                                                    .putString(
                                                        PREFERENCE_E2B_MODEL_CHOICE,
                                                        E2bModelChoice.TRAINED_E2B_V10_W4.preferenceValue,
                                                    ).apply()
                                            },
                                            enabled = !working,
                                            modifier = Modifier.testTag("e2b_model_trained_v10_w4"),
                                            label = { Text("Trained E2B · Latest") },
                                        )
                                        FilterChip(
                                            selected = e2bModelChoice == E2bModelChoice.TRAINED_E2B_PREVIOUS_R64,
                                            onClick = {
                                                e2bModelChoice = E2bModelChoice.TRAINED_E2B_PREVIOUS_R64
                                                preferences.edit()
                                                    .putString(
                                                        PREFERENCE_E2B_MODEL_CHOICE,
                                                        E2bModelChoice.TRAINED_E2B_PREVIOUS_R64.preferenceValue,
                                                    ).apply()
                                            },
                                            enabled = !working,
                                            modifier = Modifier.testTag("e2b_model_trained_previous_r64"),
                                            label = { Text("Trained E2B · Previous R64") },
                                        )
                                        FilterChip(
                                            selected = e2bModelChoice == E2bModelChoice.TRAINED_GEMMA3_270M,
                                            onClick = {
                                                e2bModelChoice = E2bModelChoice.TRAINED_GEMMA3_270M
                                                preferences.edit().putString(PREFERENCE_E2B_MODEL_CHOICE,
                                                    E2bModelChoice.TRAINED_GEMMA3_270M.preferenceValue).apply()
                                            },
                                            enabled = !working,
                                            modifier = Modifier.testTag("gemma270_model_trained"),
                                            label = { Text("Gemma 270M") },
                                        )
                                    }
                                    Text(
                                        when {
                                            e2bModelChoice == E2bModelChoice.TRAINED_GEMMA3_270M ->
                                                "Gemma 3 270M · $gemma270Accelerator · " +
                                                    if (gemma270Readiness.usable) "model ready" else "model setup required"
                                            e2bModelChoice == E2bModelChoice.OFFICIAL_E2B &&
                                                managedReadyFile != null -> "On-device GPU · ready offline"
                                            e2bModelChoice == E2bModelChoice.OFFICIAL_E2B ->
                                                "On-device GPU · model setup required"
                                            e2bModelChoice == E2bModelChoice.TRAINED_E2B_PREVIOUS_R64 &&
                                                trainedGpuPrecision ==
                                                    InferenceBackendSettings.TrainedE2bGpuPrecision.FP32 ->
                                                "${e2bModelChoice.displayName} · select FP16 (corrected) for the installed package"
                                            trainedModelReadiness.usable && trainedGpuPrecision ==
                                                InferenceBackendSettings.TrainedE2bGpuPrecision.FP16_CORRECTED ->
                                                "${e2bModelChoice.displayName} · on-device GPU FP16 (corrected) · package found; SDK verifies before use"
                                            trainedModelReadiness.usable ->
                                                "${e2bModelChoice.displayName} · on-device GPU FP32 · model ready"
                                            else ->
                                                "${e2bModelChoice.displayName} · on-device GPU ${trainedGpuPrecision.displayName} · model setup required"
                                        },
                                        style = MaterialTheme.typography.bodySmall,
                                        color = if (
                                            (e2bModelChoice.isTrainedE2b &&
                                            !trainedModelReadiness.usable) ||
                                            (e2bModelChoice == E2bModelChoice.TRAINED_GEMMA3_270M &&
                                            !gemma270Readiness.usable)
                                        ) MaterialTheme.colorScheme.error
                                        else MaterialTheme.colorScheme.onSurfaceVariant,
                                    )
                                    TextButton(
                                        onClick = { modelSetupVisible = !modelSetupVisible },
                                        contentPadding = PaddingValues(horizontal = 0.dp, vertical = 4.dp),
                                    ) {
                                        Text(if (modelSetupVisible) "Hide model setup" else "Model setup")
                                    }
                                    if (modelSetupVisible) {
                                        HorizontalDivider()
                                        if (e2bModelChoice == E2bModelChoice.OFFICIAL_E2B) {
                                            Text("Official model source", style = MaterialTheme.typography.titleSmall)
                                            Row(
                                                modifier = Modifier.horizontalScroll(rememberScrollState()),
                                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                            ) {
                                                FilterChip(
                                                    selected = gemmaModelSource == GemmaModelSource.MANAGED_DOWNLOAD,
                                                    onClick = {
                                                        gemmaModelSource = GemmaModelSource.MANAGED_DOWNLOAD
                                                        preferences.edit().putString(
                                                            PREFERENCE_GEMMA_MODEL_SOURCE,
                                                            GemmaModelSource.MANAGED_DOWNLOAD.preferenceValue,
                                                        ).apply()
                                                    },
                                                    enabled = !working,
                                                    modifier = Modifier.testTag("gemma_model_source_managed"),
                                                    label = { Text("Managed download") },
                                                )
                                                FilterChip(
                                                    selected = gemmaModelSource == GemmaModelSource.LOCAL_FILE,
                                                    onClick = {
                                                        gemmaModelSource = GemmaModelSource.LOCAL_FILE
                                                        preferences.edit().putString(
                                                            PREFERENCE_GEMMA_MODEL_SOURCE,
                                                            GemmaModelSource.LOCAL_FILE.preferenceValue,
                                                        ).apply()
                                                    },
                                                    enabled = !working,
                                                    modifier = Modifier.testTag("gemma_model_source_local"),
                                                    label = { Text("Local file") },
                                                )
                                            }
                                            if (gemmaModelSource == GemmaModelSource.MANAGED_DOWNLOAD) {
                                                ManagedModelDownloadPanel(
                                                    state = managedModelState,
                                                    modelFile = managedModelDownload.modelFile,
                                                    enabled = !working,
                                                    onStart = {
                                                        lifecycleScope.launch {
                                                            managedModelState = managedModelDownload.start()
                                                        }
                                                    },
                                                    onCancel = {
                                                        lifecycleScope.launch {
                                                            managedModelState = managedModelDownload.cancel()
                                                        }
                                                    },
                                                )
                                            } else {
                                                OutlinedTextField(
                                                    officialModelPath,
                                                    {
                                                        officialModelPath = it
                                                        preferences.edit().putString(
                                                            PREFERENCE_OFFICIAL_E2B_MODEL_PATH,
                                                            it,
                                                        ).apply()
                                                    },
                                                    modifier = Modifier.fillMaxWidth(),
                                                    label = { Text("Official .litertlm model path") },
                                                    singleLine = true,
                                                )
                                            }
                                        } else if (e2bModelChoice == E2bModelChoice.TRAINED_GEMMA3_270M) {
                                            Text("Gemma 270M runtime", style = MaterialTheme.typography.titleSmall)
                                            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                                listOf("CPU", "GPU", HEXAGON_ACCELERATOR).forEach { accelerator ->
                                                    FilterChip(
                                                        selected = gemma270Accelerator == accelerator,
                                                        onClick = {
                                                            gemma270Accelerator = accelerator
                                                            preferences.edit().putString(
                                                                PREFERENCE_GEMMA270_ACCELERATOR, accelerator).apply()
                                                        },
                                                        enabled = !working,
                                                        modifier = Modifier.testTag("gemma270_accelerator_$accelerator"),
                                                        label = { Text(when (accelerator) {
                                                            HEXAGON_ACCELERATOR -> "Hexagon NPU · GGUF"
                                                            "CPU" -> "CPU"
                                                            else -> "GPU · experimental"
                                                        }) },
                                                    )
                                                }
                                            }
                                            if (useHexagon) {
                                                Text("llama.cpp · Q8_0 · 5,120-token context · up to 4,000 output tokens · MTP off",
                                                    style = MaterialTheme.typography.bodySmall)
                                                OutlinedButton(
                                                    onClick = { ggufPicker.launch(arrayOf("*/*")) },
                                                    enabled = !working && !importingGguf,
                                                    modifier = Modifier.testTag("gemma270_import_gguf"),
                                                ) { Text(if (importingGguf) "Verifying GGUF…" else "Import GGUF") }
                                                ggufImportError?.let { Text(it, color = MaterialTheme.colorScheme.error) }
                                            } else {
                                                Text(
                                                    "CPU is recommended for this package. GPU produced invalid output in testing. " +
                                                        "MTP is not supported. Raw output and source-fidelity warnings remain available.",
                                                    style = MaterialTheme.typography.bodySmall,
                                                )
                                                OutlinedTextField(
                                                    gemma270ModelPath,
                                                    {
                                                        gemma270ModelPath = it
                                                        preferences.edit().putString(PREFERENCE_GEMMA270_MODEL_PATH, it).apply()
                                                    },
                                                    modifier = Modifier.fillMaxWidth().testTag("gemma270_model_path"),
                                                    label = { Text("Gemma 270M .litertlm model path") },
                                                    singleLine = true,
                                                )
                                            }
                                            Text(gemma270Readiness.message,
                                                style = MaterialTheme.typography.bodySmall,
                                                color = if (gemma270Readiness.usable) MaterialTheme.colorScheme.onSurface
                                                    else MaterialTheme.colorScheme.error,
                                                modifier = Modifier.testTag("gemma270_model_readiness"))
                                            OutlinedButton(
                                                onClick = { trainedModelCheckRevision += 1 },
                                                enabled = !working,
                                                modifier = Modifier.testTag("gemma270_check_model"),
                                            ) { Text("Check model") }
                                        } else {
                                            Text("GPU precision", style = MaterialTheme.typography.titleSmall)
                                            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                                InferenceBackendSettings.TrainedE2bGpuPrecision.entries.forEach { precision ->
                                                    FilterChip(
                                                        selected = trainedGpuPrecision == precision,
                                                        onClick = {
                                                            trainedGpuPrecision = precision
                                                            InferenceBackendSettings.setTrainedE2bGpuPrecision(
                                                                this@GenUiSdkDemoActivity, precision,
                                                            )
                                                        },
                                                        enabled = !working,
                                                        modifier = Modifier.testTag("trained_e2b_precision_${precision.rawValue}"),
                                                        label = { Text(precision.displayName) },
                                                    )
                                                }
                                            }
                                            Text(
                                                if (e2bModelChoice == E2bModelChoice.TRAINED_E2B_PREVIOUS_R64) {
                                                    "Previous R64 is installed as a prepared FP16 package. " +
                                                        "Select FP16 (corrected) to use it."
                                                } else if (trainedGpuPrecision ==
                                                    InferenceBackendSettings.TrainedE2bGpuPrecision.FP32
                                                ) {
                                                    "FP32 · First use prepares a cached copy (~2.6 GB)."
                                                } else {
                                                    getString(R.string.settings_trained_precision_experimental) +
                                                        " Uses the prepared model and manifest beside the original."
                                                },
                                                style = MaterialTheme.typography.bodySmall,
                                            )
                                            OutlinedTextField(
                                                selectedTrainedModelPath,
                                                {
                                                    val previous = e2bModelChoice ==
                                                        E2bModelChoice.TRAINED_E2B_PREVIOUS_R64
                                                    if (previous) previousTrainedModelPath = it
                                                    else trainedModelPath = it
                                                    preferences.edit().putString(
                                                        if (previous) PREFERENCE_TRAINED_E2B_PREVIOUS_R64_MODEL_PATH
                                                        else PREFERENCE_TRAINED_E2B_W4_MODEL_PATH,
                                                        it,
                                                    ).apply()
                                                },
                                                modifier = Modifier
                                                    .fillMaxWidth()
                                                    .testTag(if (e2bModelChoice == E2bModelChoice.TRAINED_E2B_PREVIOUS_R64)
                                                        "trained_e2b_previous_r64_model_path" else "trained_e2b_w4_model_path"),
                                                label = {
                                                    Text(if (e2bModelChoice == E2bModelChoice.TRAINED_E2B_PREVIOUS_R64)
                                                        "Previous R64 prepared FP16 .litertlm model path"
                                                    else "Original trained .litertlm model path")
                                                },
                                                singleLine = true,
                                            )
                                            if (trainedGpuPrecision ==
                                                InferenceBackendSettings.TrainedE2bGpuPrecision.FP16_CORRECTED
                                            ) {
                                                Text(
                                                    "Prepared FP16 package: ${trainedModelSelection.modelPath}",
                                                    style = MaterialTheme.typography.bodySmall,
                                                )
                                            }
                                            Text(
                                                trainedModelReadiness.message,
                                                style = MaterialTheme.typography.bodySmall,
                                                color = if (trainedModelReadiness.usable) {
                                                    MaterialTheme.colorScheme.onSurface
                                                } else {
                                                    MaterialTheme.colorScheme.error
                                                },
                                                modifier = Modifier.testTag(
                                                    if (e2bModelChoice == E2bModelChoice.TRAINED_E2B_PREVIOUS_R64)
                                                        "trained_e2b_previous_r64_model_readiness"
                                                    else "trained_e2b_w4_model_readiness"),
                                            )
                                            Text(
                                                if (e2bModelChoice == E2bModelChoice.TRAINED_E2B_PREVIOUS_R64)
                                                    "Select FP16 (corrected). Place the prepared model and its .fp16.json " +
                                                        "manifest at the path above; FP32 needs the original export."
                                                else "Place the original exported model at the path above. " +
                                                    "The corrected FP16 package and its .fp16.json manifest belong beside it.",
                                                style = MaterialTheme.typography.bodySmall,
                                            )
                                            OutlinedButton(
                                                onClick = { trainedModelCheckRevision += 1 },
                                                enabled = !working,
                                                modifier = Modifier.testTag(
                                                    if (e2bModelChoice == E2bModelChoice.TRAINED_E2B_PREVIOUS_R64)
                                                        "trained_e2b_previous_r64_check_model"
                                                    else "trained_e2b_w4_check_model"),
                                            ) { Text("Check model") }
                                        }
                                    }
                                }
                            }
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                            ) {
                                Button(
                                    enabled = actionAvailability.convertEnabled,
                                    modifier = Modifier
                                        .weight(1f)
                                        .testTag("convert_render_button"),
                                    onClick = {
                                        // Compose can deliver a second tap before the disabled state recomposes.
                                        if (working) return@Button
                                        val e2bModelChoiceForRun = e2bModelChoice
                                        if (structuredInput) {
                                            screen.generate(
                                                source = source,
                                                e2bModelChoiceForRun = e2bModelChoiceForRun,
                                                modelPathForRun = "",
                                                metricsForRun = tokenMetricsEnabled,
                                                mtpForRun = false,
                                                streamingRenderingForRun = streamingUiEnabled,
                                            )
                                            return@Button
                                        }
                                        val trainedSelectionForRun = if (
                                            e2bModelChoiceForRun.isTrainedE2b
                                        ) selectTrainedE2bModel(
                                            if (e2bModelChoiceForRun == E2bModelChoice.TRAINED_E2B_PREVIOUS_R64)
                                                previousTrainedModelPath else trainedModelPath,
                                            trainedGpuPrecision,
                                        ) else null
                                        val modelPathForRun = if (
                                            e2bModelChoiceForRun == E2bModelChoice.OFFICIAL_E2B &&
                                            gemmaModelSource == GemmaModelSource.MANAGED_DOWNLOAD
                                        ) {
                                            managedReadyFile?.absolutePath ?: run {
                                                status = "Download and verify the Gemma model first."
                                                return@Button
                                            }
                                        } else if (
                                            e2bModelChoiceForRun.isTrainedE2b
                                        ) {
                                            if (trainedSelectionForRun?.readiness?.usable != true) {
                                                status = trainedSelectionForRun?.readiness?.message
                                                    ?: "Trained model is not ready."
                                                return@Button
                                            }
                                            trainedSelectionForRun.modelPath
                                        } else if (e2bModelChoiceForRun == E2bModelChoice.TRAINED_GEMMA3_270M) {
                                            val readiness = if (useHexagon) hexagonModelReadiness(ggufFile)
                                                else gemma270ModelReadiness(gemma270ModelPath)
                                            if (!readiness.usable) {
                                                status = readiness.message
                                                return@Button
                                            }
                                            if (useHexagon) ggufFile.absolutePath else gemma270ModelPath.trim()
                                        } else {
                                            officialModelPath
                                        }
                                        screen.generate(
                                            source = source,
                                            e2bModelChoiceForRun = e2bModelChoiceForRun,
                                            modelPathForRun = modelPathForRun,
                                            metricsForRun = tokenMetricsEnabled,
                                            mtpForRun = mtpEnabled && (
                                                e2bModelChoiceForRun == E2bModelChoice.OFFICIAL_E2B ||
                                                    trainedSelectionForRun?.mtpSupported == true
                                                ),
                                            gpuPrecisionForRun = trainedSelectionForRun?.gpuPrecision ?:
                                                com.samsung.genuicraft.sdk.provider.Gemma4GpuPrecision.FP32,
                                            streamingRenderingForRun = streamingUiEnabled,
                                            gemma270AcceleratorForRun = gemma270Accelerator,
                                        )
                                    },
                                ) { Text(if (structuredInput) "Show place cards" else "Generate UI") }
                                OutlinedButton(
                                    enabled = actionAvailability.renderEnabled,
                                    modifier = Modifier
                                        .weight(1f)
                                        .testTag("render_a2ui_button"),
                                    onClick = {
                                    generationMetrics = null
                                    runCatching { GenUiCompiler.compile(source) }
                                        .onSuccess { showDocument(it, "Renderer only · no model call") }
                                        .onFailure { status = "Invalid A2UI: ${it.message}" }
                                    },
                                ) { Text("Render A2UI") }
                            }
                        }
                        key(screen.workspaceRevision) {
                            SdkGenerationWorkspace(
                                trace = generationTrace,
                                document = document,
                                snapshot = screen.renderSnapshot,
                                streamingViewMode = streamingViewMode,
                                onStreamingViewModeChange = selectStreamingViewMode,
                                modifier = Modifier.fillMaxWidth(),
                                hostOwnsVerticalScroll = true,
                                metrics = {
                                    if (tokenMetricsEnabled) {
                                        generationMetrics?.let { metrics -> GenerationMetricsPanel(metrics) }
                                    }
                                },
                                onSnapshotPresented = screen::onSnapshotPresented,
                                onAction = { action ->
                                    val handler = onSdkAction
                                    if (handler != null) handler(action)
                                    else if (action.name == "openUrl") {
                                        val uri = Uri.parse(action.parameters["url"].orEmpty())
                                        val intentAction = when (uri.scheme?.lowercase(java.util.Locale.ROOT)) {
                                            "http", "https" -> Intent.ACTION_VIEW
                                            "tel" -> Intent.ACTION_DIAL
                                            else -> null
                                        }
                                        if (intentAction != null) runCatching { startActivity(Intent(intentAction, uri)) }
                                    }
                                },
                            )
                        }
                    }
                }
                if (settingsVisible) {
                    AlertDialog(
                        onDismissRequest = { settingsVisible = false },
                        title = { Text("Demo settings") },
                        text = {
                            Column(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .heightIn(max = 520.dp)
                                    .verticalScroll(rememberScrollState()),
                                verticalArrangement = Arrangement.spacedBy(12.dp),
                            ) {
                                Row(verticalAlignment = Alignment.CenterVertically) {
                                    Column(Modifier.weight(1f)) {
                                        Text("Generate live previews", style = MaterialTheme.typography.titleSmall)
                                        Text(
                                            "Prepare native preview updates during generation. " +
                                                "Turning this off waits for the final UI.",
                                            style = MaterialTheme.typography.bodySmall,
                                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                                        )
                                    }
                                    Switch(
                                        checked = streamingUiEnabled,
                                        onCheckedChange = { enabled ->
                                            streamingUiEnabled = enabled
                                            preferences.edit().putBoolean(PREFERENCE_STREAMING_UI_ENABLED, enabled).apply()
                                        },
                                        enabled = !working,
                                        modifier = Modifier.testTag("sdk_streaming_ui_switch")
                                            .semantics { contentDescription = "Stream native UI" },
                                    )
                                }
                                HorizontalDivider()
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    verticalAlignment = Alignment.CenterVertically,
                                ) {
                                    Column(Modifier.weight(1f)) {
                                        Text("Performance metrics", style = MaterialTheme.typography.titleSmall)
                                        Text(
                                            "Show token counts and timing after each run.",
                                            style = MaterialTheme.typography.bodySmall,
                                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                                        )
                                    }
                                    Switch(
                                        checked = tokenMetricsEnabled,
                                        onCheckedChange = { enabled ->
                                            tokenMetricsEnabled = enabled
                                            generationMetrics = null
                                            preferences.edit()
                                                .putBoolean(PREFERENCE_TOKEN_METRICS_ENABLED, enabled)
                                                .apply()
                                        },
                                        enabled = !working,
                                        modifier = Modifier.testTag(TOKEN_METRICS_SWITCH_TEST_TAG)
                                            .semantics { contentDescription = "Performance metrics" },
                                    )
                                }
                                HorizontalDivider()
                                Row(verticalAlignment = Alignment.CenterVertically) {
                                    Column(Modifier.weight(1f)) {
                                        Text("MTP acceleration", style = MaterialTheme.typography.titleSmall)
                                        Text(
                                            if (e2bModelChoice.supportsMtp) "Uses a bundled drafter on supported Gemma models."
                                                else "Gemma 270M has no drafter. MTP is disabled for this model.",
                                            style = MaterialTheme.typography.bodySmall,
                                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                                        )
                                    }
                                    Switch(
                                        checked = mtpEnabled && e2bModelChoice.supportsMtp,
                                        onCheckedChange = { enabled ->
                                            mtpEnabled = enabled
                                            preferences.edit().putBoolean(PREFERENCE_E2B_MTP_ENABLED, enabled).apply()
                                        },
                                        enabled = !working && e2bModelChoice.supportsMtp,
                                        modifier = Modifier.testTag("e2b_mtp_switch")
                                            .semantics { contentDescription = "MTP drafter" },
                                    )
                                }
                                Text(
                                    "Applies on the next run. Turn it off for older packages without a drafter.",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                                if (e2bModelChoice.isTrainedE2b &&
                                    trainedGpuPrecision ==
                                        InferenceBackendSettings.TrainedE2bGpuPrecision.FP16_CORRECTED &&
                                    !trainedModelSelection.mtpSupported
                                ) {
                                    Text(
                                        "MTP runs with FP16 only when the prepared manifest confirms a corrected drafter.",
                                        style = MaterialTheme.typography.bodySmall,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    )
                                }
                                lastRuntime?.let {
                                    HorizontalDivider()
                                    Text("Last runtime", style = MaterialTheme.typography.labelLarge)
                                    Text(it, style = MaterialTheme.typography.bodySmall)
                                }
                            }
                        },
                        confirmButton = {
                            TextButton(onClick = { settingsVisible = false }) { Text("Done") }
                        },
                    )
                }
            }
        }
    }


}

@Composable
private fun ManagedModelDownloadPanel(
    state: SdkGemmaModelDownload.State,
    modelFile: java.io.File,
    enabled: Boolean,
    onStart: () -> Unit,
    onCancel: () -> Unit,
) {
    Column(
        modifier = Modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Text("Official Gemma 4 E2B · about 2.59 GB", style = MaterialTheme.typography.bodyMedium)
        when (state) {
            SdkGemmaModelDownload.State.Idle -> {
                Text("Not downloaded", style = MaterialTheme.typography.bodySmall)
                Button(
                    onClick = onStart,
                    enabled = enabled,
                    modifier = Modifier.testTag("gemma_download_action"),
                ) { Text("Download model") }
            }
            is SdkGemmaModelDownload.State.Downloading -> {
                val hasTotal = state.totalBytes > 0L
                val progress = if (hasTotal) {
                    (state.downloadedBytes.toDouble() / state.totalBytes.toDouble())
                        .coerceIn(0.0, 1.0)
                } else {
                    null
                }
                if (progress != null) {
                    LinearProgressIndicator(
                        progress = { progress.toFloat() },
                        modifier = Modifier.fillMaxWidth(),
                    )
                } else {
                    LinearProgressIndicator(Modifier.fillMaxWidth())
                }
                val progressText = if (hasTotal) {
                    val percent = (progress!! * 100.0).toInt()
                    "$percent% · ${formatDownloadBytes(state.downloadedBytes)} / " +
                        formatDownloadBytes(state.totalBytes)
                } else {
                    formatDownloadBytes(state.downloadedBytes)
                }
                Text(
                    if (state.paused) "Paused · $progressText" else "Downloading · $progressText",
                    style = MaterialTheme.typography.bodySmall,
                )
                OutlinedButton(
                    onClick = onCancel,
                    enabled = enabled,
                    modifier = Modifier.testTag("gemma_download_cancel"),
                ) { Text("Cancel download") }
            }
            SdkGemmaModelDownload.State.Verifying -> {
                LinearProgressIndicator(Modifier.fillMaxWidth())
                Text("Verifying downloaded model…", style = MaterialTheme.typography.bodySmall)
                OutlinedButton(
                    onClick = onCancel,
                    enabled = enabled,
                    modifier = Modifier.testTag("gemma_download_cancel"),
                ) { Text("Cancel") }
            }
            is SdkGemmaModelDownload.State.Ready -> {
                Text("Ready · verified", style = MaterialTheme.typography.bodyMedium)
                Text("Saved on this device · available offline", style = MaterialTheme.typography.bodySmall)
            }
            is SdkGemmaModelDownload.State.Error -> {
                Text(
                    "Download failed: ${state.message}",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.error,
                )
                Button(
                    onClick = onStart,
                    enabled = enabled,
                    modifier = Modifier.testTag("gemma_download_action"),
                ) { Text("Retry download") }
            }
        }
        if (state !is SdkGemmaModelDownload.State.Ready) {
            Text("Download once to use the model offline.", style = MaterialTheme.typography.bodySmall)
        }
    }
}

@Composable
private fun GenerationMetricsPanel(metrics: GenerationMetricsUiState) {
    var detailsExpanded by rememberSaveable(metrics) { mutableStateOf(false) }
    val nativeDecodeRate = metrics.weightedNativeDecodeTokensPerSecond
    val summaryRate = if (nativeDecodeRate != null) {
        "Native decode: ${formatTokensPerSecond(nativeDecodeRate)}"
    } else {
        "Request average: ${formatTokensPerSecond(metrics.requestAverageTokensPerSecond)}"
    }
    val drafterSummary = metrics.drafterAcceptanceSummary()
    Surface(
        modifier = Modifier
            .fillMaxWidth()
            .testTag(GENERATION_METRICS_PANEL_TEST_TAG),
        shape = MaterialTheme.shapes.medium,
        color = MaterialTheme.colorScheme.surfaceVariant,
    ) {
        Column(
            modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(Modifier.weight(1f)) {
                    Text("Performance", style = MaterialTheme.typography.titleSmall)
                    Text(
                        "${formatElapsedMillis(metrics.conversionElapsedMs)} · $summaryRate",
                        style = MaterialTheme.typography.bodySmall,
                    )
                }
                TextButton(onClick = { detailsExpanded = !detailsExpanded }) {
                    Text(if (detailsExpanded) "Hide details" else "Details")
                }
            }
            Text(
                "${formatTokenCount(metrics.totalInputTokens)} in · " +
                    "${formatTokenCount(metrics.totalOutputTokens)} out · " +
                    "${metrics.reportedAttempts} attempt(s)",
                style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            drafterSummary?.let { summary ->
                Text(
                    summary,
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.primary,
                )
            }
            if (detailsExpanded) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth(),
                    verticalArrangement = Arrangement.spacedBy(5.dp),
                ) {
                    Text("Conversion time breakdown", style = MaterialTheme.typography.labelLarge)
                    MetricBreakdownRow(
                        "Complete conversion",
                        formatElapsedMillis(metrics.conversionElapsedMs),
                        emphasized = true,
                    )
                    MetricBreakdownRow(
                        "Provider call wall",
                        formatElapsedNanos(metrics.totalProviderCallElapsedNanos),
                    )
                    MetricBreakdownRow(
                        "  Engine initialization",
                        formatElapsedNanos(metrics.totalEngineInitializationNanos),
                    )
                    MetricBreakdownRow(
                        "  Prompt prefill",
                        formatElapsedNanos(metrics.totalPrefillElapsedNanos),
                    )
                    MetricBreakdownRow(
                        "  Native decode",
                        formatElapsedNanos(metrics.totalDecodeElapsedNanos),
                    )
                    MetricBreakdownRow(
                        "  Runtime/callback overhead",
                        formatElapsedNanos(metrics.totalProviderResidualNanos),
                    )
                    MetricBreakdownRow(
                        "Validation + recovery",
                        formatElapsedNanos(metrics.validationAndRecoveryElapsedNanos),
                    )
                    Text(
                        "The indented provider parts plus validation/recovery reconcile to the " +
                            "conversion wall time; rounding can differ by a few milliseconds.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    HorizontalDivider(Modifier.padding(vertical = 3.dp))
                    if (metrics.attempts.size != metrics.reportedAttempts) {
                        Text(
                            "Metrics returned for ${metrics.attempts.size} of " +
                                "${metrics.reportedAttempts} attempts.",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    metrics.attempts.forEachIndexed { index, attempt ->
                        if (index > 0) HorizontalDivider(Modifier.padding(vertical = 3.dp))
                        Column(
                            modifier = Modifier.testTag(
                                "$GENERATION_METRICS_ATTEMPT_TEST_TAG_PREFIX${index + 1}"
                            ),
                            verticalArrangement = Arrangement.spacedBy(2.dp),
                        ) {
                            Text("Attempt ${index + 1}", style = MaterialTheme.typography.labelLarge)
                            Text(
                                "Actual tokens · input: ${formatTokenCount(attempt.inputTokens)} " +
                                    "· output: ${formatTokenCount(attempt.outputTokens)}",
                                style = MaterialTheme.typography.bodySmall,
                            )
                            Text(
                                "Prefill: ${formatElapsedNanos(attempt.nativePrefillElapsedNanos)} " +
                                    "· ${formatTokensPerSecond(attempt.nativePrefillTokensPerSecond)}",
                                style = MaterialTheme.typography.bodySmall,
                            )
                            Text(
                                "Decode: ${formatElapsedNanos(attempt.nativeDecodeElapsedNanos)} " +
                                    "· ${formatTokensPerSecond(attempt.nativeDecodeTokensPerSecond)}",
                                style = MaterialTheme.typography.bodySmall,
                            )
                            Text(
                                "Provider wall: ${formatElapsedNanos(attempt.providerCallElapsedNanos)} " +
                                    "· request average: " +
                                    formatTokensPerSecond(attempt.requestAverageTokensPerSecond),
                                style = MaterialTheme.typography.bodySmall,
                            )
                            Text(
                                "Time to first token: " +
                                    formatElapsedNanos(attempt.nativeTimeToFirstTokenNanos) +
                                    " (overlaps initialization/prefill)",
                                style = MaterialTheme.typography.bodySmall,
                            )
                            Text(
                                "LiteRT init phase sum: " +
                                    formatElapsedNanos(attempt.nativeInitializationPhaseNanos) +
                                    " (diagnostic; phases may overlap)",
                                style = MaterialTheme.typography.bodySmall,
                            )
                            attempt.resources?.let { resources ->
                                Text("Resource observations", style = MaterialTheme.typography.labelMedium)
                                resources.toUiLines().forEach { line ->
                                    Text(line, style = MaterialTheme.typography.bodySmall)
                                }
                            }
                        }
                    }
                    if (metrics.attempts.any { it.resources != null }) {
                        Text(
                            "Clock, memory, and thermal readings describe the request; they do not prove throttling.",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    Text(
                        metrics.drafterAcceptanceDetail(),
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Text(
                        "Prefill/decode rates and time to first token come from the selected runtime when available. Durations are token count " +
                            "divided by the matching native rate. When available, acceptance comes " +
                            "from LiteRT's engine counter after engine retirement.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }
    }
}

@Composable
private fun MetricBreakdownRow(label: String, value: String, emphasized: Boolean = false) {
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
        Text(
            label,
            modifier = Modifier.weight(1f),
            style = if (emphasized) MaterialTheme.typography.labelLarge
                else MaterialTheme.typography.bodySmall,
        )
        Text(
            value,
            style = if (emphasized) MaterialTheme.typography.labelLarge
                else MaterialTheme.typography.bodySmall,
        )
    }
}
