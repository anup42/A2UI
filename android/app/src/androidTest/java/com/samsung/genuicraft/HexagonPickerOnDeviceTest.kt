package com.samsung.genuicraft

import android.content.Context
import android.os.Build
import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.assertIsSelected
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.lifecycle.ViewModelProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class HexagonPickerOnDeviceTest {
    @get:Rule val compose = createAndroidComposeRule<GenUiSdkDemoActivity>()

    @Test fun weatherThroughPickerThenSwitchBackToLiteRt() {
        val context = compose.activity.applicationContext
        assumeTrue(Build.VERSION.SDK_INT >= 31 && Build.SOC_MODEL.equals("SM8850", ignoreCase = true))
        assumeTrue(hexagonModelReadiness(hexagonModelFile(context)).usable)
        val prefs = context.getSharedPreferences("genuicraft_sdk_demo", Context.MODE_PRIVATE)
        val choiceBefore = prefs.getString(PREFERENCE_E2B_MODEL_CHOICE, null)
        val acceleratorBefore = prefs.getString(PREFERENCE_GEMMA270_ACCELERATOR, null)
        val liteRtPath = prefs.getString(PREFERENCE_GEMMA270_MODEL_PATH, null)
        fun click(text: String) = compose.onNodeWithText(text).performScrollTo().performClick()
        fun select(tag: String) = compose.onNodeWithTag(tag).performScrollTo().performClick().assertIsSelected()
        try {
            select("gemma270_model_trained")
            click("Model setup")
            select("gemma270_accelerator_HEXAGON")
            compose.activityRule.scenario.recreate()
            compose.onNodeWithTag("gemma270_accelerator_HEXAGON").assertIsSelected()
            compose.onNodeWithText("Generate UI").assertIsEnabled().performScrollTo().performClick()
            val screen = compose.runOnIdle { ViewModelProvider(compose.activity)[GenUiSdkDemoViewModel::class.java] }
            compose.waitUntil(timeoutMillis = 180_000) {
                !screen.working && screen.generationTrace.phase in setOf(SdkGenerationPhase.COMPLETE, SdkGenerationPhase.FAILED)
            }
            compose.runOnIdle {
                assertEquals(screen.generationTrace.error, SdkGenerationPhase.COMPLETE, screen.generationTrace.phase)
                assertEquals("llama.cpp · Hexagon NPU · Q8_0", screen.lastRuntime)
                assertTrue(screen.lastHexagonCompletion!!.outputTokens > 0)
                assertNotNull(screen.document)
            }
            click("Edit input")
            select("gemma270_accelerator_CPU")
            assertEquals("CPU", prefs.getString(PREFERENCE_GEMMA270_ACCELERATOR, null))
            assertEquals(liteRtPath, prefs.getString(PREFERENCE_GEMMA270_MODEL_PATH, null))
            compose.onNodeWithTag("gemma270_model_path").assertExists()
        } finally {
            prefs.edit().putString(PREFERENCE_E2B_MODEL_CHOICE, choiceBefore)
                .putString(PREFERENCE_GEMMA270_ACCELERATOR, acceleratorBefore).commit()
        }
    }
}
