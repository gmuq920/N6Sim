package com.michael.n6sim

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureRequest
import android.os.Build
import android.os.Bundle
import android.os.PerformanceHintManager
import android.os.Process
import android.os.SystemClock
import android.util.Range
import android.util.Size
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.annotation.OptIn
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import com.michael.n6sim.ui.theme.N6SimTheme
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.math.max
import kotlin.math.min
import androidx.compose.ui.geometry.Size as GSize

data class UiStats(
    val label: String = "—",
    val score: Float = 0f,
    val convMs: Double = 0.0,
    val preMs: Double = 0.0,
    val inferMs: Double = 0.0,
    val phoneMs: Double = 0.0,
    val emulatedMs: Double = 0.0,
    val postMs: Double = 0.0,
    val fps: Double = 0.0,
    val error: String? = null,
    val rawFps: Double = 0.0,
    val resolution: String = "",
    val fpsRanges: String = "",
)

/** Boxes for one frame + the upright size of the frame they came from. */
data class BoxFrame(
    val dets: List<Detection> = emptyList(),
    val frameW: Int = 0,
    val frameH: Int = 0,
)

class MainActivity : ComponentActivity() {

    private val profile = Profiles.STM32N6
    private val modelKeys = profile.models.keys.toList()
    private var modelIndex by mutableStateOf(0)
    private val currentSpec: ModelSpec get() = profile.models.getValue(modelKeys[modelIndex])

    @Volatile private var emulator: N6Emulator? = null
    private lateinit var analysisExecutor: ExecutorService
    private var stats by mutableStateOf(UiStats())
    private var boxes by mutableStateOf(BoxFrame())
    private var threads by mutableStateOf(1)
    private var threshold by mutableStateOf(Profiles.STM32N6.models.values.first().scoreThreshold)
    private var hint: PerformanceHintManager.Session? = null
    private var hintTried = false

    // Rule 3: frame-rate cap (15% tolerance for timestamp jitter)
    private val minFrameIntervalNs = (1_000_000_000L / profile.cameraMaxFps) * 85 / 100
    private var lastFrameNs = 0L
    private var fpsWindowStart = 0L
    private var fpsCount = 0
    private var currentFps = 0.0

    // Diagnostics: frames the camera really delivers (before our limiter)
    private var rawWindowStart = 0L
    private var rawCount = 0
    private var rawFps = 0.0
    private var resolution = ""
    @Volatile private var fpsRanges = ""

    // Smoothed timings (exponential moving average) + throttled panel refresh
    private val alpha = 0.1
    private var avgConv = 0.0
    private var avgPre = 0.0
    private var avgInfer = 0.0
    private var avgPhone = 0.0
    private var avgEmu = 0.0
    private var avgPost = 0.0
    private var lastUiNs = 0L
    private fun ema(old: Double, x: Double) = if (old == 0.0) x else old + alpha * (x - old)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        analysisExecutor = Executors.newSingleThreadExecutor()
        rebuildEmulator()

        setContent {
            N6SimTheme {
                var granted by remember {
                    mutableStateOf(
                        ContextCompat.checkSelfPermission(
                            this@MainActivity, Manifest.permission.CAMERA
                        ) == PackageManager.PERMISSION_GRANTED
                    )
                }
                val launcher = rememberLauncherForActivityResult(
                    ActivityResultContracts.RequestPermission()
                ) { granted = it }
                LaunchedEffect(Unit) {
                    if (!granted) launcher.launch(Manifest.permission.CAMERA)
                }
                if (granted) {
                    CameraScreen()
                } else {
                    Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                        Text("Camera permission required")
                    }
                }
            }
        }
    }

    @Composable
    private fun CameraScreen() {
        Box(Modifier.fillMaxSize()) {
            AndroidView(
                modifier = Modifier.fillMaxSize(),
                factory = { ctx ->
                    PreviewView(ctx).also {
                        it.scaleType = PreviewView.ScaleType.FILL_CENTER
                        startCamera(it)
                    }
                },
            )
            DetectionOverlay(boxes, Modifier.fillMaxSize())
            Column(
                Modifier
                    .align(Alignment.TopCenter)
                    .statusBarsPadding()
                    .padding(top = 8.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
            ) {
                TopButton("Model: ${currentSpec.name}  (tap to switch)") { cycleModel() }
                if (currentSpec.task == Task.DETECT) {
                    Row(Modifier.padding(top = 6.dp)) {
                        TopButton("  −  ") { changeThreshold(-0.05f) }
                        TopButton("Threshold %.2f".format(threshold)) {}
                        TopButton("  +  ") { changeThreshold(+0.05f) }
                    }
                }
            }
            StatsPanel(
                stats, profile, currentSpec, threads,
                onTap = { cycleThreads() },
                modifier = Modifier.align(Alignment.BottomCenter),
            )
        }
    }

    /** (Re)create the emulator on the analysis thread with the current model/threads. */
    private fun rebuildEmulator() {
        val spec = currentSpec
        val t = threads
        val th = threshold
        analysisExecutor.execute {
            emulator?.close()
            emulator = try {
                N6Emulator(this, profile, spec, t).also { it.scoreThreshold = th }
            } catch (e: Exception) {
                runOnUiThread { stats = UiStats(error = "Load failed: ${e.message}") }
                null
            }
            avgConv = 0.0; avgPre = 0.0; avgInfer = 0.0
            avgPhone = 0.0; avgEmu = 0.0; avgPost = 0.0
            if (Build.VERSION.SDK_INT >= 31) {
                hint?.updateTargetWorkDuration((spec.latencyMs * 0.5 * 1e6).toLong())
            }
            runOnUiThread { boxes = BoxFrame() }
        }
    }

    private fun cycleModel() {
        modelIndex = (modelIndex + 1) % modelKeys.size
        threshold = currentSpec.scoreThreshold
        rebuildEmulator()
    }

    private fun changeThreshold(delta: Float) {
        threshold = (threshold + delta).coerceIn(0.3f, 0.95f)
        emulator?.scoreThreshold = threshold
    }

    /** Tap the panel: 1 -> 2 -> 4 threads. */
    private fun cycleThreads() {
        threads = when (threads) { 1 -> 2; 2 -> 4; else -> 1 }
        rebuildEmulator()
    }

    /** Tell Android this thread has a deadline every frame, so it doesn't downclock. */
    private fun ensureHintSession(spec: ModelSpec) {
        if (hintTried) return
        hintTried = true
        if (Build.VERSION.SDK_INT >= 31) {
            val phm = getSystemService(PerformanceHintManager::class.java) ?: return
            val targetNs = (spec.latencyMs * 0.5 * 1e6).toLong()
            hint = phm.createHintSession(intArrayOf(Process.myTid()), targetNs)
        }
    }

    @OptIn(ExperimentalCamera2Interop::class)
    private fun startCamera(previewView: PreviewView) {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            val provider = future.get()
            // Lock the camera to a fixed frame rate (phones often drop to ~20 fps indoors)
            val fps = Range(profile.cameraMaxFps, profile.cameraMaxFps)

            // Preview and analysis both 4:3, so boxes line up with what's on screen
            val previewBuilder = Preview.Builder()
                .setResolutionSelector(
                    ResolutionSelector.Builder()
                        .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                        .build()
                )
            Camera2Interop.Extender(previewBuilder)
                .setCaptureRequestOption(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, fps)
            val preview = previewBuilder.build()
            preview.setSurfaceProvider(previewView.surfaceProvider)

            val analysisBuilder = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                // Ask for small frames: the model only needs 224-256 px
                .setResolutionSelector(
                    ResolutionSelector.Builder()
                        .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                        .setResolutionStrategy(
                            ResolutionStrategy(
                                Size(640, 480),
                                ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER
                            )
                        )
                        .build()
                )
            Camera2Interop.Extender(analysisBuilder)
                .setCaptureRequestOption(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, fps)
            val analysis = analysisBuilder.build()
            analysis.setAnalyzer(analysisExecutor) { image -> analyze(image) }

            provider.unbindAll()
            val camera = provider.bindToLifecycle(
                this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis
            )
            val ranges = Camera2CameraInfo.from(camera.cameraInfo)
                .getCameraCharacteristic(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
            fpsRanges = ranges?.joinToString(" ") { "[${it.lower},${it.upper}]" } ?: "?"
        }, ContextCompat.getMainExecutor(this))
    }

    private fun analyze(image: ImageProxy) {
        image.use {
            val emu = emulator ?: return
            ensureHintSession(emu.spec)
            val now = SystemClock.elapsedRealtimeNanos()

            rawCount++
            if (rawWindowStart == 0L) rawWindowStart = now
            if (now - rawWindowStart >= 1_000_000_000L) {
                rawFps = rawCount * 1e9 / (now - rawWindowStart)
                rawCount = 0
                rawWindowStart = now
            }
            resolution = "${image.width}x${image.height}"
            val rot = image.imageInfo.rotationDegrees
            val frameW = if (rot % 180 == 0) image.width else image.height
            val frameH = if (rot % 180 == 0) image.height else image.width

            // Rule 3: drop frames the board's camera pipeline couldn't deliver.
            // Use the sensor capture timestamp (steady), not arrival time (jittery).
            val captureNs = image.imageInfo.timestamp
            if (captureNs - lastFrameNs < minFrameIntervalNs) return
            lastFrameNs = captureNs

            val c0 = SystemClock.elapsedRealtimeNanos()
            val input = toModelInput(image, emu.spec.inputSize)
            val convMs = (SystemClock.elapsedRealtimeNanos() - c0) / 1e6
            val r = emu.run(input)
            if (Build.VERSION.SDK_INT >= 31) {
                hint?.reportActualWorkDuration(maxOf(1L, (r.phoneMs * 1e6).toLong()))
            }

            fpsCount++
            if (fpsWindowStart == 0L) fpsWindowStart = now
            val elapsed = now - fpsWindowStart
            if (elapsed >= 1_000_000_000L) {
                currentFps = fpsCount * 1e9 / elapsed
                fpsCount = 0
                fpsWindowStart = now
            }

            avgConv = ema(avgConv, convMs)
            avgPre = ema(avgPre, r.preMs)
            avgInfer = ema(avgInfer, r.inferMs)
            avgPhone = ema(avgPhone, r.phoneMs)
            avgEmu = ema(avgEmu, r.emulatedMs)
            avgPost = ema(avgPost, r.postMs)

            // Boxes every frame; the text panel 4 times a second
            val bf = BoxFrame(r.detections, frameW, frameH)
            var ui: UiStats? = null
            if (now - lastUiNs >= 250_000_000L) {
                lastUiNs = now
                ui = UiStats(
                    label = r.label, score = r.score,
                    convMs = avgConv, preMs = avgPre, inferMs = avgInfer,
                    phoneMs = avgPhone, emulatedMs = avgEmu, postMs = avgPost,
                    fps = currentFps,
                    rawFps = rawFps, resolution = resolution, fpsRanges = fpsRanges,
                )
            }
            val uiFinal = ui
            runOnUiThread {
                boxes = bf
                if (uiFinal != null) stats = uiFinal
            }
        }
    }

    /** Center-crop, scale and rotate in one step, straight to model input size. */
    private fun toModelInput(image: ImageProxy, size: Int): Bitmap {
        val src = image.toBitmap()
        val side = minOf(src.width, src.height)
        val k = size.toFloat() / side
        val m = Matrix().apply {
            postScale(k, k)
            postRotate(image.imageInfo.rotationDegrees.toFloat())
        }
        val out = Bitmap.createBitmap(
            src, (src.width - side) / 2, (src.height - side) / 2, side, side, m, true
        )
        // Rounding can leave it 1px off; fix so the model always gets size x size
        return if (out.width == size && out.height == size) out
        else Bitmap.createScaledBitmap(out, size, size, true)
    }

    override fun onDestroy() {
        super.onDestroy()
        analysisExecutor.execute { emulator?.close() }
        analysisExecutor.shutdown()
    }
}

/**
 * Draws what the board sees (white square = the center crop fed to the model)
 * and the detected boxes. Mapping assumes PreviewView FILL_CENTER and a 4:3 preview.
 */
@Composable
fun DetectionOverlay(b: BoxFrame, modifier: Modifier = Modifier) {
    Canvas(modifier) {
        if (b.frameW == 0 || b.frameH == 0) return@Canvas
        val s = max(size.width / b.frameW, size.height / b.frameH)
        val ox = (size.width - b.frameW * s) / 2f
        val oy = (size.height - b.frameH * s) / 2f
        val side = min(b.frameW, b.frameH).toFloat()
        val cx0 = (b.frameW - side) / 2f
        val cy0 = (b.frameH - side) / 2f
        fun mapX(nx: Float) = ox + (cx0 + nx * side) * s
        fun mapY(ny: Float) = oy + (cy0 + ny * side) * s

        drawRect(
            color = Color.White.copy(alpha = 0.6f),
            topLeft = Offset(mapX(0f), mapY(0f)),
            size = GSize(side * s, side * s),
            style = Stroke(width = 2.dp.toPx()),
        )
        for (d in b.dets) {
            drawRect(
                color = Color.Green,
                topLeft = Offset(mapX(d.left), mapY(d.top)),
                size = GSize((d.right - d.left) * side * s, (d.bottom - d.top) * side * s),
                style = Stroke(width = 3.dp.toPx()),
            )
        }
    }
}

@Composable
private fun TopButton(text: String, onClick: () -> Unit) {
    Text(
        text,
        color = Color.White,
        fontSize = 14.sp,
        modifier = Modifier
            .padding(horizontal = 2.dp)
            .background(Color(0xCC000000))
            .clickable { onClick() }
            .padding(horizontal = 12.dp, vertical = 8.dp),
    )
}

@Composable
private fun Line(text: String, color: Color = Color.White) {
    Text(text, color = color, fontFamily = FontFamily.Monospace, fontSize = 14.sp)
}

@Composable
fun StatsPanel(
    s: UiStats,
    profile: DeviceProfile,
    spec: ModelSpec,
    threads: Int,
    onTap: () -> Unit,
    modifier: Modifier = Modifier,
) {
    Column(
        modifier
            .fillMaxWidth()
            .clickable { onTap() }
            .background(Color(0xCC000000))
            .navigationBarsPadding()
            .padding(16.dp)
    ) {
        if (s.error != null) {
            Line(s.error, Color.Red)
            return@Column
        }
        Text(
            "${s.label}  ${(s.score * 100).toInt()}%",
            color = Color.White, fontSize = 24.sp,
        )
        Spacer(Modifier.height(8.dp))
        Line("Emulating   ${profile.name}")
        Line("Board       %.2f ms (ST measured)".format(spec.latencyMs))
        Line("Frame conv  %.2f ms (excluded)".format(s.convMs))
        Line("Phone       %.2f ms".format(s.phoneMs))
        Line("  pre       %.2f ms".format(s.preMs))
        Line("  infer     %.2f ms".format(s.inferMs))
        Line("Emulated    %.2f ms".format(s.emulatedMs))
        Line("Post-proc   %.2f ms (board CPU, excluded)".format(s.postMs))
        Line("FPS         %.1f".format(s.fps))
        Line("Threads     $threads  (tap panel)")
        Line("Camera      %.1f fps  %s".format(s.rawFps, s.resolution), Color.Cyan)
        Line("RAM         %.0f / %d KiB".format(spec.activationRamKiB, profile.ramKiB))
        if (s.phoneMs > spec.latencyMs) {
            Line("⚠ Phone slower than board: latency not matched", Color.Yellow)
        }
    }
}
