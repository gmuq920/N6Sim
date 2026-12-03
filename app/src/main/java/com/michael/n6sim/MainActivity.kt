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
import androidx.annotation.OptIn
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import com.michael.n6sim.ui.theme.N6SimTheme
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

data class UiStats(
    val label: String = "—",
    val score: Float = 0f,
    val convMs: Double = 0.0,
    val preMs: Double = 0.0,
    val inferMs: Double = 0.0,
    val phoneMs: Double = 0.0,
    val emulatedMs: Double = 0.0,
    val fps: Double = 0.0,
    val error: String? = null,
    val rawFps: Double = 0.0,
    val resolution: String = "",
    val fpsRanges: String = "",
)

class MainActivity : ComponentActivity() {

    private val profile = Profiles.STM32N6
    private val spec = profile.models.getValue("mobilenetv2_a035_224")
    @Volatile private var emulator: N6Emulator? = null
    private var threads by mutableStateOf(1)
    private var hint: PerformanceHintManager.Session? = null
    private var hintTried = false
    private lateinit var analysisExecutor: ExecutorService
    private var stats by mutableStateOf(UiStats())

    // Rule 3: frame-rate cap
    // 15% tolerance: camera frames arrive with jitter, don't drop ones that are slightly early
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

    // Smoothed timings (exponential moving average) + throttled UI refresh
    private val alpha = 0.1
    private var avgConv = 0.0
    private var avgPre = 0.0
    private var avgInfer = 0.0
    private var avgPhone = 0.0
    private var avgEmu = 0.0
    private var lastUiNs = 0L
    private fun ema(old: Double, x: Double) = if (old == 0.0) x else old + alpha * (x - old)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        analysisExecutor = Executors.newSingleThreadExecutor()
        try {
            emulator = N6Emulator(this, profile, spec, threads)
        } catch (e: Exception) {
            stats = UiStats(error = "加载失败: ${e.message}")
        }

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
                        Text("需要相机权限")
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
                factory = { ctx -> PreviewView(ctx).also { startCamera(it) } },
            )
            StatsPanel(
                stats, profile, spec, threads,
                onTap = { cycleThreads() },
                modifier = Modifier.align(Alignment.BottomCenter),
            )
        }
    }

    /** Tap the panel: 1 -> 2 -> 4 threads. Rebuilt on the analysis thread. */
    private fun cycleThreads() {
        val next = when (threads) { 1 -> 2; 2 -> 4; else -> 1 }
        threads = next
        analysisExecutor.execute {
            emulator?.close()
            emulator = try {
                N6Emulator(this, profile, spec, next)
            } catch (e: Exception) {
                null
            }
            avgConv = 0.0; avgPre = 0.0; avgInfer = 0.0; avgPhone = 0.0; avgEmu = 0.0
        }
    }

    /** Tell Android this thread has a deadline every frame, so it doesn't downclock. */
    private fun ensureHintSession() {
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

            val previewBuilder = Preview.Builder()
            Camera2Interop.Extender(previewBuilder)
                .setCaptureRequestOption(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, fps)
            val preview = previewBuilder.build()
            preview.setSurfaceProvider(previewView.surfaceProvider)

            val analysisBuilder = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                // Ask for small frames: the model only needs 224x224
                .setResolutionSelector(
                    ResolutionSelector.Builder()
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
            ensureHintSession()
            val now = SystemClock.elapsedRealtimeNanos()

            rawCount++
            if (rawWindowStart == 0L) rawWindowStart = now
            if (now - rawWindowStart >= 1_000_000_000L) {
                rawFps = rawCount * 1e9 / (now - rawWindowStart)
                rawCount = 0
                rawWindowStart = now
            }
            resolution = "${image.width}x${image.height}"

            // Rule 3: drop frames the board's camera pipeline couldn't deliver.
            // Use the sensor capture timestamp (steady), not arrival time (jittery).
            val captureNs = image.imageInfo.timestamp
            if (captureNs - lastFrameNs < minFrameIntervalNs) return
            lastFrameNs = captureNs

            val c0 = SystemClock.elapsedRealtimeNanos()
            val input = toModelInput(image, spec.inputSize)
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

            // Refresh the screen 4 times a second, not every frame
            if (now - lastUiNs >= 250_000_000L) {
                lastUiNs = now
                val ui = UiStats(
                    r.label, r.score, avgConv, avgPre, avgInfer, avgPhone, avgEmu, currentFps,
                    rawFps = rawFps, resolution = resolution, fpsRanges = fpsRanges,
                )
                runOnUiThread { stats = ui }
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
        Line("模拟设备  ${profile.name}")
        Line("板子延迟  %.2f ms (ST 实测)".format(spec.latencyMs))
        Line("画面转换  %.2f ms (不计入)".format(s.convMs))
        Line("手机实际  %.2f ms".format(s.phoneMs))
        Line("  预处理  %.2f ms".format(s.preMs))
        Line("  推理    %.2f ms".format(s.inferMs))
        Line("用户感受  %.2f ms".format(s.emulatedMs))
        Line("帧率      %.1f fps".format(s.fps))
        Line("手机线程  $threads  (点面板切换)")
        Line("相机出帧  %.1f fps".format(s.rawFps), Color.Cyan)
        Line("分析分辨率 ${s.resolution}", Color.Cyan)
        Line("支持帧率  ${s.fpsRanges}", Color.Cyan)
        Line("(时间为滑动平均)", Color.Gray)
        Line("RAM      %.0f / %d KiB".format(spec.activationRamKiB, profile.ramKiB))
        if (s.phoneMs > spec.latencyMs) {
            Line("⚠ 手机比板子慢，这一帧延迟没对齐", Color.Yellow)
        }
    }
}
