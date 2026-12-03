package com.michael.n6sim

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min

/** Box in normalized coordinates (0..1) of the square model input. */
data class Detection(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val score: Float,
)

data class InferenceResult(
    val label: String,
    val score: Float,
    val detections: List<Detection>,
    val preMs: Double,      // phone: pixel copy into model input
    val inferMs: Double,    // phone: model inference only
    val phoneMs: Double,    // what the phone actually took (pre + infer)
    val emulatedMs: Double, // what the user experiences (padded to board latency)
    val postMs: Double,     // decoding / NMS (runs on the board's CPU, not padded)
)

/**
 * Runs the model on the phone CPU, but behaves like the board:
 *  Rule 1: refuse models that don't fit in the board's RAM
 *  Rule 2: never answer faster than the board would (latency padding)
 */
class N6Emulator(
    context: Context,
    val profile: DeviceProfile,
    val spec: ModelSpec,
    val threads: Int = 1,
) : AutoCloseable {

    private val interpreter: Interpreter
    private val labels: List<String>
    private val size = spec.inputSize
    private val input: ByteBuffer =
        ByteBuffer.allocateDirect(size * size * 3).order(ByteOrder.nativeOrder())
    private val pixels = IntArray(size * size)
    private val rgb = ByteArray(size * size * 3)
    private val outShapes: List<IntArray>
    private val outBufs: List<ByteBuffer>
    private val outMap = HashMap<Int, Any>()

    /** Adjustable at runtime from the UI (detection only). */
    @Volatile var scoreThreshold: Float = spec.scoreThreshold

    init {
        // Rule 1
        require(spec.activationRamKiB <= profile.ramKiB) {
            "Model needs ${spec.activationRamKiB} KiB RAM, ${profile.name} has ${profile.ramKiB} KiB"
        }
        val bytes = context.assets.open(spec.assetFile).use { it.readBytes() }
        val modelBuf = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder())
        modelBuf.put(bytes).rewind()
        interpreter = Interpreter(modelBuf, Interpreter.Options().setNumThreads(threads))
        labels = spec.labelsFile?.let { f ->
            context.assets.open(f).bufferedReader().readLines()
        } ?: emptyList()

        // All outputs of these models are float32
        outShapes = (0 until interpreter.outputTensorCount).map {
            interpreter.getOutputTensor(it).shape()
        }
        outBufs = outShapes.map { s ->
            ByteBuffer.allocateDirect(s.fold(1) { a, b -> a * b } * 4).order(ByteOrder.nativeOrder())
        }
        outBufs.forEachIndexed { i, b -> outMap[i] = b }
    }

    /** bitmap must already be size x size. */
    fun run(bitmap: Bitmap): InferenceResult {
        val start = SystemClock.elapsedRealtimeNanos()

        // Model input is uint8 RGB, raw pixel values (0-255).
        // Fill a plain array first, then copy once (per-byte ByteBuffer.put is very slow)
        bitmap.getPixels(pixels, 0, size, 0, 0, size, size)
        var j = 0
        for (p in pixels) {
            rgb[j++] = (p shr 16).toByte()
            rgb[j++] = (p shr 8).toByte()
            rgb[j++] = p.toByte()
        }
        input.rewind()
        input.put(rgb)
        input.rewind()
        for (b in outBufs) b.rewind()

        val t1 = SystemClock.elapsedRealtimeNanos()
        interpreter.runForMultipleInputsOutputs(arrayOf<Any>(input), outMap)
        val t2 = SystemClock.elapsedRealtimeNanos()

        val phoneMs = (t2 - start) / 1e6

        // Rule 2
        val waitMs = spec.latencyMs - phoneMs
        if (waitMs > 0) {
            val ms = waitMs.toLong()
            val ns = ((waitMs - ms) * 1e6).toInt()
            Thread.sleep(ms, ns)
        }
        val emulatedMs = (SystemClock.elapsedRealtimeNanos() - start) / 1e6

        // Post-processing: on the board this runs on the Cortex-M55, not the NPU,
        // and ST's latency numbers don't include it. Measured separately.
        val p0 = SystemClock.elapsedRealtimeNanos()
        var label = ""
        var score = 0f
        var dets = emptyList<Detection>()
        when (spec.task) {
            Task.CLASSIFY -> {
                outBufs[0].rewind()
                val fb = outBufs[0].asFloatBuffer()
                val n = outShapes[0][1]
                var best = 0
                for (i in 0 until n) if (fb.get(i) > fb.get(best)) best = i
                label = labels.getOrElse(best) { "class $best" }
                score = fb.get(best)
            }
            Task.DETECT -> {
                dets = decodeYoloX()
                label = "person × ${dets.size}"
                score = dets.maxOfOrNull { it.score } ?: 0f
            }
        }
        val postMs = (SystemClock.elapsedRealtimeNanos() - p0) / 1e6

        return InferenceResult(
            label = label,
            score = score,
            detections = dets,
            preMs = (t1 - start) / 1e6,
            inferMs = (t2 - t1) / 1e6,
            phoneMs = phoneMs,
            emulatedMs = emulatedMs,
            postMs = postMs,
        )
    }

    /**
     * Decoding as in ST's model zoo (st_yoloxn): 3 grids (stride 8/16/32),
     * each cell = [tx, ty, tw, th, obj, cls]. Default anchor 0.5 -> w = 0.5 * exp(tw).
     * One class, so score = sigmoid(obj).
     */
    private fun decodeYoloX(): List<Detection> {
        val th = scoreThreshold
        val logitTh = ln(th / (1 - th))
        val cands = ArrayList<Detection>()
        for (k in outBufs.indices) {
            val s = outShapes[k]
            val h = s[1]
            val w = s[2]
            val c = s[3]
            val anchors = c / 6
            outBufs[k].rewind()
            val fb = outBufs[k].asFloatBuffer()
            for (y in 0 until h) for (x in 0 until w) for (a in 0 until anchors) {
                val base = (y * w + x) * c + a * 6
                val obj = fb.get(base + 4)
                if (obj < logitTh) continue
                val cx = (sigmoid(fb.get(base)) + x) / w
                val cy = (sigmoid(fb.get(base + 1)) + y) / h
                val bw = exp(fb.get(base + 2)) * YOLOX_ANCHOR
                val bh = exp(fb.get(base + 3)) * YOLOX_ANCHOR
                if (bh < MIN_BOX_HEIGHT) continue  // tiny boxes are mostly false positives
                cands.add(
                    Detection(
                        (cx - bw / 2).coerceIn(0f, 1f),
                        (cy - bh / 2).coerceIn(0f, 1f),
                        (cx + bw / 2).coerceIn(0f, 1f),
                        (cy + bh / 2).coerceIn(0f, 1f),
                        sigmoid(obj),
                    )
                )
            }
        }
        return nms(cands, iouTh = 0.45f, containTh = 0.7f)
    }

    /**
     * Standard NMS, plus: drop a box if most of it (containTh) lies inside
     * a higher-scoring box. Removes duplicate boxes on the same person
     * coming from different grid scales.
     */
    private fun nms(cands: List<Detection>, iouTh: Float, containTh: Float): List<Detection> {
        val keep = ArrayList<Detection>()
        for (d in cands.sortedByDescending { it.score }) {
            if (keep.none { overlaps(it, d, iouTh, containTh) }) keep.add(d)
            if (keep.size >= 20) break
        }
        return keep
    }

    private fun area(d: Detection) = (d.right - d.left) * (d.bottom - d.top)

    private fun overlaps(a: Detection, b: Detection, iouTh: Float, containTh: Float): Boolean {
        val iw = max(0f, min(a.right, b.right) - max(a.left, b.left))
        val ih = max(0f, min(a.bottom, b.bottom) - max(a.top, b.top))
        val inter = iw * ih
        if (inter <= 0f) return false
        val union = area(a) + area(b) - inter
        val smaller = min(area(a), area(b))
        return inter / union > iouTh || (smaller > 0f && inter / smaller > containTh)
    }

    private fun sigmoid(x: Float) = 1f / (1f + exp(-x))

    override fun close() = interpreter.close()

    companion object {
        private const val YOLOX_ANCHOR = 0.5f
        private const val MIN_BOX_HEIGHT = 0.05f  // fraction of the input height
    }
}
