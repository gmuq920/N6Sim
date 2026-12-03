package com.michael.n6sim

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder

data class InferenceResult(
    val label: String,
    val score: Float,
    val preMs: Double,      // phone: pixel copy into model input
    val inferMs: Double,    // phone: model inference only
    val phoneMs: Double,    // what the phone actually took (pre + infer)
    val emulatedMs: Double, // what the user experiences (padded to board latency)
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
    val threads: Int = 4,
) : AutoCloseable {

    private val interpreter: Interpreter
    private val labels: List<String>
    private val size = spec.inputSize
    private val input: ByteBuffer =
        ByteBuffer.allocateDirect(size * size * 3).order(ByteOrder.nativeOrder())
    private val pixels = IntArray(size * size)
    private val rgb = ByteArray(size * size * 3)
    private val output: Array<FloatArray>

    init {
        // Rule 1
        require(spec.activationRamKiB <= profile.ramKiB) {
            "Model needs ${spec.activationRamKiB} KiB RAM, ${profile.name} has ${profile.ramKiB} KiB"
        }
        val bytes = context.assets.open(spec.assetFile).use { it.readBytes() }
        val modelBuf = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder())
        modelBuf.put(bytes).rewind()
        interpreter = Interpreter(modelBuf, Interpreter.Options().setNumThreads(threads))
        labels = context.assets.open(spec.labelsFile).bufferedReader().readLines()
        val classes = interpreter.getOutputTensor(0).shape()[1]
        output = Array(1) { FloatArray(classes) }
    }

    /** bitmap must already be size x size. */
    fun run(bitmap: Bitmap): InferenceResult {
        val start = SystemClock.elapsedRealtimeNanos()

        // Model input is uint8 RGB, raw pixel values (0-255)
        bitmap.getPixels(pixels, 0, size, 0, 0, size, size)
        // Fill a plain array first, then copy once (per-byte ByteBuffer.put is very slow)
        var j = 0
        for (p in pixels) {
            rgb[j++] = (p shr 16).toByte()
            rgb[j++] = (p shr 8).toByte()
            rgb[j++] = p.toByte()
        }
        input.rewind()
        input.put(rgb)
        input.rewind()
        val t1 = SystemClock.elapsedRealtimeNanos()
        interpreter.run(input, output)
        val t2 = SystemClock.elapsedRealtimeNanos()

        val phoneMs = (SystemClock.elapsedRealtimeNanos() - start) / 1e6

        // Rule 2
        val waitMs = spec.latencyMs - phoneMs
        if (waitMs > 0) {
            val ms = waitMs.toLong()
            val ns = ((waitMs - ms) * 1e6).toInt()
            Thread.sleep(ms, ns)
        }
        val emulatedMs = (SystemClock.elapsedRealtimeNanos() - start) / 1e6

        val scores = output[0]
        var best = 0
        for (i in scores.indices) if (scores[i] > scores[best]) best = i
        return InferenceResult(
            label = labels.getOrElse(best) { "class $best" },
            score = scores[best],
            preMs = (t1 - start) / 1e6,
            inferMs = (t2 - t1) / 1e6,
            phoneMs = phoneMs,
            emulatedMs = emulatedMs,
        )
    }

    override fun close() = interpreter.close()
}
