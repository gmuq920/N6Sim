package com.michael.n6sim

enum class Task { CLASSIFY, DETECT }

/**
 * One model as it behaves on the real board.
 * Numbers come from ST's published benchmarks
 * (STM32N6570-DK, NPU/MCU, ST Edge AI Core 4.0.0).
 */
data class ModelSpec(
    val name: String,
    val task: Task,
    val assetFile: String,
    val labelsFile: String?,      // classification only
    val inputSize: Int,
    val latencyMs: Double,        // inference time measured on the real board
    val activationRamKiB: Double, // RAM the model needs while running
    val weightsKiB: Double,       // flash the weights need
    val scoreThreshold: Float = 0.5f,
)

/** A board we pretend to be. Add new boards by adding new profiles. */
data class DeviceProfile(
    val name: String,
    val ramKiB: Int,          // on-chip RAM available
    val cameraMaxFps: Int,    // assumed camera pipeline limit
    val models: Map<String, ModelSpec>,
)

object Profiles {
    val STM32N6 = DeviceProfile(
        name = "STM32N6570-DK",
        ramKiB = 4200,        // 4.2 MB embedded RAM
        cameraMaxFps = 30,    // assumption for now
        models = linkedMapOf(
            "st_yoloxn_d033_w025_256" to ModelSpec(
                name = "ST YOLOX-nano (person detection)",
                task = Task.DETECT,
                assetFile = "st_yoloxn_d033_w025_256_int8.tflite",
                labelsFile = null,
                inputSize = 256,
                latencyMs = 9.42,
                activationRamKiB = 624.0,
                weightsKiB = 884.91,
                scoreThreshold = 0.9f,
            ),
            "mobilenetv2_a035_224" to ModelSpec(
                name = "MobileNetV2 (classification)",
                task = Task.CLASSIFY,
                assetFile = "mobilenetv2_a035_224_int8.tflite",
                labelsFile = "imagenet_labels.txt",
                inputSize = 224,
                latencyMs = 8.68,
                activationRamKiB = 931.0,
                weightsKiB = 1683.13,
            ),
        )
    )
}
