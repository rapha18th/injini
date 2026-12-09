package com.injini.app.field

import kotlin.math.abs
import kotlin.math.log10
import kotlin.math.sqrt

/**
 * Running level statistics for one take, fed buffer by buffer while the take
 * streams to disk. Holds a few numbers, never the audio. Pure Kotlin, so the
 * unit tests run it on a plain JVM.
 */
class TakeStats(val sampleRate: Int) {
    var samples = 0L; private set
    private var peak = 0
    private var sumSq = 0.0
    private var clipped = 0L
    private var zeroRun = 0L
    private var maxZeroRun = 0L

    fun add(buf: ShortArray, off: Int = 0, len: Int = buf.size) {
        for (i in off until off + len) {
            val s = buf[i].toInt()
            val a = abs(s)
            if (a > peak) peak = a
            sumSq += s.toDouble() * s
            // Full scale either way. -32767 counts too, so a symmetric clip is caught.
            if (a >= 32767) clipped++
            if (s == 0) {
                zeroRun++
                if (zeroRun > maxZeroRun) maxZeroRun = zeroRun
            } else {
                zeroRun = 0
            }
        }
        samples += len
    }

    val peakDbfs: Double get() = dbfs(peak.toDouble())
    val rmsDbfs: Double get() = if (samples == 0L) FLOOR_DBFS else dbfs(sqrt(sumSq / samples))
    val clippedFrac: Double get() = if (samples == 0L) 0.0 else clipped.toDouble() / samples
    val maxZeroRunS: Double get() = maxZeroRun.toDouble() / sampleRate

    companion object {
        /** Stand-in for minus infinity, so the value stays valid JSON. */
        const val FLOOR_DBFS = -150.0

        fun dbfs(amplitude: Double): Double =
            if (amplitude <= 0.0) FLOOR_DBFS else (20 * log10(amplitude / 32768.0)).coerceAtLeast(FLOOR_DBFS)
    }
}

/**
 * The automatic flags from PLAN section 4, "Checks after every take".
 * A pure function of the take's numbers, so it is unit tested directly.
 */
object TakeFlags {
    const val SHORT = "short"
    const val DROPOUT = "dropout"
    const val SILENT = "silent"
    const val CLIPPED = "clipped"
    const val INTERRUPTED = "interrupted"
    const val BELOW_48K = "below_48k"

    /** Samples received may fall this far under target before the take is short. */
    const val SHORT_TOLERANCE_S = 0.05
    /**
     * Clock time may run this far ahead of the samples before the take is short.
     * Reads return in 20 ms blocks, so the clock jitters by about one block.
     * A real overrun drops far more than this.
     */
    const val CLOCK_TOLERANCE_S = 0.10
    const val DROPOUT_RUN_S = 0.3
    const val SILENT_RMS_DBFS = -60.0
    const val CLIPPED_FRAC = 0.001

    fun compute(
        samplesExpected: Long,
        samplesGot: Long,
        sampleRate: Int,
        elapsedClockS: Double,
        rmsDbfs: Double,
        clippedFrac: Double,
        maxZeroRunS: Double,
        interrupted: Boolean,
        /** The device-side rate when the system reports it. It decides below_48k. */
        deviceRate: Int? = null,
    ): List<String> {
        val flags = mutableListOf<String>()
        val durationS = samplesGot.toDouble() / sampleRate
        val missingS = (samplesExpected - samplesGot).toDouble() / sampleRate
        // Two ways to be short: fewer samples than asked for, or the clock ran
        // longer than the samples cover, which means the system dropped some.
        if (missingS > SHORT_TOLERANCE_S || elapsedClockS - durationS > CLOCK_TOLERANCE_S) flags += SHORT
        if (maxZeroRunS > DROPOUT_RUN_S) flags += DROPOUT
        if (rmsDbfs < SILENT_RMS_DBFS) flags += SILENT
        if (clippedFrac > CLIPPED_FRAC) flags += CLIPPED
        if (interrupted) flags += INTERRUPTED
        // Android resamples for the app, so the rate the app got can read
        // 48000 over a 16 kHz mic path. The device side wins when known.
        if (minOf(sampleRate, deviceRate ?: sampleRate) < 48_000) flags += BELOW_48K
        return flags
    }

    /** One plain sentence per flag, for the result card. */
    fun describe(flag: String): String = when (flag) {
        SHORT -> "Short. Some sound is missing from this take."
        DROPOUT -> "Dropout. The sound cut out for a moment."
        SILENT -> "Silent. The microphone heard almost nothing."
        CLIPPED -> "Clipped. Too loud for the microphone. Kept with a flag."
        INTERRUPTED -> "Interrupted. The take stopped early."
        BELOW_48K -> "Below 48 kHz. High sounds are lost."
        else -> flag
    }
}
