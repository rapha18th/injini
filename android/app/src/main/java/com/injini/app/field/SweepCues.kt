package com.injini.app.field

import kotlin.math.ceil

/**
 * What the full-screen band shows at a point in a take. Driven by the sample
 * count, never a timer, so the bands match the audio exactly. Pure, so it is
 * unit tested directly.
 *
 * T0: QUIET for the whole 10 s.
 * T1 and T2: IDLE 0-10, LOAD 10-20, RELEASE 20-30, with "LOAD in 3, 2, 1"
 * and "RELEASE in 3, 2, 1" in the 3 s before each change.
 */
object SweepCues {
    enum class Band { QUIET, IDLE, LOAD, RELEASE }

    data class Cue(val band: Band, val nextIn: String?, val elapsedS: Int)

    const val PHASE_S = 10.0
    const val WARN_S = 3.0

    fun at(take: String, samplesGot: Long, rate: Int): Cue {
        val t = samplesGot.toDouble() / rate
        val elapsed = t.toInt()
        if (take == "T0") return Cue(Band.QUIET, null, elapsed)
        val band = when {
            t < PHASE_S -> Band.IDLE
            t < 2 * PHASE_S -> Band.LOAD
            else -> Band.RELEASE
        }
        val next = when (band) {
            Band.IDLE -> warn("LOAD", PHASE_S - t)
            Band.LOAD -> warn("RELEASE", 2 * PHASE_S - t)
            else -> null
        }
        return Cue(band, next, elapsed)
    }

    private fun warn(word: String, left: Double): String? =
        if (left <= WARN_S) "$word in ${ceil(left).toInt().coerceAtLeast(1)}" else null
}
