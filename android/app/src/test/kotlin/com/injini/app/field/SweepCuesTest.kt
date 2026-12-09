package com.injini.app.field

import com.injini.app.field.SweepCues.Band
import org.junit.Assert.assertEquals
import org.junit.Test

class SweepCuesTest {
    private val r = 48_000
    private fun at(take: String, s: Double) = SweepCues.at(take, (s * r).toLong(), r)

    @Test fun t0IsQuietThroughout() {
        assertEquals(Band.QUIET, at("T0", 0.0).band)
        assertEquals(Band.QUIET, at("T0", 9.99).band)
        assertEquals(null, at("T0", 8.0).nextIn)
    }

    @Test fun sweepBandsFollowTheSamples() {
        assertEquals(Band.IDLE, at("T1", 0.0).band)
        assertEquals(Band.IDLE, at("T1", 9.999).band)
        assertEquals(Band.LOAD, at("T1", 10.0).band)
        assertEquals(Band.RELEASE, at("T2", 20.0).band)
        assertEquals(Band.RELEASE, at("T2", 30.0).band)
        assertEquals(29, at("T1", 29.9).elapsedS)
    }

    @Test fun countInBeforeEachChange() {
        assertEquals(null, at("T1", 6.9).nextIn)
        assertEquals("LOAD in 3", at("T1", 7.0).nextIn)
        assertEquals("LOAD in 2", at("T1", 8.5).nextIn)
        assertEquals("LOAD in 1", at("T1", 9.5).nextIn)
        assertEquals(null, at("T1", 12.0).nextIn)
        assertEquals("RELEASE in 3", at("T1", 17.2).nextIn)
        assertEquals("RELEASE in 1", at("T1", 19.99).nextIn)
        assertEquals(null, at("T1", 25.0).nextIn)
    }
}
