package com.injini.app.field

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class TakeFlagsTest {

    private val rate = 48_000
    private val target = 30L * rate

    private fun flags(
        got: Long = target,
        clock: Double = 30.01,
        rms: Double = -30.0,
        clipped: Double = 0.0,
        zeroRun: Double = 0.0,
        interrupted: Boolean = false,
        sampleRate: Int = rate,
        expected: Long = target,
    ) = TakeFlags.compute(expected, got, sampleRate, clock, rms, clipped, zeroRun, interrupted)

    @Test fun aCleanTakeHasNoFlags() = assertEquals(emptyList<String>(), flags())

    @Test fun shortBySamples() {
        assertEquals(emptyList<String>(), flags(got = target - 2_400, clock = 29.95))      // exactly 50 ms: allowed
        assertEquals(listOf("short"), flags(got = target - 2_401, clock = 29.95))
    }

    @Test fun shortByClock() {
        // All samples arrived but the clock ran 0.2 s longer: the system dropped audio.
        assertEquals(listOf("short"), flags(clock = 30.2))
        assertEquals(emptyList<String>(), flags(clock = 30.09))
    }

    @Test fun dropout() {
        assertEquals(emptyList<String>(), flags(zeroRun = 0.3))
        assertEquals(listOf("dropout"), flags(zeroRun = 0.31))
    }

    @Test fun silent() {
        assertEquals(emptyList<String>(), flags(rms = -60.0))
        assertEquals(listOf("silent"), flags(rms = -60.1))
    }

    @Test fun clippedIsOverOneInAThousand() {
        assertEquals(emptyList<String>(), flags(clipped = 0.001))
        assertEquals(listOf("clipped"), flags(clipped = 0.0011))
    }

    @Test fun interruptedAndShortTogether() {
        assertEquals(listOf("short", "interrupted"), flags(got = target / 2, clock = 15.0, interrupted = true))
    }

    @Test fun below48k() {
        val r = 44_100
        assertEquals(listOf("below_48k"), flags(sampleRate = r, got = 30L * r, expected = 30L * r))
    }

    @Test fun everyFlagHasAPlainSentence() {
        listOf("short", "dropout", "silent", "clipped", "interrupted", "below_48k").forEach {
            val s = TakeFlags.describe(it)
            assertTrue(s.endsWith("."))
            assertTrue(!s.contains('—'))
        }
    }

    @Test fun statsFromSamples() {
        val st = TakeStats(rate)
        val buf = ShortArray(rate) { if (it % 2 == 0) 16384 else -16384 }   // -6 dBFS square
        for (i in 0 until 24_000) buf[i] = 0                               // 0.5 s exact zeros
        buf[30_000] = 32767; buf[30_001] = -32768; buf[30_002] = -32767     // three at full scale
        st.add(buf, 0, 10_000)
        st.add(buf, 10_000, rate - 10_000)                                  // zero run spans two buffers
        assertEquals(rate.toLong(), st.samples)
        assertEquals(0.5, st.maxZeroRunS, 1e-9)
        assertEquals(3.0 / rate, st.clippedFrac, 1e-12)
        assertEquals(0.0, st.peakDbfs, 0.01)
        assertTrue(st.rmsDbfs < -6.0 && st.rmsDbfs > -12.0)
        assertEquals(TakeStats.FLOOR_DBFS, TakeStats(rate).rmsDbfs, 0.0)
    }

    @Test fun aLowDeviceRateFlagsBelow48kEvenWhenTheAppGot48k() {
        val f = TakeFlags.compute(target, target, rate, 30.01, -30.0, 0.0, 0.0, false, deviceRate = 16_000)
        assertEquals(listOf("below_48k"), f)
        assertEquals(emptyList<String>(),
            TakeFlags.compute(target, target, rate, 30.01, -30.0, 0.0, 0.0, false, deviceRate = 48_000))
    }
}
