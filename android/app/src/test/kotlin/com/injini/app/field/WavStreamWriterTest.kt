package com.injini.app.field

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder

class WavStreamWriterTest {

    @get:Rule val tmp = TemporaryFolder()

    private fun le(bytes: ByteArray) = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)

    private fun ascii(b: ByteArray, off: Int) = String(b, off, 4, Charsets.US_ASCII)

    /** Checks every field of the 44-byte header against what the file should hold. */
    private fun assertHeader(b: ByteArray, rate: Int, dataBytes: Int) {
        val bb = le(b)
        assertEquals("RIFF", ascii(b, 0))
        assertEquals(36 + dataBytes, bb.getInt(4))
        assertEquals("WAVE", ascii(b, 8))
        assertEquals("fmt ", ascii(b, 12))
        assertEquals(16, bb.getInt(16))
        assertEquals(1, bb.getShort(20).toInt())        // PCM
        assertEquals(1, bb.getShort(22).toInt())        // mono
        assertEquals(rate, bb.getInt(24))
        assertEquals(rate * 2, bb.getInt(28))           // byte rate
        assertEquals(2, bb.getShort(32).toInt())        // block align
        assertEquals(16, bb.getShort(34).toInt())       // bits
        assertEquals("data", ascii(b, 36))
        assertEquals(dataBytes, bb.getInt(40))
    }

    @Test fun headerFieldsAreCorrect() {
        assertHeader(WavStreamWriter.header(48_000, 1, 2_880_000), 48_000, 2_880_000)
        assertHeader(WavStreamWriter.header(44_100, 1, 0), 44_100, 0)
    }

    @Test fun finishWritesSamplesPatchesHeaderAndRenames() {
        val wav = File(tmp.root, "t/probe_a1.wav")
        val w = WavStreamWriter(wav, 48_000)
        assertTrue(w.partFile.exists())
        assertFalse(wav.exists())
        val samples = ShortArray(48_000 * 3) { i -> ((i % 200) - 100).toShort() }
        samples[0] = Short.MIN_VALUE
        samples[1] = Short.MAX_VALUE
        // Uneven chunks, as the recorder delivers them.
        var off = 0
        for (n in intArrayOf(960, 47_040, 1, 95_999)) { w.write(samples, off, n); off += n }
        assertEquals(samples.size.toLong(), w.samplesWritten)
        val out = w.finish()

        assertEquals(wav, out)
        assertTrue(wav.exists())
        assertFalse(w.partFile.exists())
        val bytes = wav.readBytes()
        assertEquals(44 + samples.size * 2, bytes.size)
        assertHeader(bytes, 48_000, samples.size * 2)
        val back = ShortArray(samples.size)
        ByteBuffer.wrap(bytes, 44, bytes.size - 44).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer().get(back)
        assertArrayEquals(samples, back)
    }

    @Test(expected = IllegalArgumentException::class)
    fun refusesToOverwrite() {
        val wav = File(tmp.root, "x.wav").apply { writeBytes(ByteArray(10)) }
        WavStreamWriter(wav, 48_000)
    }

    @Test fun repairPatchesAPartLeftByACrash() {
        val wav = File(tmp.root, "D1-04_T1_a1.wav")
        val w = WavStreamWriter(wav, 48_000)
        val samples = ShortArray(12_345) { i -> (i * 7).toShort() }
        w.write(samples)
        w.close() // the process dies here: no patch, no rename
        // Simulate a process death: the header still says zero, and a half
        // sample hangs off the end from an interrupted write.
        RandomAccessFile(w.partFile, "rw").use { it.seek(it.length()); it.write(0x55) }
        val part = w.partFile
        assertHeader(part.readBytes().copyOf(44), 48_000, 0)

        val fixed = WavStreamWriter.repair(part)
        assertEquals(wav, fixed)
        assertFalse(part.exists())
        val bytes = fixed.readBytes()
        assertEquals(44 + samples.size * 2, bytes.size)
        assertHeader(bytes, 48_000, samples.size * 2)
        val back = ShortArray(samples.size)
        ByteBuffer.wrap(bytes, 44, bytes.size - 44).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer().get(back)
        assertArrayEquals(samples, back)
    }

    @Test fun repairKeepsTheRateFromTheHeader() {
        val wav = File(tmp.root, "r.wav")
        val w = WavStreamWriter(wav, 44_100)
        w.write(ShortArray(441) { 1 })
        w.close()
        val fixed = WavStreamWriter.repair(w.partFile)
        assertHeader(fixed.readBytes(), 44_100, 882)
    }

    @Test fun repairNeverOverwritesAnExistingWav() {
        val wav = File(tmp.root, "dup.wav")
        val part = WavStreamWriter.partFor(wav)
        part.writeBytes(WavStreamWriter.header(48_000, 1, 0) + ByteArray(4))
        wav.writeBytes(byteArrayOf(1, 2, 3))
        val fixed = WavStreamWriter.repair(part)
        assertEquals("dup_repaired.wav", fixed.name)
        assertArrayEquals(byteArrayOf(1, 2, 3), wav.readBytes())
        assertHeader(fixed.readBytes(), 48_000, 4)
    }

    @Test fun repairOfATruncatedHeaderGivesAnEmptyValidWav() {
        val part = File(tmp.root, "cut.wav.part").apply { writeBytes(ByteArray(10)) }
        val fixed = WavStreamWriter.repair(part)
        assertEquals(44, fixed.length().toInt())
        assertEquals("RIFF", ascii(fixed.readBytes(), 0))
    }

    @Test fun repairRebuildsAZeroedHeader() {
        // A power cut early in a take: full length on disk, every block zero.
        val part = File(tmp.root, "z.wav.part").apply { writeBytes(ByteArray(44 + 961)) }
        val fixed = WavStreamWriter.repair(part, 44_100)
        assertHeader(fixed.readBytes(), 44_100, 960)
    }
}
