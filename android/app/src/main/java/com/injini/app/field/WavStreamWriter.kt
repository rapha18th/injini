package com.injini.app.field

import java.io.Closeable
import java.io.File
import java.io.IOException
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

/**
 * Streams 16-bit PCM straight to disk as a WAV, so a take never sits in RAM.
 *
 * Life of a take:
 *  1. Open `<name>.wav.part` and write a 44-byte header with zero sizes.
 *  2. Append each buffer of shorts as little-endian bytes.
 *  3. On [finish]: patch the RIFF and data sizes, fsync, close, rename to `<name>.wav`.
 *
 * If the process dies between 1 and 3, the `.part` holds valid audio behind a
 * header with wrong sizes. [repair] patches the sizes from the file length and
 * renames it, so no samples are lost.
 */
class WavStreamWriter(
    val wavFile: File,
    val sampleRate: Int,
    val channels: Int = 1,
) : Closeable {

    val partFile: File = partFor(wavFile)

    private val raf: RandomAccessFile
    private val channel: FileChannel
    private var dataBytes = 0L
    private var bytesSinceSync = 0L
    private var closed = false
    private val scratch: ByteBuffer = ByteBuffer.allocate(64 * 1024).order(ByteOrder.LITTLE_ENDIAN)

    /** Samples written so far (per channel). */
    val samplesWritten: Long get() = dataBytes / (BYTES_PER_SAMPLE * channels)

    init {
        require(wavFile.name.endsWith(".wav")) { "target must end in .wav: $wavFile" }
        require(!wavFile.exists()) { "refusing to overwrite $wavFile" }
        wavFile.parentFile?.mkdirs()
        raf = RandomAccessFile(partFile, "rw")
        raf.setLength(0)
        channel = raf.channel
        channel.write(ByteBuffer.wrap(header(sampleRate, channels, 0)), 0)
        channel.position(HEADER_BYTES.toLong())
    }

    /** Appends [len] samples from [buf] starting at [off]. No float round trip. */
    fun write(buf: ShortArray, off: Int = 0, len: Int = buf.size) {
        check(!closed) { "writer closed" }
        var i = off
        val end = off + len
        while (i < end) {
            scratch.clear()
            val n = minOf(end - i, scratch.capacity() / BYTES_PER_SAMPLE)
            for (k in 0 until n) scratch.putShort(buf[i + k])
            scratch.flip()
            while (scratch.hasRemaining()) channel.write(scratch)
            i += n
        }
        val bytes = len.toLong() * BYTES_PER_SAMPLE
        dataBytes += bytes
        bytesSinceSync += bytes
        // Push to storage every few seconds so a power cut loses little.
        // A process death loses nothing either way: the page cache survives it.
        if (bytesSinceSync >= SYNC_EVERY_BYTES) {
            channel.force(false)
            bytesSinceSync = 0
        }
    }

    /** Patches the header, syncs, closes and renames the `.part` to `.wav`. Returns the `.wav`. */
    fun finish(): File {
        check(!closed) { "writer closed" }
        try {
            patchSizes(channel, dataBytes)
            channel.force(true)
        } finally {
            // Never leave the handle open, even when the patch or sync fails.
            runCatching { raf.close() }
            closed = true
        }
        if (!partFile.renameTo(wavFile)) throw IOException("rename failed: $partFile -> $wavFile")
        FieldPaths.syncDir(wavFile.parentFile)
        return wavFile
    }

    /**
     * Closes without patching or renaming, exactly as a crash would leave it.
     * The `.part` stays on disk for [repair]. Safe to call after [finish].
     */
    override fun close() {
        if (closed) return
        runCatching { channel.force(true) }
        runCatching { raf.close() }
        closed = true
    }

    companion object {
        const val HEADER_BYTES = 44
        const val BYTES_PER_SAMPLE = 2
        private const val SYNC_EVERY_BYTES = 5L * 48_000 * 2 // about 5 s at 48 kHz mono

        fun partFor(wav: File): File = File(wav.path + ".part")

        /** A canonical 44-byte PCM WAV header: RIFF, fmt (16-bit PCM), data. */
        fun header(sampleRate: Int, channels: Int, dataBytes: Long): ByteArray {
            val blockAlign = channels * BYTES_PER_SAMPLE
            val b = ByteBuffer.allocate(HEADER_BYTES).order(ByteOrder.LITTLE_ENDIAN)
            b.put("RIFF".toByteArray(Charsets.US_ASCII))
            b.putInt((36 + dataBytes).toInt())
            b.put("WAVE".toByteArray(Charsets.US_ASCII))
            b.put("fmt ".toByteArray(Charsets.US_ASCII))
            b.putInt(16)                       // fmt chunk size
            b.putShort(1)                      // PCM
            b.putShort(channels.toShort())
            b.putInt(sampleRate)
            b.putInt(sampleRate * blockAlign)  // byte rate
            b.putShort(blockAlign.toShort())
            b.putShort(16)                     // bits per sample
            b.put("data".toByteArray(Charsets.US_ASCII))
            b.putInt(dataBytes.toInt())
            return b.array()
        }

        private fun patchSizes(ch: FileChannel, dataBytes: Long) {
            val four = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN)
            four.putInt(0, (36 + dataBytes).toInt()); four.position(0); ch.write(four, 4)
            four.putInt(0, dataBytes.toInt()); four.position(0); ch.write(four, 40)
        }

        /**
         * Turns a leftover `.part` into a playable `.wav`: trims a half sample
         * off the end, patches both sizes from the file length, syncs and
         * renames. The sample rate and channels come from the header the
         * writer put down when it opened the file. Returns the `.wav`.
         * If a `.wav` of that name already exists, the result is
         * `<name>_repaired.wav` so nothing is overwritten.
         *
         * A power cut early in a take can leave a full-length file of zero
         * blocks, header included. When the header does not read as ours
         * (magic words, PCM, a sane rate), it is rewritten whole with
         * [fallbackRate], mono.
         */
        fun repair(part: File, fallbackRate: Int = 48_000): File {
            require(part.name.endsWith(".wav.part")) { "not a .wav.part: $part" }
            RandomAccessFile(part, "rw").use { raf ->
                val ch = raf.channel
                val len = raf.length()
                if (len < HEADER_BYTES) {
                    // The header never finished. Nothing to recover but the name.
                    raf.setLength(0)
                    ch.write(ByteBuffer.wrap(header(48_000, 1, 0)), 0)
                } else {
                    val fmt = ByteBuffer.allocate(HEADER_BYTES).order(ByteOrder.LITTLE_ENDIAN)
                    ch.read(fmt, 0)
                    if (!headerLooksValid(fmt)) {
                        ch.write(ByteBuffer.wrap(header(fallbackRate, 1, 0)), 0)
                        fmt.clear(); ch.read(fmt, 0)
                    }
                    val channels = fmt.getShort(22).toInt().coerceAtLeast(1)
                    val blockAlign = channels * BYTES_PER_SAMPLE
                    var data = len - HEADER_BYTES
                    data -= data % blockAlign
                    raf.setLength(HEADER_BYTES + data)
                    patchSizes(ch, data)
                }
                ch.force(true)
            }
            var target = File(part.path.removeSuffix(".part"))
            if (target.exists()) target = File(target.path.removeSuffix(".wav") + "_repaired.wav")
            if (!part.renameTo(target)) throw IOException("rename failed: $part -> $target")
            FieldPaths.syncDir(target.parentFile)
            return target
        }

        /** RIFF/WAVE/fmt magic, PCM, 1 or 2 channels, 16 bits and a rate from 8 to 192 kHz. */
        private fun headerLooksValid(h: ByteBuffer): Boolean {
            fun tag(at: Int) = String(ByteArray(4) { h.get(at + it) }, Charsets.US_ASCII)
            val rate = h.getInt(24)
            return tag(0) == "RIFF" && tag(8) == "WAVE" && tag(12) == "fmt " &&
                h.getShort(20).toInt() == 1 && h.getShort(22).toInt() in 1..2 &&
                h.getShort(34).toInt() == 16 && rate in 8_000..192_000
        }
    }
}
