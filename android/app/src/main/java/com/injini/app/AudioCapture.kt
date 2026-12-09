package com.injini.app

import android.content.Context
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.AudioEffect
import android.media.audiofx.AutomaticGainControl
import android.media.audiofx.NoiseSuppressor
import android.os.Build
import android.os.SystemClock
import android.util.Log
import com.injini.app.field.TakeFlags
import com.injini.app.field.TakeStats
import com.injini.app.field.WavStreamWriter
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.sqrt

/**
 * Records mono 16 kHz PCM from the least-processed source Android will give us.
 *
 * Default capture applies AGC, noise suppression and echo cancellation, all
 * tuned for speech and all destructive to the stationary periodic content that
 * carries a machine's condition. We ask for UNPROCESSED first, fall back to
 * VOICE_RECOGNITION (no AGC on most devices), and record which one we got so
 * the result can say so.
 *
 * 16 kHz here; AudioFeatures resamples to 32 kHz for the embedder. This keeps
 * the pipeline aligned with SiloSense and keeps knock detection (5-7 kHz)
 * honestly out of scope.
 */
class AudioCapture {

    enum class Source { UNPROCESSED, VOICE_RECOGNITION, MIC }

    data class Recording(val pcm: FloatArray, val sampleRate: Int, val source: Source)

    /** Thrown out of [record] when [cancel] is called mid-recording — a deliberate stop, not a failure. */
    class Cancelled : Exception("recording cancelled")

    companion object {
        const val SAMPLE_RATE = 16_000

        /** Field round rates, best first. Nothing below 16 kHz is possible. */
        val FIELD_RATES = intArrayOf(48_000, 44_100, 16_000)
        /** Empty blocking reads in a row before a field take gives up. */
        private const val MAX_ZERO_READS = 50
        private const val TAG = "AudioCapture"
    }

    @Volatile private var cancelRequested = false

    /** Asks the recording in progress, if any, to stop at the next chunk boundary. */
    fun cancel() {
        cancelRequested = true
    }

    /**
     * Records [seconds] of audio. [onProgress], if given, is called on the
     * calling (capture) thread after every chunk read with the chunk's RMS
     * level (0..1, silence to clipping) and the elapsed fraction (0..1) of the
     * requested duration — a UI can use these to drive a live waveform and a
     * countdown instead of a status line that sits frozen for the whole clip.
     *
     * Throws [Cancelled] if [cancel] is called before the clip finishes.
     */
    fun record(seconds: Double, onProgress: ((level: Float, elapsedFraction: Float) -> Unit)? = null): Recording {
        cancelRequested = false
        val (record, source) = open()
        val total = (SAMPLE_RATE * seconds).toInt()
        val out = FloatArray(total)
        val buf = ByteArray(2048)
        record.startRecording()
        var written = 0
        try {
            while (written < total) {
                if (cancelRequested) throw Cancelled()
                val n = record.read(buf, 0, buf.size)
                if (n <= 0) break
                val sb = ByteBuffer.wrap(buf, 0, n).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
                var sumSq = 0.0
                var i = 0
                while (i < n / 2 && written < total) {
                    val s = sb.get(i) / 32768f
                    out[written++] = s
                    sumSq += (s * s).toDouble()
                    i++
                }
                if (onProgress != null && i > 0) {
                    val rms = sqrt(sumSq / i).toFloat()
                    // A quiet room reads near 0.01-0.03 RMS; scale so ordinary
                    // background sound already shows some motion on the meter
                    // instead of a flat line until the machine is genuinely loud.
                    val level = (rms * 12f).coerceIn(0f, 1f)
                    onProgress(level, (written.toFloat() / total).coerceIn(0f, 1f))
                }
            }
        } finally {
            record.stop()
            record.release()
        }
        return Recording(out, SAMPLE_RATE, source)
    }

    private fun open(): Pair<AudioRecord, Source> {
        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT
        ).coerceAtLeast(4096)
        val order = listOf(
            MediaRecorder.AudioSource.UNPROCESSED to Source.UNPROCESSED,
            MediaRecorder.AudioSource.VOICE_RECOGNITION to Source.VOICE_RECOGNITION,
            MediaRecorder.AudioSource.MIC to Source.MIC,
        )
        for ((src, tag) in order) {
            @Suppress("MissingPermission")
            val ar = AudioRecord(
                src, SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT, minBuf * 2
            )
            if (ar.state == AudioRecord.STATE_INITIALIZED) return ar to tag
            ar.release()
        }
        error("could not open any audio source")
    }

    // ------------------------------------------------------------ field round
    //
    // Everything below serves Field round (PLAN section 4) and is separate from
    // record() above. record() stays at 16 kHz in RAM, so Enrol, Check and every
    // stored fingerprint behave exactly as before.

    /** Effect states as stored in the take record: "off", "on" or "absent". */
    data class Effects(val ns: String, val agc: String, val aec: String)

    /** What the system granted when a field recorder opened. */
    data class Probe(
        val rateRequested: Int,
        val rateActual: Int,
        val source: Source,
        val unprocessedSupported: Boolean,
        val effects: Effects,
        val bufferBytes: Int,
        /**
         * The rate the device side actually runs at (API 29+, read once the
         * recorder has started). Android resamples for the app, so
         * [rateActual] can say 48000 while the mic path runs at 16 kHz.
         * Null when the system would not say.
         */
        val rateDevice: Int? = null,
        /** True when the system was feeding silence to this app (API 29+). */
        val clientSilenced: Boolean? = null,
    )

    /** One finished field take. The WAV is already closed and renamed. */
    data class FileTake(
        val file: File,
        val probe: Probe,
        val samplesExpected: Long,
        val samplesGot: Long,
        val durationS: Double,
        val elapsedClockS: Double,
        val peakDbfs: Double,
        val rmsDbfs: Double,
        val clippedFrac: Double,
        val maxZeroRunS: Double,
        val interrupted: Boolean,
        val readError: Int?,
        val autoFlags: List<String>,
        /** Why the take ended: complete, cancelled, read_error, zero_reads or write_failed. */
        val stopReason: String,
        /** The exception text when [stopReason] is write_failed. */
        val writeError: String? = null,
    )

    /** An opened recorder plus the effect objects that must live as long as it does. */
    private class FieldRecorder(val record: AudioRecord, val probe: Probe, val effects: List<AudioEffect>) {
        fun release() {
            effects.forEach { runCatching { it.release() } }
            record.release()
        }
    }

    /**
     * Opens a field recorder, reads what it was granted, and closes it again
     * without recording. Drives the probe readout.
     */
    fun probe(context: Context, rates: IntArray = FIELD_RATES): Probe {
        val fr = openField(context, rates)
        try {
            // Start briefly so the device-side rate can be read. Nothing is kept.
            fr.record.startRecording()
            val block = ShortArray(fr.probe.rateActual / 50)
            fr.record.read(block, 0, block.size, AudioRecord.READ_BLOCKING)
            return withDeviceSide(fr.record, fr.probe)
        } finally {
            runCatching { fr.record.stop() }
            fr.release()
        }
    }

    /**
     * Adds what the device side is doing to [p]. Call after startRecording().
     * On API 29+ the active recording configuration carries the format the
     * hardware path runs at, which may differ from the rate the app asked for.
     */
    private fun withDeviceSide(ar: AudioRecord, p: Probe): Probe {
        if (Build.VERSION.SDK_INT < 29) return p
        val cfg = runCatching { ar.activeRecordingConfiguration }.getOrNull() ?: return p
        val rate = runCatching { cfg.format.sampleRate }.getOrNull()?.takeIf { it > 0 }
        val silenced = runCatching { cfg.isClientSilenced }.getOrNull()
        return p.copy(rateDevice = rate, clientSilenced = silenced)
    }

    /**
     * Records [seconds] of mono 16-bit PCM straight into [wav] through
     * [WavStreamWriter]. The shorts go to disk as read, with no float round
     * trip. [onProgress] runs on this (capture) thread after each 20 ms block
     * with a meter level (0..1) and the samples kept so far.
     *
     * [cancel] ends the take early. The file is still closed cleanly and the
     * take comes back flagged interrupted. An exception mid-take leaves the
     * `.part` on disk for [WavStreamWriter.repair].
     */
    fun recordToFile(
        context: Context,
        wav: File,
        seconds: Double,
        rates: IntArray = FIELD_RATES,
        onProgress: ((level: Float, samplesGot: Long, samplesTarget: Long) -> Unit)? = null,
    ): FileTake {
        cancelRequested = false
        val fr = openField(context, rates)
        var probe = fr.probe
        val rate = probe.rateActual
        val target = Math.round(rate * seconds)
        val block = ShortArray(rate / 50) // 20 ms
        val stats = TakeStats(rate)
        var interrupted = false
        var readError: Int? = null
        var stopReason = "complete"
        var writeError: Throwable? = null
        var clockS = 0.0
        val writer = try {
            WavStreamWriter(wav, rate)
        } catch (e: Exception) {
            fr.release(); throw e
        }
        try {
            fr.record.startRecording()
            // Drop the first 0.5 s: the start-up click and any settling of the input.
            // Empty reads get the same tolerance as the main loop below.
            var lead = rate / 2
            var zeroReads = 0
            while (lead > 0 && !cancelRequested) {
                val n = fr.record.read(block, 0, minOf(block.size, lead), AudioRecord.READ_BLOCKING)
                if (n < 0) { readError = n; stopReason = "read_error"; break }
                if (n == 0) {
                    if (++zeroReads > MAX_ZERO_READS) { stopReason = "zero_reads"; break }
                    continue
                }
                zeroReads = 0
                lead -= n
            }
            // The recording configuration is only reported once audio flows,
            // so the device side is read after the lead-in.
            probe = withDeviceSide(fr.record, probe)
            // The clock starts when the kept audio starts, so it can be set
            // against the samples received at the end.
            val t0 = SystemClock.elapsedRealtimeNanos()
            zeroReads = 0
            while (stopReason == "complete" && stats.samples < target) {
                if (cancelRequested) { interrupted = true; stopReason = "cancelled"; break }
                val want = minOf(block.size.toLong(), target - stats.samples).toInt()
                val n = fr.record.read(block, 0, want, AudioRecord.READ_BLOCKING)
                if (n < 0) { readError = n; stopReason = "read_error"; break }
                if (n == 0) {
                    // A blocking read should never return nothing. Give up after
                    // 50 empty reads rather than spin. The take then shows as short.
                    if (++zeroReads > MAX_ZERO_READS) { stopReason = "zero_reads"; break }
                    continue
                }
                zeroReads = 0
                try {
                    writer.write(block, 0, n)
                } catch (e: Exception) {
                    // Storage full or an I/O error. Stop here and keep what is on disk.
                    writeError = e; stopReason = "write_failed"; interrupted = true; break
                }
                stats.add(block, 0, n)
                if (onProgress != null) {
                    var sumSq = 0.0
                    for (k in 0 until n) sumSq += block[k].toDouble() * block[k]
                    val level = (sqrt(sumSq / n) / 32768.0 * 12.0).toFloat().coerceIn(0f, 1f)
                    onProgress(level, stats.samples, target)
                }
            }
            clockS = (SystemClock.elapsedRealtimeNanos() - t0) / 1e9
            if (cancelRequested && stats.samples < target) {
                interrupted = true
                if (stopReason == "complete") stopReason = "cancelled"
            }
        } catch (e: Exception) {
            // Anything else mid-take (the recorder died, a callback threw).
            // Close the writer so no handle stays open on the .part, then rethrow.
            runCatching { writer.close() }
            throw e
        } finally {
            runCatching { fr.record.stop() }
            fr.release()
        }
        if (stopReason != "complete") {
            Log.w(TAG, "take ended: $stopReason, read error $readError after ${stats.samples} samples")
        }
        val file = if (writeError == null) {
            try {
                writer.finish()
            } catch (e: Exception) {
                writeError = e; stopReason = "write_failed"; interrupted = true
                repairAfterFailure(writer)
            }
        } else {
            repairAfterFailure(writer)
        }
        val flags = TakeFlags.compute(
            samplesExpected = target,
            samplesGot = stats.samples,
            sampleRate = rate,
            elapsedClockS = clockS,
            rmsDbfs = stats.rmsDbfs,
            clippedFrac = stats.clippedFrac,
            maxZeroRunS = stats.maxZeroRunS,
            interrupted = interrupted,
            deviceRate = probe.rateDevice,
        )
        return FileTake(
            file = file, probe = probe,
            samplesExpected = target, samplesGot = stats.samples,
            durationS = stats.samples.toDouble() / rate, elapsedClockS = clockS,
            peakDbfs = stats.peakDbfs, rmsDbfs = stats.rmsDbfs,
            clippedFrac = stats.clippedFrac, maxZeroRunS = stats.maxZeroRunS,
            interrupted = interrupted, readError = readError, autoFlags = flags,
            stopReason = stopReason, writeError = writeError?.let { it.message ?: it.toString() },
        )
    }

    /**
     * A write or finish failed. Closes the writer (leaving the `.part`) and
     * repairs it in place, so the take comes back with its probe data intact.
     * If even the repair fails, that error goes up and the crash repair on
     * the next launch takes over.
     */
    private fun repairAfterFailure(writer: WavStreamWriter): File {
        runCatching { writer.close() }
        return WavStreamWriter.repair(writer.partFile, writer.sampleRate)
    }

    /**
     * Rate first, then source: 48 kHz matters most for the spectrum, so every
     * source is tried at 48 kHz before any lower rate. Source order stays
     * UNPROCESSED, VOICE_RECOGNITION, MIC. The buffer holds at least 1 s so a
     * slow moment on the phone cannot overrun it.
     */
    private fun openField(context: Context, rates: IntArray): FieldRecorder {
        val am = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
        val unprocessed = am.getProperty(AudioManager.PROPERTY_SUPPORT_AUDIO_SOURCE_UNPROCESSED) == "true"
        Log.i(TAG, "PROPERTY_SUPPORT_AUDIO_SOURCE_UNPROCESSED=$unprocessed")
        val order = listOf(
            MediaRecorder.AudioSource.UNPROCESSED to Source.UNPROCESSED,
            MediaRecorder.AudioSource.VOICE_RECOGNITION to Source.VOICE_RECOGNITION,
            MediaRecorder.AudioSource.MIC to Source.MIC,
        )
        for (rate in rates) {
            val minBuf = AudioRecord.getMinBufferSize(rate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
            if (minBuf <= 0) continue // rate not supported by this device
            val bufBytes = maxOf(minBuf * 2, rate * 2) // at least 1 s of 16-bit mono
            for ((src, tag) in order) {
                val ar = runCatching {
                    @Suppress("MissingPermission")
                    AudioRecord(src, rate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, bufBytes)
                }.getOrNull() ?: continue
                if (ar.state != AudioRecord.STATE_INITIALIZED) { ar.release(); continue }
                val live = mutableListOf<AudioEffect>()
                val effects = Effects(
                    ns = effectOff(NoiseSuppressor.isAvailable(), live) { NoiseSuppressor.create(ar.audioSessionId) },
                    agc = effectOff(AutomaticGainControl.isAvailable(), live) { AutomaticGainControl.create(ar.audioSessionId) },
                    aec = effectOff(AcousticEchoCanceler.isAvailable(), live) { AcousticEchoCanceler.create(ar.audioSessionId) },
                )
                val probe = Probe(rate, ar.sampleRate, tag, unprocessed, effects, bufBytes)
                Log.i(TAG, "field recorder: $probe")
                return FieldRecorder(ar, probe, live)
            }
        }
        error("could not open any audio source at ${rates.joinToString()}")
    }

    /**
     * Attaches an effect to the session and switches it off. "absent" when the
     * device has none, "off" when it is attached and disabled, "on" when it
     * refuses to turn off.
     */
    private fun effectOff(available: Boolean, live: MutableList<AudioEffect>, create: () -> AudioEffect?): String {
        if (!available) return "absent"
        val fx = runCatching { create() }.getOrNull() ?: return "absent"
        live += fx
        runCatching { fx.setEnabled(false) }
        return if (runCatching { fx.enabled }.getOrDefault(true)) "on" else "off"
    }
}
