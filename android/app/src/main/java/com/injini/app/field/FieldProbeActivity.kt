package com.injini.app.field

import android.Manifest
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.StatFs
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.view.View
import android.view.WindowManager
import android.widget.TextView
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import com.google.android.material.button.MaterialButton
import com.injini.app.AudioCapture
import com.injini.app.R
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import kotlin.concurrent.thread

/**
 * Field round probe screen (Install 1). Opened from the pre-flight strip.
 *
 * Shows what the microphone grants (rate, source, UNPROCESSED support, effect
 * states) and records one 30 s take to `Deze1/probe/probe_aN.wav` with a
 * matching `probe_aN.json`. It scores nothing and sends nothing anywhere.
 *
 * Stability rules from PLAN section 4: portrait, screen kept on, one recorder
 * at a time, Back blocked during a take, a pause mid-take ends the take and
 * flags it interrupted. Leftover `.part` files are repaired on launch.
 */
class FieldProbeActivity : AppCompatActivity() {

    private lateinit var probeText: TextView
    private lateinit var rateBanner: TextView
    private lateinit var counterText: TextView
    private lateinit var resultText: TextView
    private lateinit var recordButton: MaterialButton

    private val audio = AudioCapture()
    private val ui = Handler(Looper.getMainLooper())
    private var probe: AudioCapture.Probe? = null
    private var repairedNote = ""
    private var countdown: Runnable? = null
    /** Set while the screen is paused. A take that starts in that gap is cut at once. */
    @Volatile private var paused = false

    private val askMic = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) runProbe() else probeText.text = "The microphone is needed. Allow it in Settings."
    }

    /** Blocks Back while a take runs, so a stray press cannot cut it. */
    private val backDuringTake = object : OnBackPressedCallback(false) {
        override fun handleOnBackPressed() { /* swallowed during a take */ }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.field_probe)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        probeText = findViewById(R.id.probeText)
        rateBanner = findViewById(R.id.rateBanner)
        counterText = findViewById(R.id.counterText)
        resultText = findViewById(R.id.resultText)
        recordButton = findViewById(R.id.recordButton)
        applyInsets()
        onBackPressedDispatcher.addCallback(this, backDuringTake)
        recordButton.setOnClickListener { startCountdown() }

        repairedNote = repairLeftovers()
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
            runProbe()
        } else {
            askMic.launch(Manifest.permission.RECORD_AUDIO)
        }
    }

    override fun onResume() {
        super.onResume()
        paused = false
    }

    override fun onPause() {
        super.onPause()
        paused = true
        // A pause mid-take ends the take. It comes back flagged interrupted.
        countdown?.let { ui.removeCallbacks(it); countdown = null; endTakeUi() }
        if (FieldPaths.recording.get()) audio.cancel()
    }

    // ------------------------------------------------------------------ probe

    /** Repairs any `.part` left by a crash in the probe folder. Machine takes are repaired by FieldStore. Returns a line for the readout. */
    private fun repairLeftovers(): String {
        val parts = runCatching { FieldPaths.findParts(FieldPaths.probeDir(this)) }.getOrDefault(emptyList())
        if (parts.isEmpty()) return ""
        val fixed = parts.mapNotNull { part ->
            runCatching {
                val wav = WavStreamWriter.repair(part)
                markInterrupted(wav)
                wav.name
            }.getOrNull()
        }
        return "Repaired after a crash: ${fixed.joinToString()}\n"
    }

    /** Leaves a note beside a repaired take so it is never mistaken for a clean one. */
    private fun markInterrupted(wav: File) {
        val json = JSONObject()
            .put("file", wav.name)
            .put("auto_flags", JSONArray().put(TakeFlags.INTERRUPTED))
            .put("repaired_from_part", true)
            .put("repaired_at_utc", utcNow())
        FieldPaths.writeAtomic(File(wav.path.removeSuffix(".wav") + ".json"), json.toString(2))
    }

    private fun runProbe() {
        thread(name = "field-probe") {
            val result = runCatching { audio.probe(this) }
            ui.post {
                result.onSuccess { p ->
                    probe = p
                    showProbe(p)
                    recordButton.isEnabled = true
                }.onFailure { e ->
                    probeText.text = repairedNote + "The microphone would not open.\n${e.message}"
                }
            }
        }
    }

    private fun showProbe(p: AudioCapture.Probe) {
        val dir = FieldPaths.probeDir(this).apply { mkdirs() }
        val freeBytes = StatFs(dir.path).availableBytes
        val freeMin = freeBytes / (p.rateActual * 2L) / 60
        probeText.text = buildString {
            append(repairedNote)
            append("Device    ${Build.MANUFACTURER} ${Build.MODEL}\n")
            append("Android   ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})\n")
            append("App       ${appVersion().first}\n")
            append("Rate      ${p.rateRequested} asked, ${p.rateActual} granted" +
                (p.rateDevice?.let { ", mic side $it" } ?: "") + "\n")
            append("Source    ${p.source}\n")
            append("Unproc.   ${if (p.unprocessedSupported) "supported" else "not supported"}\n")
            append("NS        ${p.effects.ns}\n")
            append("AGC       ${p.effects.agc}\n")
            append("AEC       ${p.effects.aec}\n")
            append("Buffer    ${"%.2f".format(Locale.US, p.bufferBytes / (p.rateActual * 2.0))} s\n")
            append("Free      ${freeBytes / 1_000_000} MB, about $freeMin min of audio\n")
            append("\n${p.rateActual / 1000} kHz · ${p.source} · NS ${p.effects.ns} · AGC ${p.effects.agc} · AEC ${p.effects.aec}")
        }
        if (p.rateActual < 48_000) {
            rateBanner.text = "Recording at ${p.rateActual} Hz. Below 48 kHz. High sounds are lost."
            rateBanner.visibility = View.VISIBLE
        }
    }

    // ------------------------------------------------------------------- take

    /** 5 s silent countdown, so the phone can be set down and left alone. */
    private fun startCountdown() {
        if (!FieldPaths.recording.compareAndSet(false, true)) return // one recorder at a time
        recordButton.isEnabled = false
        backDuringTake.isEnabled = true
        resultText.visibility = View.GONE
        counterText.visibility = View.VISIBLE
        var left = PRE_ROLL_S
        val tick = object : Runnable {
            override fun run() {
                if (left > 0) {
                    counterText.text = left.toString()
                    left--
                    ui.postDelayed(this, 1000)
                } else {
                    countdown = null
                    startTake()
                }
            }
        }
        countdown = tick
        tick.run()
    }

    private fun startTake() {
        val dir = FieldPaths.probeDir(this).apply { mkdirs() }
        val wav = nextProbeFile(dir)
        val startedAt = utcNow()
        counterText.text = TAKE_S.toInt().toString()
        thread(name = "field-take") {
            val result = runCatching {
                audio.recordToFile(this, wav, TAKE_S) { _, got, target ->
                    // recordToFile clears its cancel flag when it starts; a pause in
                    // that gap is caught here, as in FieldActivity.
                    if (paused) audio.cancel()
                    // Count down whole seconds left, driven by the samples, not a timer.
                    val rate = (target / TAKE_S).toLong().coerceAtLeast(1)
                    val left = ((target - got + rate - 1) / rate).toString()
                    ui.post { if (counterText.text != left) counterText.text = left }
                }
            }
            val saved = result.mapCatching { take -> take to writeTakeJson(take, startedAt) }
            ui.post {
                endTakeUi()
                vibrateOnce() // only after the recorder has stopped
                saved.onSuccess { (take, sha) -> showResult(take, sha) }
                    .onFailure { e -> showError(e) }
            }
        }
    }

    private fun endTakeUi() {
        FieldPaths.recording.set(false)
        backDuringTake.isEnabled = false
        counterText.visibility = View.GONE
        recordButton.isEnabled = probe != null
    }

    /** probe_a1.wav, probe_a2.wav, ... never reusing a number, .part included. */
    private fun nextProbeFile(dir: File): File {
        var n = 1
        while (File(dir, "probe_a$n.wav").exists() || File(dir, "probe_a$n.wav.part").exists()) n++
        return File(dir, "probe_a$n.wav")
    }

    /** Writes the take record beside the WAV. Field names follow machine.json takes. Returns the WAV hash. */
    private fun writeTakeJson(t: AudioCapture.FileTake, startedAt: String): String {
        val sha = FieldPaths.sha256(t.file)
        val json = JSONObject()
            .put("schema", "deze1.probe/1")
            .put("file", t.file.name)
            .put("wav_sha256", sha)
            .put("rate_requested", t.probe.rateRequested)
            .put("rate_actual", t.probe.rateActual)
            .put("source", t.probe.source.name)
            .put("unprocessed_supported", t.probe.unprocessedSupported)
            .put("effects", JSONObject().put("ns", t.probe.effects.ns).put("agc", t.probe.effects.agc).put("aec", t.probe.effects.aec))
            .put("buffer_bytes", t.probe.bufferBytes)
            .put("rate_device", t.probe.rateDevice ?: JSONObject.NULL)
            .put("client_silenced", t.probe.clientSilenced ?: JSONObject.NULL)
            .put("stop_reason", t.stopReason)
            .put("samples_expected", t.samplesExpected)
            .put("samples_got", t.samplesGot)
            .put("duration_s", round(t.durationS, 4))
            .put("elapsed_clock_s", round(t.elapsedClockS, 4))
            .put("peak_dbfs", round(t.peakDbfs, 1))
            .put("rms_dbfs", round(t.rmsDbfs, 1))
            .put("clipped_frac", round(t.clippedFrac, 6))
            .put("max_zero_run_s", round(t.maxZeroRunS, 4))
            .put("read_error", t.readError ?: JSONObject.NULL)
            .put("auto_flags", JSONArray(t.autoFlags))
            .put("started_at_utc", startedAt)
            .put("device", "${Build.MANUFACTURER} ${Build.MODEL}, Android ${Build.VERSION.RELEASE}")
            .put("app", appVersion().let { (name, code) -> JSONObject().put("version_name", name).put("version_code", code) })
        FieldPaths.writeAtomic(File(t.file.path.removeSuffix(".wav") + ".json"), json.toString(2))
        return sha
    }

    private fun showResult(t: AudioCapture.FileTake, sha: String) {
        resultText.visibility = View.VISIBLE
        resultText.text = buildString {
            append("${t.file.name}\n")
            append("Length    ${"%.3f".format(Locale.US, t.durationS)} s\n")
            append("Samples   ${t.samplesGot} of ${t.samplesExpected}\n")
            append("Clock     ${"%.3f".format(Locale.US, t.elapsedClockS)} s\n")
            append("Peak      ${"%.1f".format(Locale.US, t.peakDbfs)} dBFS\n")
            append("RMS       ${"%.1f".format(Locale.US, t.rmsDbfs)} dBFS\n")
            append("Clipped   ${"%.4f".format(Locale.US, t.clippedFrac * 100)} %\n")
            append("Zero run  ${"%.3f".format(Locale.US, t.maxZeroRunS)} s\n")
            append("SHA-256   ${sha.take(16)}\n\n")
            if (t.autoFlags.isEmpty()) append("No flags.")
            else t.autoFlags.forEach { append(TakeFlags.describe(it)).append('\n') }
        }
        resultText.setTextColor(getColor(if (t.autoFlags.isEmpty()) R.color.field_text else R.color.field_red))
    }

    private fun showError(e: Throwable) {
        resultText.visibility = View.VISIBLE
        resultText.setTextColor(getColor(R.color.field_red))
        resultText.text = "The take failed.\n${e.message}"
    }

    private fun vibrateOnce() {
        val v: Vibrator = if (Build.VERSION.SDK_INT >= 31) {
            (getSystemService(VibratorManager::class.java)).defaultVibrator
        } else {
            @Suppress("DEPRECATION") getSystemService(Vibrator::class.java)
        }
        runCatching { v.vibrate(VibrationEffect.createOneShot(120, VibrationEffect.DEFAULT_AMPLITUDE)) }
    }

    /** versionName and versionCode from the installed package. */
    private fun appVersion(): Pair<String, Long> {
        val info = packageManager.getPackageInfo(packageName, 0)
        val code = if (Build.VERSION.SDK_INT >= 28) info.longVersionCode else @Suppress("DEPRECATION") info.versionCode.toLong()
        return (info.versionName ?: "?") to code
    }

    private fun applyInsets() {
        val root = findViewById<View>(R.id.fieldRoot)
        val l = root.paddingLeft; val t = root.paddingTop; val r = root.paddingRight; val b = root.paddingBottom
        ViewCompat.setOnApplyWindowInsetsListener(root) { v, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            v.setPadding(l + bars.left, t + bars.top, r + bars.right, b + bars.bottom)
            insets
        }
    }

    companion object {
        const val PRE_ROLL_S = 5
        const val TAKE_S = 30.0

        private fun round(x: Double, places: Int): Double {
            val f = Math.pow(10.0, places.toDouble())
            return Math.round(x * f) / f
        }

        fun utcNow(): String = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US)
            .apply { timeZone = TimeZone.getTimeZone("UTC") }
            .format(Date())
    }
}
