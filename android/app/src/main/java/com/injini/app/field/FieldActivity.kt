package com.injini.app.field

import android.Manifest
import android.bluetooth.BluetoothManager
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Typeface
import android.app.NotificationManager
import android.os.BatteryManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.StatFs
import android.os.SystemClock
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.provider.Settings
import android.text.Editable
import android.text.SpannableStringBuilder
import android.text.Spanned
import android.text.TextWatcher
import android.text.style.ForegroundColorSpan
import android.text.style.RelativeSizeSpan
import android.text.style.StyleSpan
import android.util.Log
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.CheckBox
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import com.google.android.material.button.MaterialButton
import com.google.android.material.button.MaterialButtonToggleGroup
import com.google.android.material.chip.Chip
import com.google.android.material.chip.ChipGroup
import com.injini.app.AudioCapture
import com.injini.app.R
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.concurrent.thread

/**
 * Field round (Deze-1), Installs 2 and 3: consent, takes, wait and verdict.
 *
 * Flow per PLAN section 2: round start (pre-flight, mechanic consent,
 * withdraw contact) once, then per machine: owner consent, receipt, quick
 * facts, T0, T1, the blind verdict during the 5-minute wait, T2, done. On
 * launch the open machine reopens at its exact step. Consent issues the machine ID. Without Agree there is
 * no machine folder, so no take screen and no recording. Field mode never
 * scores anything.
 *
 * Files are handled by [FieldStore]. This class only draws panels and runs
 * the recorder. Stability rules from PLAN section 4: portrait, screen kept
 * on, one recorder per process, Back blocked during a take, and a pause
 * mid-take ends it as interrupted with a redo offered.
 */
class FieldActivity : AppCompatActivity() {

    private enum class Screen { ERROR, ROUND_START, HOME, OWNER, RECEIPT, FACTS, TAKE, VERDICT, DONE }

    private lateinit var store: FieldStore
    private lateinit var header: TextView
    private lateinit var panelHost: FrameLayout
    private lateinit var overlay: View
    private lateinit var overlayTitle: TextView
    private lateinit var phaseText: TextView
    private lateinit var phaseSub: TextView
    private lateinit var counterText: TextView
    private lateinit var cueText: TextView

    private val audio = AudioCapture()
    private val ui = Handler(Looper.getMainLooper())
    private var probe: AudioCapture.Probe? = null
    private var probeError: String? = null
    private var repaired: List<String> = emptyList()
    private var screen = Screen.HOME
    private var panel: View? = null
    private var refreshPanel: (() -> Unit)? = null

    @Volatile private var paused = false
    private var taking = false
    private var countdown: Runnable? = null
    /** The machine the running countdown belongs to. */
    private var countdownMachine: String? = null
    private var ticker: Runnable? = null
    /** End time of each take recorded in this process, by file name: (UTC millis, elapsedRealtime ms). */
    private val takeEnds = HashMap<String, Pair<Long, Long>>()

    /** Clicks on a new panel are ignored this long, so a double tap cannot act on the next screen. */
    private var panelShownAt = 0L
    /** The machine whose countdown a pause cancelled. Its screen is redrawn on resume. */
    private var reopenOnResume: String? = null
    /** One 20sp line for the next take panel: a failed take, a crash repair, the early-T2 hint. */
    private var notice: String? = null

    /**
     * The T2 unlock watch runs at activity level, whatever panel is up, so
     * the one vibration at 5:00 is not lost on Facts, Home or Done.
     * [watchMachine] is the machine waiting for T2 and its t1_end.
     */
    private var watchMachine: Pair<String, JSONObject>? = null
    private val buzzedFor = HashSet<String>()
    private val unlockWatch = object : Runnable {
        override fun run() {
            watchMachine?.let { (id, t1End) ->
                val since = waitSince(t1End)
                if (since >= FieldStore.T2_WAIT_S && id !in buzzedFor) {
                    buzzedFor += id
                    // Never vibrate while the mic is open: it would be in the take.
                    if (!taking) vibrate(600)
                }
            }
            ui.postDelayed(this, 1000)
        }
    }

    private val askMic = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) runProbe() else { probeError = "The microphone is needed. Allow it in Settings."; refreshPanel?.invoke() }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.field_activity)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        header = findViewById(R.id.headerText)
        panelHost = findViewById(R.id.panelHost)
        overlay = findViewById(R.id.takeOverlay)
        overlayTitle = findViewById(R.id.overlayTitle)
        phaseText = findViewById(R.id.phaseText)
        phaseSub = findViewById(R.id.phaseSub)
        counterText = findViewById(R.id.counterText)
        cueText = findViewById(R.id.cueText)
        applyInsets()

        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                when {
                    taking -> Unit // Back does nothing during a countdown or a take.
                    screen in setOf(Screen.HOME, Screen.ROUND_START, Screen.ERROR) -> finish()
                    else -> guarded { showHome() }
                }
            }
        })

        val (name, code) = appVersion()
        val root = try {
            FieldPaths.root(this)
        } catch (e: Exception) {
            // Shared storage is not mounted. Nothing can be recorded or saved.
            showStop("The phone's storage is not available. Restart the phone, then open Field round again.\n\n${e.message}")
            return
        }
        store = FieldStore(root, FieldPaths.privateRoot(this), FieldStore.AppInfo(name, code))
        guarded {
            // Repair crashed takes before anything is drawn, never while a take runs.
            if (!FieldPaths.recording.get()) repaired = store.recover()
            if (store.loadRound() == null) {
                showRoundStart()
            } else {
                // Resume on launch: the open machine reopens at its exact step,
                // so a kill or a reboot during the wait lands back on the count.
                val open = store.openMachineId()
                if (open == null) showHome() else {
                    if (repaired.isNotEmpty()) notice =
                        "Repaired after a crash: ${repaired.joinToString()}. Marked interrupted."
                    resume(open)
                }
            }
        }
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
            runProbe()
        } else {
            askMic.launch(Manifest.permission.RECORD_AUDIO)
        }
    }

    override fun onResume() {
        super.onResume()
        paused = false
        if (!::store.isInitialized) return
        ui.removeCallbacks(unlockWatch)
        ui.post(unlockWatch)
        // The mic may have been busy at launch (a call, a voice note). Try again.
        if (probe == null && !taking && !FieldPaths.recording.get() &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
        ) runProbe()
        val reopen = reopenOnResume
        reopenOnResume = null
        if (reopen != null && !taking) {
            // A countdown was cancelled by the pause. Redraw the machine so the
            // T2 wait ticks again and the buttons match the time.
            guarded { resume(reopen) }
        } else if (!taking) {
            refreshPanel?.invoke()
        }
    }

    override fun onPause() {
        super.onPause()
        paused = true
        ui.removeCallbacks(unlockWatch)
        // A pause during the countdown cancels it. During a take it ends the
        // take, which comes back flagged interrupted with a redo offered.
        countdown?.let {
            ui.removeCallbacks(it); countdown = null
            reopenOnResume = countdownMachine
            endTakeUi()
        }
        if (taking) audio.cancel()
    }

    override fun onDestroy() {
        super.onDestroy()
        stopTicker()
        ui.removeCallbacks(unlockWatch)
    }

    /** Runs [block]; a damaged file stops the app on the error panel, anything else shows a short message. */
    private fun guarded(block: () -> Unit) {
        try {
            block()
        } catch (e: FieldStore.BadFileException) {
            showError(e)
        } catch (e: Exception) {
            Toast.makeText(this, e.message ?: e.toString(), Toast.LENGTH_LONG).show()
        }
    }

    private fun setPanel(layout: Int, s: Screen): View {
        stopTicker()
        refreshPanel = null
        screen = s
        panelShownAt = SystemClock.uptimeMillis()
        // Screens where names are typed stay out of Recents snapshots and screenshots.
        if (s == Screen.OWNER || s == Screen.ROUND_START) window.addFlags(WindowManager.LayoutParams.FLAG_SECURE)
        else window.clearFlags(WindowManager.LayoutParams.FLAG_SECURE)
        panelHost.removeAllViews()
        val v = LayoutInflater.from(this).inflate(layout, panelHost, false)
        panelHost.addView(v)
        panel = v
        return v
    }

    private fun <T : View> v(id: Int): T = panel!!.findViewById(id)

    /** True once the panel has been up long enough that a tap is meant for it. */
    private fun panelSettled() = SystemClock.uptimeMillis() - panelShownAt >= TAP_GUARD_MS

    /** A click handler that ignores taps landing in the first moments of a new panel. */
    private fun View.onTap(f: () -> Unit) = setOnClickListener { if (panelSettled()) f() }

    // ------------------------------------------------------------------ error

    private fun showError(e: FieldStore.BadFileException) {
        showStop("A field file is damaged. The app has not changed it and will not write over it.\n\n" +
            "${e.file.path}\n\n${e.cause?.message ?: ""}\n\n" +
            "Pull the phone's files to the laptop before going on.")
    }

    /** The stop panel: nothing more can be done in the app until the cause is fixed. */
    private fun showStop(message: String) {
        setPanel(R.layout.field_error, Screen.ERROR)
        header.text = "Stop"
        v<TextView>(R.id.errorText).text = message
    }

    // ------------------------------------------------------------- pre-flight

    /** True while a probe runs, so onCreate and onResume never open two recorders at once. */
    private var probing = false

    private fun runProbe() {
        if (probing || FieldPaths.recording.get()) return
        probing = true
        thread(name = "field-probe") {
            val result = runCatching { audio.probe(this) }
            ui.post {
                probing = false
                result.onSuccess { probe = it; probeError = null; Log.i("FieldActivity", "probe: $it") }
                    .onFailure { probeError = "The microphone would not open. ${it.message}" }
                if (!taking) refreshPanel?.invoke()
            }
        }
    }

    private fun freeBytes(): Long {
        val dir = store.root.apply { mkdirs() }
        return StatFs(dir.path).availableBytes
    }

    /** Fills the strip in the current panel. Returns true when the round is blocked. */
    private fun bindPreflight(): Boolean {
        val chips = v<ChipGroup>(R.id.preflightChips)
        chips.removeAllViews()

        val battery = registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val level = battery?.let {
            val l = it.getIntExtra(BatteryManager.EXTRA_LEVEL, -1); val s = it.getIntExtra(BatteryManager.EXTRA_SCALE, 100)
            if (l >= 0 && s > 0) l * 100 / s else -1
        } ?: -1
        val plugged = (battery?.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) ?: 0) != 0
        addChip(chips, "Battery $level%" + if (plugged) ", cable in" else "",
            if (level in 0..39 || plugged) Tone.AMBER else Tone.OK, Settings.ACTION_BATTERY_SAVER_SETTINGS)

        val nm = getSystemService(NotificationManager::class.java)
        val dnd = nm.currentInterruptionFilter > NotificationManager.INTERRUPTION_FILTER_ALL
        addChip(chips, if (dnd) "Do Not Disturb on" else "Do Not Disturb off",
            if (dnd) Tone.OK else Tone.AMBER, "android.settings.ZEN_MODE_SETTINGS")

        // No permission is needed to ask whether Bluetooth is on at this target SDK.
        val bt = runCatching { getSystemService(BluetoothManager::class.java)?.adapter?.isEnabled == true }.getOrDefault(false)
        addChip(chips, if (bt) "Bluetooth on" else "Bluetooth off",
            if (bt) Tone.AMBER else Tone.OK, Settings.ACTION_BLUETOOTH_SETTINGS)

        val free = freeBytes()
        val rate = probe?.rateActual ?: 48_000
        val minutes = free / (rate * 2L) / 60
        val blocked = free < FieldStore.MIN_FREE_BYTES
        addChip(chips, "Free ${free / 1_000_000} MB, $minutes min",
            if (blocked) Tone.RED else Tone.OK, Settings.ACTION_INTERNAL_STORAGE_SETTINGS)

        val line = v<TextView>(R.id.probeLine)
        val p = probe
        line.text = when {
            p != null -> "${p.rateActual / 1000} kHz" +
                (p.rateDevice?.takeIf { it != p.rateActual }?.let { " (mic ${it / 1000} kHz)" } ?: "") +
                " · ${p.source} · NS ${p.effects.ns} · AGC ${p.effects.agc} · AEC ${p.effects.aec}"
            probeError != null -> probeError
            else -> "Opening the microphone."
        }
        val lowest = p?.let { minOf(it.rateActual, it.rateDevice ?: it.rateActual) } ?: 0
        line.setTextColor(getColor(if (lowest >= 48_000) R.color.field_text else R.color.field_red))
        line.setOnClickListener {
            if (!FieldPaths.recording.get()) startActivity(Intent(this, FieldProbeActivity::class.java))
        }

        val block = v<TextView>(R.id.preflightBlock)
        block.visibility = if (blocked) View.VISIBLE else View.GONE
        block.text = "Under 300 MB free. The round is blocked. Free some space first."
        return blocked
    }

    private enum class Tone { OK, AMBER, RED }

    private fun addChip(group: ChipGroup, text: String, tone: Tone, settingsAction: String) {
        val chip = Chip(this)
        chip.text = text
        chip.textSize = 20f
        chip.isCheckable = false
        val (bg, fg) = when (tone) {
            Tone.OK -> R.color.field_card to R.color.field_text
            Tone.AMBER -> R.color.band_load to R.color.field_text
            Tone.RED -> R.color.field_red to R.color.field_bg
        }
        chip.chipBackgroundColor = ColorStateList.valueOf(getColor(bg))
        chip.setTextColor(getColor(fg))
        if (tone != Tone.OK) chip.setOnClickListener {
            runCatching { startActivity(Intent(settingsAction)) }
                .onFailure { runCatching { startActivity(Intent(Settings.ACTION_SETTINGS)) } }
        }
        group.addView(chip)
    }

    // ------------------------------------------------------------ round start

    private fun showRoundStart() {
        val p = setPanel(R.layout.field_round_start, Screen.ROUND_START)
        header.text = "Field round. Start"
        val text = ConsentTexts.load(this, ConsentTexts.Kind.MECHANIC)
        val ownerText = ConsentTexts.load(this, ConsentTexts.Kind.OWNER)
        v<TextView>(R.id.consentBody).text = styledBody(text.parsed.body)

        val needed = addTicks(v(R.id.needHost), text.parsed.ticks.filter { it.kind == ConsentTexts.TickKind.NEEDED }, "Needed. Both.")
        val optional = addTicks(v(R.id.optHost), text.parsed.ticks.filter { it.kind == ConsentTexts.TickKind.OPTIONAL }, null)
        val choices = text.parsed.ticks.filter { it.kind == ConsentTexts.TickKind.CHOICE }
        v<MaterialButton>(R.id.creditNameBtn).text = choices[0].text
        v<MaterialButton>(R.id.creditAnonBtn).text = choices[1].text
        val creditGroup = v<MaterialButtonToggleGroup>(R.id.creditGroup)
        val creditName = v<EditText>(R.id.creditNameEdit)
        val explained = bindExplained()
        val withdraw = v<EditText>(R.id.withdrawEdit)
        val attest = v<CheckBox>(R.id.attestCheck)
        val start = v<MaterialButton>(R.id.startRoundButton)

        fun consent() = FieldStore.MechanicConsent(
            judge = needed[0].isChecked,
            publishJudgements = needed[1].isChecked,
            film = optional.firstOrNull()?.isChecked == true,
            credit = when (creditGroup.checkedButtonId) { R.id.creditNameBtn -> "name"; R.id.creditAnonBtn -> "anon"; else -> null },
            creditName = creditName.text.toString(),
            explainedIn = explained.first(),
            explainedInOther = explained.second(),
            researcherAttested = attest.isChecked,
        )

        lateinit var update: () -> Unit
        update = {
            creditName.visibility = if (creditGroup.checkedButtonId == R.id.creditNameBtn) View.VISIBLE else View.GONE
            val blocked = bindPreflight()
            start.isEnabled = !blocked && probe != null && consent().isComplete() && withdraw.text.isNotBlank()
        }
        refreshPanel = update
        (needed + optional + attest).forEach { it.setOnCheckedChangeListener { _, _ -> update() } }
        creditGroup.addOnButtonCheckedListener { _, _, _ -> update() }
        v<MaterialButtonToggleGroup>(R.id.explainedGroup).addOnButtonCheckedListener { _, _, _ -> update() }
        listOf(creditName, withdraw, v<EditText>(R.id.explainedOtherEdit)).forEach { it.afterChange(update) }
        update()

        start.onTap {
            guarded {
                val pr = probe ?: return@guarded
                store.startRound(
                    consent(),
                    FieldStore.TextPin(text.version, text.sha256, text.language),
                    FieldStore.TextPin(ownerText.version, ownerText.sha256, ownerText.language),
                    withdraw.text.toString(),
                    device(),
                    FieldStore.AudioProbeInfo(pr.rateRequested, pr.rateActual, pr.source.name,
                        pr.unprocessedSupported, pr.effects.ns, pr.effects.agc, pr.effects.aec, pr.rateDevice),
                )
                showHome()
            }
        }
        v<MaterialButton>(R.id.mechNoButton).onTap {
            // Nothing is written. Without the mechanic there is no ground truth; the paper kit takes over.
            Toast.makeText(this, "No round started. Nothing was saved.", Toast.LENGTH_LONG).show()
            finish()
        }
        p.findViewById<ScrollView>(R.id.scroll).scrollTo(0, 0)
    }

    // ------------------------------------------------------------------- home

    private fun showHome() {
        setPanel(R.layout.field_home, Screen.HOME)
        header.text = "Round ${FieldStore.ROUND_ID}. Harare"
        val list = v<LinearLayout>(R.id.machineList)
        val newMachine = v<MaterialButton>(R.id.newMachineButton)
        val note = v<TextView>(R.id.repairedText)
        if (repaired.isNotEmpty()) {
            note.visibility = View.VISIBLE
            note.text = "Repaired after a crash: ${repaired.joinToString()}. Marked interrupted. Open the machine to choose Clean or Redo."
        }

        list.removeAllViews()
        val machines = store.listMachines()
        // Keep the T2 unlock watch running while Rairo is on the round list.
        machines.lastOrNull { store.nextStep(it) != FieldStore.Step.DONE }?.let { watchFor(it) }
        if (machines.isEmpty()) list.addView(textRow("No machines yet.", null))
        for (m in machines) {
            val id = m.getString("machine_id")
            val sb = SpannableStringBuilder()
            sb.bold("$id  ${factsLine(m)}\n")
            store.statusDots(m).forEachIndexed { i, (name, done) ->
                if (i > 0) sb.append("  ")
                val start = sb.length
                sb.append(if (done) "●" else "○")
                sb.setSpan(ForegroundColorSpan(getColor(if (done) R.color.field_green else R.color.field_dim)),
                    start, sb.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                sb.append(" $name")
            }
            list.addView(textRow(sb) { guarded { resume(id) } })
        }

        val update = {
            val blocked = bindPreflight()
            newMachine.isEnabled = !blocked && probe != null
        }
        refreshPanel = update
        update()
        newMachine.onTap { guarded { showOwnerConsent() } }
    }

    private fun textRow(text: CharSequence, onClick: (() -> Unit)?): TextView = TextView(this).apply {
        this.text = text
        textSize = 20f
        setTextColor(getColor(R.color.field_text))
        setBackgroundColor(getColor(R.color.field_card))
        val pad = dp(12)
        setPadding(pad, pad, pad, pad)
        minHeight = dp(72)
        layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            .apply { topMargin = dp(8) }
        if (onClick != null) onTap { onClick() }
    }

    /** Opens a machine at its exact step. */
    private fun resume(id: String) {
        val m = store.loadMachine(id)
        if (!consentGate(m)) return
        when (store.nextStep(m)) {
            FieldStore.Step.RECEIPT -> showReceipt(id)
            FieldStore.Step.RESULT -> showTake(id, store.pendingTake(m)!!.getString("take"))
            FieldStore.Step.T0 -> showTake(id, "T0")
            FieldStore.Step.T1 -> showTake(id, "T1")
            FieldStore.Step.VERDICT -> showVerdict(id)
            FieldStore.Step.T2 -> showTake(id, "T2")
            FieldStore.Step.DONE -> showDone(id)
        }
    }

    /**
     * Every machine screen is reached through [resume], and every take starts
     * through [startTake]. Both stop here when the owner's consent record is
     * missing from the phone or no longer matches the hash in machine.json.
     */
    private fun consentGate(m: JSONObject): Boolean {
        if (store.consentOk(m)) return true
        val id = m.optString("machine_id")
        val cid = m.optJSONObject("consent")?.optString("consent_id") ?: "?"
        showStop("The consent record for $id ($cid) is missing from this phone, or it has changed.\n\n" +
            "Nothing more can be recorded for $id.\n\n" +
            "Pull the phone's files to the laptop and check the consent before going on.")
        return false
    }

    // ---------------------------------------------------------- owner consent

    private fun showOwnerConsent() {
        val p = setPanel(R.layout.field_owner_consent, Screen.OWNER)
        header.text = "New machine. Consent"
        val text = ConsentTexts.load(this, ConsentTexts.Kind.OWNER)
        v<TextView>(R.id.consentBody).text = styledBody(text.parsed.body)
        val needed = addTicks(v(R.id.needHost), text.parsed.ticks.filter { it.kind == ConsentTexts.TickKind.NEEDED }, "Needed. All three.")
        val optional = addTicks(v(R.id.optHost), text.parsed.ticks.filter { it.kind == ConsentTexts.TickKind.OPTIONAL }, null)
        val role = v<MaterialButtonToggleGroup>(R.id.roleGroup)
        val explained = bindExplained()
        val name = v<EditText>(R.id.ownerNameEdit)
        val attest = v<CheckBox>(R.id.attestCheck)
        val agree = v<MaterialButton>(R.id.agreeButton)

        fun consent() = FieldStore.OwnerConsent(
            signerIs = when (role.checkedButtonId) { R.id.roleOwner -> "owner"; R.id.roleAuthorised -> "authorised"; else -> null },
            ownOrAuthorised = needed[0].isChecked,
            recordAndFacts = needed[1].isChecked,
            publishCcBy4 = needed[2].isChecked,
            photo = optional[0].isChecked,
            film = optional[1].isChecked,
            explainedIn = explained.first(),
            explainedInOther = explained.second(),
            signerName = name.text.toString(),
            researcherAttested = attest.isChecked,
        )

        val update = { agree.isEnabled = consent().isComplete() && freeBytes() >= FieldStore.MIN_FREE_BYTES }
        refreshPanel = update
        (needed + optional + attest).forEach { it.setOnCheckedChangeListener { _, _ -> update() } }
        role.addOnButtonCheckedListener { _, _, _ -> update() }
        v<MaterialButtonToggleGroup>(R.id.explainedGroup).addOnButtonCheckedListener { _, _, _ -> update() }
        v<EditText>(R.id.explainedOtherEdit).afterChange(update)
        update()

        agree.onTap {
            guarded {
                val id = store.agree(consent(), FieldStore.TextPin(text.version, text.sha256, text.language))
                showReceipt(id)
            }
        }
        // "Owner said no": nothing is written and no ID is used.
        v<MaterialButton>(R.id.ownerNoButton).onTap { guarded { showHome() } }
        p.findViewById<ScrollView>(R.id.scroll).scrollTo(0, 0)
    }

    // ---------------------------------------------------------------- receipt

    private fun showReceipt(id: String) {
        setPanel(R.layout.field_receipt, Screen.RECEIPT)
        val m = store.loadMachine(id)
        header.text = machineHeader(m)
        val c = store.ownerConsent(m) ?: throw java.io.IOException("Consent record missing for $id")
        val scopes = c.getJSONObject("scopes")
        v<TextView>(R.id.receiptId).text = id
        // The date the owner agreed, not today: a receipt reopened later must not move.
        v<TextView>(R.id.receiptDate).text =
            SimpleDateFormat("d MMMM yyyy", Locale.UK).format(Date(parseUtc(c.optString("signed_at_utc"))))
        fun yn(b: Boolean) = if (b) "Yes" else "No"
        v<TextView>(R.id.receiptChoices).text = buildString {
            append("Agreed by: ${if (c.optString("signer_is") == "owner") "the owner" else "a person the owner authorised"}\n")
            append("Recording and machine facts: ${yn(scopes.optBoolean("record_and_facts"))}\n")
            append("Public release under CC BY 4.0: ${yn(scopes.optBoolean("publish_cc_by_4"))}\n")
            append("Photo of the machine: ${yn(scopes.optBoolean("photo"))}\n")
            append("Short film: ${yn(scopes.optBoolean("film"))}\n")
            append("Explained in: ${explainedLabel(c)}")
        }
        val contact = store.withdrawContact() ?: "(no contact saved)"
        v<TextView>(R.id.receiptWithdraw).text =
            "To withdraw until 12 December 2026, call Rairo on $contact. Give the ID $id."
        v<MaterialButton>(R.id.continueButton).onTap { guarded { showFacts(id) } }
    }

    // ------------------------------------------------------------------ facts

    private val categories = linkedMapOf(
        R.id.catVehicle to "Vehicle", R.id.catGenerator to "Generator", R.id.catPump to "Pump", R.id.catOther to "Other")
    private val fuels = linkedMapOf(R.id.fuelPetrol to "Petrol", R.id.fuelDiesel to "Diesel", R.id.fuelUnsure to "Not sure")
    private val loadFor = mapOf(
        "Vehicle" to "Fast idle, about 2,000 rpm", "Generator" to "Named load on", "Pump" to "Pumping", "Other" to "")

    private fun showFacts(id: String) {
        setPanel(R.layout.field_facts, Screen.FACTS)
        val m = store.loadMachine(id)
        header.text = machineHeader(m)
        val cat = v<MaterialButtonToggleGroup>(R.id.categoryGroup)
        val fuel = v<MaterialButtonToggleGroup>(R.id.fuelGroup)
        val unit = v<MaterialButtonToggleGroup>(R.id.unitGroup)
        val load = v<EditText>(R.id.loadEdit)
        val make = v<EditText>(R.id.makeEdit)
        val year = v<EditText>(R.id.yearEdit)
        val usage = v<EditText>(R.id.usageEdit)
        val go = v<MaterialButton>(R.id.toTakesButton)

        m.optJSONObject("facts")?.let { f ->
            categories.entries.firstOrNull { it.value == f.optString("category") }?.let { cat.check(it.key) }
            fuels.entries.firstOrNull { it.value == f.optString("fuel") }?.let { fuel.check(it.key) }
            load.setText(f.optString("load_used"))
            make.setText(f.optString("make_model"))
            if (!f.isNull("year")) year.setText(f.optInt("year").toString())
            if (!f.isNull("usage")) usage.setText(f.optLong("usage").toString())
            unit.check(if (f.optString("usage_unit") == "km") R.id.unitKm else R.id.unitHours)
        } ?: unit.check(R.id.unitHours)

        val update = { go.isEnabled = cat.checkedButtonId != View.NO_ID && fuel.checkedButtonId != View.NO_ID }
        cat.addOnButtonCheckedListener { _, checkedId, isChecked ->
            if (isChecked) {
                // Pre-fill the load from the category, unless Rairo typed his own.
                val c = categories[checkedId]
                if (load.text.isBlank() || load.text.toString() in loadFor.values) load.setText(loadFor[c] ?: "")
                unit.check(if (c == "Vehicle") R.id.unitKm else R.id.unitHours)
            }
            update()
        }
        fuel.addOnButtonCheckedListener { _, _, _ -> update() }
        update()

        go.onTap {
            guarded {
                val facts = JSONObject()
                    .put("category", categories[cat.checkedButtonId])
                    .put("fuel", fuels[fuel.checkedButtonId])
                    .put("make_model", make.text.toString().trim())
                    .put("year", year.text.toString().toIntOrNull() ?: JSONObject.NULL)
                    .put("usage", usage.text.toString().toLongOrNull() ?: JSONObject.NULL)
                    .put("usage_unit", if (unit.checkedButtonId == R.id.unitKm) "km" else "hours")
                    .put("load_used", load.text.toString().trim())
                store.saveFacts(id, facts)
                resume(id)
            }
        }
    }

    // ------------------------------------------------------------------- take

    private fun showTake(id: String, take: String) {
        setPanel(R.layout.field_take, Screen.TAKE)
        val m = store.loadMachine(id)
        header.text = machineHeader(m)
        val title = v<TextView>(R.id.takeTitle)
        val instr = v<TextView>(R.id.takeInstruction)
        val record = v<MaterialButton>(R.id.recordButton)
        title.text = when (take) { "T0" -> "T0 room, 10 s"; "T1" -> "T1 sweep, 30 s"; else -> "T2 re-check, 30 s" }
        instr.text = when (take) {
            "T0" -> "Engine off. Nobody speaks."
            "T1" -> "Engine warm. Nobody speaks.\nIdle 0 to 10. Load 10 to 20: ${loadText(m)}. Release 20 to 30."
            else -> "Put the phone back on the $id tape. Same spot, same load. Nobody speaks."
        }
        val rateBanner = v<TextView>(R.id.rateBanner)
        // One-shot message from the last action, shown at 20sp instead of a toast.
        notice?.let { n ->
            v<TextView>(R.id.noticeText).apply { visibility = View.VISIBLE; text = n }
            notice = null
        }

        val pending = store.pendingTake(m)
        if (pending != null && pending.getString("take") == take) {
            showResult(id, pending)
            return
        }

        record.text = "Record $take"
        record.onTap { startCountdown(id, take, early = false) }
        if (take == "T2") bindT2Wait(id, m, record)
        val micText = v<TextView>(R.id.micText)
        val micRetry = v<MaterialButton>(R.id.micRetryButton)
        micRetry.onTap { micText.text = "Opening the microphone."; runProbe() }
        val update = {
            val p = probe
            // The rate banner uses the device-side rate when the phone reports it.
            val low = p?.let { minOf(it.rateActual, it.rateDevice ?: it.rateActual) }
            if (low != null && low < 48_000) {
                rateBanner.visibility = View.VISIBLE
                rateBanner.text = "Recording at $low Hz. Below 48 kHz. High sounds are lost."
            } else rateBanner.visibility = View.GONE
            // Without a probe Record stays grey. Say why and offer a retry.
            micText.visibility = if (p == null) View.VISIBLE else View.GONE
            micRetry.visibility = if (p == null && probeError != null) View.VISIBLE else View.GONE
            if (p == null) micText.text = probeError?.let { "$it\nClose any call or voice note, then try again." }
                ?: "Opening the microphone."
            record.isEnabled = p != null && freeBytes() >= FieldStore.MIN_FREE_BYTES
        }
        refreshPanel = update
        update()
    }

    /**
     * T2 waits 5:00 from the stored T1 end, so the count survives the app
     * being killed. Before 5:00 only a long press starts it, and the take
     * logs the early start and the gap. Rairo can finish the facts or change
     * the verdict while he waits.
     */
    private fun bindT2Wait(id: String, m: JSONObject, record: MaterialButton) {
        val wait = v<TextView>(R.id.waitText)
        wait.visibility = View.VISIBLE
        v<MaterialButton>(R.id.finishFactsButton).apply {
            visibility = View.VISIBLE
            onTap { guarded { showFacts(id) } }
        }
        v<MaterialButton>(R.id.changeVerdictButton).apply {
            visibility = View.VISIBLE
            onTap { guarded { showVerdict(id) } }
        }
        startWaitTicker(m) { since, left ->
            if (since == null || left == null) {
                wait.text = "No T1 end time stored. Wait 5 minutes after T1."
            } else if (left > 0) {
                wait.text = "T2 unlocks in ${mmss(left)}."
                record.text = "Hold to start T2 early"
                record.onTap {
                    v<TextView>(R.id.noticeText).apply { visibility = View.VISIBLE; text = "Wait, or hold the button to start early." }
                }
                record.setOnLongClickListener { if (panelSettled()) startCountdown(id, "T2", early = true); true }
            } else {
                wait.text = "T2 is open. ${mmss(since)} since T1."
                record.text = "Record T2"
                record.onTap { startCountdown(id, "T2", early = false) }
                record.setOnLongClickListener(null)
            }
        }
    }

    /**
     * Ticks once a second with the time since T1 and the time left before T2,
     * for the text on this panel. The unlock vibration is not here: it runs
     * at activity level in [unlockWatch], so it fires on any screen.
     */
    private fun startWaitTicker(m: JSONObject, onTick: (since: Double?, left: Double?) -> Unit) {
        stopTicker()
        val tick = object : Runnable {
            override fun run() {
                val since = waitSinceT1(m)
                val left = since?.let { FieldStore.T2_WAIT_S - it }
                onTick(since, left)
                ui.postDelayed(this, 1000)
            }
        }
        ticker = tick
        tick.run()
    }

    private fun stopTicker() { ticker?.let { ui.removeCallbacks(it) }; ticker = null }

    /** Seconds since T1 ended: elapsedRealtime when the phone has not rebooted, UTC otherwise. */
    private fun waitSinceT1(m: JSONObject): Double? = m.optJSONObject("t1_end")?.let { waitSince(it) }

    private fun waitSince(end: JSONObject): Double {
        val utcS = (System.currentTimeMillis() - parseUtc(end.optString("utc"))) / 1000.0
        val er = end.optLong("elapsed_realtime_ms", -1)
        val erS = (SystemClock.elapsedRealtime() - er) / 1000.0
        return if (er in 0..SystemClock.elapsedRealtime() && kotlin.math.abs(erS - utcS) < 120) erS else utcS
    }

    /** 5 s silent countdown in giant numerals, so the phone can be set down and left. */
    private fun startCountdown(id: String, take: String, early: Boolean) {
        if (paused || !FieldPaths.recording.compareAndSet(false, true)) return // one recorder at a time
        stopTicker()
        taking = true
        countdownMachine = id
        overlay.visibility = View.VISIBLE
        overlay.setBackgroundColor(getColor(R.color.band_countdown))
        overlayTitle.text = "$id · $take"
        phaseText.text = "Set it down"
        phaseSub.text = if (take == "T0") "Engine off. Step back." else "Step back. Nobody speaks."
        cueText.text = ""
        var left = PRE_ROLL_S
        val tick = object : Runnable {
            override fun run() {
                if (left > 0) {
                    counterText.text = left.toString()
                    left--
                    ui.postDelayed(this, 1000)
                } else {
                    countdown = null
                    startTake(id, take, early)
                }
            }
        }
        countdown = tick
        tick.run()
    }

    private fun startTake(id: String, take: String, early: Boolean) {
        val seconds = FieldStore.takeSeconds(take)
        val (file, m) = try {
            val m = store.loadMachine(id)
            store.nextTakeFile(id, take) to m
        } catch (e: Exception) {
            endTakeUi(); guarded { throw e }; return
        }
        // Last check before the mic opens: the consent must still be on the phone.
        if (!store.consentOk(m)) { endTakeUi(); consentGate(m); return }
        val waitS = if (take == "T2") waitSinceT1(m) else null
        // Early means the wait measured now, at the start of the take, was under
        // 5:00. A long press that only lands after 5:00 is not early.
        val t2Early = take == "T2" && (waitS?.let { it < FieldStore.T2_WAIT_S } ?: early)
        val startedAt = FieldActivityTime.utcNow()
        showCue(take, 0L, 48_000)
        thread(name = "field-take") {
            val result = runCatching {
                audio.recordToFile(this, file, seconds) { _, got, target ->
                    // recordToFile clears its cancel flag when it starts, so a
                    // pause in that gap is caught here and the take cut.
                    if (paused) audio.cancel()
                    val rate = Math.round(target / seconds).toInt().coerceAtLeast(1)
                    ui.post { showCue(take, got, rate) }
                }
            }
            val ended = System.currentTimeMillis() to SystemClock.elapsedRealtime()
            val saved = result.mapCatching { t ->
                takeEnds[t.file.name] = ended
                store.addTake(id, take, toResult(t, startedAt), waitS, t2Early)
            }
            ui.post {
                endTakeUi()
                vibrate(120) // only after the recorder has stopped
                saved.onSuccess { r ->
                    if (r.optString("stop_reason") == "write_failed") {
                        notice = "The take stopped: the phone could not save more. ${r.optString("write_error")}"
                    }
                    guarded { showTake(id, take) }
                }
                    .onFailure { e ->
                        if (e is FieldStore.BadFileException) showError(e)
                        else guarded {
                            // A failed take leaves a .part; repair it now so it shows as interrupted.
                            repaired = store.recover()
                            notice = "The take failed. ${e.message}"
                            showTake(id, take)
                        }
                    }
            }
        }
    }

    /** Full-screen band and words, from the sample count only. */
    private fun showCue(take: String, got: Long, rate: Int) {
        val cue = SweepCues.at(take, got, rate)
        val (bg, word) = when (cue.band) {
            SweepCues.Band.QUIET -> R.color.band_quiet to "QUIET"
            SweepCues.Band.IDLE -> R.color.band_idle to "IDLE"
            SweepCues.Band.LOAD -> R.color.band_load to "LOAD"
            SweepCues.Band.RELEASE -> R.color.band_release to "RELEASE"
        }
        overlay.setBackgroundColor(getColor(bg))
        phaseText.text = word
        phaseSub.text = when (cue.band) {
            SweepCues.Band.QUIET -> "Engine off. Nobody speaks."
            SweepCues.Band.IDLE -> "0 to 10 s. Hold steady."
            SweepCues.Band.LOAD -> "10 to 20 s. ${currentLoadText}"
            SweepCues.Band.RELEASE -> "20 to 30 s. Back to idle."
        }
        val shown = cue.elapsedS.toString()
        if (counterText.text != shown) counterText.text = shown
        cueText.text = cue.nextIn ?: ""
    }

    private var currentLoadText = ""

    private fun endTakeUi() {
        FieldPaths.recording.set(false)
        taking = false
        overlay.visibility = View.GONE
    }

    private fun toResult(t: AudioCapture.FileTake, startedAt: String) = FieldStore.TakeResult(
        file = t.file,
        rateRequested = t.probe.rateRequested, rateActual = t.probe.rateActual,
        source = t.probe.source.name, ns = t.probe.effects.ns, agc = t.probe.effects.agc, aec = t.probe.effects.aec,
        samplesExpected = t.samplesExpected, samplesGot = t.samplesGot,
        durationS = t.durationS, elapsedClockS = t.elapsedClockS,
        peakDbfs = t.peakDbfs, rmsDbfs = t.rmsDbfs, clippedFrac = t.clippedFrac, maxZeroRunS = t.maxZeroRunS,
        autoFlags = t.autoFlags, startedAtUtc = startedAt,
        rateDevice = t.probe.rateDevice, clientSilenced = t.probe.clientSilenced,
        bufferBytes = t.probe.bufferBytes, unprocessedSupported = t.probe.unprocessedSupported,
        readError = t.readError, stopReason = t.stopReason, writeError = t.writeError,
    )

    /** The result card. Two buttons, no default, no timeout. */
    private fun showResult(id: String, t: JSONObject) {
        val take = t.getString("take")
        val file = t.getString("file")
        v<MaterialButton>(R.id.recordButton).visibility = View.GONE
        v<TextView>(R.id.waitText).visibility = View.GONE
        v<TextView>(R.id.resultText).apply {
            visibility = View.VISIBLE
            text = buildString {
                append("$file\n")
                append("Length  ${"%.2f".format(Locale.US, t.optDouble("duration_s"))} s of ${FieldStore.takeSeconds(take).toInt()} s\n")
                append("Peak    ${"%.1f".format(Locale.US, t.optDouble("peak_dbfs"))} dBFS")
            }
        }
        val flags = t.optJSONArray("auto_flags")?.let { a -> (0 until a.length()).map { a.getString(it) } } ?: emptyList()
        v<TextView>(R.id.flagText).apply {
            visibility = View.VISIBLE
            if (flags.isEmpty()) {
                text = "No flags."
                setTextColor(getColor(R.color.field_green))
            } else {
                // On T0 a silent room is expected: a warning, not a red flag.
                val onlyT0Silent = take == "T0" && flags == listOf(TakeFlags.SILENT)
                text = flags.joinToString("\n") { TakeFlags.describe(it) } +
                    if (onlyT0Silent) "\nOn T0 a quiet room is fine." else ""
                setTextColor(getColor(if (onlyT0Silent) R.color.field_amber else R.color.field_red))
            }
        }
        val clean = v<MaterialButton>(R.id.cleanButton)
        val redo = v<MaterialButton>(R.id.redoButton)
        clean.visibility = View.VISIBLE
        redo.visibility = View.VISIBLE
        clean.text = if (take == "T2") "Clean, done" else "Clean, next"
        redo.text = "Noisy, redo"
        clean.onTap {
            guarded {
                val t1End = if (take == "T1") {
                    // After a process death the in-memory end is gone. Rebuild it from
                    // the take's start and length; -1 makes the wait use UTC.
                    val fromRecord = parseUtcOrNull(t.optString("started_at_utc"))?.let { start ->
                        (start + (t.optDouble("duration_s", 0.0) * 1000).toLong()) to -1L
                    }
                    val (utcMs, erMs) = takeEnds[file] ?: fromRecord
                        ?: (System.currentTimeMillis() to SystemClock.elapsedRealtime())
                    FieldStore.utc(utcMs) to erMs
                } else null
                store.markTake(id, file, clean = true, t1End = t1End)
                resume(id)
            }
        }
        redo.onTap {
            guarded {
                store.markTake(id, file, clean = false) // the file stays, keep=false
                showTake(id, take)
            }
        }
    }

    // ---------------------------------------------------------------- verdict

    private val overallIds = linkedMapOf(
        R.id.overallHealthy to "healthy", R.id.overallSuspected to "suspected", R.id.overallConfirmed to "confirmed")
    private val judgedIds = linkedMapOf(
        R.id.judgedListening to "listening", R.id.judgedInspection to "inspection",
        R.id.judgedTool to "diagnostic_tool", R.id.judgedOwner to "owners_report")
    private val sureIds = linkedMapOf(R.id.sureSure to "sure", R.id.sureFairly to "fairly_sure", R.id.sureGuess to "guess")
    private val enteredIds = linkedMapOf(R.id.enteredMechanic to "mechanic", R.id.enteredRairo to "rairo_for_mechanic")

    /**
     * G: the mechanic's judgement, given blind during the wait. Nothing from
     * the app is shown: field mode never scores. A change later appends a
     * new version and keeps the first. The T2 count runs in the top bar.
     */
    private fun showVerdict(id: String) {
        val p = setPanel(R.layout.field_verdict, Screen.VERDICT)
        val m = store.loadMachine(id)
        header.text = machineHeader(m)
        val bar = v<TextView>(R.id.waitBar)
        val overall = v<MaterialButtonToggleGroup>(R.id.overallGroup)
        val judged = v<MaterialButtonToggleGroup>(R.id.howJudgedGroup)
        val sure = v<MaterialButtonToggleGroup>(R.id.howSureGroup)
        val words = v<EditText>(R.id.verdictTextEdit)
        val entered = v<MaterialButtonToggleGroup>(R.id.enteredByGroup)
        val lock = v<MaterialButton>(R.id.lockVerdictButton)
        val previous = store.latestVerdict(m)
        v<TextView>(R.id.verdictBanner).text =
            "$id. The mechanic's judgement. Injini has not listened to anything." +
                if (previous != null) "\nA change is saved as a new version. The first stays." else ""

        // A change starts from the last locked version.
        previous?.let { pv ->
            overallIds.entries.firstOrNull { it.value == pv.optString("overall") }?.let { overall.check(it.key) }
            val hj = pv.optJSONArray("how_judged")
            val hjList = if (hj == null) emptyList() else (0 until hj.length()).map { hj.getString(it) }
            judgedIds.entries.filter { it.value in hjList }.forEach { judged.check(it.key) }
            sureIds.entries.firstOrNull { it.value == pv.optString("how_sure") }?.let { sure.check(it.key) }
            words.setText(pv.optString("text"))
            enteredIds.entries.firstOrNull { it.value == pv.optString("entered_by") }?.let { entered.check(it.key) }
        }

        fun verdict() = FieldStore.Verdict(
            overall = overallIds[overall.checkedButtonId],
            howJudged = judgedIds.filterKeys { it in judged.checkedButtonIds }.values.toList(),
            howSure = sureIds[sure.checkedButtonId],
            text = words.text.toString(),
            enteredBy = enteredIds[entered.checkedButtonId],
        )
        val update = { lock.isEnabled = verdict().isComplete() }
        listOf(overall, judged, sure, entered).forEach { g -> g.addOnButtonCheckedListener { _, _, _ -> update() } }
        update()

        startWaitTicker(m) { since, left ->
            bar.text = when {
                since == null || left == null -> "No T1 end time stored. Wait 5 minutes after T1."
                left > 0 -> "T2 unlocks in ${mmss(left)}"
                else -> "T2 is open. ${mmss(since)} since T1."
            }
        }

        lock.onTap {
            guarded {
                store.lockVerdict(id, verdict())
                resume(id)
            }
        }
        p.findViewById<ScrollView>(R.id.scroll).scrollTo(0, 0)
    }

    // ------------------------------------------------------------------- done

    private fun showDone(id: String) {
        setPanel(R.layout.field_done, Screen.DONE)
        val m = store.loadMachine(id)
        header.text = machineHeader(m)
        val c = store.ownerConsent(m)
        val kept = store.takes(m).filter { it.optBoolean("keep") }.associateBy { it.getString("take") }
        v<TextView>(R.id.doneText).text = buildString {
            append("$id is done.\n\n")
            store.statusDots(m).forEach { (name, ok) ->
                val extra = when (name) {
                    "Consent" -> m.getJSONObject("consent").getString("consent_id")
                    "T0", "T1", "T2" -> kept[name]?.getString("file") ?: ""
                    "Verdict" -> store.latestVerdict(m)?.let { verdictLine(it) } ?: ""
                    else -> ""
                }
                append(if (ok) "✓ " else "• ").append(name)
                if (extra.isNotEmpty()) append("  ").append(extra)
                append('\n')
            }
            if (c?.getJSONObject("scopes")?.optBoolean("photo") == true) {
                append("\nPhoto was ticked. Photograph the $id screen first. Location off.")
            }
        }
        v<MaterialButton>(R.id.changeVerdictButton).onTap { guarded { showVerdict(id) } }
        v<MaterialButton>(R.id.backToRoundButton).onTap { guarded { showHome() } }
    }

    // ---------------------------------------------------------------- helpers

    private fun verdictLine(v: JSONObject): String {
        val overall = when (v.optString("overall")) {
            "healthy" -> "Healthy"; "suspected" -> "Fault suspected"; else -> "Fault confirmed"
        }
        val sure = when (v.optString("how_sure")) { "sure" -> "sure"; "fairly_sure" -> "fairly sure"; else -> "a guess" }
        return "$overall, $sure"
    }

    /** Points the T2 unlock watch at [m] while it waits for T2, and off it once T2 is clean. */
    private fun watchFor(m: JSONObject) {
        val id = m.optString("machine_id")
        val t1End = m.optJSONObject("t1_end")
        if (t1End != null && !store.hasClean(m, "T2")) watchMachine = id to t1End
        else if (watchMachine?.first == id) watchMachine = null
    }

    private fun machineHeader(m: JSONObject): String {
        watchFor(m)
        currentLoadText = loadText(m)
        val f = factsLine(m)
        return if (f.isEmpty()) m.getString("machine_id") else "${m.getString("machine_id")} · $f"
    }

    private fun factsLine(m: JSONObject): String {
        val f = m.optJSONObject("facts") ?: return ""
        return "${f.optString("category")} · ${f.optString("fuel")}"
    }

    private fun loadText(m: JSONObject): String =
        m.optJSONObject("facts")?.optString("load_used")?.takeIf { it.isNotBlank() } ?: "load on"

    private fun explainedLabel(c: JSONObject): String = when (c.optString("explained_in")) {
        "en" -> "English"; "sn" -> "Shona"; else -> "Other, ${c.optString("explained_in_other")}"
    }

    /** Binds the "Explained to me in" group. Returns getters for the code and the other-language text. */
    private fun bindExplained(): Pair<() -> String?, () -> String> {
        val group = v<MaterialButtonToggleGroup>(R.id.explainedGroup)
        val other = v<EditText>(R.id.explainedOtherEdit)
        group.addOnButtonCheckedListener { _, _, _ ->
            other.visibility = if (group.checkedButtonId == R.id.explainedOther) View.VISIBLE else View.GONE
        }
        val code = {
            when (group.checkedButtonId) {
                R.id.explainedEn -> "en"; R.id.explainedSn -> "sn"; R.id.explainedOther -> "other"; else -> null
            }
        }
        return code to { other.text.toString() }
    }

    /** One checkbox per tick row, worded exactly as the paper. */
    private fun addTicks(host: LinearLayout, ticks: List<ConsentTexts.Tick>, label: String?): List<CheckBox> {
        host.removeAllViews()
        if (label != null) host.addView(TextView(this).apply {
            text = label; textSize = 20f; setTypeface(typeface, Typeface.BOLD); setTextColor(getColor(R.color.field_text))
        })
        return ticks.map { t ->
            CheckBox(this).apply {
                text = t.text
                textSize = 20f
                setTextColor(getColor(R.color.field_text))
                buttonTintList = ColorStateList.valueOf(getColor(R.color.field_text))
                minHeight = dp(60)
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
                    .apply { topMargin = dp(6) }
                host.addView(this)
            }
        }
    }

    /** The consent body with its title and section heads in bold. The words are untouched. */
    private fun styledBody(body: String): CharSequence {
        val lines = body.split('\n')
        val sb = SpannableStringBuilder()
        lines.forEachIndexed { i, line ->
            val start = sb.length
            sb.append(line)
            val isHead = i <= 1 || (!line.startsWith("•") && line.isNotBlank() && lines.getOrNull(i + 1)?.startsWith("•") == true)
            if (isHead) sb.setSpan(StyleSpan(Typeface.BOLD), start, sb.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
            if (i == 1) sb.setSpan(RelativeSizeSpan(1.3f), start, sb.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
            if (i < lines.size - 1) sb.append('\n')
        }
        return sb
    }

    private fun SpannableStringBuilder.bold(s: String) {
        val start = length
        append(s)
        setSpan(StyleSpan(Typeface.BOLD), start, length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
    }

    private fun EditText.afterChange(f: () -> Unit) = addTextChangedListener(object : TextWatcher {
        override fun beforeTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) {}
        override fun onTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) {}
        override fun afterTextChanged(s: Editable?) = f()
    })

    private fun mmss(s: Double): String {
        val t = s.toInt().coerceAtLeast(0)
        return "%d:%02d".format(Locale.US, t / 60, t % 60)
    }

    private fun parseUtcOrNull(s: String?): Long? = if (s.isNullOrBlank()) null else runCatching {
        SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US)
            .apply { timeZone = java.util.TimeZone.getTimeZone("UTC") }.parse(s)!!.time
    }.getOrNull()

    private fun parseUtc(s: String): Long = runCatching {
        SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US)
            .apply { timeZone = java.util.TimeZone.getTimeZone("UTC") }.parse(s)!!.time
    }.getOrDefault(System.currentTimeMillis())

    private fun dp(x: Int) = (x * resources.displayMetrics.density).toInt()

    private fun device() = "${Build.MANUFACTURER} ${Build.MODEL}, Android ${Build.VERSION.RELEASE}"

    private fun vibrate(ms: Long) {
        val vib: Vibrator = if (Build.VERSION.SDK_INT >= 31) {
            getSystemService(VibratorManager::class.java).defaultVibrator
        } else {
            @Suppress("DEPRECATION") getSystemService(Vibrator::class.java)
        }
        runCatching { vib.vibrate(VibrationEffect.createOneShot(ms, VibrationEffect.DEFAULT_AMPLITUDE)) }
    }

    private fun appVersion(): Pair<String, Long> {
        val info = packageManager.getPackageInfo(packageName, 0)
        val code = if (Build.VERSION.SDK_INT >= 28) info.longVersionCode else @Suppress("DEPRECATION") info.versionCode.toLong()
        return (info.versionName ?: "?") to code
    }

    private fun applyInsets() {
        val root = findViewById<View>(R.id.fieldRoot)
        ViewCompat.setOnApplyWindowInsetsListener(root) { v, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.ime())
            v.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            insets
        }
    }

    companion object {
        const val PRE_ROLL_S = 5
        /** Taps this soon after a panel appears are ignored (double-tap guard). */
        const val TAP_GUARD_MS = 600L
    }
}

/** UTC timestamps in the PLAN's format. */
object FieldActivityTime {
    fun utcNow(): String = FieldStore.utc(System.currentTimeMillis())
}
