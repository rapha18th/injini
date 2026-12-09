package com.injini.app.field

import org.json.JSONArray
import org.json.JSONException
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone

/**
 * The Field round's files, per PLAN section 3. No Android types, so the unit
 * tests run it on a plain JVM against temp folders.
 *
 *   [root]/round.json                          deze1.round/1
 *   [root]/machines/D1-04/machine.json         deze1.machine/1
 *   [root]/machines/D1-04/D1-04_T1_a1.wav
 *   [privateRoot]/round_private.json           withdraw contact
 *   [privateRoot]/consents/D1-04-own-1.json    deze1.consent/1, written once
 *   [privateRoot]/consents/D1-mech-1.json      deze1.consent/1, written once
 *
 * On the phone [root] is external and [privateRoot] is internal (see
 * [FieldPaths]). Rules kept here:
 *  - Every JSON write is tmp, sync, rename ([FieldPaths.writeAtomic]).
 *  - A file that will not parse throws [BadFileException]. Every update reads
 *    first, so the app never writes over a bad file.
 *  - Consent files are written once and never replaced.
 *  - A machine ID is issued only by [agree]. Declining calls nothing.
 */
class FieldStore(
    val root: File,
    val privateRoot: File,
    private val app: AppInfo,
    private val now: () -> Long = System::currentTimeMillis,
) {
    class BadFileException(val file: File, cause: Throwable?) :
        IOException("This file is damaged and was left as it is: ${file.path}", cause)

    data class AppInfo(val versionName: String, val versionCode: Long)

    /** The words shown, pinned by version and hash. */
    data class TextPin(val version: String, val sha256: String, val languageShown: String = "en")

    data class AudioProbeInfo(
        val rateRequested: Int, val rateGranted: Int, val source: String,
        val unprocessedSupported: Boolean, val ns: String, val agc: String, val aec: String,
        /** The device-side rate, when the phone reports it. */
        val rateDevice: Int? = null,
    )

    data class MechanicConsent(
        val judge: Boolean,
        val publishJudgements: Boolean,
        val film: Boolean,
        val credit: String?,          // "name" or "anon"
        val creditName: String,
        val explainedIn: String?,     // "en", "sn" or "other"
        val explainedInOther: String,
        val researcherAttested: Boolean,
    ) {
        fun isComplete(): Boolean =
            judge && publishJudgements && researcherAttested &&
                (credit == "anon" || (credit == "name" && creditName.isNotBlank())) &&
                explainedOk(explainedIn, explainedInOther)
    }

    data class OwnerConsent(
        val signerIs: String?,        // "owner" or "authorised"
        val ownOrAuthorised: Boolean,
        val recordAndFacts: Boolean,
        val publishCcBy4: Boolean,
        val photo: Boolean,
        val film: Boolean,
        val explainedIn: String?,
        val explainedInOther: String,
        val signerName: String,
        val researcherAttested: Boolean,
    ) {
        /** The three Needed ticks and the role. */
        fun neededSet(): Boolean =
            ownOrAuthorised && recordAndFacts && publishCcBy4 && (signerIs == "owner" || signerIs == "authorised")

        fun isComplete(): Boolean = neededSet() && researcherAttested && explainedOk(explainedIn, explainedInOther)
    }

    /** One finished take, as the recorder or the crash repair saw it. */
    data class TakeResult(
        val file: File,
        /** Null when unknown, as after a crash repair. */
        val rateRequested: Int?,
        val rateActual: Int,
        val source: String?,
        val ns: String?, val agc: String?, val aec: String?,
        val samplesExpected: Long,
        val samplesGot: Long,
        val durationS: Double,
        val elapsedClockS: Double?,
        val peakDbfs: Double,
        val rmsDbfs: Double,
        val clippedFrac: Double,
        val maxZeroRunS: Double,
        val autoFlags: List<String>,
        val startedAtUtc: String?,
        /** The rate the device side ran at, when the system reports it (API 29+). */
        val rateDevice: Int? = null,
        val clientSilenced: Boolean? = null,
        val bufferBytes: Int? = null,
        val unprocessedSupported: Boolean? = null,
        /** The AudioRecord error code that ended the take, if any. */
        val readError: Int? = null,
        /** complete, cancelled, read_error, zero_reads, write_failed or crash_repaired. */
        val stopReason: String? = null,
        val writeError: String? = null,
    )

    /**
     * The mechanic's blind verdict, locked during the T2 wait. Field mode
     * never scores, so nothing from the app was on screen before the lock.
     */
    data class Verdict(
        val overall: String?,          // "healthy", "suspected" or "confirmed"
        val howJudged: List<String>,   // any of "listening", "inspection", "diagnostic_tool", "owners_report"
        val howSure: String?,          // "sure", "fairly_sure" or "guess"
        val text: String,              // the mechanic's words, optional
        val enteredBy: String?,        // "mechanic" or "rairo_for_mechanic"
    ) {
        fun isComplete(): Boolean =
            overall in OVERALL && howJudged.isNotEmpty() && howJudged.all { it in HOW_JUDGED } &&
                howSure in HOW_SURE && enteredBy in ENTERED_BY
    }

    /** Where a machine resumes. */
    enum class Step { RECEIPT, RESULT, T0, T1, VERDICT, T2, DONE }

    val roundFile get() = File(root, "round.json")
    val machinesDir get() = File(root, "machines")
    val consentsDir get() = File(privateRoot, "consents")
    val roundPrivateFile get() = File(privateRoot, "round_private.json")

    fun machineDir(id: String) = File(machinesDir, id)
    fun machineFile(id: String) = File(machineDir(id), "machine.json")
    fun consentFile(consentId: String) = File(consentsDir, "$consentId.json")

    // ------------------------------------------------------------------ read

    /** Null when absent. Throws [BadFileException] when present but unreadable. */
    fun readJson(f: File): JSONObject? {
        if (!f.exists()) return null
        return try {
            JSONObject(f.readText(Charsets.UTF_8))
        } catch (e: JSONException) {
            throw BadFileException(f, e)
        } catch (e: IOException) {
            throw BadFileException(f, e)
        }
    }

    fun loadRound(): JSONObject? = readJson(roundFile)

    fun withdrawContact(): String? = readJson(roundPrivateFile)?.optString("withdraw_contact")?.takeIf { it.isNotBlank() }

    fun loadMachine(id: String): JSONObject =
        readJson(machineFile(id)) ?: throw IOException("No machine.json for $id")

    /** Every machine of the round, in ID order. Checks every file parses. */
    fun listMachines(): List<JSONObject> =
        (machinesDir.listFiles() ?: emptyArray())
            .filter { it.isDirectory && ID_RE.matches(it.name) }
            .sortedBy { it.name }
            .mapNotNull { readJson(File(it, "machine.json")) }

    // ----------------------------------------------------------- round start

    /**
     * Records the mechanic's consent and starts the round. Refuses if a round
     * exists or the consent is incomplete. Order: consent, private contact,
     * then round.json, so a crash part way leaves no round without a consent.
     */
    fun startRound(
        mech: MechanicConsent,
        mechText: TextPin,
        ownerText: TextPin,
        withdrawContact: String,
        device: String,
        probe: AudioProbeInfo,
    ): JSONObject {
        require(loadRound() == null) { "A round already exists." }
        require(mech.isComplete()) { "The mechanic consent is not complete." }
        require(withdrawContact.isNotBlank()) { "The withdraw contact is needed." }
        require(mechText.version == ConsentTexts.MECHANIC_VERSION && ownerText.version == ConsentTexts.OWNER_VERSION)

        // A crash after the consent but before round.json leaves D1-mech-1.
        // It is never overwritten; the next number is used.
        var n = 1
        while (consentFile("$ROUND_ID-mech-$n").exists()) n++
        val consentId = "$ROUND_ID-mech-$n"
        val signedAt = utc(now())

        val consent = JSONObject()
            .put("schema", CONSENT_SCHEMA)
            .put("consent_id", consentId)
            .put("round_id", ROUND_ID)
            .put("role", "mechanic")
            .put("machine_id", JSONObject.NULL)
            .put("text", textJson(mechText))
            .put("explained_in", mech.explainedIn)
            .put("explained_in_other", if (mech.explainedIn == "other") mech.explainedInOther.trim() else "")
            .put("scopes", JSONObject()
                .put("judge", mech.judge)
                .put("publish_judgements_cc_by_4", mech.publishJudgements)
                .put("film", mech.film))
            .put("credit", mech.credit)
            .put("credit_name", if (mech.credit == "name") mech.creditName.trim() else "")
            .put("licence", LICENCE)
            .put("withdraw_until", WITHDRAW_UNTIL)
            .put("evidence", evidenceJson())
            .put("researcher_attested", mech.researcherAttested)
            .put("collector", COLLECTOR)
            .put("signed_at_utc", signedAt)
            .put("app", appJson())
        writeOnce(consentFile(consentId), consent.toString(2))

        FieldPaths.writeAtomic(roundPrivateFile, JSONObject()
            .put("schema", "deze1.round_private/1")
            .put("round_id", ROUND_ID)
            .put("withdraw_contact", withdrawContact.trim())
            .toString(2))

        val round = JSONObject()
            .put("schema", ROUND_SCHEMA)
            .put("round_id", ROUND_ID)
            .put("location", LOCATION)
            .put("next_machine_no", 1)
            .put("mechanic_consent_id", consentId)
            .put("consent_texts", JSONObject()
                .put(ownerText.version, ownerText.sha256)
                .put(mechText.version, mechText.sha256))
            .put("device", device)
            .put("app_version", app.versionName)
            .put("audio_probe", JSONObject()
                .put("rate_requested", probe.rateRequested)
                .put("rate_granted", probe.rateGranted)
                .put("rate_device", probe.rateDevice ?: JSONObject.NULL)
                .put("source", probe.source)
                .put("unprocessed_supported", probe.unprocessedSupported)
                .put("ns", probe.ns).put("agc", probe.agc).put("aec", probe.aec))
            .put("created_at_utc", signedAt)
        FieldPaths.writeAtomic(roundFile, round.toString(2))
        return round
    }

    // ---------------------------------------------------------- owner consent

    /**
     * The owner said yes. Writes the consent once, creates the machine folder
     * and only then moves the round's counter on. Returns the new machine ID.
     * "Owner said no" never reaches here, so it writes nothing and uses no ID.
     */
    fun agree(c: OwnerConsent, text: TextPin): String {
        require(c.isComplete()) { "The owner consent is not complete." }
        val round = loadRound() ?: throw IOException("No round has started.")
        // The hash must match the one pinned when the round started. A changed
        // text under the same version name is refused, never silently mixed.
        val texts = round.getJSONObject("consent_texts")
        val pinned = texts.optString(text.version, "")
        require(pinned == text.sha256) { "Consent text ${text.version} does not match the round's pinned hash." }

        // Skip any number left half-used by a crash, so no ID is ever reused.
        var n = round.getInt("next_machine_no")
        while (machineDir(machineId(n)).exists() || consentFile("${machineId(n)}-own-1").exists()) n++
        val id = machineId(n)
        val consentId = "$id-own-1"

        val consent = JSONObject()
            .put("schema", CONSENT_SCHEMA)
            .put("consent_id", consentId)
            .put("round_id", ROUND_ID)
            .put("role", "owner")
            .put("signer_is", c.signerIs)
            .put("machine_id", id)
            .put("text", textJson(text))
            .put("explained_in", c.explainedIn)
            .put("explained_in_other", if (c.explainedIn == "other") c.explainedInOther.trim() else "")
            .put("scopes", JSONObject()
                .put("own_or_authorised", c.ownOrAuthorised)
                .put("record_and_facts", c.recordAndFacts)
                .put("publish_cc_by_4", c.publishCcBy4)
                .put("photo", c.photo)
                .put("film", c.film))
            .put("licence", LICENCE)
            .put("withdraw_until", WITHDRAW_UNTIL)
            .put("after_publication", "removed_from_next_version_on_request")
            .put("signer_name", c.signerName.trim())
            .put("contact", "")
            .put("evidence", evidenceJson())
            .put("researcher_attested", c.researcherAttested)
            .put("collector", COLLECTOR)
            .put("signed_at_utc", utc(now()))
            .put("app", appJson())
        val consentFile = consentFile(consentId)
        writeOnce(consentFile, consent.toString(2))

        val machine = JSONObject()
            .put("schema", MACHINE_SCHEMA)
            .put("machine_id", id)
            .put("round_id", ROUND_ID)
            .put("status", "open")
            .put("location", LOCATION)
            .put("consent", JSONObject()
                .put("consent_id", consentId)
                .put("consent_file_sha256", FieldPaths.sha256(consentFile)))
            .put("facts", JSONObject.NULL)
            .put("takes", JSONArray())
            .put("t1_end", JSONObject.NULL)
            .put("verdict", JSONObject()
                .put("versions", JSONArray())
                .put("app_output_shown_before_lock", false))
        machineDir(id).mkdirs()
        FieldPaths.writeAtomic(machineFile(id), machine.toString(2))

        round.put("next_machine_no", n + 1)
        FieldPaths.writeAtomic(roundFile, round.toString(2))
        return id
    }

    /**
     * True when the machine's consent record is on the phone and its hash
     * still matches the pin in machine.json. Checked before any take screen,
     * so a lost or changed consent stops recording at once.
     */
    fun consentOk(machine: JSONObject): Boolean {
        val c = machine.optJSONObject("consent") ?: return false
        val f = consentFile(c.optString("consent_id"))
        if (!f.isFile) return false
        return runCatching { FieldPaths.sha256(f) }.getOrNull() == c.optString("consent_file_sha256")
    }

    /** The owner's consent record for a machine, from private/. */
    fun ownerConsent(machine: JSONObject): JSONObject? =
        readJson(consentFile(machine.getJSONObject("consent").getString("consent_id")))

    // ------------------------------------------------------------------ facts

    fun saveFacts(id: String, facts: JSONObject) = update(id) { it.put("facts", facts) }

    // ------------------------------------------------------------------ takes

    /** D1-04_T1_a1.wav, a2, ... never reusing a number, crashed or repaired ones included. */
    fun nextTakeFile(id: String, take: String): File {
        val dir = machineDir(id)
        val used = machineOrNull(id)?.optJSONArray("takes")?.let { arr ->
            (0 until arr.length()).map { arr.getJSONObject(it) }
                .filter { it.optString("take") == take }.map { it.optInt("attempt") }
        } ?: emptyList()
        var n = (used.maxOrNull() ?: 0) + 1
        while (File(dir, "${id}_${take}_a$n.wav").exists() ||
            File(dir, "${id}_${take}_a$n.wav.part").exists() ||
            File(dir, "${id}_${take}_a${n}_repaired.wav").exists()) n++
        return File(dir, "${id}_${take}_a$n.wav")
    }

    /**
     * Adds a finished take to machine.json, waiting for the collector's Clean
     * or Redo (`collector_flag` null, `keep` false until then). Copies the
     * machine's consent_id and hashes the WAV as it is on disk now.
     */
    fun addTake(id: String, take: String, r: TakeResult, waitSinceT1S: Double? = null, t2Early: Boolean = false): JSONObject {
        val attempt = TAKE_RE.matchEntire(r.file.name)?.groupValues?.get(3)?.toInt()
            ?: throw IllegalArgumentException("Unexpected take file name ${r.file.name}")
        var record: JSONObject? = null
        update(id) { m ->
            val effects = if (r.ns == null) JSONObject.NULL
            else JSONObject().put("ns", r.ns).put("agc", r.agc).put("aec", r.aec)
            record = JSONObject()
                .put("take", take)
                .put("attempt", attempt)
                .put("file", r.file.name)
                .put("keep", false)
                .put("consent_id", m.getJSONObject("consent").getString("consent_id"))
                .put("wav_sha256", FieldPaths.sha256(r.file))
                .put("rate_requested", r.rateRequested ?: JSONObject.NULL)
                .put("rate_actual", r.rateActual)
                .put("rate_device", r.rateDevice ?: JSONObject.NULL)
                .put("client_silenced", r.clientSilenced ?: JSONObject.NULL)
                .put("buffer_bytes", r.bufferBytes ?: JSONObject.NULL)
                .put("unprocessed_supported", r.unprocessedSupported ?: JSONObject.NULL)
                .put("stop_reason", r.stopReason ?: JSONObject.NULL)
                .put("read_error", r.readError ?: JSONObject.NULL)
                .put("write_error", r.writeError ?: JSONObject.NULL)
                .put("source", r.source ?: JSONObject.NULL)
                .put("effects", effects)
                .put("samples_expected", r.samplesExpected)
                .put("samples_got", r.samplesGot)
                .put("duration_s", round(r.durationS, 4))
                .put("elapsed_clock_s", r.elapsedClockS?.let { round(it, 3) } ?: JSONObject.NULL)
                .put("peak_dbfs", round(r.peakDbfs, 1))
                .put("rms_dbfs", round(r.rmsDbfs, 1))
                .put("clipped_frac", round(r.clippedFrac, 6))
                .put("max_zero_run_s", round(r.maxZeroRunS, 4))
                .put("auto_flags", JSONArray(r.autoFlags))
                .put("collector_flag", JSONObject.NULL)
                .put("started_at_utc", r.startedAtUtc ?: JSONObject.NULL)
                .put("wait_since_t1_s", waitSinceT1S?.let { round(it, 1) } ?: JSONObject.NULL)
                .put("t2_early", t2Early)
            m.getJSONArray("takes").put(record)
        }
        return record!!
    }

    /**
     * The collector's choice for one take. Clean keeps it. Redo keeps the
     * file on disk with keep=false. A clean T1 stores [t1End] for the T2 wait.
     */
    fun markTake(id: String, file: String, clean: Boolean, t1End: Pair<String, Long>? = null) = update(id) { m ->
        val t = takes(m).firstOrNull { it.optString("file") == file }
            ?: throw IllegalArgumentException("No take $file in $id")
        t.put("collector_flag", if (clean) "clean" else "noisy")
        t.put("keep", clean)
        if (clean && t.optString("take") == "T1" && t1End != null) {
            m.put("t1_end", JSONObject().put("utc", t1End.first).put("elapsed_realtime_ms", t1End.second))
        }
        markDoneIfComplete(m)
    }

    // ---------------------------------------------------------------- verdict

    /**
     * Locks one verdict version. A later change appends a version and keeps
     * every earlier one. Only allowed once T1 is clean, so the verdict is
     * always given in or after the wait. `app_output_shown_before_lock` is
     * false by construction: field mode shows no score.
     */
    fun lockVerdict(id: String, v: Verdict): JSONObject {
        require(v.isComplete()) { "The verdict is not complete." }
        var version: JSONObject? = null
        update(id) { m ->
            require(hasClean(m, "T1")) { "The verdict comes after a clean T1." }
            val verdict = m.optJSONObject("verdict") ?: JSONObject().also { m.put("verdict", it) }
            val versions = verdict.optJSONArray("versions") ?: JSONArray().also { verdict.put("versions", it) }
            version = JSONObject()
                .put("overall", v.overall)
                .put("how_judged", JSONArray(v.howJudged))
                .put("how_sure", v.howSure)
                .put("text", v.text.trim())
                .put("entered_by", v.enteredBy)
                .put("locked_at_utc", utc(now()))
            versions.put(version)
            verdict.put("app_output_shown_before_lock", false)
            markDoneIfComplete(m)
        }
        return version!!
    }

    /** The latest locked verdict version, or null. */
    fun latestVerdict(m: JSONObject): JSONObject? {
        val arr = m.optJSONObject("verdict")?.optJSONArray("versions") ?: return null
        return if (arr.length() == 0) null else arr.getJSONObject(arr.length() - 1)
    }

    private fun markDoneIfComplete(m: JSONObject) {
        if (nextStep(m) == Step.DONE) m.put("status", "done")
    }

    // ---------------------------------------------------------- resume state

    /** The take still waiting for Clean or Redo, if any. */
    fun pendingTake(m: JSONObject): JSONObject? = takes(m).lastOrNull { it.isNull("collector_flag") }

    fun hasClean(m: JSONObject, take: String): Boolean =
        takes(m).any { it.optString("take") == take && it.optString("collector_flag") == "clean" && it.optBoolean("keep") }

    fun nextStep(m: JSONObject): Step = when {
        m.isNull("facts") -> Step.RECEIPT
        pendingTake(m) != null -> Step.RESULT
        !hasClean(m, "T0") -> Step.T0
        !hasClean(m, "T1") -> Step.T1
        latestVerdict(m) == null -> Step.VERDICT
        !hasClean(m, "T2") -> Step.T2
        else -> Step.DONE
    }

    /**
     * The machine to reopen on launch: the newest one not yet done. One
     * machine at a time, so there is at most one in practice.
     */
    fun openMachineId(): String? =
        listMachines().lastOrNull { nextStep(it) != Step.DONE }?.getString("machine_id")

    /** consent, facts, T0, T1, verdict, T2: the six status dots on round home. */
    fun statusDots(m: JSONObject): List<Pair<String, Boolean>> = listOf(
        "Consent" to consentOk(m),
        "Facts" to !m.isNull("facts"),
        "T0" to hasClean(m, "T0"),
        "T1" to hasClean(m, "T1"),
        "Verdict" to ((m.optJSONObject("verdict")?.optJSONArray("versions")?.length() ?: 0) > 0),
        "T2" to hasClean(m, "T2"),
    )

    // -------------------------------------------------------------- recovery

    /**
     * Run on launch, never while a take is recording. For every machine:
     *  - a `.wav.part` left by a crash is repaired and added as an
     *    `interrupted` take, waiting for Clean or Redo;
     *  - a finished `.wav` that never reached machine.json (a crash between
     *    the rename and the JSON write) is added the same way.
     * Returns the file names it fixed, for one line on screen.
     */
    fun recover(): List<String> {
        val fixed = mutableListOf<String>()
        val dirs = (machinesDir.listFiles() ?: emptyArray()).filter { it.isDirectory && ID_RE.matches(it.name) }.sortedBy { it.name }
        for (dir in dirs) {
            val id = dir.name
            if (!machineFile(id).exists()) continue
            for (part in dir.listFiles { f -> f.name.endsWith(".wav.part") }.orEmpty().sortedBy { it.name }) {
                val m = PART_RE.matchEntire(part.name) ?: continue
                // repair() never overwrites: a name clash comes back as D1-04_T1_a1_repaired.wav,
                // which TAKE_RE still reads as attempt 1. A damaged header is rebuilt
                // with the rate of this machine's earlier takes.
                val wav = WavStreamWriter.repair(part, lastRate(loadMachine(id)))
                // A power cut can roll back the .wav rename after machine.json was
                // written. The record already exists then: never add a second one.
                val known = takes(loadMachine(id)).map { it.optString("file") }.toSet()
                if (wav.name !in known) {
                    addTake(id, m.groupValues[2], statsFromWav(wav, m.groupValues[2], interrupted = true))
                }
                fixed += wav.name
            }
            val known = takes(loadMachine(id)).map { it.optString("file") }.toSet()
            for (wav in dir.listFiles { f -> f.name.endsWith(".wav") }.orEmpty().sortedBy { it.name }) {
                if (wav.name in known) continue
                val m = TAKE_RE.matchEntire(wav.name) ?: continue
                addTake(id, m.groupValues[2], statsFromWav(wav, m.groupValues[2], interrupted = false))
                fixed += wav.name
            }
        }
        return fixed
    }

    /** Reads a WAV we wrote (44-byte header, mono 16-bit) and measures it. */
    fun statsFromWav(wav: File, take: String, interrupted: Boolean): TakeResult {
        RandomAccessFile(wav, "r").use { raf ->
            val head = ByteArray(WavStreamWriter.HEADER_BYTES)
            raf.readFully(head)
            val headRate = ByteBuffer.wrap(head).order(ByteOrder.LITTLE_ENDIAN).getInt(24)
            val rate = if (headRate in 8_000..192_000) headRate else 48_000
            val stats = TakeStats(rate)
            val bytes = ByteArray(rate / 50 * 2)
            val shorts = ShortArray(bytes.size / 2)
            while (true) {
                val n = raf.read(bytes)
                if (n <= 0) break
                // Keep samples aligned: an odd read hands its last byte to the next read.
                if (n % 2 == 1) raf.seek(raf.filePointer - 1)
                val count = n / 2
                if (count == 0) break
                ByteBuffer.wrap(bytes, 0, count * 2).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer().get(shorts, 0, count)
                stats.add(shorts, 0, count)
            }
            val expected = Math.round(rate * takeSeconds(take))
            val duration = stats.samples.toDouble() / rate
            val flags = TakeFlags.compute(expected, stats.samples, rate, duration, stats.rmsDbfs,
                stats.clippedFrac, stats.maxZeroRunS, interrupted)
            // The recorder's own record was lost, so what it asked for is unknown: null.
            return TakeResult(wav, null, rate, null, null, null, null, expected, stats.samples, duration, null,
                stats.peakDbfs, stats.rmsDbfs, stats.clippedFrac, stats.maxZeroRunS, flags, null,
                stopReason = "crash_repaired")
        }
    }

    // ---------------------------------------------------------------- helpers

    fun takes(m: JSONObject): List<JSONObject> {
        val arr = m.optJSONArray("takes") ?: return emptyList()
        return (0 until arr.length()).map { arr.getJSONObject(it) }
    }

    private fun machineOrNull(id: String): JSONObject? = readJson(machineFile(id))

    /** The rate of the machine's latest take, or 48000. Used to rebuild a damaged header. */
    private fun lastRate(m: JSONObject): Int =
        takes(m).lastOrNull()?.optInt("rate_actual", 48_000)?.takeIf { it in 8_000..192_000 } ?: 48_000

    /** Read, change, write back atomically. A bad file throws before any write. */
    private fun update(id: String, change: (JSONObject) -> Unit) {
        val m = loadMachine(id)
        change(m)
        FieldPaths.writeAtomic(machineFile(id), m.toString(2))
    }

    /** Write-once: refuses to replace an existing file. */
    private fun writeOnce(f: File, text: String) {
        if (f.exists()) throw IOException("Refusing to overwrite ${f.path}")
        FieldPaths.writeAtomic(f, text, replace = false)
        f.setReadOnly()
    }

    private fun textJson(t: TextPin) = JSONObject()
        .put("version", t.version).put("sha256", t.sha256).put("language_shown", t.languageShown)

    private fun evidenceJson() = JSONObject()
        .put("kind", "owner_ticked_researcher_attested").put("file", JSONObject.NULL).put("sha256", JSONObject.NULL)

    private fun appJson() = JSONObject().put("version_name", app.versionName).put("version_code", app.versionCode)

    companion object {
        const val ROUND_ID = "D1"
        const val LOCATION = "Harare"
        const val COLLECTOR = "Rairo Mukamuri"
        const val LICENCE = "CC-BY-4.0"
        const val WITHDRAW_UNTIL = "2026-12-12"
        const val ROUND_SCHEMA = "deze1.round/1"
        const val MACHINE_SCHEMA = "deze1.machine/1"
        const val CONSENT_SCHEMA = "deze1.consent/1"
        /** Under this much free space the round is blocked. */
        const val MIN_FREE_BYTES = 300L * 1_000_000
        /** T2 should start at least this long after T1 ends. */
        const val T2_WAIT_S = 300

        val OVERALL = listOf("healthy", "suspected", "confirmed")
        val HOW_JUDGED = listOf("listening", "inspection", "diagnostic_tool", "owners_report")
        val HOW_SURE = listOf("sure", "fairly_sure", "guess")
        val ENTERED_BY = listOf("mechanic", "rairo_for_mechanic")

        val ID_RE = Regex("""D1-\d{2,}""")
        val TAKE_RE = Regex("""(D1-\d{2,})_(T[012])_a(\d+)(?:_repaired)?\.wav""")
        private val PART_RE = Regex("""(D1-\d{2,})_(T[012])_a(\d+)\.wav\.part""")

        fun machineId(n: Int) = "%s-%02d".format(Locale.US, ROUND_ID, n)

        fun takeSeconds(take: String): Double = if (take == "T0") 10.0 else 30.0

        fun explainedOk(lang: String?, other: String): Boolean =
            lang == "en" || lang == "sn" || (lang == "other" && other.isNotBlank())

        fun utc(millis: Long): String = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US)
            .apply { timeZone = TimeZone.getTimeZone("UTC") }.format(Date(millis))

        fun round(x: Double, places: Int): Double {
            if (x.isNaN() || x.isInfinite()) return 0.0
            val f = Math.pow(10.0, places.toDouble())
            return Math.round(x * f) / f
        }
    }
}
