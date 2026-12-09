package com.injini.app.field

import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class FieldStoreTest {

    @get:Rule val tmp = TemporaryFolder()

    private lateinit var store: FieldStore
    private val app = FieldStore.AppInfo("0.5-field", 5)
    private val ownerPin = FieldStore.TextPin(ConsentTexts.OWNER_VERSION, "a".repeat(64))
    private val mechPin = FieldStore.TextPin(ConsentTexts.MECHANIC_VERSION, "b".repeat(64))
    private val probe = FieldStore.AudioProbeInfo(48_000, 48_000, "UNPROCESSED", false, "off", "absent", "off")

    private val mech = FieldStore.MechanicConsent(
        judge = true, publishJudgements = true, film = false, credit = "anon", creditName = "",
        explainedIn = "sn", explainedInOther = "", researcherAttested = true)

    private val yes = FieldStore.OwnerConsent(
        signerIs = "owner", ownOrAuthorised = true, recordAndFacts = true, publishCcBy4 = true,
        photo = false, film = true, explainedIn = "en", explainedInOther = "", signerName = "", researcherAttested = true)

    @Before fun setUp() {
        store = FieldStore(File(tmp.root, "ext/Deze1"), File(tmp.root, "int/Deze1/private"), app, now = { 1_765_267_200_000L })
    }

    private fun start() = store.startRound(mech, mechPin, ownerPin, "0771 000 000", "Test Phone, Android 16", probe)

    /** Every file under the test root, as relative paths. */
    private fun allFiles(): List<String> =
        tmp.root.walkTopDown().filter { it.isFile }.map { it.relativeTo(tmp.root).path.replace('\\', '/') }.sorted().toList()

    // ------------------------------------------------------------ round start

    @Test fun roundStartWritesRoundMechanicConsentAndPrivateContact() {
        start()
        val round = store.loadRound()!!
        assertEquals("deze1.round/1", round.getString("schema"))
        assertEquals(1, round.getInt("next_machine_no"))
        assertEquals("D1-mech-1", round.getString("mechanic_consent_id"))
        assertEquals(ownerPin.sha256, round.getJSONObject("consent_texts").getString(ConsentTexts.OWNER_VERSION))
        assertEquals(mechPin.sha256, round.getJSONObject("consent_texts").getString(ConsentTexts.MECHANIC_VERSION))
        // The contact and the mechanic consent live only in private/.
        assertFalse(store.roundFile.readText().contains("0771"))
        assertEquals("0771 000 000", store.withdrawContact())
        val c = store.readJson(store.consentFile("D1-mech-1"))!!
        assertEquals("mechanic", c.getString("role"))
        assertTrue(c.isNull("machine_id"))
        assertEquals("anon", c.getString("credit"))
        assertEquals(mechPin.sha256, c.getJSONObject("text").getString("sha256"))
        assertTrue(c.getJSONObject("scopes").getBoolean("publish_judgements_cc_by_4"))
    }

    @Test fun incompleteMechanicConsentStartsNothing() {
        try {
            store.startRound(mech.copy(publishJudgements = false), mechPin, ownerPin, "0771", "x", probe)
            fail("expected refusal")
        } catch (_: IllegalArgumentException) {}
        try {
            store.startRound(mech.copy(credit = "name", creditName = " "), mechPin, ownerPin, "0771", "x", probe)
            fail("expected refusal")
        } catch (_: IllegalArgumentException) {}
        try {
            store.startRound(mech, mechPin, ownerPin, "  ", "x", probe)
            fail("expected refusal")
        } catch (_: IllegalArgumentException) {}
        assertEquals(emptyList<String>(), allFiles())
    }

    // ------------------------------------------------------------- machine ID

    @Test fun idIsIssuedOnlyOnAgreeAndDeclineBurnsNone() {
        start()
        assertEquals("D1-01", store.agree(yes, ownerPin))
        val before = allFiles()

        // "Owner said no" calls nothing. An incomplete consent cannot be saved either.
        for (bad in listOf(
            yes.copy(publishCcBy4 = false),
            yes.copy(recordAndFacts = false),
            yes.copy(ownOrAuthorised = false),
            yes.copy(signerIs = null),
            yes.copy(researcherAttested = false),
            yes.copy(explainedIn = null),
            yes.copy(explainedIn = "other", explainedInOther = ""),
        )) {
            assertFalse(bad.isComplete())
            try { store.agree(bad, ownerPin); fail("expected refusal for $bad") } catch (_: IllegalArgumentException) {}
        }
        assertEquals(before, allFiles())
        assertEquals(2, store.loadRound()!!.getInt("next_machine_no"))

        assertEquals("D1-02", store.agree(yes.copy(signerIs = "authorised"), ownerPin))
        assertEquals(3, store.loadRound()!!.getInt("next_machine_no"))
    }

    @Test fun optionalTicksAreNotNeeded() {
        val c = yes.copy(photo = false, film = false, signerName = "")
        assertTrue(c.neededSet())
        assertTrue(c.isComplete())
    }

    @Test fun aHalfUsedNumberAfterACrashIsSkippedNotReused() {
        start()
        // A crash after the consent was written but before round.json moved on.
        FieldPaths.writeAtomic(store.consentFile("D1-01-own-1"), "{\"left\":\"by a crash\"}")
        assertEquals("D1-02", store.agree(yes, ownerPin))
        assertEquals("{\"left\":\"by a crash\"}", store.consentFile("D1-01-own-1").readText())
    }

    // ---------------------------------------------------------- hash pinning

    @Test fun machinePinsTheConsentFileAndTheConsentPinsTheText() {
        start()
        val id = store.agree(yes, ownerPin)
        val m = store.loadMachine(id)
        val consentRef = m.getJSONObject("consent")
        assertEquals("D1-01-own-1", consentRef.getString("consent_id"))
        assertEquals(FieldPaths.sha256(store.consentFile("D1-01-own-1")), consentRef.getString("consent_file_sha256"))
        val c = store.ownerConsent(m)!!
        assertEquals(store.loadRound()!!.getJSONObject("consent_texts").getString(c.getJSONObject("text").getString("version")),
            c.getJSONObject("text").getString("sha256"))
        assertEquals("owner_ticked_researcher_attested", c.getJSONObject("evidence").getString("kind"))
        assertEquals("removed_from_next_version_on_request", c.getString("after_publication"))
        assertEquals("2026-12-12", c.getString("withdraw_until"))
        assertEquals("Rairo Mukamuri", c.getString("collector"))
    }

    @Test fun aChangedTextUnderTheSameVersionIsRefused() {
        start()
        val changed = ownerPin.copy(sha256 = "c".repeat(64))
        try { store.agree(yes, changed); fail("expected refusal") } catch (_: IllegalArgumentException) {}
        assertFalse(store.machineDir("D1-01").exists())
        assertFalse(store.consentFile("D1-01-own-1").exists())
    }

    @Test fun consentFilesAreWriteOnce() {
        start()
        // A second round start must not replace the mechanic's record.
        try { start(); fail("expected refusal") } catch (_: IllegalArgumentException) {}
        assertEquals("D1-mech-1", store.loadRound()!!.getString("mechanic_consent_id"))
        assertEquals(1, store.consentsDir.listFiles()!!.size)
    }

    // --------------------------------------------------------- atomic writes

    @Test fun atomicWriteReplacesWholeAndLeavesNoTmp() {
        val f = File(tmp.root, "a/b/x.json")
        FieldPaths.writeAtomic(f, "{\"v\":1}")
        FieldPaths.writeAtomic(f, "{\"v\":2}")
        assertEquals("{\"v\":2}", f.readText())
        assertFalse(File(f.path + ".tmp").exists())
        assertEquals(listOf("x.json"), f.parentFile!!.list()!!.toList())
    }

    @Test fun aBadFileStopsAndIsNeverWrittenOver() {
        start()
        val id = store.agree(yes, ownerPin)
        val bad = "{\"machine_id\": \"D1-01\", \"takes\": [ cut off"
        store.machineFile(id).writeText(bad)
        try {
            store.saveFacts(id, JSONObject().put("category", "Pump"))
            fail("expected BadFileException")
        } catch (e: FieldStore.BadFileException) {
            assertEquals(store.machineFile(id), e.file)
        }
        assertEquals(bad, store.machineFile(id).readText())
        try { store.listMachines(); fail("expected BadFileException") } catch (_: FieldStore.BadFileException) {}
    }

    // ------------------------------------------------------------------ takes

    private fun fakeWav(f: File, seconds: Double, amp: Short = 3000): File {
        val w = WavStreamWriter(f, 48_000)
        val n = (48_000 * seconds).toInt()
        w.write(ShortArray(n) { if (it % 2 == 0) amp else (-amp).toShort() })
        return w.finish()
    }

    private fun result(f: File, take: String, flags: List<String> = emptyList()): FieldStore.TakeResult {
        val s = FieldStore.takeSeconds(take)
        return FieldStore.TakeResult(f, 48_000, 48_000, "UNPROCESSED", "off", "absent", "off",
            (48_000 * s).toLong(), (48_000 * s).toLong(), s, s + 0.01, -20.0, -25.0, 0.0, 0.0, flags, "2026-12-09T08:20:11Z")
    }

    @Test fun takesCarryConsentAndHashAndResumeAtTheRightStep() {
        start()
        val id = store.agree(yes, ownerPin)
        assertEquals(FieldStore.Step.RECEIPT, store.nextStep(store.loadMachine(id)))
        store.saveFacts(id, JSONObject().put("category", "Generator").put("fuel", "Diesel"))
        assertEquals(FieldStore.Step.T0, store.nextStep(store.loadMachine(id)))

        val f0 = store.nextTakeFile(id, "T0")
        assertEquals("D1-01_T0_a1.wav", f0.name)
        fakeWav(f0, 0.2)
        val rec = store.addTake(id, "T0", result(f0, "T0"))
        assertEquals("D1-01-own-1", rec.getString("consent_id"))
        assertEquals(FieldPaths.sha256(f0), rec.getString("wav_sha256"))
        assertTrue(rec.isNull("collector_flag"))
        assertFalse(rec.getBoolean("keep"))
        // Waiting for Clean or Redo survives a restart.
        assertEquals(FieldStore.Step.RESULT, store.nextStep(store.loadMachine(id)))

        // Redo keeps the file with keep=false and asks for T0 again, attempt 2.
        store.markTake(id, f0.name, clean = false)
        assertTrue(f0.exists())
        assertEquals(FieldStore.Step.T0, store.nextStep(store.loadMachine(id)))
        val f0b = store.nextTakeFile(id, "T0")
        assertEquals("D1-01_T0_a2.wav", f0b.name)
        fakeWav(f0b, 0.2)
        store.addTake(id, "T0", result(f0b, "T0"))
        store.markTake(id, f0b.name, clean = true)
        assertEquals(FieldStore.Step.T1, store.nextStep(store.loadMachine(id)))

        val f1 = store.nextTakeFile(id, "T1")
        fakeWav(f1, 0.2)
        store.addTake(id, "T1", result(f1, "T1"))
        store.markTake(id, f1.name, clean = true, t1End = "2026-12-09T08:20:41Z" to 81_234_567L)
        val m = store.loadMachine(id)
        assertEquals(FieldStore.Step.VERDICT, store.nextStep(m))
        assertEquals(81_234_567L, m.getJSONObject("t1_end").getLong("elapsed_realtime_ms"))

        val takes = store.takes(m)
        assertEquals(listOf("noisy", "clean", "clean"), takes.map { it.getString("collector_flag") })
        assertEquals(listOf(false, true, true), takes.map { it.getBoolean("keep") })
        assertEquals(listOf(true, true, true, true, false, false), store.statusDots(m).map { it.second })
    }

    private val verdict = FieldStore.Verdict("suspected", listOf("listening", "inspection"), "fairly_sure",
        "  Knock at the top end.  ", "mechanic")

    @Test fun verdictIsLockedInVersionsThenT2ThenDone() {
        start()
        val id = store.agree(yes, ownerPin)
        store.saveFacts(id, JSONObject().put("category", "Generator").put("fuel", "Diesel"))
        // Refused before a clean T1: the verdict belongs to the wait.
        try { store.lockVerdict(id, verdict); fail("verdict before T1") } catch (e: IllegalArgumentException) {}
        for (take in listOf("T0", "T1")) {
            val f = store.nextTakeFile(id, take); fakeWav(f, 0.1)
            store.addTake(id, take, result(f, take))
            store.markTake(id, f.name, clean = true, t1End = if (take == "T1") "2026-12-09T08:20:41Z" to 5L else null)
        }
        assertEquals(id, store.openMachineId())
        assertEquals(FieldStore.Step.VERDICT, store.nextStep(store.loadMachine(id)))

        // An incomplete verdict is refused and writes nothing.
        for (bad in listOf(verdict.copy(overall = null), verdict.copy(howJudged = emptyList()),
            verdict.copy(howSure = "maybe"), verdict.copy(enteredBy = null), verdict.copy(howJudged = listOf("smell")))) {
            try { store.lockVerdict(id, bad); fail("incomplete verdict $bad") } catch (e: IllegalArgumentException) {}
        }
        assertEquals(FieldStore.Step.VERDICT, store.nextStep(store.loadMachine(id)))

        store.lockVerdict(id, verdict)
        var m = store.loadMachine(id)
        assertEquals(FieldStore.Step.T2, store.nextStep(m))
        val v1 = store.latestVerdict(m)!!
        assertEquals("suspected", v1.getString("overall"))
        assertEquals("Knock at the top end.", v1.getString("text"))
        assertEquals("mechanic", v1.getString("entered_by"))
        assertFalse(m.getJSONObject("verdict").getBoolean("app_output_shown_before_lock"))

        // A later change appends a version and keeps the first.
        store.lockVerdict(id, verdict.copy(overall = "confirmed", enteredBy = "rairo_for_mechanic"))
        m = store.loadMachine(id)
        val versions = m.getJSONObject("verdict").getJSONArray("versions")
        assertEquals(2, versions.length())
        assertEquals("suspected", versions.getJSONObject(0).getString("overall"))
        assertEquals("confirmed", versions.getJSONObject(1).getString("overall"))
        assertEquals("open", m.getString("status"))

        // An early T2 logs the gap and the early flag.
        val f2 = store.nextTakeFile(id, "T2"); fakeWav(f2, 0.1)
        val t2 = store.addTake(id, "T2", result(f2, "T2"), waitSinceT1S = 63.24, t2Early = true)
        assertEquals(63.2, t2.getDouble("wait_since_t1_s"), 1e-9)
        assertTrue(t2.getBoolean("t2_early"))
        store.markTake(id, f2.name, clean = true)
        m = store.loadMachine(id)
        assertEquals(FieldStore.Step.DONE, store.nextStep(m))
        assertEquals("done", m.getString("status"))
        assertEquals(List(6) { true }, store.statusDots(m).map { it.second })
        assertEquals(null, store.openMachineId())
    }

    @Test fun aCrashedTakeIsRepairedAndWaitsForAChoice() {
        start()
        val id = store.agree(yes, ownerPin)
        store.saveFacts(id, JSONObject().put("category", "Pump").put("fuel", "Petrol"))
        val f = store.nextTakeFile(id, "T1")
        val w = WavStreamWriter(f, 48_000)
        w.write(ShortArray(48_000) { 1000 })
        w.close() // as a crash leaves it: a .part with a placeholder header
        assertTrue(File(f.path + ".part").exists())

        assertEquals(listOf("D1-01_T1_a1.wav"), store.recover())
        val m = store.loadMachine(id)
        val t = store.pendingTake(m)!!
        assertEquals("T1", t.getString("take"))
        assertEquals(48_000L, t.getLong("samples_got"))
        assertEquals(listOf("short", "interrupted"),
            (0 until t.getJSONArray("auto_flags").length()).map { t.getJSONArray("auto_flags").getString(it) })
        assertEquals(FieldPaths.sha256(f), t.getString("wav_sha256"))
        assertEquals(FieldStore.Step.RESULT, store.nextStep(m))
        // Nothing left to repair the second time.
        assertEquals(emptyList<String>(), store.recover())
        assertEquals("D1-01_T1_a2.wav", store.nextTakeFile(id, "T1").name)
    }

    // ------------------------------------------------------- the real texts

    private fun asset(name: String): ByteArray {
        // Unit tests run from the module directory.
        val f = listOf(File("src/main/assets/deze1/$name"), File("app/src/main/assets/deze1/$name")).first { it.exists() }
        return f.readBytes()
    }

    @Test fun ownerTextCarriesTheApprovedEditAndThePaperTicks() {
        val bytes = asset("consent_owner_en.txt")
        val p = ConsentTexts.parse(bytes)
        assertTrue(p.body.contains("They stay on this phone and Rairo's computer, kept privately by Rairo."))
        assertFalse(p.body.contains("on this paper"))
        assertEquals(listOf(ConsentTexts.TickKind.NEEDED, ConsentTexts.TickKind.NEEDED, ConsentTexts.TickKind.NEEDED,
            ConsentTexts.TickKind.OPTIONAL, ConsentTexts.TickKind.OPTIONAL), p.ticks.map { it.kind })
        assertEquals("I agree to their public release under CC BY 4.0.", p.ticks[2].text)
        assertFalse(String(bytes, Charsets.UTF_8).contains('—')) // no em-dash
        assertFalse(String(bytes, Charsets.UTF_8).contains('\r'))
    }

    @Test fun mechanicTextHasTwoNeededOneChoicePairAndFilm() {
        val p = ConsentTexts.parse(asset("consent_mechanic_en.txt"))
        assertEquals(listOf(ConsentTexts.TickKind.NEEDED, ConsentTexts.TickKind.NEEDED, ConsentTexts.TickKind.CHOICE,
            ConsentTexts.TickKind.CHOICE, ConsentTexts.TickKind.OPTIONAL), p.ticks.map { it.kind })
        assertEquals("Keep me anonymous. Credit “a Harare mechanic”.", p.ticks[3].text)
    }

    @Test fun textHashIsOverTheExactBytes() {
        val bytes = asset("consent_owner_en.txt")
        val t = ConsentTexts.Text(ConsentTexts.OWNER_VERSION, "en", bytes)
        assertEquals(FieldPaths.sha256(bytes), t.sha256)
        val oneByteMore = bytes + byteArrayOf(' '.code.toByte())
        assertFalse(FieldPaths.sha256(oneByteMore) == t.sha256)
        assertNotNull(t.parsed)
        assertArrayEquals(bytes, t.bytes)
    }

    // ------------------------------------------------- review fixes, Dec 8

    @Test fun bundledConsentTextsKeepTheirPinnedHashes() {
        // If git or an editor changes a line ending, these hashes change and
        // every Agree on a running round is refused. .gitattributes keeps them as is.
        assertEquals("f21bbae494f1b1825311efa08b727944bb23af92942b43ee3a2317cfbd1ec92f",
            FieldPaths.sha256(asset("consent_owner_en.txt")))
        assertEquals("82e4881a7a175149984955929a3c769db1dc4da7719540969081cb119471a5a7",
            FieldPaths.sha256(asset("consent_mechanic_en.txt")))
    }

    @Test fun consentIsCheckedForPresenceAndHash() {
        start()
        val id = store.agree(yes, ownerPin)
        val m = store.loadMachine(id)
        assertTrue(store.consentOk(m))
        assertTrue(store.statusDots(m)[0].second)
        val f = store.consentFile("$id-own-1")
        assertFalse("consent files are read-only", f.canWrite())
        f.setWritable(true)
        f.appendText(" ")
        assertFalse(store.consentOk(m))
        f.delete()
        assertFalse(store.consentOk(m))
        assertFalse(store.statusDots(m)[0].second)
    }

    @Test fun aRolledBackRenameAddsNoSecondRecord() {
        start()
        val id = store.agree(yes, ownerPin)
        store.saveFacts(id, JSONObject().put("category", "Pump").put("fuel", "Petrol"))
        val f = fakeWav(store.nextTakeFile(id, "T0"), 10.0)
        store.addTake(id, "T0", result(f, "T0"))
        // Power cut: machine.json kept the record, the rename to .wav was lost.
        assertTrue(f.renameTo(File(f.path + ".part")))
        assertEquals(listOf(f.name), store.recover())
        assertEquals(1, store.takes(store.loadMachine(id)).size)
        assertTrue(f.exists())
    }

    @Test fun takeRecordsCarryWhyTheyStoppedAndTheDeviceRate() {
        start()
        val id = store.agree(yes, ownerPin)
        store.saveFacts(id, JSONObject().put("category", "Pump").put("fuel", "Petrol"))
        val f = fakeWav(store.nextTakeFile(id, "T0"), 10.0)
        val t = store.addTake(id, "T0", result(f, "T0").copy(
            rateDevice = 16_000, clientSilenced = false, bufferBytes = 96_000, unprocessedSupported = true,
            readError = -6, stopReason = "read_error"))
        assertEquals(16_000, t.getInt("rate_device"))
        assertEquals("read_error", t.getString("stop_reason"))
        assertEquals(-6, t.getInt("read_error"))
        assertEquals(96_000, t.getInt("buffer_bytes"))
        assertTrue(t.getBoolean("unprocessed_supported"))
        assertTrue(t.isNull("write_error"))
    }

    @Test fun aCrashRepairedTakeSaysTheRequestedRateIsUnknown() {
        start()
        val id = store.agree(yes, ownerPin)
        store.saveFacts(id, JSONObject().put("category", "Pump").put("fuel", "Petrol"))
        val f = store.nextTakeFile(id, "T0")
        WavStreamWriter(f, 48_000).apply { write(ShortArray(4800) { 100 }); close() }
        store.recover()
        val t = store.pendingTake(store.loadMachine(id))!!
        assertTrue(t.isNull("rate_requested"))
        assertEquals("crash_repaired", t.getString("stop_reason"))
    }
}
