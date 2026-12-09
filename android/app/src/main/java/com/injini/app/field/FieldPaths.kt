package com.injini.app.field

import android.content.Context
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Where Field round data lives.
 *
 * The PLAN draws one tree, `files/Deze1/` with `private/` inside it. On the
 * phone it is split in two on purpose:
 *
 *  - [root]: `getExternalFilesDir(null)/Deze1`, that is
 *    `/storage/emulated/0/Android/data/com.injini.app/files/Deze1`. Audio,
 *    round.json and machine.json. Reachable by a plain `adb pull`.
 *  - [privateRoot]: `context.filesDir/Deze1/private`, inside the app sandbox.
 *    Consent records, names, contacts. Reachable only through
 *    `adb shell run-as com.injini.app`, never by a stray pull or a file app.
 *
 * Neither is backed up: the manifest sets allowBackup="false" and
 * data_extraction_rules.xml excludes every domain.
 */
object FieldPaths {
    /** One recorder per process, shared by the probe and the round screens. */
    val recording = AtomicBoolean(false)

    fun root(ctx: Context): File {
        val ext = ctx.getExternalFilesDir(null) ?: throw IOException("external files dir is not available")
        return File(ext, "Deze1")
    }

    fun privateRoot(ctx: Context): File = File(ctx.filesDir, "Deze1/private")

    /** Takes made from the probe screen. Kept apart from machine folders. */
    fun probeDir(ctx: Context): File = File(root(ctx), "probe")

    /** Every `.wav.part` under [dir], at any depth. */
    fun findParts(dir: File): List<File> =
        dir.walkTopDown().filter { it.isFile && it.name.endsWith(".wav.part") }.toList()

    /**
     * Writes [text] to `name.tmp`, syncs it, then renames over [target].
     * With [replace] false an existing target makes the move throw, which is
     * how write-once files are kept write-once.
     */
    fun writeAtomic(target: File, text: String, replace: Boolean = true) {
        target.parentFile?.mkdirs()
        val tmp = File(target.path + ".tmp")
        FileOutputStream(tmp).use { out ->
            out.write(text.toByteArray(Charsets.UTF_8))
            out.fd.sync()
        }
        // An atomic rename over the target: rename(2) on the phone. File.renameTo
        // would refuse to replace on some hosts, so the nio form is used.
        try {
            if (replace) {
                Files.move(tmp.toPath(), target.toPath(), StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
            } else {
                // Without options the move refuses an existing target. Within one
                // folder it is still a single rename(2).
                Files.move(tmp.toPath(), target.toPath())
            }
        } finally {
            tmp.delete()
        }
        syncDir(target.parentFile)
    }

    /**
     * Syncs a directory so a rename in it survives a power cut. Best effort:
     * some file systems refuse to open a directory, and then this does nothing.
     */
    fun syncDir(dir: File?) {
        if (dir == null) return
        runCatching {
            java.nio.channels.FileChannel.open(dir.toPath(), java.nio.file.StandardOpenOption.READ).use { it.force(true) }
        }
    }

    fun sha256(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }

    fun sha256(file: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buf = ByteArray(64 * 1024)
            while (true) {
                val n = input.read(buf)
                if (n < 0) break
                md.update(buf, 0, n)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }
}
