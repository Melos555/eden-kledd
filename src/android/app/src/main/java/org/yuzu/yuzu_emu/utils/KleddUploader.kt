// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

package org.yuzu.yuzu_emu.utils

import android.app.Activity
import android.app.AlertDialog
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.util.Base64
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.TextView
import android.widget.Toast
import java.io.ByteArrayOutputStream
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import org.json.JSONObject
import org.yuzu.yuzu_emu.BuildConfig

/**
 * [Kledd] Uploads the latest Eden log and frame dumps to the private test log repo
 * (BuildConfig.KLEDD_UPLOAD_REPO) through the GitHub contents API.
 * The token is baked in by CI from the KLEDD_UPLOAD_TOKEN secret.
 */
object KleddUploader {
    private const val MAX_FILE_BYTES = 40L * 1024 * 1024
    private const val MAX_SHADER_BYTES = 512L * 1024
    private const val MAX_SHADERS = 60

    @Volatile
    private var running = false

    fun upload(context: Context) {
        val appContext = context.applicationContext
        if (BuildConfig.KLEDD_UPLOAD_TOKEN.isEmpty()) {
            toast(appContext, "Kledd upload: this build has no upload key")
            return
        }
        if (running) {
            toast(appContext, "Kledd upload: already uploading")
            return
        }
        running = true

        // Progress dialog (only when we have an Activity to show it on).
        val activity = context as? Activity
        var dialog: AlertDialog? = null
        var bar: ProgressBar? = null
        var label: TextView? = null
        if (activity != null) {
            val pad = (20 * activity.resources.displayMetrics.density).toInt()
            bar = ProgressBar(activity, null, android.R.attr.progressBarStyleHorizontal).apply {
                max = 100
                progress = 0
            }
            label = TextView(activity).apply { text = "Getting files ready…" }
            val layout = LinearLayout(activity).apply {
                orientation = LinearLayout.VERTICAL
                setPadding(pad, pad, pad, pad / 2)
                addView(label)
                addView(bar)
            }
            dialog = AlertDialog.Builder(activity)
                .setTitle("Uploading test results")
                .setView(layout)
                .setCancelable(false)
                .create()
            dialog.show()
        } else {
            toast(appContext, "Uploading test results…")
        }

        val main = Handler(Looper.getMainLooper())
        val progress: (Int, Int, String) -> Unit = { done, total, name ->
            main.post {
                val percent = if (total == 0) 100 else done * 100 / total
                bar?.progress = percent
                label?.text = "$percent%  ($done of $total files)\n$name"
            }
        }

        Thread {
            val message = try {
                doUpload(progress)
            } catch (e: Exception) {
                "Kledd upload failed: ${e.javaClass.simpleName}: ${e.message}"
            } finally {
                running = false
            }
            main.post {
                try {
                    dialog?.dismiss()
                } catch (_: Exception) {
                }
            }
            toast(appContext, message)
        }.start()
    }

    private fun doUpload(progress: (Int, Int, String) -> Unit): String {
        val logDir = File(DirectoryInitialization.userDirectory + "/log")
        val stamp = SimpleDateFormat("yyyy-MM-dd_HH-mm-ss", Locale.US).format(Date())
        val model = Build.MODEL.replace(Regex("[^A-Za-z0-9]+"), "-")
        val folder = "${stamp}_${model}_${BuildConfig.VERSION_NAME}"
            .replace(Regex("[^A-Za-z0-9._-]+"), "-")

        val uploads = mutableListOf<Pair<String, ByteArray>>()
        val info = buildString {
            appendLine("time: $stamp")
            appendLine("app: ${BuildConfig.APPLICATION_ID} ${BuildConfig.VERSION_NAME}")
            appendLine("device: ${Build.MANUFACTURER} ${Build.MODEL} (${Build.DEVICE})")
            appendLine("android: ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})")
            appendLine("soc: ${if (Build.VERSION.SDK_INT >= 31) Build.SOC_MODEL else "?"}")
            appendLine("test switch on now: ${KleddTestSwitches.activeKey()}")
            appendLine("last game started with: ${KleddTestSwitches.lastRun()}")
            appendLine("tested so far: ${KleddTestSwitches.tested().sorted().joinToString()}")
            appendLine("files in log folder:")
            logDir.listFiles()?.sortedBy { it.name }?.forEach {
                appendLine("  ${it.name}  ${it.length()} bytes  modified ${Date(it.lastModified())}")
            }
        }
        uploads.add("info.txt" to info.toByteArray())

        logDir.listFiles()?.sortedBy { it.name }?.forEach { file ->
            if (!file.isFile || file.length() == 0L || file.length() > MAX_FILE_BYTES) {
                return@forEach
            }
            val name = file.name
            when {
                name.startsWith("eden_log") -> uploads.add(name to file.readBytes())
                name.startsWith("kledd_frame_") && name.endsWith(".bmp") -> {
                    val png = try { toPng(file) } catch (e: Throwable) { null }
                    if (png != null) {
                        uploads.add(name.removeSuffix(".bmp") + ".png" to png)
                    } else {
                        uploads.add(name to file.readBytes())
                    }
                }
            }
        }

        // Translated SPIR-V shaders (gpu_log_shader_dumps), newest first, capped.
        val dumpDir = File(DirectoryInitialization.userDirectory + "/dump")
        dumpDir.walkTopDown()
            .filter { it.isFile && it.name.endsWith(".spv") && it.length() in 1..MAX_SHADER_BYTES }
            .sortedByDescending { it.lastModified() }
            .take(MAX_SHADERS)
            .forEach { uploads.add("shaders/${it.name}" to it.readBytes()) }

        var ok = 0
        val failures = mutableListOf<String>()
        for ((index, entry) in uploads.withIndex()) {
            val (name, bytes) = entry
            progress(index, uploads.size, name)
            var error = tryPut("$folder/$name", bytes)
            if (error != null) {
                Thread.sleep(2000)
                error = tryPut("$folder/$name", bytes)
            }
            if (error == null) ok++ else failures.add("$name ($error)")
        }
        progress(uploads.size, uploads.size, "done")
        return if (failures.isEmpty()) {
            "Uploaded $ok files to $folder 💜"
        } else {
            "Uploaded $ok of ${uploads.size}. Failed: ${failures.joinToString()}"
        }
    }

    private fun toPng(file: File): ByteArray? {
        val bitmap = BitmapFactory.decodeFile(file.absolutePath) ?: return null
        val out = ByteArrayOutputStream()
        val compressed = bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
        bitmap.recycle()
        return if (compressed) out.toByteArray() else null
    }

    private fun tryPut(path: String, bytes: ByteArray): String? = try {
        putFile(path, bytes)
    } catch (e: Exception) {
        "${e.javaClass.simpleName}: ${e.message}"
    }

    /** Returns null on success, or a short error. */
    private fun putFile(path: String, bytes: ByteArray): String? {
        val url = URL("https://api.github.com/repos/${BuildConfig.KLEDD_UPLOAD_REPO}/contents/$path")
        val body = JSONObject()
            .put("message", "Test results: $path")
            .put("content", Base64.encodeToString(bytes, Base64.NO_WRAP))
            .toString()
            .toByteArray()
        val connection = url.openConnection() as HttpURLConnection
        try {
            connection.requestMethod = "PUT"
            connection.connectTimeout = 20_000
            connection.readTimeout = 120_000
            connection.doOutput = true
            connection.setRequestProperty("Authorization", "Bearer ${BuildConfig.KLEDD_UPLOAD_TOKEN}")
            connection.setRequestProperty("Accept", "application/vnd.github+json")
            connection.setRequestProperty("X-GitHub-Api-Version", "2022-11-28")
            connection.setRequestProperty("User-Agent", "eden-kledd-uploader")
            connection.setRequestProperty("Content-Type", "application/json")
            connection.setFixedLengthStreamingMode(body.size)
            connection.outputStream.use { it.write(body) }
            val code = connection.responseCode
            return if (code == 200 || code == 201) null else "HTTP $code"
        } finally {
            connection.disconnect()
        }
    }

    private fun toast(context: Context, text: String) {
        Handler(Looper.getMainLooper()).post {
            Toast.makeText(context, text, Toast.LENGTH_LONG).show()
        }
    }
}
