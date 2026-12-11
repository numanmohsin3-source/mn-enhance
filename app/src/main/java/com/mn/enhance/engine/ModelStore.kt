package com.mn.enhance.engine

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL

/**
 * AI model files are downloaded once from the project's GitHub release and then kept on the phone,
 * so every later enhancement runs fully offline.
 */
enum class AiModel(val fileName: String, val approxMb: Int, val label: String) {
    UPSCALER("realesr_general_x4v3.onnx", 5, "HD Upscaler"),
    FACE("gfpgan_v14_fp16.onnx", 171, "Face Restore"),
    COLORIZE("ddcolor_tiny_fp16.onnx", 130, "Colorizer");

    val url: String get() = "$RELEASE_BASE/$fileName"

    companion object {
        const val RELEASE_BASE =
            "https://github.com/numanmohsin3-source/mn-enhance/releases/download/models-v1"
    }
}

object ModelStore {

    private fun dir(context: Context): File =
        File(context.filesDir, "models").apply { mkdirs() }

    fun file(context: Context, model: AiModel): File = File(dir(context), model.fileName)

    fun isReady(context: Context, model: AiModel): Boolean {
        val f = file(context, model)
        return f.exists() && f.length() > 1_000_000L
    }

    /**
     * Makes sure the model exists locally, downloading it if needed.
     * [onProgress] receives 0..1 while downloading.
     */
    suspend fun ensure(
        context: Context,
        model: AiModel,
        onProgress: (Float) -> Unit
    ): File = withContext(Dispatchers.IO) {
        val target = file(context, model)
        if (isReady(context, model)) return@withContext target

        val part = File(target.parentFile, target.name + ".part")
        part.delete()

        var url = URL(model.url)
        var conn: HttpURLConnection? = null
        var redirects = 0
        while (true) {
            val c = url.openConnection() as HttpURLConnection
            c.instanceFollowRedirects = false
            c.connectTimeout = 20_000
            c.readTimeout = 60_000
            c.setRequestProperty("User-Agent", "MN-Enhance-Android")
            val code = c.responseCode
            if (code in 300..399) {
                val loc = c.getHeaderField("Location") ?: throw IOException("Redirect without location")
                c.disconnect()
                url = URL(url, loc)
                redirects++
                if (redirects > 8) throw IOException("Too many redirects")
                continue
            }
            if (code != HttpURLConnection.HTTP_OK) {
                c.disconnect()
                throw IOException("Model download failed (HTTP $code)")
            }
            conn = c
            break
        }

        val connection = conn!!
        try {
            val total = connection.contentLengthLong.takeIf { it > 0 } ?: (model.approxMb * 1_000_000L)
            var done = 0L
            var lastReport = 0L
            connection.inputStream.use { input ->
                part.outputStream().use { out ->
                    val buf = ByteArray(256 * 1024)
                    while (true) {
                        val n = input.read(buf)
                        if (n < 0) break
                        out.write(buf, 0, n)
                        done += n
                        if (done - lastReport > 512 * 1024) {
                            lastReport = done
                            onProgress((done.toFloat() / total).coerceIn(0f, 1f))
                        }
                    }
                }
            }
            if (done < 1_000_000L) throw IOException("Downloaded model is incomplete")
            if (!part.renameTo(target)) throw IOException("Could not save model")
            onProgress(1f)
            target
        } finally {
            connection.disconnect()
            part.delete()
        }
    }
}
