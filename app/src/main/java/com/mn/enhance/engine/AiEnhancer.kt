package com.mn.enhance.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.face.FaceLandmark
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import java.nio.FloatBuffer
import kotlin.coroutines.coroutineContext
import kotlin.coroutines.resume
import kotlin.math.cbrt
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt

/**
 * Real neural-network photo enhancement, all on-device:
 *  - Real-ESRGAN (realesr-general-x4v3) for 4x HD upscaling / deblur / denoise
 *  - GFPGAN v1.4 for face restoration (the same family of model used by popular enhancer apps)
 *  - DDColor-tiny for black & white photo colorization
 */
object AiEnhancer {

    /** Progress callback: stage text + overall fraction 0..1 */
    fun interface Progress {
        fun update(stage: String, fraction: Float)
    }

    // Longest side fed to the 4x upscaler (output is 4x this). Keeps phones responsive.
    private const val SR_MAX_INPUT = 900
    private const val SR_TILE = 160
    private const val SR_PAD = 12

    private val env: OrtEnvironment by lazy { OrtEnvironment.getEnvironment() }
    private val sessions = HashMap<AiModel, OrtSession>()

    private fun threads() = Runtime.getRuntime().availableProcessors().coerceIn(2, 8)

    @Synchronized
    private fun session(context: Context, model: AiModel): OrtSession {
        sessions[model]?.let { return it }
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(threads())
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        val s = env.createSession(ModelStore.file(context, model).absolutePath, opts)
        sessions[model] = s
        return s
    }

    /** Frees the big models from memory (e.g. when the screen is closed). */
    @Synchronized
    fun release() {
        sessions.values.forEach { runCatching { it.close() } }
        sessions.clear()
    }

    suspend fun ensureModels(context: Context, models: List<AiModel>, progress: Progress) {
        for (m in models) {
            if (!ModelStore.isReady(context, m)) {
                ModelStore.ensure(context, m) { f ->
                    progress.update("Downloading ${m.label} model (${m.approxMb} MB, one time)…", f)
                }
            }
        }
    }

    // ---------------------------------------------------------------- full pipeline

    /**
     * One-tap enhance: HD upscale the whole photo, then restore every face.
     * Returns a bitmap up to 4x the (capped) input size.
     */
    suspend fun enhance(
        context: Context,
        source: Bitmap,
        restoreFaces: Boolean,
        progress: Progress
    ): Bitmap = withContext(Dispatchers.Default) {
        val needed = buildList {
            add(AiModel.UPSCALER)
            if (restoreFaces) add(AiModel.FACE)
        }
        ensureModels(context, needed, progress)

        val input = capLongSide(source, SR_MAX_INPUT)
        val faces = if (restoreFaces) detectFaces(input) else emptyList()
        val faceShare = if (faces.isEmpty()) 0f else 0.35f

        val upscaled = upscale4x(context, input) { f ->
            progress.update("AI HD Upscale… ${(f * 100).roundToInt()}%", f * (1f - faceShare))
        }
        if (faces.isEmpty()) return@withContext upscaled

        val scale = upscaled.width.toFloat() / input.width.toFloat()
        restoreFacesInto(context, input, upscaled, scale, faces) { i, n ->
            progress.update("AI Face Restore ${i + 1}/$n…", (1f - faceShare) + faceShare * (i.toFloat() / n))
        }
        upscaled
    }

    /** Face restore only, keeping the original resolution. */
    suspend fun restoreFacesOnly(
        context: Context,
        source: Bitmap,
        progress: Progress
    ): Pair<Bitmap, Int> = withContext(Dispatchers.Default) {
        ensureModels(context, listOf(AiModel.FACE), progress)
        val base = source.copy(Bitmap.Config.ARGB_8888, true)
        val detectSrc = capLongSide(source, 1280)
        val faces = detectFaces(detectSrc)
        if (faces.isEmpty()) return@withContext base to 0
        val k = source.width.toFloat() / detectSrc.width.toFloat()
        val scaled = faces.map { f -> FloatArray(f.size) { f[it] * k } }
        restoreFacesInto(context, source, base, 1f, scaled) { i, n ->
            progress.update("AI Face Restore ${i + 1}/$n…", i.toFloat() / n)
        }
        base to faces.size
    }

    // ---------------------------------------------------------------- Real-ESRGAN

    private suspend fun upscale4x(context: Context, src: Bitmap, onProgress: (Float) -> Unit): Bitmap {
        val s = session(context, AiModel.UPSCALER)
        val inName = s.inputNames.first()
        val w = src.width
        val h = src.height
        val pixels = IntArray(w * h)
        src.getPixels(pixels, 0, w, 0, 0, w, h)

        val ow = w * 4
        val oh = h * 4
        val out = IntArray(ow * oh)

        val tilesX = (w + SR_TILE - 1) / SR_TILE
        val tilesY = (h + SR_TILE - 1) / SR_TILE
        val total = tilesX * tilesY
        var doneTiles = 0

        val tileIn = SR_TILE + 2 * SR_PAD
        val plane = tileIn * tileIn
        val inBuf = FloatArray(3 * plane)

        for (ty in 0 until tilesY) {
            for (tx in 0 until tilesX) {
                coroutineContext.ensureActive()
                val x0 = tx * SR_TILE
                val y0 = ty * SR_TILE
                val cw = min(SR_TILE, w - x0)
                val ch = min(SR_TILE, h - y0)
                // Always feed a fixed tile size (edge pixels are clamped) for consistent speed.
                for (yy in 0 until tileIn) {
                    val sy = (y0 - SR_PAD + yy).coerceIn(0, h - 1)
                    for (xx in 0 until tileIn) {
                        val sx = (x0 - SR_PAD + xx).coerceIn(0, w - 1)
                        val p = pixels[sy * w + sx]
                        val i = yy * tileIn + xx
                        inBuf[i] = ((p shr 16) and 0xFF) / 255f
                        inBuf[plane + i] = ((p shr 8) and 0xFF) / 255f
                        inBuf[2 * plane + i] = (p and 0xFF) / 255f
                    }
                }
                val tensor = OnnxTensor.createTensor(
                    env, FloatBuffer.wrap(inBuf), longArrayOf(1, 3, tileIn.toLong(), tileIn.toLong())
                )
                tensor.use { t ->
                    s.run(mapOf(inName to t)).use { res ->
                        val o = (res.get(0) as OnnxTensor).floatBuffer
                        val outTile = tileIn * 4
                        val oPlane = outTile * outTile
                        val arr = FloatArray(3 * oPlane)
                        o.get(arr)
                        val pad4 = SR_PAD * 4
                        for (yy in 0 until ch * 4) {
                            val dstRow = (y0 * 4 + yy) * ow + x0 * 4
                            val srcRow = (pad4 + yy) * outTile + pad4
                            for (xx in 0 until cw * 4) {
                                val si = srcRow + xx
                                val r = (arr[si] * 255f).roundToInt().coerceIn(0, 255)
                                val g = (arr[oPlane + si] * 255f).roundToInt().coerceIn(0, 255)
                                val b = (arr[2 * oPlane + si] * 255f).roundToInt().coerceIn(0, 255)
                                out[dstRow + xx] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                            }
                        }
                    }
                }
                doneTiles++
                onProgress(doneTiles.toFloat() / total)
            }
        }
        val result = Bitmap.createBitmap(ow, oh, Bitmap.Config.ARGB_8888)
        result.setPixels(out, 0, ow, 0, 0, ow, oh)
        return result
    }

    // ---------------------------------------------------------------- GFPGAN

    // FFHQ 512 alignment template (eye L, eye R, nose, mouth L, mouth R) used by GFPGAN.
    private val FFHQ_512 = floatArrayOf(
        192.98138f, 239.94708f,
        318.90277f, 240.19360f,
        256.63416f, 314.01935f,
        201.26117f, 371.41043f,
        313.08905f, 371.15118f
    )
    private const val FACE_SIZE = 512

    private val faceDetector by lazy {
        FaceDetection.getClient(
            FaceDetectorOptions.Builder()
                .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
                .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
                .setMinFaceSize(0.04f)
                .build()
        )
    }

    /** Returns 5 landmarks per face (x,y pairs) in image order: eyeL, eyeR, nose, mouthL, mouthR. */
    private suspend fun detectFaces(bitmap: Bitmap): List<FloatArray> =
        suspendCancellableCoroutine { cont ->
            try {
                faceDetector.process(InputImage.fromBitmap(bitmap, 0))
                    .addOnSuccessListener { faces: List<Face> ->
                        val list = faces.mapNotNull { landmarks5(it) }
                        if (cont.isActive) cont.resume(list)
                    }
                    .addOnFailureListener { if (cont.isActive) cont.resume(emptyList()) }
            } catch (_: Throwable) {
                if (cont.isActive) cont.resume(emptyList())
            }
        }

    private fun landmarks5(face: Face): FloatArray? {
        val e1 = face.getLandmark(FaceLandmark.LEFT_EYE)?.position
        val e2 = face.getLandmark(FaceLandmark.RIGHT_EYE)?.position
        val nose = face.getLandmark(FaceLandmark.NOSE_BASE)?.position
        val m1 = face.getLandmark(FaceLandmark.MOUTH_LEFT)?.position
        val m2 = face.getLandmark(FaceLandmark.MOUTH_RIGHT)?.position
        val box = face.boundingBox
        if (box.width() < 24) return null
        if (e1 == null || e2 == null || nose == null || m1 == null || m2 == null) {
            // Fallback: estimate landmarks from the bounding box.
            val l = box.left.toFloat()
            val t = box.top.toFloat()
            val bw = box.width().toFloat()
            val bh = box.height().toFloat()
            return floatArrayOf(
                l + 0.32f * bw, t + 0.40f * bh,
                l + 0.68f * bw, t + 0.40f * bh,
                l + 0.50f * bw, t + 0.58f * bh,
                l + 0.36f * bw, t + 0.76f * bh,
                l + 0.64f * bw, t + 0.76f * bh
            )
        }
        // Order by image x so it matches the template regardless of subject's left/right naming.
        val (eyeL, eyeR) = if (e1.x <= e2.x) e1 to e2 else e2 to e1
        val (mouthL, mouthR) = if (m1.x <= m2.x) m1 to m2 else m2 to m1
        return floatArrayOf(
            eyeL.x, eyeL.y, eyeR.x, eyeR.y, nose.x, nose.y, mouthL.x, mouthL.y, mouthR.x, mouthR.y
        )
    }

    /** Least-squares similarity transform (no reflection) mapping src points -> dst points. */
    private fun similarity(src: FloatArray, dst: FloatArray): Matrix {
        val n = src.size / 2
        var sx = 0.0; var sy = 0.0; var dx = 0.0; var dy = 0.0
        for (i in 0 until n) {
            sx += src[2 * i]; sy += src[2 * i + 1]; dx += dst[2 * i]; dy += dst[2 * i + 1]
        }
        sx /= n; sy /= n; dx /= n; dy /= n
        var num1 = 0.0; var num2 = 0.0; var den = 0.0
        for (i in 0 until n) {
            val px = src[2 * i] - sx
            val py = src[2 * i + 1] - sy
            val qx = dst[2 * i] - dx
            val qy = dst[2 * i + 1] - dy
            num1 += px * qx + py * qy
            num2 += px * qy - py * qx
            den += px * px + py * py
        }
        val a = (num1 / den).toFloat()
        val b = (num2 / den).toFloat()
        val tx = (dx - (a * sx - b * sy)).toFloat()
        val ty = (dy - (b * sx + a * sy)).toFloat()
        return Matrix().apply {
            setValues(floatArrayOf(a, -b, tx, b, a, ty, 0f, 0f, 1f))
        }
    }

    /**
     * Crops every face from [cropSource] (landmarks in its coordinates), runs GFPGAN, and pastes
     * the restored face into [target], whose size is [targetScale] x cropSource.
     */
    private suspend fun restoreFacesInto(
        context: Context,
        cropSource: Bitmap,
        target: Bitmap,
        targetScale: Float,
        faces: List<FloatArray>,
        onFace: (Int, Int) -> Unit
    ) {
        val s = session(context, AiModel.FACE)
        val inName = s.inputNames.first()
        val paint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG)
        val mask = featherMask()
        val targetCanvas = Canvas(target)

        faces.forEachIndexed { idx, lm ->
            coroutineContext.ensureActive()
            onFace(idx, faces.size)
            val toFace = similarity(lm, FFHQ_512)

            val crop = Bitmap.createBitmap(FACE_SIZE, FACE_SIZE, Bitmap.Config.ARGB_8888)
            Canvas(crop).drawBitmap(cropSource, toFace, paint)

            val restored = runGfpgan(s, inName, crop)
            // Apply feathered alpha so the face blends smoothly into the photo.
            val px = IntArray(FACE_SIZE * FACE_SIZE)
            restored.getPixels(px, 0, FACE_SIZE, 0, 0, FACE_SIZE, FACE_SIZE)
            for (i in px.indices) {
                px[i] = (mask[i] shl 24) or (px[i] and 0x00FFFFFF)
            }
            val faceLayer = Bitmap.createBitmap(px, FACE_SIZE, FACE_SIZE, Bitmap.Config.ARGB_8888)

            val back = Matrix()
            if (!toFace.invert(back)) return@forEachIndexed
            back.postScale(targetScale, targetScale)
            targetCanvas.drawBitmap(faceLayer, back, paint)
        }
    }

    private fun runGfpgan(s: OrtSession, inName: String, crop: Bitmap): Bitmap {
        val n = FACE_SIZE
        val plane = n * n
        val px = IntArray(plane)
        crop.getPixels(px, 0, n, 0, 0, n, n)
        val buf = FloatArray(3 * plane)
        for (i in 0 until plane) {
            val p = px[i]
            buf[i] = ((p shr 16) and 0xFF) / 127.5f - 1f
            buf[plane + i] = ((p shr 8) and 0xFF) / 127.5f - 1f
            buf[2 * plane + i] = (p and 0xFF) / 127.5f - 1f
        }
        val outPx = IntArray(plane)
        OnnxTensor.createTensor(env, FloatBuffer.wrap(buf), longArrayOf(1, 3, n.toLong(), n.toLong())).use { t ->
            s.run(mapOf(inName to t)).use { res ->
                val o = FloatArray(3 * plane)
                (res.get(0) as OnnxTensor).floatBuffer.get(o)
                for (i in 0 until plane) {
                    val r = ((o[i] + 1f) * 127.5f).roundToInt().coerceIn(0, 255)
                    val g = ((o[plane + i] + 1f) * 127.5f).roundToInt().coerceIn(0, 255)
                    val b = ((o[2 * plane + i] + 1f) * 127.5f).roundToInt().coerceIn(0, 255)
                    outPx[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                }
            }
        }
        return Bitmap.createBitmap(outPx, n, n, Bitmap.Config.ARGB_8888)
    }

    /** Soft-edged alpha mask (0..255) for pasting the 512 face crop back. */
    private fun featherMask(): IntArray {
        val n = FACE_SIZE
        val border = 22f
        val fade = 70f
        val out = IntArray(n * n)
        for (y in 0 until n) {
            for (x in 0 until n) {
                val d = min(min(x.toFloat(), (n - 1 - x).toFloat()), min(y.toFloat(), (n - 1 - y).toFloat()))
                val t = ((d - border) / fade).coerceIn(0f, 1f)
                val smooth = t * t * (3f - 2f * t)
                out[y * n + x] = (smooth * 255f).roundToInt()
            }
        }
        return out
    }

    // ---------------------------------------------------------------- DDColor

    suspend fun colorize(
        context: Context,
        source: Bitmap,
        progress: Progress
    ): Bitmap = withContext(Dispatchers.Default) {
        ensureModels(context, listOf(AiModel.COLORIZE), progress)
        progress.update("AI Colorize…", 0.2f)
        val s = session(context, AiModel.COLORIZE)
        val inName = s.inputNames.first()
        val n = 512
        val plane = n * n

        // Model input: grayscale (L only) version of the image at 512x512, RGB in 0..1.
        val small = Bitmap.createScaledBitmap(source, n, n, true)
        val sp = IntArray(plane)
        small.getPixels(sp, 0, n, 0, 0, n, n)
        val buf = FloatArray(3 * plane)
        val lab = FloatArray(3)
        val rgb = FloatArray(3)
        for (i in 0 until plane) {
            val p = sp[i]
            rgbToLab((p shr 16) and 0xFF, (p shr 8) and 0xFF, p and 0xFF, lab)
            labToRgb(lab[0], 0f, 0f, rgb)
            buf[i] = rgb[0]; buf[plane + i] = rgb[1]; buf[2 * plane + i] = rgb[2]
        }
        val ab = FloatArray(2 * plane)
        OnnxTensor.createTensor(env, FloatBuffer.wrap(buf), longArrayOf(1, 3, n.toLong(), n.toLong())).use { t ->
            s.run(mapOf(inName to t)).use { res ->
                (res.get(0) as OnnxTensor).floatBuffer.get(ab)
            }
        }
        progress.update("AI Colorize… applying colors", 0.8f)

        // Combine predicted ab (upsampled) with the original full-resolution lightness.
        val w = source.width
        val h = source.height
        val px = IntArray(w * h)
        source.getPixels(px, 0, w, 0, 0, w, h)
        val fx = (n.toFloat() / w)
        val fy = (n.toFloat() / h)
        for (y in 0 until h) {
            coroutineContext.ensureActive()
            val gy = ((y + 0.5f) * fy - 0.5f).coerceIn(0f, (n - 1).toFloat())
            val y0 = gy.toInt()
            val y1 = min(y0 + 1, n - 1)
            val wy = gy - y0
            for (x in 0 until w) {
                val gx = ((x + 0.5f) * fx - 0.5f).coerceIn(0f, (n - 1).toFloat())
                val x0 = gx.toInt()
                val x1 = min(x0 + 1, n - 1)
                val wx = gx - x0
                val i00 = y0 * n + x0; val i01 = y0 * n + x1; val i10 = y1 * n + x0; val i11 = y1 * n + x1
                val a = bilerp(ab[i00], ab[i01], ab[i10], ab[i11], wx, wy)
                val b = bilerp(ab[plane + i00], ab[plane + i01], ab[plane + i10], ab[plane + i11], wx, wy)
                val p = px[y * w + x]
                rgbToLab((p shr 16) and 0xFF, (p shr 8) and 0xFF, p and 0xFF, lab)
                labToRgb(lab[0], a, b, rgb)
                val r = (rgb[0] * 255f).roundToInt().coerceIn(0, 255)
                val g = (rgb[1] * 255f).roundToInt().coerceIn(0, 255)
                val bl = (rgb[2] * 255f).roundToInt().coerceIn(0, 255)
                px[y * w + x] = (p and (0xFF shl 24)) or (r shl 16) or (g shl 8) or bl
            }
        }
        val result = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        result.setPixels(px, 0, w, 0, 0, w, h)
        result
    }

    private fun bilerp(v00: Float, v01: Float, v10: Float, v11: Float, wx: Float, wy: Float): Float {
        val top = v00 + (v01 - v00) * wx
        val bot = v10 + (v11 - v10) * wx
        return top + (bot - top) * wy
    }

    // sRGB (D65) <-> CIE Lab, matching skimage / OpenCV float conventions.
    private fun srgbToLinear(c: Float): Float =
        if (c <= 0.04045f) c / 12.92f else ((c + 0.055f) / 1.055f).pow(2.4f)

    private fun linearToSrgb(c: Float): Float {
        val v = if (c <= 0.0031308f) c * 12.92f else 1.055f * c.pow(1f / 2.4f) - 0.055f
        return v.coerceIn(0f, 1f)
    }

    private fun fLab(t: Float): Float = if (t > 0.008856f) cbrt(t) else 7.787f * t + 16f / 116f
    private fun fLabInv(t: Float): Float = if (t > 0.206893f) t * t * t else (t - 16f / 116f) / 7.787f

    private fun rgbToLab(r8: Int, g8: Int, b8: Int, out: FloatArray) {
        val r = srgbToLinear(r8 / 255f)
        val g = srgbToLinear(g8 / 255f)
        val b = srgbToLinear(b8 / 255f)
        val x = (0.412453f * r + 0.357580f * g + 0.180423f * b) / 0.950456f
        val y = 0.212671f * r + 0.715160f * g + 0.072169f * b
        val z = (0.019334f * r + 0.119193f * g + 0.950227f * b) / 1.088754f
        val fx = fLab(x); val fy = fLab(y); val fz = fLab(z)
        out[0] = if (y > 0.008856f) 116f * fy - 16f else 903.3f * y
        out[1] = 500f * (fx - fy)
        out[2] = 200f * (fy - fz)
    }

    private fun labToRgb(l: Float, a: Float, b: Float, out: FloatArray) {
        val fy = (l + 16f) / 116f
        val fx = fy + a / 500f
        val fz = fy - b / 200f
        val x = fLabInv(fx) * 0.950456f
        val y = fLabInv(fy)
        val z = fLabInv(fz) * 1.088754f
        val r = 3.240479f * x - 1.537150f * y - 0.498535f * z
        val g = -0.969256f * x + 1.875992f * y + 0.041556f * z
        val bl = 0.055648f * x - 0.204043f * y + 1.057311f * z
        out[0] = linearToSrgb(max(0f, r))
        out[1] = linearToSrgb(max(0f, g))
        out[2] = linearToSrgb(max(0f, bl))
    }

    // ---------------------------------------------------------------- helpers

    private fun capLongSide(bmp: Bitmap, maxSide: Int): Bitmap {
        val longest = max(bmp.width, bmp.height)
        if (longest <= maxSide) return bmp
        val r = maxSide.toFloat() / longest
        return Bitmap.createScaledBitmap(
            bmp, max(1, (bmp.width * r).roundToInt()), max(1, (bmp.height * r).roundToInt()), true
        )
    }
}
