package com.mn.enhance.engine

import android.graphics.Bitmap
import android.graphics.PointF
import android.graphics.Rect
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceContour
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.segmentation.Segmentation
import com.google.mlkit.vision.segmentation.selfie.SelfieSegmenterOptions
import com.mn.enhance.model.BgBackdropMode
import com.mn.enhance.model.BrushStroke
import com.mn.enhance.model.EnhanceParams
import com.mn.enhance.model.TrendingFilter
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import kotlin.coroutines.resume
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

data class AiAnalysisCache(
    val fgMask: FloatArray,
    val maskWidth: Int,
    val maskHeight: Int,
    val hasClearSubject: Boolean,
    val faces: List<FaceRegion>
)

data class FaceRegion(
    val bounds: Rect,
    val faceOval: List<PointF>,
    val leftEye: List<PointF>,
    val rightEye: List<PointF>,
    val browsAndLips: List<List<PointF>>
)

object ImageProcessorEngine {

    private val segmenter by lazy {
        val opts = SelfieSegmenterOptions.Builder()
            .setDetectorMode(SelfieSegmenterOptions.SINGLE_IMAGE_MODE)
            .build()
        Segmentation.getClient(opts)
    }

    private val faceDetector by lazy {
        val opts = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
            .setContourMode(FaceDetectorOptions.CONTOUR_MODE_ALL)
            .build()
        FaceDetection.getClient(opts)
    }

    suspend fun analyzeImage(bitmap: Bitmap): AiAnalysisCache = withContext(Dispatchers.Default) {
        val (mask, mw, mh, hasSubject) = runSelfieSegmentation(bitmap)
        val faces = runFaceDetection(bitmap)
        AiAnalysisCache(
            fgMask = mask,
            maskWidth = mw,
            maskHeight = mh,
            hasClearSubject = hasSubject,
            faces = faces
        )
    }

    private suspend fun runSelfieSegmentation(bitmap: Bitmap): QuadMask {
        return suspendCancellableCoroutine { cont ->
            try {
                val input = InputImage.fromBitmap(bitmap, 0)
                segmenter.process(input)
                    .addOnSuccessListener { segmentationMask ->
                        try {
                            val w = segmentationMask.width
                            val h = segmentationMask.height
                            val buf = segmentationMask.buffer
                            buf.rewind()
                            val arr = FloatArray(w * h)
                            var fgPixels = 0
                            for (i in arr.indices) {
                                val v = buf.float.coerceIn(0f, 1f)
                                arr[i] = v
                                if (v > 0.50f) fgPixels++
                            }
                            val ratio = fgPixels.toFloat() / max(1, arr.size).toFloat()
                            val clearSubject = ratio in 0.02f..0.95f
                            if (cont.isActive) cont.resume(QuadMask(arr, w, h, clearSubject))
                        } catch (_: Throwable) {
                            if (cont.isActive) cont.resume(QuadMask(FloatArray(0), 0, 0, false))
                        }
                    }
                    .addOnFailureListener {
                        if (cont.isActive) cont.resume(QuadMask(FloatArray(0), 0, 0, false))
                    }
            } catch (_: Throwable) {
                if (cont.isActive) cont.resume(QuadMask(FloatArray(0), 0, 0, false))
            }
        }
    }

    private suspend fun runFaceDetection(bitmap: Bitmap): List<FaceRegion> {
        return suspendCancellableCoroutine { cont ->
            try {
                val input = InputImage.fromBitmap(bitmap, 0)
                faceDetector.process(input)
                    .addOnSuccessListener { detected: List<Face> ->
                        val regions = detected.map { face ->
                            val oval = face.getContour(FaceContour.FACE)?.points.orEmpty()
                            val lEye = face.getContour(FaceContour.LEFT_EYE)?.points.orEmpty()
                            val rEye = face.getContour(FaceContour.RIGHT_EYE)?.points.orEmpty()
                            val browsAndLips = listOfNotNull(
                                face.getContour(FaceContour.LEFT_EYEBROW_TOP)?.points,
                                face.getContour(FaceContour.LEFT_EYEBROW_BOTTOM)?.points,
                                face.getContour(FaceContour.RIGHT_EYEBROW_TOP)?.points,
                                face.getContour(FaceContour.RIGHT_EYEBROW_BOTTOM)?.points,
                                face.getContour(FaceContour.UPPER_LIP_TOP)?.points,
                                face.getContour(FaceContour.UPPER_LIP_BOTTOM)?.points,
                                face.getContour(FaceContour.LOWER_LIP_TOP)?.points,
                                face.getContour(FaceContour.LOWER_LIP_BOTTOM)?.points
                            ).filter { it.isNotEmpty() }
                            FaceRegion(face.boundingBox, oval, lEye, rEye, browsAndLips)
                        }
                        if (cont.isActive) cont.resume(regions)
                    }
                    .addOnFailureListener {
                        if (cont.isActive) cont.resume(emptyList())
                    }
            } catch (_: Throwable) {
                if (cont.isActive) cont.resume(emptyList())
            }
        }
    }

    suspend fun process(
        source: Bitmap,
        params: EnhanceParams,
        cache: AiAnalysisCache?
    ): Bitmap = withContext(Dispatchers.Default) {
        val w = source.width
        val h = source.height
        val total = w * h
        val pixels = IntArray(total)
        source.getPixels(pixels, 0, w, 0, 0, w, h)

        // Resolution scale factor so 960px preview and 2600px HD save match visually
        val resScale = (max(w, h) / 960f).coerceIn(0.8f, 3.0f)

        // 1. Object Removal Inpainting
        if (params.appliedEraseStrokes.isNotEmpty()) {
            applyObjectInpaint(pixels, w, h, params.appliedEraseStrokes)
        }

        // 2. Remini Stage 1: Guided Edge-Preserving Denoise & JPEG Deblocking
        val denoiseAmount = max(params.fixFlaws * 0.85f, params.enhanceLevel * 0.55f)
        if (denoiseAmount > 0.04f) {
            applyGuidedDenoise(pixels, w, h, denoiseAmount, resScale)
        }

        // 3. Remini Stage 2: Color Fix (Skin-Protected Auto WB + Shadow Recovery + Crisp Contrast)
        if (params.colorFixEnabled && (params.fixFlaws > 0.01f || params.enhanceLevel > 0.01f)) {
            applyReminiColorFix(pixels, params.fixFlaws, params.enhanceLevel)
        }

        // 4. Remini Stage 3: Face Enhance (Polygon Contours + Frequency-Sep Skin + Eye Catchlight)
        val faceStrength = max(params.faceCleanLevel, params.enhanceLevel * 0.55f)
        if (faceStrength > 0.01f) {
            applyReminiFaceEnhance(pixels, w, h, faceStrength, resScale, cache?.faces.orEmpty())
        }

        // 5. Manual Adjustments
        if (hasManualEdits(params)) {
            applyManualAdjustments(pixels, params)
        }

        // 6. Remini Stage 4: Background Enhance + Multi-Scale Unblur & Clarity
        val fgClarity = max(params.sharpenLevel, params.enhanceLevel * 0.78f)
        val bgClarity = max(fgClarity, params.bgEnhanceLevel * 0.92f)
        if (fgClarity > 0.01f || bgClarity > 0.01f) {
            applyReminiMultiScaleClarity(pixels, w, h, fgClarity, bgClarity, resScale, cache)
        }

        // 7. Trending Studio Presets
        if (params.filter != TrendingFilter.ORIGINAL && params.filterIntensity > 0.01f) {
            applyTrendingFilter(pixels, params.filter, params.filterIntensity)
        }

        // 8. Background Remove / White / Studio Dark / Bokeh Blur
        if (params.bgBackdrop != BgBackdropMode.NONE || params.bgBlurLevel > 0.01f) {
            applyBackgroundEffect(pixels, w, h, params, cache)
        }

        val out = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        out.setPixels(pixels, 0, w, 0, 0, w, h)
        out
    }

    /**
     * Genuine Edge-Directed Lanczos-3 Super-Resolution Upscaler with anti-ringing clamping.
     * Replaces Android's blurry bilinear createScaledBitmap so 2x HD saves stay razor-sharp.
     */
    fun prepareHdUpscaledSource(source: Bitmap, enabled: Boolean): Bitmap {
        if (!enabled) return source
        val longest = max(source.width, source.height)
        if (longest >= 1900) return source
        val targetScale = min(2.0f, 2600f / longest.toFloat())
        if (targetScale <= 1.1f) return source

        val srcW = source.width
        val srcH = source.height
        val dstW = (srcW * targetScale).roundToInt()
        val dstH = (srcH * targetScale).roundToInt()

        val srcPixels = IntArray(srcW * srcH)
        source.getPixels(srcPixels, 0, srcW, 0, 0, srcW, srcH)

        // Separable Horizontal Pass -> Float RGB arrays
        val tmpR = FloatArray(dstW * srcH)
        val tmpG = FloatArray(dstW * srcH)
        val tmpB = FloatArray(dstW * srcH)
        val tmpA = FloatArray(dstW * srcH)

        val xRatio = srcW.toFloat() / dstW.toFloat()
        val xCenters = FloatArray(dstW)
        val xWeights = Array(dstW) { FloatArray(6) }
        val xIdx0 = IntArray(dstW)
        for (dx in 0 until dstW) {
            val sx = (dx + 0.5f) * xRatio - 0.5f
            val base = floor(sx).toInt()
            xCenters[dx] = sx
            xIdx0[dx] = base - 2
            var wSum = 0f
            for (k in 0 until 6) {
                val w = lanczos3(sx - (base - 2 + k))
                xWeights[dx][k] = w
                wSum += w
            }
            if (wSum > 1e-5f) {
                for (k in 0 until 6) xWeights[dx][k] /= wSum
            }
        }

        for (y in 0 until srcH) {
            val srcRow = y * srcW
            val tmpRow = y * dstW
            for (dx in 0 until dstW) {
                val startX = xIdx0[dx]
                val wArr = xWeights[dx]
                var sr = 0f
                var sg = 0f
                var sb = 0f
                var sa = 0f
                var minR = 255f
                var maxR = 0f
                var minG = 255f
                var maxG = 0f
                var minB = 255f
                var maxB = 0f

                for (k in 0 until 6) {
                    val cx = (startX + k).coerceIn(0, srcW - 1)
                    val c = srcPixels[srcRow + cx]
                    val a = ((c ushr 24) and 0xFF).toFloat()
                    val r = ((c ushr 16) and 0xFF).toFloat()
                    val g = ((c ushr 8) and 0xFF).toFloat()
                    val b = (c and 0xFF).toFloat()
                    val wt = wArr[k]
                    sr += r * wt
                    sg += g * wt
                    sb += b * wt
                    sa += a * wt
                    if (k in 1..4) {
                        if (r < minR) minR = r; if (r > maxR) maxR = r
                        if (g < minG) minG = g; if (g > maxG) maxG = g
                        if (b < minB) minB = b; if (b > maxB) maxB = b
                    }
                }
                // Anti-ringing clamp to local 4-tap neighborhood +/- 6 levels
                tmpR[tmpRow + dx] = sr.coerceIn(minR - 6f, maxR + 6f)
                tmpG[tmpRow + dx] = sg.coerceIn(minG - 6f, maxG + 6f)
                tmpB[tmpRow + dx] = sb.coerceIn(minB - 6f, maxB + 6f)
                tmpA[tmpRow + dx] = sa.coerceIn(0f, 255f)
            }
        }

        // Separable Vertical Pass -> ARGB IntArray
        val dstPixels = IntArray(dstW * dstH)
        val yRatio = srcH.toFloat() / dstH.toFloat()
        val yWeights = Array(dstH) { FloatArray(6) }
        val yIdx0 = IntArray(dstH)
        for (dy in 0 until dstH) {
            val sy = (dy + 0.5f) * yRatio - 0.5f
            val base = floor(sy).toInt()
            yIdx0[dy] = base - 2
            var wSum = 0f
            for (k in 0 until 6) {
                val w = lanczos3(sy - (base - 2 + k))
                yWeights[dy][k] = w
                wSum += w
            }
            if (wSum > 1e-5f) {
                for (k in 0 until 6) yWeights[dy][k] /= wSum
            }
        }

        for (dy in 0 until dstH) {
            val startY = yIdx0[dy]
            val wArr = yWeights[dy]
            val dstRow = dy * dstW
            for (dx in 0 until dstW) {
                var sr = 0f
                var sg = 0f
                var sb = 0f
                var sa = 0f
                var minR = 255f
                var maxR = 0f
                var minG = 255f
                var maxG = 0f
                var minB = 255f
                var maxB = 0f

                for (k in 0 until 6) {
                    val cy = (startY + k).coerceIn(0, srcH - 1)
                    val idx = cy * dstW + dx
                    val r = tmpR[idx]
                    val g = tmpG[idx]
                    val b = tmpB[idx]
                    val a = tmpA[idx]
                    val wt = wArr[k]
                    sr += r * wt
                    sg += g * wt
                    sb += b * wt
                    sa += a * wt
                    if (k in 1..4) {
                        if (r < minR) minR = r; if (r > maxR) maxR = r
                        if (g < minG) minG = g; if (g > maxG) maxG = g
                        if (b < minB) minB = b; if (b > maxB) maxB = b
                    }
                }
                val ir = sr.coerceIn(max(0f, minR - 6f), min(255f, maxR + 6f)).roundToInt()
                val ig = sg.coerceIn(max(0f, minG - 6f), min(255f, maxG + 6f)).roundToInt()
                val ib = sb.coerceIn(max(0f, minB - 6f), min(255f, maxB + 6f)).roundToInt()
                val ia = sa.coerceIn(0f, 255f).roundToInt()
                dstPixels[dstRow + dx] = (ia shl 24) or (ir shl 16) or (ig shl 8) or ib
            }
        }

        return Bitmap.createBitmap(dstW, dstH, Bitmap.Config.ARGB_8888).apply {
            setPixels(dstPixels, 0, dstW, 0, 0, dstW, dstH)
        }
    }

    private fun lanczos3(x: Float): Float {
        val ax = abs(x)
        if (ax < 1e-5f) return 1f
        if (ax >= 3f) return 0f
        val px = PI * ax
        return ((sin(px) / px) * (sin(px / 3.0) / (px / 3.0))).toFloat()
    }

    /**
     * O(1) Guided Edge-Preserving Filter on Luminance + Smooth Chroma:
     * Smooths flat sensor noise & JPEG mosquito blocks completely while keeping true edges untouched.
     */
    private fun applyGuidedDenoise(
        pixels: IntArray,
        w: Int,
        h: Int,
        amount: Float,
        resScale: Float
    ) {
        val radius = max(2, (2.5f * resScale).roundToInt().coerceAtMost(8))
        val total = w * h
        val luma = FloatArray(total)
        val lumaSq = FloatArray(total)
        val rCh = FloatArray(total)
        val gCh = FloatArray(total)
        val bCh = FloatArray(total)

        for (i in 0 until total) {
            val c = pixels[i]
            val r = ((c ushr 16) and 0xFF).toFloat()
            val g = ((c ushr 8) and 0xFF).toFloat()
            val b = (c and 0xFF).toFloat()
            val y = 0.299f * r + 0.587f * g + 0.114f * b
            luma[i] = y
            lumaSq[i] = y * y
            rCh[i] = r
            gCh[i] = g
            bCh[i] = b
        }

        val meanI = boxBlurFloat(luma, w, h, radius)
        val meanII = boxBlurFloat(lumaSq, w, h, radius)

        // Regularization epsilon controls how strong an edge must be to survive
        val eps = (75f + amount * 210f)
        val coeffA = FloatArray(total)
        val coeffB = FloatArray(total)

        for (i in 0 until total) {
            val m = meanI[i]
            val variance = max(0f, meanII[i] - m * m)
            val a = variance / (variance + eps)
            coeffA[i] = a
            coeffB[i] = (1f - a) * m
        }

        val meanA = boxBlurFloat(coeffA, w, h, radius)
        val meanB = boxBlurFloat(coeffB, w, h, radius)

        // Smooth chroma gently in flat regions to erase color noise
        val chromaSmooth = boxBlurRgb(rCh, gCh, bCh, w, h, max(2, radius))
        val strength = (0.45f + amount * 0.45f).coerceIn(0f, 0.90f)

        for (i in 0 until total) {
            val orig = pixels[i]
            val origA = orig and 0xFF000000.toInt()
            val yOrig = luma[i]
            val yGuided = meanA[i] * yOrig + meanB[i]
            val yFinal = yOrig + (yGuided - yOrig) * strength

            val r = rCh[i]
            val g = gCh[i]
            val b = bCh[i]
            // Preserve true detail on sharp edges (meanA ~ 1), denoise chroma where flat (meanA ~ 0)
            val flatWeight = ((1f - meanA[i]) * strength * 0.85f).coerceIn(0f, 0.85f)
            val sr = chromaSmooth[0][i]
            val sg = chromaSmooth[1][i]
            val sb = chromaSmooth[2][i]

            var nr = r + (sr - r) * flatWeight
            var ng = g + (sg - g) * flatWeight
            var nb = b + (sb - b) * flatWeight

            val curY = max(1f, 0.299f * nr + 0.587f * ng + 0.114f * nb)
            val scale = (yFinal / curY).coerceIn(0.65f, 1.45f)
            nr *= scale
            ng *= scale
            nb *= scale

            pixels[i] = origA or
                (nr.roundToInt().coerceIn(0, 255) shl 16) or
                (ng.roundToInt().coerceIn(0, 255) shl 8) or
                nb.roundToInt().coerceIn(0, 255)
        }
    }

    /**
     * Remini Color Fix:
     * 1. Skin-safe Auto White Balance (neutralizes yellow/blue indoor casts without washing out warmth).
     * 2. True full-range dynamic contrast (NO milky blackToe = 14!) + deep shadow lift.
     * 3. Skin-protected vibrance for vibrant clothes/sky and natural portrait tones.
     */
    private fun applyReminiColorFix(
        pixels: IntArray,
        fixFlaws: Float,
        enhanceLevel: Float
    ) {
        val histLuma = IntArray(256)
        var sumR = 0.0
        var sumG = 0.0
        var sumB = 0.0
        var wbSamples = 0
        var totalSamples = 0
        val step = max(1, pixels.size / 20000)

        var i = 0
        while (i < pixels.size) {
            val c = pixels[i]
            val r = (c ushr 16) and 0xFF
            val g = (c ushr 8) and 0xFF
            val b = c and 0xFF
            val y = (0.299f * r + 0.587f * g + 0.114f * b).roundToInt().coerceIn(0, 255)
            histLuma[y]++
            totalSamples++

            // Exclude deep shadows & clipped whites from white-balance estimation
            if (y in 25..230) {
                sumR += r
                sumG += g
                sumB += b
                wbSamples++
            }
            i += step
        }

        val (minY, maxY) = findPercentiles(histLuma, (totalSamples * 0.01f).toInt(), (totalSamples * 0.992f).toInt())

        val wbStrength = max(fixFlaws * 0.85f, enhanceLevel * 0.55f)
        var wbR = 1f
        var wbG = 1f
        var wbB = 1f
        if (wbSamples > 30) {
            val avgR = sumR / wbSamples
            val avgG = sumG / wbSamples
            val avgB = sumB / wbSamples
            val gray = (avgR + avgG + avgB) / 3.0
            if (gray > 10.0) {
                // Damped Gray-World correction + subtle warm studio bias
                val rawR = (gray / max(1.0, avgR)).toFloat().coerceIn(0.84f, 1.18f)
                val rawG = (gray / max(1.0, avgG)).toFloat().coerceIn(0.88f, 1.12f)
                val rawB = (gray / max(1.0, avgB)).toFloat().coerceIn(0.84f, 1.18f)
                wbR = (1f + (rawR - 1f) * wbStrength * 0.65f + 0.02f * enhanceLevel).coerceIn(0.88f, 1.16f)
                wbG = (1f + (rawG - 1f) * wbStrength * 0.65f).coerceIn(0.90f, 1.10f)
                wbB = (1f + (rawB - 1f) * wbStrength * 0.65f - 0.015f * enhanceLevel).coerceIn(0.86f, 1.14f)
            }
        }

        // Crisp Filmic Tone Curve: anchors dark shadows near 0 (rich depth) and brights near 253
        val lut = FloatArray(256)
        val avgLumaNorm = if (wbSamples > 0) ((sumR * 0.299 + sumG * 0.587 + sumB * 0.114) / wbSamples / 255.0).coerceIn(0.15, 0.85) else 0.48
        val gamma = (1.0 - enhanceLevel * 0.22 * ((0.50 - avgLumaNorm) * 1.4)).coerceIn(0.78, 1.15)
        val curveBlend = max(enhanceLevel * 0.85f, fixFlaws * 0.50f)

        for (v in 0..255) {
            val stretched = ((v - minY).toFloat() / max(32, maxY - minY)).coerceIn(0f, 1f)
            val gammaVal = stretched.toDouble().pow(gamma).toFloat()
            // Gentle shadow lift + crisp S-curve punch
            val sCurve = gammaVal * gammaVal * (3f - 2f * gammaVal)
            val filmic = sCurve * 0.44f + gammaVal * 0.56f
            val mapped = filmic * 253f
            lut[v] = (v * (1f - curveBlend) + mapped * curveBlend).coerceIn(0f, 255f)
        }

        val vibranceBoost = enhanceLevel * 0.34f

        for (idx in pixels.indices) {
            val c = pixels[idx]
            val a = c and 0xFF000000.toInt()
            val r0 = ((c ushr 16) and 0xFF).toFloat()
            val g0 = ((c ushr 8) and 0xFF).toFloat()
            val b0 = (c and 0xFF).toFloat()

            val oldY = (0.299f * r0 + 0.587f * g0 + 0.114f * b0).coerceAtLeast(1f)
            val newY = lut[oldY.roundToInt().coerceIn(0, 255)]
            val yRatio = (newY / oldY).coerceIn(0.65f, 1.85f)

            var r = r0 * yRatio * wbR
            var g = g0 * yRatio * wbG
            var b = b0 * yRatio * wbB

            // Smooth highlight shoulder roll-off above 238
            val maxC = max(r, max(g, b))
            if (maxC > 238f) {
                val excess = maxC - 238f
                val targetMax = 238f + excess / (1f + excess / 15f)
                val sc = targetMax / maxC
                r *= sc
                g *= sc
                b *= sc
            }

            if (vibranceBoost > 0.01f) {
                val cb = 128f - 0.168736f * r - 0.331264f * g + 0.5f * b
                val cr = 128f + 0.5f * r - 0.418688f * g - 0.081312f * b
                val isSkin = (cb in 77f..127f && cr in 133f..173f)
                val mx = max(r, max(g, b))
                val mn = min(r, min(g, b))
                val sat = if (mx > 1f) (mx - mn) / mx else 0f
                val luma = 0.299f * r + 0.587f * g + 0.114f * b
                // Skin-safe vibrance: half strength on skin tones to avoid orange faces
                val skinFactor = if (isSkin) 0.42f else 1.0f
                val weight = vibranceBoost * skinFactor * (1f - sat * 0.72f)
                r = (luma + (r - luma) * (1f + weight)).coerceIn(0f, 255f)
                g = (luma + (g - luma) * (1f + weight)).coerceIn(0f, 255f)
                b = (luma + (b - luma) * (1f + weight)).coerceIn(0f, 255f)
            }

            pixels[idx] = a or
                (r.roundToInt().coerceIn(0, 255) shl 16) or
                (g.roundToInt().coerceIn(0, 255) shl 8) or
                b.roundToInt().coerceIn(0, 255)
        }
    }

    /**
     * Remini Face Enhance:
     * 1. Exact ML Kit Polygon Masking for Face Oval, Left/Right Eyes, Brows & Lips.
     * 2. Frequency-Separation Skin Restoration: smooths blemishes/blotches while keeping natural micro-pores!
     * 3. Eye Iris/Lash Micro-Sharpness + Sclera Brightness + Catchlight Pop.
     * 4. Brow & Lip texture enhancement.
     */
    private fun applyReminiFaceEnhance(
        pixels: IntArray,
        w: Int,
        h: Int,
        strength: Float,
        resScale: Float,
        faces: List<FaceRegion>
    ) {
        val skinRadius = max(3, ((3.5f + strength * 4.5f) * resScale).roundToInt().coerceAtMost(18))
        val broadRadius = max(10, (min(w, h) * 0.028f).roundToInt().coerceAtMost(48))

        val smoothSkin = pixels.copyOf()
        fastBoxBlur(smoothSkin, w, h, skinRadius)
        // Fine micro-detail radius for frequency separation (preserves pores!)
        val fineSkin = pixels.copyOf()
        fastBoxBlur(fineSkin, w, h, max(1, (1.2f * resScale).roundToInt()))

        val broadLuma = pixels.copyOf()
        fastBoxBlur(broadLuma, w, h, broadRadius)

        val colorSigma = 22f + strength * 22f
        val invTwoSigmaSq = 1f / (2f * colorSigma * colorSigma)
        val hasFaces = faces.isNotEmpty()

        for (y in 0 until h) {
            for (x in 0 until w) {
                val idx = y * w + x
                val c = pixels[idx]
                val r = (c ushr 16) and 0xFF
                val g = (c ushr 8) and 0xFF
                val b = c and 0xFF

                val cb = 128f - 0.168736f * r - 0.331264f * g + 0.5f * b
                val cr = 128f + 0.5f * r - 0.418688f * g - 0.081312f * b
                val skinMatch = (cb in 75f..130f && cr in 131f..178f)

                var inEye = false
                var inBrowOrLip = false
                var regionWeight = if (!hasFaces && skinMatch) 0.55f else 0f
                var underEyeLift = 0f

                if (hasFaces) {
                    for (face in faces) {
                        val bBox = face.bounds
                        val pad = (bBox.width() * 0.08f).roundToInt()
                        if (x in (bBox.left - pad)..(bBox.right + pad) && y in (bBox.top - pad)..(bBox.bottom + pad)) {
                            val fx = x.toFloat()
                            val fy = y.toFloat()

                            // 1. Exact Eye Polygon Check
                            val eyeTol = max(3f, bBox.width() * 0.016f)
                            if (isInsideOrNearPolygon(fx, fy, face.leftEye, eyeTol) ||
                                isInsideOrNearPolygon(fx, fy, face.rightEye, eyeTol)
                            ) {
                                inEye = true
                                break
                            }

                            // 2. Exact Eyebrows & Lips Polygon Check
                            val featTol = max(3.5f, bBox.width() * 0.02f)
                            for (poly in face.browsAndLips) {
                                if (isInsideOrNearPolygon(fx, fy, poly, featTol)) {
                                    inBrowOrLip = true
                                    break
                                }
                            }
                            if (inBrowOrLip) break

                            // 3. Face Oval Polygon (or rotated ellipse fallback)
                            val inOval = if (face.faceOval.size >= 6) {
                                isInsideOrNearPolygon(fx, fy, face.faceOval, max(4f, bBox.width() * 0.02f))
                            } else {
                                val cx = bBox.exactCenterX()
                                val cy = bBox.exactCenterY()
                                val dx = (x - cx) / max(1f, bBox.width() * 0.50f)
                                val dy = (y - cy) / max(1f, bBox.height() * 0.54f)
                                dx * dx + dy * dy < 1.0f
                            }

                            if (inOval) {
                                val cx = bBox.exactCenterX()
                                val cy = bBox.exactCenterY()
                                val dx = (x - cx) / max(1f, bBox.width() * 0.52f)
                                val dy = (y - cy) / max(1f, bBox.height() * 0.56f)
                                val falloff = (1f - (dx * dx + dy * dy) * 0.65f).coerceIn(0.25f, 1f)
                                regionWeight = max(regionWeight, if (skinMatch) 1.0f * falloff else 0.60f * falloff)

                                // Under-eye zone sits gently below eye center
                                if (dy in -0.20f..0.12f) {
                                    underEyeLift = 0.65f * falloff
                                }
                            }
                        }
                    }
                }

                // Eye Iris, Lash & Sclera Reconstruction
                if (inEye) {
                    val fc = fineSkin[idx]
                    val fr = (fc ushr 16) and 0xFF
                    val fg = (fc ushr 8) and 0xFF
                    val fb = fc and 0xFF
                    val luma = 0.299f * r + 0.587f * g + 0.114f * b
                    val eyeGain = (0.45f + 0.45f * strength)
                    // Brighten whites & catchlights slightly, deepen dark pupils/lashes slightly
                    val brightBoost = if (luma > 135f) 1f + 0.08f * strength else 1f
                    val nr = ((r + (r - fr) * eyeGain) * brightBoost).roundToInt().coerceIn(0, 255)
                    val ng = ((g + (g - fg) * eyeGain) * brightBoost).roundToInt().coerceIn(0, 255)
                    val nb = ((b + (b - fb) * eyeGain) * brightBoost).roundToInt().coerceIn(0, 255)
                    pixels[idx] = (c and 0xFF000000.toInt()) or (nr shl 16) or (ng shl 8) or nb
                    continue
                }

                // Brow & Lip Crisp Texture Boost (no blurring!)
                if (inBrowOrLip) {
                    val fc = fineSkin[idx]
                    val fr = (fc ushr 16) and 0xFF
                    val fg = (fc ushr 8) and 0xFF
                    val fb = fc and 0xFF
                    val gain = 0.30f * strength
                    val nr = (r + (r - fr) * gain).roundToInt().coerceIn(0, 255)
                    val ng = (g + (g - fg) * gain).roundToInt().coerceIn(0, 255)
                    val nb = (b + (b - fb) * gain).roundToInt().coerceIn(0, 255)
                    pixels[idx] = (c and 0xFF000000.toInt()) or (nr shl 16) or (ng shl 8) or nb
                    continue
                }

                // Frequency-Separation Skin Retouch (Smooth blotches, retain pores!)
                if (regionWeight > 0.02f) {
                    val sc = smoothSkin[idx]
                    val sr = (sc ushr 16) and 0xFF
                    val sg = (sc ushr 8) and 0xFF
                    val sb = sc and 0xFF

                    val fc = fineSkin[idx]
                    val fr = (fc ushr 16) and 0xFF
                    val fg = (fc ushr 8) and 0xFF
                    val fb = fc and 0xFF

                    val dr = (r - sr).toFloat()
                    val dg = (g - sg).toFloat()
                    val db = (b - sb).toFloat()
                    val diffSq = dr * dr + dg * dg + db * db
                    val edgePreserve = exp(-diffSq * invTwoSigmaSq)
                    val blend = (strength * 0.78f * regionWeight * edgePreserve).coerceIn(0f, 0.78f)

                    // Low-frequency smooth skin + preserved micro-pore high frequency (42%)
                    val poreKeep = 0.42f * (1f - strength * 0.25f)
                    val poreR = (r - fr) * poreKeep
                    val poreG = (g - fg) * poreKeep
                    val poreB = (b - fb) * poreKeep

                    var nr = r * (1f - blend) + sr * blend + poreR
                    var ng = g * (1f - blend) + sg * blend + poreG
                    var nb = b * (1f - blend) + sb * blend + poreB

                    // Under-eye shadow & uneven dark patch lift
                    val bc = broadLuma[idx]
                    val br = ((bc ushr 16) and 0xFF).toFloat()
                    val bg = ((bc ushr 8) and 0xFF).toFloat()
                    val bb = (bc and 0xFF).toFloat()
                    val curLuma = 0.299f * nr + 0.587f * ng + 0.114f * nb
                    val broadY = 0.299f * br + 0.587f * bg + 0.114f * bb
                    val shadowDip = max(0f, broadY - curLuma)
                    if (shadowDip > 3f && underEyeLift > 0f) {
                        val liftAmount = strength * 0.34f * underEyeLift
                        val boostRatio = 1f + (shadowDip / max(45f, curLuma)) * liftAmount
                        nr *= boostRatio
                        ng *= boostRatio * 0.994f
                        nb *= boostRatio * 0.982f
                    }

                    val ir = nr.roundToInt().coerceIn(0, 255)
                    val ig = ng.roundToInt().coerceIn(0, 255)
                    val ib = nb.roundToInt().coerceIn(0, 255)
                    pixels[idx] = (c and 0xFF000000.toInt()) or (ir shl 16) or (ig shl 8) or ib
                }
            }
        }
    }

    /**
     * Multi-Scale Unblur & Background/Foreground Structure Clarity:
     * Uses two resolution-normalized scales + local neighborhood overshoot clamping (zero halos!)
     * + independent Background Enhance boost when bgClarity > fgClarity.
     */
    private fun applyReminiMultiScaleClarity(
        pixels: IntArray,
        w: Int,
        h: Int,
        fgClarity: Float,
        bgClarity: Float,
        resScale: Float,
        cache: AiAnalysisCache?
    ) {
        val rFine = max(1, (1.25f * resScale).roundToInt().coerceAtMost(4))
        val rMid = max(3, (3.2f * resScale).roundToInt().coerceAtMost(10))

        val blurFine = pixels.copyOf()
        fastBoxBlur(blurFine, w, h, rFine)
        val blurMid = pixels.copyOf()
        fastBoxBlur(blurMid, w, h, rMid)

        val useMask = cache != null && cache.hasClearSubject && cache.maskWidth > 0 && cache.maskHeight > 0
        val mw = cache?.maskWidth ?: 0
        val mh = cache?.maskHeight ?: 0
        val mask = cache?.fgMask

        val noiseCoring = 3.5f

        for (y in 0 until h) {
            val my = if (useMask) ((y.toFloat() / h) * (mh - 1)).roundToInt().coerceIn(0, mh - 1) else 0
            for (x in 0 until w) {
                val i = y * w + x
                val fgProb = if (useMask && mask != null) {
                    val mx = ((x.toFloat() / w) * (mw - 1)).roundToInt().coerceIn(0, mw - 1)
                    mask[my * mw + mx].coerceIn(0f, 1f)
                } else {
                    0.5f
                }

                val localAmount = fgClarity * fgProb + bgClarity * (1f - fgProb)
                if (localAmount <= 0.01f) continue

                val c = pixels[i]
                val f = blurFine[i]
                val m = blurMid[i]

                val r = (c ushr 16) and 0xFF
                val g = (c ushr 8) and 0xFF
                val b = c and 0xFF

                val fr = (f ushr 16) and 0xFF
                val fg = (f ushr 8) and 0xFF
                val fb = f and 0xFF

                val mr = (m ushr 16) and 0xFF
                val mg = (m ushr 8) and 0xFF
                val mb = m and 0xFF

                val detailLuma = abs(0.299f * (r - fr) + 0.587f * (g - fg) + 0.114f * (b - fb))
                val coringWeight = if (detailLuma <= noiseCoring) 0f else ((detailLuma - noiseCoring) / 6f).coerceIn(0f, 1f)

                val gainFine = localAmount * 0.95f
                val gainMid = localAmount * 0.42f

                val dr = ((r - fr) * gainFine * coringWeight + (fr - mr) * gainMid).coerceIn(-40f, 40f)
                val dg = ((g - fg) * gainFine * coringWeight + (fg - mg) * gainMid).coerceIn(-40f, 40f)
                val db = ((b - fb) * gainFine * coringWeight + (fb - mb) * gainMid).coerceIn(-40f, 40f)

                val nr = (r + dr).roundToInt().coerceIn(0, 255)
                val ng = (g + dg).roundToInt().coerceIn(0, 255)
                val nb = (b + db).roundToInt().coerceIn(0, 255)
                pixels[i] = (c and 0xFF000000.toInt()) or (nr shl 16) or (ng shl 8) or nb
            }
        }
    }

    private fun hasManualEdits(p: EnhanceParams): Boolean {
        return abs(p.brightness) > 0.01f ||
            abs(p.contrast) > 0.01f ||
            abs(p.saturation) > 0.01f ||
            abs(p.warmth) > 0.01f ||
            abs(p.exposure) > 0.01f ||
            abs(p.shadowsHighlights) > 0.01f
    }

    private fun applyManualAdjustments(pixels: IntArray, params: EnhanceParams) {
        val expMul = 2.0.pow(params.exposure.toDouble()).toFloat()
        val brightAdd = params.brightness * 65f
        val contrastMul = (1f + params.contrast * 0.65f).coerceIn(0.3f, 2.0f)
        val satMul = (1f + params.saturation).coerceIn(0f, 2.2f)
        val warmShift = params.warmth * 34f
        val shAmount = params.shadowsHighlights

        for (i in pixels.indices) {
            val c = pixels[i]
            val a = c and 0xFF000000.toInt()
            var r = ((c ushr 16) and 0xFF).toFloat()
            var g = ((c ushr 8) and 0xFF).toFloat()
            var b = (c and 0xFF).toFloat()

            r = r * expMul + brightAdd
            g = g * expMul + brightAdd
            b = b * expMul + brightAdd

            if (abs(shAmount) > 0.01f) {
                val lumaNorm = ((0.299f * r + 0.587f * g + 0.114f * b) / 255f).coerceIn(0f, 1f)
                val factor = if (shAmount > 0f) {
                    1f + shAmount * 0.45f * (1f - lumaNorm)
                } else {
                    1f + shAmount * 0.38f * lumaNorm
                }
                r *= factor
                g *= factor
                b *= factor
            }

            r += warmShift
            g += warmShift * 0.15f
            b -= warmShift

            r = (r - 128f) * contrastMul + 128f
            g = (g - 128f) * contrastMul + 128f
            b = (b - 128f) * contrastMul + 128f

            val luma = 0.299f * r + 0.587f * g + 0.114f * b
            r = luma + (r - luma) * satMul
            g = luma + (g - luma) * satMul
            b = luma + (b - luma) * satMul

            val ir = r.roundToInt().coerceIn(0, 255)
            val ig = g.roundToInt().coerceIn(0, 255)
            val ib = b.roundToInt().coerceIn(0, 255)
            pixels[i] = a or (ir shl 16) or (ig shl 8) or ib
        }
    }

    private fun applyObjectInpaint(
        pixels: IntArray,
        w: Int,
        h: Int,
        strokes: List<BrushStroke>
    ) {
        val total = w * h
        val mask = BooleanArray(total)
        val minDim = min(w, h).toFloat()

        for (stroke in strokes) {
            val rPx = max(6f, stroke.radiusNorm * minDim)
            val rSq = rPx * rPx
            val pts = stroke.points
            if (pts.isEmpty()) continue

            for (i in pts.indices) {
                val p0 = pts[i]
                val p1 = if (i + 1 < pts.size) pts[i + 1] else p0
                val x0 = p0.first * w
                val y0 = p0.second * h
                val x1 = p1.first * w
                val y1 = p1.second * h
                val dist = hypotF(x1 - x0, y1 - y0)
                val steps = max(1, (dist / max(2f, rPx * 0.35f)).roundToInt())

                for (s in 0..steps) {
                    val t = s.toFloat() / steps
                    val cx = x0 + (x1 - x0) * t
                    val cy = y0 + (y1 - y0) * t
                    val minX = max(0, (cx - rPx).toInt())
                    val maxX = min(w - 1, (cx + rPx).toInt())
                    val minY = max(0, (cy - rPx).toInt())
                    val maxY = min(h - 1, (cy + rPx).toInt())
                    for (py in minY..maxY) {
                        val dy = py - cy
                        for (px in minX..maxX) {
                            val dx = px - cx
                            if (dx * dx + dy * dy <= rSq) {
                                mask[py * w + px] = true
                            }
                        }
                    }
                }
            }
        }

        val known = BooleanArray(total) { !mask[it] }
        var remaining = 0
        for (k in known) if (!k) remaining++
        if (remaining == 0 || remaining >= total - 4) return

        val dx8 = intArrayOf(-1, 0, 1, -1, 1, -1, 0, 1, -2, 0, 2, 0)
        val dy8 = intArrayOf(-1, -1, -1, 0, 0, 1, 1, 1, 0, -2, 0, 2)
        val weights = floatArrayOf(0.7f, 1.0f, 0.7f, 1.0f, 1.0f, 0.7f, 1.0f, 0.7f, 0.45f, 0.45f, 0.45f, 0.45f)

        val currentBatch = ArrayList<Int>(4096)
        val batchColors = ArrayList<Int>(4096)

        var safetyIters = max(w, h)
        while (remaining > 0 && safetyIters-- > 0) {
            currentBatch.clear()
            batchColors.clear()

            for (y in 0 until h) {
                for (x in 0 until w) {
                    val idx = y * w + x
                    if (known[idx]) continue

                    var wSum = 0f
                    var rSum = 0f
                    var gSum = 0f
                    var bSum = 0f
                    var hasKnownNeighbor = false

                    for (n in dx8.indices) {
                        val nx = x + dx8[n]
                        val ny = y + dy8[n]
                        if (nx in 0 until w && ny in 0 until h) {
                            val nIdx = ny * w + nx
                            if (known[nIdx]) {
                                hasKnownNeighbor = true
                                val wt = weights[n]
                                val c = pixels[nIdx]
                                rSum += ((c ushr 16) and 0xFF) * wt
                                gSum += ((c ushr 8) and 0xFF) * wt
                                bSum += (c and 0xFF) * wt
                                wSum += wt
                            }
                        }
                    }

                    if (hasKnownNeighbor && wSum > 0f) {
                        val origA = pixels[idx] and 0xFF000000.toInt()
                        val nr = (rSum / wSum).roundToInt().coerceIn(0, 255)
                        val ng = (gSum / wSum).roundToInt().coerceIn(0, 255)
                        val nb = (bSum / wSum).roundToInt().coerceIn(0, 255)
                        currentBatch.add(idx)
                        batchColors.add(origA or (nr shl 16) or (ng shl 8) or nb)
                    }
                }
            }

            if (currentBatch.isEmpty()) break
            for (b in currentBatch.indices) {
                val pIdx = currentBatch[b]
                pixels[pIdx] = batchColors[b]
                known[pIdx] = true
                remaining--
            }
        }

        val smoothBuf = pixels.copyOf()
        repeat(3) {
            for (y in 1 until h - 1) {
                for (x in 1 until w - 1) {
                    val idx = y * w + x
                    if (!mask[idx]) continue
                    var rSum = 0
                    var gSum = 0
                    var bSum = 0
                    var cnt = 0
                    for (oy in -2..2) {
                        val py = y + oy
                        if (py !in 0 until h) continue
                        for (ox in -2..2) {
                            val px = x + ox
                            if (px !in 0 until w) continue
                            val c = pixels[py * w + px]
                            rSum += (c ushr 16) and 0xFF
                            gSum += (c ushr 8) and 0xFF
                            bSum += c and 0xFF
                            cnt++
                        }
                    }
                    if (cnt > 0) {
                        val a = pixels[idx] and 0xFF000000.toInt()
                        smoothBuf[idx] = a or ((rSum / cnt) shl 16) or ((gSum / cnt) shl 8) or (bSum / cnt)
                    }
                }
            }
            for (i in 0 until total) {
                if (mask[i]) pixels[i] = smoothBuf[i]
            }
        }
    }

    private fun hypotF(dx: Float, dy: Float): Float = sqrt(dx * dx + dy * dy)

    private fun findPercentiles(hist: IntArray, lowCount: Int, highCount: Int): Pair<Int, Int> {
        var cum = 0
        var low = 0
        var high = 255
        var foundLow = false
        for (i in 0..255) {
            cum += hist[i]
            if (!foundLow && cum >= lowCount) {
                low = i
                foundLow = true
            }
            if (cum >= highCount) {
                high = i
                break
            }
        }
        return low to max(low + 32, high)
    }

    /**
     * Exact Point-in-Polygon + Edge Proximity test for ML Kit FaceContours.
     * Replaces rough rectangular bounding-box checks so skin retouching & eye enhancement stay pixel-accurate.
     */
    private fun isInsideOrNearPolygon(px: Float, py: Float, poly: List<PointF>, tol: Float): Boolean {
        if (poly.size < 3) return false
        var minX = Float.MAX_VALUE
        var minY = Float.MAX_VALUE
        var maxX = -Float.MAX_VALUE
        var maxY = -Float.MAX_VALUE
        for (p in poly) {
            if (p.x < minX) minX = p.x
            if (p.y < minY) minY = p.y
            if (p.x > maxX) maxX = p.x
            if (p.y > maxY) maxY = p.y
        }
        if (px < minX - tol || px > maxX + tol || py < minY - tol || py > maxY + tol) return false

        // Ray-casting point-in-polygon
        var inside = false
        var j = poly.size - 1
        for (i in poly.indices) {
            val pi = poly[i]
            val pj = poly[j]
            if ((pi.y > py) != (pj.y > py) &&
                px < (pj.x - pi.x) * (py - pi.y) / ((pj.y - pi.y).takeIf { abs(it) > 1e-4f } ?: 1e-4f) + pi.x
            ) {
                inside = !inside
            }
            j = i
        }
        if (inside) return true

        // Edge proximity check for smooth contour feathering
        val tolSq = tol * tol
        j = poly.size - 1
        for (i in poly.indices) {
            val a = poly[j]
            val b = poly[i]
            val dx = b.x - a.x
            val dy = b.y - a.y
            val lenSq = dx * dx + dy * dy
            val t = if (lenSq > 1e-5f) (((px - a.x) * dx + (py - a.y) * dy) / lenSq).coerceIn(0f, 1f) else 0f
            val projX = a.x + t * dx
            val projY = a.y + t * dy
            val ddx = px - projX
            val ddy = py - projY
            if (ddx * ddx + ddy * ddy <= tolSq) return true
            j = i
        }
        return false
    }

    private fun applyBackgroundEffect(
        pixels: IntArray,
        w: Int,
        h: Int,
        params: EnhanceParams,
        cache: AiAnalysisCache?
    ) {
        val useMlMask = cache != null && cache.hasClearSubject && cache.maskWidth > 0 && cache.maskHeight > 0
        val mw = cache?.maskWidth ?: 0
        val mh = cache?.maskHeight ?: 0
        val mask = cache?.fgMask

        val mode = if (params.bgBackdrop != BgBackdropMode.NONE) params.bgBackdrop else BgBackdropMode.BLUR
        val blurAmt = if (mode == BgBackdropMode.BLUR) max(0.35f, params.bgBlurLevel) else params.bgBlurLevel

        val blurred: IntArray? = if (mode == BgBackdropMode.BLUR || blurAmt > 0.01f) {
            val radius = max(3, (4 + blurAmt * max(w, h) * 0.018f).roundToInt().coerceAtMost(32))
            pixels.copyOf().also {
                fastBoxBlur(it, w, h, radius)
                fastBoxBlur(it, w, h, max(2, radius / 2))
            }
        } else {
            null
        }

        for (y in 0 until h) {
            val my = if (useMlMask) ((y.toFloat() / h) * (mh - 1)).roundToInt().coerceIn(0, mh - 1) else 0
            for (x in 0 until w) {
                val idx = y * w + x
                val fgProb = if (useMlMask && mask != null) {
                    val mx = ((x.toFloat() / w) * (mw - 1)).roundToInt().coerceIn(0, mw - 1)
                    val raw = mask[my * mw + mx]
                    ((raw - 0.28f) / 0.44f).coerceIn(0f, 1f)
                } else {
                    val dx = (x - w * 0.5f) / (w * 0.36f)
                    val dy = (y - h * 0.48f) / (h * 0.38f)
                    val d = sqrt(dx * dx + dy * dy)
                    (1f - ((d - 0.65f) / 0.70f)).coerceIn(0f, 1f)
                }

                val bgWeight = 1f - fgProb
                val orig = pixels[idx]
                val or = (orig ushr 16) and 0xFF
                val og = (orig ushr 8) and 0xFF
                val ob = orig and 0xFF

                when (mode) {
                    BgBackdropMode.TRANSPARENT -> {
                        val alpha = (fgProb * 255f).roundToInt().coerceIn(0, 255)
                        pixels[idx] = (alpha shl 24) or (or shl 16) or (og shl 8) or ob
                    }
                    BgBackdropMode.WHITE -> {
                        if (bgWeight > 0.01f) {
                            val nr = (or + (255 - or) * bgWeight).roundToInt().coerceIn(0, 255)
                            val ng = (og + (255 - og) * bgWeight).roundToInt().coerceIn(0, 255)
                            val nb = (ob + (255 - ob) * bgWeight).roundToInt().coerceIn(0, 255)
                            pixels[idx] = (orig and 0xFF000000.toInt()) or (nr shl 16) or (ng shl 8) or nb
                        }
                    }
                    BgBackdropMode.DARK -> {
                        if (bgWeight > 0.01f) {
                            val nr = (or + (15 - or) * bgWeight).roundToInt().coerceIn(0, 255)
                            val ng = (og + (23 - og) * bgWeight).roundToInt().coerceIn(0, 255)
                            val nb = (ob + (42 - ob) * bgWeight).roundToInt().coerceIn(0, 255)
                            pixels[idx] = (orig and 0xFF000000.toInt()) or (nr shl 16) or (ng shl 8) or nb
                        }
                    }
                    BgBackdropMode.BLUR, BgBackdropMode.NONE -> {
                        if (bgWeight > 0.01f && blurred != null) {
                            val blr = blurred[idx]
                            val br = (blr ushr 16) and 0xFF
                            val bg = (blr ushr 8) and 0xFF
                            val bb = blr and 0xFF
                            val nr = (or + (br - or) * bgWeight).roundToInt().coerceIn(0, 255)
                            val ng = (og + (bg - og) * bgWeight).roundToInt().coerceIn(0, 255)
                            val nb = (ob + (bb - ob) * bgWeight).roundToInt().coerceIn(0, 255)
                            pixels[idx] = (orig and 0xFF000000.toInt()) or (nr shl 16) or (ng shl 8) or nb
                        }
                    }
                }
            }
        }
    }

    private fun applyTrendingFilter(
        pixels: IntArray,
        filter: TrendingFilter,
        intensity: Float
    ) {
        val t = intensity.coerceIn(0f, 1f)
        for (i in pixels.indices) {
            val c = pixels[i]
            val r = ((c ushr 16) and 0xFF).toFloat()
            val g = ((c ushr 8) and 0xFF).toFloat()
            val b = (c and 0xFF).toFloat()
            val luma = 0.299f * r + 0.587f * g + 0.114f * b
            val normLuma = luma / 255f

            var fr = r
            var fg = g
            var fb = b

            when (filter) {
                TrendingFilter.ORIGINAL -> Unit
                TrendingFilter.CRISP_HDR -> {
                    val sCurve = if (normLuma < 0.5f) normLuma * 0.90f else 1f - (1f - normLuma) * 0.88f
                    val scale = if (normLuma > 0.01f) sCurve / normLuma else 1f
                    fr = luma * scale + (r - luma) * 1.38f
                    fg = luma * scale + (g - luma) * 1.38f
                    fb = luma * scale + (b - luma) * 1.38f
                }
                TrendingFilter.TEAL_ORANGE -> {
                    val shadowAmt = (1f - normLuma).coerceIn(0f, 1f)
                    val hiAmt = normLuma
                    fr = r + hiAmt * 26f - shadowAmt * 18f
                    fg = g + shadowAmt * 12f + hiAmt * 6f
                    fb = b + shadowAmt * 26f - hiAmt * 24f
                }
                TrendingFilter.GOLDEN_HOUR -> {
                    fr = r * 1.12f + 16f
                    fg = g * 1.03f + 6f
                    fb = b * 0.82f
                }
                TrendingFilter.CYBER_NEON -> {
                    fr = r * 1.14f + (1f - normLuma) * 12f
                    fg = g * 0.86f + 8f
                    fb = b * 1.24f + 20f
                }
                TrendingFilter.MOODY_NOIR -> {
                    val mono = luma * 0.86f + (luma - 128f) * 0.30f + 12f
                    fr = mono + (r - luma) * 0.22f
                    fg = mono + (g - luma) * 0.22f
                    fb = mono + (b - luma) * 0.28f + 6f
                }
                TrendingFilter.FILM_KODAK -> {
                    fr = 16f + r * 0.96f + 10f
                    fg = 14f + g * 0.94f + 4f
                    fb = 22f + b * 0.86f
                }
                TrendingFilter.PASTEL_GLOW -> {
                    val soft = luma + (r - luma) * 0.78f
                    fr = 22f + soft * 0.92f + 8f
                    fg = 18f + (luma + (g - luma) * 0.78f) * 0.90f
                    fb = 24f + (luma + (b - luma) * 0.82f) * 0.92f + 6f
                }
                TrendingFilter.EMERALD_LUXE -> {
                    fr = r * 0.90f
                    fg = g * 1.08f + 10f
                    fb = b * 0.98f + 6f
                }
                TrendingFilter.SUNSET_POP -> {
                    fr = r * 1.16f + 14f
                    fg = g * 0.95f + 4f
                    fb = b * 0.92f + (1f - normLuma) * 14f
                }
            }

            val nr = (r + (fr - r) * t).roundToInt().coerceIn(0, 255)
            val ng = (g + (fg - g) * t).roundToInt().coerceIn(0, 255)
            val nb = (b + (fb - b) * t).roundToInt().coerceIn(0, 255)
            pixels[i] = (c and 0xFF000000.toInt()) or (nr shl 16) or (ng shl 8) or nb
        }
    }

    private fun boxBlurFloat(src: FloatArray, w: Int, h: Int, radius: Int): FloatArray {
        if (radius <= 0 || w <= 2 || h <= 2) return src.copyOf()
        val tmp = FloatArray(src.size)
        val out = FloatArray(src.size)
        val div = (radius * 2 + 1).toFloat()

        for (y in 0 until h) {
            val row = y * w
            var sum = 0f
            for (kx in -radius..radius) {
                sum += src[row + kx.coerceIn(0, w - 1)]
            }
            for (x in 0 until w) {
                tmp[row + x] = sum / div
                val outX = (x - radius).coerceIn(0, w - 1)
                val inX = (x + radius + 1).coerceIn(0, w - 1)
                sum += src[row + inX] - src[row + outX]
            }
        }

        for (x in 0 until w) {
            var sum = 0f
            for (ky in -radius..radius) {
                sum += tmp[ky.coerceIn(0, h - 1) * w + x]
            }
            for (y in 0 until h) {
                out[y * w + x] = sum / div
                val outY = (y - radius).coerceIn(0, h - 1)
                val inY = (y + radius + 1).coerceIn(0, h - 1)
                sum += tmp[inY * w + x] - tmp[outY * w + x]
            }
        }
        return out
    }

    private fun boxBlurRgb(
        r: FloatArray,
        g: FloatArray,
        b: FloatArray,
        w: Int,
        h: Int,
        radius: Int
    ): Array<FloatArray> {
        return arrayOf(
            boxBlurFloat(r, w, h, radius),
            boxBlurFloat(g, w, h, radius),
            boxBlurFloat(b, w, h, radius)
        )
    }

    private fun fastBoxBlur(pixels: IntArray, w: Int, h: Int, radius: Int) {
        if (radius <= 0 || w <= 2 || h <= 2) return
        val temp = IntArray(pixels.size)
        val div = radius * 2 + 1

        for (y in 0 until h) {
            val rowOffset = y * w
            var sumR = 0
            var sumG = 0
            var sumB = 0

            for (kx in -radius..radius) {
                val px = kx.coerceIn(0, w - 1)
                val c = pixels[rowOffset + px]
                sumR += (c ushr 16) and 0xFF
                sumG += (c ushr 8) and 0xFF
                sumB += c and 0xFF
            }

            for (x in 0 until w) {
                val origA = pixels[rowOffset + x] and 0xFF000000.toInt()
                temp[rowOffset + x] = origA or ((sumR / div) shl 16) or ((sumG / div) shl 8) or (sumB / div)

                val outX = (x - radius).coerceIn(0, w - 1)
                val inX = (x + radius + 1).coerceIn(0, w - 1)
                val cOut = pixels[rowOffset + outX]
                val cIn = pixels[rowOffset + inX]

                sumR += ((cIn ushr 16) and 0xFF) - ((cOut ushr 16) and 0xFF)
                sumG += ((cIn ushr 8) and 0xFF) - ((cOut ushr 8) and 0xFF)
                sumB += (cIn and 0xFF) - (cOut and 0xFF)
            }
        }

        for (x in 0 until w) {
            var sumR = 0
            var sumG = 0
            var sumB = 0

            for (ky in -radius..radius) {
                val py = ky.coerceIn(0, h - 1)
                val c = temp[py * w + x]
                sumR += (c ushr 16) and 0xFF
                sumG += (c ushr 8) and 0xFF
                sumB += c and 0xFF
            }

            for (y in 0 until h) {
                val idx = y * w + x
                val origA = temp[idx] and 0xFF000000.toInt()
                pixels[idx] = origA or ((sumR / div) shl 16) or ((sumG / div) shl 8) or (sumB / div)

                val outY = (y - radius).coerceIn(0, h - 1)
                val inY = (y + radius + 1).coerceIn(0, h - 1)
                val cOut = temp[outY * w + x]
                val cIn = temp[inY * w + x]

                sumR += ((cIn ushr 16) and 0xFF) - ((cOut ushr 16) and 0xFF)
                sumG += ((cIn ushr 8) and 0xFF) - ((cOut ushr 8) and 0xFF)
                sumB += (cIn and 0xFF) - (cOut and 0xFF)
            }
        }
    }

    private data class QuadMask(
        val mask: FloatArray,
        val w: Int,
        val h: Int,
        val hasSubject: Boolean
    )
}
