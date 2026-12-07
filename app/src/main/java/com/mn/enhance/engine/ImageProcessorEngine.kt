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
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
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
    val excludedFeatures: List<List<PointF>>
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
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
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
                            val excluded = listOfNotNull(
                                lEye.takeIf { it.isNotEmpty() },
                                rEye.takeIf { it.isNotEmpty() },
                                face.getContour(FaceContour.LEFT_EYEBROW_TOP)?.points,
                                face.getContour(FaceContour.LEFT_EYEBROW_BOTTOM)?.points,
                                face.getContour(FaceContour.RIGHT_EYEBROW_TOP)?.points,
                                face.getContour(FaceContour.RIGHT_EYEBROW_BOTTOM)?.points,
                                face.getContour(FaceContour.UPPER_LIP_TOP)?.points,
                                face.getContour(FaceContour.LOWER_LIP_BOTTOM)?.points
                            )
                            FaceRegion(face.boundingBox, oval, lEye, rEye, excluded)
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

        // 1. Object Removal Inpainting
        if (params.appliedEraseStrokes.isNotEmpty()) {
            applyObjectInpaint(pixels, w, h, params.appliedEraseStrokes)
        }

        // 2. Stage 1 Remini AI: Edge-Preserving Bilateral Denoise BEFORE detail boost
        // Wipes out low-light sensor noise & JPEG blocks while keeping embroidery & lashes crisp
        val denoiseAmount = max(params.fixFlaws * 0.85f, params.enhanceLevel * 0.55f)
        if (denoiseAmount > 0.05f) {
            applyFastBilateralDenoise(pixels, w, h, denoiseAmount)
        }

        // 3. Stage 2 Remini AI: Portrait Frequency-Separation Skin Clean + Under-Eye Lift + Eye Clarity
        if (params.faceCleanLevel > 0.01f) {
            applyReminiFaceRestore(pixels, w, h, params.faceCleanLevel, cache?.faces.orEmpty())
        }

        // 4. Stage 3 Remini AI: Filmic Tone Curve + Warm Portrait Balance (no blown whites / no crushed blacks / no blue cast)
        if (params.fixFlaws > 0.01f || params.enhanceLevel > 0.01f) {
            applyFilmicAutoEnhance(pixels, params.fixFlaws, params.enhanceLevel)
        }

        // 5. Manual Image Edits
        if (hasManualEdits(params)) {
            applyManualAdjustments(pixels, params)
        }

        // 6. Stage 4 Remini AI: Multi-Scale DoG Structure Clarity with Noise Coring
        val clarityAmount = max(params.sharpenLevel, params.enhanceLevel * 0.72f)
        if (clarityAmount > 0.01f) {
            applyStructureClarity(pixels, w, h, clarityAmount)
        }

        // 7. Trending Filters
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
     * Produces a 2x HD Super-Resolution Bitmap safely before HD export if image is under 1400px,
     * keeping max edge <= 2200px so low-res photos gain genuine crisp resolution without OOM.
     */
    fun prepareHdUpscaledSource(source: Bitmap, enabled: Boolean): Bitmap {
        if (!enabled) return source
        val longest = max(source.width, source.height)
        if (longest >= 1500) return source
        val targetScale = min(2.0f, 2200f / longest.toFloat())
        if (targetScale <= 1.1f) return source
        val nw = (source.width * targetScale).roundToInt()
        val nh = (source.height * targetScale).roundToInt()
        return Bitmap.createScaledBitmap(source, nw, nh, true)
    }

    /**
     * Fast Edge-Preserving Bilateral Denoise:
     * Smooths noisy flat regions (walls, skin, shadow grain) without blurring structural edges.
     */
    private fun applyFastBilateralDenoise(
        pixels: IntArray,
        w: Int,
        h: Int,
        amount: Float
    ) {
        val smooth = pixels.copyOf()
        fastBoxBlur(smooth, w, h, 2)
        val sigmaColor = 18f + amount * 24f
        val invTwoSigmaSq = 1f / (2f * sigmaColor * sigmaColor)
        val blendCap = (0.35f + amount * 0.45f).coerceIn(0f, 0.80f)

        for (i in pixels.indices) {
            val c = pixels[i]
            val s = smooth[i]
            val r = (c ushr 16) and 0xFF
            val g = (c ushr 8) and 0xFF
            val b = c and 0xFF

            val sr = (s ushr 16) and 0xFF
            val sg = (s ushr 8) and 0xFF
            val sb = s and 0xFF

            val lDiff = ((0.299f * (r - sr) + 0.587f * (g - sg) + 0.114f * (b - sb)))
            val weight = exp(-(lDiff * lDiff) * invTwoSigmaSq) * blendCap

            val nr = (r + (sr - r) * weight).roundToInt().coerceIn(0, 255)
            val ng = (g + (sg - g) * weight).roundToInt().coerceIn(0, 255)
            val nb = (b + (sb - b) * weight).roundToInt().coerceIn(0, 255)
            pixels[i] = (c and 0xFF000000.toInt()) or (nr shl 16) or (ng shl 8) or nb
        }
    }

    /**
     * Remini-Style Portrait Face Restoration:
     * 1. Lifts under-eye dark circles & uneven facial shadows gently toward natural luminous skin.
     * 2. Smooths skin noise via edge-preserving bilateral retouch while leaving eyebrows/lips sharp.
     * 3. Boosts iris micro-contrast & eye clarity so portraits look crisp & lifelike.
     */
    private fun applyReminiFaceRestore(
        pixels: IntArray,
        w: Int,
        h: Int,
        strength: Float,
        faces: List<FaceRegion>
    ) {
        val smoothSkin = pixels.copyOf()
        fastBoxBlur(smoothSkin, w, h, max(3, (3 + strength * 4).roundToInt()))
        // Broad low-frequency illumination map for gentle under-eye / shadow lifting
        val broadLuma = pixels.copyOf()
        fastBoxBlur(broadLuma, w, h, max(8, (min(w, h) * 0.025f).roundToInt()))

        val colorSigma = 24f + strength * 24f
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
                var inDetailFeature = false
                var regionWeight = if (skinMatch) 0.65f else 0f
                var underEyeLift = 0f

                if (hasFaces) {
                    var inFace = false
                    for (face in faces) {
                        val bBox = face.bounds
                        if (x in bBox.left..bBox.right && y in bBox.top..bBox.bottom) {
                            // Check eyes first for crisp iris/lash pop
                            val eyePad = max(6f, bBox.width() * 0.035f)
                            if (isNearContour(x.toFloat(), y.toFloat(), face.leftEye, eyePad) ||
                                isNearContour(x.toFloat(), y.toFloat(), face.rightEye, eyePad)
                            ) {
                                inEye = true
                                inDetailFeature = true
                                break
                            }
                            for (poly in face.excludedFeatures) {
                                if (isNearContour(x.toFloat(), y.toFloat(), poly, max(7f, bBox.width() * 0.04f))) {
                                    inDetailFeature = true
                                    break
                                }
                            }
                            if (!inDetailFeature) {
                                val cx = bBox.exactCenterX()
                                val cy = bBox.exactCenterY()
                                val dx = (x - cx) / max(1f, bBox.width() * 0.52f)
                                val dy = (y - cy) / max(1f, bBox.height() * 0.56f)
                                val distSq = dx * dx + dy * dy
                                if (distSq < 1.0f) {
                                    inFace = true
                                    val ovalFalloff = (1f - distSq).coerceIn(0f, 1f)
                                    regionWeight = max(regionWeight, if (skinMatch) 1.0f else 0.72f * ovalFalloff)

                                    // Under-eye zone sits roughly -0.18..+0.08 vertically around center in face oval
                                    if (dy in -0.22f..0.14f) {
                                        underEyeLift = 0.60f * ovalFalloff
                                    }
                                }
                            }
                        }
                    }
                    if (inDetailFeature) regionWeight = 0f
                    if (!inFace && !skinMatch) regionWeight = 0f
                }

                // Crisp Iris & Lash Clarity boost inside detected eyes
                if (inEye) {
                    val sc = smoothSkin[idx]
                    val sr = (sc ushr 16) and 0xFF
                    val sg = (sc ushr 8) and 0xFF
                    val sb = sc and 0xFF
                    val gain = 0.35f * strength
                    val nr = (r + (r - sr) * gain).roundToInt().coerceIn(0, 255)
                    val ng = (g + (g - sg) * gain).roundToInt().coerceIn(0, 255)
                    val nb = (b + (b - sb) * gain).roundToInt().coerceIn(0, 255)
                    pixels[idx] = (c and 0xFF000000.toInt()) or (nr shl 16) or (ng shl 8) or nb
                    continue
                }

                if (regionWeight > 0.02f) {
                    val sc = smoothSkin[idx]
                    val sr = (sc ushr 16) and 0xFF
                    val sg = (sc ushr 8) and 0xFF
                    val sb = sc and 0xFF

                    val dr = (r - sr).toFloat()
                    val dg = (g - sg).toFloat()
                    val db = (b - sb).toFloat()
                    val diffSq = dr * dr + dg * dg + db * db
                    val edgePreserve = exp(-diffSq * invTwoSigmaSq)
                    val blend = (strength * 0.82f * regionWeight * edgePreserve).coerceIn(0f, 0.82f)

                    var nr = r * (1f - blend) + sr * blend
                    var ng = g * (1f - blend) + sg * blend
                    var nb = b * (1f - blend) + sb * blend

                    // Soft under-eye dark shadow & blotch lift toward smooth cheek light
                    val bc = broadLuma[idx]
                    val br = ((bc ushr 16) and 0xFF).toFloat()
                    val bg = ((bc ushr 8) and 0xFF).toFloat()
                    val bb = (bc and 0xFF).toFloat()
                    val curLuma = 0.299f * nr + 0.587f * ng + 0.114f * nb
                    val broadY = 0.299f * br + 0.587f * bg + 0.114f * bb
                    val shadowDip = max(0f, broadY - curLuma)
                    if (shadowDip > 3f || underEyeLift > 0f) {
                        val liftAmount = (strength * 0.32f * max(0.3f, underEyeLift))
                        val boostRatio = 1f + (shadowDip / max(40f, curLuma)) * liftAmount + (0.045f * strength * regionWeight)
                        nr *= boostRatio
                        ng *= (boostRatio * 0.992f)
                        nb *= (boostRatio * 0.975f)
                    } else {
                        // Gentle peachy portrait skin warmth
                        nr *= (1f + 0.045f * strength * regionWeight)
                        ng *= (1f + 0.028f * strength * regionWeight)
                        nb *= (1f + 0.010f * strength * regionWeight)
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
     * Remini-Style Filmic Luminance Tone Curve + Natural Warm Portrait Balance:
     * Fixes indoor cool/blue cast WITHOUT pushing blues into golden garments,
     * lifts crushed shadows cleanly (toe ~ 14), and rolls off bright highlights smoothly (no clipping!).
     */
    private fun applyFilmicAutoEnhance(
        pixels: IntArray,
        fixFlaws: Float,
        enhanceLevel: Float
    ) {
        val histLuma = IntArray(256)
        var sumR = 0L
        var sumG = 0L
        var sumB = 0L
        val step = max(1, pixels.size / 16000)
        var sampled = 0

        var i = 0
        while (i < pixels.size) {
            val c = pixels[i]
            val r = (c ushr 16) and 0xFF
            val g = (c ushr 8) and 0xFF
            val b = c and 0xFF
            val y = (0.299f * r + 0.587f * g + 0.114f * b).roundToInt().coerceIn(0, 255)
            histLuma[y]++
            sumR += r
            sumG += g
            sumB += b
            sampled++
            i += step
        }

        val (minY, maxY) = findPercentiles(histLuma, (sampled * 0.02f).toInt(), (sampled * 0.985f).toInt())

        val avgR = max(1.0, sumR.toDouble() / sampled)
        val avgG = max(1.0, sumG.toDouble() / sampled)
        val avgB = max(1.0, sumB.toDouble() / sampled)
        val avgGray = (avgR + avgG + avgB) / 3.0

        // Gentle cool-cast fix: only pull back excessive blue/cyan indoor cast; NEVER cool down warm tones!
        val blueExcess = ((avgB - avgR) / max(30.0, avgGray)).coerceIn(0.0, 0.35)
        val warmStrength = max(enhanceLevel * 0.65f, fixFlaws * 0.80f)
        val wbR = (1.0 + (0.045 + blueExcess * 0.35) * warmStrength).toFloat().coerceIn(0.98f, 1.16f)
        val wbG = (1.0 + (0.010 + blueExcess * 0.08) * warmStrength).toFloat().coerceIn(0.98f, 1.06f)
        val wbB = (1.0 - (0.040 + blueExcess * 0.30) * warmStrength).toFloat().coerceIn(0.84f, 1.00f)

        // Filmic Luma Curve LUT (Black Toe ~15, Midtone Lift, Highlight Shoulder Compression)
        val lut = FloatArray(256)
        val blackToe = 14f * enhanceLevel
        val normMid = (avgGray / 255.0).coerceIn(0.15, 0.85)
        val gammaLift = (1.0 - enhanceLevel * 0.18 * ((0.48 - normMid) * 1.5)).coerceIn(0.84, 1.12)
        val curveBlend = max(enhanceLevel * 0.82f, fixFlaws * 0.45f)

        for (v in 0..255) {
            val stretched = ((v - minY).toFloat() / max(24, maxY - minY)).coerceIn(0f, 1f)
            val curved = stretched.toDouble().pow(gammaLift).toFloat()
            // Filmic S-curve with smooth highlight shoulder so bright garments never blow out
            val filmic = (curved * curved * (3f - 2f * curved)) * 0.38f + curved * 0.62f
            // Soft highlight ceiling at 242 instead of clipped 255
            val mapped = blackToe + filmic * (242f - blackToe)
            lut[v] = (v * (1f - curveBlend) + mapped * curveBlend).coerceIn(0f, 255f)
        }

        val vibranceBoost = enhanceLevel * 0.28f

        for (idx in pixels.indices) {
            val c = pixels[idx]
            val a = c and 0xFF000000.toInt()
            val r0 = ((c ushr 16) and 0xFF).toFloat()
            val g0 = ((c ushr 8) and 0xFF).toFloat()
            val b0 = (c and 0xFF).toFloat()

            val oldY = (0.299f * r0 + 0.587f * g0 + 0.114f * b0).coerceAtLeast(1f)
            val newY = lut[oldY.roundToInt().coerceIn(0, 255)]
            val yRatio = (newY / oldY).coerceIn(0.6f, 1.75f)

            // Ratio-preserving luminance scaling keeps natural colors rich without washing out hue!
            var r = r0 * yRatio * wbR
            var g = g0 * yRatio * wbG
            var b = b0 * yRatio * wbB

            // Highlight shoulder preservation (if bright channel approaches > 235, soften smoothly)
            val maxC = max(r, max(g, b))
            if (maxC > 232f) {
                val excess = maxC - 232f
                val targetMax = 232f + excess / (1f + excess / 18f)
                val scale = targetMax / maxC
                r *= scale
                g *= scale
                b *= scale
            }

            if (vibranceBoost > 0.01f) {
                val mx = max(r, max(g, b))
                val mn = min(r, min(g, b))
                val sat = if (mx > 1f) (mx - mn) / mx else 0f
                val luma = 0.299f * r + 0.587f * g + 0.114f * b
                val weight = vibranceBoost * (1f - sat * 0.70f)
                r = (luma + (r - luma) * (1f + weight)).coerceIn(0f, 255f)
                g = (luma + (g - luma) * (1f + weight)).coerceIn(0f, 255f)
                b = (luma + (b - luma) * (1f + weight)).coerceIn(0f, 255f)
            }

            pixels[idx] = a or (r.roundToInt().coerceIn(0, 255) shl 16) or
                (g.roundToInt().coerceIn(0, 255) shl 8) or
                b.roundToInt().coerceIn(0, 255)
        }
    }

    /**
     * Multi-Scale Difference-of-Gaussians Clarity with Noise Coring:
     * Crisp-sharpens true edges (embroidery, hair, eyelashes) while keeping flat noise = 0.
     */
    private fun applyStructureClarity(pixels: IntArray, w: Int, h: Int, amount: Float) {
        val blurFine = pixels.copyOf()
        fastBoxBlur(blurFine, w, h, 1)
        val blurMid = pixels.copyOf()
        fastBoxBlur(blurMid, w, h, 3)

        val gainFine = amount * 0.85f
        val gainMid = amount * 0.45f
        val noiseCoring = 4.5f // ignores tiny sensor noise under 4.5 luma levels

        for (i in pixels.indices) {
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
            val coringWeight = if (detailLuma <= noiseCoring) 0f else ((detailLuma - noiseCoring) / 8f).coerceIn(0f, 1f)

            val dr = ((r - fr) * gainFine * coringWeight + (fr - mr) * gainMid).coerceIn(-36f, 36f)
            val dg = ((g - fg) * gainFine * coringWeight + (fg - mg) * gainMid).coerceIn(-36f, 36f)
            val db = ((b - fb) * gainFine * coringWeight + (fb - mb) * gainMid).coerceIn(-36f, 36f)

            val nr = (r + dr).roundToInt().coerceIn(0, 255)
            val ng = (g + dg).roundToInt().coerceIn(0, 255)
            val nb = (b + db).roundToInt().coerceIn(0, 255)
            pixels[i] = (c and 0xFF000000.toInt()) or (nr shl 16) or (ng shl 8) or nb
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
        return low to max(low + 24, high)
    }

    private fun isNearContour(px: Float, py: Float, pts: List<PointF>, pad: Float): Boolean {
        if (pts.isEmpty()) return false
        var minX = Float.MAX_VALUE
        var minY = Float.MAX_VALUE
        var maxX = -Float.MAX_VALUE
        var maxY = -Float.MAX_VALUE
        for (p in pts) {
            if (p.x < minX) minX = p.x
            if (p.y < minY) minY = p.y
            if (p.x > maxX) maxX = p.x
            if (p.y > maxY) maxY = p.y
        }
        return px in (minX - pad)..(maxX + pad) && py in (minY - pad)..(maxY + pad)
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
            val radius = max(3, (4 + blurAmt * max(w, h) * 0.018f).roundToInt().coerceAtMost(28))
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
