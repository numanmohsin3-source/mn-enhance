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
                            val excluded = listOfNotNull(
                                face.getContour(FaceContour.LEFT_EYE)?.points,
                                face.getContour(FaceContour.RIGHT_EYE)?.points,
                                face.getContour(FaceContour.LEFT_EYEBROW_TOP)?.points,
                                face.getContour(FaceContour.RIGHT_EYEBROW_TOP)?.points,
                                face.getContour(FaceContour.UPPER_LIP_TOP)?.points,
                                face.getContour(FaceContour.LOWER_LIP_BOTTOM)?.points
                            )
                            FaceRegion(face.boundingBox, oval, excluded)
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

        // 1. Object Removal Inpainting (first so subsequent enhancements affect repaired area seamlessly)
        if (params.appliedEraseStrokes.isNotEmpty()) {
            applyObjectInpaint(pixels, w, h, params.appliedEraseStrokes)
        }

        // 2. Face Clean / Skin Retouch
        if (params.faceCleanLevel > 0.01f) {
            applyFaceClean(pixels, w, h, params.faceCleanLevel, cache?.faces.orEmpty())
        }

        // 3. Auto Fix Flaws & AI Auto Enhancement
        if (params.fixFlaws > 0.01f || params.enhanceLevel > 0.01f) {
            applyAutoFixAndEnhance(pixels, params.fixFlaws, params.enhanceLevel)
        }

        // 4. Manual Image Edits (Exposure, Brightness, Contrast, Saturation, Warmth, Shadows/Highlights)
        if (hasManualEdits(params)) {
            applyManualAdjustments(pixels, params)
        }

        // 5. Crisp Sharpening (Unsharp Mask)
        if (params.sharpenLevel > 0.01f) {
            applyUnsharpMask(pixels, w, h, params.sharpenLevel)
        }

        // 6. Trending Filters
        if (params.filter != TrendingFilter.ORIGINAL && params.filterIntensity > 0.01f) {
            applyTrendingFilter(pixels, params.filter, params.filterIntensity)
        }

        // 7. Background Remove / White / Studio Dark / Bokeh Blur
        if (params.bgBackdrop != BgBackdropMode.NONE || params.bgBlurLevel > 0.01f) {
            applyBackgroundEffect(pixels, w, h, params, cache)
        }

        val out = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        out.setPixels(pixels, 0, w, 0, 0, w, h)
        out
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

            // Exposure + Brightness
            r = r * expMul + brightAdd
            g = g * expMul + brightAdd
            b = b * expMul + brightAdd

            // Shadows / Highlights curve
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

            // Warmth (Temperature shift)
            r += warmShift
            g += warmShift * 0.15f
            b -= warmShift

            // Contrast
            r = (r - 128f) * contrastMul + 128f
            g = (g - 128f) * contrastMul + 128f
            b = (b - 128f) * contrastMul + 128f

            // Saturation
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

    /**
     * Inward Onion-Peel Multi-Neighbor Texture Inpainting:
     * Rasterizes user brush strokes (plus a clean 2px feather margin) and iteratively fills
     * the outermost unknown boundary ring from known neighbors, followed by seamless edge blending.
     */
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

        // Iterative onion-shell inward fill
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

        // Diffusion smoothing passes strictly inside the masked region + 2px seam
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

    private fun applyAutoFixAndEnhance(
        pixels: IntArray,
        fixFlaws: Float,
        enhanceLevel: Float
    ) {
        val histR = IntArray(256)
        val histG = IntArray(256)
        val histB = IntArray(256)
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
            histR[r]++
            histG[g]++
            histB[b]++
            sumR += r
            sumG += g
            sumB += b
            sampled++
            i += step
        }

        val lowClip = (sampled * 0.015f).toInt()
        val highClip = (sampled * 0.985f).toInt()
        val (minR, maxR) = findPercentiles(histR, lowClip, highClip)
        val (minG, maxG) = findPercentiles(histG, lowClip, highClip)
        val (minB, maxB) = findPercentiles(histB, lowClip, highClip)

        val avgR = max(1.0, sumR.toDouble() / sampled)
        val avgG = max(1.0, sumG.toDouble() / sampled)
        val avgB = max(1.0, sumB.toDouble() / sampled)
        val avgGray = (avgR + avgG + avgB) / 3.0
        val wbR = (1.0 + (avgGray / avgR - 1.0) * 0.65 * fixFlaws).coerceIn(0.82, 1.22)
        val wbG = (1.0 + (avgGray / avgG - 1.0) * 0.65 * fixFlaws).coerceIn(0.82, 1.22)
        val wbB = (1.0 + (avgGray / avgB - 1.0) * 0.65 * fixFlaws).coerceIn(0.82, 1.22)

        val normMean = (avgGray / 255.0).coerceIn(0.08, 0.92)
        val targetMean = 0.50
        val autoGamma = (1.0 - enhanceLevel * 0.28 * ((targetMean - normMean) * 1.8)).coerceIn(0.76, 1.18)
        val vibranceBoost = enhanceLevel * 0.34f
        val contrastBoost = 1f + enhanceLevel * 0.16f + fixFlaws * 0.08f
        val levelStrength = max(enhanceLevel * 0.80f, fixFlaws * 0.60f)

        val lutR = FloatArray(256)
        val lutG = FloatArray(256)
        val lutB = FloatArray(256)

        for (v in 0..255) {
            val stretchR = ((v - minR).toFloat() / max(12, maxR - minR)) * 255f
            val stretchG = ((v - minG).toFloat() / max(12, maxG - minG)) * 255f
            val stretchB = ((v - minB).toFloat() / max(12, maxB - minB)) * 255f

            val baseR = v * (1f - levelStrength) + stretchR.coerceIn(0f, 255f) * levelStrength
            val baseG = v * (1f - levelStrength) + stretchG.coerceIn(0f, 255f) * levelStrength
            val baseB = v * (1f - levelStrength) + stretchB.coerceIn(0f, 255f) * levelStrength

            val gR = ((baseR * wbR) / 255.0).coerceIn(0.0, 1.0).pow(autoGamma) * 255.0
            val gG = ((baseG * wbG) / 255.0).coerceIn(0.0, 1.0).pow(autoGamma) * 255.0
            val gB = ((baseB * wbB) / 255.0).coerceIn(0.0, 1.0).pow(autoGamma) * 255.0

            lutR[v] = ((gR.toFloat() - 128f) * contrastBoost + 128f).coerceIn(0f, 255f)
            lutG[v] = ((gG.toFloat() - 128f) * contrastBoost + 128f).coerceIn(0f, 255f)
            lutB[v] = ((gB.toFloat() - 128f) * contrastBoost + 128f).coerceIn(0f, 255f)
        }

        for (idx in pixels.indices) {
            val c = pixels[idx]
            val a = c and 0xFF000000.toInt()
            var r = lutR[(c ushr 16) and 0xFF]
            var g = lutG[(c ushr 8) and 0xFF]
            var b = lutB[c and 0xFF]

            if (vibranceBoost > 0.01f) {
                val maxCh = max(r, max(g, b))
                val minCh = min(r, min(g, b))
                val sat = if (maxCh > 1f) (maxCh - minCh) / maxCh else 0f
                val luma = 0.299f * r + 0.587f * g + 0.114f * b
                val weight = vibranceBoost * (1f - sat * 0.75f)
                r = (luma + (r - luma) * (1f + weight)).coerceIn(0f, 255f)
                g = (luma + (g - luma) * (1f + weight)).coerceIn(0f, 255f)
                b = (luma + (b - luma) * (1f + weight)).coerceIn(0f, 255f)
            }

            pixels[idx] = a or (r.roundToInt() shl 16) or (g.roundToInt() shl 8) or b.roundToInt()
        }
    }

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

    private fun applyFaceClean(
        pixels: IntArray,
        w: Int,
        h: Int,
        strength: Float,
        faces: List<FaceRegion>
    ) {
        val radius = max(2, (3 + strength * 3).roundToInt())
        val smooth = pixels.copyOf()
        fastBoxBlur(smooth, w, h, radius)

        val colorSigma = 26f + strength * 28f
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
                val skinMatch = (cb in 77f..127f && cr in 133f..175f)

                var regionWeight = if (skinMatch) 0.72f else 0f
                if (hasFaces) {
                    var inFace = false
                    var inDetailFeature = false
                    for (face in faces) {
                        val bBox = face.bounds
                        if (x in bBox.left..bBox.right && y in bBox.top..bBox.bottom) {
                            for (poly in face.excludedFeatures) {
                                if (isNearContour(x.toFloat(), y.toFloat(), poly, max(8f, bBox.width() * 0.045f))) {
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
                                    regionWeight = max(regionWeight, if (skinMatch) 1.0f else 0.75f * ovalFalloff)
                                }
                            }
                        }
                    }
                    if (inDetailFeature) regionWeight = 0f
                    if (!inFace && !skinMatch) regionWeight = 0f
                }

                if (regionWeight > 0.02f) {
                    val sc = smooth[idx]
                    val sr = (sc ushr 16) and 0xFF
                    val sg = (sc ushr 8) and 0xFF
                    val sb = sc and 0xFF

                    val dr = (r - sr).toFloat()
                    val dg = (g - sg).toFloat()
                    val db = (b - sb).toFloat()
                    val diffSq = dr * dr + dg * dg + db * db
                    val edgePreserve = exp(-diffSq * invTwoSigmaSq)
                    val blend = (strength * 0.85f * regionWeight * edgePreserve).coerceIn(0f, 0.85f)

                    val glow = 1f + strength * 0.055f * regionWeight
                    val nr = ((r * (1f - blend) + sr * blend) * glow).roundToInt().coerceIn(0, 255)
                    val ng = ((g * (1f - blend) + sg * blend) * glow).roundToInt().coerceIn(0, 255)
                    val nb = ((b * (1f - blend) + sb * blend) * glow).roundToInt().coerceIn(0, 255)

                    pixels[idx] = (c and 0xFF000000.toInt()) or (nr shl 16) or (ng shl 8) or nb
                }
            }
        }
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

    private fun applyUnsharpMask(pixels: IntArray, w: Int, h: Int, amount: Float) {
        val blurred = pixels.copyOf()
        fastBoxBlur(blurred, w, h, 2)
        val gain = amount * 1.45f

        for (i in pixels.indices) {
            val c = pixels[i]
            val b = blurred[i]
            val r = (c ushr 16) and 0xFF
            val g = (c ushr 8) and 0xFF
            val bl = c and 0xFF

            val br = (b ushr 16) and 0xFF
            val bg = (b ushr 8) and 0xFF
            val bbl = b and 0xFF

            val nr = (r + (r - br) * gain).roundToInt().coerceIn(0, 255)
            val ng = (g + (g - bg) * gain).roundToInt().coerceIn(0, 255)
            val nbl = (bl + (bl - bbl) * gain).roundToInt().coerceIn(0, 255)
            pixels[i] = (c and 0xFF000000.toInt()) or (nr shl 16) or (ng shl 8) or nbl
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
