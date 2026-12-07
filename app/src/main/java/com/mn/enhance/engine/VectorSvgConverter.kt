package com.mn.enhance.engine

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import com.mn.enhance.model.VectorResult
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

object VectorSvgConverter {

    private data class Edge(val x1: Int, val y1: Int, val x2: Int, val y2: Int)
    private data class PointI(val x: Int, val y: Int)

    /**
     * Converts any Bitmap into a genuine layered SVG vector illustration
     * using K-Means color quantization + 3x3 spatial denoising + boundary contour
     * extraction + Ramer-Douglas-Peucker simplification + Canvas vector preview.
     */
    suspend fun convertToVector(
        source: Bitmap,
        colorCount: Int = 12
    ): VectorResult = withContext(Dispatchers.Default) {
        val k = colorCount.coerceIn(4, 28)
        val maxGrid = 180
        val scale = min(maxGrid.toFloat() / source.width, maxGrid.toFloat() / source.height).coerceAtMost(1f)
        val gw = max(24, (source.width * scale).roundToInt())
        val gh = max(24, (source.height * scale).roundToInt())

        val small = Bitmap.createScaledBitmap(source, gw, gh, true)
        val total = gw * gh
        val pixels = IntArray(total)
        small.getPixels(pixels, 0, gw, 0, 0, gw, gh)

        // K-Means++ palette extraction
        val centroids = computeKMeansPalette(pixels, k)
        val labels = IntArray(total)
        for (i in 0 until total) {
            labels[i] = nearestCentroid(pixels[i], centroids)
        }

        // Spatial majority denoise pass to produce clean vector shapes
        val cleanLabels = denoiseLabels(labels, gw, gh)
        val counts = IntArray(centroids.size)
        for (lbl in cleanLabels) counts[lbl]++

        // Dominant cluster serves as clean seamless background rect
        var bgCluster = 0
        for (c in 1 until counts.size) {
            if (counts[c] > counts[bgCluster]) bgCluster = c
        }

        val scaleX = source.width.toFloat() / gw
        val scaleY = source.height.toFloat() / gh

        val previewBitmap = Bitmap.createBitmap(source.width, source.height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(previewBitmap)
        val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
        val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = max(0.8f, scaleX * 0.35f)
            strokeJoin = Paint.Join.ROUND
        }

        val bgColor = centroids[bgCluster] or 0xFF000000.toInt()
        canvas.drawColor(bgColor)

        val svg = StringBuilder(32768)
        svg.append("""<?xml version="1.0" encoding="UTF-8"?>""").append('\n')
        svg.append("""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${source.width} ${source.height}" shape-rendering="geometricPrecision">""").append('\n')
        svg.append("""  <rect width="${source.width}" height="${source.height}" fill="${toHexColor(bgColor)}"/>""").append('\n')

        var pathCount = 1
        // Sort non-background clusters by size descending (large layers under details)
        val order = centroids.indices
            .filter { it != bgCluster && counts[it] > 3 }
            .sortedByDescending { counts[it] }

        for (cluster in order) {
            val loops = extractBoundaryLoops(cleanLabels, gw, gh, cluster)
            if (loops.isEmpty()) continue

            val color = centroids[cluster] or 0xFF000000.toInt()
            val hex = toHexColor(color)
            fillPaint.color = color
            strokePaint.color = color

            val dBuilder = StringBuilder()
            val androidPath = Path()
            var validSubpaths = 0

            for (loop in loops) {
                val simplified = rdpSimplify(loop, epsilon = 0.85f)
                if (simplified.size < 3) continue
                validSubpaths++
                for (pIdx in simplified.indices) {
                    val sx = (simplified[pIdx].x * scaleX)
                    val sy = (simplified[pIdx].y * scaleY)
                    if (pIdx == 0) {
                        dBuilder.append("M${fmt(sx)},${fmt(sy)}")
                        androidPath.moveTo(sx, sy)
                    } else {
                        dBuilder.append("L${fmt(sx)},${fmt(sy)}")
                        androidPath.lineTo(sx, sy)
                    }
                }
                dBuilder.append('Z')
                androidPath.close()
            }

            if (validSubpaths > 0) {
                androidPath.fillType = Path.FillType.EVEN_ODD
                canvas.drawPath(androidPath, fillPaint)
                canvas.drawPath(androidPath, strokePaint)
                svg.append("""  <path fill="$hex" stroke="$hex" stroke-width="0.6" fill-rule="evenodd" d="$dBuilder"/>""").append('\n')
                pathCount++
            }
        }

        svg.append("</svg>")
        VectorResult(
            svgXml = svg.toString(),
            previewBitmap = previewBitmap,
            pathCount = pathCount,
            colorCount = centroids.size
        )
    }

    private fun computeKMeansPalette(pixels: IntArray, k: Int): IntArray {
        val sampleStep = max(1, pixels.size / 2500)
        val samples = ArrayList<Int>(2600)
        var idx = 0
        while (idx < pixels.size) {
            samples.add(pixels[idx])
            idx += sampleStep
        }
        if (samples.isEmpty()) return intArrayOf(0xFF000000.toInt())

        val centroids = IntArray(min(k, samples.size))
        // Deterministic K-Means++ spread
        centroids[0] = samples[samples.size / 2]
        val minDistSq = IntArray(samples.size) { Int.MAX_VALUE }

        for (c in 1 until centroids.size) {
            var farthestIdx = 0
            var farthestDist = -1
            for (i in samples.indices) {
                val d = colorDistSq(samples[i], centroids[c - 1])
                if (d < minDistSq[i]) minDistSq[i] = d
                if (minDistSq[i] > farthestDist) {
                    farthestDist = minDistSq[i]
                    farthestIdx = i
                }
            }
            centroids[c] = samples[farthestIdx]
        }

        val sumR = LongArray(centroids.size)
        val sumG = LongArray(centroids.size)
        val sumB = LongArray(centroids.size)
        val counts = IntArray(centroids.size)

        repeat(6) {
            sumR.fill(0L)
            sumG.fill(0L)
            sumB.fill(0L)
            counts.fill(0)

            for (p in samples) {
                val c = nearestCentroid(p, centroids)
                sumR[c] += (p ushr 16) and 0xFF
                sumG[c] += (p ushr 8) and 0xFF
                sumB[c] += p and 0xFF
                counts[c]++
            }

            for (c in centroids.indices) {
                val cnt = counts[c]
                if (cnt > 0) {
                    val r = (sumR[c] / cnt).toInt().coerceIn(0, 255)
                    val g = (sumG[c] / cnt).toInt().coerceIn(0, 255)
                    val b = (sumB[c] / cnt).toInt().coerceIn(0, 255)
                    centroids[c] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                }
            }
        }
        return centroids
    }

    private fun nearestCentroid(pixel: Int, centroids: IntArray): Int {
        var bestIdx = 0
        var bestDist = Int.MAX_VALUE
        for (i in centroids.indices) {
            val d = colorDistSq(pixel, centroids[i])
            if (d < bestDist) {
                bestDist = d
                bestIdx = i
            }
        }
        return bestIdx
    }

    private fun colorDistSq(c1: Int, c2: Int): Int {
        val dr = ((c1 ushr 16) and 0xFF) - ((c2 ushr 16) and 0xFF)
        val dg = ((c1 ushr 8) and 0xFF) - ((c2 ushr 8) and 0xFF)
        val db = (c1 and 0xFF) - (c2 and 0xFF)
        return dr * dr * 2 + dg * dg * 4 + db * db * 3
    }

    private fun denoiseLabels(labels: IntArray, w: Int, h: Int): IntArray {
        val out = labels.copyOf()
        for (y in 1 until h - 1) {
            for (x in 1 until w - 1) {
                val center = labels[y * w + x]
                var sameCount = 0
                var dominant = center
                var bestFreq = 0
                val neighbors = intArrayOf(
                    labels[(y - 1) * w + x],
                    labels[(y + 1) * w + x],
                    labels[y * w + (x - 1)],
                    labels[y * w + (x + 1)]
                )
                for (n in neighbors) {
                    if (n == center) sameCount++
                }
                if (sameCount == 0) {
                    for (cand in neighbors) {
                        var freq = 0
                        for (m in neighbors) if (m == cand) freq++
                        if (freq > bestFreq) {
                            bestFreq = freq
                            dominant = cand
                        }
                    }
                    out[y * w + x] = dominant
                }
            }
        }
        return out
    }

    /**
     * Extracts directed boundary loops around a given label ID.
     * Oriented consistently so outer rings & holes work cleanly with EVEN_ODD fill.
     */
    private fun extractBoundaryLoops(
        labels: IntArray,
        w: Int,
        h: Int,
        target: Int
    ): List<List<PointI>> {
        val adj = HashMap<Long, MutableList<Edge>>(512)

        fun key(x: Int, y: Int): Long = (x.toLong() shl 32) or (y.toLong() and 0xFFFFFFFFL)
        fun addEdge(x1: Int, y1: Int, x2: Int, y2: Int) {
            val k = key(x1, y1)
            adj.getOrPut(k) { ArrayList(2) }.add(Edge(x1, y1, x2, y2))
        }

        for (y in 0 until h) {
            for (x in 0 until w) {
                if (labels[y * w + x] != target) continue
                if (y == 0 || labels[(y - 1) * w + x] != target) addEdge(x, y, x + 1, y)
                if (x == w - 1 || labels[y * w + x + 1] != target) addEdge(x + 1, y, x + 1, y + 1)
                if (y == h - 1 || labels[(y + 1) * w + x] != target) addEdge(x + 1, y + 1, x, y + 1)
                if (x == 0 || labels[y * w + x - 1] != target) addEdge(x, y + 1, x, y)
            }
        }

        val loops = ArrayList<List<PointI>>()
        while (adj.isNotEmpty()) {
            val firstEntry = adj.entries.first()
            val startEdges = firstEntry.value
            if (startEdges.isEmpty()) {
                adj.remove(firstEntry.key)
                continue
            }
            var current = startEdges.removeAt(startEdges.lastIndex)
            if (startEdges.isEmpty()) adj.remove(firstEntry.key)

            val loop = ArrayList<PointI>(64)
            loop.add(PointI(current.x1, current.y1))
            val startX = current.x1
            val startY = current.y1

            var safety = w * h * 4
            while (safety-- > 0) {
                if (current.x2 == startX && current.y2 == startY) break
                loop.add(PointI(current.x2, current.y2))
                val nextKey = key(current.x2, current.y2)
                val candidates = adj[nextKey] ?: break
                val next = candidates.removeAt(candidates.lastIndex)
                if (candidates.isEmpty()) adj.remove(nextKey)
                current = next
            }

            if (loop.size >= 4) {
                // Remove collinear intermediate steps before RDP
                val compressed = ArrayList<PointI>(loop.size)
                for (i in loop.indices) {
                    val prev = loop[(i - 1 + loop.size) % loop.size]
                    val curr = loop[i]
                    val next = loop[(i + 1) % loop.size]
                    val collinearX = (prev.x == curr.x && curr.x == next.x)
                    val collinearY = (prev.y == curr.y && curr.y == next.y)
                    if (!collinearX && !collinearY) {
                        compressed.add(curr)
                    }
                }
                if (compressed.size >= 3) loops.add(compressed)
            }
        }
        return loops
    }

    private fun rdpSimplify(points: List<PointI>, epsilon: Float): List<PointI> {
        if (points.size <= 4) return points
        var maxDist = 0f
        var index = 0
        val start = points.first()
        val end = points.last()

        for (i in 1 until points.size - 1) {
            val d = perpendicularDistance(points[i], start, end)
            if (d > maxDist) {
                maxDist = d
                index = i
            }
        }

        return if (maxDist > epsilon) {
            val left = rdpSimplify(points.subList(0, index + 1), epsilon)
            val right = rdpSimplify(points.subList(index, points.size), epsilon)
            left.dropLast(1) + right
        } else {
            listOf(start, end)
        }
    }

    private fun perpendicularDistance(p: PointI, a: PointI, b: PointI): Float {
        val dx = (b.x - a.x).toFloat()
        val dy = (b.y - a.y).toFloat()
        if (dx == 0f && dy == 0f) {
            val px = (p.x - a.x).toFloat()
            val py = (p.y - a.y).toFloat()
            return sqrt(px * px + py * py)
        }
        val num = abs(dy * p.x - dx * p.y + b.x * a.y - b.y * a.x)
        return num / sqrt(dx * dx + dy * dy)
    }

    private fun toHexColor(argb: Int): String =
        String.format("#%06X", argb and 0xFFFFFF)

    private fun fmt(value: Float): String =
        ((value * 10f).roundToInt() / 10f).toString()

    suspend fun saveBitmapToGallery(
        context: Context,
        bitmap: Bitmap,
        fileNamePrefix: String = "MNEnhance"
    ): String? = withContext(Dispatchers.IO) {
        val name = "${fileNamePrefix}_${System.currentTimeMillis()}.png"
        val resolver = context.contentResolver
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val values = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, name)
                put(MediaStore.Images.Media.MIME_TYPE, "image/png")
                put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/MN Enhance")
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
            val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: return@withContext null
            resolver.openOutputStream(uri)?.use { out ->
                bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
            }
            values.clear()
            values.put(MediaStore.Images.Media.IS_PENDING, 0)
            resolver.update(uri, values, null, null)
            "Pictures/MN Enhance/$name"
        } else {
            val dir = File(
                Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES),
                "MN Enhance"
            )
            if (!dir.exists()) dir.mkdirs()
            val outFile = File(dir, name)
            FileOutputStream(outFile).use { out ->
                bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
            }
            outFile.absolutePath
        }
    }

    suspend fun saveSvgToDownloads(
        context: Context,
        svgXml: String,
        fileNamePrefix: String = "MNEnhance_Vector"
    ): String? = withContext(Dispatchers.IO) {
        val name = "${fileNamePrefix}_${System.currentTimeMillis()}.svg"
        val resolver = context.contentResolver
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val values = ContentValues().apply {
                put(MediaStore.Downloads.DISPLAY_NAME, name)
                put(MediaStore.Downloads.MIME_TYPE, "image/svg+xml")
                put(MediaStore.Downloads.RELATIVE_PATH, "${Environment.DIRECTORY_DOWNLOADS}/MN Enhance")
                put(MediaStore.Downloads.IS_PENDING, 1)
            }
            val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values) ?: return@withContext null
            resolver.openOutputStream(uri)?.use { out ->
                out.write(svgXml.toByteArray(Charsets.UTF_8))
            }
            values.clear()
            values.put(MediaStore.Downloads.IS_PENDING, 0)
            resolver.update(uri, values, null, null)
            "Downloads/MN Enhance/$name"
        } else {
            val dir = File(
                Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS),
                "MN Enhance"
            )
            if (!dir.exists()) dir.mkdirs()
            val outFile = File(dir, name)
            FileOutputStream(outFile).use { out ->
                out.write(svgXml.toByteArray(Charsets.UTF_8))
            }
            outFile.absolutePath
        }
    }
}
