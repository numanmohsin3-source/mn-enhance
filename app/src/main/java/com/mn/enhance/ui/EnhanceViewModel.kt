package com.mn.enhance.ui

import android.app.Application
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageDecoder
import android.graphics.Matrix
import android.net.Uri
import android.os.Build
import androidx.exifinterface.media.ExifInterface
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.mn.enhance.engine.AiAnalysisCache
import com.mn.enhance.engine.AiEnhancer
import com.mn.enhance.engine.ImageProcessorEngine
import com.mn.enhance.engine.VectorSvgConverter
import com.mn.enhance.model.BgBackdropMode
import com.mn.enhance.model.BrushStroke
import com.mn.enhance.model.EnhanceParams
import com.mn.enhance.model.StudioTab
import com.mn.enhance.model.TrendingFilter
import com.mn.enhance.model.VectorResult
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlin.math.max
import kotlin.math.roundToInt

data class EnhanceUiState(
    val originalBitmap: Bitmap? = null,
    val previewBitmap: Bitmap? = null,
    val highResSourceBitmap: Bitmap? = null,
    val activeTab: StudioTab = StudioTab.AI_FIX,
    val params: EnhanceParams = EnhanceParams(),
    val vectorResult: VectorResult? = null,
    val aiCache: AiAnalysisCache? = null,
    val isObjectSelectMode: Boolean = false,
    val brushSizeNorm: Float = 0.045f,
    val pendingStrokes: List<BrushStroke> = emptyList(),
    val isProcessing: Boolean = false,
    val isAnalyzingAi: Boolean = false,
    val statusMessage: String? = null,
    val showSecurityDialog: Boolean = false,
    // Neural AI pipeline (Real-ESRGAN / GFPGAN / DDColor)
    val beforeBitmap: Bitmap? = null,
    val aiStage: String? = null,
    val aiProgress: Float = 0f,
    val aiApplied: Boolean = false
)

enum class AiJobKind { ENHANCE, FACE, COLORIZE }

class EnhanceViewModel(application: Application) : AndroidViewModel(application) {

    private val _uiState = MutableStateFlow(EnhanceUiState())
    val uiState: StateFlow<EnhanceUiState> = _uiState.asStateFlow()

    private var renderJob: Job? = null
    private var aiJob: Job? = null

    // Untouched imported photo (preview + high-res), used for Before/After and Reset.
    private var importedPreview: Bitmap? = null
    private var importedHighRes: Bitmap? = null

    fun loadImageFromUri(uri: Uri) {
        viewModelScope.launch {
            _uiState.update { it.copy(isProcessing = true, statusMessage = "Importing photo...") }
            val result = withContext(Dispatchers.IO) { decodeOrientedBitmaps(uri) }
            val pair = result.getOrNull()
            if (pair == null) {
                val reason = result.exceptionOrNull()?.localizedMessage ?: "Unsupported format or denied access"
                _uiState.update {
                    it.copy(
                        isProcessing = false,
                        statusMessage = "Import error: $reason"
                    )
                }
                return@launch
            }
            val (previewSrc, highResSrc) = pair
            aiJob?.cancel()
            importedPreview = previewSrc
            importedHighRes = highResSrc
            _uiState.update {
                it.copy(
                    beforeBitmap = previewSrc,
                    aiApplied = false,
                    aiStage = null,
                    originalBitmap = previewSrc,
                    previewBitmap = previewSrc,
                    highResSourceBitmap = highResSrc,
                    params = EnhanceParams(),
                    vectorResult = null,
                    aiCache = null,
                    pendingStrokes = emptyList(),
                    isObjectSelectMode = false,
                    isProcessing = false,
                    isAnalyzingAi = true,
                    statusMessage = "Photo loaded (${previewSrc.width}x${previewSrc.height}) • Analyzing AI..."
                )
            }

            runAiAnalysis(previewSrc)
        }
    }

    private suspend fun runAiAnalysis(bitmap: Bitmap) {
        val cache = ImageProcessorEngine.analyzeImage(bitmap)
        val faceSummary = if (cache.faces.isNotEmpty()) "${cache.faces.size} face(s)" else "skin-tone ready"
        val subjectSummary = if (cache.hasClearSubject) "subject isolated" else "studio mask ready"
        _uiState.update {
            it.copy(
                aiCache = cache,
                isAnalyzingAi = false,
                statusMessage = "AI Ready • $subjectSummary • $faceSummary"
            )
        }
    }

    fun selectTab(tab: StudioTab) {
        _uiState.update { cur ->
            val autoSelectMode = when {
                tab == StudioTab.OBJECT_REMOVE -> true
                cur.activeTab == StudioTab.OBJECT_REMOVE && tab != StudioTab.OBJECT_REMOVE -> false
                else -> cur.isObjectSelectMode
            }
            cur.copy(activeTab = tab, isObjectSelectMode = autoSelectMode)
        }
    }

    // ---------------------------------------------------------------- Neural AI actions

    fun runAiEnhance() = runAiJob(AiJobKind.ENHANCE)
    fun runAiFaceRestore() = runAiJob(AiJobKind.FACE)
    fun runAiColorize() = runAiJob(AiJobKind.COLORIZE)

    fun cancelAiJob() {
        aiJob?.cancel()
        _uiState.update { it.copy(aiStage = null, aiProgress = 0f, statusMessage = "AI cancelled") }
    }

    private fun runAiJob(kind: AiJobKind) {
        val st = _uiState.value
        val hi = st.highResSourceBitmap ?: return
        if (st.aiStage != null) return
        aiJob = viewModelScope.launch {
            _uiState.update { it.copy(aiStage = "Preparing AI…", aiProgress = 0f) }
            val ctx = getApplication<Application>()
            val progress = AiEnhancer.Progress { stage, f ->
                _uiState.update { it.copy(aiStage = stage, aiProgress = f) }
            }
            try {
                val (result, message) = when (kind) {
                    AiJobKind.ENHANCE -> {
                        val out = AiEnhancer.enhance(ctx, hi, restoreFaces = true, progress = progress)
                        out to "AI Enhance done • ${out.width}x${out.height} HD"
                    }
                    AiJobKind.FACE -> {
                        val (out, n) = AiEnhancer.restoreFacesOnly(ctx, hi, progress)
                        out to (if (n == 0) "No face found in this photo" else "Restored $n face(s)")
                    }
                    AiJobKind.COLORIZE -> {
                        AiEnhancer.colorize(ctx, hi, progress) to "AI Colorize done"
                    }
                }
                val preview = withContext(Dispatchers.Default) { scaleDownIfNeeded(result, 1280) }
                val cleanParams = EnhanceParams(colorFixEnabled = false, hdUpscaleSave = false)
                _uiState.update {
                    it.copy(
                        originalBitmap = preview,
                        previewBitmap = preview,
                        highResSourceBitmap = result,
                        aiApplied = true,
                        aiStage = null,
                        aiProgress = 0f,
                        params = cleanParams,
                        vectorResult = null,
                        pendingStrokes = emptyList(),
                        aiCache = null,
                        isAnalyzingAi = true,
                        statusMessage = message
                    )
                }
                updateParams(cleanParams)
                runAiAnalysis(preview)
            } catch (e: CancellationException) {
                _uiState.update { it.copy(aiStage = null, aiProgress = 0f) }
                throw e
            } catch (oom: OutOfMemoryError) {
                _uiState.update {
                    it.copy(aiStage = null, aiProgress = 0f, statusMessage = "Photo too large for this phone's memory")
                }
            } catch (t: Throwable) {
                val reason = t.localizedMessage ?: t.javaClass.simpleName
                _uiState.update {
                    it.copy(
                        aiStage = null,
                        aiProgress = 0f,
                        statusMessage = "AI error: $reason"
                    )
                }
            }
        }
    }

    override fun onCleared() {
        aiJob?.cancel()
        AiEnhancer.release()
        super.onCleared()
    }

    // Quick filter-based enhancement (no neural network)
    fun applyAutoEnhanceOneTap() {
        val current = _uiState.value.params
        updateParams(
            current.copy(
                enhanceLevel = 0.85f,
                fixFlaws = 0.72f,
                bgEnhanceLevel = 0.85f,
                sharpenLevel = 0.58f,
                faceCleanLevel = if (current.faceCleanLevel > 0.05f) current.faceCleanLevel else 0.72f,
                colorFixEnabled = true,
                hdUpscaleSave = true,
                vectorEnabled = false
            )
        )
        _uiState.update { it.copy(statusMessage = "Quick Fix applied (Face + BG + Color Fix filters)") }
    }

    fun toggleHdUpscaleSave(enabled: Boolean) {
        _uiState.update { it.copy(params = it.params.copy(hdUpscaleSave = enabled)) }
    }

    fun toggleColorFix(enabled: Boolean) {
        updateParams(_uiState.value.params.copy(colorFixEnabled = enabled))
    }

    fun resetAllEdits() {
        val prev = importedPreview
        val hi = importedHighRes
        if (_uiState.value.aiApplied && prev != null && hi != null) {
            _uiState.update {
                it.copy(
                    originalBitmap = prev,
                    previewBitmap = prev,
                    highResSourceBitmap = hi,
                    beforeBitmap = prev,
                    aiApplied = false,
                    aiCache = null,
                    isAnalyzingAi = true
                )
            }
            viewModelScope.launch { runAiAnalysis(prev) }
        }
        _uiState.update { it.copy(pendingStrokes = emptyList(), isObjectSelectMode = false) }
        updateParams(EnhanceParams())
    }

    // AI & Background controls
    fun setEnhanceLevel(v: Float) = updateParams(_uiState.value.params.copy(enhanceLevel = v))
    fun setFixFlaws(v: Float) = updateParams(_uiState.value.params.copy(fixFlaws = v))
    fun setBgEnhanceLevel(v: Float) = updateParams(_uiState.value.params.copy(bgEnhanceLevel = v))
    fun setSharpenLevel(v: Float) = updateParams(_uiState.value.params.copy(sharpenLevel = v))
    fun setFaceCleanLevel(v: Float) = updateParams(_uiState.value.params.copy(faceCleanLevel = v))

    fun setBgBlurLevel(v: Float) {
        val cur = _uiState.value.params
        val mode = if (v > 0.02f && cur.bgBackdrop == BgBackdropMode.NONE) BgBackdropMode.BLUR else cur.bgBackdrop
        updateParams(cur.copy(bgBlurLevel = v, bgBackdrop = mode))
    }

    fun setBgBackdrop(mode: BgBackdropMode) {
        val cur = _uiState.value.params
        val newBlur = when {
            mode == BgBackdropMode.BLUR && cur.bgBlurLevel < 0.35f -> 0.60f
            mode == BgBackdropMode.NONE -> 0f
            else -> cur.bgBlurLevel
        }
        updateParams(cur.copy(bgBackdrop = mode, bgBlurLevel = newBlur))
    }

    // Manual Edit controls
    fun setBrightness(v: Float) = updateParams(_uiState.value.params.copy(brightness = v))
    fun setContrast(v: Float) = updateParams(_uiState.value.params.copy(contrast = v))
    fun setSaturation(v: Float) = updateParams(_uiState.value.params.copy(saturation = v))
    fun setWarmth(v: Float) = updateParams(_uiState.value.params.copy(warmth = v))
    fun setExposure(v: Float) = updateParams(_uiState.value.params.copy(exposure = v))
    fun setShadowsHighlights(v: Float) = updateParams(_uiState.value.params.copy(shadowsHighlights = v))

    fun rotate90() {
        transformSourceBitmaps { bmp ->
            val m = Matrix().apply { postRotate(90f) }
            Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true)
        }
    }

    fun flipHorizontal() {
        transformSourceBitmaps { bmp ->
            val m = Matrix().apply { preScale(-1f, 1f) }
            Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true)
        }
    }

    private fun transformSourceBitmaps(transform: (Bitmap) -> Bitmap) {
        val prev = _uiState.value.originalBitmap ?: return
        val hi = _uiState.value.highResSourceBitmap ?: return
        viewModelScope.launch {
            _uiState.update { it.copy(isProcessing = true) }
            val (newPrev, newHi) = withContext(Dispatchers.Default) {
                transform(prev) to transform(hi)
            }
            val newBefore = withContext(Dispatchers.Default) {
                importedPreview = importedPreview?.let(transform)
                importedHighRes = importedHighRes?.let(transform)
                _uiState.value.beforeBitmap?.let { b ->
                    if (b === prev) newPrev else transform(b)
                }
            }
            val resetStrokesParams = _uiState.value.params.copy(appliedEraseStrokes = emptyList())
            _uiState.update {
                it.copy(
                    originalBitmap = newPrev,
                    highResSourceBitmap = newHi,
                    beforeBitmap = newBefore,
                    pendingStrokes = emptyList(),
                    params = resetStrokesParams,
                    aiCache = null,
                    isAnalyzingAi = true
                )
            }
            updateParams(resetStrokesParams)
            runAiAnalysis(newPrev)
        }
    }

    // Object Removal Selection & Erase controls
    fun toggleObjectSelectMode(enabled: Boolean) {
        _uiState.update { it.copy(isObjectSelectMode = enabled) }
    }

    fun setBrushSizeNorm(size: Float) {
        _uiState.update { it.copy(brushSizeNorm = size.coerceIn(0.015f, 0.12f)) }
    }

    fun addPendingStroke(points: List<Pair<Float, Float>>) {
        if (points.isEmpty()) return
        val stroke = BrushStroke(points = points, radiusNorm = _uiState.value.brushSizeNorm)
        _uiState.update { it.copy(pendingStrokes = it.pendingStrokes + stroke) }
    }

    fun undoPendingStroke() {
        _uiState.update { cur ->
            if (cur.pendingStrokes.isNotEmpty()) {
                cur.copy(pendingStrokes = cur.pendingStrokes.dropLast(1))
            } else if (cur.params.appliedEraseStrokes.isNotEmpty()) {
                val updated = cur.params.copy(appliedEraseStrokes = cur.params.appliedEraseStrokes.dropLast(1))
                cur.copy(params = updated).also { updateParams(updated) }
            } else {
                cur
            }
        }
    }

    fun clearObjectSelection() {
        _uiState.update { it.copy(pendingStrokes = emptyList()) }
    }

    fun removeSelectedObject() {
        val cur = _uiState.value
        if (cur.pendingStrokes.isEmpty()) {
            _uiState.update { it.copy(statusMessage = "First paint over the object you want to remove!") }
            return
        }
        val combined = cur.params.appliedEraseStrokes + cur.pendingStrokes
        _uiState.update {
            it.copy(
                pendingStrokes = emptyList(),
                isObjectSelectMode = false,
                statusMessage = "Removing selected object smoothly..."
            )
        }
        updateParams(cur.params.copy(appliedEraseStrokes = combined))
    }

    // Filters & Vector SVG controls
    fun setFilter(filter: TrendingFilter) {
        updateParams(_uiState.value.params.copy(filter = filter, vectorEnabled = false))
    }

    fun setFilterIntensity(v: Float) {
        updateParams(_uiState.value.params.copy(filterIntensity = v))
    }

    fun toggleVectorMode(enabled: Boolean) {
        updateParams(_uiState.value.params.copy(vectorEnabled = enabled))
    }

    fun setVectorColors(colors: Int) {
        updateParams(_uiState.value.params.copy(vectorColors = colors, vectorEnabled = true))
    }

    fun setSecurityDialog(show: Boolean) {
        _uiState.update { it.copy(showSecurityDialog = show) }
    }

    fun clearStatusMessage() {
        _uiState.update { it.copy(statusMessage = null) }
    }

    private fun updateParams(newParams: EnhanceParams) {
        _uiState.update { it.copy(params = newParams) }
        val orig = _uiState.value.originalBitmap ?: return
        renderJob?.cancel()
        renderJob = viewModelScope.launch {
            delay(50L)
            _uiState.update { it.copy(isProcessing = true) }
            val processed = ImageProcessorEngine.process(orig, newParams, _uiState.value.aiCache)
            if (newParams.vectorEnabled) {
                val vec = VectorSvgConverter.convertToVector(processed, newParams.vectorColors)
                _uiState.update {
                    it.copy(
                        previewBitmap = vec.previewBitmap,
                        vectorResult = vec,
                        isProcessing = false
                    )
                }
            } else {
                _uiState.update {
                    it.copy(
                        previewBitmap = processed,
                        vectorResult = null,
                        isProcessing = false
                    )
                }
            }
        }
    }

    fun saveEnhancedPhotoToGallery() {
        val state = _uiState.value
        val highRes = state.highResSourceBitmap ?: return
        viewModelScope.launch {
            _uiState.update { it.copy(isProcessing = true, statusMessage = "Rendering HD output...") }
            val bitmapToSave = if (state.params.vectorEnabled && state.vectorResult != null) {
                state.vectorResult.previewBitmap
            } else if (state.aiApplied && state.params == EnhanceParams(colorFixEnabled = false, hdUpscaleSave = false)) {
                // Pure AI result: save the full-resolution neural output untouched.
                highRes
            } else {
                val hdSource = ImageProcessorEngine.prepareHdUpscaledSource(
                    highRes,
                    state.params.hdUpscaleSave && !state.aiApplied
                )
                val hiCache = ImageProcessorEngine.analyzeImage(hdSource)
                ImageProcessorEngine.process(hdSource, state.params, hiCache)
            }
            val savedPath = VectorSvgConverter.saveBitmapToGallery(getApplication(), bitmapToSave)
            _uiState.update {
                it.copy(
                    isProcessing = false,
                    statusMessage = if (savedPath != null) "Saved PNG -> $savedPath" else "Save failed."
                )
            }
        }
    }

    fun exportTrueSvgFile() {
        val state = _uiState.value
        val orig = state.originalBitmap ?: return
        viewModelScope.launch {
            _uiState.update { it.copy(isProcessing = true, statusMessage = "Generating scalable SVG paths...") }
            val vec = state.vectorResult ?: run {
                val processed = ImageProcessorEngine.process(orig, state.params, state.aiCache)
                VectorSvgConverter.convertToVector(processed, state.params.vectorColors)
            }
            val savedPath = VectorSvgConverter.saveSvgToDownloads(getApplication(), vec.svgXml)
            _uiState.update {
                it.copy(
                    vectorResult = vec,
                    previewBitmap = vec.previewBitmap,
                    params = state.params.copy(vectorEnabled = true),
                    isProcessing = false,
                    statusMessage = if (savedPath != null) {
                        "Exported .SVG (${vec.pathCount} paths) -> $savedPath"
                    } else {
                        "Failed to export SVG."
                    }
                )
            }
        }
    }

    private fun decodeOrientedBitmaps(uri: Uri): Result<Pair<Bitmap, Bitmap>> {
        val resolver = getApplication<Application>().contentResolver

        // Preferred API 28+ ImageDecoder: handles JPEG, PNG, WebP, HEIC, Ultra HDR & EXIF rotation natively
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val decodedRes = runCatching {
                val source = ImageDecoder.createSource(resolver, uri)
                val fullBmp = ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
                    decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                    decoder.isMutableRequired = false
                    val w = info.size.width
                    val h = info.size.height
                    val longest = max(w, h)
                    if (longest > 2560 && longest > 0) {
                        val ratio = 2560f / longest.toFloat()
                        decoder.setTargetSize(
                            max(1, (w * ratio).roundToInt()),
                            max(1, (h * ratio).roundToInt())
                        )
                    }
                }
                val softwareHi = ensureSoftwareArgb8888(fullBmp)
                val preview = scaleDownIfNeeded(softwareHi, 960)
                preview to softwareHi
            }
            if (decodedRes.isSuccess) return decodedRes
        }

        // Fallback (API 26-27 or OEM stream edge cases): Fixed BitmapFactory (NO ?.use { null } ?: return bug!)
        return runCatching {
            val boundsOpts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            resolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream, null, boundsOpts)
            }
            if (boundsOpts.outWidth <= 0 || boundsOpts.outHeight <= 0) {
                resolver.openFileDescriptor(uri, "r")?.use { pfd ->
                    BitmapFactory.decodeFileDescriptor(pfd.fileDescriptor, null, boundsOpts)
                }
            }
            val srcMax = max(boundsOpts.outWidth, boundsOpts.outHeight)
            if (srcMax <= 0) error("Could not read image dimensions")

            val decodeOpts = BitmapFactory.Options().apply {
                inSampleSize = computeSampleSize(srcMax, 2560)
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }
            val decoded = resolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream, null, decodeOpts)
            } ?: resolver.openFileDescriptor(uri, "r")?.use { pfd ->
                BitmapFactory.decodeFileDescriptor(pfd.fileDescriptor, null, decodeOpts)
            } ?: error("Failed to decode bitmap stream")

            val orientation = runCatching {
                resolver.openInputStream(uri)?.use { stream ->
                    ExifInterface(stream).getAttributeInt(
                        ExifInterface.TAG_ORIENTATION,
                        ExifInterface.ORIENTATION_NORMAL
                    )
                } ?: ExifInterface.ORIENTATION_NORMAL
            }.getOrDefault(ExifInterface.ORIENTATION_NORMAL)

            val oriented = applyExifRotation(ensureSoftwareArgb8888(decoded), orientation)
            val hiCapped = scaleDownIfNeeded(oriented, 2560)
            val preview = scaleDownIfNeeded(hiCapped, 960)
            preview to hiCapped
        }
    }

    private fun ensureSoftwareArgb8888(bmp: Bitmap): Bitmap {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O && bmp.config == Bitmap.Config.HARDWARE) {
            bmp.copy(Bitmap.Config.ARGB_8888, false)
        } else if (bmp.config != Bitmap.Config.ARGB_8888) {
            bmp.copy(Bitmap.Config.ARGB_8888, false)
        } else {
            bmp
        }
    }

    private fun computeSampleSize(maxDim: Int, targetMax: Int): Int {
        var sample = 1
        while (maxDim / sample > targetMax * 2) {
            sample *= 2
        }
        return sample
    }

    private fun scaleDownIfNeeded(bmp: Bitmap, maxDim: Int): Bitmap {
        val longest = max(bmp.width, bmp.height)
        if (longest <= maxDim) return bmp
        val ratio = maxDim.toFloat() / longest.toFloat()
        val w = max(1, (bmp.width * ratio).roundToInt())
        val h = max(1, (bmp.height * ratio).roundToInt())
        return Bitmap.createScaledBitmap(bmp, w, h, true)
    }

    private fun applyExifRotation(bmp: Bitmap, orientation: Int): Bitmap {
        val matrix = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.preScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.preScale(1f, -1f)
            else -> return bmp
        }
        return Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, matrix, true)
    }
}
