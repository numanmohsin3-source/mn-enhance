package com.mn.enhance.ui

import android.app.Application
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import androidx.exifinterface.media.ExifInterface
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.mn.enhance.engine.AiAnalysisCache
import com.mn.enhance.engine.ImageProcessorEngine
import com.mn.enhance.engine.VectorSvgConverter
import com.mn.enhance.model.EnhanceParams
import com.mn.enhance.model.StudioTab
import com.mn.enhance.model.TrendingFilter
import com.mn.enhance.model.VectorResult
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
    val isProcessing: Boolean = false,
    val isAnalyzingAi: Boolean = false,
    val statusMessage: String? = null,
    val showSecurityDialog: Boolean = false
)

class EnhanceViewModel(application: Application) : AndroidViewModel(application) {

    private val _uiState = MutableStateFlow(EnhanceUiState())
    val uiState: StateFlow<EnhanceUiState> = _uiState.asStateFlow()

    private var renderJob: Job? = null

    fun loadImageFromUri(uri: Uri) {
        viewModelScope.launch {
            _uiState.update { it.copy(isProcessing = true, statusMessage = "Loading photo...") }
            val loaded = withContext(Dispatchers.IO) { decodeOrientedBitmaps(uri) }
            if (loaded == null) {
                _uiState.update {
                    it.copy(
                        isProcessing = false,
                        statusMessage = "Unable to decode selected image."
                    )
                }
                return@launch
            }
            val (previewSrc, highResSrc) = loaded
            _uiState.update {
                it.copy(
                    originalBitmap = previewSrc,
                    previewBitmap = previewSrc,
                    highResSourceBitmap = highResSrc,
                    params = EnhanceParams(),
                    vectorResult = null,
                    aiCache = null,
                    isProcessing = false,
                    isAnalyzingAi = true,
                    statusMessage = "Detecting subject & faces offline..."
                )
            }

            // Analyze with on-device ML Kit once per loaded photo
            val cache = ImageProcessorEngine.analyzeImage(previewSrc)
            val faceSummary = if (cache.faces.isNotEmpty()) "${cache.faces.size} face(s)" else "skin-tone ready"
            val subjectSummary = if (cache.hasClearSubject) "subject isolated" else "studio bokeh ready"
            _uiState.update {
                it.copy(
                    aiCache = cache,
                    isAnalyzingAi = false,
                    statusMessage = "AI Ready • $subjectSummary • $faceSummary"
                )
            }
        }
    }

    fun selectTab(tab: StudioTab) {
        _uiState.update { it.copy(activeTab = tab) }
    }

    fun applyAutoFixPreset() {
        val current = _uiState.value.params
        updateParams(
            current.copy(
                enhanceLevel = 0.68f,
                fixFlaws = 0.65f,
                sharpenLevel = 0.42f,
                faceCleanLevel = 0.52f,
                bgBlurLevel = max(current.bgBlurLevel, 0.40f),
                vectorEnabled = false
            )
        )
    }

    fun resetAllEdits() {
        updateParams(EnhanceParams())
    }

    fun setEnhanceLevel(v: Float) = updateParams(_uiState.value.params.copy(enhanceLevel = v))
    fun setFixFlaws(v: Float) = updateParams(_uiState.value.params.copy(fixFlaws = v))
    fun setSharpenLevel(v: Float) = updateParams(_uiState.value.params.copy(sharpenLevel = v))
    fun setBgBlurLevel(v: Float) = updateParams(_uiState.value.params.copy(bgBlurLevel = v))
    fun setFaceCleanLevel(v: Float) = updateParams(_uiState.value.params.copy(faceCleanLevel = v))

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
            delay(55L)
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
            } else {
                val hiCache = ImageProcessorEngine.analyzeImage(highRes)
                ImageProcessorEngine.process(highRes, state.params, hiCache)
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

    private fun decodeOrientedBitmaps(uri: Uri): Pair<Bitmap, Bitmap>? {
        val ctx = getApplication<Application>()
        val resolver = ctx.contentResolver

        val boundsOpts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        resolver.openInputStream(uri)?.use { stream ->
            BitmapFactory.decodeStream(stream, null, boundsOpts)
        } ?: return null

        val srcMax = max(boundsOpts.outWidth, boundsOpts.outHeight)
        if (srcMax <= 0) return null

        val hiSample = computeSampleSize(srcMax, 1920)
        val hiOpts = BitmapFactory.Options().apply {
            inSampleSize = hiSample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val decoded = resolver.openInputStream(uri)?.use { stream ->
            BitmapFactory.decodeStream(stream, null, hiOpts)
        } ?: return null

        val orientation = resolver.openInputStream(uri)?.use { stream ->
            ExifInterface(stream).getAttributeInt(
                ExifInterface.TAG_ORIENTATION,
                ExifInterface.ORIENTATION_NORMAL
            )
        } ?: ExifInterface.ORIENTATION_NORMAL

        val orientedHi = applyExifRotation(decoded, orientation)
        val preview = scaleDownIfNeeded(orientedHi, 960)
        val hiCapped = scaleDownIfNeeded(orientedHi, 1800)
        return preview to hiCapped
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
