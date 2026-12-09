package com.mn.enhance.model

import android.graphics.Bitmap

enum class StudioTab(val title: String) {
    AI_FIX("AI & BG"),
    MANUAL("Manual"),
    OBJECT_REMOVE("Erase Obj"),
    FILTERS("Filters"),
    VECTOR("Vector SVG")
}

enum class BgBackdropMode(val label: String) {
    NONE("Original BG"),
    BLUR("Blur Bokeh"),
    TRANSPARENT("Remove BG"),
    WHITE("White BG"),
    DARK("Studio Dark")
}

enum class TrendingFilter(
    val id: String,
    val label: String,
    val accentColor: Long
) {
    ORIGINAL("original", "Original", 0xFF64748B),
    CRISP_HDR("crisp_hdr", "Crisp HDR", 0xFF38BDF8),
    TEAL_ORANGE("teal_orange", "Teal & Orange", 0xFFF97316),
    GOLDEN_HOUR("golden_hour", "Golden Hour", 0xFFFBBF24),
    CYBER_NEON("cyber_neon", "Cyber Neon", 0xFFD946EF),
    MOODY_NOIR("moody_noir", "Moody Noir", 0xFF94A3B8),
    FILM_KODAK("film_kodak", "Vintage 35mm", 0xFFEAB308),
    PASTEL_GLOW("pastel_glow", "Pastel Dream", 0xFFF472B6),
    EMERALD_LUXE("emerald_luxe", "Emerald Luxe", 0xFF10B981),
    SUNSET_POP("sunset_pop", "Sunset Pop", 0xFFFB7185)
}

data class BrushStroke(
    val points: List<Pair<Float, Float>>,
    val radiusNorm: Float
)

data class EnhanceParams(
    val enhanceLevel: Float = 0f,
    val fixFlaws: Float = 0f,
    val bgEnhanceLevel: Float = 0f,
    val sharpenLevel: Float = 0f,
    val bgBlurLevel: Float = 0f,
    val bgBackdrop: BgBackdropMode = BgBackdropMode.NONE,
    val faceCleanLevel: Float = 0f,
    val colorFixEnabled: Boolean = true,
    val hdUpscaleSave: Boolean = true,
    // Manual Adjustments
    val brightness: Float = 0f,
    val contrast: Float = 0f,
    val saturation: Float = 0f,
    val warmth: Float = 0f,
    val exposure: Float = 0f,
    val shadowsHighlights: Float = 0f,
    // Filters & Vector
    val filter: TrendingFilter = TrendingFilter.ORIGINAL,
    val filterIntensity: Float = 0.85f,
    val vectorEnabled: Boolean = false,
    val vectorColors: Int = 12,
    // Object Removal
    val appliedEraseStrokes: List<BrushStroke> = emptyList()
)

data class VectorResult(
    val svgXml: String,
    val previewBitmap: Bitmap,
    val pathCount: Int,
    val colorCount: Int
)
