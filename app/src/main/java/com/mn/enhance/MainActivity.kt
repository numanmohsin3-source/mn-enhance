package com.mn.enhance

import android.graphics.Bitmap
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AddPhotoAlternate
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.AutoFixHigh
import androidx.compose.material.icons.rounded.AutoFixNormal
import androidx.compose.material.icons.rounded.BlurOn
import androidx.compose.material.icons.rounded.Brightness6
import androidx.compose.material.icons.rounded.Brush
import androidx.compose.material.icons.rounded.Palette
import androidx.compose.material.icons.rounded.Face
import androidx.compose.material.icons.rounded.CleaningServices
import androidx.compose.material.icons.rounded.ColorLens
import androidx.compose.material.icons.rounded.Compare
import androidx.compose.material.icons.rounded.Contrast
import androidx.compose.material.icons.rounded.Draw
import androidx.compose.material.icons.rounded.Exposure
import androidx.compose.material.icons.rounded.FaceRetouchingNatural
import androidx.compose.material.icons.rounded.FilterVintage
import androidx.compose.material.icons.rounded.Flip
import androidx.compose.material.icons.rounded.FolderOpen
import androidx.compose.material.icons.rounded.HighQuality
import androidx.compose.material.icons.rounded.LayersClear
import androidx.compose.material.icons.rounded.Lock
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.RotateRight
import androidx.compose.material.icons.rounded.SaveAlt
import androidx.compose.material.icons.rounded.TouchApp
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material.icons.rounded.Undo
import androidx.compose.material.icons.rounded.VerifiedUser
import androidx.compose.material.icons.rounded.WbSunny
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.viewmodel.compose.viewModel
import com.mn.enhance.model.BgBackdropMode
import com.mn.enhance.model.BrushStroke
import com.mn.enhance.model.StudioTab
import com.mn.enhance.model.TrendingFilter
import com.mn.enhance.ui.EnhanceUiState
import com.mn.enhance.ui.EnhanceViewModel
import kotlin.math.ceil
import kotlin.math.min
import kotlin.math.roundToInt

private val StudioBg = Color(0xFF090D16)
private val StudioCard = Color(0xFF131B2E)
private val StudioAccent = Color(0xFF38BDF8)
private val StudioPurple = Color(0xFFA855F7)
private val StudioGold = Color(0xFFFBBF24)
private val StudioEmerald = Color(0xFF10B981)
private val StudioCoral = Color(0xFFF43F5E)

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme(
                colorScheme = darkColorScheme(
                    primary = StudioAccent,
                    secondary = StudioPurple,
                    background = StudioBg,
                    surface = StudioCard
                )
            ) {
                MNEnhanceApp()
            }
        }
    }
}

@Composable
fun MNEnhanceApp(vm: EnhanceViewModel = viewModel()) {
    val state by vm.uiState.collectAsState()

    val photoPicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia()
    ) { uri ->
        if (uri != null) vm.loadImageFromUri(uri)
    }

    val legacyFilePicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.GetContent()
    ) { uri ->
        if (uri != null) vm.loadImageFromUri(uri)
    }

    fun pickPhoto() {
        runCatching {
            photoPicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
        }.onFailure {
            legacyFilePicker.launch("image/*")
        }
    }

    LaunchedEffect(state.statusMessage) {
        if (state.statusMessage != null) {
            kotlinx.coroutines.delay(4500L)
            vm.clearStatusMessage()
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(StudioBg)
            .statusBarsPadding()
            .navigationBarsPadding()
    ) {
        // Top Header Bar
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 12.dp, vertical = 8.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Box(
                modifier = Modifier
                    .size(38.dp)
                    .clip(RoundedCornerShape(12.dp))
                    .background(Brush.linearGradient(listOf(StudioAccent, StudioPurple))),
                contentAlignment = Alignment.Center
            ) {
                Icon(
                    imageVector = Icons.Rounded.AutoAwesome,
                    contentDescription = "MN Enhance",
                    tint = Color.White,
                    modifier = Modifier.size(21.dp)
                )
            }
            Spacer(Modifier.width(8.dp))
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    "MN Enhance",
                    color = Color.White,
                    fontSize = 17.sp,
                    fontWeight = FontWeight.Bold
                )
                Text(
                    "AI HD • Face Restore • Colorize • Edit",
                    color = Color(0xFF94A3B8),
                    fontSize = 10.5.sp,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }

            IconButton(onClick = { vm.setSecurityDialog(true) }, modifier = Modifier.size(34.dp)) {
                Icon(
                    imageVector = Icons.Rounded.VerifiedUser,
                    contentDescription = "Security Info",
                    tint = StudioEmerald,
                    modifier = Modifier.size(20.dp)
                )
            }

            IconButton(onClick = { legacyFilePicker.launch("image/*") }, modifier = Modifier.size(34.dp)) {
                Icon(
                    imageVector = Icons.Rounded.FolderOpen,
                    contentDescription = "Browse Files",
                    tint = StudioGold,
                    modifier = Modifier.size(20.dp)
                )
            }

            IconButton(onClick = { pickPhoto() }, modifier = Modifier.size(34.dp)) {
                Icon(
                    imageVector = Icons.Rounded.AddPhotoAlternate,
                    contentDescription = "Open Gallery",
                    tint = StudioAccent,
                    modifier = Modifier.size(20.dp)
                )
            }

            Spacer(Modifier.width(4.dp))

            FilledTonalButton(
                onClick = { vm.saveEnhancedPhotoToGallery() },
                enabled = state.previewBitmap != null && !state.isProcessing,
                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                colors = ButtonDefaults.filledTonalButtonColors(
                    containerColor = StudioEmerald.copy(alpha = 0.22f),
                    contentColor = Color(0xFF6EE7B7)
                )
            ) {
                Icon(Icons.Rounded.SaveAlt, contentDescription = "Save", modifier = Modifier.size(15.dp))
                Spacer(Modifier.width(4.dp))
                Text("Save", fontSize = 11.5.sp, fontWeight = FontWeight.Bold)
            }
        }

        // Toast / Status Banner
        if (state.statusMessage != null) {
            Surface(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 12.dp, vertical = 2.dp),
                shape = RoundedCornerShape(10.dp),
                color = Color(0xFF1E293B)
            ) {
                Text(
                    text = state.statusMessage!!,
                    color = Color(0xFFE2E8F0),
                    fontSize = 11.sp,
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 5.dp),
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis
                )
            }
        }

        // Quick Action Ribbon when photo is loaded (1-Tap Auto Enhance + BG Remove + Object Select)
        if (state.originalBitmap != null) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState())
                    .padding(horizontal = 12.dp, vertical = 4.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                QuickActionPill(
                    icon = Icons.Rounded.AutoAwesome,
                    label = "AI Enhance",
                    active = state.aiApplied,
                    color = StudioAccent,
                    onClick = { vm.runAiEnhance() }
                )
                QuickActionPill(
                    icon = Icons.Rounded.Face,
                    label = "Face Restore",
                    active = false,
                    color = Color(0xFFF472B6),
                    onClick = { vm.runAiFaceRestore() }
                )
                QuickActionPill(
                    icon = Icons.Rounded.Palette,
                    label = "Colorize",
                    active = false,
                    color = StudioEmerald,
                    onClick = { vm.runAiColorize() }
                )
                QuickActionPill(
                    icon = Icons.Rounded.AutoFixHigh,
                    label = "Quick Fix",
                    active = state.params.enhanceLevel > 0.5f,
                    color = StudioAccent,
                    onClick = { vm.applyAutoEnhanceOneTap() }
                )
                QuickActionPill(
                    icon = Icons.Rounded.ColorLens,
                    label = "Color Fix",
                    active = state.params.colorFixEnabled,
                    color = StudioGold,
                    onClick = { vm.toggleColorFix(!state.params.colorFixEnabled) }
                )
                QuickActionPill(
                    icon = Icons.Rounded.LayersClear,
                    label = "Remove BG",
                    active = state.params.bgBackdrop == BgBackdropMode.TRANSPARENT,
                    color = StudioPurple,
                    onClick = {
                        val next = if (state.params.bgBackdrop == BgBackdropMode.TRANSPARENT) {
                            BgBackdropMode.NONE
                        } else {
                            BgBackdropMode.TRANSPARENT
                        }
                        vm.setBgBackdrop(next)
                    }
                )
                QuickActionPill(
                    icon = Icons.Rounded.TouchApp,
                    label = if (state.isObjectSelectMode) "Selecting Object..." else "Select Object",
                    active = state.isObjectSelectMode,
                    color = StudioCoral,
                    onClick = {
                        vm.selectTab(StudioTab.OBJECT_REMOVE)
                        vm.toggleObjectSelectMode(!state.isObjectSelectMode)
                    }
                )
                QuickActionPill(
                    icon = Icons.Rounded.BlurOn,
                    label = "BG Blur",
                    active = state.params.bgBlurLevel > 0.1f && state.params.bgBackdrop == BgBackdropMode.BLUR,
                    color = StudioGold,
                    onClick = {
                        if (state.params.bgBlurLevel > 0.1f) {
                            vm.setBgBackdrop(BgBackdropMode.NONE)
                        } else {
                            vm.setBgBackdrop(BgBackdropMode.BLUR)
                        }
                    }
                )
                QuickActionPill(
                    icon = Icons.Rounded.Refresh,
                    label = "Reset",
                    active = false,
                    color = Color(0xFF94A3B8),
                    onClick = { vm.resetAllEdits() }
                )
            }
        }

        // Main Interactive Photo Canvas (Split Compare OR Finger Brush Object Selection)
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .weight(1f)
                .padding(horizontal = 12.dp, vertical = 4.dp)
                .clip(RoundedCornerShape(18.dp))
                .background(Color(0xFF0F172A))
                .border(
                    width = if (state.isObjectSelectMode) 2.dp else 1.dp,
                    color = if (state.isObjectSelectMode) StudioCoral else Color(0xFF1E293B),
                    shape = RoundedCornerShape(18.dp)
                ),
            contentAlignment = Alignment.Center
        ) {
            if (state.originalBitmap == null || state.previewBitmap == null) {
                EmptyStudioPrompt(
                    onPickGallery = { pickPhoto() },
                    onPickFiles = { legacyFilePicker.launch("image/*") }
                )
            } else {
                InteractivePhotoCanvas(
                    before = state.beforeBitmap ?: state.originalBitmap!!,
                    after = state.previewBitmap!!,
                    isTransparentBg = state.params.bgBackdrop == BgBackdropMode.TRANSPARENT,
                    isVector = state.params.vectorEnabled,
                    isObjectSelectMode = state.isObjectSelectMode,
                    brushSizeNorm = state.brushSizeNorm,
                    pendingStrokes = state.pendingStrokes,
                    onStrokeComplete = { pts -> vm.addPendingStroke(pts) }
                )
            }

            if (state.aiStage != null) {
                AiProgressCard(
                    stage = state.aiStage!!,
                    progress = state.aiProgress,
                    onCancel = { vm.cancelAiJob() },
                    modifier = Modifier.align(Alignment.Center)
                )
            } else if (state.isProcessing || state.isAnalyzingAi) {
                Box(
                    modifier = Modifier
                        .align(Alignment.TopCenter)
                        .padding(top = 12.dp)
                        .clip(RoundedCornerShape(20.dp))
                        .background(Color(0xCC090D16))
                        .padding(horizontal = 14.dp, vertical = 7.dp)
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        CircularProgressIndicator(
                            modifier = Modifier.size(15.dp),
                            strokeWidth = 2.dp,
                            color = StudioAccent
                        )
                        Spacer(Modifier.width(8.dp))
                        Text(
                            text = if (state.isAnalyzingAi) "Scanning face & subject..." else "Processing...",
                            color = Color.White,
                            fontSize = 12.sp
                        )
                    }
                }
            }
        }

        // Studio Dock
        if (state.originalBitmap != null) {
            StudioControlDock(state = state, vm = vm)
        }
    }

    if (state.showSecurityDialog) {
        AlertDialog(
            onDismissRequest = { vm.setSecurityDialog(false) },
            containerColor = StudioCard,
            icon = { Icon(Icons.Rounded.Lock, contentDescription = null, tint = StudioEmerald) },
            title = { Text("MN Enhance Privacy Shield", color = Color.White, fontWeight = FontWeight.Bold) },
            text = {
                Text(
                    "• 100% On-Device AI: Real-ESRGAN (HD), GFPGAN (Face Restore), DDColor (Colorize), ML Kit.\n" +
                        "• Internet is used only once to download each AI model. Your photos never leave your phone.\n" +
                        "• ZERO ads, trackers, or analytics.\n" +
                        "• Also: Manual Edit, BG Remove/Blur, Object Removal & Vector .SVG Export.",
                    color = Color(0xFFCBD5E1),
                    fontSize = 13.sp
                )
            },
            confirmButton = {
                TextButton(onClick = { vm.setSecurityDialog(false) }) {
                    Text("Got it", color = StudioAccent)
                }
            }
        )
    }
}

@Composable
private fun QuickActionPill(
    icon: ImageVector,
    label: String,
    active: Boolean,
    color: Color,
    onClick: () -> Unit
) {
    Surface(
        modifier = Modifier
            .clip(RoundedCornerShape(20.dp))
            .clickable { onClick() },
        shape = RoundedCornerShape(20.dp),
        color = if (active) color.copy(alpha = 0.24f) else Color(0xFF131B2E),
        border = androidx.compose.foundation.BorderStroke(
            1.dp,
            if (active) color else Color(0xFF1E293B)
        )
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Icon(icon, contentDescription = label, tint = if (active) Color.White else color, modifier = Modifier.size(15.dp))
            Spacer(Modifier.width(5.dp))
            Text(
                label,
                color = if (active) Color.White else Color(0xFFE2E8F0),
                fontSize = 11.sp,
                fontWeight = if (active) FontWeight.Bold else FontWeight.Medium
            )
        }
    }
}

@Composable
private fun EmptyStudioPrompt(
    onPickGallery: () -> Unit,
    onPickFiles: () -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .clickable { onPickGallery() }
            .padding(24.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center
    ) {
        Box(
            modifier = Modifier
                .size(84.dp)
                .clip(CircleShape)
                .background(Brush.radialGradient(listOf(StudioAccent.copy(0.28f), StudioPurple.copy(0.15f)))),
            contentAlignment = Alignment.Center
        ) {
            Icon(
                imageVector = Icons.Rounded.AddPhotoAlternate,
                contentDescription = "Select Image",
                tint = StudioAccent,
                modifier = Modifier.size(40.dp)
            )
        }
        Spacer(Modifier.height(16.dp))
        Text(
            "Select a Photo to Enhance",
            color = Color.White,
            fontSize = 19.sp,
            fontWeight = FontWeight.Bold
        )
        Spacer(Modifier.height(6.dp))
        Text(
            "Auto Enhance • Manual Edit • Remove BG • Background Blur • Erase Objects • Filters • Vector SVG",
            color = Color(0xFF94A3B8),
            fontSize = 12.sp,
            textAlign = TextAlign.Center
        )
        Spacer(Modifier.height(20.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            Button(
                onClick = onPickGallery,
                shape = RoundedCornerShape(14.dp),
                colors = ButtonDefaults.buttonColors(
                    containerColor = StudioAccent,
                    contentColor = Color(0xFF06121E)
                )
            ) {
                Icon(Icons.Rounded.AddPhotoAlternate, contentDescription = null, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(6.dp))
                Text("Gallery Picker", fontWeight = FontWeight.Bold)
            }
            OutlinedButton(
                onClick = onPickFiles,
                shape = RoundedCornerShape(14.dp)
            ) {
                Icon(Icons.Rounded.FolderOpen, contentDescription = null, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(6.dp))
                Text("File Browser")
            }
        }
    }
}

@Composable
private fun InteractivePhotoCanvas(
    before: Bitmap,
    after: Bitmap,
    isTransparentBg: Boolean,
    isVector: Boolean,
    isObjectSelectMode: Boolean,
    brushSizeNorm: Float,
    pendingStrokes: List<BrushStroke>,
    onStrokeComplete: (List<Pair<Float, Float>>) -> Unit
) {
    var splitFraction by remember { mutableFloatStateOf(0.55f) }
    var holdBefore by remember { mutableStateOf(false) }
    var boxSize by remember { mutableStateOf(IntSize(1, 1)) }
    val activeDragPoints = remember { mutableStateListOf<Pair<Float, Float>>() }

    val beforeImg = remember(before) { before.asImageBitmap() }
    val afterImg = remember(after) { after.asImageBitmap() }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .onSizeChanged { boxSize = it }
            .pointerInput(isObjectSelectMode, after.width, after.height) {
                if (isObjectSelectMode) {
                    detectDragGestures(
                        onDragStart = { offset ->
                            activeDragPoints.clear()
                            toNormImageCoord(offset, boxSize, after.width, after.height)?.let {
                                activeDragPoints.add(it)
                            }
                        },
                        onDrag = { change, _ ->
                            change.consume()
                            toNormImageCoord(change.position, boxSize, after.width, after.height)?.let {
                                activeDragPoints.add(it)
                            }
                        },
                        onDragEnd = {
                            if (activeDragPoints.isNotEmpty()) {
                                onStrokeComplete(activeDragPoints.toList())
                                activeDragPoints.clear()
                            }
                        },
                        onDragCancel = {
                            activeDragPoints.clear()
                        }
                    )
                } else {
                    detectHorizontalDragGestures { change, dragAmount ->
                        change.consume()
                        val w = maxOf(1, boxSize.width).toFloat()
                        splitFraction = (splitFraction + dragAmount / w).coerceIn(0.05f, 0.95f)
                    }
                }
            }
    ) {
        // Checkerboard backdrop for transparent PNG preview
        if (isTransparentBg) {
            Canvas(modifier = Modifier.fillMaxSize()) {
                val cell = 22f
                val cols = ceil(size.width / cell).toInt()
                val rows = ceil(size.height / cell).toInt()
                for (r in 0 until rows) {
                    for (c in 0 until cols) {
                        val color = if ((r + c) % 2 == 0) Color(0xFF1E293B) else Color(0xFF334155)
                        drawRect(color, topLeft = Offset(c * cell, r * cell), size = Size(cell, cell))
                    }
                }
            }
        }

        // Main After / Current Photo
        Image(
            bitmap = if (!isObjectSelectMode && holdBefore) beforeImg else afterImg,
            contentDescription = "Enhanced Preview",
            contentScale = ContentScale.Fit,
            modifier = Modifier.fillMaxSize()
        )

        // Split Before/After Overlay (when NOT painting object selection)
        if (!isObjectSelectMode && !holdBefore && !isTransparentBg) {
            Canvas(
                modifier = Modifier
                    .fillMaxSize()
                    .clipToBounds()
            ) {
                val splitX = size.width * splitFraction
                clipRect(left = 0f, top = 0f, right = splitX, bottom = size.height) {
                    val imgW = beforeImg.width.toFloat()
                    val imgH = beforeImg.height.toFloat()
                    val scale = minOf(size.width / imgW, size.height / imgH)
                    val drawW = (imgW * scale).roundToInt()
                    val drawH = (imgH * scale).roundToInt()
                    val left = ((size.width - drawW) / 2f).roundToInt()
                    val top = ((size.height - drawH) / 2f).roundToInt()
                    drawImage(
                        image = beforeImg,
                        dstOffset = IntOffset(left, top),
                        dstSize = IntSize(drawW, drawH)
                    )
                }
                drawLine(
                    color = Color.White.copy(alpha = 0.85f),
                    start = Offset(splitX, 0f),
                    end = Offset(splitX, size.height),
                    strokeWidth = 3f
                )
                drawCircle(
                    color = StudioAccent,
                    radius = 16f,
                    center = Offset(splitX, size.height / 2f)
                )
            }
        }

        // Finger Brush Selection Overlay (when in Object Selection mode)
        if (isObjectSelectMode && (pendingStrokes.isNotEmpty() || activeDragPoints.isNotEmpty())) {
            Canvas(modifier = Modifier.fillMaxSize()) {
                val imgW = afterImg.width.toFloat()
                val imgH = afterImg.height.toFloat()
                val scale = min(size.width / imgW, size.height / imgH)
                val drawW = imgW * scale
                val drawH = imgH * scale
                val left = (size.width - drawW) / 2f
                val top = (size.height - drawH) / 2f
                val minDraw = min(drawW, drawH)

                fun drawNormStroke(pts: List<Pair<Float, Float>>, radiusNorm: Float) {
                    if (pts.isEmpty()) return
                    val strokePx = maxOf(10f, radiusNorm * minDraw * 2f)
                    if (pts.size == 1) {
                        val p = pts.first()
                        drawCircle(
                            color = StudioCoral.copy(alpha = 0.58f),
                            radius = strokePx / 2f,
                            center = Offset(left + p.first * drawW, top + p.second * drawH)
                        )
                        return
                    }
                    val path = Path()
                    pts.forEachIndexed { idx, p ->
                        val x = left + p.first * drawW
                        val y = top + p.second * drawH
                        if (idx == 0) path.moveTo(x, y) else path.lineTo(x, y)
                    }
                    drawPath(
                        path = path,
                        color = StudioCoral.copy(alpha = 0.58f),
                        style = Stroke(width = strokePx, cap = StrokeCap.Round, join = StrokeJoin.Round)
                    )
                }

                for (s in pendingStrokes) drawNormStroke(s.points, s.radiusNorm)
                if (activeDragPoints.isNotEmpty()) drawNormStroke(activeDragPoints, brushSizeNorm)
            }
        }

        // Top Overlay Status Badges
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .align(Alignment.TopCenter)
                .padding(10.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Surface(color = Color(0xBB090D16), shape = RoundedCornerShape(8.dp)) {
                Text(
                    text = if (isObjectSelectMode) "DRAW OVER OBJECT TO REMOVE" else if (isTransparentBg) "TRANSPARENT PNG" else "BEFORE",
                    color = if (isObjectSelectMode) StudioCoral else Color(0xFFCBD5E1),
                    fontSize = 10.sp,
                    fontWeight = FontWeight.Bold,
                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp)
                )
            }

            if (!isObjectSelectMode) {
                Surface(
                    color = Color(0xBB090D16),
                    shape = RoundedCornerShape(8.dp),
                    modifier = Modifier.clickable { holdBefore = !holdBefore }
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Icon(Icons.Rounded.Compare, contentDescription = "Compare", tint = StudioAccent, modifier = Modifier.size(14.dp))
                        Spacer(Modifier.width(4.dp))
                        Text(
                            text = if (holdBefore) "ORIGINAL" else if (isVector) "VECTOR SVG" else "AFTER",
                            color = StudioAccent,
                            fontSize = 10.sp,
                            fontWeight = FontWeight.Bold
                        )
                    }
                }
            }
        }
    }
}

private fun toNormImageCoord(
    touch: Offset,
    boxSize: IntSize,
    imgW: Int,
    imgH: Int
): Pair<Float, Float>? {
    if (boxSize.width <= 0 || boxSize.height <= 0 || imgW <= 0 || imgH <= 0) return null
    val bw = boxSize.width.toFloat()
    val bh = boxSize.height.toFloat()
    val scale = min(bw / imgW.toFloat(), bh / imgH.toFloat())
    val drawW = imgW * scale
    val drawH = imgH * scale
    val left = (bw - drawW) / 2f
    val top = (bh - drawH) / 2f
    val nx = ((touch.x - left) / drawW).coerceIn(0f, 1f)
    val ny = ((touch.y - top) / drawH).coerceIn(0f, 1f)
    return nx to ny
}

@Composable
private fun StudioControlDock(state: EnhanceUiState, vm: EnhanceViewModel) {
    Surface(
        modifier = Modifier.fillMaxWidth(),
        color = StudioCard,
        shape = RoundedCornerShape(topStart = 22.dp, topEnd = 22.dp)
    ) {
        Column(modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp)) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                StudioTabButton(StudioTab.AI_FIX, Icons.Rounded.AutoAwesome, state.activeTab == StudioTab.AI_FIX) {
                    vm.selectTab(StudioTab.AI_FIX)
                }
                StudioTabButton(StudioTab.MANUAL, Icons.Rounded.Tune, state.activeTab == StudioTab.MANUAL) {
                    vm.selectTab(StudioTab.MANUAL)
                }
                StudioTabButton(StudioTab.OBJECT_REMOVE, Icons.Rounded.CleaningServices, state.activeTab == StudioTab.OBJECT_REMOVE) {
                    vm.selectTab(StudioTab.OBJECT_REMOVE)
                }
                StudioTabButton(StudioTab.FILTERS, Icons.Rounded.FilterVintage, state.activeTab == StudioTab.FILTERS) {
                    vm.selectTab(StudioTab.FILTERS)
                }
                StudioTabButton(StudioTab.VECTOR, Icons.Rounded.Draw, state.activeTab == StudioTab.VECTOR) {
                    vm.selectTab(StudioTab.VECTOR)
                }
            }

            Spacer(Modifier.height(8.dp))

            when (state.activeTab) {
                StudioTab.AI_FIX -> AiAndBgPanel(state, vm)
                StudioTab.MANUAL -> ManualEditPanel(state, vm)
                StudioTab.OBJECT_REMOVE -> ObjectRemovePanel(state, vm)
                StudioTab.FILTERS -> TrendingFiltersPanel(state, vm)
                StudioTab.VECTOR -> VectorSvgPanel(state, vm)
            }
        }
    }
}

@Composable
private fun StudioTabButton(
    tab: StudioTab,
    icon: ImageVector,
    selected: Boolean,
    onClick: () -> Unit
) {
    val bg = if (selected) StudioAccent.copy(alpha = 0.22f) else Color(0xFF0F172A)
    val tint = if (selected) StudioAccent else Color(0xFF94A3B8)
    Surface(
        modifier = Modifier
            .clip(RoundedCornerShape(11.dp))
            .clickable { onClick() },
        color = bg,
        shape = RoundedCornerShape(11.dp)
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 11.dp, vertical = 7.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Icon(icon, contentDescription = tab.title, tint = tint, modifier = Modifier.size(15.dp))
            Spacer(Modifier.width(5.dp))
            Text(
                tab.title,
                color = tint,
                fontSize = 11.5.sp,
                fontWeight = if (selected) FontWeight.Bold else FontWeight.Medium
            )
        }
    }
}

@Composable
private fun AiAndBgPanel(state: EnhanceUiState, vm: EnhanceViewModel) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .height(250.dp)
            .verticalScroll(rememberScrollState())
    ) {
        val aiBusy = state.aiStage != null
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            AiActionButton("AI Enhance", Icons.Rounded.AutoAwesome, StudioAccent, !aiBusy, Modifier.weight(1.2f)) {
                vm.runAiEnhance()
            }
            AiActionButton("Face", Icons.Rounded.Face, Color(0xFFF472B6), !aiBusy, Modifier.weight(1f)) {
                vm.runAiFaceRestore()
            }
            AiActionButton("Colorize", Icons.Rounded.Palette, StudioEmerald, !aiBusy, Modifier.weight(1f)) {
                vm.runAiColorize()
            }
        }
        Text(
            "AI runs on your phone. First use downloads the model once.",
            color = Color(0xFF64748B),
            fontSize = 10.sp,
            modifier = Modifier.padding(top = 4.dp, bottom = 6.dp)
        )

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Button(
                onClick = { vm.applyAutoEnhanceOneTap() },
                modifier = Modifier.weight(1f),
                shape = RoundedCornerShape(12.dp),
                colors = ButtonDefaults.buttonColors(
                    containerColor = StudioAccent,
                    contentColor = Color(0xFF06121E)
                )
            ) {
                Icon(Icons.Rounded.AutoFixHigh, contentDescription = null, modifier = Modifier.size(16.dp))
                Spacer(Modifier.width(6.dp))
                Text("Quick Fix", fontSize = 12.sp, fontWeight = FontWeight.Bold)
            }

            Surface(
                modifier = Modifier
                    .clip(RoundedCornerShape(12.dp))
                    .clickable { vm.toggleColorFix(!state.params.colorFixEnabled) },
                color = if (state.params.colorFixEnabled) StudioGold.copy(0.22f) else Color(0xFF0F172A),
                border = androidx.compose.foundation.BorderStroke(
                    1.dp,
                    if (state.params.colorFixEnabled) StudioGold else Color(0xFF1E293B)
                ),
                shape = RoundedCornerShape(12.dp)
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 9.dp, vertical = 10.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Icon(
                        Icons.Rounded.ColorLens,
                        contentDescription = null,
                        tint = if (state.params.colorFixEnabled) StudioGold else Color(0xFF94A3B8),
                        modifier = Modifier.size(15.dp)
                    )
                    Spacer(Modifier.width(4.dp))
                    Text(
                        "Color Fix",
                        color = if (state.params.colorFixEnabled) StudioGold else Color(0xFF94A3B8),
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold
                    )
                }
            }

            Surface(
                modifier = Modifier
                    .clip(RoundedCornerShape(12.dp))
                    .clickable { vm.toggleHdUpscaleSave(!state.params.hdUpscaleSave) },
                color = if (state.params.hdUpscaleSave) StudioEmerald.copy(0.24f) else Color(0xFF0F172A),
                border = androidx.compose.foundation.BorderStroke(
                    1.dp,
                    if (state.params.hdUpscaleSave) StudioEmerald else Color(0xFF1E293B)
                ),
                shape = RoundedCornerShape(12.dp)
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 9.dp, vertical = 10.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Icon(
                        Icons.Rounded.HighQuality,
                        contentDescription = null,
                        tint = if (state.params.hdUpscaleSave) Color(0xFF6EE7B7) else Color(0xFF94A3B8),
                        modifier = Modifier.size(15.dp)
                    )
                    Spacer(Modifier.width(4.dp))
                    Text(
                        "2x HD",
                        color = if (state.params.hdUpscaleSave) Color(0xFF6EE7B7) else Color(0xFF94A3B8),
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold
                    )
                }
            }
        }

        Spacer(Modifier.height(8.dp))
        Text("Background Mode (Blur / Remove / Backdrop)", color = Color(0xFFCBD5E1), fontSize = 11.sp, fontWeight = FontWeight.SemiBold)
        Spacer(Modifier.height(5.dp))
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            BgBackdropMode.entries.forEach { mode ->
                val selected = state.params.bgBackdrop == mode
                Surface(
                    modifier = Modifier
                        .clip(RoundedCornerShape(10.dp))
                        .clickable { vm.setBgBackdrop(mode) },
                    color = if (selected) StudioPurple.copy(0.32f) else Color(0xFF0F172A),
                    border = androidx.compose.foundation.BorderStroke(1.dp, if (selected) StudioPurple else Color(0xFF1E293B)),
                    shape = RoundedCornerShape(10.dp)
                ) {
                    Text(
                        mode.label,
                        color = if (selected) Color.White else Color(0xFF94A3B8),
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold,
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp)
                    )
                }
            }
        }

        Spacer(Modifier.height(6.dp))

        FeatureSlider("Face Enhance (Eyes & Natural Skin)", Icons.Rounded.FaceRetouchingNatural, state.params.faceCleanLevel, Color(0xFFF472B6)) {
            vm.setFaceCleanLevel(it)
        }
        FeatureSlider("Background Enhance (Unblur & Detail)", Icons.Rounded.HighQuality, state.params.bgEnhanceLevel, StudioPurple) {
            vm.setBgEnhanceLevel(it)
        }
        FeatureSlider("Auto Enhance & Color Balance", Icons.Rounded.AutoAwesome, state.params.enhanceLevel, StudioAccent) {
            vm.setEnhanceLevel(it)
        }
        FeatureSlider("Denoise & JPEG Deblock", Icons.Rounded.AutoFixNormal, state.params.fixFlaws, StudioGold) {
            vm.setFixFlaws(it)
        }
        FeatureSlider("Detail Sharpen", Icons.Rounded.Tune, state.params.sharpenLevel, StudioEmerald) {
            vm.setSharpenLevel(it)
        }
        FeatureSlider("Background Blur Amount", Icons.Rounded.BlurOn, state.params.bgBlurLevel, StudioPurple) {
            vm.setBgBlurLevel(it)
        }
    }
}

@Composable
private fun ManualEditPanel(state: EnhanceUiState, vm: EnhanceViewModel) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .height(210.dp)
            .verticalScroll(rememberScrollState())
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            OutlinedButton(
                onClick = { vm.rotate90() },
                modifier = Modifier.weight(1f),
                shape = RoundedCornerShape(10.dp)
            ) {
                Icon(Icons.Rounded.RotateRight, contentDescription = "Rotate 90", modifier = Modifier.size(16.dp))
                Spacer(Modifier.width(5.dp))
                Text("Rotate 90°", fontSize = 11.5.sp)
            }
            OutlinedButton(
                onClick = { vm.flipHorizontal() },
                modifier = Modifier.weight(1f),
                shape = RoundedCornerShape(10.dp)
            ) {
                Icon(Icons.Rounded.Flip, contentDescription = "Flip", modifier = Modifier.size(16.dp))
                Spacer(Modifier.width(5.dp))
                Text("Flip Mirror", fontSize = 11.5.sp)
            }
        }

        Spacer(Modifier.height(6.dp))
        BipolarSlider("Brightness", Icons.Rounded.Brightness6, state.params.brightness, StudioGold) { vm.setBrightness(it) }
        BipolarSlider("Contrast", Icons.Rounded.Contrast, state.params.contrast, StudioAccent) { vm.setContrast(it) }
        BipolarSlider("Exposure", Icons.Rounded.Exposure, state.params.exposure, Color(0xFF34D399)) { vm.setExposure(it) }
        BipolarSlider("Saturation", Icons.Rounded.ColorLens, state.params.saturation, Color(0xFFF472B6)) { vm.setSaturation(it) }
        BipolarSlider("Warmth", Icons.Rounded.WbSunny, state.params.warmth, Color(0xFFFB923C)) { vm.setWarmth(it) }
        BipolarSlider("Shadows / Highlights", Icons.Rounded.Tune, state.params.shadowsHighlights, StudioPurple) { vm.setShadowsHighlights(it) }
        FeatureSlider("Manual Sharpen", Icons.Rounded.HighQuality, state.params.sharpenLevel, StudioEmerald) { vm.setSharpenLevel(it) }
    }
}

@Composable
private fun ObjectRemovePanel(state: EnhanceUiState, vm: EnhanceViewModel) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .height(210.dp)
            .verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(12.dp))
                .background(Color(0xFF0F172A))
                .padding(horizontal = 12.dp, vertical = 8.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Icon(Icons.Rounded.TouchApp, contentDescription = null, tint = StudioCoral)
            Spacer(Modifier.width(8.dp))
            Column(modifier = Modifier.weight(1f)) {
                Text("Object Selection Mode", color = Color.White, fontSize = 13.sp, fontWeight = FontWeight.Bold)
                Text(
                    if (state.isObjectSelectMode) "Paint with finger over any unwanted object" else "Turn ON to select object on photo",
                    color = Color(0xFF94A3B8),
                    fontSize = 11.sp
                )
            }
            Switch(
                checked = state.isObjectSelectMode,
                onCheckedChange = { vm.toggleObjectSelectMode(it) },
                colors = SwitchDefaults.colors(checkedThumbColor = Color.White, checkedTrackColor = StudioCoral)
            )
        }

        FeatureSlider(
            label = "Selection Brush Size",
            icon = Icons.Rounded.Brush,
            value = ((state.brushSizeNorm - 0.015f) / 0.105f).coerceIn(0f, 1f),
            tint = StudioCoral,
            onValueChange = { vm.setBrushSizeNorm(0.015f + it * 0.105f) }
        )

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            OutlinedButton(
                onClick = { vm.undoPendingStroke() },
                enabled = state.pendingStrokes.isNotEmpty() || state.params.appliedEraseStrokes.isNotEmpty(),
                shape = RoundedCornerShape(10.dp)
            ) {
                Icon(Icons.Rounded.Undo, contentDescription = "Undo", modifier = Modifier.size(16.dp))
                Spacer(Modifier.width(4.dp))
                Text("Undo", fontSize = 11.5.sp)
            }

            OutlinedButton(
                onClick = { vm.clearObjectSelection() },
                enabled = state.pendingStrokes.isNotEmpty(),
                shape = RoundedCornerShape(10.dp)
            ) {
                Text("Clear", fontSize = 11.5.sp)
            }

            Button(
                onClick = { vm.removeSelectedObject() },
                enabled = state.pendingStrokes.isNotEmpty() && !state.isProcessing,
                modifier = Modifier.weight(1f),
                shape = RoundedCornerShape(12.dp),
                colors = ButtonDefaults.buttonColors(containerColor = StudioCoral, contentColor = Color.White)
            ) {
                Icon(Icons.Rounded.CleaningServices, contentDescription = null, modifier = Modifier.size(16.dp))
                Spacer(Modifier.width(5.dp))
                Text("Erase Object (${state.pendingStrokes.size})", fontSize = 11.5.sp, fontWeight = FontWeight.Bold)
            }
        }
    }
}

@Composable
private fun FeatureSlider(
    label: String,
    icon: ImageVector,
    value: Float,
    tint: Color,
    onValueChange: (Float) -> Unit
) {
    Column(modifier = Modifier.fillMaxWidth()) {
        Row(modifier = Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Icon(icon, contentDescription = null, tint = tint, modifier = Modifier.size(15.dp))
            Spacer(Modifier.width(6.dp))
            Text(label, color = Color(0xFFE2E8F0), fontSize = 11.5.sp, modifier = Modifier.weight(1f))
            Text("${(value * 100).roundToInt()}%", color = tint, fontSize = 11.sp, fontWeight = FontWeight.Bold)
        }
        Slider(
            value = value,
            onValueChange = onValueChange,
            valueRange = 0f..1f,
            colors = SliderDefaults.colors(
                thumbColor = tint,
                activeTrackColor = tint,
                inactiveTrackColor = Color(0xFF1E293B)
            ),
            modifier = Modifier.height(26.dp)
        )
    }
}

@Composable
private fun BipolarSlider(
    label: String,
    icon: ImageVector,
    value: Float,
    tint: Color,
    onValueChange: (Float) -> Unit
) {
    Column(modifier = Modifier.fillMaxWidth()) {
        Row(modifier = Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Icon(icon, contentDescription = null, tint = tint, modifier = Modifier.size(15.dp))
            Spacer(Modifier.width(6.dp))
            Text(label, color = Color(0xFFE2E8F0), fontSize = 11.5.sp, modifier = Modifier.weight(1f))
            val pct = (value * 100).roundToInt()
            Text(if (pct > 0) "+$pct" else "$pct", color = tint, fontSize = 11.sp, fontWeight = FontWeight.Bold)
        }
        Slider(
            value = value,
            onValueChange = onValueChange,
            valueRange = -1f..1f,
            colors = SliderDefaults.colors(
                thumbColor = tint,
                activeTrackColor = tint,
                inactiveTrackColor = Color(0xFF1E293B)
            ),
            modifier = Modifier.height(26.dp)
        )
    }
}

@Composable
private fun TrendingFiltersPanel(state: EnhanceUiState, vm: EnhanceViewModel) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .height(210.dp)
    ) {
        Text("Trending Studio Presets", color = Color(0xFFE2E8F0), fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
        Spacer(Modifier.height(8.dp))
        LazyRow(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            items(TrendingFilter.entries) { filter ->
                val selected = state.params.filter == filter
                val accent = Color(filter.accentColor)
                Column(
                    horizontalAlignment = Alignment.CenterHorizontally,
                    modifier = Modifier
                        .width(86.dp)
                        .clip(RoundedCornerShape(14.dp))
                        .background(if (selected) accent.copy(0.22f) else Color(0xFF0F172A))
                        .border(
                            width = if (selected) 1.5.dp else 1.dp,
                            color = if (selected) accent else Color(0xFF1E293B),
                            shape = RoundedCornerShape(14.dp)
                        )
                        .clickable { vm.setFilter(filter) }
                        .padding(vertical = 10.dp, horizontal = 6.dp)
                ) {
                    Box(
                        modifier = Modifier
                            .size(34.dp)
                            .clip(CircleShape)
                            .background(Brush.linearGradient(listOf(accent, accent.copy(alpha = 0.35f)))),
                        contentAlignment = Alignment.Center
                    ) {
                        Icon(Icons.Rounded.ColorLens, contentDescription = filter.label, tint = Color.White, modifier = Modifier.size(18.dp))
                    }
                    Spacer(Modifier.height(6.dp))
                    Text(
                        text = filter.label,
                        color = if (selected) Color.White else Color(0xFF94A3B8),
                        fontSize = 11.sp,
                        fontWeight = if (selected) FontWeight.Bold else FontWeight.Medium,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
            }
        }
        Spacer(Modifier.height(14.dp))
        FeatureSlider("Filter Strength", Icons.Rounded.FilterVintage, state.params.filterIntensity, StudioAccent) {
            vm.setFilterIntensity(it)
        }
    }
}

@Composable
private fun VectorSvgPanel(state: EnhanceUiState, vm: EnhanceViewModel) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .height(210.dp)
            .verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(12.dp))
                .background(Color(0xFF0F172A))
                .padding(horizontal = 12.dp, vertical = 8.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Icon(Icons.Rounded.Draw, contentDescription = null, tint = StudioPurple)
            Spacer(Modifier.width(8.dp))
            Column(modifier = Modifier.weight(1f)) {
                Text("Convert Image to Vector SVG", color = Color.White, fontSize = 13.sp, fontWeight = FontWeight.Bold)
                Text(
                    if (state.vectorResult != null) {
                        "${state.vectorResult.pathCount} crisp vector paths • ${state.vectorResult.colorCount} palette tones"
                    } else {
                        "K-Means palette trace + clean polygon contours"
                    },
                    color = Color(0xFF94A3B8),
                    fontSize = 11.sp
                )
            }
            Switch(
                checked = state.params.vectorEnabled,
                onCheckedChange = { vm.toggleVectorMode(it) },
                colors = SwitchDefaults.colors(checkedThumbColor = Color.White, checkedTrackColor = StudioPurple)
            )
        }

        Text("Vector Color Detail", color = Color(0xFFCBD5E1), fontSize = 12.sp)
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            listOf(8, 12, 16, 24).forEach { count ->
                val selected = state.params.vectorColors == count && state.params.vectorEnabled
                Surface(
                    modifier = Modifier
                        .weight(1f)
                        .clip(RoundedCornerShape(10.dp))
                        .clickable { vm.setVectorColors(count) },
                    color = if (selected) StudioPurple.copy(0.28f) else Color(0xFF0F172A),
                    shape = RoundedCornerShape(10.dp)
                ) {
                    Text(
                        "$count Colors",
                        color = if (selected) Color.White else Color(0xFF94A3B8),
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold,
                        textAlign = TextAlign.Center,
                        modifier = Modifier.padding(vertical = 8.dp)
                    )
                }
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Button(
                onClick = { vm.exportTrueSvgFile() },
                enabled = !state.isProcessing,
                modifier = Modifier.weight(1f),
                shape = RoundedCornerShape(12.dp),
                colors = ButtonDefaults.buttonColors(containerColor = StudioPurple, contentColor = Color.White)
            ) {
                Icon(Icons.Rounded.Draw, contentDescription = null, modifier = Modifier.size(16.dp))
                Spacer(Modifier.width(6.dp))
                Text("Export .SVG File", fontSize = 12.sp, fontWeight = FontWeight.Bold)
            }
            OutlinedButton(
                onClick = { vm.saveEnhancedPhotoToGallery() },
                enabled = !state.isProcessing,
                shape = RoundedCornerShape(12.dp)
            ) {
                Icon(Icons.Rounded.SaveAlt, contentDescription = null, modifier = Modifier.size(16.dp))
                Spacer(Modifier.width(4.dp))
                Text("Save PNG", fontSize = 12.sp)
            }
        }
    }
}

@Composable
private fun AiActionButton(
    label: String,
    icon: ImageVector,
    color: Color,
    enabled: Boolean,
    modifier: Modifier = Modifier,
    onClick: () -> Unit
) {
    Button(
        onClick = onClick,
        enabled = enabled,
        modifier = modifier,
        shape = RoundedCornerShape(12.dp),
        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 10.dp),
        colors = ButtonDefaults.buttonColors(
            containerColor = color,
            contentColor = Color(0xFF06121E)
        )
    ) {
        Icon(icon, contentDescription = null, modifier = Modifier.size(16.dp))
        Spacer(Modifier.width(4.dp))
        Text(label, fontSize = 12.sp, fontWeight = FontWeight.Bold, maxLines = 1)
    }
}

@Composable
private fun AiProgressCard(
    stage: String,
    progress: Float,
    onCancel: () -> Unit,
    modifier: Modifier = Modifier
) {
    Surface(
        modifier = modifier
            .fillMaxWidth()
            .padding(horizontal = 28.dp),
        color = Color(0xEE0B1220),
        shape = RoundedCornerShape(18.dp),
        border = androidx.compose.foundation.BorderStroke(1.dp, StudioAccent.copy(alpha = 0.5f))
    ) {
        Column(
            modifier = Modifier.padding(16.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Icon(Icons.Rounded.AutoAwesome, contentDescription = null, tint = StudioAccent, modifier = Modifier.size(26.dp))
            Spacer(Modifier.height(8.dp))
            Text(
                stage,
                color = Color.White,
                fontSize = 13.sp,
                fontWeight = FontWeight.SemiBold,
                textAlign = TextAlign.Center
            )
            Spacer(Modifier.height(10.dp))
            LinearProgressIndicator(
                progress = { progress.coerceIn(0f, 1f) },
                modifier = Modifier
                    .fillMaxWidth()
                    .height(6.dp)
                    .clip(RoundedCornerShape(3.dp)),
                color = StudioAccent,
                trackColor = Color(0xFF1E293B)
            )
            Spacer(Modifier.height(4.dp))
            Text("${(progress * 100).roundToInt()}%", color = Color(0xFF94A3B8), fontSize = 11.sp)
            TextButton(onClick = onCancel) {
                Text("Cancel", color = StudioCoral)
            }
        }
    }
}
