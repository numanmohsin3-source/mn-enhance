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
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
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
import androidx.compose.material.icons.rounded.BlurOn
import androidx.compose.material.icons.rounded.ColorLens
import androidx.compose.material.icons.rounded.Compare
import androidx.compose.material.icons.rounded.Draw
import androidx.compose.material.icons.rounded.FaceRetouchingNatural
import androidx.compose.material.icons.rounded.FilterVintage
import androidx.compose.material.icons.rounded.HighQuality
import androidx.compose.material.icons.rounded.Lock
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.SaveAlt
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material.icons.rounded.VerifiedUser
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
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
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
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
import com.mn.enhance.model.StudioTab
import com.mn.enhance.model.TrendingFilter
import com.mn.enhance.ui.EnhanceUiState
import com.mn.enhance.ui.EnhanceViewModel
import kotlin.math.roundToInt

private val StudioBg = Color(0xFF090D16)
private val StudioCard = Color(0xFF131B2E)
private val StudioAccent = Color(0xFF38BDF8)
private val StudioPurple = Color(0xFFA855F7)
private val StudioGold = Color(0xFFFBBF24)
private val StudioEmerald = Color(0xFF10B981)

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

    fun pickPhoto() {
        photoPicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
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
                .padding(horizontal = 14.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Box(
                modifier = Modifier
                    .size(40.dp)
                    .clip(RoundedCornerShape(12.dp))
                    .background(Brush.linearGradient(listOf(StudioAccent, StudioPurple))),
                contentAlignment = Alignment.Center
            ) {
                Icon(
                    imageVector = Icons.Rounded.AutoAwesome,
                    contentDescription = "MN Enhance",
                    tint = Color.White,
                    modifier = Modifier.size(22.dp)
                )
            }
            Spacer(Modifier.width(10.dp))
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    "MN Enhance",
                    color = Color.White,
                    fontSize = 18.sp,
                    fontWeight = FontWeight.Bold
                )
                Text(
                    "Offline AI • Retouch • Bokeh • Vector SVG",
                    color = Color(0xFF94A3B8),
                    fontSize = 11.sp,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }

            IconButton(onClick = { vm.setSecurityDialog(true) }) {
                Icon(
                    imageVector = Icons.Rounded.VerifiedUser,
                    contentDescription = "Security Info",
                    tint = StudioEmerald
                )
            }

            IconButton(onClick = { pickPhoto() }) {
                Icon(
                    imageVector = Icons.Rounded.AddPhotoAlternate,
                    contentDescription = "Open Photo",
                    tint = StudioAccent
                )
            }

            FilledTonalButton(
                onClick = { vm.saveEnhancedPhotoToGallery() },
                enabled = state.previewBitmap != null && !state.isProcessing,
                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                colors = ButtonDefaults.filledTonalButtonColors(
                    containerColor = StudioEmerald.copy(alpha = 0.22f),
                    contentColor = Color(0xFF6EE7B7)
                )
            ) {
                Icon(
                    imageVector = Icons.Rounded.SaveAlt,
                    contentDescription = "Save",
                    modifier = Modifier.size(16.dp)
                )
                Spacer(Modifier.width(4.dp))
                Text("Save", fontSize = 12.sp, fontWeight = FontWeight.Bold)
            }
        }

        // Toast / Status Banner
        if (state.statusMessage != null) {
            Surface(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 14.dp, vertical = 2.dp),
                shape = RoundedCornerShape(10.dp),
                color = Color(0xFF1E293B)
            ) {
                Text(
                    text = state.statusMessage!!,
                    color = Color(0xFFE2E8F0),
                    fontSize = 11.sp,
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis
                )
            }
        }

        // Photo Viewport Canvas (Before / After Split Comparison)
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .weight(1f)
                .padding(horizontal = 12.dp, vertical = 6.dp)
                .clip(RoundedCornerShape(18.dp))
                .background(Color(0xFF0F172A))
                .border(1.dp, Color(0xFF1E293B), RoundedCornerShape(18.dp)),
            contentAlignment = Alignment.Center
        ) {
            if (state.originalBitmap == null || state.previewBitmap == null) {
                EmptyStudioPrompt(onPickPhoto = { pickPhoto() })
            } else {
                SplitCompareCanvas(
                    before = state.originalBitmap!!,
                    after = state.previewBitmap!!,
                    isVector = state.params.vectorEnabled
                )
            }

            if (state.isProcessing || state.isAnalyzingAi) {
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
                            text = if (state.isAnalyzingAi) "Scanning face & subject..." else "Enhancing...",
                            color = Color.White,
                            fontSize = 12.sp
                        )
                    }
                }
            }
        }

        // Editor Studio Controls Bottom Dock
        if (state.originalBitmap != null) {
            StudioControlDock(
                state = state,
                vm = vm
            )
        }
    }

    if (state.showSecurityDialog) {
        AlertDialog(
            onDismissRequest = { vm.setSecurityDialog(false) },
            containerColor = StudioCard,
            icon = {
                Icon(Icons.Rounded.Lock, contentDescription = null, tint = StudioEmerald)
            },
            title = {
                Text("MN Enhance Privacy Shield", color = Color.White, fontWeight = FontWeight.Bold)
            },
            text = {
                Text(
                    "• 100% On-Device AI (ML Kit Selfie Segmentation & Face Detection).\n" +
                        "• ZERO Internet permission — your photos never leave your phone.\n" +
                        "• ZERO ads, trackers, or analytics.\n" +
                        "• Exports full-res PNG and genuine scalable .SVG vector files.",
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
private fun EmptyStudioPrompt(onPickPhoto: () -> Unit) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .clickable { onPickPhoto() }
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
            "AI Auto-Fix • Background Bokeh Blur • Face Clean Skin Retouch • 10 Trending Filters • True SVG Vectorizer",
            color = Color(0xFF94A3B8),
            fontSize = 12.sp,
            textAlign = TextAlign.Center
        )
        Spacer(Modifier.height(20.dp))
        Button(
            onClick = onPickPhoto,
            shape = RoundedCornerShape(14.dp),
            colors = ButtonDefaults.buttonColors(
                containerColor = StudioAccent,
                contentColor = Color(0xFF06121E)
            )
        ) {
            Icon(Icons.Rounded.AutoFixHigh, contentDescription = null, modifier = Modifier.size(18.dp))
            Spacer(Modifier.width(8.dp))
            Text("Choose Photo", fontWeight = FontWeight.Bold)
        }
    }
}

@Composable
private fun SplitCompareCanvas(
    before: Bitmap,
    after: Bitmap,
    isVector: Boolean
) {
    var splitFraction by remember { mutableFloatStateOf(0.55f) }
    var holdBefore by remember { mutableStateOf(false) }
    var boxSize by remember { mutableStateOf(IntSize(1, 1)) }

    val beforeImg = remember(before) { before.asImageBitmap() }
    val afterImg = remember(after) { after.asImageBitmap() }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .onSizeChanged { boxSize = it }
            .pointerInput(Unit) {
                detectHorizontalDragGestures { change, dragAmount ->
                    change.consume()
                    val w = maxOf(1, boxSize.width).toFloat()
                    splitFraction = (splitFraction + dragAmount / w).coerceIn(0.05f, 0.95f)
                }
            }
    ) {
        // After (Full layer)
        Image(
            bitmap = if (holdBefore) beforeImg else afterImg,
            contentDescription = "Enhanced Preview",
            contentScale = ContentScale.Fit,
            modifier = Modifier.fillMaxSize()
        )

        // Before (Left clipped half)
        if (!holdBefore) {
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
                // Split divider line & handle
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

        // Labels
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(10.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Surface(
                color = Color(0xAA090D16),
                shape = RoundedCornerShape(8.dp)
            ) {
                Text(
                    "BEFORE",
                    color = Color(0xFFCBD5E1),
                    fontSize = 10.sp,
                    fontWeight = FontWeight.Bold,
                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp)
                )
            }

            Surface(
                color = Color(0xAA090D16),
                shape = RoundedCornerShape(8.dp),
                modifier = Modifier.clickable { holdBefore = !holdBefore }
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Icon(
                        imageVector = Icons.Rounded.Compare,
                        contentDescription = "Toggle Original",
                        tint = StudioAccent,
                        modifier = Modifier.size(14.dp)
                    )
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

@Composable
private fun StudioControlDock(
    state: EnhanceUiState,
    vm: EnhanceViewModel
) {
    Surface(
        modifier = Modifier.fillMaxWidth(),
        color = StudioCard,
        shape = RoundedCornerShape(topStart = 22.dp, topEnd = 22.dp)
    ) {
        Column(modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp)) {
            // 3 Studio Mode Tabs
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                StudioTabButton(
                    tab = StudioTab.AI_FIX,
                    icon = Icons.Rounded.Tune,
                    selected = state.activeTab == StudioTab.AI_FIX,
                    onClick = { vm.selectTab(StudioTab.AI_FIX) },
                    modifier = Modifier.weight(1f)
                )
                StudioTabButton(
                    tab = StudioTab.FILTERS,
                    icon = Icons.Rounded.FilterVintage,
                    selected = state.activeTab == StudioTab.FILTERS,
                    onClick = { vm.selectTab(StudioTab.FILTERS) },
                    modifier = Modifier.weight(1f)
                )
                StudioTabButton(
                    tab = StudioTab.VECTOR,
                    icon = Icons.Rounded.Draw,
                    selected = state.activeTab == StudioTab.VECTOR,
                    onClick = { vm.selectTab(StudioTab.VECTOR) },
                    modifier = Modifier.weight(1f)
                )
            }

            Spacer(Modifier.height(10.dp))

            when (state.activeTab) {
                StudioTab.AI_FIX -> AiFixPanel(state, vm)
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
    onClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    val bg = if (selected) StudioAccent.copy(alpha = 0.20f) else Color(0xFF0F172A)
    val tint = if (selected) StudioAccent else Color(0xFF94A3B8)
    Surface(
        modifier = modifier
            .clip(RoundedCornerShape(12.dp))
            .clickable { onClick() },
        color = bg,
        shape = RoundedCornerShape(12.dp)
    ) {
        Row(
            modifier = Modifier.padding(vertical = 8.dp),
            horizontalArrangement = Arrangement.Center,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Icon(icon, contentDescription = tab.title, tint = tint, modifier = Modifier.size(16.dp))
            Spacer(Modifier.width(5.dp))
            Text(
                tab.title,
                color = tint,
                fontSize = 12.sp,
                fontWeight = if (selected) FontWeight.Bold else FontWeight.Medium
            )
        }
    }
}

@Composable
private fun AiFixPanel(state: EnhanceUiState, vm: EnhanceViewModel) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .height(215.dp)
            .verticalScroll(rememberScrollState())
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Button(
                onClick = { vm.applyAutoFixPreset() },
                modifier = Modifier.weight(1f),
                shape = RoundedCornerShape(12.dp),
                colors = ButtonDefaults.buttonColors(
                    containerColor = StudioAccent,
                    contentColor = Color(0xFF06121E)
                )
            ) {
                Icon(Icons.Rounded.AutoFixHigh, contentDescription = null, modifier = Modifier.size(16.dp))
                Spacer(Modifier.width(6.dp))
                Text("1-Tap Auto Fix All", fontSize = 12.sp, fontWeight = FontWeight.Bold)
            }

            OutlinedButton(
                onClick = { vm.resetAllEdits() },
                shape = RoundedCornerShape(12.dp)
            ) {
                Icon(Icons.Rounded.Refresh, contentDescription = "Reset", modifier = Modifier.size(16.dp))
                Spacer(Modifier.width(4.dp))
                Text("Reset", fontSize = 12.sp)
            }
        }

        Spacer(Modifier.height(6.dp))

        FeatureSlider(
            label = "Auto Enhance (Exposure & Color)",
            icon = Icons.Rounded.HighQuality,
            value = state.params.enhanceLevel,
            tint = StudioAccent,
            onValueChange = { vm.setEnhanceLevel(it) }
        )
        FeatureSlider(
            label = "Fix Flaws & White Balance",
            icon = Icons.Rounded.AutoAwesome,
            value = state.params.fixFlaws,
            tint = StudioGold,
            onValueChange = { vm.setFixFlaws(it) }
        )
        FeatureSlider(
            label = "Background Blur (AI Bokeh)",
            icon = Icons.Rounded.BlurOn,
            value = state.params.bgBlurLevel,
            tint = StudioPurple,
            onValueChange = { vm.setBgBlurLevel(it) }
        )
        FeatureSlider(
            label = "Face Clean & Skin Retouch",
            icon = Icons.Rounded.FaceRetouchingNatural,
            value = state.params.faceCleanLevel,
            tint = Color(0xFFF472B6),
            onValueChange = { vm.setFaceCleanLevel(it) }
        )
        FeatureSlider(
            label = "Crisp Detail Sharpen",
            icon = Icons.Rounded.Tune,
            value = state.params.sharpenLevel,
            tint = StudioEmerald,
            onValueChange = { vm.setSharpenLevel(it) }
        )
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
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Icon(icon, contentDescription = null, tint = tint, modifier = Modifier.size(15.dp))
            Spacer(Modifier.width(6.dp))
            Text(label, color = Color(0xFFE2E8F0), fontSize = 12.sp, modifier = Modifier.weight(1f))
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
            modifier = Modifier.height(28.dp)
        )
    }
}

@Composable
private fun TrendingFiltersPanel(state: EnhanceUiState, vm: EnhanceViewModel) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .height(215.dp)
    ) {
        Text(
            "Trending Studio Presets",
            color = Color(0xFFE2E8F0),
            fontSize = 12.sp,
            fontWeight = FontWeight.SemiBold
        )
        Spacer(Modifier.height(8.dp))
        LazyRow(
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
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
                        Icon(
                            imageVector = Icons.Rounded.ColorLens,
                            contentDescription = filter.label,
                            tint = Color.White,
                            modifier = Modifier.size(18.dp)
                        )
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
        FeatureSlider(
            label = "Filter Strength",
            icon = Icons.Rounded.FilterVintage,
            value = state.params.filterIntensity,
            tint = StudioAccent,
            onValueChange = { vm.setFilterIntensity(it) }
        )
    }
}

@Composable
private fun VectorSvgPanel(state: EnhanceUiState, vm: EnhanceViewModel) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .height(215.dp)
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
                colors = ButtonDefaults.buttonColors(
                    containerColor = StudioPurple,
                    contentColor = Color.White
                )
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
