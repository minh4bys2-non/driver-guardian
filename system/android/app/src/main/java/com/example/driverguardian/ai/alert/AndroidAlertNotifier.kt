package com.example.driverguardian.ai.alert

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioManager
import android.media.MediaPlayer
import android.media.ToneGenerator
import android.os.Build
import android.os.VibrationAttributes
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Log
import com.example.driverguardian.R
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeoutOrNull
import java.io.Closeable
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

enum class AudioPlaybackState {
    IDLE,
    PLAYING_SIREN,
    PLAYING_VOICE,
    WAITING_NEXT_CYCLE,
    FALLBACK_TONE,
    DISABLED,
    INTERRUPTED,
}

enum class VibrationPlaybackState {
    IDLE,
    VIBRATING,
    DISABLED,
    UNAVAILABLE,
}

data class AlertPlaybackStatus(
    val isLoopActive: Boolean = false,
    val audioState: AudioPlaybackState = AudioPlaybackState.IDLE,
    val vibrationState: VibrationPlaybackState = VibrationPlaybackState.IDLE,
    val cycleCount: Int = 0,
    val lastError: String? = null,
)

interface AlertNotifier : Closeable {
    val playbackStatus: StateFlow<AlertPlaybackStatus>
    fun triggerAlert(soundEnabled: Boolean, volumeFraction: Float, vibrationEnabled: Boolean)
    fun stopAlert()
}

/**
 * Persistent on-device safety alert notifier:
 * - Plays urgent siren (res/raw/drowsy_siren.wav) immediately, followed by offline Vietnamese voice
 *   (res/raw/drowsy_warning_vi.mp3), with Android TTS + ToneGenerator siren fallback.
 * - Repeats cleanly every ~10 seconds without overlapping streams or cutting off speech mid-sentence.
 * - Vibrates continuously in an 800ms ON / 400ms OFF waveform loop until explicitly stopped.
 * - Respects user volume/sound/vibration settings and OS Do Not Disturb / AudioFocus (never forces max volume).
 * - Completely independent of Backend/Oracle or Internet connectivity.
 */
class AndroidAlertNotifier(
    private val context: Context,
    private val cycleIntervalMs: Long = DEFAULT_CYCLE_INTERVAL_MS,
) : AlertNotifier {

    private val appContext = context.applicationContext
    private val audioManager = appContext.getSystemService(Context.AUDIO_SERVICE) as? AudioManager
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

    private val _playbackStatus = MutableStateFlow(AlertPlaybackStatus())
    override val playbackStatus: StateFlow<AlertPlaybackStatus> = _playbackStatus.asStateFlow()

    private val loopActive = AtomicBoolean(false)
    private val closed = AtomicBoolean(false)
    private val loopGeneration = AtomicLong(0L)

    private val mediaLock = Any()
    private var alertLoopJob: Job? = null
    private var activePlayer: MediaPlayer? = null
    private var activeToneGenerator: ToneGenerator? = null
    private var audioFocusRequest: AudioFocusRequest? = null
    private var fallbackTts: TextToSpeech? = null

    private val audioFocusListener = AudioManager.OnAudioFocusChangeListener { focusChange ->
        if (!loopActive.get()) return@OnAudioFocusChangeListener
        when (focusChange) {
            AudioManager.AUDIOFOCUS_LOSS,
            AudioManager.AUDIOFOCUS_LOSS_TRANSIENT,
            -> {
                Log.w(TAG, "OS revoked audio focus (code=$focusChange); reporting INTERRUPTED")
                stopActiveAudioHardwareOnly()
                _playbackStatus.value = _playbackStatus.value.copy(
                    audioState = AudioPlaybackState.INTERRUPTED,
                    lastError = "Âm thanh bị hệ thống tạm ngắt (AudioFocus=$focusChange)",
                )
            }
        }
    }

    override fun triggerAlert(soundEnabled: Boolean, volumeFraction: Float, vibrationEnabled: Boolean) {
        if (closed.get()) return
        // Single-loop guarantee: never start overlapping alert loops if already active
        if (!loopActive.compareAndSet(false, true)) {
            Log.d(TAG, "Persistent alert loop already active; ignoring duplicate trigger")
            return
        }

        val generation = loopGeneration.incrementAndGet()
        val safeVol = volumeFraction.coerceIn(0.1f, 1.0f)

        val vibState = if (vibrationEnabled) {
            startContinuousVibration()
        } else {
            VibrationPlaybackState.DISABLED
        }

        _playbackStatus.value = AlertPlaybackStatus(
            isLoopActive = true,
            audioState = if (soundEnabled) AudioPlaybackState.PLAYING_SIREN else AudioPlaybackState.DISABLED,
            vibrationState = vibState,
            cycleCount = 0,
            lastError = null,
        )

        if (!soundEnabled) {
            Log.i(TAG, "Persistent alert started (sound=OFF, vibration=$vibState)")
            return
        }

        val focusGranted = requestAudioFocus()
        if (!focusGranted) {
            Log.w(TAG, "Audio focus not granted; attempting alarm playback and tracking status")
        }

        alertLoopJob = scope.launch {
            var cycle = 0
            try {
                while (isActive && loopActive.get() && loopGeneration.get() == generation) {
                    cycle++
                    val cycleStartMs = System.currentTimeMillis()
                    _playbackStatus.value = _playbackStatus.value.copy(
                        isLoopActive = true,
                        cycleCount = cycle,
                    )

                    // 1. Play siren immediately
                    _playbackStatus.value = _playbackStatus.value.copy(audioState = AudioPlaybackState.PLAYING_SIREN)
                    val sirenOk = playRawResourceAndAwait(R.raw.drowsy_siren, safeVol, generation)
                    if (!sirenOk && loopActive.get() && loopGeneration.get() == generation) {
                        _playbackStatus.value = _playbackStatus.value.copy(audioState = AudioPlaybackState.FALLBACK_TONE)
                        playFallbackTone(safeVol, 1_000L, generation)
                    }

                    if (!isActive || !loopActive.get() || loopGeneration.get() != generation) break
                    delay(200L)

                    // 2. Play full Vietnamese voice warning (offline res/raw -> TTS fallback -> siren fallback)
                    if (!isActive || !loopActive.get() || loopGeneration.get() != generation) break
                    _playbackStatus.value = _playbackStatus.value.copy(audioState = AudioPlaybackState.PLAYING_VOICE)
                    val voiceOk = playRawResourceAndAwait(R.raw.drowsy_warning_vi, safeVol, generation)
                    if (!voiceOk && loopActive.get() && loopGeneration.get() == generation) {
                        val ttsOk = speakVietnameseFallbackTts(generation)
                        if (!ttsOk && loopActive.get() && loopGeneration.get() == generation) {
                            _playbackStatus.value = _playbackStatus.value.copy(
                                audioState = AudioPlaybackState.FALLBACK_TONE,
                                lastError = "Giọng nói không khả dụng; đang dùng còi dự phòng",
                            )
                            playFallbackTone(safeVol, 1_500L, generation)
                        }
                    }

                    if (!isActive || !loopActive.get() || loopGeneration.get() != generation) break

                    // 3. Wait remaining time to maintain ~10s cadence without ever cutting off speech
                    _playbackStatus.value = _playbackStatus.value.copy(audioState = AudioPlaybackState.WAITING_NEXT_CYCLE)
                    val elapsed = System.currentTimeMillis() - cycleStartMs
                    val waitMs = maxOf(cycleIntervalMs - elapsed, MIN_INTER_CYCLE_GAP_MS)
                    delay(waitMs)
                }
            } finally {
                if (loopGeneration.get() == generation && !loopActive.get()) {
                    stopActiveAudioHardwareOnly()
                    abandonAudioFocus()
                }
            }
        }
        Log.i(TAG, "Persistent alert loop started (gen=$generation, vol=$safeVol, vibration=$vibState)")
    }

    override fun stopAlert() {
        val wasActive = loopActive.getAndSet(false)
        loopGeneration.incrementAndGet()
        alertLoopJob?.cancel()
        alertLoopJob = null
        stopActiveAudioHardwareOnly()
        abandonAudioFocus()
        runCatching { getVibrator()?.cancel() }
        _playbackStatus.value = AlertPlaybackStatus(
            isLoopActive = false,
            audioState = AudioPlaybackState.IDLE,
            vibrationState = VibrationPlaybackState.IDLE,
            cycleCount = _playbackStatus.value.cycleCount,
            lastError = null,
        )
        if (wasActive) {
            Log.i(TAG, "Persistent alert stopped and resources released")
        }
    }

    private fun startContinuousVibration(): VibrationPlaybackState {
        val vibrator = getVibrator()
        if (vibrator == null || !vibrator.hasVibrator()) {
            return VibrationPlaybackState.UNAVAILABLE
        }
        return runCatching {
            // 0ms initial delay, 800ms vibrate, 400ms pause, repeat index 0 (infinite until cancel)
            val pattern = longArrayOf(0L, VIBRATE_ON_MS, VIBRATE_OFF_MS)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                val effect = VibrationEffect.createWaveform(pattern, 0)
                val attrs = VibrationAttributes.Builder()
                    .setUsage(VibrationAttributes.USAGE_ALARM)
                    .build()
                vibrator.vibrate(effect, attrs)
            } else if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                val effect = VibrationEffect.createWaveform(pattern, 0)
                val attrs = AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_ALARM)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                    .build()
                @Suppress("DEPRECATION")
                vibrator.vibrate(effect, attrs)
            } else {
                @Suppress("DEPRECATION")
                vibrator.vibrate(pattern, 0)
            }
            VibrationPlaybackState.VIBRATING
        }.getOrElse { err ->
            Log.w(TAG, "Vibration failed: ${err.message}")
            VibrationPlaybackState.UNAVAILABLE
        }
    }

    private suspend fun playRawResourceAndAwait(resId: Int, volume: Float, generation: Long): Boolean {
        if (!loopActive.get() || loopGeneration.get() != generation) return false
        val done = CompletableDeferred<Boolean>()
        val player = runCatching {
            val afd = appContext.resources.openRawResourceFd(resId) ?: return false
            MediaPlayer().apply {
                setAudioAttributes(alarmAudioAttributes())
                afd.use { setDataSource(it.fileDescriptor, it.startOffset, it.length) }
                setVolume(volume, volume)
                setOnCompletionListener { mp ->
                    runCatching { mp.release() }
                    synchronized(mediaLock) {
                        if (activePlayer === mp) activePlayer = null
                    }
                    done.complete(true)
                }
                setOnErrorListener { mp, what, extra ->
                    Log.w(TAG, "MediaPlayer error resId=$resId what=$what extra=$extra")
                    runCatching { mp.release() }
                    synchronized(mediaLock) {
                        if (activePlayer === mp) activePlayer = null
                    }
                    done.complete(false)
                    true
                }
                prepare()
            }
        }.getOrElse { err ->
            Log.w(TAG, "Failed to prepare raw audio resId=$resId: ${err.message}")
            return false
        }

        synchronized(mediaLock) {
            if (!loopActive.get() || loopGeneration.get() != generation) {
                runCatching { player.release() }
                return false
            }
            activePlayer?.let { prev -> runCatching { prev.stop(); prev.release() } }
            activePlayer = player
            runCatching { player.start() }.onFailure { err ->
                Log.w(TAG, "MediaPlayer start failed: ${err.message}")
                runCatching { player.release() }
                activePlayer = null
                done.complete(false)
            }
        }

        // Wait up to 15s for completion so voice is NEVER cut off prematurely
        return withTimeoutOrNull(15_000L) { done.await() } ?: run {
            stopActiveAudioHardwareOnly()
            false
        }
    }

    private suspend fun speakVietnameseFallbackTts(generation: Long): Boolean {
        if (!loopActive.get() || loopGeneration.get() != generation) return false
        val initDone = CompletableDeferred<Boolean>()
        var ttsInstance: TextToSpeech? = null
        ttsInstance = TextToSpeech(appContext) { status ->
            if (status == TextToSpeech.SUCCESS) {
                val res = ttsInstance?.setLanguage(Locale("vi", "VN"))
                val available = res != TextToSpeech.LANG_MISSING_DATA && res != TextToSpeech.LANG_NOT_SUPPORTED
                initDone.complete(available)
            } else {
                initDone.complete(false)
            }
        }
        synchronized(mediaLock) {
            fallbackTts?.let { runCatching { it.stop(); it.shutdown() } }
            fallbackTts = ttsInstance
        }
        val ready = withTimeoutOrNull(3_000L) { initDone.await() } == true
        if (!ready || !loopActive.get() || loopGeneration.get() != generation) return false

        val speakDone = CompletableDeferred<Boolean>()
        ttsInstance.setAudioAttributes(alarmAudioAttributes())
        ttsInstance.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
            override fun onStart(utteranceId: String?) = Unit
            override fun onDone(utteranceId: String?) { speakDone.complete(true) }
            @Deprecated("Deprecated in Java")
            override fun onError(utteranceId: String?) { speakDone.complete(false) }
            override fun onError(utteranceId: String?, errorCode: Int) { speakDone.complete(false) }
        })
        val rc = ttsInstance.speak(
            VIETNAMESE_WARNING_TEXT,
            TextToSpeech.QUEUE_FLUSH,
            null,
            "dg-warn-$generation",
        )
        if (rc != TextToSpeech.SUCCESS) return false
        return withTimeoutOrNull(12_000L) { speakDone.await() } == true
    }

    private suspend fun playFallbackTone(volume: Float, durationMs: Long, generation: Long) {
        if (!loopActive.get() || loopGeneration.get() != generation) return
        runCatching {
            val vol = (volume.coerceIn(0.1f, 1.0f) * 100f).toInt()
            val tg = ToneGenerator(AudioManager.STREAM_ALARM, vol)
            synchronized(mediaLock) {
                activeToneGenerator?.let { runCatching { it.stopTone(); it.release() } }
                activeToneGenerator = tg
            }
            tg.startTone(ToneGenerator.TONE_CDMA_EMERGENCY_RINGBACK, durationMs.toInt())
        }
        delay(durationMs)
        synchronized(mediaLock) {
            activeToneGenerator?.let { runCatching { it.stopTone(); it.release() } }
            activeToneGenerator = null
        }
    }

    private fun stopActiveAudioHardwareOnly() {
        synchronized(mediaLock) {
            activePlayer?.let { mp ->
                runCatching {
                    if (mp.isPlaying) mp.stop()
                    mp.release()
                }
            }
            activePlayer = null
            activeToneGenerator?.let { tg ->
                runCatching {
                    tg.stopTone()
                    tg.release()
                }
            }
            activeToneGenerator = null
            fallbackTts?.let { tts ->
                runCatching {
                    tts.stop()
                    tts.shutdown()
                }
            }
            fallbackTts = null
        }
    }

    private fun alarmAudioAttributes(): AudioAttributes = AudioAttributes.Builder()
        .setUsage(AudioAttributes.USAGE_ALARM)
        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
        .build()

    private fun requestAudioFocus(): Boolean {
        val am = audioManager ?: return false
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val req = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK)
                .setAudioAttributes(alarmAudioAttributes())
                .setOnAudioFocusChangeListener(audioFocusListener)
                .build()
            audioFocusRequest = req
            am.requestAudioFocus(req) == AudioManager.AUDIOFOCUS_REQUEST_GRANTED
        } else {
            @Suppress("DEPRECATION")
            am.requestAudioFocus(
                audioFocusListener,
                AudioManager.STREAM_ALARM,
                AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK,
            ) == AudioManager.AUDIOFOCUS_REQUEST_GRANTED
        }
    }

    private fun abandonAudioFocus() {
        val am = audioManager ?: return
        runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                audioFocusRequest?.let { am.abandonAudioFocusRequest(it) }
                audioFocusRequest = null
            } else {
                @Suppress("DEPRECATION")
                am.abandonAudioFocus(audioFocusListener)
            }
        }
    }

    private fun getVibrator(): Vibrator? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
        val vm = appContext.getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as? VibratorManager
        vm?.defaultVibrator
    } else {
        @Suppress("DEPRECATION")
        appContext.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
    }

    override fun close() {
        if (!closed.compareAndSet(false, true)) return
        stopAlert()
        scope.cancel()
    }

    companion object {
        private const val TAG = "AndroidAlertNotifier"
        const val DEFAULT_CYCLE_INTERVAL_MS = 10_000L
        const val MIN_INTER_CYCLE_GAP_MS = 2_500L
        const val VIBRATE_ON_MS = 800L
        const val VIBRATE_OFF_MS = 400L
        const val VIETNAMESE_WARNING_TEXT =
            "Cảnh báo! Bạn đang có dấu hiệu buồn ngủ. Vui lòng tấp vào nơi an toàn và nghỉ ngơi."
    }
}
