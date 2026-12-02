package com.example.myapplication

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.Typeface
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.text.SpannableStringBuilder
import android.text.Spanned
import android.text.style.ForegroundColorSpan
import android.text.style.StyleSpan
import android.view.Gravity
import android.view.ViewGroup
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.text.Normalizer
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.sqrt

class MainActivity : ComponentActivity() {

    companion object {
        private const val SAMPLE_RATE = 16000
        private const val RECORD_SECONDS = 5
        private const val REQUEST_RECORD_AUDIO = 1001
        private const val WORD_DELIMITER = "|"
        private const val MODEL_ASSET = "vietnamese_asr.onnx"
        private const val VOCAB_ASSET = "vocab.json"

        // How many times the correct sentence is read aloud after a mistake.
        private const val REPEAT_COUNT = 3
        private const val REPEAT_PAUSE_MS = 600L
    }

    private lateinit var statusText: TextView
    private lateinit var groundTruthText: TextView
    private lateinit var predictionText: TextView
    private lateinit var predictedVietnameseText: TextView
    private lateinit var comparisonText: TextView
    private lateinit var transcriptInput: EditText
    private lateinit var recordButton: Button

    private val executor = Executors.newSingleThreadExecutor()

    @Volatile
    private var ortSession: OrtSession? = null

    private var ortEnvironment: OrtEnvironment? = null

    private var vocabulary: Map<String, Long> = emptyMap()
    private var idToToken: Map<Long, String> = emptyMap()
    private var blankId: Long = 0L

    private var textToSpeech: TextToSpeech? = null

    @Volatile
    private var ttsReady = false

    @Volatile
    private var pendingUtterances: List<String>? = null

    // Colors used for pronunciation feedback.
    private val colorCorrect = Color.parseColor("#1B7F3B")
    private val colorIncorrect = Color.parseColor("#C62828")
    private val colorNeutral = Color.parseColor("#3C4043")
    private val colorMuted = Color.parseColor("#5F6368")

    private val initials = listOf(
        "ngh", "ng", "nh",
        "th", "tr", "kh", "ch", "ph",
        "gi", "đ",
        "b", "q", "g", "d", "x", "s", "h",
        "t", "l", "r", "k", "v", "m", "n"
    )

    private val toneMarkToToken = mapOf(
        '\u0300' to "t1", // huyền
        '\u0301' to "t2", // sắc
        '\u0309' to "t3", // hỏi
        '\u0303' to "t4", // ngã
        '\u0323' to "t5"  // nặng
    )

    private val toneTokenToMark: Map<String, Char> =
        toneMarkToToken.entries.associate { (mark, token) -> token to mark }

    private val toneTokens = setOf("t0", "t1", "t2", "t3", "t4", "t5")

    private data class SyllableComponents(
        val initial: String?,
        val rhyme: String?,
        val tone: String?
    )

    private data class WordComparison(
        val word: String,
        val initialCorrect: Boolean,
        val rhymeCorrect: Boolean,
        val toneCorrect: Boolean
    ) {
        val isCompletelyCorrect: Boolean
            get() = initialCorrect && rhymeCorrect && toneCorrect
    }

    private data class Feedback(
        val message: String,
        val hasMistake: Boolean
    )

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        buildInterface()
        initializeTextToSpeech()

        recordButton.isEnabled = false
        statusText.text = "Đang tải mô hình..."

        executor.execute {
            try {
                loadVocabulary()
                loadModel()

                runOnUiThread {
                    statusText.text = "Sẵn sàng. Nhập câu mẫu rồi ghi âm nhé."
                    recordButton.isEnabled = true
                }
            } catch (e: Exception) {
                runOnUiThread {
                    statusText.text =
                        "Không thể tải mô hình: ${e.message ?: "Lỗi không xác định"}"
                    recordButton.isEnabled = false
                }
            }
        }
    }

    // ---------------------------------------------------------
    // UI
    // ---------------------------------------------------------

    private fun buildInterface() {
        val scrollView = ScrollView(this)

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(32, 32, 32, 32)
        }

        scrollView.addView(root)

        root.addView(
            TextView(this).apply {
                text = "Luyện phát âm tiếng Việt"
                textSize = 24f
                gravity = Gravity.CENTER
            },
            LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply {
                bottomMargin = 24
            }
        )

        statusText = createTextView(16f)
        statusText.text = "Đang khởi tạo..."
        root.addView(statusText)

        root.addView(createHeading("Câu mẫu"))

        transcriptInput = EditText(this).apply {
            hint = "Ví dụ: bạn Lan khỏe không?"
            textSize = 18f
            minLines = 2
            setSingleLine(false)
        }

        root.addView(
            transcriptInput,
            LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply {
                bottomMargin = 16
            }
        )

        recordButton = Button(this).apply {
            text = "Ghi âm và kiểm tra"
            setOnClickListener {
                if (transcriptInput.text.toString().trim().isEmpty()) {
                    statusText.text = "Con hãy nhập câu mẫu trước nhé."
                    return@setOnClickListener
                }

                if (
                    ContextCompat.checkSelfPermission(
                        this@MainActivity,
                        Manifest.permission.RECORD_AUDIO
                    ) != PackageManager.PERMISSION_GRANTED
                ) {
                    ActivityCompat.requestPermissions(
                        this@MainActivity,
                        arrayOf(Manifest.permission.RECORD_AUDIO),
                        REQUEST_RECORD_AUDIO
                    )
                } else {
                    startRecordingAndInference()
                }
            }
        }

        root.addView(
            recordButton,
            LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply {
                bottomMargin = 24
            }
        )

        root.addView(createHeading("Phoneme của câu mẫu"))
        groundTruthText = createTextView(15f)
        root.addView(groundTruthText)

        root.addView(createHeading("Phoneme mô hình nhận diện"))
        predictionText = createTextView(15f)
        root.addView(predictionText)

        // NEW: Vietnamese text equivalent of the predicted phonemes.
        root.addView(createHeading("Văn bản tương ứng"))
        predictedVietnameseText = createTextView(20f)
        root.addView(predictedVietnameseText)

        root.addView(createHeading("Nhận xét"))
        comparisonText = createTextView(20f)
        root.addView(comparisonText)

        setContentView(scrollView)
    }

    private fun createHeading(text: String): TextView =
        createTextView(18f).apply {
            this.text = text
            setPadding(0, 24, 0, 8)
        }

    private fun createTextView(size: Float): TextView =
        TextView(this).apply {
            textSize = size
            setPadding(0, 8, 0, 8)
        }

    // ---------------------------------------------------------
    // Vietnamese text-to-speech
    // ---------------------------------------------------------

    private fun initializeTextToSpeech() {
        textToSpeech = TextToSpeech(this) { result ->
            if (result != TextToSpeech.SUCCESS) return@TextToSpeech

            val languageResult =
                textToSpeech?.setLanguage(Locale.forLanguageTag("vi-VN"))

            ttsReady =
                languageResult != null &&
                        languageResult != TextToSpeech.LANG_MISSING_DATA &&
                        languageResult != TextToSpeech.LANG_NOT_SUPPORTED

            runOnUiThread {
                if (ttsReady) {
                    pendingUtterances?.let { utterances ->
                        speakUtterances(utterances)
                        pendingUtterances = null
                    }
                }
            }
        }
    }

    /**
     * Shows the feedback and reads it aloud. If the learner made a mistake,
     * the correct sentence is then read aloud REPEAT_COUNT times.
     * Nothing about the repetitions is shown in the UI.
     */
    private fun speakFeedback(feedback: Feedback, referenceSentence: String) {
        comparisonText.text = feedback.message

        val utterances = mutableListOf(feedback.message)

        if (feedback.hasMistake) {
            repeat(REPEAT_COUNT) { utterances.add(referenceSentence) }
        }

        pendingUtterances = utterances

        if (ttsReady) {
            speakUtterances(utterances)
            pendingUtterances = null
        }
    }

    private fun speakUtterances(utterances: List<String>) {
        val tts = textToSpeech ?: return

        utterances.forEachIndexed { index, text ->
            if (index > 0) {
                tts.playSilentUtterance(
                    REPEAT_PAUSE_MS,
                    TextToSpeech.QUEUE_ADD,
                    "pause_$index"
                )
            }

            tts.speak(
                text,
                if (index == 0) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD,
                null,
                "utterance_$index"
            )
        }
    }

    // ---------------------------------------------------------
    // Vocabulary and memory-conscious ONNX model loading
    // ---------------------------------------------------------

    private fun loadVocabulary() {
        val jsonText = assets.open(VOCAB_ASSET)
            .bufferedReader(Charsets.UTF_8)
            .use { it.readText() }

        val json = JSONObject(jsonText)
        val tokenToId = mutableMapOf<String, Long>()
        val keys = json.keys()

        while (keys.hasNext()) {
            val token = keys.next()
            val value = json.get(token)

            if (value is Number) {
                tokenToId[token] = value.toLong()
            }
        }

        require(tokenToId.isNotEmpty()) {
            "vocab.json không có token hợp lệ."
        }

        vocabulary = tokenToId
        idToToken = tokenToId.entries.associate { (token, id) -> id to token }

        blankId = vocabulary["[PAD]"]
            ?: throw IllegalStateException("Không tìm thấy [PAD] trong vocab.json.")

        require(blankId == 0L) {
            "ID của [PAD] không phải 0. Hãy kiểm tra cấu hình CTC của mô hình."
        }

        require(vocabulary.containsKey(WORD_DELIMITER)) {
            "Không tìm thấy token '|' trong vocab.json."
        }
    }

    private fun loadModel() {
        if (ortSession != null) return

        /*
         * Copy the asset to a temporary file using a stream.
         * This avoids reading the whole model into a ByteArray.
         */
        val modelFile = File(filesDir, MODEL_ASSET)
        val temporaryFile = File(filesDir, "$MODEL_ASSET.tmp")

        if (!modelFile.exists() || modelFile.length() == 0L) {
            if (temporaryFile.exists()) temporaryFile.delete()

            try {
                assets.open(MODEL_ASSET).use { input ->
                    temporaryFile.outputStream().buffered().use { output ->
                        input.copyTo(output, 1024 * 1024)
                    }
                }

                if (!temporaryFile.exists() || temporaryFile.length() == 0L) {
                    throw IOException("Tệp mô hình sau khi sao chép bị rỗng.")
                }

                if (modelFile.exists() && !modelFile.delete()) {
                    throw IOException("Không thể thay thế tệp mô hình cũ.")
                }

                if (!temporaryFile.renameTo(modelFile)) {
                    throw IOException("Không thể hoàn tất việc sao chép mô hình.")
                }
            } catch (e: Exception) {
                temporaryFile.delete()
                throw e
            }
        }

        val environment = OrtEnvironment.getEnvironment()
        val options = OrtSession.SessionOptions()

        try {
            // Load ONNX Runtime session from a path, not a large byte array.
            val session = environment.createSession(
                modelFile.absolutePath,
                options
            )

            ortEnvironment = environment
            ortSession = session
        } finally {
            options.close()
        }
    }

    // ---------------------------------------------------------
    // Audio recording
    // ---------------------------------------------------------

    private fun startRecordingAndInference() {
        val transcript = transcriptInput.text.toString().trim()

        // Stop any feedback/repetition still being spoken so the
        // microphone does not record the app's own voice.
        pendingUtterances = null
        textToSpeech?.stop()

        recordButton.isEnabled = false
        statusText.text = "Đang ghi âm... Con hãy nói rõ ràng nhé."
        comparisonText.text = ""

        executor.execute {
            try {
                val audio = recordAudio()

                if (audio.isEmpty()) {
                    throw IOException("Không thu được dữ liệu âm thanh.")
                }

                runInference(audio, transcript)
            } catch (e: Exception) {
                runOnUiThread {
                    statusText.text =
                        "Có lỗi: ${e.message ?: "Không thể nhận diện âm thanh."}"
                    recordButton.isEnabled = true
                }
            }
        }
    }

    private fun recordAudio(): FloatArray {
        val minBufferSize = AudioRecord.getMinBufferSize(
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        )

        if (minBufferSize <= 0) {
            throw IOException("Cấu hình ghi âm không được hỗ trợ.")
        }

        val audioRecord = AudioRecord(
            MediaRecorder.AudioSource.MIC,
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            maxOf(minBufferSize, SAMPLE_RATE * 2)
        )

        if (audioRecord.state != AudioRecord.STATE_INITIALIZED) {
            audioRecord.release()
            throw IOException("Không thể khởi tạo microphone.")
        }

        val targetSamples = SAMPLE_RATE * RECORD_SECONDS
        val pcmBuffer = ShortArray(2048)
        val samples = ArrayList<Float>(targetSamples)

        try {
            audioRecord.startRecording()

            while (samples.size < targetSamples) {
                val remaining = targetSamples - samples.size

                val count = audioRecord.read(
                    pcmBuffer,
                    0,
                    minOf(pcmBuffer.size, remaining)
                )

                if (count < 0) {
                    throw IOException("Lỗi khi đọc âm thanh: $count")
                }

                for (i in 0 until count) {
                    samples.add(pcmBuffer[i] / 32768.0f)
                }
            }
        } finally {
            try {
                audioRecord.stop()
            } catch (_: Exception) {
                // Recording may already have stopped.
            }

            audioRecord.release()
        }

        return normalizeAudio(samples.toFloatArray())
    }

    private fun normalizeAudio(audio: FloatArray): FloatArray {
        if (audio.isEmpty()) return audio

        val mean = audio.average().toFloat()
        var sumSquaredDifferences = 0.0

        for (sample in audio) {
            val difference = sample - mean
            sumSquaredDifferences += difference * difference
        }

        val variance = (sumSquaredDifferences / audio.size).toFloat()
        val standardDeviation =
            sqrt((variance + 1e-7f).toDouble()).toFloat()

        return FloatArray(audio.size) { index ->
            (audio[index] - mean) / standardDeviation
        }
    }

    // ---------------------------------------------------------
    // ONNX inference
    // ---------------------------------------------------------

    private fun runInference(audio: FloatArray, transcript: String) {
        val session = ortSession
            ?: throw IllegalStateException("Mô hình ONNX chưa được tải.")

        val environment = ortEnvironment
            ?: throw IllegalStateException("ONNX Runtime chưa được khởi tạo.")

        val referenceTokens = transcriptToPhonemeTokens(transcript)

        val unknownTokens = referenceTokens.filter { token ->
            token != WORD_DELIMITER && !vocabulary.containsKey(token)
        }.distinct()

        if (unknownTokens.isNotEmpty()) {
            throw IllegalArgumentException(
                "Phoneme không có trong vocab.json: " +
                        unknownTokens.joinToString(", ")
            )
        }

        if (referenceTokens.isEmpty()) {
            throw IllegalArgumentException("Không tạo được phoneme từ câu mẫu.")
        }

        runOnUiThread {
            groundTruthText.text = referenceTokens.joinToString(" ")
            predictionText.text = "Đang nhận diện..."
            predictedVietnameseText.text = "Đang nhận diện..."
            comparisonText.text = ""
            statusText.text = "Đang phân tích âm thanh..."
        }

        val inputName = session.inputNames.first()

        val predictedTokens = OnnxTensor.createTensor(
            environment,
            arrayOf(audio)
        ).use { inputTensor ->
            session.run(mapOf(inputName to inputTensor)).use { result ->
                @Suppress("UNCHECKED_CAST")
                val logits = result[0].value as Array<Array<FloatArray>>
                greedyCtcDecode(logits[0])
            }
        }

        val referenceWords = splitIntoWords(referenceTokens)
        val predictedWords = splitIntoWords(predictedTokens)
        val displayWords = extractDisplayWords(transcript)

        // null when the words cannot be aligned reliably.
        val comparisons = compareWords(referenceWords, predictedWords, displayWords)

        val feedback = buildFeedback(predictedWords, comparisons)
        val phonemeDisplay = buildPhonemeDisplay(predictedWords, comparisons)
        val vietnameseDisplay = buildVietnameseDisplay(predictedWords, comparisons)

        runOnUiThread {
            predictionText.text = phonemeDisplay
            predictedVietnameseText.text = vietnameseDisplay
            statusText.text = "Hoàn thành!"
            speakFeedback(feedback, transcript)
            recordButton.isEnabled = true
        }
    }

    private fun greedyCtcDecode(
        logits: Array<FloatArray>
    ): List<String> {
        val decodedTokens = mutableListOf<String>()
        var previousId = Long.MIN_VALUE

        for (frame in logits) {
            if (frame.isEmpty()) continue

            var bestIndex = 0
            var bestValue = frame[0]

            for (i in 1 until frame.size) {
                if (frame[i] > bestValue) {
                    bestValue = frame[i]
                    bestIndex = i
                }
            }

            val currentId = bestIndex.toLong()

            // CTC: collapse consecutive repeats and remove blank tokens.
            if (currentId != previousId && currentId != blankId) {
                idToToken[currentId]?.let { decodedTokens.add(it) }
            }

            previousId = currentId
        }

        return decodedTokens
    }

    // ---------------------------------------------------------
    // Reference transcript -> phoneme tokens
    // ---------------------------------------------------------

    private fun transcriptToPhonemeTokens(text: String): List<String> {
        val cleaned = text
            .lowercase(Locale.ROOT)
            .replace(Regex("[^\\p{L}\\p{M}\\p{N}_\\s]"), " ")
            .trim()

        if (cleaned.isEmpty()) return emptyList()

        val words = cleaned.split(Regex("\\s+"))
        val result = mutableListOf<String>()

        for (word in words) {
            if (word.isBlank()) continue

            if (result.isNotEmpty()) result.add(WORD_DELIMITER)
            result.addAll(wordToViphonerTokens(word))
        }

        return result
    }

    private fun wordToViphonerTokens(word: String): List<String> {
        val decomposed = Normalizer.normalize(
            word.lowercase(Locale.ROOT),
            Normalizer.Form.NFD
        )

        var tone = "t0"
        val baseCharacters = StringBuilder()

        for (character in decomposed) {
            val toneToken = toneMarkToToken[character]

            if (toneToken != null) {
                tone = toneToken
            } else {
                baseCharacters.append(character)
            }
        }

        var base = Normalizer.normalize(
            baseCharacters.toString(),
            Normalizer.Form.NFC
        )

        base = base
            .replace("gh", "g")
            .replace(Regex("^c(?!h)"), "k")
            .replace("ngh", "ng")

        val initial = initials.firstOrNull { base.startsWith(it) }

        val rhyme = if (initial != null) {
            base.substring(initial.length)
        } else {
            base
        }

        val tokens = mutableListOf<String>()

        if (!initial.isNullOrEmpty()) tokens.add(initial)
        if (rhyme.isNotEmpty()) tokens.add(rhyme)

        tokens.add(tone)
        return tokens
    }

    // ---------------------------------------------------------
    // Phoneme tokens -> Vietnamese text (reverse of the above)
    // ---------------------------------------------------------

    /**
     * Converts the phoneme tokens of one syllable back to a written
     * Vietnamese word, e.g. [l, an, t2] -> "lán".
     * It undoes the tokenizer's normalisation (c->k, gh->g, ngh->ng).
     */
    private fun syllableToVietnamese(tokens: List<String>): String {
        val parsed = parseSyllable(tokens)
        val initial = parsed.initial

        val rhyme = (parsed.rhyme ?: "")
        val tone = parsed.tone ?: "t0"

        val frontVowel = rhyme.isNotEmpty() && rhyme[0] in "ieêy"

        val displayInitial = when (initial) {
            null -> ""
            "k" -> if (frontVowel) "k" else "c"
            "g" -> if (frontVowel) "gh" else "g"
            "ng" -> if (frontVowel) "ngh" else "ng"
            else -> initial
        }

        val syllable = displayInitial + rhyme
        val vowels = "aăâeêioôơuưy"
        val rhymeHasVowel = rhyme.any { it in vowels }

        // Where to start looking for the vowel that carries the tone mark.
        var scanStart = displayInitial.length

        // "gi" + no other vowel (e.g. "gì"): the "i" carries the tone.
        if (initial == "gi" && !rhymeHasVowel) scanStart -= 1

        // "qu": the "u" never carries the tone.
        if (initial == "q" && rhyme.startsWith("u")) scanStart += 1

        return applyTone(syllable, scanStart, tone)
    }

    private fun applyTone(syllable: String, scanStart: Int, tone: String): String {
        val mark = toneTokenToMark[tone] ?: return syllable
        val vowels = "aăâeêioôơuưy"

        val positions = (scanStart.coerceAtLeast(0) until syllable.length)
            .filter { syllable[it] in vowels }

        if (positions.isEmpty()) return syllable

        // First run of consecutive vowels.
        val group = mutableListOf(positions[0])
        for (position in positions.drop(1)) {
            if (position == group.last() + 1) group.add(position) else break
        }

        val markedVowels = group.filter { syllable[it] in "ăâêôơư" }

        val target = when {
            // ê, ô, ơ, ư, ă, â always take the tone (ươ -> ơ).
            markedVowels.isNotEmpty() -> markedVowels.last()
            group.size == 1 -> group[0]
            // Three vowels: the middle one (ngoài, khoèo).
            group.size >= 3 -> group[1]
            else -> {
                val hasFinalConsonant = group.last() < syllable.length - 1
                val pair = "${syllable[group[0]]}${syllable[group[1]]}"

                if (hasFinalConsonant || pair in setOf("oa", "oe", "uy")) {
                    group[1]
                } else {
                    group[0]
                }
            }
        }

        val builder = StringBuilder()

        syllable.forEachIndexed { index, character ->
            if (index == target) {
                builder.append(
                    Normalizer.normalize(character.toString(), Normalizer.Form.NFD)
                )
                builder.append(mark)
            } else {
                builder.append(character)
            }
        }

        return Normalizer.normalize(builder.toString(), Normalizer.Form.NFC)
    }

    // ---------------------------------------------------------
    // Word alignment and component comparison
    // ---------------------------------------------------------

    private fun splitIntoWords(tokens: List<String>): List<List<String>> {
        val words = mutableListOf<List<String>>()
        var currentWord = mutableListOf<String>()

        for (token in tokens) {
            if (token == WORD_DELIMITER) {
                if (currentWord.isNotEmpty()) {
                    words.add(currentWord)
                    currentWord = mutableListOf()
                }
            } else {
                currentWord.add(token)
            }
        }

        if (currentWord.isNotEmpty()) words.add(currentWord)

        return words
    }

    private fun parseSyllable(tokens: List<String>): SyllableComponents {
        val tone = tokens.lastOrNull()?.takeIf { it in toneTokens }
        val body = if (tone != null) tokens.dropLast(1) else tokens

        val initial = body.firstOrNull()?.takeIf { it in initials }

        val rhymeTokens = if (initial != null) {
            body.drop(1)
        } else {
            body
        }

        return SyllableComponents(
            initial = initial,
            rhyme = rhymeTokens.takeIf { it.isNotEmpty() }?.joinToString(""),
            tone = tone
        )
    }

    private fun extractDisplayWords(transcript: String): List<String> {
        val cleanTranscript = transcript
            .replace(Regex("[^\\p{L}\\p{M}\\p{N}_\\s]"), " ")
            .trim()

        return if (cleanTranscript.isEmpty()) {
            emptyList()
        } else {
            cleanTranscript.split(Regex("\\s+"))
        }
    }

    /**
     * Compares reference and predicted words component by component.
     * Returns null when the word counts differ, because then we cannot
     * tell which predicted word belongs to which reference word.
     */
    private fun compareWords(
        referenceWords: List<List<String>>,
        predictedWords: List<List<String>>,
        displayWords: List<String>
    ): List<WordComparison>? {
        if (
            referenceWords.isEmpty() ||
            referenceWords.size != predictedWords.size ||
            displayWords.size != referenceWords.size
        ) {
            return null
        }

        return referenceWords.indices.map { index ->
            val reference = parseSyllable(referenceWords[index])
            val predicted = parseSyllable(predictedWords[index])

            WordComparison(
                word = displayWords[index],
                initialCorrect = reference.initial == predicted.initial,
                rhymeCorrect = reference.rhyme == predicted.rhyme,
                toneCorrect = reference.tone == predicted.tone
            )
        }
    }

    // ---------------------------------------------------------
    // Colored display of the prediction
    // ---------------------------------------------------------

    private fun SpannableStringBuilder.appendColored(
        text: String,
        color: Int,
        bold: Boolean = false
    ) {
        val start = length
        append(text)

        setSpan(
            ForegroundColorSpan(color),
            start,
            length,
            Spanned.SPAN_EXCLUSIVE_EXCLUSIVE
        )

        if (bold) {
            setSpan(
                StyleSpan(Typeface.BOLD),
                start,
                length,
                Spanned.SPAN_EXCLUSIVE_EXCLUSIVE
            )
        }
    }

    private fun isTokenCorrect(
        tokens: List<String>,
        index: Int,
        comparison: WordComparison
    ): Boolean {
        val token = tokens[index]

        return when {
            index == tokens.lastIndex && token in toneTokens -> comparison.toneCorrect
            index == 0 && token in initials -> comparison.initialCorrect
            else -> comparison.rhymeCorrect
        }
    }

    /**
     * Predicted phonemes: green = correct, red = incorrect.
     * When words cannot be aligned, all phonemes use a neutral color.
     */
    private fun buildPhonemeDisplay(
        predictedWords: List<List<String>>,
        comparisons: List<WordComparison>?
    ): CharSequence {
        if (predictedWords.isEmpty()) {
            return SpannableStringBuilder().apply {
                appendColored("Không nhận diện được âm thanh.", colorMuted)
            }
        }

        val builder = SpannableStringBuilder()

        predictedWords.forEachIndexed { wordIndex, tokens ->
            if (wordIndex > 0) {
                builder.appendColored(" | ", colorMuted)
            }

            tokens.forEachIndexed { tokenIndex, token ->
                if (tokenIndex > 0) builder.append(" ")

                if (comparisons == null) {
                    builder.appendColored(token, colorNeutral)
                } else {
                    val correct = isTokenCorrect(tokens, tokenIndex, comparisons[wordIndex])

                    builder.appendColored(
                        token,
                        if (correct) colorCorrect else colorIncorrect,
                        bold = true
                    )
                }
            }
        }

        return builder
    }

    /**
     * Vietnamese text equivalent of the predicted phonemes.
     * A word is red if any of its initial / rhyme / tone is wrong.
     */
    private fun buildVietnameseDisplay(
        predictedWords: List<List<String>>,
        comparisons: List<WordComparison>?
    ): CharSequence {
        val builder = SpannableStringBuilder()

        if (predictedWords.isEmpty()) {
            builder.appendColored("—", colorMuted)
            return builder
        }

        predictedWords.forEachIndexed { wordIndex, tokens ->
            if (wordIndex > 0) builder.append(" ")

            val word = syllableToVietnamese(tokens)

            if (comparisons == null) {
                builder.appendColored(word, colorNeutral)
            } else {
                val correct = comparisons[wordIndex].isCompletelyCorrect

                builder.appendColored(
                    word,
                    if (correct) colorCorrect else colorIncorrect,
                    bold = true
                )
            }
        }

        return builder
    }

    // ---------------------------------------------------------
    // Feedback message
    // ---------------------------------------------------------

    private fun buildFeedback(
        predictedWords: List<List<String>>,
        comparisons: List<WordComparison>?
    ): Feedback {
        if (predictedWords.isEmpty()) {
            return Feedback("Con hãy thử đọc lại câu này nhé.", hasMistake = true)
        }

        /*
         * Do not claim component-specific errors when word alignment
         * is uncertain because the number of syllables differs.
         */
        if (comparisons == null) {
            return Feedback(
                "Con hãy thử đọc lại cả câu một lần nữa nhé.",
                hasMistake = true
            )
        }

        if (comparisons.all { it.isCompletelyCorrect }) {
            return Feedback("Tuyệt vời, con làm rất tốt!", hasMistake = false)
        }

        val correctWords = comparisons
            .filter { it.isCompletelyCorrect }
            .map { it.word }

        val incorrectWords = comparisons.filterNot {
            it.isCompletelyCorrect
        }

        val feedbackParts = mutableListOf<String>()

        if (correctWords.isNotEmpty()) {
            feedbackParts.add(
                "Con phát âm ${wordPhrase(correctWords)} rất tốt!"
            )
        }

        val correctionParts = incorrectWords.mapNotNull { comparison ->
            val incorrectComponents = mutableListOf<String>()

            if (!comparison.initialCorrect) {
                incorrectComponents.add("âm đầu")
            }

            if (!comparison.rhymeCorrect) {
                incorrectComponents.add("vần")
            }

            if (!comparison.toneCorrect) {
                incorrectComponents.add("dấu")
            }

            if (incorrectComponents.isEmpty()) return@mapNotNull null

            "${joinVietnamese(incorrectComponents)} của từ '${comparison.word}'"
        }

        if (correctionParts.isNotEmpty()) {
            feedbackParts.add(
                "Con hãy chú ý ${joinVietnamese(correctionParts)} nhé."
            )
        }

        val message = feedbackParts.joinToString(" ")
            .ifBlank { "Con hãy thử đọc lại câu này nhé." }

        return Feedback(message, hasMistake = true)
    }

    private fun joinVietnamese(items: List<String>): String {
        return when (items.size) {
            0 -> ""
            1 -> items[0]
            2 -> "${items[0]} và ${items[1]}"
            else -> items.dropLast(1).joinToString(", ") +
                    " và ${items.last()}"
        }
    }

    private fun wordPhrase(words: List<String>): String {
        return when (words.size) {
            0 -> ""
            1 -> "từ '${words[0]}'"
            2 -> "từ '${words[0]}' và '${words[1]}'"
            else -> "các từ " +
                    words.dropLast(1).joinToString(", ") { "'$it'" } +
                    " và '${words.last()}'"
        }
    }

    // ---------------------------------------------------------
    // Microphone permission and cleanup
    // ---------------------------------------------------------

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(
            requestCode,
            permissions,
            grantResults
        )

        if (requestCode == REQUEST_RECORD_AUDIO) {
            if (
                grantResults.isNotEmpty() &&
                grantResults[0] == PackageManager.PERMISSION_GRANTED
            ) {
                startRecordingAndInference()
            } else {
                statusText.text = "Ứng dụng cần quyền microphone để ghi âm."
            }
        }
    }

    override fun onDestroy() {
        textToSpeech?.stop()
        textToSpeech?.shutdown()
        textToSpeech = null

        executor.shutdownNow()

        try {
            ortSession?.close()
        } catch (_: Exception) {
            // Ignore cleanup errors.
        }

        ortSession = null
        ortEnvironment = null

        super.onDestroy()
    }
}