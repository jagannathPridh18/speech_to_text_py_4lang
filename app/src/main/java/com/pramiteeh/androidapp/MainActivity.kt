package com.pramiteeh.androidapp

import android.Manifest
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Bundle
import android.text.method.ScrollingMovementMethod
import android.util.Log
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import com.google.android.material.button.MaterialButton
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import kotlin.concurrent.thread

private const val TAG = "pramiteeh.androidapp"
private const val REQUEST_RECORD_AUDIO_PERMISSION = 200

class MainActivity : AppCompatActivity() {
    private val permissions: Array<String> = arrayOf(Manifest.permission.RECORD_AUDIO)

    private lateinit var recognizer: OnlineRecognizer
    private var audioRecord: AudioRecord? = null
    private lateinit var recordButton: MaterialButton // Changed to MaterialButton
    private lateinit var resultTextView: TextView // Renamed from textView
    private var recordingThread: Thread? = null

    private val audioSource = MediaRecorder.AudioSource.MIC
    private val sampleRateInHz = 16000
    private val channelConfig = AudioFormat.CHANNEL_IN_MONO

    // Note: We don't use AudioFormat.ENCODING_PCM_FLOAT
    // since the AudioRecord.read(float[]) needs API level >= 23
    // but we are targeting API level >= 21
    private val audioFormat = AudioFormat.ENCODING_PCM_16BIT
    private var idx: Int = 0
    private var lastText: String = ""

    @Volatile
    private var isRecording: Boolean = false

    override fun onRequestPermissionsResult(
        requestCode: Int, permissions: Array<String>, grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        val permissionToRecordAccepted = if (requestCode == REQUEST_RECORD_AUDIO_PERMISSION) {
            grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED
        } else {
            false
        }

        if (!permissionToRecordAccepted) {
            Log.e(TAG, "Audio record permission was not granted.")
            // Optionally, show a message to the user before finishing
            finish()
        } else {
            Log.i(TAG, "Audio record permission granted.")
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        // Request permissions right away
        ActivityCompat.requestPermissions(this, permissions, REQUEST_RECORD_AUDIO_PERMISSION)

        Log.i(TAG, "Initializing model...")
        initModel()
        Log.i(TAG, "Model initialization finished.")

        // Use the new IDs from the stylish layout
        recordButton = findViewById(R.id.record_button)
        resultTextView = findViewById(R.id.result_text)

        recordButton.setOnClickListener { onRecordButtonClick() }
        resultTextView.movementMethod = ScrollingMovementMethod()

        // Set initial button text from string resources for better localization
        recordButton.setText(R.string.record)
    }

    private fun onRecordButtonClick() {
        if (!isRecording) {
            // Check for permission before starting
            if (ActivityCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
                Log.w(TAG, "Record permission not available. Requesting again.")
                ActivityCompat.requestPermissions(this, permissions, REQUEST_RECORD_AUDIO_PERMISSION)
                return
            }

            if (!initMicrophone()) {
                Log.e(TAG, "Failed to initialize microphone.")
                return
            }

            Log.i(TAG, "Microphone state: ${audioRecord?.state}")
            audioRecord?.startRecording()
            recordButton.setText(R.string.stop_recording) // Use string resource
            isRecording = true
            resultTextView.text = "" // Clear previous results
            lastText = ""
            idx = 0

            recordingThread = thread(true) {
                processSamples()
            }
            Log.i(TAG, "Started recording.")
        } else {
            isRecording = false
            // The recording thread will stop itself. Wait for it to finish.
            try {
                recordingThread?.join()
            } catch (e: InterruptedException) {
                Log.e(TAG, "Interrupted while waiting for recording thread to finish.", e)
            }
            recordingThread = null

            audioRecord?.stop()
            audioRecord?.release()
            audioRecord = null
            recordButton.setText(R.string.record) // Use string resource
            Log.i(TAG, "Stopped recording.")
        }
    }

    private fun processSamples() {
        Log.i(TAG, "Audio processing thread started.")
        // Initialize the hot words like this one word per line
        val sessionHotwords = """
        నమస్తే
        హైదర్బాద్
    """.trimIndent()
        //if you want to use hotwords in the app you need to initialize like this
        //val stream = recognizer.createStream(hotwords = sessionHotwords)

        //if not needed just initialize like this
        val stream = recognizer.createStream()


        val interval = 0.1 // 100 ms
        val bufferSize = (interval * sampleRateInHz).toInt() // in samples
        val buffer = ShortArray(bufferSize)

        while (isRecording) {
            val ret = audioRecord?.read(buffer, 0, buffer.size)
            if (ret != null && ret > 0) {
                val samples = FloatArray(ret) { buffer[it] / 32768.0f }
                stream.acceptWaveform(samples, sampleRate = sampleRateInHz)
                while (recognizer.isReady(stream)) {
                    recognizer.decode(stream)
                }

                val isEndpoint = recognizer.isEndpoint(stream)
                var text = recognizer.getResult(stream).text

                if (isEndpoint && recognizer.config.modelConfig.paraformer.encoder.isNotBlank()) {
                    val tailPaddings = FloatArray((0.8 * sampleRateInHz).toInt())
                    stream.acceptWaveform(tailPaddings, sampleRate = sampleRateInHz)
                    while (recognizer.isReady(stream)) {
                        recognizer.decode(stream)
                    }
                    text = recognizer.getResult(stream).text
                }

                var textToDisplay = lastText

                if (text.isNotBlank()) {
                    textToDisplay = if (lastText.isBlank()) {
                        "${idx}: $text"
                    } else {
                        "$lastText\n${idx}: $text"
                    }
                }

                if (isEndpoint) {
                    recognizer.reset(stream)
                    if (text.isNotBlank()) {
                        lastText = "$lastText\n${idx}: $text"
                        textToDisplay = lastText
                        idx += 1
                    }
                }

                runOnUiThread {
                    resultTextView.text = textToDisplay
                }
            }
        }
        stream.release()
        Log.i(TAG, "Audio processing thread finished.")
    }

    private fun initMicrophone(): Boolean {
        // Permission check is already done in onRecordButtonClick
        val minBufferSize = AudioRecord.getMinBufferSize(sampleRateInHz, channelConfig, audioFormat)
        Log.i(
            TAG, "Minimum buffer size: $minBufferSize bytes, which is ${minBufferSize * 1000.0f / (sampleRateInHz * 2)} ms"
        )

        audioRecord = AudioRecord(
            audioSource,
            sampleRateInHz,
            channelConfig,
            audioFormat,
            minBufferSize * 2 // Use a buffer larger than the minimum
        )

        if (audioRecord?.state == AudioRecord.STATE_INITIALIZED) {
            return true
        }
        return false
    }

    private fun initModel() {
        // This function should contain the logic to get your model configurations
        // The following is based on your provided code snippet
        val type = 0
        var ruleFsts: String? = null

        // This part was incomplete in your code. I've filled in the parameter name.
        // Make sure the file paths like "lexicon.txt" are correct in your assets.
        // val useHr = false
        // val hr = HomophoneReplacerConfig(
        //     model = "your_hr_model.onnx" // Assuming a model parameter is needed
        //     lexicon = "lexicon.txt",
        //     ruleFsts = "replace.fst",
        // )

        Log.i(TAG, "Select model type $type")
        val config = OnlineRecognizerConfig(
            featConfig = getFeatureConfig(sampleRate = sampleRateInHz, featureDim = 80),
            modelConfig = getModelConfig(type = type)!!,
            // lmConfig = getOnlineLMConfig(type = type),
            endpointConfig = getEndpointConfig(),
            enableEndpoint = true,
        )

        if (ruleFsts != null) {
            config.ruleFsts = ruleFsts
        }

        // if (useHr) {
        //    config.hr = hr
        // }

        recognizer = OnlineRecognizer(
            assetManager = application.assets,
            config = config,
        )
    }

    override fun onDestroy() {
        super.onDestroy()
        // Ensure recording is stopped and resources are released when the app is destroyed.
        if (isRecording) {
            isRecording = false
            recordingThread?.join()
        }
        audioRecord?.release()
        audioRecord = null
    }
}
