/*
 * Copyright (C) 2026 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.google.android.filament.cppviewer

import android.app.Activity
import android.os.Build
import android.os.Bundle
import android.util.Log
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.View
import android.view.ViewGroup
import android.view.WindowInsets
import android.view.WindowInsetsController
import android.view.WindowManager
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.ProgressBar
import android.widget.Spinner
import android.widget.Toast


class MainActivity : Activity() {

    private enum class Backend(val displayName: String, val cliName: String) {
        OPENGL("OpenGL", "opengl"),
        VULKAN("Vulkan", "vulkan");

        override fun toString(): String = displayName

        companion object {
            fun fromExtra(value: String): Backend? =
                entries.firstOrNull { it.cliName.equals(value, ignoreCase = true) }
        }
    }

    companion object {
        private const val TAG = "CppViewer"
        private const val EXTRA_SAMPLE = "sample"
        private const val EXTRA_BACKEND = "backend"
    }

    private lateinit var surfaceView: SurfaceView
    private lateinit var loadingIndicator: ProgressBar
    private lateinit var sampleSpinner: Spinner
    private lateinit var backendSpinner: Spinner
    private lateinit var renderThread: SampleRenderThread

    // The generation of the most recent loadSelectedSample() request. The loading indicator is
    // hidden only when this request finishes, so results from superseded requests are ignored.
    private var currentGeneration = 0

    private lateinit var samples: List<String>
    private val backends: List<Backend> = Backend.entries
    private var loadedSample: String? = null
    private var loadedBackend: Backend? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            window.attributes.layoutInDisplayCutoutMode =
                WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
        }

        setContentView(R.layout.activity_main)
        hideSystemUI()

        samples = SampleAppDispatcher.getSampleNames().toList()

        surfaceView = findViewById(R.id.surface_view)
        loadingIndicator = findViewById(R.id.loading_indicator)

        renderThread = SampleRenderThread(
            assets,
            onFirstFrame = { gen -> onSampleReady(gen) },
            onLoadFailed = { gen ->
                Log.e(TAG, "Sample failed to load")
                if (!isDestroyed && gen == currentGeneration) {
                    Toast.makeText(
                        this,
                        "Failed to load $loadedSample (${loadedBackend?.displayName})",
                        Toast.LENGTH_SHORT
                    ).show()
                }
                onSampleReady(gen)
            },
        )

        sampleSpinner = findViewById(R.id.sample_spinner)
        backendSpinner = findViewById(R.id.backend_spinner)
        setupSpinner(sampleSpinner, samples)
        setupSpinner(backendSpinner, backends)

        // Allows launching a specific sample and/or backend, for example:
        //   adb shell am start -n com.google.android.filament.cppviewer/.MainActivity \
        //       --es sample suzanne --es backend vulkan
        intent.getStringExtra(EXTRA_SAMPLE)?.let { name ->
            val index = samples.indexOf(name)
            if (index >= 0) {
                sampleSpinner.setSelection(index, false)
            } else {
                Log.w(TAG, "Unknown sample '$name'; available samples: $samples")
            }
        }
        intent.getStringExtra(EXTRA_BACKEND)?.let { name ->
            val backend = Backend.fromExtra(name)
            if (backend != null) {
                backendSpinner.setSelection(backends.indexOf(backend), false)
            } else {
                Log.w(TAG, "Unknown backend '$name'; available backends: ${backends.map { it.cliName }}")
            }
        }

        val selectionListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>, view: View?, position: Int, id: Long) {
                loadSelectedSample()
            }
            override fun onNothingSelected(parent: AdapterView<*>) {}
        }
        sampleSpinner.onItemSelectedListener = selectionListener
        backendSpinner.onItemSelectedListener = selectionListener

        surfaceView.holder.addCallback(object : SurfaceHolder.Callback {
            override fun surfaceCreated(holder: SurfaceHolder) {
                renderThread.surfaceCreated(holder.surface)
            }

            override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
                renderThread.surfaceChanged(width, height)
            }

            override fun surfaceDestroyed(holder: SurfaceHolder) {
                // Blocks until the render thread has stopped using the surface.
                renderThread.surfaceDestroyed()
            }
        })

        surfaceView.setOnTouchListener { _, event ->
            renderThread.touchEvent(event.actionMasked, event.x, event.y)
            true
        }
    }

    private fun <T> setupSpinner(spinner: Spinner, items: List<T>) {
        // The spinner reserves room for the dropdown arrow at its end. Padding the start of the
        // selected item by the same amount centers the label across the whole bar. The
        // spinner's own padding is left alone, because it also positions the dropdown list.
        val arrowSpace = spinner.paddingEnd - spinner.paddingStart
        val adapter = object : ArrayAdapter<T>(
            this, android.R.layout.simple_spinner_item, items) {
            override fun getView(position: Int, convertView: View?, parent: ViewGroup): View {
                val view = super.getView(position, convertView, parent)
                // Recycled views already carry the extra padding.
                if (convertView == null) {
                    view.setPaddingRelative(view.paddingStart + arrowSpace, view.paddingTop,
                        view.paddingEnd, view.paddingBottom)
                }
                return view
            }
        }
        adapter.setDropDownViewResource(R.layout.spinner_dropdown_item)
        spinner.adapter = adapter
    }

    private fun loadSelectedSample() {
        val sampleIndex = sampleSpinner.selectedItemPosition
        val backendIndex = backendSpinner.selectedItemPosition
        if (sampleIndex !in samples.indices || backendIndex !in backends.indices) {
            return
        }
        val sample = samples[sampleIndex]
        val backend = backends[backendIndex]
        if (sample == loadedSample && backend == loadedBackend) {
            return
        }
        loadedSample = sample
        loadedBackend = backend
        currentGeneration = renderThread.loadSample(sample, backend.cliName)
        loadingIndicator.visibility = View.VISIBLE
    }

    private fun onSampleReady(generation: Int) {
        if (!isDestroyed && generation == currentGeneration) {
            loadingIndicator.visibility = View.GONE
        }
    }

    override fun onResume() {
        super.onResume()
        renderThread.resume()
    }

    override fun onPause() {
        super.onPause()
        renderThread.pause()
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (hasFocus) {
            hideSystemUI()
        }
    }

    @Suppress("DEPRECATION")
    private fun hideSystemUI() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            window.setDecorFitsSystemWindows(false)
            val controller = window.insetsController ?: window.decorView.windowInsetsController
            controller?.let {
                it.hide(WindowInsets.Type.statusBars() or WindowInsets.Type.navigationBars())
                it.systemBarsBehavior =
                    WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
            }
        } else {
            window.decorView.systemUiVisibility = (
                View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY
                or View.SYSTEM_UI_FLAG_LAYOUT_STABLE
                or View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION
                or View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN
                or View.SYSTEM_UI_FLAG_HIDE_NAVIGATION
                or View.SYSTEM_UI_FLAG_FULLSCREEN
            )
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        // Destroys the sample on the render thread without blocking the UI thread.
        renderThread.quit()
    }
}
