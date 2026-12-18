/**
 * Adaptive Multimodal Scam Detection and Intelligence System
 * Main Application Orchestrator — User-Friendly Auto-Routing
 */

import { ScamDetectionAPI } from "./api.js?v=20261121d";
import { UploadController } from "./upload.js?v=20261121d";
import { ResultsRenderer } from "./results.js?v=20261121d";

class ScamDetectionApp {
  constructor() {
    this.isAnalyzing = false;

    // Default to Canonical Six-Model Suite (Original Adaptive Reliability Fusion + 5 Models).
    // Supported model suites: 'canonical', 'strategy_c', 'baseline', 'control'.
    // Developer override via URL parameter ?suite=... or ?dev=true
    const urlParams = new URLSearchParams(window.location.search);
    const suiteParam = urlParams.get("suite");
    const devParam = urlParams.get("dev");
    this.selectedSuite = suiteParam || (devParam === "true" ? "baseline" : "canonical");

    this.initDOMElements();

    this.uploadCtrl = new UploadController({
      dropzoneEl: this.dropzoneEl,
      fileInputEl: this.fileInputEl,
      fileCardEl: this.fileCardEl,
      fileNameEl: this.fileNameEl,
      fileSpecsEl: this.fileSpecsEl,
      fileBadgeEl: this.fileBadgeEl,
      audioPreviewEl: this.audioPreviewEl,
      removeFileBtn: this.removeFileBtn,
      transcriptInputEl: this.transcriptInputEl,
      transcriptWordCountEl: this.transcriptWordCountEl,
      transcriptCharCountEl: this.transcriptCharCountEl,
      transcriptSourceBadgeEl: this.transcriptSourceBadgeEl,
      transcriptStatusTextEl: this.transcriptStatusTextEl,
      onError: (msg) => this.showError(msg),
      onFileChange: (file) => this.handleFileChange(file),
      onTranscriptChange: () => this.updateAnalyzeButtonState(),
    });

    this.resultsRenderer = new ResultsRenderer({
      containerEl: this.resultsContainerEl,
    });

    this.initNavigation();
    this.initSampleSelectors();
    this.initASRControls();
    this.initSubmission();
    this.checkBackendHealth();
    this.updateAnalyzeButtonState();
  }

  initDOMElements() {
    // Engine Status
    this.engineStatusPill = document.getElementById("engineStatusPill");
    this.engineStatusDot = document.getElementById("engineStatusDot");
    this.engineStatusText = document.getElementById("engineStatusText");

    // Views & Nav
    this.viewAnalyze = document.getElementById("viewAnalyze");
    this.viewGuide = document.getElementById("viewGuide");
    this.viewPrivacy = document.getElementById("viewPrivacy");
    this.navTabBtns = document.querySelectorAll(".site-header .nav-tab-btn");

    // Upload Elements
    this.dropzoneEl = document.getElementById("audioDropzone");
    this.fileInputEl = document.getElementById("audioFileInput");
    this.fileCardEl = document.getElementById("fileSelectedCard");
    this.fileNameEl = document.getElementById("selectedFileName");
    this.fileSpecsEl = document.getElementById("selectedFileSpecs");
    this.fileBadgeEl = document.getElementById("selectedFileBadge");
    this.audioPreviewEl = document.getElementById("audioPreview");
    this.removeFileBtn = document.getElementById("removeFileBtn");

    // Transcript Elements & ASR Controls
    this.transcriptInputEl = document.getElementById("transcriptInput");
    this.transcriptWordCountEl = document.getElementById("transcriptWordCount");
    this.transcriptCharCountEl = document.getElementById("transcriptCharCount");
    this.transcriptSourceBadgeEl = document.getElementById("transcriptSourceBadge");
    this.transcriptStatusTextEl = document.getElementById("transcriptStatusText");
    this.asrLanguageSelect = document.getElementById("asrLanguageSelect");
    this.transcribeNowBtn = document.getElementById("transcribeNowBtn");
    this.transcribeBtnSpinner = document.getElementById("transcribeBtnSpinner");
    this.transcribeBtnText = document.getElementById("transcribeBtnText");
    this.clearTranscriptBtn = document.getElementById("clearTranscriptBtn");

    // Action Elements
    this.analyzeBtn = document.getElementById("analyzeBtn");
    this.errorBanner = document.getElementById("errorBanner");
    this.errorMessageText = document.getElementById("errorMessageText");
    this.processingCard = document.getElementById("processingCard");
    this.processingStepList = document.getElementById("processingStepsList");
    this.resultsContainerEl = document.getElementById("resultsContainer");

    // Sample buttons
    this.sampleLegitBtn = document.getElementById("sampleLegitBtn");
    this.sampleScamBtn = document.getElementById("sampleScamBtn");
  }

  updateAnalyzeButtonState() {
    if (!this.analyzeBtn) return;
    const file = this.uploadCtrl ? this.uploadCtrl.getSelectedFile() : null;
    const text = this.uploadCtrl ? this.uploadCtrl.getTranscript() : "";
    const hasText = text && text.trim().length > 0;
    const hasAudio = !!file;

    // Enable if user has provided audio, text, or both
    this.analyzeBtn.disabled = !hasAudio && !hasText;

    const btnTextSpan = this.analyzeBtn.querySelector("span:first-child");
    if (btnTextSpan) {
      btnTextSpan.textContent = "Analyse Conversation";
    }
  }

  initASRControls() {
    if (this.transcribeNowBtn) {
      this.transcribeNowBtn.disabled = true;
      this.transcribeNowBtn.addEventListener("click", async () => {
        const file = this.uploadCtrl.getSelectedFile();
        if (!file) {
          this.showError("Please upload an audio file before transcribing.");
          return;
        }

        const runGeneration = this.uploadCtrl.getFileGeneration();
        const lang = this.asrLanguageSelect ? this.asrLanguageSelect.value : "auto";
        this.setTranscribing(true);
        this.clearError();

        try {
          const res = await ScamDetectionAPI.transcribeAudio(file, lang);
          if (runGeneration !== this.uploadCtrl.getFileGeneration()) {
            console.warn("Discarding ASR response because audio file was replaced.");
            return;
          }

          if (res.transcript && res.transcript.trim().length > 0) {
            this.uploadCtrl.setAsrTranscript(
              res.transcript,
              res.detected_language,
              res.language_probability,
              runGeneration
            );
          } else {
            this.showError("Speech recognition did not detect intelligible speech in this audio.");
          }
        } catch (err) {
          if (runGeneration === this.uploadCtrl.getFileGeneration()) {
            console.error("Transcription error:", err);
            this.showError(err.message || "ASR transcription failed.");
          }
        } finally {
          if (runGeneration === this.uploadCtrl.getFileGeneration()) {
            this.setTranscribing(false);
          }
        }
      });
    }

    if (this.clearTranscriptBtn) {
      this.clearTranscriptBtn.addEventListener("click", () => {
        this.uploadCtrl.clearTranscript();
        this.updateAnalyzeButtonState();
      });
    }
  }

  setTranscribing(isTranscribing) {
    if (!this.transcribeNowBtn) return;
    this.transcribeNowBtn.disabled = isTranscribing;
    if (this.transcribeBtnSpinner) {
      this.transcribeBtnSpinner.style.display = isTranscribing ? "inline-block" : "none";
    }
    if (this.transcribeBtnText) {
      this.transcribeBtnText.textContent = isTranscribing ? "Transcribing..." : "⚡ Re-transcribe";
    }
  }

  initNavigation() {
    this.navTabBtns.forEach(btn => {
      btn.addEventListener("click", () => {
        const targetView = btn.dataset.view;
        this.navTabBtns.forEach(b => b.classList.remove("active"));
        btn.classList.add("active");

        [this.viewAnalyze, this.viewGuide, this.viewPrivacy].forEach(v => {
          if (v) v.classList.remove("active");
        });

        if (targetView === "analyze" && this.viewAnalyze) this.viewAnalyze.classList.add("active");
        if (targetView === "guide" && this.viewGuide) this.viewGuide.classList.add("active");
        if (targetView === "privacy" && this.viewPrivacy) this.viewPrivacy.classList.add("active");
      });
    });
  }

  initSampleSelectors() {
    if (this.sampleLegitBtn) {
      this.sampleLegitBtn.addEventListener("click", () => {
        this.loadSample({
          name: "pharmacy_refill_legit.wav",
          transcript: (
            "This message is from your local pharmacy, HealthPlus. Your prescription refill " +
            "for item D-42 is now ready for pickup. Please collect it before 7 PM on Friday, " +
            "or call us back to arrange home delivery."
          ),
          tone: "legit"
        });
      });
    }

    if (this.sampleScamBtn) {
      this.sampleScamBtn.addEventListener("click", () => {
        this.loadSample({
          name: "bank_fraud_alert_scam.wav",
          transcript: (
            "Urgent security notice from Bank Security Department. Your account has been suspended " +
            "due to suspicious fraudulent transfers. Press 1 immediately or transfer funds to " +
            "our safe government vault to prevent total asset seizure."
          ),
          tone: "scam"
        });
      });
    }
  }

  loadSample({ name, transcript, tone }) {
    this.clearError();
    const syntheticWavBlob = this.createSyntheticWavBlob(tone === "scam" ? 440 : 330, 2.5);
    const sampleFile = new File([syntheticWavBlob], name, { type: "audio/wav" });
    this.uploadCtrl.handleFileSelection(sampleFile);
    this.uploadCtrl.setManualTranscript(transcript);
    this.updateAnalyzeButtonState();
  }

  createSyntheticWavBlob(freq, durationSec) {
    const sampleRate = 16000;
    const numSamples = Math.floor(sampleRate * durationSec);
    const buffer = new ArrayBuffer(44 + numSamples * 2);
    const view = new DataView(buffer);

    this.writeString(view, 0, "RIFF");
    view.setUint32(4, 36 + numSamples * 2, true);
    this.writeString(view, 8, "WAVE");

    this.writeString(view, 12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); // PCM
    view.setUint16(22, 1, true); // Mono
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);

    this.writeString(view, 36, "data");
    view.setUint32(40, numSamples * 2, true);

    let offset = 44;
    for (let i = 0; i < numSamples; i++) {
      const sample = Math.sin((2 * Math.PI * freq * i) / sampleRate) * 0.4;
      const intSample = Math.max(-32768, Math.min(32767, Math.floor(sample * 32767)));
      view.setInt16(offset, intSample, true);
      offset += 2;
    }

    return new Blob([buffer], { type: "audio/wav" });
  }

  writeString(view, offset, string) {
    for (let i = 0; i < string.length; i++) {
      view.setUint8(offset + i, string.charCodeAt(i));
    }
  }

  handleFileChange(file) {
    this.clearError();
    this.updateAnalyzeButtonState();
    if (this.transcribeNowBtn) {
      this.transcribeNowBtn.disabled = !file;
    }
    if (this.resultsContainerEl) {
      this.resultsContainerEl.innerHTML = "";
    }
  }

  initSubmission() {
    if (this.analyzeBtn) {
      this.analyzeBtn.addEventListener("click", async () => {
        await this.runAnalysis();
      });
    }
  }

  /**
   * Automatic Inference Routing:
   *  - Audio only -> Audio CNN inference.
   *  - Transcript only -> DistilBERT inference.
   *  - Audio + transcript -> Adaptive Multimodal Fusion.
   *  - Audio with no supplied transcript -> Local Whisper ASR; if speech detected -> Multimodal; else fallback to Audio CNN.
   *  - If one modality fails -> Graceful fallback with clear notice.
   */
  async runAnalysis() {
    if (this.isAnalyzing) return;
    this.clearError();

    const file = this.uploadCtrl.getSelectedFile();
    const transcript = this.uploadCtrl.getTranscript();
    const hasAudio = !!file;
    const hasText = transcript && transcript.trim().length > 0;

    if (!hasAudio && !hasText) {
      this.showError("Please upload an audio recording or enter a dialogue transcript before analyzing.");
      return;
    }

    this.isAnalyzing = true;
    this.setProcessing(true);

    const runGeneration = this.uploadCtrl.getFileGeneration();
    const lang = this.asrLanguageSelect ? this.asrLanguageSelect.value : "auto";

    try {
      this.updateStep(1); // Step 1: Input Validation
      this.setStepLabel(1, "Validating input recording and dialogue text...");
      await new Promise(r => setTimeout(r, 60));

      // =======================================================================
      // ROUTE 1: Transcript Only (No Audio Provided)
      // =======================================================================
      if (!hasAudio && hasText) {
        this.updateStep(2);
        this.setStepLabel(2, "Tokenizing conversational transcript...");
        await new Promise(r => setTimeout(r, 60));

        this.updateStep(3);
        this.setStepLabel(3, "Evaluating DistilBERT conversational language model...");

        const source = this.uploadCtrl.getTranscriptSource() || "manual";
        const result = await ScamDetectionAPI.analyzeCall(
          null,
          transcript,
          null,
          false,
          source,
          "transcript_only",
          this.selectedSuite
        );

        if (runGeneration !== this.uploadCtrl.getFileGeneration()) return;
        this.updateStep(4);
        this.setStepLabel(4, "Compiling dialogue risk assessment...");
        this.setProcessing(false);
        this.resultsRenderer.render(result);
        return;
      }

      // =======================================================================
      // ROUTE 2 & 3: Audio Provided (With or Without Transcript)
      // =======================================================================
      let effectiveTranscript = hasText ? transcript.trim() : null;
      let transcriptSource = hasText ? (this.uploadCtrl.getTranscriptSource() || "manual") : null;

      // If audio provided but NO transcript supplied -> Automatically invoke Whisper ASR
      if (!hasText) {
        this.updateStep(2);
        this.setStepLabel(2, "Transcribing speech via local Whisper speech-to-text...");

        try {
          const asrRes = await ScamDetectionAPI.transcribeAudio(file, lang);
          if (runGeneration !== this.uploadCtrl.getFileGeneration()) return;

          if (asrRes.status === "success" && asrRes.transcript && asrRes.transcript.trim().length > 0) {
            effectiveTranscript = asrRes.transcript.trim();
            transcriptSource = "asr_auto";
            this.uploadCtrl.setAsrTranscript(
              effectiveTranscript,
              asrRes.detected_language,
              asrRes.language_probability,
              runGeneration
            );
          } else {
            console.warn("ASR returned empty speech; falling back to acoustic branch.");
          }
        } catch (asrErr) {
          console.warn("ASR unavailable or failed; proceeding with acoustic analysis:", asrErr);
        }
      }

      if (runGeneration !== this.uploadCtrl.getFileGeneration()) return;

      // Check if we have both modalities for Multimodal Fusion
      if (effectiveTranscript && effectiveTranscript.length > 0) {
        // Full Multimodal Analysis
        this.updateStep(2);
        this.setStepLabel(2, "Extracting acoustic spectrograms and tokenizing text...");
        await new Promise(r => setTimeout(r, 60));

        this.updateStep(3);
        this.setStepLabel(3, "Evaluating acoustic, lexical, and multimodal neural networks...");

        const result = await ScamDetectionAPI.analyzeCall(
          file,
          effectiveTranscript,
          lang,
          true,
          transcriptSource,
          "multimodal",
          this.selectedSuite
        );

        if (runGeneration !== this.uploadCtrl.getFileGeneration()) return;

        this.updateStep(4);
        this.setStepLabel(4, "Compiling multi-model scam risk assessment and explanation...");
        this.setProcessing(false);
        this.resultsRenderer.render(result);

      } else {
        // Single-Modality Fallback: Audio Only
        this.updateStep(2);
        this.setStepLabel(2, "Extracting acoustic log-Mel spectrograms...");
        await new Promise(r => setTimeout(r, 60));

        this.updateStep(3);
        this.setStepLabel(3, "Evaluating Audio 2D CNN acoustic model...");

        const result = await ScamDetectionAPI.analyzeCall(
          file,
          null,
          null,
          false,
          null,
          "audio_only",
          this.selectedSuite
        );

        if (runGeneration !== this.uploadCtrl.getFileGeneration()) return;

        this.updateStep(4);
        this.setStepLabel(4, "Compiling acoustic risk assessment and explanation...");
        this.setProcessing(false);
        this.resultsRenderer.render(result);
      }

    } catch (err) {
      console.error("Analysis execution error:", err);
      this.setProcessing(false);
      this.showError(err.message || "Failed to complete call analysis.");
    } finally {
      this.isAnalyzing = false;
      this.setProcessing(false);
    }
  }

  updateStep(activeStepIndex) {
    if (!this.processingStepList) return;
    const items = this.processingStepList.querySelectorAll(".step-item");
    items.forEach((item, idx) => {
      const stepNum = idx + 1;
      item.classList.remove("active", "done");
      if (stepNum < activeStepIndex) {
        item.classList.add("done");
      } else if (stepNum === activeStepIndex) {
        item.classList.add("active");
      }
    });
  }

  setStepLabel(stepIndex, labelText) {
    const stepEl = document.getElementById(`step${stepIndex}`);
    if (stepEl) stepEl.textContent = labelText;
  }

  setProcessing(isProcessing) {
    if (!this.analyzeBtn) return;
    this.analyzeBtn.disabled = isProcessing;
    if (isProcessing) {
      this.processingCard.classList.add("active");
      this.resultsContainerEl.innerHTML = "";
    } else {
      this.processingCard.classList.remove("active");
      this.updateAnalyzeButtonState();
    }
  }

  showError(msg) {
    if (this.errorMessageText) {
      this.errorMessageText.textContent = msg;
    }
    if (this.errorBanner) {
      this.errorBanner.classList.add("active");
    }
  }

  clearError() {
    if (this.errorBanner) {
      this.errorBanner.classList.remove("active");
    }
    if (this.errorMessageText) {
      this.errorMessageText.textContent = "";
    }
  }

  async checkBackendHealth() {
    try {
      const health = await ScamDetectionAPI.checkHealth();
      if (health.api_status === "healthy" && health.models_loaded) {
        this.engineStatusDot.className = "status-dot ready";
        const dev = health.cuda_available ? "GPU" : "CPU";
        this.engineStatusText.textContent = `Engine: Ready (${dev})`;
      } else {
        this.engineStatusDot.className = "status-dot degraded";
        this.engineStatusText.textContent = "Engine: Models Initializing...";
      }
    } catch (_) {
      this.engineStatusDot.className = "status-dot offline";
      this.engineStatusText.textContent = "Engine: Offline";
    }
  }
}

// Instantiate on DOMContentLoaded
document.addEventListener("DOMContentLoaded", () => {
  window.vishguardApp = new ScamDetectionApp();
});
