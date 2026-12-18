/**
 * Adaptive Multimodal Scam Detection and Intelligence System
 * Upload & File Selection Controller
 */

export class UploadController {
  constructor({
    dropzoneEl,
    fileInputEl,
    fileCardEl,
    fileNameEl,
    fileSpecsEl,
    fileBadgeEl,
    audioPreviewEl,
    removeFileBtn,
    transcriptInputEl,
    transcriptWordCountEl,
    transcriptCharCountEl,
    transcriptSourceBadgeEl,
    transcriptStatusTextEl,
    onError,
    onFileChange,
    onTranscriptChange
  }) {
    this.dropzoneEl = dropzoneEl;
    this.fileInputEl = fileInputEl;
    this.fileCardEl = fileCardEl;
    this.fileNameEl = fileNameEl;
    this.fileSpecsEl = fileSpecsEl;
    this.fileBadgeEl = fileBadgeEl;
    this.audioPreviewEl = audioPreviewEl;
    this.removeFileBtn = removeFileBtn;
    this.transcriptInputEl = transcriptInputEl;
    this.transcriptWordCountEl = transcriptWordCountEl;
    this.transcriptCharCountEl = transcriptCharCountEl;
    this.transcriptSourceBadgeEl = transcriptSourceBadgeEl;
    this.transcriptStatusTextEl = transcriptStatusTextEl;
    this.onError = onError;
    this.onFileChange = onFileChange;
    this.onTranscriptChange = onTranscriptChange;

    this.selectedFile = null;
    this.audioObjectUrl = null;

    // File identity and generation tracking
    this.fileGeneration = 0;
    this.currentFileId = null;

    // Transcript state & metadata tracking
    this.transcriptFileId = null;
    this.transcriptGeneration = 0;
    this.transcriptSource = null; // 'asr_auto' | 'user_edited' | 'manual' | null
    this.originalAsrText = "";
    this.detectedLanguage = null;
    this.languageConfidence = null;

    this.ALLOWED_EXTENSIONS = [".wav", ".mp3", ".aac", ".3gp", ".flac", ".ogg", ".m4a"];
    this.MAX_FILE_SIZE = 50 * 1024 * 1024; // 50 MB

    this.initListeners();
  }

  initListeners() {
    // Dropzone Click
    this.dropzoneEl.addEventListener("click", () => {
      this.fileInputEl.click();
    });

    // File Input Changed
    this.fileInputEl.addEventListener("change", (e) => {
      const file = e.target.files?.[0];
      if (file) this.handleFileSelection(file);
    });

    // Drag and Drop
    ["dragenter", "dragover"].forEach(evt => {
      this.dropzoneEl.addEventListener(evt, (e) => {
        e.preventDefault();
        e.stopPropagation();
        this.dropzoneEl.classList.add("drag-active");
      });
    });

    ["dragleave", "drop"].forEach(evt => {
      this.dropzoneEl.addEventListener(evt, (e) => {
        e.preventDefault();
        e.stopPropagation();
        this.dropzoneEl.classList.remove("drag-active");
      });
    });

    this.dropzoneEl.addEventListener("drop", (e) => {
      const file = e.dataTransfer?.files?.[0];
      if (file) this.handleFileSelection(file);
    });

    // Remove / Replace File Button
    this.removeFileBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      this.clearFile();
    });

    // Transcript live counter and user-editing detection
    this.transcriptInputEl.addEventListener("input", () => {
      this.updateTranscriptStats();
    });
  }

  getFileId(file) {
    if (!file) return null;
    return `${file.name}_${file.size}_${file.lastModified || 0}`;
  }

  handleFileSelection(file) {
    // 1. Validate file extension
    const nameLower = file.name.toLowerCase();
    const isAllowed = this.ALLOWED_EXTENSIONS.some(ext => nameLower.endsWith(ext));
    if (!isAllowed) {
      this.onError(`Unsupported format for "${file.name}". Allowed formats: WAV, MP3, AAC, 3GP, FLAC, OGG, M4A.`);
      return;
    }

    // 2. Validate file size
    if (file.size > this.MAX_FILE_SIZE) {
      this.onError(`File "${file.name}" exceeds the 50 MB size limit (${this.formatBytes(file.size)}).`);
      return;
    }

    if (file.size === 0) {
      this.onError(`File "${file.name}" is empty (0 bytes).`);
      return;
    }

    // Revoke previous audio preview URL if existing
    if (this.audioObjectUrl) {
      URL.revokeObjectURL(this.audioObjectUrl);
      this.audioObjectUrl = null;
    }

    // Update generation counter and file identity
    this.fileGeneration++;
    this.selectedFile = file;
    this.currentFileId = this.getFileId(file);
    this.audioObjectUrl = URL.createObjectURL(file);

    // Immediately invalidate previous transcript and all associated metadata
    this.clearTranscriptState();

    // Update UI elements
    const ext = nameLower.slice(nameLower.lastIndexOf("."));
    this.fileBadgeEl.textContent = ext.replace(".", "").toUpperCase();
    this.fileNameEl.textContent = file.name;
    this.fileSpecsEl.textContent = `${this.formatBytes(file.size)} • ${ext.toUpperCase()}`;
    this.audioPreviewEl.src = this.audioObjectUrl;

    // Toggle Dropzone / File Card
    this.dropzoneEl.style.display = "none";
    this.fileCardEl.classList.add("active");

    if (this.onFileChange) {
      this.onFileChange(this.selectedFile);
    }
  }

  clearFile() {
    if (this.audioObjectUrl) {
      URL.revokeObjectURL(this.audioObjectUrl);
      this.audioObjectUrl = null;
    }
    this.selectedFile = null;
    this.currentFileId = null;
    this.fileGeneration++;
    this.fileInputEl.value = "";
    this.audioPreviewEl.src = "";

    this.fileCardEl.classList.remove("active");
    this.dropzoneEl.style.display = "flex";

    // Immediately invalidate and clear previous transcript and metadata
    this.clearTranscriptState();

    if (this.onFileChange) {
      this.onFileChange(null);
    }
  }

  clearTranscriptState() {
    this.originalAsrText = "";
    this.transcriptSource = null;
    this.transcriptFileId = null;
    this.transcriptGeneration = this.fileGeneration;
    this.detectedLanguage = null;
    this.languageConfidence = null;
    this.transcriptInputEl.value = "";
    this.updateTranscriptStats();
  }

  updateTranscriptStats() {
    const text = this.transcriptInputEl.value.trim();
    const charCount = text.length;
    const words = text.length > 0 ? text.split(/\s+/).filter(Boolean).length : 0;

    this.transcriptWordCountEl.textContent = `${words} word${words === 1 ? "" : "s"}`;
    this.transcriptCharCountEl.textContent = `${charCount} char${charCount === 1 ? "" : "s"}`;

    if (!this.transcriptSourceBadgeEl || !this.transcriptStatusTextEl) return;

    if (text.length === 0) {
      this.transcriptSource = null;
      this.originalAsrText = "";
      this.transcriptFileId = null;
      this.detectedLanguage = null;
      this.languageConfidence = null;
      this.transcriptSourceBadgeEl.className = "transcript-source-badge";
      this.transcriptSourceBadgeEl.textContent = "Auto-ASR Enabled";
      this.transcriptStatusTextEl.textContent = "Will auto-transcribe on analysis if left empty";
    } else if (this.originalAsrText && text === this.originalAsrText.trim()) {
      this.transcriptSource = "asr_auto";
      const langCode = (this.detectedLanguage || "en").toUpperCase();
      const probStr = this.languageConfidence ? ` ${Math.round(this.languageConfidence * 100)}%` : "";
      this.transcriptSourceBadgeEl.className = "transcript-source-badge asr-auto";
      this.transcriptSourceBadgeEl.textContent = `Auto-ASR (${langCode}${probStr})`;
      this.transcriptStatusTextEl.textContent = "Transcribed via local Whisper ASR";
    } else if (this.originalAsrText && text !== this.originalAsrText.trim()) {
      this.transcriptSource = "user_edited";
      this.transcriptFileId = this.currentFileId;
      this.transcriptGeneration = this.fileGeneration;
      this.transcriptSourceBadgeEl.className = "transcript-source-badge user-edited";
      this.transcriptSourceBadgeEl.textContent = "User-Edited Transcript";
      this.transcriptStatusTextEl.textContent = "ASR text modified by user";
    } else {
      this.transcriptSource = "manual";
      this.transcriptFileId = this.currentFileId;
      this.transcriptGeneration = this.fileGeneration;
      this.transcriptSourceBadgeEl.className = "transcript-source-badge manual";
      this.transcriptSourceBadgeEl.textContent = "Manually Supplied";
      this.transcriptStatusTextEl.textContent = "Manual transcript active";
    }

    if (this.onTranscriptChange) {
      this.onTranscriptChange(text);
    }
  }

  setAsrTranscript(text, lang = "en", prob = 1.0, forGeneration = null) {
    // Stale response guard
    if (forGeneration !== null && forGeneration !== this.fileGeneration) {
      console.warn("Discarded stale ASR transcript from earlier file generation.");
      return false;
    }
    this.transcriptInputEl.value = text;
    this.originalAsrText = text;
    this.transcriptSource = "asr_auto";
    this.transcriptFileId = this.currentFileId;
    this.transcriptGeneration = this.fileGeneration;
    this.detectedLanguage = lang;
    this.languageConfidence = prob;

    this.updateTranscriptStats();
    return true;
  }

  setManualTranscript(text) {
    this.transcriptInputEl.value = text;
    this.originalAsrText = "";
    this.transcriptSource = "manual";
    this.transcriptFileId = this.currentFileId;
    this.transcriptGeneration = this.fileGeneration;
    this.detectedLanguage = null;
    this.languageConfidence = null;

    if (this.transcriptSourceBadgeEl) {
      this.transcriptSourceBadgeEl.className = "transcript-source-badge manual";
      this.transcriptSourceBadgeEl.textContent = "Manually Supplied";
    }
    if (this.transcriptStatusTextEl) {
      this.transcriptStatusTextEl.textContent = "Manual transcript active";
    }
    this.updateTranscriptStats();
  }

  clearTranscript() {
    this.clearTranscriptState();
  }

  setTranscript(text) {
    this.setManualTranscript(text);
  }

  hasValidTranscriptForCurrentFile() {
    if (!this.selectedFile || !this.currentFileId) return false;
    const text = this.transcriptInputEl.value.trim();
    if (!text) return false;
    return this.transcriptFileId === this.currentFileId;
  }

  getFileGeneration() {
    return this.fileGeneration;
  }

  getCurrentFileId() {
    return this.currentFileId;
  }

  getTranscriptFileId() {
    return this.transcriptFileId;
  }

  getTranscriptSource() {
    return this.transcriptSource;
  }

  formatBytes(bytes) {
    if (bytes === 0) return "0 Bytes";
    const k = 1024;
    const sizes = ["Bytes", "KB", "MB"];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + " " + sizes[i];
  }

  getSelectedFile() {
    return this.selectedFile;
  }

  getTranscript() {
    return this.transcriptInputEl.value.trim();
  }
}
