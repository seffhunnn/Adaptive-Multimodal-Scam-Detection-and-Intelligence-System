/**
 * Adaptive Multimodal Scam Detection and Intelligence System
 * API Communication Layer
 * 
 * Interacts with FastAPI backend endpoints:
 *  - GET  /api/health
 *  - GET  /api/models/status
 *  - POST /api/transcribe
 *  - POST /api/analyze
 */

// Determine API host dynamically
const API_BASE = (window.location.origin && window.location.port === "8000")
  ? "" 
  : "http://localhost:8000";

export class ScamDetectionAPI {
  /**
   * Fetch backend operational health and device status.
   * @returns {Promise<Object>}
   */
  static async checkHealth() {
    try {
      const response = await fetch(`${API_BASE}/api/health`, {
        method: "GET",
        headers: { "Accept": "application/json" }
      });
      if (!response.ok) {
        throw new Error(`Health check returned status HTTP ${response.status}`);
      }
      return await response.json();
    } catch (error) {
      console.warn("Backend health check failed:", error);
      throw error;
    }
  }

  /**
   * Fetch diagnostic readiness and tensor dimensions for all models.
   * @returns {Promise<Object>}
   */
  static async getModelsStatus() {
    try {
      const response = await fetch(`${API_BASE}/api/models/status`, {
        method: "GET",
        headers: { "Accept": "application/json" }
      });
      if (!response.ok) {
        throw new Error(`Models status returned status HTTP ${response.status}`);
      }
      return await response.json();
    } catch (error) {
      console.warn("Models status check failed:", error);
      throw error;
    }
  }

  /**
   * Transcribe audio recording using local faster-whisper ASR.
   * @param {File} audioFile - Uploaded audio binary
   * @param {string|null} language - Optional ISO language code ('en', 'hi', or null)
   * @returns {Promise<Object>} Structured TranscriptionResponse
   */
  static async transcribeAudio(audioFile, language = null) {
    if (!audioFile) {
      throw new Error("No audio file provided for transcription.");
    }

    const formData = new FormData();
    formData.append("audio", audioFile, audioFile.name);
    if (language && language !== "auto") {
      formData.append("language", language);
    }

    const response = await fetch(`${API_BASE}/api/transcribe`, {
      method: "POST",
      body: formData,
      headers: { "Accept": "application/json" }
    });

    if (!response.ok) {
      let errorMessage = `Transcription error HTTP ${response.status}`;
      try {
        const errorData = await response.json();
        if (errorData.detail) {
          errorMessage = typeof errorData.detail === "string" 
            ? errorData.detail 
            : JSON.stringify(errorData.detail);
        }
      } catch (_) {
        // Fallback
      }
      throw new Error(errorMessage);
    }

    return await response.json();
  }

  /**
   * Submit audio file and/or transcript for multimodal scam classification.
   * Supports Mode A (Audio Only), Mode B (Transcript Only), and Mode C (Multimodal).
   * @param {File|null} audioFile - Uploaded audio binary (optional in Mode B)
   * @param {string|null} transcriptText - Optional dialogue transcript
   * @param {string|null} language - Optional language hint ('en', 'hi', or null)
   * @param {boolean} useAsr - Whether backend should auto-transcribe if transcript omitted
   * @param {string|null} transcriptSource - Source tag ('asr_auto', 'user_edited', 'manual')
   * @param {string} mode - Operational mode ('auto', 'multimodal', 'audio_only', 'transcript_only')
   * @returns {Promise<Object>} Structured AnalysisResponse
   */
  static async analyzeCall(
    audioFile = null,
    transcriptText = null,
    language = null,
    useAsr = true,
    transcriptSource = null,
    mode = "auto",
    modelSuite = "canonical"
  ) {
    if (!audioFile && (!transcriptText || transcriptText.trim().length === 0)) {
      throw new Error("Either audio recording or dialogue transcript must be provided for analysis.");
    }

    const formData = new FormData();
    if (audioFile) {
      formData.append("audio", audioFile, audioFile.name);
    }

    if (transcriptText && transcriptText.trim().length > 0) {
      formData.append("transcript", transcriptText.trim());
    }

    if (language && language !== "auto") {
      formData.append("language", language);
    }

    formData.append("use_asr", useAsr ? "true" : "false");

    if (transcriptSource) {
      formData.append("transcript_source", transcriptSource);
    }

    formData.append("mode", mode);

    if (modelSuite) {
      formData.append("model_suite", modelSuite);
    }

    const response = await fetch(`${API_BASE}/api/analyze`, {
      method: "POST",
      body: formData,
      headers: { "Accept": "application/json" }
    });

    if (!response.ok) {
      let errorMessage = `Server error HTTP ${response.status}`;
      try {
        const errorData = await response.json();
        if (errorData.detail) {
          errorMessage = typeof errorData.detail === "string" 
            ? errorData.detail 
            : JSON.stringify(errorData.detail);
        }
      } catch (_) {
        // Fallback to generic message
      }
      throw new Error(errorMessage);
    }

    return await response.json();
  }
}
