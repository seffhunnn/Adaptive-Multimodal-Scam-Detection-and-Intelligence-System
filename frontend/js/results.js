/**
 * Adaptive Multimodal Scam Detection and Intelligence System
 * Results Renderer: Multi-Model Results Dashboard & Technical Telemetry
 */

export class ResultsRenderer {
  constructor({ containerEl }) {
    this.containerEl = containerEl;
  }

  /**
   * Render the multi-model results payload with expandable technical telemetry.
   * Supports 7-model comparison suite, TF-ARF primary model, and downstream abstention.
   * @param {Object} data - AnalysisResponse from backend
   */
  render(data) {
    if (!data || data.processing_status !== "success") {
      this.renderError(data?.errors?.[0] || "Analysis did not return a successful status.");
      return;
    }

    const primaryModality = (data.adaptive_fusion && data.adaptive_fusion.available)
      ? data.adaptive_fusion
      : (data.audio_cnn && data.audio_cnn.available ? data.audio_cnn : data.distilbert_text);

    const primaryModelName = (data.adaptive_fusion && data.adaptive_fusion.available)
      ? "Original Adaptive Reliability Fusion (12-D)"
      : (data.audio_cnn && data.audio_cnn.available ? "AudioScamCNN (Custom 4-block CNN)" : "DistilBERT Transcript Classifier");

    const scamProb = primaryModality?.scam_probability ?? null;
    const isAbstained = Boolean(data.is_abstain || primaryModality?.status === "abstained" || primaryModality?.risk_tier === "abstain");
    const scamProbPercent = scamProb != null ? (scamProb * 100).toFixed(1) : "—";

    // Determine Analysis Modality Label
    const isMultimodal = (data.audio_cnn?.available || data.audio_resnet?.available) && data.distilbert_text?.available;
    const isAudioOnly = (data.audio_cnn?.available || data.audio_resnet?.available) && !data.distilbert_text?.available;
    const isTranscriptOnly = !(data.audio_cnn?.available || data.audio_resnet?.available) && data.distilbert_text?.available;

    // Evaluate Modality Agreement vs Disagreement
    const consensusInfo = this.evaluateConsensus(data);

    // -------------------------------------------------------------------------
    // 1. Primary Decision Verdict & Classification Tier (Level 1)
    // -------------------------------------------------------------------------
    let riskTier = "uncertain";
    let riskTitle = "Borderline / Review Recommended";
    let riskExplanation = (
      "The analysis produced inconclusive or borderline risk indicators (between 35% and 65%). " +
      "Features are ambiguous or the conversational dialogue presents mixed signals. " +
      "We recommend verifying the caller's identity through an official phone number before taking action."
    );

    if (isAbstained) {
      riskTier = "abstain";
      riskTitle = "Abstained — Insufficient Evidence";
      riskExplanation = (
        data.abstain_reason ||
        "Signal quality or conversational context is insufficient to issue a reliable automated fraud verdict. " +
        "Please supply a clearer recording or a fuller dialogue transcript."
      );
    } else if ((scamProb != null && scamProb > 0.65) || data.overall_classification === "Elevated Scam Risk") {
      riskTier = "scam";
      riskTitle = "Likely Scam (Elevated Risk Detected)";

      if (consensusInfo.type === "disagreement") {
        riskExplanation = (
          "A noticeable contradiction was detected between the caller's spoken words and voice audio patterns. " +
          "The system carefully balanced both signals to produce this overall elevated risk score. " +
          "We strongly advise caution and independent verification before sharing personal details or sending money."
        );
      } else if (consensusInfo.type === "single_modality" || consensusInfo.type === "notice") {
        if (isTranscriptOnly) {
          riskExplanation = (
            `Conversational dialogue analysis detected linguistic patterns characteristic of fraudulent phone scams (${scamProbPercent}% risk score). ` +
            `Analysis was evaluated using transcript text only.`
          );
        } else {
          riskExplanation = (
            `Acoustic voice analysis detected patterns characteristic of fraudulent phone communications (${scamProbPercent}% risk score). ` +
            `Analysis was evaluated using acoustic voice patterns.`
          );
        }
      } else {
        riskExplanation = (
          "The conversational dialogue and acoustic voice patterns exhibit strong indicators characteristic of fraudulent phone calls, " +
          "such as artificial urgency, authority impersonation, or abnormal vocal cadence. " +
          "Do not share sensitive credentials, OTPs, or transfer funds."
        );
      }
    } else if ((scamProb != null && scamProb < 0.35) || data.overall_classification === "Likely Legitimate") {
      riskTier = "legitimate";
      riskTitle = "Likely Legitimate (Low Risk)";
      if (isTranscriptOnly) {
        riskExplanation = (
          "Conversational dialogue language aligns closely with legitimate telephone communications. " +
          "No high-risk fraud markers or coercive pressure tactics were identified."
        );
      } else if (isAudioOnly) {
        riskExplanation = (
          "Acoustic voice features align closely with legitimate telephone communications. " +
          "No high-risk acoustic scam patterns were identified."
        );
      } else {
        riskExplanation = (
          "Conversational language and acoustic voice features align closely with legitimate telephone communications. " +
          "No high-risk fraud markers or coercive pressure tactics were identified."
        );
      }
    }

    let analysisBadgeText = "Multimodal Analysis (Voice + Transcript)";
    let analysisBadgeClass = "multimodal";
    if (isAudioOnly) {
      analysisBadgeText = "Audio-Only Analysis (Voice Patterns)";
      analysisBadgeClass = "audio-only";
    } else if (isTranscriptOnly) {
      analysisBadgeText = "Transcript-Only Analysis (Dialogue Text)";
      analysisBadgeClass = "transcript-only";
    }

    // -------------------------------------------------------------------------
    // 2. Modality Influence Panel
    // -------------------------------------------------------------------------
    const weightAudio = data.adaptive_weight_audio;
    const weightText = data.adaptive_weight_text;

    let contributionHtml = "";
    if (isMultimodal && weightAudio != null && weightText != null) {
      const waPercent = (weightAudio * 100).toFixed(1);
      const wtPercent = (weightText * 100).toFixed(1);
      contributionHtml = `
        <div class="adaptive-contribution-panel">
          <div class="contribution-meta-row">
            <span class="contribution-title">Modality Influence</span>
            <div class="contribution-badges">
              <span class="contrib-pill audio-pill">Audio contribution: <strong>${waPercent}%</strong></span>
              <span class="contrib-pill text-pill">Transcript contribution: <strong>${wtPercent}%</strong></span>
            </div>
          </div>
          <div class="contribution-bar-track" title="Modality allocation: Audio ${waPercent}% vs Transcript ${wtPercent}%">
            <div class="contrib-bar-audio" style="width: ${waPercent}%;"></div>
            <div class="contrib-bar-text" style="width: ${wtPercent}%;"></div>
          </div>
          <div class="contribution-subtext">
            <span>Adaptive fusion dynamically balances vocal patterns and dialogue text based on input reliability.</span>
            ${data.modality_disagreement != null ? `<span>Modality divergence: <strong>${(data.modality_disagreement * 100).toFixed(1)}%</strong></span>` : ''}
          </div>
        </div>
      `;
    } else if (isAudioOnly) {
      contributionHtml = `
        <div class="adaptive-contribution-panel single">
          <div class="contribution-meta-row">
            <span class="contribution-title">Modality Influence</span>
            <div class="contribution-badges">
              <span class="contrib-pill audio-pill">Audio contribution: <strong>100.0%</strong></span>
            </div>
          </div>
          <div class="contribution-subtext">
            <span>Analysis based entirely on voice frequency patterns (no dialogue transcript supplied).</span>
          </div>
        </div>
      `;
    } else if (isTranscriptOnly) {
      contributionHtml = `
        <div class="adaptive-contribution-panel single">
          <div class="contribution-meta-row">
            <span class="contribution-title">Modality Influence</span>
            <div class="contribution-badges">
              <span class="contrib-pill text-pill">Transcript contribution: <strong>100.0%</strong></span>
            </div>
          </div>
          <div class="contribution-subtext">
            <span>Analysis based entirely on conversational dialogue text (no audio recording supplied).</span>
          </div>
        </div>
      `;
    }

    // -------------------------------------------------------------------------
    // 3. Level 1: Primary Summary Card
    // -------------------------------------------------------------------------
    const metricDisplayHtml = isAbstained
      ? `
      <div class="metric-number">ABSTAIN</div>
      <div class="metric-label">
        <span>Insufficient Evidence</span>
        <span>Primary: ${primaryModelName}</span>
      </div>
    `
      : `
      <div class="metric-number">${scamProbPercent}%</div>
      <div class="metric-label">
        <span>Overall Scam Risk Score</span>
        <span>Primary: ${primaryModelName}</span>
      </div>
    `;

    const summaryCardHtml = `
      <div class="overall-result-card ${riskTier}">
        <div class="result-header-row">
          <div class="result-badge-group">
            <div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap;">
              <span class="result-level-label">Overall Assessment</span>
              <span class="analysis-type-badge ${analysisBadgeClass}">${analysisBadgeText}</span>
            </div>
            <div class="result-title">${riskTitle}</div>
            <p>${riskExplanation}</p>

            ${data.transcript_source === 'asr_auto' ? `
              <div style="margin-top: 8px; font-size: 0.8rem; color: var(--text-muted); display: flex; align-items: center; gap: 6px;">
                <span style="display: inline-block; width: 6px; height: 6px; border-radius: 50%; background: var(--accent-gold);"></span>
                <span>Speech-to-Text: <strong>Auto-Transcribed via Local Whisper</strong> (${(data.asr_detected_language || 'en').toUpperCase()}${data.asr_language_probability ? ` • ${(data.asr_language_probability * 100).toFixed(0)}% confidence` : ''})</span>
              </div>
            ` : data.transcript_source === 'user_edited' ? `
              <div style="margin-top: 8px; font-size: 0.8rem; color: var(--text-muted); display: flex; align-items: center; gap: 6px;">
                <span style="display: inline-block; width: 6px; height: 6px; border-radius: 50%; background: #3b82f6;"></span>
                <span>Speech-to-Text: <strong>User-Verified / Edited Transcript</strong></span>
              </div>
            ` : (data.transcript_provided && data.transcript_word_count) ? `
              <div style="margin-top: 8px; font-size: 0.8rem; color: var(--text-muted); display: flex; align-items: center; gap: 6px;">
                <span style="display: inline-block; width: 6px; height: 6px; border-radius: 50%; background: #a855f7;"></span>
                <span>Transcript Source: <strong>Manual Entry</strong> (${data.transcript_word_count} words)</span>
              </div>
            ` : ''}
          </div>

          <div class="result-metric-box">
            ${metricDisplayHtml}
          </div>
        </div>

        ${data.fallback_occurred ? `
          <div class="fallback-banner">
            <span aria-hidden="true">⚠️</span>
            <span><strong>Single-Modality Fallback:</strong> ${data.fallback_reason || "Analyzed via single-modality fallback."}</span>
          </div>
        ` : ''}

        ${contributionHtml}

        <div class="consensus-banner ${consensusInfo.type}">
          <span class="consensus-icon">${consensusInfo.icon}</span>
          <div>${consensusInfo.message}</div>
        </div>
      </div>
    `;

    // -------------------------------------------------------------------------
    // 4. Level 2: Six-Model Comparison Grid (Visible Directly Below Level 1)
    // -------------------------------------------------------------------------
    const level2Html = `
      <div class="level2-section">
        <div class="section-subhead">
          <div>
            <h3 class="comparison-section-title">Multi-Model Analysis &amp; Comparison Suite (6 Models)</h3>
            <p class="comparison-section-subtitle">
              Comprehensive live comparison across all six models with actual live predictions from the same uploaded inputs.
            </p>
          </div>
        </div>

        <div class="models-grid">
          ${this.renderModelCard(
            "Adaptive Reliability Fusion",
            "AUDIO + TRANSCRIPT",
            "Combines voice analysis and transcript analysis, giving more importance to whichever source appears more reliable.",
            data.adaptive_fusion,
            true,
            "PROPOSED MULTIMODAL MODEL",
            "proposed"
          )}
          ${this.renderModelCard(
            "AudioResNet18",
            "AUDIO ONLY",
            "Uses the established ResNet18 deep learning architecture, adapted to analyse audio spectrograms and identify potential scam-related voice patterns.",
            data.audio_resnet,
            false,
            "EXISTING CNN BASELINE",
            "baseline"
          )}
          ${this.renderModelCard(
            "Custom 2D Audio CNN",
            "AUDIO",
            "Uses a custom 2D CNN to analyse audio spectrograms and identify patterns associated with scam calls.",
            data.audio_cnn,
            false
          )}
          ${this.renderModelCard(
            "DistilBERT Transcript Classifier",
            "TRANSCRIPT",
            "Reads the conversation transcript and identifies suspicious language, misleading claims and scam-related requests.",
            data.distilbert_text,
            false
          )}
          ${this.renderModelCard(
            "Confidence-Aware Late Fusion",
            "AUDIO + TRANSCRIPT",
            "Combines the audio model's and text model's predictions using their confidence scores.",
            data.late_fusion,
            false
          )}
          ${this.renderModelCard(
            "Embedding Fusion Network",
            "AUDIO + TRANSCRIPT",
            "Combines learned audio and text features to make a single scam prediction.",
            data.embedding_fusion,
            false
          )}
        </div>

        <div class="research-comparison-panel">
          <div class="research-comparison-header">
            <span class="research-comparison-title">Locked-Test Research Comparison</span>
            <span class="research-comparison-subtitle">VISHGUARD test set (N=161) · Frozen checkpoints · Historical metrics</span>
          </div>
          <div class="table-responsive">
            <table class="research-comparison-table">
              <thead>
                <tr>
                  <th>Metric</th>
                  <th class="col-proposed">Proposed Multimodal</th>
                  <th class="col-baseline">Existing CNN Baseline</th>
                  <th>Δ Improvement</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Input Modalities</td>
                  <td class="col-proposed">Audio + Transcript</td>
                  <td class="col-baseline">Audio Only</td>
                  <td>—</td>
                </tr>
                <tr>
                  <td>Architecture</td>
                  <td class="col-proposed">12-D Adaptive Reliability Fusion</td>
                  <td class="col-baseline">ResNet18 CNN (Trained from Scratch)</td>
                  <td>—</td>
                </tr>
                <tr>
                  <td>Accuracy</td>
                  <td class="col-proposed"><strong>99.38%</strong></td>
                  <td class="col-baseline">97.52%</td>
                  <td class="delta-positive">+1.86 pp</td>
                </tr>
                <tr>
                  <td>Macro-F1</td>
                  <td class="col-proposed"><strong>99.38%</strong></td>
                  <td class="col-baseline">97.51%</td>
                  <td class="delta-positive">+1.87 pp</td>
                </tr>
                <tr>
                  <td>Scam Recall</td>
                  <td class="col-proposed"><strong>98.75%</strong></td>
                  <td class="col-baseline">96.25%</td>
                  <td class="delta-positive">+2.50 pp</td>
                </tr>
                <tr>
                  <td>Brier Score</td>
                  <td class="col-proposed"><strong>0.005166</strong></td>
                  <td class="col-baseline">0.019377</td>
                  <td class="delta-positive">−73.3%</td>
                </tr>
              </tbody>
            </table>
          </div>
          <div class="research-comparison-footnote">
            These are historical locked-test metrics from frozen checkpoints — not live predictions from the current upload.
          </div>
        </div>
      </div>
    `;

    // -------------------------------------------------------------------------
    // 5. Level 3: Expandable Technical Telemetry Accordion (Collapsed by Default)
    // -------------------------------------------------------------------------
    const techDetailsHtml = `
      <div class="tech-details-container accordion-container" style="margin-top: var(--space-xl);">
        <button class="accordion-trigger" id="techDetailsAccordionBtn" aria-expanded="false" type="button">
          <div style="display: flex; align-items: center; gap: 8px;">
            <span style="font-size: 1.1rem;">⚙️</span>
            <span>Technical Telemetry &amp; Diagnostics</span>
          </div>
          <span class="accordion-icon" id="techDetailsAccordionIcon">▼</span>
        </button>

        <div class="accordion-content" id="techDetailsAccordionContent">
          <!-- Ensemble Member Breakdown (When Available) -->
          ${(data.ensemble_details && data.ensemble_details.fold_fusion_probs) ? `
          <div class="ensemble-breakdown-card">
            <h4 style="margin-top: 16px; margin-bottom: 8px; color: var(--accent-gold);">
              Ensemble Member Breakdown
            </h4>
            <div class="table-responsive">
              <table class="ensemble-breakdown-table">
                <thead>
                  <tr>
                    <th>Component / Metric</th>
                    <th>Model 1</th>
                    <th>Model 2</th>
                    <th>Model 3</th>
                    <th>Model 4</th>
                    <th class="ensemble-mean-col">Ensemble Mean</th>
                  </tr>
                </thead>
                <tbody>
                  ${data.ensemble_details.fold_audio_probs ? `
                  <tr>
                    <td><strong>Audio 2D CNN (p_a)</strong></td>
                    <td>${(data.ensemble_details.fold_audio_probs[0]*100).toFixed(1)}%</td>
                    <td>${(data.ensemble_details.fold_audio_probs[1]*100).toFixed(1)}%</td>
                    <td>${(data.ensemble_details.fold_audio_probs[2]*100).toFixed(1)}%</td>
                    <td>${(data.ensemble_details.fold_audio_probs[3]*100).toFixed(1)}%</td>
                    <td class="ensemble-mean-col">${((data.audio_cnn?.scam_probability || 0)*100).toFixed(1)}%</td>
                  </tr>
                  ` : ''}
                  ${data.ensemble_details.fold_text_probs ? `
                  <tr>
                    <td><strong>DistilBERT Classifier (p_t)</strong></td>
                    <td>${(data.ensemble_details.fold_text_probs[0]*100).toFixed(1)}%</td>
                    <td>${(data.ensemble_details.fold_text_probs[1]*100).toFixed(1)}%</td>
                    <td>${(data.ensemble_details.fold_text_probs[2]*100).toFixed(1)}%</td>
                    <td>${(data.ensemble_details.fold_text_probs[3]*100).toFixed(1)}%</td>
                    <td class="ensemble-mean-col">${((data.distilbert_text?.scam_probability || 0)*100).toFixed(1)}%</td>
                  </tr>
                  ` : ''}
                  <tr>
                    <td><strong>Adaptive Fusion Probability</strong></td>
                    <td>${(data.ensemble_details.fold_fusion_probs[0]*100).toFixed(1)}%</td>
                    <td>${(data.ensemble_details.fold_fusion_probs[1]*100).toFixed(1)}%</td>
                    <td>${(data.ensemble_details.fold_fusion_probs[2]*100).toFixed(1)}%</td>
                    <td>${(data.ensemble_details.fold_fusion_probs[3]*100).toFixed(1)}%</td>
                    <td class="ensemble-mean-col">${((data.adaptive_fusion?.scam_probability || 0)*100).toFixed(1)}%</td>
                  </tr>
                  ${data.ensemble_details.fold_weights_audio ? `
                  <tr>
                    <td>Audio Routing Weight (w_a)</td>
                    <td>${(data.ensemble_details.fold_weights_audio[0]*100).toFixed(1)}%</td>
                    <td>${(data.ensemble_details.fold_weights_audio[1]*100).toFixed(1)}%</td>
                    <td>${(data.ensemble_details.fold_weights_audio[2]*100).toFixed(1)}%</td>
                    <td>${(data.ensemble_details.fold_weights_audio[3]*100).toFixed(1)}%</td>
                    <td class="ensemble-mean-col">${((data.adaptive_weight_audio || 0)*100).toFixed(1)}%</td>
                  </tr>
                  ` : ''}
                  ${data.ensemble_details.fold_weights_text ? `
                  <tr>
                    <td>Text Routing Weight (w_t)</td>
                    <td>${(data.ensemble_details.fold_weights_text[0]*100).toFixed(1)}%</td>
                    <td>${(data.ensemble_details.fold_weights_text[1]*100).toFixed(1)}%</td>
                    <td>${(data.ensemble_details.fold_weights_text[2]*100).toFixed(1)}%</td>
                    <td>${(data.ensemble_details.fold_weights_text[3]*100).toFixed(1)}%</td>
                    <td class="ensemble-mean-col">${((data.adaptive_weight_text || 0)*100).toFixed(1)}%</td>
                  </tr>
                  ` : ''}
                </tbody>
              </table>
            </div>
          </div>
          ` : ''}

          <!-- Spectrogram Windows Table -->
          ${(data.window_predictions && data.window_predictions.length > 0) ? `
          <h4 style="margin-top: 16px; margin-bottom: 8px;">Acoustic Window Telemetry</h4>
          <div class="table-responsive">
            <table class="windows-table">
              <thead>
                <tr>
                  <th>Window #</th>
                  <th>Time Span</th>
                  <th>Window Probability</th>
                  <th>Acoustic Prediction</th>
                  <th>Spectrogram Padding</th>
                </tr>
              </thead>
              <tbody>
                ${data.window_predictions.map(w => {
                  const wProb = w.audio_scam_prob ?? 0.0;
                  let pillClass = "indeterminate";
                  let displayPred = w.audio_classification || "Indeterminate";
                  if (w.audio_classification) {
                    if (w.risk_tier === "elevated_risk" || w.audio_classification === "Elevated Scam Risk") {
                      pillClass = "scam";
                    } else if (w.risk_tier === "low_risk" || w.audio_classification === "Likely Legitimate") {
                      pillClass = "legitimate";
                    } else {
                      pillClass = "indeterminate";
                    }
                  } else {
                    if (wProb > 0.65) {
                      pillClass = "scam";
                      displayPred = "Elevated Scam Risk";
                    } else if (wProb < 0.35) {
                      pillClass = "legitimate";
                      displayPred = "Likely Legitimate";
                    } else {
                      pillClass = "indeterminate";
                      displayPred = "Indeterminate";
                    }
                  }
                  return `
                  <tr>
                    <td class="mono">#${w.window_index}</td>
                    <td class="mono">${w.start_sec.toFixed(1)}s – ${w.end_sec.toFixed(1)}s</td>
                    <td class="mono">${(wProb * 100).toFixed(1)}%</td>
                    <td>
                      <span class="prediction-pill ${pillClass}">
                        ${displayPred}
                      </span>
                    </td>
                    <td>
                      ${w.is_padded 
                        ? '<span class="padding-badge" title="Recording shorter than 37.1s; padded with -80 dB silence.">Padded (-80 dB silence)</span>' 
                        : '<span style="color: var(--text-muted); font-size: 0.75rem;">Full window (no pad)</span>'
                      }
                    </td>
                  </tr>
                  `;
                }).join("")}
              </tbody>
            </table>
          </div>
          ` : ''}

          <!-- Adaptive Reliability Fusion Gating Diagnostics -->
          ${(data.adaptive_weight_audio != null && data.adaptive_weight_text != null) ? `
          <h4 style="margin-top: 16px; margin-bottom: 8px; color: var(--accent-gold);">
            Adaptive Reliability Fusion Gating Diagnostics (12-D)
          </h4>
          <div class="table-responsive">
            <table class="ensemble-breakdown-table">
              <thead>
                <tr>
                  <th>Gating Feature / Telemetry</th>
                  <th>Value</th>
                  <th>Description</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td><strong>Acoustic Gate Weight (w_audio)</strong></td>
                  <td>${(data.adaptive_weight_audio * 100).toFixed(2)}%</td>
                  <td>Dynamically learned weighting allocated to the acoustic branch</td>
                </tr>
                <tr>
                  <td><strong>Lexical Gate Weight (w_text)</strong></td>
                  <td>${(data.adaptive_weight_text * 100).toFixed(2)}%</td>
                  <td>Dynamically learned weighting allocated to the DistilBERT branch</td>
                </tr>
                ${data.modality_disagreement != null ? `
                <tr>
                  <td><strong>Modality Disagreement</strong></td>
                  <td>${(data.modality_disagreement * 100).toFixed(2)}%</td>
                  <td>Absolute divergence |p_audio - p_text| between modality predictions</td>
                </tr>
                ` : ''}
              </tbody>
            </table>
          </div>
          ` : ''}

          <!-- Telemetry Row -->
          <h4 style="margin-top: 16px; margin-bottom: 8px;">System Telemetry</h4>
          <div class="telemetry-row">
            <div class="telemetry-item">
              <span class="telemetry-label">Audio Duration</span>
              <span class="telemetry-val">${data.audio_duration_seconds ? data.audio_duration_seconds.toFixed(2) + 's' : 'N/A'}</span>
            </div>
            <div class="telemetry-item">
              <span class="telemetry-label">37.1s Windows</span>
              <span class="telemetry-val">${data.window_count || 0} window${data.window_count === 1 ? "" : "s"}</span>
            </div>
            <div class="telemetry-item">
              <span class="telemetry-label">Inference Latency</span>
              <span class="telemetry-val">${data.processing_time_ms ? data.processing_time_ms.toFixed(1) + ' ms' : 'N/A'}</span>
            </div>
            <div class="telemetry-item">
              <span class="telemetry-label">Transcript Source</span>
              <span class="telemetry-val">${data.transcript_source === 'asr_auto' ? 'Auto ASR' : (data.transcript_source === 'user_edited' ? 'User-Edited ASR' : (data.transcript_provided ? 'Manual' : 'None'))}</span>
            </div>
            ${data.asr_detected_language ? `
            <div class="telemetry-item">
              <span class="telemetry-label">Detected Language</span>
              <span class="telemetry-val">${data.asr_detected_language.toUpperCase()} (${((data.asr_language_probability || 0) * 100).toFixed(0)}%)</span>
            </div>
            ` : ''}
            <div class="telemetry-item">
              <span class="telemetry-label">Primary Architecture</span>
              <span class="telemetry-val">${primaryModelName}</span>
            </div>
            <div class="telemetry-item">
              <span class="telemetry-label">Analysis UUID</span>
              <span class="telemetry-val">${data.analysis_id.substring(0, 8)}...</span>
            </div>
          </div>

          <!-- Research Disclaimer -->
          <div class="disclaimer-box" style="margin-top: var(--space-md);">
            <strong>Evaluation &amp; Research Notice:</strong> ${data.disclaimer}
            Model inferences reflect statistical pattern matching across benchmark datasets and do not represent verified legal or criminal fraud determinations.
          </div>
        </div>
      </div>
    `;

    // Render into container
    this.containerEl.innerHTML = `
      <div class="results-wrapper active">
        ${summaryCardHtml}
        ${level2Html}
        ${techDetailsHtml}
      </div>
    `;

    // Bind Accordion Interaction
    const accordionBtn = document.getElementById("techDetailsAccordionBtn");
    const accordionContent = document.getElementById("techDetailsAccordionContent");
    if (accordionBtn && accordionContent) {
      accordionBtn.addEventListener("click", () => {
        const isExpanded = accordionBtn.getAttribute("aria-expanded") === "true";
        accordionBtn.setAttribute("aria-expanded", !isExpanded);
        accordionContent.classList.toggle("active");
      });
    }

    // Scroll results into view smoothly
    this.containerEl.scrollIntoView({ behavior: "smooth", block: "start" });

    // Progressive filling animation for micro-meter progress bars
    requestAnimationFrame(() => {
      setTimeout(() => {
        const bars = this.containerEl.querySelectorAll(".micro-meter-bar[data-target-width]");
        bars.forEach(bar => {
          const targetW = bar.getAttribute("data-target-width");
          if (targetW) {
            bar.style.width = targetW;
          }
        });
      }, 50);
    });
  }

  /**
   * Helper to evaluate model agreement or disagreement.
   */
  evaluateConsensus(data) {
    if (data.is_abstain) {
      return {
        type: "uncertainty",
        icon: "⏸",
        message: (
          `<strong>Decision Abstention:</strong> ${data.abstain_reason || "Dual-modality signal degradation detected. The system abstains from issuing an automated verdict."}`
        )
      };
    }

    const audio = data.audio_cnn || data.audio_resnet;
    const text = data.distilbert_text;
    const disagreement = data.modality_disagreement;

    if (!text || !text.available) {
      return {
        type: "notice",
        icon: "ℹ",
        message: (
          "<strong>Acoustic-Only Mode:</strong> No dialogue transcript was supplied or evaluated. " +
          "Analysis relies on acoustic voice patterns. " +
          "For multimodal cross-verification, transcribe audio with Whisper or enter dialogue text."
        )
      };
    }

    if (!audio || !audio.available) {
      return {
        type: "notice",
        icon: "ℹ",
        message: (
          "<strong>Text-Only Mode:</strong> Audio recording was not supplied. " +
          "Analysis relies exclusively on conversational dialogue text markers."
        )
      };
    }

    const aProb = audio.scam_probability ?? 0.0;
    const tProb = text.scam_probability ?? 0.0;

    const getTier = (p) => {
      if (p < 0.35) return "low_risk";
      if (p > 0.65) return "elevated_risk";
      return "indeterminate";
    };

    const aTier = getTier(aProb);
    const tTier = getTier(tProb);

    // Explicit check for significant disagreement
    if (
      (disagreement != null && disagreement > 0.35) ||
      (aTier === "elevated_risk" && tTier === "low_risk") ||
      (aTier === "low_risk" && tTier === "elevated_risk")
    ) {
      const waStr = data.adaptive_weight_audio != null ? `${(data.adaptive_weight_audio * 100).toFixed(1)}%` : "N/A";
      const wtStr = data.adaptive_weight_text != null ? `${(data.adaptive_weight_text * 100).toFixed(1)}%` : "N/A";
      const adProbStr = data.adaptive_fusion?.scam_probability != null 
        ? `${(data.adaptive_fusion.scam_probability * 100).toFixed(1)}%` 
        : "N/A";
      return {
        type: "disagreement",
        icon: "⚠️",
        message: (
          `<strong>Modality Contradiction Detected:</strong> Audio CNN predicted ${(aProb * 100).toFixed(1)}% ` +
          `(${aTier === "elevated_risk" ? "Elevated Scam Risk" : "Likely Legitimate"}), while DistilBERT text ` +
          `predicted ${(tProb * 100).toFixed(1)}% (${tTier === "elevated_risk" ? "Elevated Scam Risk" : "Likely Legitimate"}). ` +
          `Adaptive Reliability Fusion dynamically evaluated reliability (Audio routing: ${waStr}, Text routing: ${wtStr}) ` +
          `to reach an overall score of ${adProbStr}.`
        )
      };
    }

    if (data.consensus_status && data.consensus_message) {
      let icon = "ℹ";
      let type = data.consensus_status;
      if (data.consensus_status === "agreement") {
        icon = "✓";
      } else if (data.consensus_status === "disagreement") {
        icon = "⚠️";
      } else if (data.consensus_status === "single_modality") {
        type = "notice";
        icon = "ℹ";
      }
      return {
        type: type,
        icon: icon,
        message: data.consensus_message
      };
    }

    if (aTier === "elevated_risk" && tTier === "elevated_risk") {
      return {
        type: "agreement",
        icon: "✓",
        message: (
          `<strong>Model Consensus:</strong> Both acoustic voice patterns (${(aProb * 100).toFixed(1)}%) ` +
          `and conversational dialogue (${(tProb * 100).toFixed(1)}%) concordantly classify this call as ` +
          `<strong>Likely Scam</strong>.`
        )
      };
    }

    if (aTier === "low_risk" && tTier === "low_risk") {
      return {
        type: "agreement",
        icon: "✓",
        message: (
          `<strong>Model Consensus:</strong> Both acoustic voice patterns (${(aProb * 100).toFixed(1)}%) ` +
          `and conversational dialogue (${(tProb * 100).toFixed(1)}%) concordantly classify this call as ` +
          `<strong>Likely Legitimate</strong>.`
        )
      };
    }

    return {
      type: "uncertainty",
      icon: "ℹ",
      message: (
        `<strong>Modality Uncertainty:</strong> Both acoustic features (${(aProb * 100).toFixed(1)}%) and ` +
        `dialogue text (${(tProb * 100).toFixed(1)}%) fall within or near the indeterminate decision band (35%–65%).`
      )
    };
  }

  /**
   * Helper to render a Model Card in the comparison grid.
   */
  renderModelCard(title, inputType, explanation, modData, isPrimary = false, primaryLabel = "", highlightType = "") {
    let cardClass = "model-card";
    let badgeHtml = "";

    if (highlightType === "proposed" || primaryLabel === "PROPOSED FUSION MODEL") {
      cardClass += " primary proposed-fusion-card";
      badgeHtml = `<span class="badge-proposed-fusion">${primaryLabel || "PROPOSED FUSION MODEL"}</span>`;
    } else if (highlightType === "baseline" || primaryLabel === "EXISTING CNN BASELINE") {
      cardClass += " baseline-benchmark-card";
      badgeHtml = `<span class="badge-baseline-benchmark">${primaryLabel || "EXISTING CNN BASELINE"}</span>`;
    } else if (isPrimary && primaryLabel) {
      cardClass += " primary";
      badgeHtml = `<span class="badge-primary-model">${primaryLabel}</span>`;
    }

    // 1. Model checkpoint missing from disk
    if (modData && modData.status === "checkpoint_missing") {
      return `
        <div class="${cardClass}">
          <div class="model-card-header">
            <div class="model-header-top">
              <span class="input-type-badge">${inputType}</span>
              ${badgeHtml}
            </div>
            <h4 class="model-name">${title}</h4>
          </div>
          <p class="model-explanation">${explanation}</p>
          <div class="model-metrics-block">
            <div class="model-prediction-row">
              <span class="prediction-pill unavailable">Unavailable</span>
              <div class="model-prob-display">
                <span class="prob-num muted">—</span>
                <span class="prob-label">Scam Risk</span>
              </div>
            </div>
            <div class="model-confidence-row">
              <span class="confidence-label">Prediction Confidence</span>
              <span class="confidence-val">—</span>
            </div>
            <div class="micro-meter-track" role="progressbar" aria-valuenow="0" aria-valuemin="0" aria-valuemax="100" title="Prediction Confidence: Unavailable">
              <div class="micro-meter-bar unavailable" style="width: 0%;"></div>
            </div>
          </div>
        </div>
      `;
    }

    // 2. Model not evaluated or failed during inference
    if (!modData || !modData.available || modData.status === "failed") {
      return `
        <div class="${cardClass}">
          <div class="model-card-header">
            <div class="model-header-top">
              <span class="input-type-badge">${inputType}</span>
              ${badgeHtml}
            </div>
            <h4 class="model-name">${title}</h4>
          </div>
          <p class="model-explanation">${explanation}</p>
          <div class="model-metrics-block">
            <div class="model-prediction-row">
              <span class="prediction-pill unavailable">Input Required</span>
              <div class="model-prob-display">
                <span class="prob-num muted">—</span>
                <span class="prob-label">Scam Risk</span>
              </div>
            </div>
            <div class="model-confidence-row">
              <span class="confidence-label">Prediction Confidence</span>
              <span class="confidence-val">—</span>
            </div>
            <div class="micro-meter-track" role="progressbar" aria-valuenow="0" aria-valuemin="0" aria-valuemax="100" title="Prediction Confidence: Input Required">
              <div class="micro-meter-bar unavailable" style="width: 0%;"></div>
            </div>
          </div>
        </div>
      `;
    }

    // 3. Model successfully evaluated — display real prediction, probability & confidence
    const isCardAbstain = (
      modData.status === "abstained" ||
      modData.risk_tier === "abstain" ||
      (modData.classification && (modData.classification.includes("ABSTAIN") || modData.classification.includes("Abstain")))
    );
    const scamProb = modData.scam_probability ?? null;
    const probPercentText = (!isCardAbstain && scamProb != null) ? `${(scamProb * 100).toFixed(1)}%` : "—";

    // Three-tier classification from backend or calibrated decision bands
    let riskTier = modData.risk_tier;
    if (!riskTier && scamProb != null) {
      if (scamProb > 0.65) riskTier = "elevated_risk";
      else if (scamProb < 0.35) riskTier = "low_risk";
      else riskTier = "indeterminate";
    }

    let pillLabel = "Likely Legitimate";
    let tierClass = "legitimate";

    if (isCardAbstain) {
      pillLabel = "Abstain (Insufficient Evidence)";
      tierClass = "abstain";
    } else if (riskTier === "elevated_risk" || (scamProb != null && scamProb > 0.65)) {
      pillLabel = modData.classification || "Likely Scam";
      tierClass = "scam";
    } else if (riskTier === "indeterminate" || (scamProb != null && scamProb >= 0.35 && scamProb <= 0.65)) {
      pillLabel = modData.classification || "Indeterminate";
      tierClass = "indeterminate";
    } else {
      pillLabel = modData.classification || "Likely Legitimate";
      tierClass = "legitimate";
    }

    // Genuine confidence calculation check:
    const hasConfidence = (!isCardAbstain && modData.confidence != null && !isNaN(modData.confidence));
    const confVal = hasConfidence
      ? modData.confidence
      : (isCardAbstain ? 0.0 : (tierClass === "scam" && scamProb != null ? scamProb : (tierClass === "legitimate" && scamProb != null ? (1.0 - scamProb) : 0.50)));
    const confPercent = (confVal * 100).toFixed(1);
    const confValText = isCardAbstain ? "—" : `${confPercent}%`;

    const barColor = (tierClass === "scam")
      ? "#df5454"
      : ((tierClass === "indeterminate" || tierClass === "abstain") ? "#d9822b" : "#3ea876");

    return `
      <div class="${cardClass}">
        <div class="model-card-header">
          <div class="model-header-top">
            <span class="input-type-badge">${inputType}</span>
            ${badgeHtml}
          </div>
          <h4 class="model-name">${title}</h4>
        </div>

        <p class="model-explanation">${explanation}</p>

        <div class="model-metrics-block">
          <div class="model-prediction-row">
            <span class="prediction-pill ${tierClass}">${pillLabel}</span>
            <div class="model-prob-display">
              <span class="prob-num ${tierClass}">${probPercentText}</span>
              <span class="prob-label">Scam Risk</span>
            </div>
          </div>

          <div class="model-confidence-row">
            <span class="confidence-label">Prediction Confidence</span>
            <span class="confidence-val ${tierClass}">${confValText}</span>
          </div>

          <div class="micro-meter-track" role="progressbar" aria-valuenow="${confPercent}" aria-valuemin="0" aria-valuemax="100" title="Model Confidence: ${confValText} (${pillLabel})">
            <div class="micro-meter-bar ${tierClass}" data-target-width="${confPercent}%" style="width: ${confPercent}%; background-color: ${barColor};"></div>
          </div>
        </div>
      </div>
    `;
  }

  renderError(message) {
    this.containerEl.innerHTML = `
      <div class="error-banner active" style="margin-top: 24px;">
        <span style="font-size: 1.25rem;">⚠️</span>
        <div>
          <strong>Analysis Failed:</strong> ${message}
        </div>
      </div>
    `;
  }
}
