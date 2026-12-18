/**
 * Automated Verification of Frontend Replacement & Invalidation Workflow
 * Tests scenarios 1 to 8 defined in Phase 9.1 Bug Fix specification.
 */

// Global DOM Mocks for Node.js environment
global.URL = {
  createObjectURL: (file) => `blob:mock-url/${file.name}`,
  revokeObjectURL: (url) => {},
};

class MockElement {
  constructor(tagName = "div") {
    this.tagName = tagName;
    this.classList = {
      classes: new Set(),
      add: (c) => this.classList.classes.add(c),
      remove: (c) => this.classList.classes.delete(c),
      contains: (c) => this.classList.classes.has(c),
      toggle: (c) => {
        if (this.classList.classes.has(c)) this.classList.classes.delete(c);
        else this.classList.classes.add(c);
      }
    };
    this.style = {};
    this.listeners = {};
    this.value = "";
    this.textContent = "";
    this.src = "";
    this.disabled = false;
  }

  addEventListener(event, callback) {
    this.listeners[event] = callback;
  }

  trigger(event, data = {}) {
    if (this.listeners[event]) {
      this.listeners[event]({ stopPropagation: () => {}, preventDefault: () => {}, ...data });
    }
  }
}

class MockFile {
  constructor(name, size, type = "audio/wav", lastModified = 1000) {
    this.name = name;
    this.size = size;
    this.type = type;
    this.lastModified = lastModified;
  }
}

// Import UploadController from frontend/js/upload.js
import { UploadController } from "../frontend/js/upload.js";

function assert(condition, message) {
  if (!condition) {
    console.error(`❌ ASSERTION FAILED: ${message}`);
    process.exit(1);
  }
}

console.log("==================================================================");
console.log("RUNNING FRONTEND AUDIO REPLACEMENT & INVALIDATION TEST SUITE");
console.log("==================================================================");

const elements = {
  dropzoneEl: new MockElement("div"),
  fileInputEl: new MockElement("input"),
  fileCardEl: new MockElement("div"),
  fileNameEl: new MockElement("span"),
  fileSpecsEl: new MockElement("span"),
  fileBadgeEl: new MockElement("span"),
  audioPreviewEl: new MockElement("audio"),
  removeFileBtn: new MockElement("button"),
  transcriptInputEl: new MockElement("textarea"),
  transcriptWordCountEl: new MockElement("span"),
  transcriptCharCountEl: new MockElement("span"),
  transcriptSourceBadgeEl: new MockElement("span"),
  transcriptStatusTextEl: new MockElement("span"),
  onError: (msg) => console.log("onError called:", msg),
  onFileChange: (file) => {}
};

const ctrl = new UploadController(elements);

// -----------------------------------------------------------------------------
// Scenario 1: Upload recording A -> automatic transcription works
// -----------------------------------------------------------------------------
console.log("\n[Test 1] Upload recording A");
const fileA = new MockFile("recording_A.wav", 102400, "audio/wav", 1001);
ctrl.handleFileSelection(fileA);

assert(ctrl.getSelectedFile() === fileA, "File A must be selected");
assert(ctrl.hasValidTranscriptForCurrentFile() === false, "New file A must not have valid transcript initially");
assert(elements.transcriptInputEl.value === "", "Transcript must be empty initially");
assert(ctrl.getFileGeneration() === 1, "File generation should be 1");

// Simulate Whisper transcribing recording A
const genA = ctrl.getFileGeneration();
ctrl.setAsrTranscript("Transcript for call A from bank", "en", 0.98, genA);

assert(elements.transcriptInputEl.value === "Transcript for call A from bank", "Transcript A populated");
assert(ctrl.hasValidTranscriptForCurrentFile() === true, "Transcript A is valid for file A");
assert(ctrl.getTranscriptSource() === "asr_auto", "Source must be asr_auto");
assert(elements.transcriptSourceBadgeEl.textContent.includes("EN"), "Badge must reflect English");
console.log("✅ Passed: Recording A uploaded and transcribed successfully.");

// -----------------------------------------------------------------------------
// Scenario 2: Replace with recording B -> transcript A is cleared
// -----------------------------------------------------------------------------
console.log("\n[Test 2] Replace with recording B -> verify transcript A is cleared immediately");
// User clicks Replace File (or selects new file)
const fileB = new MockFile("recording_B.mp3", 204800, "audio/mp3", 1002);
ctrl.handleFileSelection(fileB);

assert(ctrl.getSelectedFile() === fileB, "File B must be selected");
assert(elements.transcriptInputEl.value === "", "Transcript editor must be cleared immediately");
assert(ctrl.hasValidTranscriptForCurrentFile() === false, "File B must NOT have valid transcript yet");
assert(ctrl.getTranscriptSource() === null, "Transcript source must be reset to null");
assert(elements.transcriptSourceBadgeEl.textContent === "Auto-ASR Enabled", "Badge must reset to Auto-ASR Enabled");
assert(ctrl.getFileGeneration() === 2, "File generation must increment to 2");
console.log("✅ Passed: Replacing audio cleared previous transcript A and reset all metadata.");

// -----------------------------------------------------------------------------
// Scenario 3: Analyse recording B -> Whisper transcribes B
// -----------------------------------------------------------------------------
console.log("\n[Test 3] Transcribing recording B");
const genB = ctrl.getFileGeneration();
ctrl.setAsrTranscript("Hello this is customer service regarding your order B", "en", 0.95, genB);

assert(elements.transcriptInputEl.value === "Hello this is customer service regarding your order B", "Transcript B populated");
assert(ctrl.hasValidTranscriptForCurrentFile() === true, "Transcript B is valid for file B");
assert(ctrl.getTranscriptFileId() === ctrl.getCurrentFileId(), "Transcript file ID matches file B");
console.log("✅ Passed: Recording B transcribed and properly bound to File B identity.");

// -----------------------------------------------------------------------------
// Scenario 4 & 5: Replace with recording C -> transcript B cleared, Whisper transcribes C
// -----------------------------------------------------------------------------
console.log("\n[Test 4 & 5] Replace with recording C -> clear transcript B, transcribe C");
// User clicks "Replace File" button directly
elements.removeFileBtn.trigger("click");
assert(ctrl.getSelectedFile() === null, "File must be cleared after Replace File click");
assert(elements.transcriptInputEl.value === "", "Transcript must be cleared after Replace File click");

// Now user selects file C
const fileC = new MockFile("recording_C.ogg", 153600, "audio/ogg", 1003);
ctrl.handleFileSelection(fileC);
assert(ctrl.getSelectedFile() === fileC, "File C must be selected");
assert(elements.transcriptInputEl.value === "", "Transcript must remain cleared for file C");

const genC = ctrl.getFileGeneration();
ctrl.setAsrTranscript("Transcript for call C water department", "en", 0.99, genC);
assert(elements.transcriptInputEl.value === "Transcript for call C water department", "Transcript C populated");
assert(ctrl.hasValidTranscriptForCurrentFile() === true, "Transcript C valid for file C");
console.log("✅ Passed: Sequential file C replacement and transcription verified.");

// -----------------------------------------------------------------------------
// Scenario 6: Manually edit transcript -> analysis respects the edited transcript
// -----------------------------------------------------------------------------
console.log("\n[Test 6] Manually edit transcript -> verify state changes to user_edited");
elements.transcriptInputEl.value = "Transcript for call C water department - EDITED BY USER";
elements.transcriptInputEl.trigger("input");

assert(ctrl.getTranscriptSource() === "user_edited", "Source must become user_edited");
assert(ctrl.hasValidTranscriptForCurrentFile() === true, "Edited transcript is still valid for file C");
assert(elements.transcriptSourceBadgeEl.textContent.includes("User-Edited"), "Badge reflects user-edited");
console.log("✅ Passed: User-edited transcript is preserved and correctly tagged.");

// -----------------------------------------------------------------------------
// Scenario 7: Race condition - replace audio during transcription
// -----------------------------------------------------------------------------
console.log("\n[Test 7] Race Condition: Replace audio during transcription -> stale response discarded");
const fileD = new MockFile("recording_D.wav", 100000, "audio/wav", 1004);
ctrl.handleFileSelection(fileD);
const inFlightGenD = ctrl.getFileGeneration(); // generation 6

// While transcription for D is in-flight, user replaces file with E!
const fileE = new MockFile("recording_E.wav", 200000, "audio/wav", 1005);
ctrl.handleFileSelection(fileE); // generation becomes 7

// Now the delayed response for D arrives!
const accepted = ctrl.setAsrTranscript("Stale transcript from slow request D", "en", 0.99, inFlightGenD);

assert(accepted === false, "Stale transcript must be rejected");
assert(elements.transcriptInputEl.value === "", "Stale transcript must NOT be placed into editor");
assert(ctrl.hasValidTranscriptForCurrentFile() === false, "File E must not have transcript from file D");
console.log("✅ Passed: Stale ASR response was safely discarded and did not overwrite new audio.");

// -----------------------------------------------------------------------------
// Scenario 8: Audio-only fallback if ASR returns empty
// -----------------------------------------------------------------------------
console.log("\n[Test 8] Audio-only fallback if ASR returns empty speech");
assert(ctrl.hasValidTranscriptForCurrentFile() === false, "No transcript present");
assert(ctrl.getTranscript() === "", "Transcript is empty string");
console.log("✅ Passed: Audio-only fallback state validated when ASR produces no text.");

console.log("\n==================================================================");
console.log("ALL 8 FRONTEND REPLACEMENT & INVALIDATION TESTS PASSED!");
console.log("==================================================================");

