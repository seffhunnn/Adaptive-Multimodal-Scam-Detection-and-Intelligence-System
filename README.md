# Adaptive Multimodal Scam Detection and Intelligence System

A local FastAPI service and browser UI that scores call recordings and transcripts for voice phishing (vishing) across six PyTorch models.

When we tested unimodal models outside clean training recordings, both failed in different ways. Narrowband 8 kHz telephony stripped upper frequencies that the acoustic CNN relied on, while short legitimate inquiries often tripped DistilBERT on words like account or verify. We built Adaptive Reliability Fusion (12-D) to weight acoustic and lexical probabilities using signal quality, prediction confidence, and cross-modal entropy, and to abstain when inputs look out of distribution.

## How it works

Each request goes through the `/api/analyze` pipeline inside a temporary directory deleted in a `finally` block once inference finishes. Accepted uploads cover `.wav`, `.mp3`, `.aac`, `.3gp`, `.flac`, `.ogg`, and `.m4a` files up to 50 MB.

```text
Audio Upload (.wav/.mp3/.aac/.3gp/.flac/.ogg/.m4a)     Optional Transcript Text
                     |                                           |
                     +--> Condition B Preprocessing              |
                     |    (16 kHz, 3.8 kHz LPF, 128-Mel)         |
                     |         +--> AudioScamCNN                 |
                     |         +--> AudioResNet18 (Baseline)     |
                     |                                           |
                     +--> Local faster-whisper ASR --------------+
                          (runs if transcript is omitted)        v
                                                        DistilBERT Classifier
                                                        (max_length = 128)
                                                                 |
                     +-------------------------------------------+
                     v
        Signal Quality & Mahalanobis OOD Checks
                     |
                     +--> Original Adaptive Reliability Fusion (12-D) [Primary]
                     +--> Confidence-Aware Late Fusion (Baseline)
                     +--> Embedding Fusion MLP (Baseline)
                     |
                     v
        Risk Band (< 0.35 Legitimate | 0.35 to 0.65 Indeterminate | > 0.65 Elevated Risk | Abstain)
```

Three execution paths handle partial inputs:
1. Audio only (`Mode A`): runs `AudioScamCNN` and `AudioResNet18` when Whisper is disabled (`use_asr=false`) or finds no speech.
2. Transcript only (`Mode B`): runs `DistilBERT` when no recording is uploaded.
3. Multimodal (`Mode C`): runs all six canonical models when both audio and text exist.

Audio preprocessing (`Condition B`) resamples uploads to 16 kHz mono float32, applies an 8th-order Butterworth low-pass filter at 3.8 kHz, and tiles recordings into contiguous 37.104s windows of 2,320 frames across 128 Log-Mel bins. Before issuing an automated verdict under canonical thresholds (`backend/config.py`), Stage 1 checks SNR (`>= 8.0 dB`), spectral flatness (`<= 0.15`), clipping rate (`<= 0.05`), quality score (`>= 0.40`), and diagonal Mahalanobis distance (`<= 20.0`) loaded from `experiments/phase_9/ood_reference_parameters.json`.

## Models and benchmark metrics

Under the default `VISHGUARD_MODEL_SUITE=canonical` setting, the backend loads six models onto CUDA or CPU:

1. Original Adaptive Reliability Fusion (12-D) is the primary multimodal model and combines acoustic and text logits/probabilities with entropy, confidence margins, and signal-quality inputs.
2. AudioScamCNN is a custom 4-block 2D CNN trained on `[1, 128, 2320]` Log-Mel spectrogram windows.
3. DistilBERT fine-tunes `distilbert-base-uncased` with `max_length=128` for scam phrasing in transcripts.
4. AudioResNet18 adapts ResNet18 to single-channel spectrograms as an external CNN baseline (optional at startup if its checkpoint is absent).
5. Confidence-Aware Late Fusion takes a 5-dimensional vector built from unimodal outputs and confidences.
6. Embedding Fusion MLP projects concatenated 1024-D audio and text embeddings (`1024 -> 256 -> 64 -> 2`).

Setting `VISHGUARD_MODEL_SUITE=tf_arf` loads an experimental 16-D `TriFactorAdaptiveFusion` checkpoint instead of treating it as part of the six canonical cards.

| Metric | Adaptive Reliability Fusion (12-D) | AudioResNet18 Baseline | Difference |
| :--- | :---: | :---: | :---: |
| Input Modalities | Audio + Transcript | Audio Only | N/A |
| Accuracy | 99.38% | 97.52% | +1.86 pp |
| Macro-F1 | 99.38% | 97.51% | +1.87 pp |
| Scam Recall | 98.75% | 96.25% | +2.50 pp |
| Brier Score | 0.005166 | 0.019377 | -73.3% |

Those numbers come from frozen checkpoints evaluated once on the held-out VISHGUARD test split (`N = 161`), and the UI keeps them separate from scores computed on new uploads. On the external CyberSorceress call corpus (`N = 48`), narrowband 8 kHz audio and recording-duration padding shortcuts caused sharp drops (`52.08%` accuracy for Late Fusion and `56.25%` for Embedding Fusion MLP), which is why Condition B low-pass filtering and Stage 1 abstention thresholds sit ahead of final scoring.

## Repository layout

```text
Adaptive-Multimodal-Scam-Detection-and-Intelligence-System/
├── backend/                  # FastAPI routes, Pydantic schemas, config, and inference services
├── frontend/                 # Browser UI (HTML, CSS, vanilla JS ES modules)
├── src/                      # Model architectures, training scripts, and evaluation scripts
├── experiments/
│   ├── phase_9/              # ood_reference_parameters.json for Stage 1 OOD scoring
│   └── phase_11/             # Condition B preprocessing and dataset loader modules
├── models/                   # Local checkpoint folders (binary weights excluded from Git)
├── scripts/
│   └── dev.py                # Development launcher that delegates into .venv Uvicorn
├── setup/                    # Package re-exports for models, config, and preprocessing
├── tests/                    # Pytest suite (backend, ASR, OOD, UI contracts) and Node tests
├── .env.example              # Environment variable template
├── package.json              # Scripts to start the dev server and run frontend tests
└── requirements.txt          # Python runtime and test packages
```

The backend uses Python 3.12, FastAPI, Uvicorn, Pydantic, PyTorch, Hugging Face Transformers, `faster-whisper` (PyAV `av`), Librosa, SoundFile, SciPy, and `soxr`. The browser UI is plain HTML, CSS, and ES module JavaScript with no bundler step.

## Local setup

Python 3.12 is recommended (3.11 is the minimum). Node.js is only needed if you run the frontend test script. A CUDA GPU speeds up Whisper and PyTorch inference, though CPU mode works as well.

### Create the virtual environment

```powershell
git clone <repository-url>
cd Adaptive-Multimodal-Scam-Detection-and-Intelligence-System

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS, replace the activation line with `source .venv/bin/activate`.

### Install PyTorch and dependencies

Install PyTorch first so the wheel matches your CUDA driver or CPU environment:

```powershell
# CUDA 12.4
pip install torch==2.6.0 torchaudio==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

# CPU
# pip install torch==2.6.0 torchaudio==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
```

Install the remaining Python packages afterward:

```powershell
pip install -r requirements.txt
```

### Environment variables

Default process values use `VISHGUARD_MODEL_SUITE=canonical` and `VISHGUARD_FALLBACK_ROUTING=learned` when unset. Because `backend/config.py` reads `os.getenv()` rather than loading a dotenv file automatically, export any overrides from `.env.example` into your shell before starting the server:

```powershell
# Optional PowerShell override example
$env:VISHGUARD_MODEL_SUITE = "canonical"
$env:VISHGUARD_FALLBACK_ROUTING = "learned"
```

Both `distilbert-base-uncased` and `faster-whisper` (`base`) are public models and require no `HF_TOKEN`.

### Model checkpoints

Raw datasets and `.pt` or `.bin` weights stay out of Git because DistilBERT (`255 MB`) and ResNet18 (`128 MB`) exceed GitHub's 100 MB per-file limit, and research call audio cannot be redistributed. On a fresh clone, place pre-trained checkpoints (or regenerate them from local datasets using `src/audio/train_cnn_robust.py`, `src/text/train_distilbert_robust.py`, and `src/fusion/train_adaptive_fusion_phase7.py`) at the paths configured in `backend/config.py`, creating missing folders under `experiments/` as needed:

| Component | Expected Local Path | Startup Requirement |
| :--- | :--- | :--- |
| AudioScamCNN | `models/audio/best_audio_cnn.pt` | Required |
| DistilBERT Classifier | `models/text/best_distilbert/pytorch_model.bin` | Required (tokenizer JSON/vocab files included) |
| Confidence-Aware Late Fusion | `models/fusion/best_late_fusion.pt` | Optional (loaded when present) |
| Embedding Fusion MLP | `models/fusion/best_embedding_fusion.pt` | Optional (loaded when present) |
| Adaptive Reliability Fusion (12-D) | `experiments/phase_7/adaptive_fusion/checkpoints/best_adaptive_fusion_phase7.pt` | Required |
| AudioResNet18 Baseline | `experiments/model_comparison/resnet18/best_resnet18.pt` | Optional baseline (logs warning if absent) |
| Mahalanobis OOD Parameters | `experiments/phase_9/ood_reference_parameters.json` | Included in repo (`1.71 MB`) |

Local `faster-whisper` (`base`) downloads on first use if not already cached, while the tokenizer assets under `models/text/best_distilbert/` load offline from the repository.

Verify your environment before launching:

```powershell
.\.venv\Scripts\python.exe src/environment_check.py
```

## Running the server

Start the development server via `scripts/dev.py` (which re-executes under `.venv` and watches `backend/` and `frontend/`):

```powershell
python scripts/dev.py
```

You can also run `npm run dev`. CLI flags include `--host <addr>` (default `127.0.0.1`), `--port <port>` (default `8000`), and `--no-reload`.

Once loaded, visit `http://localhost:8000/app` for the browser UI, `http://localhost:8000/docs` for Swagger UI, and `http://localhost:8000/api/health` for readiness diagnostics.

## API endpoints

| Method | Endpoint | Behavior |
| :--- | :--- | :--- |
| `GET` | `/` | Returns JSON service metadata, or redirects browser requests (`Accept: text/html`) to `/app`. |
| `GET` | `/app` | Serves `frontend/index.html`. |
| `GET` | `/api/health` | Reports API health, active model suite, Python version, CUDA state, and readiness. |
| `GET` | `/api/models/status` | Reports loaded state and input shapes for the active model container. |
| `POST` | `/api/transcribe` | Accepts multipart `audio` and optional `language` (`en`, `hi`, `auto`) and outputs a local Whisper transcript. |
| `POST` | `/api/analyze` | Accepts `audio`, `transcript`, `language`, `use_asr`, `transcript_source`, `mode`, and `model_suite` and outputs scam risk and per-model scores. |

## Tests

Run the unit and synthetic-fixture suite plus the frontend checks (live `/api/analyze` tests require local model checkpoints, and legacy phase validation suites expect local dataset directories):

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
node tests/test_frontend_replacement.js
```

## Known limitations

Explicit Whisper language hints in `backend/config.py` accept only English (`en`) and Hindi (`hi`), though omitting the hint lets Whisper auto-detect language. Models trained on scripted call data still remain vulnerable to unseen acoustic conditions, heavy background noise, and spontaneous phrasing outside the VISHGUARD domain.

Predictions are probabilistic risk estimates for research and analyst review rather than proof of fraud, and recordings uploaded locally still require caller consent where applicable. Check `GET /api/models/status` right after startup to verify that every local checkpoint loaded before sending audio to `/api/analyze`.
