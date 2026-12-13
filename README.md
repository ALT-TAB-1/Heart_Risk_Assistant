# Heart Risk Assistant

Heart Risk Assistant is a local Streamlit educational prototype with a login portal and separate Patient, Hospital staff, and Admin dashboards. It stores data in a local SQLite database and keeps uploaded reports under a private local directory. It is not a medical device, does not diagnose, and must not be used for clinical decisions.

## Dashboards

- **Patient:** enter patient-provided values or upload a PDF, review and confirm extracted fields beside the original report, view an experimental probability and history, receive deterministic lifestyle suggestions, chat with the grounded assistant, manage hospital consent and private files, and send a local “I need help” alert.
- **Hospital:** view only patients who joined using its approved code and currently consent, filter the patient list, review history/trends, process image reports with a confirmation screen, download a generated PDF, and poll active alerts with an optional sound and location link.
- **Admin:** review hospital applications, approve or reject them, and see aggregate counts only. Admin screens and services do not expose patient health records.

Each screen displays the safety banner: **“Educational prototype, not a medical device. In an emergency call 112.”**

## Appearance

Both a light and a dark theme are defined in `.streamlit/config.toml`, and the custom portal styling follows them. Open the app menu (**⋮**) at the top right and choose **System**, **Light**, or **Dark**. System is the default, so the portal matches the device setting until a viewer picks another option. The choice applies immediately, without restarting the app.

## Requirements and hardware

- Python 3.12 or newer (the checked-in pinned dependencies were exercised in this workspace with Python 3.14).
- Windows, macOS, or Linux; a modern browser.
- Tesseract OCR installed and available on `PATH` for local image OCR when Ollama is offline. `pdfplumber` handles text-based PDFs.
- Ollama installed locally for vision extraction and assistant rewording. This project defaults to `qwen3.5:4b`.
- An NVIDIA RTX 3050 with 4-6 GB VRAM is the target, but actual GPU offload and memory use depend on the Ollama build, driver, model quantization, and other running applications. Requests use a 4096-token context by default, can be set up to 8192, and are serialized. CPU inference may be slower. This prototype does not guarantee that the model fits in every RTX 3050 configuration.

## Install and start

1. Clone the repository and change into its directory:

   ```powershell
   git clone <repository-url>
   cd Heart-Risk-Assistant
   ```

2. Create and activate a virtual environment:

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   On macOS/Linux, use `python3 -m venv .venv` and `source .venv/bin/activate`.

3. Install the pinned Python dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

4. Install Tesseract OCR. On Windows, use the Tesseract installer linked by the [Tesseract project](https://github.com/tesseract-ocr/tesseract) and add its installation directory to `PATH`. On Debian/Ubuntu use `sudo apt install tesseract-ocr`; on macOS use `brew install tesseract`.

5. Install Ollama from [ollama.com](https://ollama.com/) and start its local service.

6. Pull the requested model:

   ```powershell
   ollama pull qwen3.5:4b
   ```

7. Copy `.env.example` to `.env`. Set four different passwords of at least 12 characters for `SEED_ADMIN_PASSWORD`, `SEED_HOSPITAL_PASSWORD`, `SEED_PATIENT_PASSWORD`, and `SEED_PRIVATE_PATIENT_PASSWORD`. Keep `.env` local; it is ignored by Git. The model defaults are `OLLAMA_HOST=http://127.0.0.1:11434`, `OLLAMA_MODEL=qwen3.5:4b`, `OLLAMA_TIMEOUT=90`, `OLLAMA_NUM_CTX=4096`, and `OLLAMA_KEEP_ALIVE=5m`.

   ```powershell
   Copy-Item .env.example .env
   ```

8. Seed the local database with synthetic demo accounts:

   ```powershell
   python seed_data.py
   ```

   The script prints account email addresses and the approved hospital code, but never prints passwords. A synthetic hospital record is seeded for the pre-joined demo patient with explicit demo consent; a second synthetic patient is not joined and is not visible to the hospital. Change the `.env` passwords before running the seed script.

9. Start the portal:

   ```powershell
   streamlit run app.py
   ```

   The previous Cleveland-feature screen is preserved as an optional legacy clinical-feature mode, not linked to the role portal:

   ```powershell
   streamlit run clinical_app.py
   ```

## Project structure

```text
Heart-Risk-Assistant/
├── app.py                  # Main patient/hospital/admin portal
├── clinical_app.py         # Optional legacy Cleveland clinical-feature app
├── heart_risk/             # Application modules
├── ml/
│   ├── framingham_model.joblib
│   ├── framingham_metrics.json
│   └── legacy/
│       ├── heart.csv
│       ├── kb.py
│       ├── metrics.json
│       ├── model_bundle.joblib
│       └── train.py
├── data/
│   └── raw/
│       └── framingham_heart_study.csv
├── instance/
│   └── heart_risk.sqlite3
├── samples/
├── tests/
├── train_framingham.py
├── seed_data.py
└── requirements.txt
```

Generated SQLite databases, private uploads, raw data, virtual environments, and caches are ignored by Git.

## Demo accounts and walkthrough

Seeded email addresses (passwords are those you set in `.env`):

- Admin: `admin@example.test`
- Approved hospital staff: `hospital@example.test`
- Consenting demo patient: `patient@example.test`
- Patient without hospital consent: `patient.private@example.test`

Walkthrough:

1. Log in as `patient@example.test`, open **Assessment → Enter values**, and enter a systolic blood pressure to enable calculation. The form groups fields into About you, Lifestyle, Medical history, and Recent measurements. Cigarettes per day appears only for current smokers; optional measurements start empty and can be marked **I don't have this**. Height and weight calculate BMI, and cholesterol/glucose support mg/dL or mmol/L. After calculation, the dashboard reports the number of inputs used and the missing optional values; missing values are not silently filled in by the form.
2. To link an unlinked demo patient, use **Consent and files**: provide the approved hospital code, verify with the synthetic hospital patient ID and date of birth, then review and consent to sharing exactly name, sex, age, phone, and risk results. Linked demographics are read-only and show their hospital source; **Report a mistake** creates a correction request for hospital staff. The linked patient may withdraw consent at any time.
3. Or open **Assessment → Upload PDF report**, select `samples/sample_report.pdf`, and click **Extract values**. Review the original PDF beside values populated into the same manual-entry form, correct editable fields, and confirm before calculating.
4. The seeded synthetic patient is already consented to the demo hospital. Log in as `hospital@example.test`; the patient appears in the consent-scoped list. Open the patient record and optionally test image extraction with `samples/sample_report.png`; confirm values before calculating and downloading the generated report.
5. Return to the patient dashboard and press **I need help**. Location sharing is optional and requires browser permission. The hospital dashboard refreshes alerts every 10 seconds, displays the local alert and a location link when shared, and offers **Accept / Responding**. The alert is only stored in this local prototype; it does not contact emergency services. Call 112 in an emergency.

The sample report and all seeded patient details are synthetic. Do not enter real patient details during demos.

### Patient entry and simulated hospital records

The patient form requires age, sex, and systolic blood pressure. It has no prefilled measurement values; required values are validated before the calculate button is enabled. Optional fields can be left blank explicitly, uncertain history answers remain “Not sure,” and unlikely-but-valid measurements produce a warning. BMI is computed only when both height and weight are supplied. Laboratory values are converted to mg/dL for the unchanged risk model. The result shows which model inputs were present and which optional inputs remain missing; the underlying model still performs its existing training-median imputation, which is not presented as entered patient data or a quantified reliability gain.

The `hospital_patients` table is a **simulation of a hospital records system**, not a connection to a real EHR. The demo patient verifies with a synthetic patient ID and date of birth; this local prototype does not send an OTP. Consent shares exactly name, sex, age, phone, and risk results. It does not share the patient's underlying assessment inputs or patient-uploaded reports. Hospital-provided profile fields are read-only until consent is withdrawn; correction requests are routed to the linked hospital. A patient without an active link keeps editable profile fields.

## AI use and boundaries

- The local Ollama model is used only to read a PDF page or JPG/PNG image into a fixed JSON schema, and to reword a deterministic, already-grounded chat answer. Uploaded text is treated as untrusted input.
- Extraction values include units, confidence, and nulls for missing fields. Values are schema-checked, range-checked, and unit-normalized. Out-of-range and low-confidence values are flagged. The user must confirm or correct every field before any estimate is saved. Images are downscaled to at most 1600 pixels on the long side; PDFs are rendered at about 150 dpi and processed one page/request at a time.
- If Ollama is offline, text-based PDFs use `pdfplumber`, images use local Tesseract OCR when installed, and chat uses the existing rule-based knowledge base. A timeout is shown rather than silently treated as a successful AI response.
- Risk probabilities, prototype score bands, hospital approval, access control, consent, and emergency alerts are computed or controlled by ordinary application code, never by the LLM. Advice is selected by deterministic rules; the model does not generate new advice. No optional cloud model is configured.
- The default Ollama host is loopback. If `OLLAMA_HOST` is changed to a remote host, report content would be sent there; only do that if you explicitly intend that transfer. Opening the optional map link sends the shared coordinates to the external map provider.

## Model, data, metrics, and limitations

The portal model uses 13 patient-providable fields from the local `data/raw/framingham_heart_study.csv`: age, sex, current smoking, cigarettes per day, blood-pressure medication, reported hypertension, diabetes, total cholesterol, systolic/diastolic blood pressure, BMI, heart rate, and glucose. It predicts the dataset's `TenYearCHD` label. The pipeline uses median imputation with missingness indicators, standardization, class-weighted logistic regression, and sigmoid probability calibration. Rather than using the default 0.5 cutoff, each outer fold selects its High cutoff from calibrated out-of-fold predictions on that fold's training partition, then evaluates it on the untouched outer test fold. The inner selection target is 80% recall to provide margin over the 70% minimum. Five stratified outer folds and internal five-fold calibration were used; results below are from the actual nested run saved in `ml/framingham_metrics.json`:

| Metric | Mean outer-fold result |
|---|---:|
| Recall at selected threshold | 0.7809 |
| ROC-AUC | 0.7240 |
| Precision at selected threshold | 0.2283 |

Pooled outer-fold recall was **0.7811**, pooled precision **0.2283**, and pooled ROC-AUC **0.7228**. Recall ranged from **0.7109 to 0.8372** across folds; every fold met the 0.70 minimum. The precision trade-off is substantial: many positive predictions are false positives in this dataset. These results are not clinical validation.

The deployed score bands use thresholds derived from full-dataset, sigmoid-calibrated out-of-fold probabilities: **Low <8.02%**, **Moderate 8.02%-<11.30%**, and **High >=11.30%**. The moderate boundary targets 90% recall and the High boundary targets 80% recall during threshold selection. They are data-derived prototype display bands, not medical thresholds or clinical triage. The High band displays “Please consult a doctor soon” as a safety prompt. The “what drives this” chart is coefficient-based association, not proof or causation.

The CSV was already present locally and has a Framingham-like field layout, but **source unverified**: its upstream source, exact dataset version, and license were not provided. The CSV is intentionally not committed or redistributed. Do not assume it is an official Framingham release or that it is licensed for redistribution. Obtain and verify an authorized dataset copy before reproducing training or sharing derived artifacts. Run `python train_framingham.py` from the repository root when that CSV is available.

The legacy dataset file is named `ml/legacy/heart.csv`. It is excluded from this repository because its upstream source and redistribution rights have not been verified.

The former Cleveland feature model remains in `clinical_app.py` as an optional legacy mode. Its inputs require clinical test-derived values that ordinary patients may not know; it is not the portal's default model.

## Privacy and safety

- The application uses local SQLite (`instance/heart_risk.sqlite3`) and a private upload directory (`instance/private_uploads`) by default. Upload filenames are replaced with random names. Patients can access and delete their own files; a consenting hospital can access only files that its staff uploaded to that patient's record, not patient-uploaded reports.
- Consent changes, access actions, assessments, and alerts are recorded in local database tables. Access logs use internal identifiers, not patient names or health values. A deleted file's audit metadata remains.
- Browser geolocation is optional and requires the user's permission. Shared alert coordinates are stored locally; opening the map link uses an external map provider.
- Passwords are PBKDF2-hashed. This local prototype is not a production security boundary: SQLite and uploaded files are not encrypted at rest, there is no enterprise identity provider, MFA, backups, retention workflow, or production-grade operational monitoring. Use synthetic data only.
- The model and advice are educational only. The app cannot diagnose, prescribe, recommend medicine changes, or replace a clinician. In an emergency call 112; do not wait for the app or a hospital-dashboard alert.

## Troubleshooting

- **Ollama not running/model missing:** the portal displays “AI assistant offline”; text PDFs, installed Tesseract OCR, and rule-based chat remain available. Confirm `OLLAMA_HOST`, run `ollama serve`, and verify `ollama list` includes `qwen3.5:4b`.
- **Model too slow:** keep `OLLAMA_NUM_CTX=4096`, close other GPU-heavy applications, and increase `OLLAMA_TIMEOUT` if a request is still making progress.
- **Out of memory:** restart Ollama, use the 4096 context, close other GPU workloads, and allow Ollama to offload work to CPU. GPU/quantization behavior is environment-dependent.
- **OCR errors:** install Tesseract, ensure its executable is on `PATH`, restart the terminal/app, and use a clearer, upright scan. Text-based PDFs can use `pdfplumber` when Ollama is offline.
- **Location denied:** allow location access for the local browser page and retry; registration and alerts still work without coordinates.
- **Port in use:** choose another port, for example `streamlit run app.py --server.port 8502`.

## Tests

Run the automated suite from the repository root:

```powershell
python -m pytest -q
```

Tests use temporary databases, generated synthetic reports, and randomized test passwords. They cover authentication/role access, hospital consent and visibility, extraction schema/ranges/unit conversion, offline Ollama behavior, risk estimation, deterministic advice, PDF report generation, private-file access/deletion, alerts, seed idempotency, and the role dashboards.
