<span style="color: red; font-weight: bold;">FYI, this is entriely done with AI</span>

# Overview of the codebase.md

This document provides a comprehensive structural breakdown of the **TotalSegmentator** repository, tailored for the KU Leuven **Privacy and Big Data (H00Y3a)** Privacy Impact Assessment (PIA) project.

---

## 1. High-Level Overview: What TotalSegmentator Does

**TotalSegmentator** is an open-source medical imaging tool developed by Jakob Wasserthal and the Department of Radiology at **University Hospital Basel (USB)**.

### Core Functionality
- **Automated Anatomical Segmentation:** Automatically segments over **117 anatomical structures** (organs, bones, muscles, blood vessels, fat compartments, cardiac chambers) from 3D medical scans (**CT** and **MR**).
- **Deep Learning Foundation:** Built on top of **nnU-Net v2** (a self-configuring 3D convolutional neural network framework for medical image segmentation).
- **Specialized Clinical Sub-pipelines:** Beyond raw segmentation, it generates specialized clinical metrics and reports (e.g., aortic centerline & aneurysm risk, pulmonary artery dimensions, vertebrae height & fracture detection, Evans index for ventricular enlargement).
- **Deployment Modalities:**
  1. CLI tool (`TotalSegmentator`, `totalseg_*`)
  2. Python library (`from totalsegmentator.python_api import totalsegmentator`)
  3. Docker container ([`Dockerfile`](Dockerfile))
  4. MCP server ([`totalsegmentator_mcp`](totalsegmentator_mcp/mcp_server.py) for LLM agent integration)
  5. 3D Slicer plugin / web backend.

---

## 2. End-to-End Processing Workflow

```mermaid
flowchart TD
    A["Input Medical Image (NIfTI / DICOM Series / ZIP)"] --> B["I/O & Preprocessing (dicom_io.py, resampling.py)"]
    B --> C["Coarse / Cropping Stage (Fast 6mm / 3mm nnU-Net)"]
    C --> D["Target Anatomical Crop / Splitting (cropping.py)"]
    D --> E["High-Res Multi-Part Inference (1.5mm 3D nnU-Net Models)"]
    E --> F["Post-Processing & Assembly (postprocessing.py, map_to_binary.py)"]
    F --> G["Feature & Volume Statistics (statistics.py, radiomics)"]
    F --> H["Clinical Report Modules (aorta, spine, pulmonary)"]
    F --> I["Output Exporter (NIfTI / DICOM SEG / RTSTRUCT)"]
    
    subgraph Network_Communications["Network Interactions & External Services"]
        K["Pretrained Weights Download (GitHub / USB Backend)"]
        L["License Verification (backend.totalsegmentator.com)"]
        M["Telemetry Reporting (stats.totalsegmentator.com)"]
    end

    E -.-> K
    B -.-> L
    F -.-> M
```

1. **Input Ingestion & Conversion:** Receives either a `.nii` / `.nii.gz` file or a folder / zip file of DICOM slices. DICOM files are parsed and converted to NIfTI format using `dicom2nifti` (or legacy `dcm2niix`).
2. **Two-Stage Multi-Resolution Pipeline:**
   - **Stage 1 (Coarse):** Runs a low-resolution (6mm or 3mm) model to roughly locate the body, organs, or target region of interest (ROI).
   - **Stage 2 (Fine):** Crops the high-resolution volume around the bounding box of interest and feeds it into the full-resolution (1.5mm) model (often split into 5 sub-models: organs, vertebrae, cardiac, muscles, ribs) to manage GPU memory.
3. **Recombination & Post-Processing:** Assembles multi-part outputs into a single multilabel map or individual class masks, cleans artifacts (removing small disjoint floating components), and resamples back to input resolution.
4. **Export & Side Effects:** Writes NIfTI or DICOM SEG/RTSTRUCT files, calculates morphometrics/radiomics, creates HTML/PNG reports, and triggers background telemetry/license checks.

---

## 3. Directory & File Breakdown

### Root Directory
- [`setup.py`](setup.py) / [`pyproject.toml`](pyproject.toml): Defines package metadata, version (`2.18.0`), dependencies (`torch`, `nnunetv2`, `nibabel`, `dicom2nifti`, `pydicom`, `highdicom`), and console script entrypoints.
- [`Dockerfile`](Dockerfile): Container recipe for running TotalSegmentator in isolated environments (maps container paths, configures CUDA).
- [`AGENTS.md`](AGENTS.md): Guide for non-interactive / automated AI agent driving.
- [`README.md`](README.md) & [`CHANGELOG.md`](CHANGELOG.md): Documentation of features, tasks, licensing, and revision history.

---

### `totalsegmentator/` (Main Package)

#### Core Orchestration & Execution
- [`totalsegmentator/python_api.py`](totalsegmentator/python_api.py):
  - Primary programmatic entry point (`totalsegmentator(...)`).
  - Validates hardware/device (`gpu`, `cpu`, `mps`), builds task configurations, manages coarse-to-fine cropping, coordinates sub-model inference, triggers statistics calculations, calls usage telemetry, and formats output manifests (`build_run_report`).
- [`totalsegmentator/nnunet.py`](totalsegmentator/nnunet.py):
  - The inference engine wrapping `nnunetv2`.
  - Dynamically monkey-patches nnU-Net trainers to prevent foreign module crashes.
  - Controls temporary prediction directories (`tempfile.TemporaryDirectory(prefix="nnunet_tmp_")`), manages multi-part predictions (splitting 117 classes into parts), and handles volume stitching.
- [`totalsegmentator/config.py`](totalsegmentator/config.py):
  - **Crucial for your PIA:** Manages `~/.totalsegmentator/config.json`.
  - Generates a persistent unique identifier (`totalseg_id = "totalseg_" + 8_random_chars`).
  - Sets up environment variables (`nnUNet_raw`, `nnUNet_results`).
  - Handles license storage, online validation against `https://backend.totalsegmentator.com:443/is_valid_license_number`, and offline check (checking for an 18-character key).
  - Implements **`send_usage_stats()`** and **`send_usage_stats_application()`**, transmitting metadata to `https://stats.totalsegmentator.com:443/log_totalseg_run`.
- [`totalsegmentator/registry.py`](totalsegmentator/registry.py):
  - Lightweight registry of tasks, classes, modalities (CT vs. MR), and whether commercial/academic licenses are required.
- [`totalsegmentator/libs.py`](totalsegmentator/libs.py):
  - Downloads model weights from GitHub releases (for free models) or directly from `https://backend.totalsegmentator.com:443/download_weights` (for licensed models) using the stored license key. Unpacks them into local weight directories.
- [`totalsegmentator/download_pretrained_weights.py`](totalsegmentator/download_pretrained_weights.py):
  - CLI script to pre-download model weights before taking a machine offline.

#### Medical Image I/O & Metadata
- [`totalsegmentator/dicom_io.py`](totalsegmentator/dicom_io.py):
  - Converts DICOM to NIfTI using `dicom2nifti` (and downloads/invokes `dcm2niix` as legacy fallback).
  - Handles gantry tilt correction and non-orthogonal slice orientations.
  - Converts NIfTI predictions back to standard clinical outputs:
    - `save_mask_as_rtstruct()`: Uses `rt_utils` to produce DICOM RTSTRUCT.
    - `save_mask_as_dicomseg()`: Uses `highdicom` to produce DICOM SEG.
  - **Key PIA relevance:** Reads source DICOM headers (`PatientID`, `PatientName`, `StudyDate`, `AccessionNumber`, etc.) and attaches them into output DICOM SEG / RTSTRUCT objects.
- [`totalsegmentator/dicom_utils.py`](totalsegmentator/dicom_utils.py):
  - Color space conversion (RGB to CIELab) and SNOMED CT clinical coding mappings for anatomical segment labels.
- [`totalsegmentator/nifti_ext_header.py`](totalsegmentator/nifti_ext_header.py):
  - Reading and writing custom metadata extensions embedded within NIfTI header extensions.

#### Image Pre- & Post-Processing
- [`totalsegmentator/cropping.py`](totalsegmentator/cropping.py): Extracts bounding boxes around specific organs or anatomical regions.
- [`totalsegmentator/resampling.py`](totalsegmentator/resampling.py) / [`totalsegmentator/resample_nnunet.py`](totalsegmentator/resample_nnunet.py): Handles 3D spline/nearest-neighbor voxel resampling between physical scanner spacing and neural network spacing (e.g., 1.5mm, 3.0mm, 6.0mm).
- [`totalsegmentator/postprocessing.py`](totalsegmentator/postprocessing.py): Removes small disjoint floating components/blobs and enforces anatomical topological continuity.
- [`totalsegmentator/map_to_binary.py`](totalsegmentator/map_to_binary.py) / [`totalsegmentator/map_to_total.py`](totalsegmentator/map_to_total.py) / [`totalsegmentator/map_tasks_config.py`](totalsegmentator/map_tasks_config.py): Maps between raw nnU-Net task output indices and human-readable anatomical names.
- [`totalsegmentator/alignment.py`](totalsegmentator/alignment.py) / [`totalsegmentator/registration.py`](totalsegmentator/registration.py): Spatial registration of scans against standard reference frames.

#### Statistics, Rendering & Visualization
- [`totalsegmentator/statistics.py`](totalsegmentator/statistics.py): Computes organ volumes ($mm^3$ / $mL$), mean/std/min/max Hounsfield Unit (HU) intensities, centroid voxel coordinates, bounding boxes, and pyradiomics features.
- [`totalsegmentator/excel.py`](totalsegmentator/excel.py): Exports extracted numerical statistics into structured tabular spreadsheets.
- [`totalsegmentator/preview.py`](totalsegmentator/preview.py) / [`totalsegmentator/rendering.py`](totalsegmentator/rendering.py) / [`totalsegmentator/vtk_utils.py`](totalsegmentator/vtk_utils.py): Uses FURY/VTK or Matplotlib to render 3D surface meshes and 2D multi-planar preview snapshots.

---

### Clinical Submodules (`aorta_report/`, `spine_report/`, `pulmonary_report/`)
These modules take segmentation masks one step further by performing specialized clinical diagnostics:
1. **`aorta_report/`**:
   - Computes aortic centerline (`centerline.py`), curved planar reformation (`cpr.py`), detects anatomical landmarks (root, sinotubular junction, branches), measures diameters, and generates an HTML/PNG report.
2. **`spine_report/`**:
   - Detects vertebral bodies, measures individual vertebrae anterior/middle/posterior heights (`measure_verte_height.py`), detects fractures, classifies contrast-enhancement phase (`phase.py`), and builds clinical spine reports.
3. **`pulmonary_report/`**:
   - Evaluates pulmonary trunk and main pulmonary arteries, computes ratios to assess pulmonary hypertension risk.

---

### Command-Line Executables (`totalsegmentator/bin/`)

| Script Name | Purpose |
|---|---|
| [`totalsegmentator/bin/TotalSegmentator.py`](totalsegmentator/bin/TotalSegmentator.py) | Main user-facing CLI command (`TotalSegmentator -i <input> -o <output> ...`). |
| [`totalsegmentator/bin/totalseg_info.py`](totalsegmentator/bin/totalseg_info.py) | Lightweight capability inquiry tool (lists tasks, classes, and modalities without loading PyTorch). |
| [`totalsegmentator/bin/totalseg_set_license.py`](totalsegmentator/bin/totalseg_set_license.py) | Saves and validates an academic/commercial license string into the user config. |
| [`totalsegmentator/bin/totalseg_combine_masks.py`](totalsegmentator/bin/totalseg_combine_masks.py) | Merges multiple individual binary mask files into a single composite multilabel image. |
| [`totalsegmentator/bin/totalseg_get_phase.py`](totalsegmentator/bin/totalseg_get_phase.py) | Infers contrast phase (native, arterial, venous, portal-venous, delayed). |
| [`totalsegmentator/bin/totalseg_get_modality.py`](totalsegmentator/bin/totalseg_get_modality.py) | Distinguishes whether a NIfTI scan is CT or MR using intensity classifiers. |
| [`totalsegmentator/bin/totalseg_evans_index.py`](totalsegmentator/bin/totalseg_evans_index.py) | Computes Evans index (ratio of ventricular width to inner skull diameter) to detect hydrocephalus. |
| [`totalsegmentator/bin/totalseg_spine_report.py`](totalsegmentator/bin/totalseg_spine_report.py), `totalseg_aorta_report.py`, `totalseg_pulmonary_report.py` | CLI interfaces for generating specialized clinical HTML/NIfTI reports. |

---

### `totalsegmentator_mcp/`
- Implements a Model Context Protocol (MCP) server [`totalsegmentator_mcp/mcp_server.py`](totalsegmentator_mcp/mcp_server.py).
- Allows LLMs and external agents to query capabilities (`list_all_tasks`, `get_class_options`) and execute segmentations programmatically via MCP standard tools.

---

### `tests/` (Automated Testing Framework)
Uses `pytest` to validate functionality:
- [`tests/test_config.py`](tests/test_config.py): Verifies license validation and setting in `config.json`.
- [`tests/test_end_to_end.py`](tests/test_end_to_end.py): Runs actual segmentations against sample CT data (`tests/reference_files/example_ct_sm.nii.gz`) and asserts Dice score overlap against ground truth reference masks.
- [`tests/test_mcp.py`](tests/test_mcp.py): Verifies MCP tool invocation.
- [`tests/test_spine_report.py`](tests/test_spine_report.py), `test_aorta_report.py`, `test_pulmonary_report.py`: Validates clinical reporting pipelines.

---

## 4. Key Privacy & Technical Findings for Your PIA (Part 1, 2 & 3)

Connecting these codebase insights directly to the **Guidelines for Written Report** and **Professor Rafa's feedback**:

### A. The Telemetry / "Phone Home" System (Part 1 & 2)

> [!WARNING]
> **Privacy by Default Violation & De-anonymization Risk**  
> Found in [`totalsegmentator/config.py`](totalsegmentator/config.py) (lines 54–73, 224–286).

- **Default Opt-In:** When TotalSegmentator runs for the first time, `setup_totalseg()` generates a config file with `"send_usage_stats": True`.
- **Persistent Pseudonymous ID:** `totalseg_id = "totalseg_" + 8 random alphanumeric characters` is generated once and stored permanently on disk.
- **Data Exfiltrated to External Endpoint (`https://stats.totalsegmentator.com:443/log_totalseg_run`):**
  - `totalseg_id`
  - `prediction_counter` (sequential counter of how many scans have been processed)
  - `task`, `roi_subset`, `statistics`, `radiomics` (reveals clinical pathology and scan intentions)
  - System metadata: OS, architecture, package version, python version, CUDA availability.
  - **`license_number`:** Critical finding! Because academic and commercial licenses require registering an email/name/institution on `backend.totalsegmentator.com`, transmitting `license_number` alongside `totalseg_id` allows the backend server to **link the pseudonym directly to a specific researcher, department, or hospital**, tracking their exact scan frequency and clinical tasks over time.

---

### B. DICOM Metadata Propagation & Re-identification Risk (Part 1 & 2)

> [!CAUTION]
> **Direct Protected Health Information (PHI) Propagation**  
> Found in [`totalsegmentator/dicom_io.py`](totalsegmentator/dicom_io.py) (lines 463–479, 625–639).

- When exporting to DICOM SEG or DICOM RTSTRUCT, `highdicom` and `rt_utils` copy original DICOM header tags from the source scan (`PatientID`, `PatientName`, `PatientBirthDate`, `StudyDate`, `AccessionNumber`, `ReferringPhysicianName`).
- If an end user assumes the segmentation is an anonymous secondary derivative, sharing this DICOM SEG outside the hospital firewall inadvertently leaks direct Protected Health Information (PHI).

---

### C. Temporary Files & Residual Artifacts (Part 1 & 2)

> [!NOTE]
> **Insecure Temporary File Management**  
> Found across [`totalsegmentator/bin/totalseg_spine_report.py`](totalsegmentator/bin/totalseg_spine_report.py) (lines 58–81) and [`totalsegmentator/nnunet.py`](totalsegmentator/nnunet.py) (line 465).

- Multiple scripts instantiate temporary working directories via `tempfile.mkdtemp()`.
- Several routines lack robust `try ... finally` blocks or contextual managers. If a segmentation crashes or the process is killed midway, unencrypted patient slices, intermediate nifti volumes, and log files remain abandoned in shared OS temporary locations (e.g., `/tmp` on multi-user hospital compute clusters).

---

### D. Automated Test Cases for the PIA (Course Requirement)

> [!IMPORTANT]
> **Course Requirement:** At least 2 issues must have an automated test that initially **fails**, demonstrating the privacy defect.

Based on the codebase analysis, two natural candidates for your `pytest` suite in `tests/`:
1. **Telemetry Default Opt-Out Test:** Assert that a fresh installation sets `"send_usage_stats": False` by default (under GDPR Privacy by Default, Art. 25(2)), or assert that no network calls to `stats.totalsegmentator.com` are emitted during a run. In the current codebase, this test will **fail** because it defaults to `True`.
2. **DICOM Patient De-identification Test:** Assert that when converting DICOM inputs to DICOM SEG, sensitive PHI tags (such as `PatientName`, `PatientBirthDate`, `AccessionNumber`) are stripped or anonymized by default. In the current codebase, this test will **fail** because `save_mask_as_dicomseg` propagates source image tags unmodified.

---

### E. Addressing Professor Rafa's Suggestion: Federated Learning (Part 3)

> [!TIP]
> **Federated Learning Recommendation Details**

- **Current Model:** Centralized offline training. Models were trained on ~1,200–1,500 scans pooled centrally at University Hospital Basel.
- **The Problem:** Many hospitals cannot legally or ethically export raw patient scans due to GDPR / HIPAA constraints and institutional data governance.
- **Federated Learning (FL) Architecture Recommendation:**
  - Instead of sharing raw CT/MR scans, hospitals keep imaging data on-premise behind their firewalls.
  - A central aggregator coordinates model rounds (e.g., using Flower or NVFlare with nnU-Net).
  - **Privacy Considerations to Analyze:**
    - Model Inversion & Reconstruction Attacks: Deep networks can memorize training features; gradients or weights sent to the central coordinator could reconstruct patient anatomy (e.g., facial or bone morphology from CT skull segmentations).
    - Mitigations: Differential Privacy (DP-SGD) and Secure Multi-Party Computation (SMPC) / Secure Aggregation.

---

## 5. Summary of Next Steps for Draft 1 (Due Oct 19)

1. **Application Description (<= 1500 words):** The functional pipeline, stakeholders (radiologists, hospital IT, researchers, software developers), data types (3D volumetric voxels, DICOM headers, telemetry packets), and system architecture diagram.
2. **Initial Threat Model:** Assets at risk (PHI, scan metadata, usage patterns), adversaries (external network eavesdropper, rogue aggregator, unauthorized user on shared compute cluster), and trust boundaries.
3. **Screenshot of Running from Source:** Execute `python tests/tests_os.py` or `TotalSegmentator -i tests/reference_files/example_ct_sm.nii.gz -o test_out --fast` to capture your execution screenshot.
