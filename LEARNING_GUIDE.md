# Comprehensive Learning Guide: Temporal Bone Pathology Detection

This document is designed to bridge the gap between medical expertise and advanced deep learning engineering. It serves as a unified reference for Computer Science students, Deep Learning engineers, Radiologists, and ENT surgeons.

---

## 1. Project Overview

### 1.1 The Clinical Problem (For Engineers)
The **Temporal Bone** is one of the most complex anatomical structures in the human body, housing the hearing (cochlea, ossicles) and balance organs, as well as the facial nerve.

We are building an AI system to detect three specific pathologies from High-Resolution CT (HRCT) scans:

1.  **Cholesteatoma**: A destructive skin cyst in the middle ear. It can erode bone, cause deafness, and lead to brain abscesses. *Priority: High.*
2.  **Ossicular Chain Discontinuity**: A break in the tiny bones (malleus, incus, stapes) that transmit sound. Causes conductive hearing loss. *Priority: Medium.*
3.  **Facial Nerve Dehiscence**: A defect in the bony canal protecting the facial nerve. If a surgeon doesn't know this exists, they might accidentally damage the nerve, causing facial paralysis. *Priority: Exploratory.*

**Why AI?**
These structures are tiny (millimeters). Identifying subtle erosion or soft tissue masses requires expert training. Even experienced radiologists can miss small cholesteatomas or dehiscences. An AI assistant can act as a "second pair of eyes."

### 1.2 The Technical Solution (For Clinicians)
We treat this as a **3D Computer Vision** problem.
- **Input**: A 3D block of CT images (a "volume") representing the patient's ear.
- **Model**: A **3D ResNet** (Residual Neural Network). Think of it as a mathematical system that learns to recognize 3D shapes (like the shape of a healthy ossicle vs. a broken one).
- **Attention (CBAM)**: We add an "Attention Mechanism" that teaches the model to focus on the bone and ignore the empty air spaces, much like a radiologist zooms in on specific areas.
- **Multi-Task Learning**: The model predicts all three pathologies simultaneously, learning the relationships between them (e.g., cholesteatoma often causes ossicular erosion).

---

## 2. Phase 1: Data Ingestion (DICOM to 3D Volumes)

This phase converts raw hospital data into a clean format our AI can understand.

### 2.1 Medical Context: Understanding the Data
*   **DICOM**: Digital Imaging and Communications in Medicine. It's not just an image; it contains metadata (Patient ID, slice thickness, etc.).
*   **Hounsfield Units (HU)**: The "brightness" in a CT scan isn't random. It measures density.
    *   Air = -1000 HU
    *   Water = 0 HU
    *   Bone = +700 to +3000 HU
*   **Bone Windowing**: To see the fine details of the ear, we adjust the contrast to focus only on high-density ranges. We use a **Window Width (WW)** of 4000 and **Window Level (WL)** of 700. This makes soft tissue look gray/invisible and bone look white and sharp.

### 2.2 Technical Deep Dive: 3D Volume Construction
Raw DICOMs come as a series of 2D image files (slices). We must stack them to create a 3D numpy array.

**Key Challenges:**
1.  **Anisotropy**: CT slices might be thick (e.g., 0.6mm) but pixels within the slice are small (0.2mm). The voxels (3D pixels) are rectangular prisms, not cubes. We perform **Isotropic Resampling** to make them perfect cubes (0.335mm × 0.335mm × 0.335mm), preventing the image from looking "stretched."
2.  **Coordinate Systems**: We sort slices by their "Image Position Patient (Z)" attribute to ensure the head is stacked correctly from bottom to top.

### 2.3 Code Logic
*File: `pipeline/phase1_dicom_ingestion.py` & `utils/dicom_processor.py`*

The pipeline performs these steps:
1.  **Load Series**: Reads all `.dcm` files for a patient.
2.  **Sort**: Sorts by Z-position.
3.  **Volume Creation**: Stacks them into a `(Depth, Height, Width)` array.
4.  **Windowing**: Applies the formula: `Image = (Image - (WL - WW/2)) / WW`.
5.  **Splitting**: The head contains two ears! We calculate the midline (Width / 2) and split the volume into `Left` and `Right` halves. Each ear is now an independent sample.

---

## 3. Phase 2: ROI Extraction (Finding the Needle in the Haystack)

A full head CT is huge (512×512×200 voxels). The middle ear is tiny. Feeding the whole head to an AI is inefficient. We need to cut out a small box (Region of Interest or ROI) containing just the ear.

### 3.1 Medical Context: Anatomical Landmarks
To find the middle ear consistently, we look for the **Cochlea** (the snail-shaped hearing organ). It is the hardest bone in the body and very stable (doesn't change shape much).
*   **Apex**: The top tip of the snail.
*   **Basal Turn**: The bottom curve.
*   **Round Window**: A specific opening at the bottom.

If we find the cochlea, we know the middle ear (ossicles, attic) is immediately **lateral** (outwards) to it.

### 3.2 Technical Deep Dive: Two-Stage Detection (SMICNet)
We use a specialized lightweight neural network called **SMICNet** to find these landmarks.

**Step 1: Coarse Search (The "Glance")**
The model scans the whole volume with a large step size (checking every 5th voxel) to find the general neighborhood of the cochlea.

**Step 2: Fine Search (The "Stare")**
Once the neighborhood is found, it scans every single voxel in that small area to pinpoint the exact center of the Apex, Basal Turn, and Round Window.

**Step 3: Geometric Calculation**
*   **Center**: We define the ROI center based on the **Basal Turn** (Z-level) and moving slightly **Lateral** (X-axis) to capture the middle ear space.
*   **Crop**: We cut a fixed `128×128×128` cube around this center. This ensures every input to our main AI is perfectly centered on the pathology.

### 3.3 Code Analysis: `phase2a_landmark_detection.py`

This script implements the search logic.

```python
# Key Snippet from phase2a_landmark_detection.py

def predict_volume(self, volume_data, side='left', coarse_step=5):
    # ...

    # 1. Coarse Search
    # Iterate through the volume with a large step (coarse_step)
    # Extract 81x81 patches and feed to SMICNet
    for batch_start in range(0, len(all_coords), self.COARSE_BATCH_SIZE):
        # ... get predictions ...
        # Keep track of the location with the highest probability

    # 2. Fine Search
    # Go back to the best location found above
    # Search every single voxel in a small radius (range_set=20)
    for i, (pz, py, px) in enumerate(valid_coords):
        # Build a probability map for Apex, Basal, Round Window
        prob_map_apex[lz, ly, lx] = preds[i, 0]
        # ...

    # 3. Centroid Extraction
    # Find the weighted center of the probability cluster
    loc_local = ndi.center_of_mass(pmap)
```

**Jargon Buster:**
*   **Sliding Window**: Moving a small box (the window) across a large image, classifying the content at each step.
*   **Centroid/Center of Mass**: Instead of just taking the single brightest pixel (maximum), we average the positions of all bright pixels. This gives sub-pixel accuracy (e.g., coordinate 45.3 instead of 45).

### 3.4 Code Analysis: `phase2b_roi_from_landmarks.py`

This script uses the coordinates to crop the box.

```python
# Key Snippet from phase2b_roi_from_landmarks.py

def compute_middle_ear_center(self, landmarks, side):
    # ...
    # 1. Z Center: Aligned with Basal turn (vertical anchor)
    z_center = basal[0]

    # 2. Y Center (Anterior-Posterior): Average of Apex and Basal
    y_center = (apex[1] + basal[1]) / 2

    # 3. X Center (Lateral-Medial):
    # The middle ear is OUTWARDS (lateral) from the cochlea.
    # If Left Ear: +X direction. If Right Ear: -X direction.
    lateral_offset_px = self.offsets_mm['lateral'] / self.spacing_mm

    if side == 'left':
        x_center = basal[2] + lateral_offset_px
    else:
        x_center = basal[2] - lateral_offset_px

    return np.array([z_center, y_center, x_center])
```

---

## 4. Phase 3: Dataset Stratification (The Setup)

Before we train, we must organize our data. This is critical for getting reliable results.

### 4.1 Data Science Insight: The Leakage Trap
If Patient A has two ears (Left and Right) with the same disease, and we put the Left Ear in the **Training Set** (study guide) and the Right Ear in the **Test Set** (exam), the model might just "memorize" Patient A's anatomy instead of learning the disease features. This is called **Data Leakage**.

**Solution**: We perform **Patient-Level Splitting**. If Patient A is in the training set, *both* of their ears go there.

### 4.2 Medical Insight: Multi-Label Reality
Patients don't just have "one disease." A patient can have **Cholesteatoma AND Ossicular Discontinuity**.
If we just split randomly, we might end up with all the severe cases in one pile. We use **Multilabel Stratified K-Fold** cross-validation to ensure every split has a balanced mix of all diseases.

### 4.3 Code Logic
*File: `pipeline/phase3_dataset_stratification.py`*

```python
# Key concept: Grouping by Patient ID
patient_labels = labels_df.groupby('patient_id').agg({
    'cholesteatoma': 'max',  # If either ear has it, patient is positive
    'ear_ids': list
})

# Stratified Split
mskf = MultilabelStratifiedKFold(n_splits=5)
# Splits based on patient IDs, not individual ears
for train_idx, val_idx in mskf.split(patient_ids, label_matrix):
    # ...
```

---

## 5. Phase 4: Model Architecture (The Brain)

This is the core Deep Learning component.

### 5.1 Technical Deep Dive: 3D ResNet-18
We use a **3D ResNet (Residual Network)**.

*   **3D Convolution (`nn.Conv3d`)**: Traditional image AI (like for cats/dogs) uses 2D filters. Our filters are cubes (3×3×3). They slide through the volume to detect 3D features (e.g., a spherical cyst or a linear fracture).
*   **Residual Connections**: As networks get deep, they forget what the original input looked like. ResNet adds "skip connections" (shortcuts) that let information bypass layers. This allows us to train deeper networks without getting "lost."

### 5.2 Technical Deep Dive: CBAM Attention
We attach a **Convolutional Block Attention Module (CBAM)** to the network.
*   **Channel Attention ("What to look for")**: It looks at the features (e.g., "bone texture", "soft tissue texture") and decides which are important. It might turn down the volume on "air features" and turn up "bone features."
*   **Spatial Attention ("Where to look")**: It creates a heatmap of important regions. It realizes that the corners of the box (filled with air or brain) are irrelevant, and focuses on the center (middle ear).

### 5.3 Code Analysis: `models/resnet3d.py`

```python
class BasicBlock3D(nn.Module):
    def __init__(self, ... use_cbam=False):
        # Standard Convolutional Layers
        self.conv1 = conv3x3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        # ...

        # The Attention Module
        self.cbam = CBAM3D(planes) if use_cbam else None

    def forward(self, x):
        identity = x  # Save the input for the skip connection

        out = self.conv1(x)
        # ... layers ...

        # Apply Attention: "Focus!"
        if self.cbam is not None:
            out = self.cbam(out)

        # The Residual Connection: Add original input back
        out += identity
        out = self.relu(out)
        return out
```

### 5.4 Code Analysis: `models/losses.py` (Handling Missing Data)
Sometimes, a surgeon doesn't check the facial nerve (reported as NULL). We can't train on NULL.
We use a **Masked Loss**.

```python
class MaskedMultiTaskLoss(nn.Module):
    def forward(self, preds, targets, masks):
        # Calculate loss for Cholesteatoma (always present)
        loss_c = self.loss_chole(preds[:, 0], targets[:, 0])

        # Calculate loss for Facial Nerve
        loss_f = self.loss_facial(preds[:, 2], targets[:, 2])

        # APPLY MASK: If mask is 0 (NULL), loss becomes 0
        loss_f = loss_f * masks[:, 2]

        # Weighted Sum: We care more about Cholesteatoma (0.5) than Facial Nerve (0.2)
        total_loss = 0.5 * loss_c + ... + 0.2 * loss_f
        return total_loss
```

**Jargon Buster:**
*   **Logits**: The raw, unnormalized scores output by the model (e.g., -2.5 or +1.8).
*   **Sigmoid**: A function that squashes logits into a probability between 0 and 1 (e.g., -2.5 -> 7%, +1.8 -> 86%).
*   **BCE (Binary Cross Entropy)**: A math formula that penalizes the model heavily if it predicts "No" when the answer is "Yes" (and vice versa).

---

## 6. Phase 5: Evaluation & Validation (The Report Card)

Training is only half the battle. We need to prove the model works.

### 6.1 Medical Context: Sensitivity vs. Specificity
For a surgeon, missing a cholesteatoma (False Negative) is bad—it could grow and cause damage. But telling a healthy patient they need surgery (False Positive) is also bad.
*   **Sensitivity (Recall)**: "Of all patients who *have* the disease, how many did we find?" (We want this > 90%).
*   **Specificity**: "Of all patients who are *healthy*, how many did we correctly clear?"

### 6.2 Technical Deep Dive: Robust Statistics
We don't just calculate one score (e.g., "Accuracy: 85%"). That could be luck.
*   **Bootstrap Confidence Intervals**: We simulate "what if we had different patients?" by randomly resampling our test set 1,000 times. This gives us a range: "Accuracy is 85% ± 3% (95% CI)".
*   **Ensemble**: We don't rely on one model. We train 5 separate models (from Phase 3 splits) and let them "vote." This reduces random errors.

### 6.3 Interpretability: Grad-CAM
Doctors need to trust the AI. **Grad-CAM** (Gradient-weighted Class Activation Mapping) produces a heatmap showing *where* the model is looking.
*   If the model predicts "Cholesteatoma" and highlights the middle ear cavity → **Trustworthy**.
*   If the model predicts "Cholesteatoma" but highlights the brain or the pillow → **Suspicious (Artifact)**.

### 6.4 Code Logic
*File: `pipeline/phase5_model_evaluation.py`*

```python
# Key logic: Ensemble Prediction
def ensemble_predict(models, dataloader):
    # Collect predictions from all 5 models
    all_preds = []
    for model in models:
        probs = model(images)
        all_preds.append(probs)

    # Average them ("Wisdom of the Crowd")
    ensemble_probs = np.mean(all_preds, axis=0)
    return ensemble_probs
```

```python
# Key logic: Bootstrap Metrics
def bootstrap_auc(y_true, y_pred, n_bootstrap=1000):
    # Repeat 1000 times...
    for i in range(n_bootstrap):
        # Pick random samples with replacement
        indices = np.random.randint(0, len(y_true), len(y_true))
        # Calculate AUC for this random batch
        score = roc_auc_score(y_true[indices], y_pred[indices])
        scores.append(score)

    # Report the 2.5th and 97.5th percentile (95% range)
    return np.percentile(scores, [2.5, 97.5])
```

---

## 7. Synthesis: Putting It All Together

### 7.1 For the Surgeon
This system is a **Clinical Decision Support Tool**. It processes the HRCT before you enter the reading room.
*   **Output**: It flags "High Risk for Cholesteatoma (92%)".
*   **Verification**: You open the Grad-CAM viewer. It highlights a soft tissue mass in the attic. You correlate this with your visual inspection.
*   **Value**: It reduces fatigue and ensures you don't miss subtle secondary findings (like a dehiscence) when focused on the primary pathology.

### 7.2 For the Deep Learning Engineer
This is a **Production-Grade Medical Pipeline**.
*   **Modular**: Each phase (Ingestion, ROI, Training) is decoupled.
*   **Robust**: Handles real-world messiness (anisotropy, missing labels, varying image sizes).
*   **State-of-the-Art**: Uses 3D ResNets, CBAM Attention, and Focal/Masked Loss.
*   **Verifiable**: Includes rigorous statistical evaluation (Bootstrap CI) and explainability (Grad-CAM).

### 7.3 For the CS Student
This project demonstrates the full lifecycle of Applied AI:
1.  **Data Cleaning** is 80% of the work (Phase 1 & 2).
2.  **Domain Knowledge** (Anatomy) is crucial for feature engineering (ROI extraction).
3.  **Model Architecture** (ResNet) is standard, but **Adaptation** (3D, Attention, Multi-task) makes it work.
4.  **Evaluation** requires more than just "Accuracy."

---
