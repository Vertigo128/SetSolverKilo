# Set Card Game Solver - Android App Specification (Jetpack Compose Version)

**Version:** 2.0  
**Date:** 2026-01-03  
**Target Platform:** Android 8+ (API 26+)  
**Framework:** Jetpack Compose + CameraX + TensorFlow Lite  
**Development Environment:** VS Code  
**Status:** Requirements Complete

---

## 1. Project Overview

### 1.1 Purpose
Build an Android mobile app that uses computer vision and machine learning to:
- Detect Set game cards from camera photos
- Classify card attributes (shape, color, number, fill)
- Find and display valid Set solutions
- Allow users to correct misclassifications

### 1.2 Current ML Pipeline
The app will integrate 5 existing PyTorch models:
1. **YOLO v8** - Card detection (bounding boxes)
2. **Shape Classifier** - Identifies oval/diamond/squiggle
3. **Color Classifier** - Identifies red/green/purple
4. **Number Classifier** - Identifies 1/2/3 cards
5. **Fill Classifier** - Identifies empty/dashed/full

### 1.3 Target Users
- Set card game players
- Beginners learning the game
- Users who want quick solution validation

---

## 2. Technology Stack

### 2.1 Framework & Libraries
- **UI Framework:** Jetpack Compose (Kotlin)
- **Camera:** CameraX
- **ML Runtime:** TensorFlow Lite
- **State Management:** Kotlin Coroutines + StateFlow
- **Navigation:** Compose Navigation
- **Image Loading:** Coil

### 2.2 Model Deployment
- **Format:** TensorFlow Lite (.tflite files)
- **Conversion Path:** PyTorch → ONNX → TensorFlow Lite
- **Optimization:** Int8 quantization for all models
- **Bundling:** All models bundled in APK

### 2.3 Development Environment
- **IDE:** VS Code with Android extensions
- **Min Android Version:** Android 8 (API 26)
- **Target Version:** Latest stable Android
- **Build Tool:** Gradle with Kotlin DSL

---

## 3. Application Flow

### 3.1 Screen Architecture
The app uses wizard flow (step-by-step navigation):

```
[Camera Screen] → [Review/Correction Screen] → [Solutions Screen]
     ↑                      ↓                          ↓
     └──────────────────────┴──────────────────────────┘
                    (Back navigation)
```

### 3.2 User Journey

1. **Launch App** → See camera screen
2. **Frame Cards** → Position Set cards in view
3. **Capture Photo** → Tap capture button
4. **Processing** → App detects and classifies all cards (1-2 seconds)
5. **Review Cards** → See cards with classifications, color-coded confidence
6. **Correct Mistakes** → Tap card to open bottom sheet, select correct attributes
7. **Find Solutions** → View all possible Sets with animated highlighting
8. **New Scan** → Return to camera for another round

---

## 4. Detailed Screen Specifications

### 4.1 Camera Screen

#### Purpose
Capture photos of Set card games with proper framing and quality

#### UI Elements
- **Full-screen camera viewfinder** using CameraX
- **Capture button** (bottom center, large, circular)
- **Frame overlay** - Shows optimal capture area (12-card grid guide)
- **Processing indicator** - Shows when image is being processed

#### Behavior
- Camera starts automatically when screen loads
- User frames cards and taps capture
- Image is processed and user navigates to Review screen
- Back button exits app

---

### 4.2 Review/Correction Screen

#### Purpose
Display detected cards in organized grid, allow users to fix misclassifications with bottom sheet picker

#### UI Elements
- **Card Grid** - Display detected cards in organized layout
  - Each card shows cropped image with bounding box overlay
  - Color-coded confidence border:
    - High confidence: Green border
    - Medium confidence: Yellow border
    - Low confidence: Red border
  - Attribute labels below each card (Shape, Color, Fill, Number)

- **Bottom Sheet** (appears when card is tapped)
  - 4 circular buttons for each attribute
  - Each attribute group clearly labeled
  - Tapping cycles through options
  - "Confirm" button to save changes

- **Action Buttons**
  - **Recapture** - Return to camera
  - **Find Sets** - Proceed to solutions

#### Interaction: Card Correction Flow
1. **Tap any card** → Bottom sheet slides up with attribute pickers
2. **Tap attribute buttons** → Cycle through shape/color/fill/number options
3. **Tap Confirm** → Bottom sheet closes, card updates with new labels
4. **Tap "Find Sets"** → Navigate to solutions screen

#### Data Correction Features
- **Add card manually** - Button to draw bounding box around undetected card
- **Remove false positives** - Swipe card left/right to delete
- **Confidence indicator** - Color-coded borders based on model confidence

---

### 4.3 Solutions Screen

#### Purpose
Display all valid Set solutions found in the detected cards with animated highlighting

#### UI Elements
- **Card Grid** - All detected cards visible
  - Cards in current solution **pulse/highlight** in sequence
  - Non-matching cards at reduced opacity (80%)

- **Solution Counter** - "Solution X of Y" at top

- **Swipe Navigation** - Horizontal swipe to see next/previous solution

- **Action Buttons**
  - **Back to Review** - Return to correction screen
  - **New Scan** - Return to camera

#### Behavior
- **Animated pulsing** - Solution cards pulse in sequence (card 1 → 2 → 3)
- **Swipe right** → Next solution
- **Swipe left** → Previous solution
- **No Sets Found** - Show message with options to review cards or recapture

---

### 4.4 Settings Screen (Optional)

#### Settings Options
- **Model Confidence Threshold** - Slider: 0% - 100% (default: 70%)
- **Haptic Feedback** - Toggle ON/OFF
- **App Version** - Display version number

---

## 5. ML Model Integration

### 5.1 Model Conversion Process

Convert existing PyTorch models to TensorFlow Lite:

```bash
# Step 1: PyTorch → ONNX
python -m torch.onnx.export model.pt model.onnx

# Step 2: ONNX → TensorFlow
python -m onnx_tf.backend.prepare model.onnx

# Step 3: TensorFlow → TFLite (with int8 quantization)
python tflite_convert --saved_model_dir=tf_model --output_file=model.tflite
```

**Required conversions:**
1. YOLO card detector → `card_detector.tflite`
2. Shape classifier → `shape_classifier.tflite`
3. Color classifier → `color_classifier.tflite`
4. Number classifier → `number_classifier.tflite`
5. Fill classifier → `fill_classifier.tflite`

### 5.2 Model Files in Android

Place converted models in:
```
app/src/main/assets/models/
├── card_detector.tflite
├── shape_classifier.tflite
├── color_classifier.tflite
├── number_classifier.tflite
└── fill_classifier.tflite
```

### 5.3 Inference Pipeline

**On capture button press:**

1. **Card Detection (YOLO)**
   - Input: Full captured image (resized to 640x640)
   - Output: Bounding boxes [x, y, w, h, confidence]
   - Filter: confidence > threshold (default: 70%)

2. **Card Cropping**
   - Crop each bounding box from original image
   - Resize to classifier input size (224x224)
   - Normalize pixel values

3. **Feature Classification (4 parallel classifiers)**
   - Run shape, color, number, fill classifiers on each card
   - Input: Cropped card image (224x224)
   - Output: Class probabilities
   - Select: argmax(probabilities) as prediction

4. **Result Assembly**
   - Combine bounding boxes + classifications
   - Sort cards spatially (left-to-right, top-to-bottom)
   - Display in Review screen

**Performance target:** Complete pipeline in 1-2 seconds on mid-range device

### 5.4 Progress Indicators
- Step 1: "Detecting cards..." (0-30%)
- Step 2: "Classifying shapes..." (30-50%)
- Step 3: "Classifying colors..." (50-70%)
- Step 4: "Classifying fills..." (70-85%)
- Step 5: "Classifying numbers..." (85-95%)
- Step 6: "Finding solutions..." (95-100%)

---

## 6. Set Solution Algorithm

### 6.1 Algorithm
Check all combinations of 3 cards from detected cards:

```kotlin
fun findAllSets(cards: List<Card>): List<List<Card>> {
    val sets = mutableListOf<List<Card>>()
    val n = cards.size

    // Check all C(n, 3) combinations
    for (i in 0 until n - 2) {
        for (j in i + 1 until n - 1) {
            for (k in j + 1 until n) {
                if (isValidSet(cards[i], cards[j], cards[k])) {
                    sets.add(listOf(cards[i], cards[j], cards[k]))
                }
            }
        }
    }

    return sets
}

fun isValidSet(card1: Card, card2: Card, card3: Card): Boolean {
    val attributes = listOf(
        Triple(card1.shape, card2.shape, card3.shape),
        Triple(card1.color, card2.color, card3.color),
        Triple(card1.fill, card2.fill, card3.fill),
        Triple(card1.number, card2.number, card3.number)
    )

    return attributes.all { (a, b, c) ->
        val unique = setOf(a, b, c)
        unique.size == 1 || unique.size == 3
    }
}
```

### 6.2 Performance
- For 12 cards: C(12,3) = 220 combinations
- For 15 cards: C(15,3) = 455 combinations
- Negligible computation time (<10ms)

### 6.3 Edge Cases
- **Flexible card count:** Support 3-27 cards
- **No-Solution warning:** "No valid Sets found. Check card classifications."
- **Partial Sets:** (Future) Highlight cards that are "almost" a Set

---

## 7. Visual Design Specifications

### 7.1 Theme
- **Color Scheme:** Light theme only
- **Primary Color:** Blue (#2196F3)
- **Background:** White (#FFFFFF)
- **Card Background:** Light gray (#F5F5F5)
- **Text:** Dark gray (#212121)

### 7.2 Confidence Colors
- High confidence (≥80%): Green (#4CAF50)
- Medium confidence (50-80%): Yellow (#FFC107)
- Low confidence (<50%): Red (#F44336)

### 7.3 Solution Highlighting
- **Pulsing animation:** 1 second cycle, cards highlight in sequence
- **Non-matched cards:** 80% opacity
- **Border Color:** Primary blue (#2196F3)

---

## 8. Error Handling & Edge Cases

### 8.1 Camera Errors
- **Permission Denied:** Show dialog with button to open app settings
- **Camera Unavailable:** Show error with retry button

### 8.2 Detection Errors
- **No Cards Detected:** "No cards detected. Please ensure cards are visible."
- **Partial Detection:** Warning banner with card count, options to recapture or continue
- **Model Loading Error:** "App data corrupted. Please reinstall."

### 8.3 Performance Issues
- **Slow Inference (>5s):** Extended progress indicator with message
- **Out of Memory:** Reduce resolution, retry, or show error

### 8.4 Error Logging
- Local error logging for debugging (no cloud upload)
- Graceful degradation with user-friendly messages

---

## 9. Testing Strategy

### 9.1 Testing Approach
- **Unit Tests:** Test solution algorithm and business logic
- **Integration Tests:** Test model loading, inference pipeline, capture flow
- **No UI tests** (per requirements)

### 9.2 Device Testing
- **Physical Android phone** (Android 8+)
- Test on multiple device types (low-end, mid-range, flagship)

### 9.3 Test Scenarios
- Capture photo with 12 cards → detect all cards
- Capture photo with 15 cards → detect all cards
- Correct misclassified card → verify update
- Find solutions → display all valid Sets
- No Sets found → display appropriate message

---

## 10. Build & Deployment

### 10.1 Build Process
- Manual build via command line with Gradle
- Prepare for Google Play Store submission
- Generate signed APK/AAB

### 10.2 App Size Target
- <50MB total app size (with quantized models)

---

## 11. Development Phases

### Phase 1: Setup & Model Conversion (1-2 weeks)
- [ ] Set up Android project with Jetpack Compose
- [ ] Install CameraX, TFLite dependencies
- [ ] Convert PyTorch models to TFLite (ONNX intermediate)
- [ ] Verify model outputs match original PyTorch models

### Phase 2: Core Camera & Detection (2-3 weeks)
- [ ] Implement CameraX integration
- [ ] Build camera screen with capture button
- [ ] Integrate YOLO TFLite model for card detection
- [ ] Implement card cropping pipeline

### Phase 3: Classification Pipeline (2-3 weeks)
- [ ] Integrate 4 classifier TFLite models
- [ ] Build full inference pipeline with progress indicators
- [ ] Implement confidence scoring and color-coded borders

### Phase 4: UI & Correction Flow (2-3 weeks)
- [ ] Build Review/Correction screen with card grid
- [ ] Implement bottom sheet with attribute pickers
- [ ] Add "add card manually" and "remove card" features
- [ ] Connect corrections to state management

### Phase 5: Solutions Display (1-2 weeks)
- [ ] Implement Set-finding algorithm
- [ ] Build Solutions screen with card grid
- [ ] Add animated pulsing/highlighting
- [ ] Implement swipe navigation between solutions

### Phase 6: Polish & Testing (2 weeks)
- [ ] Error handling for all edge cases
- [ ] Performance optimization
- [ ] Unit and integration tests
- [ ] Final bug fixes

### Phase 7: Build & Play Store Prep (1 week)
- [ ] Generate signed build
- [ ] Prepare app store assets
- [ ] Submit to Google Play Store

**Total Estimated Timeline:** 11-15 weeks (3-4 months)

---

## 12. Technical Risks & Mitigations

### Risk 1: Model Performance Too Slow
**Impact:** High  
**Mitigation:**
- Quantize models aggressively (int8)
- Reduce input image resolution if needed
- Test early on target devices

### Risk 2: Model Accuracy Too Low on Mobile
**Impact:** High  
**Mitigation:**
- Thorough testing with real cards
- Provide easy correction UI
- Collect user corrections for future model improvement

### Risk 3: PyTorch → ONNX → TFLite Conversion Issues
**Impact:** High  
**Mitigation:**
- Test conversion early
- Validate converted model outputs
- Alternative: Use PyTorch Mobile if conversion fails

### Risk 4: Camera Quality Varies Across Devices
**Impact:** Medium  
**Mitigation:**
- Provide lighting quality guidance
- Test on multiple devices
- Robust preprocessing pipeline

---

## 13. Success Metrics

### Technical Metrics
- **Inference Time:** <2 seconds for full pipeline
- **Detection Accuracy:** >95% of cards detected
- **Classification Accuracy:** >90% of attributes correct
- **App Size:** <50MB installed
- **Crash Rate:** <1% of sessions

### User Experience Metrics
- **User Correction Rate:** <20% of cards require correction
- **Session Success Rate:** >90% of scans result in found Sets

---

## 14. Card Attribute Reference

### Shapes
1. Oval - Elliptical shape
2. Diamond - Four-pointed diamond shape
3. Squiggle - Wavy, irregular shape

### Colors
1. Red
2. Green
3. Purple

### Numbers
1. One symbol
2. Two symbols
3. Three symbols

### Fills
1. Empty - Outline only
2. Dashed - Striped/hatched pattern inside
3. Full - Solid color fill

---

## 15. Set Game Rules Summary

A **Set** consists of 3 cards where each attribute (shape, color, number, fill) is either:
- **All the same** across the 3 cards, OR
- **All different** across the 3 cards

**Examples:**

✅ Valid Set (all different):
- Card 1: 1 red empty diamond
- Card 2: 2 green dashed squiggle
- Card 3: 3 purple full oval

✅ Valid Set (all same):
- Card 1: 2 red empty oval
- Card 2: 2 red empty oval
- Card 3: 2 red empty oval

❌ Invalid:
- Card 1: 1 red empty diamond
- Card 2: 2 red empty diamond
- Card 3: 3 green empty diamond
- (Color: 2 same + 1 different → invalid)

---

## Document History

- **v1.0** (2026-01-03): Initial specification (React Native version in ANDROID_APP_SPEC.md)
- **v2.0** (2026-01-03): Jetpack Compose + CameraX + TFLite version

---

**End of Specification Document**

**Version:** 2.0  
**Date:** 2026-01-03  
**Target Platform:** Android 8+ (API 26+)  
**Framework:** Jetpack Compose + CameraX + TensorFlow Lite  
**Development Environment:** VS Code  
**Status:** Requirements Complete

---

## 1. Project Overview

### 1.1 Purpose
Build an Android mobile app that uses computer vision and machine learning to:
- Detect Set game cards from camera photos
- Classify card attributes (shape, color, number, fill)
- Find and display valid Set solutions
- Allow users to correct misclassifications

### 1.2 Current ML Pipeline
The app will integrate 5 existing PyTorch models:
1. **YOLO v8** - Card detection (bounding boxes)
2. **Shape Classifier** - Identifies oval/diamond/squiggle
3. **Color Classifier** - Identifies red/green/purple
4. **Number Classifier** - Identifies 1/2/3 cards
5. **Fill Classifier** - Identifies empty/dashed/full

### 1.3 Target Users
- Set card game players
- Beginners learning the game
- Users who want quick solution validation

---

## 2. Technology Stack

### 2.1 Framework & Libraries
- **UI Framework:** Jetpack Compose (Kotlin)
- **Camera:** CameraX
- **ML Runtime:** TensorFlow Lite
- **State Management:** Kotlin Coroutines + StateFlow
- **Navigation:** Compose Navigation
- **Image Loading:** Coil

### 2.2 Model Deployment
- **Format:** TensorFlow Lite (.tflite files)
- **Conversion Path:** PyTorch → ONNX → TensorFlow Lite
- **Optimization:** Int8 quantization for all models
- **Bundling:** All models bundled in APK

### 2.3 Development Environment
- **IDE:** VS Code with Android extensions
- **Min Android Version:** Android 8 (API 26)
- **Target Version:** Latest stable Android
- **Build Tool:** Gradle with Kotlin DSL

---

## 3. Application Flow

### 3.1 Screen Architecture
The app uses wizard flow (step-by-step navigation):

```
[Camera Screen] → [Review/Correction Screen] → [Solutions Screen]
     ↑                      ↓                          ↓
     └──────────────────────┴──────────────────────────┘
                    (Back navigation)
```

### 3.2 User Journey

1. **Launch App** → See camera screen
2. **Frame Cards** → Position Set cards in view
3. **Capture Photo** → Tap capture button
4. **Processing** → App detects and classifies all cards (1-2 seconds)
5. **Review Cards** → See cards with classifications, color-coded confidence
6. **Correct Mistakes** → Tap card to open bottom sheet, select correct attributes
7. **Find Solutions** → View all possible Sets with animated highlighting
8. **New Scan** → Return to camera for another round

---

## 4. Detailed Screen Specifications

### 4.1 Camera Screen

#### Purpose
Capture photos of Set card games with proper framing and quality

#### UI Elements
- **Full-screen camera viewfinder** using CameraX
- **Capture button** (bottom center, large, circular)
- **Frame overlay** - Shows optimal capture area (12-card grid guide)
- **Processing indicator** - Shows when image is being processed

#### Behavior
- Camera starts automatically when screen loads
- User frames cards and taps capture
- Image is processed and user navigates to Review screen
- Back button exits app

---

### 4.2 Review/Correction Screen

#### Purpose
Display detected cards in organized grid, allow users to fix misclassifications with bottom sheet picker

#### UI Elements
- **Card Grid** - Display detected cards in organized layout
  - Each card shows cropped image with bounding box overlay
  - Color-coded confidence border:
    - High confidence: Green border
    - Medium confidence: Yellow border
    - Low confidence: Red border
  - Attribute labels below each card (Shape, Color, Fill, Number)

- **Bottom Sheet** (appears when card is tapped)
  - 4 circular buttons for each attribute
  - Each attribute group clearly labeled
  - Tapping cycles through options
  - "Confirm" button to save changes

- **Action Buttons**
  - **Recapture** - Return to camera
  - **Find Sets** - Proceed to solutions

#### Interaction: Card Correction Flow
1. **Tap any card** → Bottom sheet slides up with attribute pickers
2. **Tap attribute buttons** → Cycle through shape/color/fill/number options
3. **Tap Confirm** → Bottom sheet closes, card updates with new labels
4. **Tap "Find Sets"** → Navigate to solutions screen

#### Data Correction Features
- **Add card manually** - Button to draw bounding box around undetected card
- **Remove false positives** - Swipe card left/right to delete
- **Confidence indicator** - Color-coded borders based on model confidence

---

### 4.3 Solutions Screen

#### Purpose
Display all valid Set solutions found in the detected cards with animated highlighting

#### UI Elements
- **Card Grid** - All detected cards visible
  - Cards in current solution **pulse/highlight** in sequence
  - Non-matching cards at reduced opacity (80%)

- **Solution Counter** - "Solution X of Y" at top

- **Swipe Navigation** - Horizontal swipe to see next/previous solution

- **Action Buttons**
  - **Back to Review** - Return to correction screen
  - **New Scan** - Return to camera

#### Behavior
- **Animated pulsing** - Solution cards pulse in sequence (card 1 → 2 → 3)
- **Swipe right** → Next solution
- **Swipe left** → Previous solution
- **No Sets Found** - Show message with options to review cards or recapture

---

### 4.4 Settings Screen (Optional)

#### Settings Options
- **Model Confidence Threshold** - Slider: 0% - 100% (default: 70%)
- **Haptic Feedback** - Toggle ON/OFF
- **App Version** - Display version number

---

## 5. ML Model Integration

### 5.1 Model Conversion Process

Convert existing PyTorch models to TensorFlow Lite:

```bash
# Step 1: PyTorch → ONNX
python -m torch.onnx.export model.pt model.onnx

# Step 2: ONNX → TensorFlow
python -m onnx_tf.backend.prepare model.onnx

# Step 3: TensorFlow → TFLite (with int8 quantization)
python tflite_convert --saved_model_dir=tf_model --output_file=model.tflite
```

**Required conversions:**
1. YOLO card detector → `card_detector.tflite`
2. Shape classifier → `shape_classifier.tflite`
3. Color classifier → `color_classifier.tflite`
4. Number classifier → `number_classifier.tflite`
5. Fill classifier → `fill_classifier.tflite`

### 5.2 Model Files in Android

Place converted models in:
```
app/src/main/assets/models/
├── card_detector.tflite
├── shape_classifier.tflite
├── color_classifier.tflite
├── number_classifier.tflite
└── fill_classifier.tflite
```

### 5.3 Inference Pipeline

**On capture button press:**

1. **Card Detection (YOLO)**
   - Input: Full captured image (resized to 640x640)
   - Output: Bounding boxes [x, y, w, h, confidence]
   - Filter: confidence > threshold (default: 70%)

2. **Card Cropping**
   - Crop each bounding box from original image
   - Resize to classifier input size (224x224)
   - Normalize pixel values

3. **Feature Classification (4 parallel classifiers)**
   - Run shape, color, number, fill classifiers on each card
   - Input: Cropped card image (224x224)
   - Output: Class probabilities
   - Select: argmax(probabilities) as prediction

4. **Result Assembly**
   - Combine bounding boxes + classifications
   - Sort cards spatially (left-to-right, top-to-bottom)
   - Display in Review screen

**Performance target:** Complete pipeline in 1-2 seconds on mid-range device

### 5.4 Progress Indicators
- Step 1: "Detecting cards..." (0-30%)
- Step 2: "Classifying shapes..." (30-50%)
- Step 3: "Classifying colors..." (50-70%)
- Step 4: "Classifying fills..." (70-85%)
- Step 5: "Classifying numbers..." (85-95%)
- Step 6: "Finding solutions..." (95-100%)

---

## 6. Set Solution Algorithm

### 6.1 Algorithm
Check all combinations of 3 cards from detected cards:

```kotlin
fun findAllSets(cards: List<Card>): List<List<Card>> {
    val sets = mutableListOf<List<Card>>()
    val n = cards.size

    // Check all C(n, 3) combinations
    for (i in 0 until n - 2) {
        for (j in i + 1 until n - 1) {
            for (k in j + 1 until n) {
                if (isValidSet(cards[i], cards[j], cards[k])) {
                    sets.add(listOf(cards[i], cards[j], cards[k]))
                }
            }
        }
    }

    return sets
}

fun isValidSet(card1: Card, card2: Card, card3: Card): Boolean {
    val attributes = listOf(
        Triple(card1.shape, card2.shape, card3.shape),
        Triple(card1.color, card2.color, card3.color),
        Triple(card1.fill, card2.fill, card3.fill),
        Triple(card1.number, card2.number, card3.number)
    )

    return attributes.all { (a, b, c) ->
        val unique = setOf(a, b, c)
        unique.size == 1 || unique.size == 3
    }
}
```

### 6.2 Performance
- For 12 cards: C(12,3) = 220 combinations
- For 15 cards: C(15,3) = 455 combinations
- Negligible computation time (<10ms)

### 6.3 Edge Cases
- **Flexible card count:** Support 3-27 cards
- **No-Solution warning:** "No valid Sets found. Check card classifications."
- **Partial Sets:** (Future) Highlight cards that are "almost" a Set

---

## 7. Visual Design Specifications

### 7.1 Theme
- **Color Scheme:** Light theme only
- **Primary Color:** Blue (#2196F3)
- **Background:** White (#FFFFFF)
- **Card Background:** Light gray (#F5F5F5)
- **Text:** Dark gray (#212121)

### 7.2 Confidence Colors
- High confidence (≥80%): Green (#4CAF50)
- Medium confidence (50-80%): Yellow (#FFC107)
- Low confidence (<50%): Red (#F44336)

### 7.3 Solution Highlighting
- **Pulsing animation:** 1 second cycle, cards highlight in sequence
- **Non-matched cards:** 80% opacity
- **Border Color:** Primary blue (#2196F3)

---

## 8. Error Handling & Edge Cases

### 8.1 Camera Errors
- **Permission Denied:** Show dialog with button to open app settings
- **Camera Unavailable:** Show error with retry button

### 8.2 Detection Errors
- **No Cards Detected:** "No cards detected. Please ensure cards are visible."
- **Partial Detection:** Warning banner with card count, options to recapture or continue
- **Model Loading Error:** "App data corrupted. Please reinstall."

### 8.3 Performance Issues
- **Slow Inference (>5s):** Extended progress indicator with message
- **Out of Memory:** Reduce resolution, retry, or show error

### 8.4 Error Logging
- Local error logging for debugging (no cloud upload)
- Graceful degradation with user-friendly messages

---

## 9. Testing Strategy

### 9.1 Testing Approach
- **Unit Tests:** Test solution algorithm and business logic
- **Integration Tests:** Test model loading, inference pipeline, capture flow
- **No UI tests** (per requirements)

### 9.2 Device Testing
- **Physical Android phone** (Android 8+)
- Test on multiple device types (low-end, mid-range, flagship)

### 9.3 Test Scenarios
- Capture photo with 12 cards → detect all cards
- Capture photo with 15 cards → detect all cards
- Correct misclassified card → verify update
- Find solutions → display all valid Sets
- No Sets found → display appropriate message

---

## 10. Build & Deployment

### 10.1 Build Process
- Manual build via command line with Gradle
- Prepare for Google Play Store submission
- Generate signed APK/AAB

### 10.2 App Size Target
- <50MB total app size (with quantized models)

---

## 11. Development Phases

### Phase 1: Setup & Model Conversion (1-2 weeks)
- [ ] Set up Android project with Jetpack Compose
- [ ] Install CameraX, TFLite dependencies
- [ ] Convert PyTorch models to TFLite (ONNX intermediate)
- [ ] Verify model outputs match original PyTorch models

### Phase 2: Core Camera & Detection (2-3 weeks)
- [ ] Implement CameraX integration
- [ ] Build camera screen with capture button
- [ ] Integrate YOLO TFLite model for card detection
- [ ] Implement card cropping pipeline

### Phase 3: Classification Pipeline (2-3 weeks)
- [ ] Integrate 4 classifier TFLite models
- [ ] Build full inference pipeline with progress indicators
- [ ] Implement confidence scoring and color-coded borders

### Phase 4: UI & Correction Flow (2-3 weeks)
- [ ] Build Review/Correction screen with card grid
- [ ] Implement bottom sheet with attribute pickers
- [ ] Add "add card manually" and "remove card" features
- [ ] Connect corrections to state management

### Phase 5: Solutions Display (1-2 weeks)
- [ ] Implement Set-finding algorithm
- [ ] Build Solutions screen with card grid
- [ ] Add animated pulsing/highlighting
- [ ] Implement swipe navigation between solutions

### Phase 6: Polish & Testing (2 weeks)
- [ ] Error handling for all edge cases
- [ ] Performance optimization
- [ ] Unit and integration tests
- [ ] Final bug fixes

### Phase 7: Build & Play Store Prep (1 week)
- [ ] Generate signed build
- [ ] Prepare app store assets
- [ ] Submit to Google Play Store

**Total Estimated Timeline:** 11-15 weeks (3-4 months)

---

## 12. Technical Risks & Mitigations

### Risk 1: Model Performance Too Slow
**Impact:** High  
**Mitigation:**
- Quantize models aggressively (int8)
- Reduce input image resolution if needed
- Test early on target devices

### Risk 2: Model Accuracy Too Low on Mobile
**Impact:** High  
**Mitigation:**
- Thorough testing with real cards
- Provide easy correction UI
- Collect user corrections for future model improvement

### Risk 3: PyTorch → ONNX → TFLite Conversion Issues
**Impact:** High  
**Mitigation:**
- Test conversion early
- Validate converted model outputs
- Alternative: Use PyTorch Mobile if conversion fails

### Risk 4: Camera Quality Varies Across Devices
**Impact:** Medium  
**Mitigation:**
- Provide lighting quality guidance
- Test on multiple devices
- Robust preprocessing pipeline

---

## 13. Success Metrics

### Technical Metrics
- **Inference Time:** <2 seconds for full pipeline
- **Detection Accuracy:** >95% of cards detected
- **Classification Accuracy:** >90% of attributes correct
- **App Size:** <50MB installed
- **Crash Rate:** <1% of sessions

### User Experience Metrics
- **User Correction Rate:** <20% of cards require correction
- **Session Success Rate:** >90% of scans result in found Sets

---

## 14. Card Attribute Reference

### Shapes
1. Oval - Elliptical shape
2. Diamond - Four-pointed diamond shape
3. Squiggle - Wavy, irregular shape

### Colors
1. Red
2. Green
3. Purple

### Numbers
1. One symbol
2. Two symbols
3. Three symbols

### Fills
1. Empty - Outline only
2. Dashed - Striped/hatched pattern inside
3. Full - Solid color fill

---

## 15. Set Game Rules Summary

A **Set** consists of 3 cards where each attribute (shape, color, number, fill) is either:
- **All the same** across the 3 cards, OR
- **All different** across the 3 cards

**Examples:**

✅ Valid Set (all different):
- Card 1: 1 red empty diamond
- Card 2: 2 green dashed squiggle
- Card 3: 3 purple full oval

✅ Valid Set (all same):
- Card 1: 2 red empty oval
- Card 2: 2 red empty oval
- Card 3: 2 red empty oval

❌ Invalid:
- Card 1: 1 red empty diamond
- Card 2: 2 red empty diamond
- Card 3: 3 green empty diamond
- (Color: 2 same + 1 different → invalid)

---

## Document History

- **v1.0** (2026-01-03): Initial specification (React Native version in ANDROID_APP_SPEC.md)
- **v2.0** (2026-01-03): Jetpack Compose + CameraX + TFLite version

---

**End of Specification Document**

