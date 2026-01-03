# SetSolverKilo

An Android mobile app that uses computer vision and machine learning to detect Set card game cards from camera photos, classify card attributes (shape, color, number, fill), and find valid Set solutions.

## Features

- **Card Detection**: Uses YOLO v8 model to detect Set cards from camera photos
- **Card Classification**: Classifies card attributes using ML models:
  - Shape (Oval, Diamond, Squiggle)
  - Color (Red, Green, Purple)
  - Number (1, 2, 3)
  - Fill (Empty, Dashed, Full)
- **Solution Finding**: Automatically finds all valid Set combinations
- **Manual Correction**: Users can correct misclassifications

## Technology Stack

- **Framework**: Jetpack Compose (Kotlin)
- **Camera**: CameraX
- **ML Runtime**: TensorFlow Lite
- **State Management**: Kotlin Coroutines + StateFlow

## Getting Started

### Prerequisites

- Android 8+ (API 26+)
- VS Code with Android extensions
- Gradle with Kotlin DSL

### Installation

1. Clone the repository:
```bash
git clone https://github.com/Vertigo128/SetSolverKilo.git
```

2. Open the project in Android Studio or VS Code

3. Build and run the app on a physical Android device

## Project Structure

```
SetSolverKilo/
├── app/
│   ├── src/
│   │   ├── main/
│   │   │   ├── assets/models/  # TensorFlow Lite models
│   │   │   ├── java/
│   │   │   └── res/
│   │   └── test/
├── build.gradle.kts
└── settings.gradle.kts
```

## License

MIT License

An Android mobile app that uses computer vision and machine learning to detect Set card game cards from camera photos, classify card attributes (shape, color, number, fill), and find valid Set solutions.

## Features

- **Card Detection**: Uses YOLO v8 model to detect Set cards from camera photos
- **Card Classification**: Classifies card attributes using ML models:
  - Shape (Oval, Diamond, Squiggle)
  - Color (Red, Green, Purple)
  - Number (1, 2, 3)
  - Fill (Empty, Dashed, Full)
- **Solution Finding**: Automatically finds all valid Set combinations
- **Manual Correction**: Users can correct misclassifications

## Technology Stack

- **Framework**: Jetpack Compose (Kotlin)
- **Camera**: CameraX
- **ML Runtime**: TensorFlow Lite
- **State Management**: Kotlin Coroutines + StateFlow

## Getting Started

### Prerequisites

- Android 8+ (API 26+)
- VS Code with Android extensions
- Gradle with Kotlin DSL

### Installation

1. Clone the repository:
```bash
git clone https://github.com/Vertigo128/SetSolverKilo.git
```

2. Open the project in Android Studio or VS Code

3. Build and run the app on a physical Android device

## Project Structure

```
SetSolverKilo/
├── app/
│   ├── src/
│   │   ├── main/
│   │   │   ├── assets/models/  # TensorFlow Lite models
│   │   │   ├── java/
│   │   │   └── res/
│   │   └── test/
├── build.gradle.kts
└── settings.gradle.kts
```

## License

MIT License

