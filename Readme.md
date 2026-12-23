# Project Vajrahasta — AI-Based Prosthetic Hand

Research repository for a modular prosthetic-hand project. The current public snapshot includes bottle instance-segmentation training scripts and notebooks. The broader system described below is a project objective, not a claim that each component is implemented or validated.

**Reproduce the bottle-segmentation training:** Open [`ml_acrhitecture/train_bottle_segmentation_colab.ipynb`](ml_acrhitecture/train_bottle_segmentation_colab.ipynb) in Google Colab, or follow the cell-marked [`train_bottle_segmentation_colab.py`](ml_acrhitecture/train_bottle_segmentation_colab.py). The script expects a GPU runtime, Google Drive, and a `ROBOFLOW_API_KEY` Colab secret with access to the configured dataset. It installs Ultralytics and Roboflow, trains YOLO11n-seg, and evaluates on the test split. Dataset access, training, and results have not been independently verified here.

**Demo:** Add a current segmentation screenshot or recording here.

The proposed system is designed to combine:

- EMG gesture recognition
- Computer vision
- Voice commands
- Grip recommendation
- Grip-force prediction
- Slip detection
- Multimodal sensor fusion
- AI decision making
- Adaptive learning
- TinyML deployment
- Android companion application
- Virtual prosthetic-hand simulation

The current development strategy is **software-first** because physical hardware is not yet available.

---

# 1. Project Objective

Project Vajrahasta aims to develop an intelligent prosthetic-hand control system with:

- EMG-based user-intent recognition
- Vision-based object detection
- Voice-based command recognition
- Grip recommendation
- Grip-force prediction
- Slip detection
- Multimodal AI decision making
- Closed-loop feedback
- Adaptive/personalized learning
- TinyML deployment
- Android companion application
- Virtual prosthetic-hand simulation

The software architecture is designed so that AI models can first be developed and validated on a PC and later deployed to embedded hardware such as ESP32-S3 or STM32.

---

# 2. Current Development Strategy

Because physical hardware is not currently available, development follows this order:

```text
Public / Synthetic Datasets
        ↓
Data Processing
        ↓
AI Model Training
        ↓
Model Evaluation
        ↓
Model Optimization
        ↓
Multimodal Decision Engine
        ↓
Virtual Prosthetic Simulation
        ↓
Embedded Deployment
        ↓
Physical Hardware Integration
```
