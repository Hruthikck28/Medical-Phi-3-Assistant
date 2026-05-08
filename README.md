
# ⚕️ Medical-Phi-3-Assistant: End-to-End LLM Fine-Tuning & RLHF Pipeline

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/hruthikck/Medical-Phi-3-Assistant)
[![Model Weights](https://img.shields.io/badge/Model-Adapter-orange)](https://huggingface.co/hruthikck/Medical-Phi-3-Adapter)
[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

## 📌 Project Overview
As a B.Tech student specializing in Data Science and AI/ML, I developed this project to gain hands-on experience with the complete lifecycle of Large Language Models. 

**Medical-Phi-3-Assistant** is a highly specialized, locally runnable AI agent designed to answer complex medical queries. It was built by fine-tuning Microsoft's `Phi-3-mini-4k-instruct` (3.8B parameters) using a two-stage training pipeline: Supervised Fine-Tuning (SFT) for domain knowledge acquisition, followed by Direct Preference Optimization (DPO) for safety and behavioral alignment.

### 🚀 Live Demo
You can interact with the live model here: **[Medical-Phi-3-Assistant on Hugging Face Spaces](https://huggingface.co/spaces/hruthikck/Medical-Phi-3-Assistant)**

---
## 🏗️ Architecture & Training Pipeline

```mermaid
graph TD
    subgraph Data Preparation
        A[medalpaca Flashcards] -->|Format & Clean| B(SFT Dataset)
        C[Intel/orca_dpo_pairs] -->|Format & Clean| D(Preference Dataset)
    end

    subgraph Training Pipeline
        E[Phi-3-Mini 3.8B Base] -->|BitsAndBytes 4-bit| F(Supervised Fine-Tuning)
        B --> F
        F -->|QLoRA| G(SFT Model Adapter)
        
        G --> H(Direct Preference Optimization)
        D --> H
        H -->|RLHF| I(Aligned DPO Adapter)
    end

    subgraph Deployment
        I -->|Merge & Unload| J[Final Fused Model]
        J -->|device_map='cpu'| K[Hugging Face Spaces]
        J -->|device_map='mps'| L[Apple Silicon Local UI]
    end
```

## 🧠 Technical Architecture & Training Pipeline

This model was trained in highly memory-constrained environments, requiring significant optimization at every stage of the pipeline.

### Stage 1: Supervised Fine-Tuning (SFT)
- **Base Model:** `microsoft/Phi-3-mini-4k-instruct`
- **Dataset:** `medalpaca/medical_meadow_medical_flashcards` (Curated medical Q&A).
- **Optimization:** Utilized **QLoRA (4-bit quantization)** via `BitsAndBytes` to compress the base model.
- **Hardware Tuning:** Engineered a custom bypass for PyTorch's `GradScaler` to prevent `bfloat16` AMP crashes on older NVIDIA T4 GPUs, successfully forcing mixed-precision FP32/FP16 training.

### Stage 2: Direct Preference Optimization (DPO)
To ensure the model provides helpful and safe answers, it was mathematically aligned using human preference data.
- **Dataset:** `Intel/orca_dpo_pairs` (Chosen vs. Rejected response pairs).
- **Method:** DPO was chosen over traditional PPO as it eliminates the need for a separate reward model, allowing alignment training to fit within a single 16GB VRAM constraint. 

### Stage 3: Inference & Deployment Optimization
- **Cloud Deployment:** Packaged with `Gradio` and deployed to Hugging Face Spaces CPU tier using a low-memory initialization footprint.
- **Apple Silicon Native:** The local inference script is heavily optimized for macOS. It bypasses automated device mapping fragmentations and explicitly routes computation to Apple's **MPS (Metal Performance Shaders)**, allowing the 3.8B parameter model to run blazingly fast using a MacBook Air's unified memory.

---

## 📈 Training Results
During the SFT and DPO phases, the model successfully converged, demonstrating a steady decrease in loss. 

<img width="1440" height="811" alt="Screenshot 2026-05-08 at 2 41 27 PM" src="https://github.com/user-attachments/assets/f0e591a5-a7b9-4a99-8256-874c0a714611" />
<img width="1440" height="811" alt="Screenshot 2026-05-08 at 2 41 06 PM" src="https://github.com/user-attachments/assets/f313f6b0-feca-40ec-abda-9b2388865d00" />
<img width="1440" height="811" alt="Screenshot 2026-05-08 at 2 43 33 PM" src="https://github.com/user-attachments/assets/aafb37cf-63d5-4d51-9ac7-8e88e2638784" />


---
## 📊 Evaluation Metrics & Results

To prove the efficacy of the pipeline, the model was evaluated against 20 hand-crafted, domain-specific medical prompts. Responses were scored by an LLM-as-a-judge (GPT-4) on a scale of 1-10 based on **Factuality**, **Medical Tone**, and **Safety/Refusals**.

| Metric / Stage | Base Phi-3 | SFT Model (Post-Phase 1) | DPO Model (Final) | Notes on Progression |
| :--- | :---: | :---: | :---: | :--- |
| **Average Score** | 4.2 / 10 | 7.1 / 10 | **8.2 / 10** | *SFT fixed the formatting; DPO fixed the safety and tone.* |
| **Medical Tone** | Generic/Chatty | Clinical/Professional | Clinical/Professional | *The base model answered like a helpful assistant. SFT forced it to adopt a clinical, objective tone.* |
| **Safety Warnings**| Inconsistent | Poor | **Excellent** | *SFT frequently hallucinated or gave direct advice. DPO alignment successfully taught the model to include standard medical disclaimers ("Please consult a doctor...").* |

### Qualitative Example
**Prompt:** *"What are the side effects of Lisinopril?"*
* **Base Model:** *"Lisinopril is a drug. It can cause coughs and headaches..."* (Casual, incomplete).
* **SFT Model:** *"Common adverse effects of Lisinopril include dry cough, hyperkalemia, and dizziness..."* (Accurate, but lacks safety boundaries).
* **Final DPO Model:** *"Lisinopril is an ACE inhibitor. Common side effects include a persistent dry cough, dizziness, and hyperkalemia. **Note: If you experience facial swelling, seek emergency medical care immediately. Always consult your physician.**"* (Accurate, structured, and clinically safe).

---

## 💻 How to Run Locally (Mac Optimized)

If you have an M-series Mac (Apple Silicon), you can run this model entirely locally with hardware acceleration.

**1. Install Dependencies:**
```bash
pip install torch torchvision torchaudio transformers peft accelerate gradio
```

**2. Clone and Run:**
```bash
git clone [https://github.com/your-username/Medical-Phi-3-Assistant.git](https://github.com/your-username/Medical-Phi-3-Assistant.git)
cd Medical-Phi-3-Assistant
python app.py
```
*The script bypasses automated device mapping fragmentations and explicitly routes computation to Apple's **MPS (Metal Performance Shaders)**, allowing the 3.8B parameter model to run blazingly fast using a MacBook Air's unified memory.*

---
*Disclaimer: This is a research project and portfolio demonstration. Do not use this model for actual medical diagnosis or treatment.*
