# 🔐 FedPlate: Privacy-Preserving Federated License Plate Recognition

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python"/>
  <img src="https://img.shields.io/badge/PyTorch-2.0.1-EE4C2C?style=for-the-badge&logo=pytorch"/>
  <img src="https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Federated%20Learning-Custom%20FedAvg-green?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Homomorphic%20Encryption-TenSEAL-purple?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit"/>
</p>

<p align="center">
  <b>We proved standard Federated Learning is hackable — then built the fix.</b>
</p>

---

## 📌 The Problem

Modern ALPR (Automatic License Plate Recognition) systems send raw camera footage to a central server — creating a honeypot of sensitive location and identity data.

**Federated Learning** was supposed to fix this by keeping raw data on-device and only sharing model gradients. But we discovered a critical flaw:

> **An attacker at the server can mathematically reconstruct your private images just from the gradients you send.**

This is called a **Gradient Inversion Attack** — and most FL systems are completely vulnerable to it.

FedPlate closes this gap with a **Defense-in-Depth** architecture.

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────┐
│                   EDGE CLIENTS (Cameras)             │
│                                                      │
│  Raw Image → YOLOv8 Detector → CRNN Recognizer      │
│              ↓                                       │
│         Local Training                               │
│              ↓                                       │
│    [DP] Gradient Clipping + Gaussian Noise           │
│              ↓                                       │
│    [HE]  TenSEAL CKKS Encryption                    │
│              ↓                                       │
│         Encrypted Gradients ──────────────────────► │
└─────────────────────────────────────────────────────┘
                                                       │
┌──────────────────────────────────────────────────────▼──┐
│                 CENTRAL SERVER                           │
│                                                          │
│   Encrypted Aggregation (FedAvg on Ciphertext)          │
│   → Decrypted Global Model → Back to Clients            │
│   ✅ Server NEVER sees raw weights or images             │
└──────────────────────────────────────────────────────────┘
```

---

## 🧠 Tech Stack

| Component | Technology |
|---|---|
| License Plate Detection | YOLOv8-Nano (CSPDarknet53 + Anchor-Free Head) |
| Character Recognition | Custom CRNN (CNN + Bi-LSTM + CTC Decoder) |
| Federated Learning | Custom FedAvg engine (native PyTorch) |
| Differential Privacy | Gaussian noise injection + L2 gradient clipping |
| Homomorphic Encryption | TenSEAL (CKKS scheme, poly modulus N=16384) |
| Attack Simulation | Gradient Inversion (Proxy Loss / MSE strategy) |
| Dashboard | Streamlit |
| Dataset | RodoSol ALPR (5,000 images) |

---

## 🔬 The Security Proof

We didn't just claim our system was secure — we **attacked it**.

We simulated a Gradient Inversion Attack (Deep Leakage from Gradients) against two targets:

| Target | Result |
|---|---|
| Standard Federated Learning | ❌ **BREACHED** — license plate clearly reconstructed from gradients |
| FedPlate (DP + HE) | ✅ **SECURE** — attacker sees only unrecognizable noise |

### Visual Evidence

```
Original Image       Standard FL Attack        FedPlate (Ours)
┌───────────┐       ┌───────────────────┐     ┌──────────────────┐
│ MSE9E82   │  →    │  MSE9E82 (leaked) │  vs │  ░▒▓ noise ▓▒░   │
└───────────┘       └───────────────────┘     └──────────────────┘
   Ground Truth       Privacy Breach ❌          Attack Thwarted ✅
```

---

## 📊 Performance Results

### Model Accuracy (Recognition)

| Model | Plate Accuracy | CER | Privacy |
|---|---|---|---|
| Centralized Baseline | 96.5% | 1.2% | ❌ None |
| Standard FedAvg | 93.2% | 3.5% | ⚠️ Weak |
| **FedPlate (Ours)** | **89.4%** | **5.8%** | ✅ **Strong (DP + HE)** |

> **89.4% accuracy with mathematical privacy guarantees** — viable for real-world tolling systems.

### Detection (YOLOv8)
- **mAP@0.5: 98.4%**
- **Inference Speed: 140 FPS**

### Computational Overhead

| Metric | Standard FL | FedPlate (Private) |
|---|---|---|
| Update Payload | 1.2 MB | 45 MB (37× — ciphertext) |
| Aggregation Time | 0.5 sec | ~8 min (HE operations) |
| **Inference Time** | **120 ms** | **120 ms ✅ (unchanged)** |

> Privacy cost is paid during offline training — end-user inference remains real-time.

---

## 🧩 Module Breakdown

```
fedplate/
├── prepare_data_v2.py       # ETL: label normalization, OCR crop, Non-IID sharding
├── train_yolo.py            # YOLOv8-Nano fine-tuning on RodoSol
├── train_crnn.py            # CRNN (CNN + Bi-LSTM + CTC) training
├── train_private_fl.py      # FedAvg loop with DP + HE
│     ├── dp_layer.py        # Gradient clipping + Gaussian noise (σ=0.5, C=1.5)
│     └── he_layer.py        # TenSEAL CKKS encrypt/decrypt wrappers
├── attack_simulation.py     # Gradient Inversion attack (Proxy Loss strategy)
└── dashboard.py             # Streamlit UI for secure inference
```

---

## ⚙️ Setup & Installation

```bash
# Clone the repo
git clone https://github.com/Kushal09-bit/Privacy-Preserving-ALPR.git
cd Privacy-Preserving-ALPR

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

**Key dependencies:**
```
torch==2.0.1
ultralytics        # YOLOv8
tenseal            # Homomorphic Encryption
streamlit          # Dashboard
opencv-python
numpy
```

---

## 🚀 Running the System

### 1. Prepare Data
```bash
python prepare_data_v2.py --dataset_path ./data/rodosol
```

### 2. Train Detection Model
```bash
python train_yolo.py --epochs 50 --imgsz 640
```

### 3. Run Private Federated Training
```bash
python train_private_fl.py --clients 3 --rounds 20 --dp_sigma 0.5 --clip_norm 1.5
```

### 4. Launch Dashboard
```bash
streamlit run dashboard.py
```

### 5. Run Attack Simulation (Optional)
```bash
python attack_simulation.py --target standard_fl   # Should reconstruct image
python attack_simulation.py --target private_fl    # Should fail (noise only)
```

---

## 🔑 Key Implementation Challenges Solved

**1. PySyft Incompatibility**
PySyft caused severe ABI conflicts with modern PyTorch. We replaced it with a custom native FedAvg loop — making the system lighter and more stable.

**2. Ciphertext Overflow**
CRNN's large parameter space caused encryption failures. Solved by doubling the polynomial modulus degree to N=16,384 and implementing weight chunking.

**3. CTC Double-Backward Limitation**
The attack simulation required second-order gradients, which PyTorch's CTC loss doesn't support. We devised a **Proxy Loss Strategy** using MSE on raw logits — a more realistic and mathematically valid attack.

---

## 🌍 Real-World Applications

- 🏙️ **Smart City Toll Collection** — automated billing without central data storage
- 🅿️ **Secure Parking Systems** — privacy-compliant access control
- 🌐 **Cross-Border Law Enforcement** — collaborative model training without sharing raw footage across jurisdictions (GDPR compliant)

---

## 🔭 Future Work

- [ ] Quantization-aware training to reduce 37× ciphertext expansion
- [ ] Deploy on NVIDIA Jetson Nano / Raspberry Pi for physical edge testing
- [ ] Adaptive Differential Privacy — dynamic noise budget as model converges
- [ ] Extend to multi-modal ITS (speed detection + plate recognition)

---

## 👥 Team

| Name | Roll Number |
|---|---|
| M. Harshith | BL.EN.U4AIE22032 |
| Santhosh S | BL.EN.U4AIE22051 |
| C. Sai Kushal Yadav | BL.EN.U4AIE22073 |

**Amrita School of Computing, Bengaluru — B.Tech CSE (AI), December 2025**

Guide: **Dr. Ritesh Raj**, Assistant Professor, Dept. of Artificial Intelligence

---

## 📄 License

This project is licensed under the MIT License.

---

<p align="center">
  <i>Built to prove that privacy and performance are not mutually exclusive.</i>
</p>
