# BehaviorGuard — Explainable Fraud Detection with Adversarial Robustness

BehaviorGuard is a machine learning-powered financial fraud detection system that goes beyond simply flagging suspicious transactions. It combines an **Isolation Forest** anomaly detection model trained on 284,807 real credit card transactions with **SHAP (SHapley Additive exPlanations)** to provide human-readable explanations for every fraud decision. When a transaction is flagged, BehaviorGuard tells you *exactly which features* drove the decision and *why* they are suspicious in plain English.

What truly sets BehaviorGuard apart is its **adversarial robustness simulation**. Real-world fraudsters don't just make obvious fraudulent transactions — they gradually adapt their behavior to mimic legitimate users. BehaviorGuard includes a built-in simulation that takes a known fraud transaction and morphs it step-by-step toward normal behavior, proving that the model catches manipulation even when attackers try to slowly evade detection. This is something traditional rule-based systems cannot do.

---

## What Makes BehaviorGuard Different

- **SHAP Explainability (Unique Feature 1):** Every flagged transaction comes with a visual breakdown of the top 5 contributing features, diverging bar charts showing which features increased or decreased suspicion, and plain English explanations like *"V14 = -5.2 — This is 4.3 standard deviations below normal, strongly associated with fraudulent transactions"*
- **Adversarial Robustness Simulation (Unique Feature 2):** A 20-step simulation that takes a real fraud transaction and gradually morphs it toward legitimate behavior (5% per step), tracking when the model detects the manipulation — proving the system catches sophisticated, adaptive fraud
- **Isolation Forest Model:** Unsupervised anomaly detection that doesn't require labeled fraud data to find new fraud patterns — contamination rate of 0.2%, 200 estimators
- **Real-Time Dashboard:** Security operations center-style dark theme with live transaction monitoring, risk gauges, analytics charts, and auto-simulation demo mode
- **Works Offline:** The frontend runs in demo mode with simulated data even when the backend is offline — perfect for presentations and exhibitions

---

## Screenshots

The dashboard includes 5 tabs:
1. **Live Monitor** — Real-time transaction feed with risk gauge and session statistics
2. **Analytics** — Hourly volume charts, risk distribution, donut breakdown, score trends
3. **Manual Predict** — Input a transaction and get instant fraud analysis
4. **Why Flagged?** — SHAP-powered explainability with visual bar charts and English explanations
5. **Adversarial Sim** — Animated adversarial robustness simulation (the centerpiece)

---

## Setup Instructions

### Prerequisites

- Python 3.9+ with pip
- Node.js 18+
- The Kaggle Credit Card Fraud dataset

### Step 1: Download the Dataset

Download `creditcard.csv` from [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in the `data/` folder:

```
behaviourguard/
├── data/
│   └── creditcard.csv   ← place the file here
```

### Step 2: Set Up the Backend

```bash
cd behaviourguard/backend
pip install -r requirements.txt
```

### Step 3: Run the Backend

```bash
cd behaviourguard/backend
uvicorn main:app --reload
```

The first run will train the Isolation Forest model and cache it as `isolation_forest_model.pkl`. Subsequent starts will load the cached model instantly.

The backend runs at `http://localhost:8000`. You can visit `http://localhost:8000/docs` for the interactive API documentation.

### Step 4: Set Up and Run the Frontend

```bash
cd behaviourguard/frontend
npm install
npm run dev
```

The frontend runs at `http://localhost:5173`.

> **Note:** The frontend works in **demo mode** even without the backend running — it generates simulated transactions and results. Start the backend for live ML-powered analysis.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check, returns model readiness status |
| `POST` | `/analyze` | Analyze a single transaction — returns anomaly score, risk level, SHAP explanation, rules, and recommendations |
| `POST` | `/batch-analyze` | Analyze multiple transactions in one request |
| `GET` | `/simulate-adversarial` | Run the 20-step adversarial robustness simulation |
| `GET` | `/stats` | Get dataset statistics (total transactions, fraud rate, precision, recall, F1) |
| `GET` | `/random-sample?fraud=true` | Get a random fraud or legitimate sample from the dataset |

---

## Tech Stack

**Backend:**
- Python, FastAPI, Uvicorn
- scikit-learn (Isolation Forest)
- SHAP (TreeExplainer)
- pandas, numpy, joblib

**Frontend:**
- React 19 (Vite)
- Recharts (all charts)
- Axios (API calls)
- Lucide React (icons)

---

## Project Structure

```
behaviourguard/
├── backend/
│   ├── main.py                    # FastAPI app with all endpoints
│   ├── model.py                   # Isolation Forest training, SHAP, adversarial sim
│   ├── requirements.txt           # Python dependencies
│   ├── isolation_forest_model.pkl # Generated on first run
│   └── artifacts.pkl              # Cached model artifacts
├── frontend/
│   ├── src/
│   │   ├── App.jsx                # Main app with tab navigation
│   │   ├── index.css              # Complete dark theme design system
│   │   ├── main.jsx               # React entry point
│   │   └── components/
│   │       ├── LiveMonitor.jsx    # Real-time transaction monitoring
│   │       ├── Analytics.jsx      # Charts and analytics dashboard
│   │       ├── ManualPredict.jsx  # Single transaction analysis form
│   │       ├── Explainability.jsx # SHAP explainability panel ★
│   │       └── AdversarialSim.jsx # Adversarial simulation ★
│   ├── index.html
│   └── package.json
├── data/
│   └── creditcard.csv             # User places dataset here
└── README.md
```

---

## License

This project was built as a college exhibition project demonstrating practical applications of machine learning explainability and adversarial robustness in financial security systems.
