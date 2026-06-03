# Customer Churn Retention Agent

This project demonstrates an end-to-end Machine Learning and Agentic AI pipeline for identifying, analyzing, and proactively retaining at-risk customers. By combining predictive modeling with SHAP explainability and LLM-driven personalization, this system transforms raw customer data into actionable, empathetic retention strategies.

## 🚀 The Pipeline

The architecture is divided into two core components:

### 1. The Predictive Model
A robust binary classification pipeline built with `scikit-learn`:
- **Preprocessing:** Handles missing values, scales numerical features, and encodes categorical variables.
- **Model Comparison:** Evaluates Logistic Regression, Random Forest, and Gradient Boosting to find the most accurate predictor.
- **Explainability:** Utilizes **SHAP (SHapley Additive exPlanations)** to break down exactly which features (e.g., tenure, monthly charges, contract type) contribute to an individual's churn risk.
- **Serialization:** Exports the trained pipeline and metadata for seamless integration into the agentic workflow.

### 2. The Retention Agent (LangGraph)
An intelligent orchestration agent built with `LangGraph` that automates the retention process:
- **Predict:** Scores the current customer base against the churn model.
- **Identify:** Flags high-risk customers based on a configurable probability threshold.
- **Explain:** Extracts the top SHAP factors to provide context-aware insights for every flagged customer.
- **Personalize:** Leverages LLMs (OpenAI GPT-4o) to draft warm, professional retention emails that directly address the specific pain points identified by the SHAP analysis.

## 📊 Model & Agent Performance

Below is an overview of the model performance and the agentic workflow visualization.

| AUC Comparison | Confusion Matrix |
| :--- | :--- |
| ![AUC Comparison](churn_agent_langgraph/auc.png) | ![Confusion Matrix](churn_agent_langgraph/confusionmatrix.png) |

| SHAP Values | Agentic Workflow Viz |
| :--- | :--- |
| ![SHAP Values](churn_agent_langgraph/SHAPval.png) | ![Workflow Viz](churn_agent_langgraph/churn_agent_viz.png) |

## 🛠 Tech Stack
- **Languages:** Python
- **Machine Learning:** Scikit-Learn, SHAP, Joblib
- **Agentic AI:** LangGraph
- **Generative AI:** OpenAI API
- **Data Analysis:** Pandas, NumPy, Matplotlib/Seaborn

## 💡 Why This Matters
Instead of sending generic "we miss you" emails, this system allows companies to reach out with precision. By understanding *why* a customer is likely to leave, the agent can offer targeted incentives—such as specific plan adjustments or loyalty rewards—significantly increasing the likelihood of successful retention.
