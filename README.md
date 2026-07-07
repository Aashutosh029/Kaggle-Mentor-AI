<div align="center">
  
# 🏆 Kaggle Mentor AI

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=Streamlit&logoColor=white)](https://streamlit.io/)
[![Google ADK](https://img.shields.io/badge/Google-ADK-4285F4?style=flat&logo=google&logoColor=white)](https://cloud.google.com/)

*An AI-powered mentoring assistant for Kaggle competitions, leveraging a robust Multi-Agent architecture via the Google ADK and SQLite Session persistence.*

### 📺 Watch the Demo
[![Kaggle Mentor AI Demo](https://img.youtube.com/vi/KPF4x_JqTw0/0.jpg)](https://youtu.be/KPF4x_JqTw0)

</div>

---

## 📖 Project Overview

**Kaggle Mentor AI** is an intelligent assistant designed to guide data scientists and machine learning enthusiasts through Kaggle competitions. By analyzing datasets natively and utilizing a dynamic multi-agent AI pipeline, it acts as a virtual mentor—providing actionable insights, Exploratory Data Analysis (EDA), and strategic Machine Learning advice to help you climb the leaderboard.

## 🚨 Problem Statement

Navigating Kaggle competitions can be overwhelming, especially for beginners. Challenges include:
- **Data Exploration**: Knowing where to start with exploratory data analysis (EDA) and feature engineering.
- **Model Selection**: Choosing the right algorithms and hyperparameter tuning strategies for complex classification, regression, or NLP tasks.
- **Lack of Guidance**: Without a mentor, participants often hit roadblocks and struggle to improve their scores.

## 💡 Solution

Kaggle Mentor AI solves these problems by providing personalized, AI-driven guidance. The backend is orchestrated natively via **Google Agent Development Kit (ADK)**, utilizing a hierarchical multi-agent tree to accurately partition the data science workflow (Profiling -> EDA -> ML Recommendation) while maintaining conversational memory.

## ✨ Features

- **📊 Automated EDA Suggestions**: Get tailored recommendations for data visualization and cleaning based on the dataset schema.
- **🧠 Strategy & Modeling Advice**: Receive insights on the best algorithms, preprocessing pipelines, and feature engineering for your specific dataset type (e.g., NLP, Tabular).
- **🔗 Native Kaggle Integration**: Direct in-app Kaggle Authentication and Dataset Search capability—no need to manually download or extract ZIP files!
- **💬 Interactive Dashboard Interface**: A sleek, conversational Streamlit UI for real-time mentoring.
- **📑 Report Exporting**: Generate comprehensive PDF and Markdown reports summarizing the AI's strategic insights for offline review.
- **🛡️ Local AI Fallback (Ollama)**: Automatically falls back to local models to ensure resilience and handle cloud API rate limits.
- **🔌 MCP Tool Ecosystem**: Leverages Model Context Protocol-inspired tools to execute precise Python profiling and visualization tasks securely.

## 🤖 Multi-Agent Architecture (Google ADK)

The core orchestration engine utilizes the **Google Agent Development Kit (ADK)** to divide and conquer mentoring tasks via specialized agents:
1. **DataScienceCoordinator**: The root `Agent` and orchestrator. It is responsible for dynamically delegating reasoning to specialized sub-agents based on the user's dataset.
2. **DatasetAgent**: Focuses on raw data profiling, identifying missing values, cardinalities, and memory usage via the `run_profiler` tool.
3. **EDAAgent**: Focuses on advanced Exploratory Data Analysis, evaluating statistical correlations and distribution outliers.
4. **MLAdvisorAgent**: Recommends end-to-end Machine Learning algorithms and tailored preprocessing pipelines depending on the target column and problem type (Classification/Regression).

### 💾 State Management
Sessions are persistently tracked utilizing ADK's `SqliteSessionService`, seamlessly storing all LLM events, agent delegations, and tool callbacks in a local `kaggle_mentor.db` SQLite database across app refreshes.

## 🛠️ Tech Stack

- **Frontend**: [Streamlit](https://streamlit.io/)
- **AI / LLMs**: Google Gemini 2.5 Flash (Primary), Ollama (Local Fallback), Google ADK (`google-adk`, `google-genai`)
- **Architecture**: Hierarchical Multi-Agent Orchestration via MCP Tools
- **State Management**: SQLite (`SqliteSessionService`)
- **Language**: Python 3.10+
- **Data Processing & Viz**: Pandas, NumPy, Plotly, Seaborn
- **Reporting**: ReportLab, Markdown

## 🚀 Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/kaggle-mentor-ai.git
   cd kaggle-mentor-ai
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up Environment Variables:**
   Copy the example environment file and add your API keys:
   ```bash
   cp .env.example .env
   # Edit .env and add your GEMINI_API_KEY
   ```

## 🎯 Usage

To start the Kaggle Mentor AI application, run:

```bash
streamlit run app/main.py
```

## 📸 App Interface & Architecture

Open your browser to `http://localhost:8501`. You can authenticate natively within the app using your Kaggle API key, search for a dataset, and trigger the multi-agent analysis!

### 🎛️ Interactive Dashboard

<p align="center">
  <img src="assets/Dashboard.png" width="900" alt="Dashboard Interface">
</p>
<p align="center">
  <i>The dashboard provides an AI-powered workspace for exploratory data analysis, model training, and intelligent insights.</i>
</p>

### 🧠 System Architecture

<p align="center">
  <img src="assets/architecture.png" width="900" alt="Architecture Diagram">
</p>
<p align="center">
  <i>The multi-agent orchestration architecture utilizing Google ADK. A Coordinator Agent delegates tasks to specialized Dataset, EDA, and ML Advisor agents based on the user request.</i>
</p>

### 🔄 User Workflow

<p align="center">
  <img src="assets/workflow.png" width="900" alt="User Workflow Diagram">
</p>
<p align="center">
  <i>The seamless end-to-end user journey: from dataset selection/uploading, through profiling, exploratory data analysis, all the way to machine learning strategy generation and final report export.</i>
</p>

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---
<div align="center">
  <i>Built with ❤️ for the Data Science Community</i>
</div>
