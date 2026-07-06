# 🎬 Kaggle Mentor AI: 5-Minute YouTube Demo Script

## 1. Introduction
**Estimated Duration:** 25 seconds (0:00 - 0:25)

**On-screen activity:** 
Title card with "Kaggle Mentor AI" logo. Transition to speaker on camera (lower-third), with the Streamlit app dashboard blurred in the background.

**Spoken narration:**
"Hello everyone, and welcome. My name is [Your Name], and today I'm excited to present Kaggle Mentor AI. If you've ever competed on Kaggle, you know that jumping into a new competition can be incredibly daunting. Today, I'm going to show you how we've built a context-aware, multi-agent AI assistant using the Google Agent Development Kit and Gemini to act as your personal, 24/7 data science mentor."

**Transition:**
Cut to a clean graphic illustrating a confused data scientist surrounded by data.

---

## 2. Problem Statement
**Estimated Duration:** 30 seconds (0:25 - 0:55)

**On-screen activity:** 
Bullet points appear on screen: "Data Exploration", "Model Selection", "Lack of Guidance".

**Spoken narration:**
"So, what problem are we solving? The learning curve in applied machine learning is steep. Beginners struggle with Data Exploration—knowing exactly which features to visualize or clean. Experts experience paralysis by analysis when choosing between countless algorithms and hyperparameter configurations. Without an experienced mentor, participants often hit performance plateaus and abandon competitions early. It’s a bottleneck that limits the potential of the broader data science community."

**Transition:**
Fade to a graphic comparing a traditional rigid AutoML system vs. a dynamic AI Agent network.

---

## 3. Why AI Agents?
**Estimated Duration:** 30 seconds (0:55 - 1:25)

**On-screen activity:** 
Highlight the difference between "Rule-Based Systems" (rigid flowchart) and "Multi-Agent AI" (nodes adapting to data).

**Spoken narration:**
"You might ask, why use AI agents instead of a traditional rule-based AutoML app? Traditional systems are rigid; they simply can't adapt to the infinite variations of dataset schemas, domain contexts, and edge-cases like NLP versus Tabular data. By using a hierarchical multi-agent orchestration model, our AI can contextually parse metadata, autonomously divide complex analytical tasks, and reason through the specific nuances of a given dataset—just like a human mentor would."

**Transition:**
Screen recording fades in, showing the Kaggle Mentor AI Streamlit UI.

---

## 4. Project Overview
**Estimated Duration:** 20 seconds (1:25 - 1:45)

**On-screen activity:** 
Quick highlight reel of the app interface: Dashboard, Visualizations tab, ML Advisor tab.

**Spoken narration:**
"Kaggle Mentor AI is an intelligent web application that seamlessly ingests your datasets and delegates the entire data science workflow to a hierarchy of specialized AI sub-agents. It automates Exploratory Data Analysis, generates interactive visualizations, and provides tailored machine learning strategies to jumpstart your project."

**Transition:**
An architecture diagram appears on screen.

---

## 5. Architecture
**Estimated Duration:** 40 seconds (1:45 - 2:25)

**On-screen activity:** 
Pan across the architecture diagram. Highlight Streamlit (Frontend), Google ADK (Orchestration), Gemini 2.5 Flash (LLM), and SQLite (State Management).

**Spoken narration:**
"Let's look under the hood. Our presentation layer is built on Streamlit for a highly interactive dashboard. The backend is orchestrated by the `ADKCoordinatorAgent`. It securely manages session state using SQLite, maintaining persistent conversational memory. This Coordinator uses the Google Agent Development Kit to instantiate specialized sub-agents. Each agent leverages specific Python tools—like our Dataset Profiler or Visualizer Tool—executed within an MCP-inspired ecosystem. All reasoning is powered by Gemini 2.5 Flash, ensuring high-speed and cost-effective contextual analysis."

**Transition:**
Cut back to the Streamlit app dashboard for the live demo.

---

## 6. Live Demonstration
**Estimated Duration:** 1 minute 30 seconds (2:25 - 3:55)

**On-screen activity:** 
Cursor clicks "Search Kaggle" or uploads a local CSV. The timeline UI appears. Switch tabs to "Dataset Overview", "Visualizations", and "ML Advisor". Finally, click to export the report.

**Spoken narration:**
"Let's see it in action. Here on the Dashboard, I can upload a CSV or securely use the Kaggle API to search and pull a competition dataset natively. 

Once I trigger the analysis, notice this real-time Execution Timeline. Our Coordinator agent is deterministically handing off tasks. First, the Dataset Agent profiles the raw data, extracting shapes and missing values. Next, the EDA Agent takes over, running statistical correlations and distribution analyses. Finally, the ML Advisor Agent synthesizes these findings to formulate a machine learning strategy.

Let's look at the results. In the 'Visualizations' tab, the agents have generated interactive Plotly and Seaborn charts based directly on our schema. Moving to the 'ML Advisor' tab, the AI has identified our problem type, selected our target column, and recommended specific preprocessing pipelines and algorithms. 

Finally, I can navigate to the 'Export' page and download a comprehensive Markdown report containing the AI's strategic insights, serving as my complete project roadmap."

**Transition:**
Cut to a code snippet showing the Python Generator yielding states in `adk_coordinator.py`.

---

## 7. Technical Highlights
**Estimated Duration:** 35 seconds (3:55 - 4:30)

**On-screen activity:** 
Highlight the `run_workflow_generator` function and the `AnalysisContext` object.

**Spoken narration:**
"A major technical highlight is how we handle agent handoffs and UI rendering. Long-running LLM processes inherently freeze synchronous UIs like Streamlit. To solve this, our Coordinator utilizes a Python Generator to yield execution states in real-time, rendering the dynamic timeline without blocking the main thread. Additionally, to prevent hallucination between agent handoffs, we implemented a strict `AnalysisContext` object. Instead of passing conversational strings, agents pass deterministically serialized JSON data through the Coordinator's strictly ordered workflow."

**Transition:**
Text on screen: "Challenges & Solutions".

---

## 8. Challenges
**Estimated Duration:** 20 seconds (4:30 - 4:50)

**On-screen activity:** 
Icon of a cloud failing, transitioning to a local server icon (Ollama).

**Spoken narration:**
"During development, we faced challenges with cloud LLM APIs occasionally hitting rate limits when processing heavy data profiling tasks. To build a resilient infrastructure, we implemented distinct warning states in the UI to handle individual agent failures gracefully, and integrated a local fallback engine via Ollama to ensure offline resilience."

**Transition:**
Text on screen: "Future Roadmap".

---

## 9. Future Improvements
**Estimated Duration:** 15 seconds (4:50 - 5:05)

**On-screen activity:** 
Bullet points: "RAG against Kaggle Grandmaster notebooks", "Multi-Modal Datasets".

**Spoken narration:**
"Looking ahead, we plan to implement Retrieval-Augmented Generation against top-performing Kaggle Grandmaster notebooks for hyper-specific competition advice, and expand our Dataset Agent to support multi-modal inputs like images and audio."

**Transition:**
Return to speaker on camera.

---

## 10. Closing
**Estimated Duration:** 15 seconds (5:05 - 5:20)

**On-screen activity:** 
Speaker smiling. End with "Kaggle Mentor AI" logo and GitHub link.

**Spoken narration:**
"In conclusion, Kaggle Mentor AI bridges the gap between theoretical data science knowledge and practical competition execution. By leveraging Google's AI Agent technologies, we've built a scalable, intelligent mentor for the next generation of AI practitioners. Thank you to the judges for your time and consideration."
