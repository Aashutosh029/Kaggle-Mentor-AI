# Kaggle Mentor AI Architecture

This document provides a high-level overview of the Kaggle Mentor AI architecture, illustrating how user requests flow through the UI to the multi-agent system and finally to the underlying LLM APIs via the Model Context Protocol.

## Architecture Diagram

```mermaid
flowchart TD
    %% Define styles
    classDef user fill:#f9f9f9,stroke:#333,stroke-width:2px;
    classDef ui fill:#FF4B4B,stroke:#333,stroke-width:2px,color:#fff;
    classDef orchestrator fill:#4285F4,stroke:#333,stroke-width:2px,color:#fff;
    classDef agent fill:#34A853,stroke:#333,stroke-width:2px,color:#fff;
    classDef mcp fill:#FBBC05,stroke:#333,stroke-width:2px,color:#333;
    classDef tool fill:#EA4335,stroke:#333,stroke-width:2px,color:#fff;
    classDef api fill:#673AB7,stroke:#333,stroke-width:2px,color:#fff;

    %% Nodes
    User(("🧑‍💻 User")):::user
    UI["💻 Streamlit UI"]:::ui
    CA["🧠 Coordinator Agent<br/>(Google ADK)"]:::orchestrator
    
    subgraph Specialist Agents
        DA["Dataset Agent"]:::agent
        EA["EDA Agent"]:::agent
        MA["ML Advisor Agent"]:::agent
    end
    
    MCP["🔌 MCP Server"]:::mcp
    
    subgraph MCP Tools
        DPT["Dataset Profile Tool"]:::tool
        VT["Visualization Tool"]:::tool
        MLT["ML Recommendation Tool"]:::tool
    end
    
    Gemini["✨ Gemini API"]:::api

    %% Connections
    User -->|Interacts with| UI
    UI -->|Sends requests| CA
    
    CA -->|Delegates to| DA
    CA -->|Delegates to| EA
    CA -->|Delegates to| MA
    
    DA -->|Requests Tool Execution| MCP
    EA -->|Requests Tool Execution| MCP
    MA -->|Requests Tool Execution| MCP
    
    MCP -->|Exposes| DPT
    MCP -->|Exposes| VT
    MCP -->|Exposes| MLT
    
    DPT -->|Powered by / Calls| Gemini
    VT -->|Powered by / Calls| Gemini
    MLT -->|Powered by / Calls| Gemini
```

## Component Explanations

### 1. User
The data scientist, Kaggle participant, or ML enthusiast seeking guidance, mentorship, or code review for a Kaggle competition.

### 2. Streamlit UI
The interactive frontend of the application. It provides a conversational chat interface where the user can upload data, paste code, ask questions, and receive formatted guidance (including code blocks, tables, and charts).

### 3. Coordinator Agent (Google ADK)
The orchestrator or "brain" of the application built using the Google Agent Development Kit. It receives the user's initial prompt, understands the intent, and delegates the specific sub-tasks to the appropriate specialist agents. It also synthesizes the final response back to the user.

### 4. Specialist Agents
Domain-specific agents designed to handle distinct parts of the Kaggle pipeline:
- **Dataset Agent**: Responsible for understanding dataset schemas, metadata, constraints, and data loading mechanisms.
- **EDA Agent**: Focuses on Exploratory Data Analysis, identifying patterns, outliers, distributions, and suggesting data visualization strategies.
- **ML Advisor Agent**: Provides strategic advice on model selection, hyperparameter tuning, feature engineering, and cross-validation tailored to the specific competition metric.

### 5. MCP Server (Model Context Protocol)
A standardized server that acts as a bridge between the AI agents and external tools or data environments. It ensures that the agents can safely and seamlessly execute tools while preserving deep context about the user's workspace.

### 6. MCP Tools
Specific, executable tools exposed by the MCP Server that the agents can call to perform actions:
- **Dataset Profile Tool**: Analyzes raw data files (like CSVs) to generate statistical profiles, missing value reports, and column types.
- **Visualization Tool**: Generates Python code (e.g., matplotlib, seaborn, or plotly) or renders actual plots based on the data context.
- **ML Recommendation Tool**: Queries best practices or generates baseline modeling pipelines (e.g., scikit-learn, XGBoost) based on the problem type (classification, regression, etc.).

### 7. Gemini API
The underlying Large Language Model engine that powers the intelligence of the tools and agents. It processes the complex reasoning required to analyze profiles, generate code, and provide expert ML recommendations.
