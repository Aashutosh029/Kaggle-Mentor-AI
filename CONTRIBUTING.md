# Contributing to Kaggle Mentor AI

Thank you for your interest in contributing to Kaggle Mentor AI! This document outlines how to set up the project locally for development.

## Local Setup

### 1. Prerequisites
- Python 3.10 or higher
- Git

### 2. Installation
Clone the repository and install the dependencies in a virtual environment:

```bash
git clone https://github.com/yourusername/kaggle-mentor-ai.git
cd kaggle-mentor-ai
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Environment Variables
Copy `.env.example` to `.env` and fill in your API keys (e.g., Google API Key, Kaggle API credentials).

```bash
cp .env.example .env
```
*Note: Never commit your `.env` or `.streamlit/secrets.toml` files!*

### 4. Running the Application
You can use the provided Makefile to run the app:

```bash
make run
```
Or manually with Streamlit:
```bash
streamlit run app/main.py
```

### 5. Running Tests
To run the test suite (using pytest):
```bash
make test
```

## Pull Request Guidelines
1. Fork the repository and create your branch from `main`.
2. Ensure your code passes any linting or tests before submitting.
3. Update the `README.md` and documentation if you add new features.
4. Issue a pull request describing your changes clearly.
