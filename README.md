# Arabic Command AI 🤖

A Streamlit application that uses machine learning to predict function names from Arabic instructions. The model is trained on the Arabic Function Calling dataset and uses TF-IDF vectorization with a Linear SVM classifier.

## Features

- Predicts function names from Arabic text instructions
- Uses TF-IDF vectorization for text preprocessing
- Linear SVM classifier for predictions
- Cached model training for faster subsequent runs

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd machin_learn
```

2. Install the required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the Streamlit application:
```bash
streamlit run app.py
```

The application will:
1. Load and train the model on first run (this may take a few moments)
2. Display a text input field for Arabic commands
3. Predict and display the expected function name

## How It Works

1. **Data Loading**: The app loads the "HeshamHaroon/Arabic_Function_Calling" dataset from Hugging Face
2. **Text Vectorization**: Arabic instructions are converted to TF-IDF vectors
3. **Model Training**: A Linear SVM classifier is trained on the vectorized text and function names
4. **Prediction**: User input is vectorized and passed to the trained model for prediction

## Requirements

- Python 3.8+
- Streamlit
- Hugging Face datasets
- scikit-learn
- numpy

## Dataset

This project uses the [Arabic_Function_Calling](https://huggingface.co/datasets/HeshamHaroon/Arabic_Function_Calling) dataset from Hugging Face.

