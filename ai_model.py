"""
AI model for Arabic command classification
"""

from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from typing import Tuple, List


class ArabicCommandClassifier:
    """Arabic command classifier using TF-IDF and LinearSVC"""
    
    def __init__(self):
        self.vectorizer = None
        self.model = None
        self.num_samples = 0
        self.num_samples_original = 0
        self.num_samples_removed = 0
        self.num_classes = 0
        self.class_names = []
        self.is_trained = False
    
    def load_data(self, dataset_name: str = "HeshamHaroon/Arabic_Function_Calling", 
                  split: str = "train") -> Tuple[List[str], List[str]]:
        """Load dataset from Hugging Face"""
        dataset = load_dataset(dataset_name, split=split)
        texts = [x["query_ar"] for x in dataset]
        labels = [x["function_name"] for x in dataset]
        return texts, labels
    
    def cleanup_data(self, texts: List[str], labels: List[str]) -> Tuple[List[str], List[str]]:
        """Clean and filter data before training"""
        cleaned_texts = []
        cleaned_labels = []
        
        for text, label in zip(texts, labels):
            # Skip empty or None values
            if not text or not label:
                continue
            
            # Strip whitespace
            text = text.strip()
            label = label.strip()
            
            # Skip if empty after stripping
            if not text or not label:
                continue
            
            cleaned_texts.append(text)
            cleaned_labels.append(label)
        
        return cleaned_texts, cleaned_labels
    
    def train(self, texts: List[str], labels: List[str]) -> None:
        """Train model on data"""
        # Track original sample count
        self.num_samples_original = len(texts)
        
        # Cleanup data before training
        texts, labels = self.cleanup_data(texts, labels)
        
        # Track cleaned samples
        self.num_samples = len(texts)
        self.num_samples_removed = self.num_samples_original - self.num_samples
        
        self.vectorizer = TfidfVectorizer()
        X = self.vectorizer.fit_transform(texts)
        
        self.model = LinearSVC()
        self.model.fit(X, labels)
        
        self.class_names = sorted(list(set(labels)))
        self.num_classes = len(self.class_names)
        self.is_trained = True
    
    def predict(self, text: str) -> str:
        """Predict function name for Arabic text"""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        X_test = self.vectorizer.transform([text])
        return self.model.predict(X_test)[0]
    
    def predict_batch(self, texts: List[str]) -> List[str]:
        """Predict for multiple texts"""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        X_test = self.vectorizer.transform(texts)
        return list(self.model.predict(X_test))
    
    def get_model_info(self) -> dict:
        """Get model statistics"""
        return {
            "num_samples": self.num_samples,
            "num_samples_original": self.num_samples_original,
            "num_samples_removed": self.num_samples_removed,
            "num_classes": self.num_classes,
            "is_trained": self.is_trained,
            "algorithm": "LinearSVC",
            "vectorizer": "TF-IDF"
        }
    
    def get_class_names(self) -> List[str]:
        """Get list of all function names the model can predict"""
        if not hasattr(self, 'class_names') or not self.class_names:
            return []
        return self.class_names


def create_and_train_model(dataset_name: str = "HeshamHaroon/Arabic_Function_Calling",
                           split: str = "train") -> ArabicCommandClassifier:
    """Create and train model in one step"""
    classifier = ArabicCommandClassifier()
    texts, labels = classifier.load_data(dataset_name, split)
    classifier.train(texts, labels)
    return classifier

