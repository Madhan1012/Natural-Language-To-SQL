import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.multiclass import OneVsRestClassifier
import joblib
import os

class IntentRecognizer:
    """
    A class for classifying user queries into predefined intents using a 
    TfIdfVectorizer and a Logistic Regression model. This acts as the 
    central router for the chatbot architecture.
    """
    
    MODEL_PATH = 'intent_recognizer_model.pkl'

    def __init__(self, training_data=None):
        """
        Initializes and trains the intent classification model.
        If a pre-trained model exists, it is loaded.
        """
        if os.path.exists(self.MODEL_PATH):
            print(f"Loading pre-trained model from {self.MODEL_PATH}")
            self.model = joblib.load(self.MODEL_PATH)
        else:
            if training_data is None:
                training_data = self._load_default_training_data()
            
            print("Training new Intent Recognizer model...")
            self.train(training_data)
            print("Training complete.")

    def _load_default_training_data(self):
        """
        Defines the default training dataset with sample user queries 
        and their corresponding intents. This demonstrates the separation of concerns.
        """
        # --- TRAINING DATA DEFINITION ---
        # The key to this architecture is defining the Intents clearly.
        data = {
            'query': [
                "how many games are there in the database",
                "show me games made by Valve",
                "what are the top 5 most expensive games",
                "list all games released after 2018",
                "find all action games",
                "what is the average price of games",
                "who is the developer of the game 'Portal'",
                "what is the price of the game 'Team Fortress 2'",
                
                "I need a suggestion for a fun game",
                "Can you recommend a strategy game for me?",
                "Suggest a new game for me to play",
                "What's a good free game?",
                "Give me a recommendation",

                "hello",
                "how are you",
                "thanks",
                "goodbye, see you later",
                "that's all for now",
                "I don't know what to ask"
            ],
            'intent': [
                "NL_TO_SQL_QUERY", 
                "NL_TO_SQL_QUERY", 
                "NL_TO_SQL_QUERY", 
                "NL_TO_SQL_QUERY", 
                "NL_TO_SQL_QUERY", 
                "NL_TO_SQL_QUERY",
                "NL_TO_SQL_QUERY",
                "NL_TO_SQL_QUERY",

                "GAME_RECOMMENDATION",
                "GAME_RECOMMENDATION",
                "GAME_RECOMMENDATION",
                "GAME_RECOMMENDATION",
                "GAME_RECOMMENDATION",
                
                "GENERAL_CHITCHAT",
                "GENERAL_CHITCHAT",
                "GENERAL_CHITCHAT",
                "GENERAL_CHITCHAT",
                "GENERAL_CHITCHAT",
                "GENERAL_CHITCHAT"
            ]
        }
        return pd.DataFrame(data)


    def train(self, df):
        """
        Trains the classification pipeline and saves the model.
        """
        X_train = df['query']
        y_train = df['intent']

        # Create a pipeline: Tf-Idf for feature extraction + Logistic Regression for classification
        self.model = make_pipeline(
            TfidfVectorizer(),
            OneVsRestClassifier(LogisticRegression(solver='liblinear'), n_jobs=-1)
        )

        self.model.fit(X_train, y_train)
        
        # Save the trained model to disk
        joblib.dump(self.model, self.MODEL_PATH)
        
        # Store all unique intents for reference
        self.intents = list(np.unique(y_train))
        

    def predict(self, query):
        """
        Predicts the intent for a single user query.
        
        Args:
            query (str): The natural language input from the user.
            
        Returns:
            str: The predicted intent label (e.g., 'NL_TO_SQL_QUERY').
        """
        # The model expects an iterable (list of strings)
        prediction = self.model.predict([query])
        return prediction[0]

# --- Main Execution Block for Testing ---
if __name__ == '__main__':
    # Initialize the Recognizer (it will train if the model file is not found)
    recognizer = IntentRecognizer()

    print("\n--- Intent Recognizer Test Console ---")
    print(f"Supported Intents: {recognizer.model.classes_.tolist()}")
    print("Type 'exit' to quit.")

    while True:
        user_input = input("\nEnter Query > ").strip()
        if user_input.lower() == 'exit':
            break
        if not user_input:
            continue

        predicted_intent = recognizer.predict(user_input)
        
        # This is where the routing happens in the final system
        print(f"--> Predicted Intent: {predicted_intent}")
        if predicted_intent == 'NL_TO_SQL_QUERY':
            print("--> Action: Will be forwarded to the NlToSqlAgent (direct_class.py).")
        elif predicted_intent == 'GAME_RECOMMENDATION':
            print("--> Action: Will be forwarded to the SuggestionAgent (suggestion.py).")
        else:
            print("--> Action: Will be handled by the General ChitChat LLM.")