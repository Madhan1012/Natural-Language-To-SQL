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
    A class for classifying user queries into predefined intents. 
    Uses a Pipeline with TF-IDF (including bi-grams) and Logistic Regression.
    """
    
    # Path to save/load the trained model
    MODEL_PATH = 'intent_recognizer_model.pkl'

    def __init__(self, training_data=None):
        """
        Initializes and loads/trains the intent classification model.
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
        Defines the default training dataset with samples for better intent separation.
        """
        data = {
            'query': [
                # --- NL_TO_SQL_QUERY Examples ---
                "how many games are there in the database",
                "show me games made by Valve",
                "what are the top 5 most expensive games",
                "list all games released after 2018",
                "find all action games",
                "what is the average price of games",
                "who is the developer of the game 'Portal'",
                "what is the price of the game 'Team Fortress 2'",
                "number of games",
                "show me the list of free games",
                
                # --- GAME_RECOMMENDATION Examples (Crucially includes 'like' and 'recommend') ---
                "I need a suggestion for a fun game",
                "Can you recommend a strategy game for me?",
                "Suggest a new game for me to play",
                "What's a good free game?",
                "Give me a recommendation",
                "recommend games like mortal kombat", 
                "what are some games like bloodborne", 
                "what are some games like CS", 
                "I am looking for games similar to Dark Souls",
                "recommend a game for my budget",
                "any recommendations for a new player?",
                "what games are similar to Stardew Valley?",
                
                # --- GENERAL_CHITCHAT Examples ---
                "hello",
                "how are you",
                "thanks for the help",
                "goodbye, see you later",
                "that's all for now",
                "I don't know what to ask",
                "tell me a joke"
            ],
            'intent': [
                # NL_TO_SQL_QUERY
                "NL_TO_SQL_QUERY", "NL_TO_SQL_QUERY", "NL_TO_SQL_QUERY", 
                "NL_TO_SQL_QUERY", "NL_TO_SQL_QUERY", "NL_TO_SQL_QUERY", 
                "NL_TO_SQL_QUERY", "NL_TO_SQL_QUERY", "NL_TO_SQL_QUERY", "NL_TO_SQL_QUERY",

                # GAME_RECOMMENDATION
                "GAME_RECOMMENDATION", "GAME_RECOMMENDATION", "GAME_RECOMMENDATION", 
                "GAME_RECOMMENDATION", "GAME_RECOMMENDATION", "GAME_RECOMMENDATION",
                "GAME_RECOMMENDATION", "GAME_RECOMMENDATION", "GAME_RECOMMENDATION",
                "GAME_RECOMMENDATION", "GAME_RECOMMENDATION", "GAME_RECOMMENDATION",
                
                # GENERAL_CHITCHAT
                "GENERAL_CHITCHAT", "GENERAL_CHITCHAT", "GENERAL_CHITCHAT", 
                "GENERAL_CHITCHAT", "GENERAL_CHITCHAT", "GENERAL_CHITCHAT",
                "GENERAL_CHITCHAT"
            ]
        }
        return pd.DataFrame(data)


    def train(self, df):
        """
        Trains the classification pipeline and saves the model.
        Uses ngram_range=(1, 2) to capture single words and two-word phrases.
        """
        X_train = df['query']
        y_train = df['intent']

        # Create a pipeline: Tf-Idf for feature extraction + Logistic Regression for classification
        self.model = make_pipeline(
            # FEATURE ENGINEERING: Capture up to 2-word sequences (bi-grams)
            TfidfVectorizer(ngram_range=(1, 2)), 
            # MODEL: Use n_jobs=1 to prevent multiprocessing errors
            OneVsRestClassifier(LogisticRegression(solver='liblinear'), n_jobs=1) 
        )

        self.model.fit(X_train, y_train)
        
        # Save the trained model to disk
        joblib.dump(self.model, self.MODEL_PATH)
        
        # Store all unique intents for reference
        self.intents = list(np.unique(y_train))
        

    def predict(self, query):
        """
        Predicts the intent for a single user query.
        """
        prediction = self.model.predict([query])
        return prediction[0]

# --- Main Execution Block for Testing ---
if __name__ == '__main__':
    # Initialize the Recognizer (it will train if the model file is not found)
    recognizer = IntentRecognizer()

    print("\n--- Intent Recognizer Test Console ---")
    print(f"Supported Intents: {recognizer.model.classes_.tolist()}")
    print("Type 'exit' to quit.")

    # Test the previously misclassified queries
    test_queries = [
        "number of games",
        "games like CS",
        "recommend games like mortal kombat",
        "suggest a puzzle game"
    ]
    
    for query in test_queries:
        predicted_intent = recognizer.predict(query)
        print(f"\nQuery: {query}")
        print(f"--> Predicted Intent: {predicted_intent}")

    print("\n--- Interactive Test ---")
    while True:
        user_input = input("Enter Query > ").strip()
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