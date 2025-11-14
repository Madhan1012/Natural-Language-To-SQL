import pandas as pd
import sqlite3
import os
import csv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.multiclass import OneVsRestClassifier
import numpy as np
import streamlit as st # <-- Import Streamlit

# --- 1. Database Setup (from your notebook) ---
def setup_database(csv_path='steam.csv', db_path='steam_games.db'):
    """
    Reads the steam.csv file, cleans the data, and loads it into a SQLite database.
    """
    if os.path.exists(db_path):
        # We can skip printing in the web app, or use st.info()
        # print(f"Database '{db_path}' already exists. Skipping creation.")
        return

    try:
        df = pd.read_csv(csv_path)

        # --- Data Cleaning ---
        df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
        df.dropna(subset=['release_date'], inplace=True)
        df['price'] = pd.to_numeric(df['price'], errors='coerce')
        df.fillna({'price': 0.0}, inplace=True)
        df.columns = [col.strip().replace(' ', '_').replace('(', '').replace(')', '') for col in df.columns]

        # Connect and load data
        conn = sqlite3.connect(db_path)
        df.to_sql('steam_games', conn, if_exists='replace', index=False)
        print(f"Database '{db_path}' created and data loaded successfully.") # This print goes to terminal
        conn.close()
    except FileNotFoundError:
        st.error(f"Error: The source file {csv_path} was not found. Please make sure it's in the same directory.")
        exit()
    except Exception as e:
        st.error(f"An error occurred during database setup: {e}")
        exit()

# --- 2. Natural Language to SQL Agent (from your notebook) ---
class NlToSqlAgent:
    """
    An agent that translates natural language questions into SQL queries.
    """
    def __init__(self, csv_path='training_data.csv', db_path='steam_games.db'):
        """
        Initializes and trains the agent's classification model.
        """
        self.db_path = db_path
        
        try:
            # Use the csv module to correctly handle quoted fields
            questions = []
            queries = []
            with open(csv_path, 'r', encoding='utf-8') as f:
                reader = csv.reader(f)
                next(reader)  # Skip the header row
                for row in reader:
                    if len(row) == 2:
                        questions.append(row[0])
                        queries.append(row[1])
            
            self.questions = questions
            self.queries = queries

            # --- Model Training ---
            self.model = make_pipeline(
                TfidfVectorizer(),
                OneVsRestClassifier(LogisticRegression(solver='liblinear'))
            )
            self.model.fit(self.questions, self.queries)
            print("NL to SQL Agent (Direct Model) trained and ready.") # This print goes to terminal
        except FileNotFoundError:
            st.error(f"Fatal Error: The training data file '{csv_path}' was not found. Please make sure it's in the same directory.")
            raise

    def get_sql(self, natural_language_question: str) -> str:
        """
        Predicts a SQL query from a natural language question.
        """
        try:
            predicted_sql = self.model.predict([natural_language_question])[0]
            # Safeguard to ensure the correct table name is used
            if "FROM steam" in predicted_sql and "FROM steam_games" not in predicted_sql:
                 predicted_sql = predicted_sql.replace("FROM steam", "FROM steam_games")
            return predicted_sql
        except Exception as e:
            print(f"Error during SQL prediction: {e}")
            return None

    # *** MODIFIED for Streamlit ***
    # This method now returns the SQL query and results instead of printing.
    def interpret_and_execute(self, natural_language_question: str):
        """
        Takes a question, predicts SQL, executes it, and returns the SQL, headers, and results.
        
        Returns:
            (predicted_sql, column_names, result)
            (predicted_sql, None, error_message) on error
            (None, None, error_message) on SQL generation failure
        """
        predicted_sql = self.get_sql(natural_language_question)
        if not predicted_sql:
            return None, None, "Failed to generate a SQL query."

        # We removed the print statements from here
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute(predicted_sql)
            result = cursor.fetchall()
            column_names = [description[0] for description in cursor.description]
            conn.close()
            # Return all parts for the web app
            return predicted_sql, column_names, result
        except sqlite3.Error as e:
            return predicted_sql, None, f"An SQL error occurred: {e}"
        except Exception as e:
            return predicted_sql, None, f"An unexpected error occurred during query execution: {e}"

# --- 3. Streamlit Web Application ---

# @st.singleton is a Streamlit decorator.
# It ensures this function runs ONLY ONCE and caches the result (our agent).
# This is crucial so we don't re-train the model on every page load.
@st.cache_resource
def load_agent():
    # Make sure the database exists before initializing the agent
    setup_database()
    try:
        agent = NlToSqlAgent()
        return agent
    except FileNotFoundError:
        return None # The error will be handled by the init method

# --- This is the main part of your web app ---
st.title("💬 Natural Language to SQL Agent")
st.markdown("Ask questions about the Steam games dataset in plain English.")

# Load the agent (or get it from the cache)
agent = load_agent()

if agent:
    # Create a text input box for the user's question
    user_question = st.text_input("Your question:", "how many games are there")

    # Create a button to submit the question
    if st.button("Get Answer"):
        if user_question:
            # Get the SQL and the results from the agent
            sql, headers, data = agent.interpret_and_execute(user_question)
            
            # --- Display the results ---
            
            if sql:
                st.subheader("Interpreted SQL Query")
                st.code(sql, language="sql")
            
            if headers is None:
                # This means an error occurred
                st.error(data) # 'data' holds the error message
            elif not data:
                # Query ran but returned no results
                st.warning("The query executed successfully but returned no results.")
            else:
                # Success! Display the data
                st.subheader("Query Result")
                df = pd.DataFrame(data, columns=headers)
                st.dataframe(df) # st.dataframe gives a nice interactive table
        else:
            st.warning("Please enter a question.")
else:
    st.error("Agent could not be loaded. Please check your `steam.csv` and `training_data.csv` files.")