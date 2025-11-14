import streamlit as st
import requests
import json
import pandas as pd # <-- Ensure this import works!
from io import StringIO # Needed for parsing the output

# --- Configuration ---
API_URL = "http://127.0.0.1:8000/query"

# --- Streamlit App Layout ---
st.set_page_config(page_title="Modular Game Bot Interface", layout="wide")

st.title("🤖 Modular Game Data Assistant")
st.markdown("Ask questions about the Steam dataset (SQL queries) or request game suggestions (Recommendation Agent).")
st.markdown("---")

# Text input for the user's question
user_question = st.text_input(
    "💬 Enter your question:",
    placeholder="e.g., list the top 5 most expensive games or recommend a horror game"
)

# Button to submit the query
if st.button("Submit Query", type="primary") and user_question:
    # 1. Prepare the JSON payload for the FastAPI endpoint
    payload = {"question": user_question}
    
    with st.spinner('Thinking... dispatching request to agent...'):
        try:
            # 2. Make the POST request to your FastAPI backend
            response = requests.post(
                API_URL, 
                json=payload, 
                headers={'Content-Type': 'application/json'}
            )
            
            # 3. Check for successful response
            if response.status_code == 200:
                api_response = response.json()
                
                # --- Display Results ---
                st.subheader(f"🧠 Intent Detected: {api_response['intent']}")
                st.info(f"Handled by: {api_response['action_source']}")
                
                if api_response['intent'] == 'NL_TO_SQL_QUERY':
                    st.subheader("📊 Query Result")
                    response_text = api_response['response']
                    
                    if "SQL Error" in response_text or "returned no results" in response_text:
                        st.error(response_text)
                    elif "Query Result" in response_text:
                        # Logic to extract and format the table string
                        table_data = response_text.split("📊 Query Result:\n")[1]
                        df = pd.read_fwf(StringIO(table_data))
                        st.dataframe(df)

                elif api_response['intent'] == 'GAME_RECOMMENDATION':
                    st.success(api_response['response'])
                    
                else: # GENERAL_CHITCHAT
                    st.write(api_response['response'])

            else:
                st.error(f"Error calling API (Status {response.status_code}): {response.json().get('detail', 'Unknown error')}")

        except requests.exceptions.ConnectionError:
            st.error("Connection Error! 🚨 Please ensure your FastAPI server (`api_router.py`) is running at " + API_URL)
        except Exception as e:
            st.error(f"An unexpected error occurred: {e}")