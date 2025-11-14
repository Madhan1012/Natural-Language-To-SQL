import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
import sys

# --- Dynamic Imports ---
# Assumes direct_class.py and recog.py are in the same directory.
try:
    # Need to import your custom modules for the agents
    from direct_class import NlToSqlAgent, setup_database 
    from recogniser import IntentRecognizer 
except ImportError as e:
    # This check ensures the user knows why the app might fail to start
    print(f"Error: Failed to import local module. Ensure 'direct_class.py' and 'recog.py' are in the same directory. Error: {e}")
    # In a production environment, you would log this error.

# Import pandas to format the final SQL query output (must be installed)
try:
    import pandas as pd
except ImportError:
    pd = None

# --- Global Initialization ---
# These variables will hold our initialized agents. They are loaded once at startup.
nl_sql_agent: NlToSqlAgent = None
intent_recognizer: IntentRecognizer = None
app = FastAPI(title="Modular Game Bot API", version="1.0.0")

# --- Helper Functions (Execution Stage) ---

def handle_game_recommendation(query: str) -> str:
    """
    Handler for GAME_RECOMMENDATION (Placeholder).
    """
    return (
        "🤖 Suggestion Agent: Thank you for asking for a recommendation! "
        "The SuggestionAgent is not fully integrated, but try 'Hades' or 'Stardew Valley'!"
    )

def handle_general_chitchat(query: str) -> str:
    """
    Handler for GENERAL_CHITCHAT (Placeholder).
    """
    if "how are you" in query.lower():
        return "🤖 General Chat: I am an AI assistant, running smoothly and ready to help you!"
    return (
        "🤖 General Chat: I'm designed to help with game dataset questions and recommendations."
    )

def handle_sql_query(agent: NlToSqlAgent, query: str) -> str:
    """
    Handler for NL_TO_SQL_QUERY. Calls the NlToSqlAgent.
    """
    headers, data = agent.interpret_and_execute(query)
    
    if headers is None:
        return f"🚨 SQL Error: {data}"
    elif not data:
        return "✅ Query Result: The query executed successfully but returned no results."
    else:
        # Format the result nicely as a string using pandas if available
        if pd:
            df = pd.DataFrame(data, columns=headers)
            return "\n📊 Query Result:\n" + df.to_string(index=False)
        else:
            return f"✅ Query Result (Raw):\nHeaders: {headers}\nData: {data}"

# --- API Data Models ---

class QueryRequest(BaseModel):
    """Schema for the incoming user query."""
    question: str

class QueryResponse(BaseModel):
    """Schema for the outgoing API response."""
    intent: str
    response: str
    action_source: str

# --- FastAPI Lifecycle and Routing ---

@app.on_event("startup")
async def startup_event():
    """
    Runs once when the API starts. Initializes the database and models.
    """
    global nl_sql_agent, intent_recognizer
    print("--- API Startup: Initializing Agents ---")
    
    try:
        # 1. Setup Database (Crucial for the SQL Agent)
        setup_database()
        
        # 2. Initialize Agents/Components (Models are loaded or trained here)
        intent_recognizer = IntentRecognizer()
        nl_sql_agent = NlToSqlAgent()
        print("--- Initialization Complete. Router Ready. ---")
    except Exception as e:
        print(f"FATAL Initialization Error: {e}")
        raise RuntimeError(f"Failed to initialize bot components. Check files and dependencies: {e}") from e

# 3. Define the Intent Dispatch Map (The core of the architecture)
INTENT_HANDLERS = {
    'NL_TO_SQL_QUERY': {
        'handler': lambda query: handle_sql_query(nl_sql_agent, query),
        'source': 'NL_TO_SQL_AGENT (direct_class.py)'
    },
    'GAME_RECOMMENDATION': {
        'handler': handle_game_recommendation,
        'source': 'SUGGESTION_AGENT (Placeholder)'
    },
    'GENERAL_CHITCHAT': {
        'handler': handle_general_chitchat,
        'source': 'CHITCHAT_HANDLER (Placeholder)'
    },
}

@app.post("/query", response_model=QueryResponse)
async def process_user_query(request: QueryRequest):
    """
    Receives a user query, predicts the intent, and dispatches to the correct agent.
    """
    query = request.question.strip()

    try:
        # Stage 1: Predict Intent
        predicted_intent = intent_recognizer.predict(query)
        
        # Stage 2: Dynamic Dispatch
        handler_info = INTENT_HANDLERS.get(predicted_intent)
        
        if handler_info:
            # Stage 3: Execution
            response = handler_info['handler'](query)
            return QueryResponse(
                intent=predicted_intent,
                response=response,
                action_source=handler_info['source']
            )
        else:
            raise HTTPException(status_code=500, detail=f"No handler defined for intent '{predicted_intent}'.")
            
    except Exception as e:
        print(f"Error during query processing: {e}")
        raise HTTPException(status_code=500, detail="Internal processing error.") from e

# --- Uvicorn Execution ---
if __name__ == "__main__":
    # Runs the API on port 8000. Use --reload for development.
    uvicorn.run(app, host="0.0.0.0", port=8000)