
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


# Load environment variables
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)


# Read configuration
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)


# Create Gemini LLM
def get_llm():

    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY is missing!")

    llm = ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GOOGLE_API_KEY
    )

    return llm


# Test Gemini connection
if __name__ == "__main__":

    try:
        print("Connecting to Google Gemini...")

        llm = get_llm()

        response = llm.invoke(
            "Introduce yourself in one sentence."
        )

        print("\nGemini Response:")
        print(response.content)

        print("\nGemini connection successful!")

    except Exception as e:
        print("\nGemini connection failed!")
        print("Error:", e)
