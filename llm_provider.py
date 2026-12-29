
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)


def get_api_key():
    try:
        key = st.secrets.get("GOOGLE_API_KEY")
        if key:
            return key
    except Exception:
        pass

    return os.getenv("GOOGLE_API_KEY")


GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)


def get_llm():
    api_key = get_api_key()

    if not api_key:
        raise ValueError("GOOGLE_API_KEY is missing!")

    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=api_key
    )


if __name__ == "__main__":
    try:
        print("Connecting to Google Gemini...")
        llm = get_llm()
        response = llm.invoke(
            "Introduce yourself in one sentence."
        )
        print(response.content)
        print("\nGemini connection successful!")

    except Exception as e:
        print("Gemini connection failed!")
        print("Error:", e)
