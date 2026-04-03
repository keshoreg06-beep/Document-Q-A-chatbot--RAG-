"""
This module integrates with Google Gemini for fast responses,
with a local Extractive QA fallback for offline/invalid API key scenarios.
"""

import google.generativeai as genai
import os
import streamlit as st
from dotenv import load_dotenv
from transformers import AutoModelForQuestionAnswering, AutoTokenizer
import torch

# Load environment variables
load_dotenv()

# Configure Google Gemini
gemini_api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if gemini_api_key and gemini_api_key != "your_gemini_api_key_here":
    genai.configure(api_key=gemini_api_key)
    gemini_model = genai.GenerativeModel("gemini-1.5-flash")
else:
    gemini_model = None

@st.cache_resource
def get_qa_model():
    """
    Load a local Extractive QA model.
    Uses deepset/roberta-base-squad2 which directly extracts the answer
    span from the provided context.
    """
    model_name = "deepset/roberta-base-squad2"
    print(f"Loading local QA model: {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForQuestionAnswering.from_pretrained(model_name)
    print("Local QA model loaded!")
    return tokenizer, model

def run_extractive_qa(question: str, context: str) -> str:
    """
    Run extractive QA: finds the exact answer span inside the context.
    Returns the extracted answer string.
    """
    try:
        tokenizer, model = get_qa_model()
        
        # Truncate context to model's limit
        inputs = tokenizer(question, context, return_tensors="pt", truncation=True, max_length=512)
        
        with torch.no_grad():
            outputs = model(**inputs)
            
        start_logits = outputs.start_logits
        end_logits = outputs.end_logits
        
        # Find the tokens with the highest `start` and `end` scores
        start_idx = torch.argmax(start_logits)
        end_idx = torch.argmax(end_logits) + 1
        
        # Decode the answer
        answer_tokens = inputs["input_ids"][0][start_idx:end_idx]
        answer = tokenizer.decode(answer_tokens, skip_special_tokens=True).strip()

        if not answer or answer == "<s>":
            return "I could not find a confident answer in the document for this question."
        return answer
    except Exception as e:
        print(f"Extractive QA Error: {e}")
        return "Local QA model failed. Please check your setup."


def build_gemini_prompt(question: str, context_chunks: list[str], chat_history: list[dict]) -> str:
    """
    Construct a structured prompt for Gemini.
    """
    context = "\n\n".join(context_chunks)

    recent_history = chat_history[-3:] if chat_history else []
    history_section = ""
    if recent_history:
        history_str = ""
        for msg in recent_history:
            history_str += f"User: {msg['user']}\nAssistant: {msg['assistant']}\n"
        history_section = f"\nRecent Conversation:\n{history_str}"

    return f"""You are a helpful assistant. Answer ONLY based on the document context below.
If the answer is not in the context, say "I could not find this information in the uploaded document."

Document Context:
{context}
{history_section}

User Question: {question}

Answer clearly and concisely:""".strip()


def generate_answer(question: str, context_chunks: list[str], chat_history: list[dict]) -> str:
    """
    Generate an answer using Gemini API, or fallback to Extractive QA.
    """
    if not context_chunks:
        return "I could not find any relevant information in the document for your question."

    # 1. Try Gemini API
    if gemini_model:
        try:
            prompt = build_gemini_prompt(question, context_chunks, chat_history)
            response = gemini_model.generate_content(prompt)
            return response.text
        except Exception as e:
            print(f"Gemini API Error, falling back to local QA: {e}")

    # 2. Fallback: Extractive QA — reads only the retrieved context
    combined_context = " ".join(context_chunks)
    return run_extractive_qa(question, combined_context)


def generate_document_summary(full_text: str) -> str:
    """
    Generate a concise summary using Gemini, or simple extractive fallback.
    """
    text_to_summarize = full_text[:3000]
    prompt = f"""Summarize the following document in exactly 5 bullet points, under 200 words.

Document Content:
{text_to_summarize}

Summary:""".strip()

    # 1. Try Gemini API
    if gemini_model:
        try:
            response = gemini_model.generate_content(prompt)
            return response.text
        except Exception as e:
            print(f"Gemini Summary Error, using extractive fallback: {e}")

    # 2. Fallback: Return first 5 meaningful sentences as a summary
    sentences = [s.strip() for s in full_text.replace("\n", " ").split(".") if len(s.strip()) > 30]
    summary_lines = sentences[:5]
    if summary_lines:
        return "**Auto-extracted key points (Local Mode):**\n" + "\n".join(
            [f"- {s}." for s in summary_lines]
        )
    return "Summary could not be generated in local mode."


