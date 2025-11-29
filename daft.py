# draft.py
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(api_key=os.getenv("AIzaSyAqwOViVXld1DegBE20qJe0TXgueCN-24g"))


def generate_legal_notice(client_name: str, opponent: str, issue: str, goal: str) -> str:
    """Generate formal Indian-style legal notice using Gemini"""

    prompt = f"""
Draft a formal legal notice in Indian legal language.

Client / Sender: {client_name}
Recipient / Opponent: {opponent}
Issue Summary: {issue}
Desired Resolution: {goal}

Instructions:
- Maintain Indian legal tone.
- Use clear, formal structure.
- Include notice purpose, facts, demand, compliance period.
- Do NOT hallucinate any new facts.
"""

    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt
    )

    return response.text if response.text is not None else ""
