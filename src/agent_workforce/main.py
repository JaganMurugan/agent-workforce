
import os

from dotenv import load_dotenv
from agents import Agent, Runner, set_tracing_disabled
from agents.extensions.models.litellm_model import LitellmModel

# Load environment variables
load_dotenv()

# Gemini API key
api_key = os.getenv("GEMINI_API_KEY")
model_name = os.getenv("GEMINI_MODEL", "gemini/gemini-3.8-flash")

if not api_key:
    raise ValueError("GEMINI_API_KEY is missing. Check your .env file.")

# Disable OpenAI tracing because we're using Gemini without an OpenAI API key
set_tracing_disabled(True)

# Configure Gemini through LiteLLM
gemini_model = LitellmModel(
    model=model_name,
    api_key=api_key,
)

# Define Researcher agent
researcher = Agent(
    name="Researcher",
    instructions="""
    You are an expert technology researcher.

    Your responsibilities:
    1. Understand the research topic.
    2. Identify important concepts and developments.
    3. Explain technical details clearly.
    4. Present findings in a structured manner.
    5. Distinguish established facts from assumptions.
    6. Identify areas where further investigation is needed.

    Do not invent facts, statistics or sources.
    Be concise but informative.
    """,
    model=gemini_model,
)


def main():
    topic = input("What would you like me to research? ")

    print("\nResearcher is working...\n")

    result = Runner.run_sync(
        researcher,
        f"Research the following topic: {topic}",
    )

    print("=" * 60)
    print("RESEARCH REPORT")
    print("=" * 60)
    print(result.final_output)


if __name__ == "__main__":
    main()
