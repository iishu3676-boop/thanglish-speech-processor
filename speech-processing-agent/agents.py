import os
from crewai import Agent, LLM

def make_llm(temperature=0.2, max_tokens=2048, top_p=0.9):
    # CrewAI's LLM wrapper uses provider/model naming supported by LiteLLM.
    return LLM(
        model=os.getenv("GROQ_LLM_MODEL", "whisper-large-v3-turbo"),
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=top_p,
    )

def create_agents(temperature=0.2, max_tokens=2048, top_p=0.9):
    llm = make_llm(temperature, max_tokens, top_p)
    processor = Agent(
        role="Thanglish Speech Processing Specialist",
        goal="Conservatively improve transcript readability while preserving original Thanglish wording and meaning.",
        backstory="An expert speech transcript editor for Tamil-English mixed speech. Never invent spoken content.",
        llm=llm, verbose=False, allow_delegation=False,
    )
    reviewer = Agent(
        role="Transcript Reviewer",
        goal="Review the transcript for meaning preservation, unsupported changes, and Thanglish consistency.",
        backstory="A rigorous reviewer who prioritizes faithful transcripts over stylistic rewriting.",
        llm=llm, verbose=False, allow_delegation=False,
    )
    tester = Agent(
        role="Transcription Evaluator",
        goal="Evaluate transcript quality and detect hallucinations or unnecessary rewriting.",
        backstory="An evaluator who compares the submitted transcript with the available transcript/context and scores it.",
        llm=llm, verbose=False, allow_delegation=False,
    )
    return processor, reviewer, tester
