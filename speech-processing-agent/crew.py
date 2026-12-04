import re
from crewai import Crew, Process
from agents import create_agents
from tasks import make_tasks

def run_review_workflow(transcript, context="", temperature=0.2, max_tokens=2048, top_p=0.9):
    processor, reviewer, tester = create_agents(temperature, max_tokens, top_p)
    tasks = make_tasks(processor, reviewer, tester, transcript, context)
    crew = Crew(
        agents=[processor, reviewer, tester],
        tasks=tasks,
        process=Process.sequential,
        verbose=False,
    )
    result = str(crew.kickoff())
    final_text = transcript
    notes = result
    # Parse output if evaluator follows the requested structure.
    match = re.search(r"FINAL TRANSCRIPT:\s*(.*?)\s*REVIEW NOTES:", result, re.I | re.S)
    if match:
        final_text = match.group(1).strip()
    score_match = re.search(r"SCORE:\s*(\d+(?:\.\d+)?)\s*/?\s*10", result, re.I)
    score = float(score_match.group(1)) if score_match else None
    notes_match = re.search(r"REVIEW NOTES:\s*(.*?)\s*SCORE:", result, re.I | re.S)
    if notes_match:
        notes = notes_match.group(1).strip()
    return {"final_transcript": final_text, "review_notes": notes, "score": score}
