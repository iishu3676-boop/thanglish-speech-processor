from crewai import Task

def make_tasks(processor, reviewer, tester, transcript, context=""):
    context = context or "(No reference context provided.)"
    processing = Task(
        description=f"""Carefully review this transcript using the reference context only when relevant.
Preserve Thanglish (Tamil spoken words written in Latin characters), English terms, informal
speech and meaning. Do not translate or invent. Return only the transcript.
Reference context: {context}
Transcript: {transcript}""",
        expected_output="A faithful, cleaned Thanglish transcript.",
        agent=processor,
    )
    review = Task(
        description="""Review the processor's result. Check that the meaning, names, English
terms, Thanglish style and spoken content are preserved. Reject unsupported additions.
Return the reviewed transcript followed by concise review notes.""",
        expected_output="Reviewed transcript and concise notes.",
        agent=reviewer,
        context=[processing],
    )
    evaluation = Task(
        description="""Evaluate the reviewed transcript for fidelity, Thanglish preservation,
readability, and hallucination risk. Score 1-10. If major unsupported changes are present,
provide a corrected transcript. Format your response as:
FINAL TRANSCRIPT:
...
REVIEW NOTES:
...
SCORE: number/10""",
        expected_output="Final transcript, review notes, and quality score from 1 to 10.",
        agent=tester,
        context=[processing, review],
    )
    return [processing, review, evaluation]
