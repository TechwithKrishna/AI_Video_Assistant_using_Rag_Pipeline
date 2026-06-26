from dotenv import load_dotenv
from utils.audio_processor import process_input
from Core.transcribes import transcribe_all
from Core.summarize import summarize,generate_title
from Core.extractor import extract_action_items,extract_decisions,extract_questions
from Core.Rag_engine import built_rag_chain,ask_question

load_dotenv()

def run_pipeline(source: str, language: str = "english") -> dict:
    print("Starting AI Video Assistant...")

    # Process input video/audio
    chunks = process_input(source)

    # Generate transcript
    transcript = transcribe_all(chunks, language=language)

    print(f"Raw Transcript (first 300 characters): {transcript[:300]}")

    # Generate insights
    title = generate_title(transcript)
    summary = summarize(transcript)
    action_items = extract_action_items(transcript)
    decisions = extract_decisions(transcript)
    questions = extract_questions(transcript)

    # Build RAG chain
    rag_chain = built_rag_chain(transcript)

    return {
        "title": title,
        "summary": summary,
        "transcript": transcript,
        "action_items": action_items,
        "decisions": decisions,
        "questions": questions,
        "rag_chain": rag_chain,
    }

def main():
    source = input("Enter video/audio file path: ")

    result = run_pipeline(source)

    print("\n=== TITLE ===")
    print(result["title"])

    print("\n=== SUMMARY ===")
    print(result["summary"])

    print("\n=== ACTION ITEMS ===")
    print(result["action_items"])

    print("\n=== DECISIONS ===")
    print(result["decisions"])

    print("\n=== QUESTIONS ===")
    print(result["questions"])

    while True:
        query = input("\nAsk a question about the transcript (or 'exit'): ")

        if query.lower() == "exit":
            break

        answer = result["rag_chain"].invoke(query)
        print("\nAnswer:")
        print(answer)


if __name__ == "__main__":
    main()