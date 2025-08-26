#app.py
import argparse
from modules.agents import CoordinatorAgent


def load_text_file(file_path):
    with open(file_path, "r") as file:
        return file.read()


def main():
    parser = argparse.ArgumentParser(description="Semantic QA CLI with optional session memory")
    parser.add_argument("--session-id", dest="session_id", default=None, help="Optional session ID for conversation memory")
    args = parser.parse_args()

    # Load knowledge base
    context = load_text_file("context.txt")

    # Initialize multi-agent coordinator with separate persistent vector stores for CLI
    coordinator = CoordinatorAgent()
    coordinator.setup_knowledge_base(
        context,
        persistent_location="./qdrant_data_cli"
    )

    print("Type 'quit' to exit.")
    while True:
        query = input("Enter your question: ").strip()
        if query.lower() in ("quit", "exit", "q"):
            break
        if not query:
            continue
        result = coordinator.process(query, session_id=args.session_id)
        print(result["final_answer"])


if __name__ == "__main__":
    main()