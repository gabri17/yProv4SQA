from itertools import count
from pathlib import Path
import sys
import os
from dotenv import load_dotenv
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from yprov4sqa.agent import ProvAgent

load_dotenv(".env")
API_KEY = os.environ.get("API_KEY")


prov_file = "prov_output.json"
if not Path(prov_file).exists():
    prov_file = "artifacts/results/Provenance_documents/interTwin-eu_itwinai_prov_output.json"


def on_token(text: str) -> None:
    """Print each streamed text chunk as soon as the model produces it."""
    print(text, end="", flush=True)


today = datetime.today().strftime('%Y-%m-%d %H:%M:%S')

out_dir = f"USE_CASE_FULL_QWEN3_32B_SIMPLER_INTERACTION_{today}"

with ProvAgent(
    prov_file,
    #provider="google",
    provider="ollama",
    #model_name="gemini-3.5-flash-lite",
    #model_name="llama3.2:3b",
    #model_name="llama3.3:70b",
    model_name="qwen3:8b",
    #model_name="qwen3:32b",
    api_key=API_KEY,
    prov_output_dir=out_dir,
    telemetry_interval=0.5,
) as agent:
    print("\nInteractive ProvAgent session started (telemetry sampling every 0.5s).")
    print("Type 'exit', 'quit', or 'q' (or press Ctrl+C) to stop and generate energy plots.\n")

    for turn in count(1):
        try:
            question = input(f"[Turn {turn}] Q: ").strip()
            while not question:
                question = input(f"[Turn {turn}] Q: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting gracefully. Finalizing telemetry and generating plots...")
            break

        if question.lower() in {"exit", "quit", "q"}:
            print("Exiting gracefully. Finalizing telemetry and generating plots...")
            break

        print("A: ", end="", flush=True)
        try:
            result = agent.ask(question, on_token=on_token)
            print()  # newline after the streamed answer
            print(f"\n[{result['steps']} tool call(s): {[tc['tool'] for tc in result['tool_calls']]}]")
            print("Exported agent provenance to:", result.get("prov_path"))
            print("-" * 60)
        except KeyboardInterrupt:
            print("\nGeneration interrupted. Exiting gracefully...")
            break
        except Exception as exc:
            print(f"\n[error] {exc}\n")


"""
INTERACTION 1
T1:
Give me an overall summary and full diagnostic audit of this repository: analyze its quality velocity over the last 20 assessments, compare quality and badge distributions across git branches (especially main vs dev and feature branches) while accounting for any partial pipeline runs, and identify both the longest gold streak and every badge regression that happened after it.

T2:
Now compare the final assessment of that peak gold streak you identified directly against the latest assessment. For every criterion that either degraded since that peak or is currently scoring below 100%, inspect its tool-level failure messages, CI/CD tool execution details, per-requirement validation checks, and platform remediation guidance to build a prioritized plan back to a sustained gold badge.
"""

"""
INTERACTION 2
T1:
Give me an overall summary of this repository and its current quality status

T2:
What tools failed on that 0% criterion, and how has its score evolved over recent assessments?

T3:
What was the longest gold streak in this repository, and how does the last assessment of that streak compare to the current one?
"""