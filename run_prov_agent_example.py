from pathlib import Path
import sys
import os
from dotenv import load_dotenv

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

#question, out_dir = "Were there any partial or incomplete pipeline runs?", "Agent_provenance_2"
question, out_dir = "What caused the latest regression?", "Agent_provenance"
#question, out_dir = "What do we need to reach the gold badge, and which tools and subcriteria are currently failing?", "Agent_provenance_3"


agent = ProvAgent(prov_file,
                  provider="google",
                  model_name="gemini-3.5-flash-lite",
                  api_key=API_KEY,
                  prov_output_dir=out_dir)


print(f"Q: {question}\nA: ", end="", flush=True)
result = agent.ask(question, on_token=on_token)
print()  # newline after the streamed answer

# The answer was already streamed above; result['answer'] holds the same text.
#print(result['answer'])
print(f"\n[{result['steps']} tool call(s): {[tc['tool'] for tc in result['tool_calls']]}]")
#print(result['tool_calls'])   # list of {tool, input, output}
print("Exported agent provenance to:", result.get('prov_path'))
