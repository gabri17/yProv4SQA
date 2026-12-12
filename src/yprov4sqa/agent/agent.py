"""
yprov4sqa/agent/agent.py
========================
Lightweight tool-calling agent using ChatOllama.bind_tools().

Replaces the heavy create_agent()/CompiledStateGraph approach (which
compiled a full LangGraph state machine at startup and froze VS Code).
This version builds nothing at startup — the LLM connection is made
only when the user asks the first question.
"""

import atexit
import os
import re
import json
import weakref
from pathlib import Path
from langchain_core.messages import (
    HumanMessage, AIMessage, SystemMessage, ToolMessage,
)

from yprov4agents import (
    LifecycleStep,
    ToolInput,
    ToolOutput,
    add_ai_agent,
    add_human_actor,
    add_responsibility,
    end_session,
    export_prov_json,
    extract_llm_config,
    extract_llm_response,
    extract_text,
    log_end_action,
    log_memory_record,
    log_model_response,
    log_prompt,
    log_artifact,
    log_reasoning_trace,
    log_start_model_inference,
    log_start_tool,
    set_tracker,
    start_session,
    track_llm_stream,
    get_active_observer,
    init_tracking,
    end_tracking
)


from .tools import ALL_TOOLS
from .loader import load_provenance


def _message_text(message) -> str:
    """Return the visible text of a LangChain message (``<think>`` blocks stripped)."""
    return extract_text(message) or ''


def _serialize_chat_history(history_messages: list) -> str:
    """Serialize previous conversation messages for MemoryRecord provenance logging."""
    serialized = [
        {
            'role': getattr(m, 'type', type(m).__name__),
            'content': _message_text(m),
        }
        for m in history_messages
    ]
    return json.dumps(serialized, ensure_ascii=False)


def _extract_text_tool_calls(content: str, known_tools: set | None = None,
                             hint_tool: str | None = None) -> list[dict]:
    """
    Fallback parser: extract tool calls from model text output.
    Handles three formats that smaller/Ollama models produce:

    1. JSON object:
         {"name": "compare_assessments", "parameters": {"n1": 50, "n2": 100}}

    2. LangChain object repr (seen in some Ollama builds):
         {object <nil> {compare_assessments} [50,100] {"n1":{"type":"integer"}}}

    3. Python-style function call:
         compare_assessments(50, 100)   or   compare_assessments(n1=50, n2=100)
    """
    if not content:
        return []

    text = re.sub(r'```(?:json)?\s*', '', content)
    text = re.sub(r'```', '', text)

    calls: list[dict] = []

    # ── Format 1: JSON object with "name" key ─────────────────────────────
    depth, start = 0, -1
    for i, ch in enumerate(text):
        if ch == '{':
            if depth == 0:
                start = i
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0 and start != -1:
                fragment = text[start:i + 1]
                try:
                    obj = json.loads(fragment)
                    if isinstance(obj, dict) and 'name' in obj:
                        name = obj['name']
                        args = obj.get('parameters',
                               obj.get('args',
                               obj.get('input', {})))
                        if not isinstance(args, dict):
                            args = {}
                        calls.append({'name': name, 'args': args,
                                      'id': f'txt_{len(calls)}'})
                except (json.JSONDecodeError, ValueError):
                    pass
                start = -1

    if calls:
        return calls

    # ── Format 2: {object <nil> {tool_name} [pos_args] {schema}} ──────────
    # e.g. {object <nil> {compare_assessments} [50,100] {"n1":{"type":"integer"}}}
    obj_pat = re.compile(
        r'\{object\s+<\w+>\s+\{(\w+)\}'   # {object <nil> {tool_name}
        r'\s+(\[[^\]]*\])'                 # [positional_args_json]
        r'\s+(\{[^}]+\})\}',               # {schema_json}
        re.DOTALL,
    )
    for m in obj_pat.finditer(text):
        tool_name = m.group(1)
        try:
            pos_args = json.loads(m.group(2))   # e.g. [50, 100] or ["QC.Uni", 20]
        except (json.JSONDecodeError, ValueError):
            continue
        try:
            schema = json.loads(m.group(3))     # e.g. {"num1_num2": {"type":"string"}}
        except (json.JSONDecodeError, ValueError):
            schema = {}

        param_names = list(schema.keys())
        args: dict = {}
        if len(param_names) == 1:
            # Single-param tool — join positional args with comma
            args[param_names[0]] = ','.join(str(a) for a in pos_args)
        else:
            for idx, pname in enumerate(param_names):
                if idx < len(pos_args):
                    args[pname] = str(pos_args[idx])

        calls.append({'name': tool_name, 'args': args,
                      'id': f'obj_{len(calls)}'})

    if calls:
        return calls

    # ── Format 3: function-call style  tool_name("arg1", arg2) ───────────
    # Matches any known tool name immediately followed by (...)
    if known_tools:
        fn_pat = re.compile(
            r'\b(' + '|'.join(re.escape(t) for t in known_tools) + r')\s*'
            r'\(([^)]*)\)',
        )
        for m in fn_pat.finditer(text):
            tool_name = m.group(1)
            raw_inner = m.group(2).strip()
            # Parse comma-separated quoted or unquoted tokens
            tokens = [t.strip().strip('"\'') for t in raw_inner.split(',') if t.strip()]
            # All single-string-arg tools: join with comma
            args = {}
            if tokens:
                # Determine the first param name from the schema if possible
                args['__positional__'] = ','.join(tokens)
            calls.append({'name': tool_name, 'args': args,
                          'id': f'fn_{len(calls)}'})

    # ── Format 4: raw args dict with no "name" key ────────────────────────
    # Some models output just {"window": 10} when they mean to call the
    # hinted tool.  If we have a hint and the content is a bare JSON dict,
    # use the hint tool with that dict as args.
    if not calls and hint_tool:
        depth, start = 0, -1
        for i, ch in enumerate(text):
            if ch == '{':
                if depth == 0:
                    start = i
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0 and start != -1:
                    fragment = text[start:i + 1]
                    try:
                        obj = json.loads(fragment)
                        if isinstance(obj, dict) and 'name' not in obj:
                            calls.append({'name': hint_tool, 'args': obj,
                                          'id': f'raw_{len(calls)}'})
                    except (json.JSONDecodeError, ValueError):
                        pass
                    start = -1
                    break  # only need the first dict

    return calls

SYSTEM_PROMPT = """You are an expert Software Quality Assurance (SQA) analyst.
You have access to tools that query a real W3C PROV-compliant provenance
document for a GitHub repository assessed by the SQAaaS platform.

AVAILABLE TOOLS — you may ONLY call these 16, never invent tool names:
  get_summary, get_assessment, get_regressions, get_badge_history,
  get_qc_trend, compare_assessments, find_best_period,
  get_tool_failures, get_fix_hints, get_badge_path,
  get_branch_analysis, get_subcriteria_detail, get_ci_provenance,
  get_quality_velocity, get_partial_runs, get_badge_journey

RULES — follow these strictly:
1. Always call at least one tool before answering. Never guess data values.
2. Call multiple tools in sequence when one result raises a follow-up question.
3. Be precise: use exact assessment numbers, percentages, dates from tool results.
4. Explain QC drops using delta values returned by tools.
5. Give actionable recommendations based on what the tools return.
6. For ANY general, overview, or summary question about the repository, ALWAYS
   call get_summary first — never invent filters or call tools unnecessarily.
   Use get_summary to get an overall picture; use get_qc_trend for per-criterion trends.
7. When describing the CURRENT state of the project use latest_assessment.qc_scores
   from get_summary — NOT qc_all_time_averages (which is skewed by old history).
8. For recent trends call get_summary and read qc_recent_10_averages.
   For long-term history call get_summary and read qc_all_time_averages.
   Both fields are returned by get_summary — do NOT invent a separate tool.
9. When comparing two assessments, call compare_assessments for QC score changes.
   Use get_regressions to explain badge drops and get_qc_trend for criterion history.

PROVENANCE MODEL CONTEXT (W3C PROV standard):
- Entity:   Repository, Assessment (one per commit), Output (badge result)
- Activity: QualityCheck — 8 per assessment (QC.Acc, QC.Doc, QC.Lic, QC.Sec,
                                               QC.Sty, QC.Ver, QC.Met, QC.Uni)
- Agent:    SQAaaS (automated assessment platform)
- Relations: wasGeneratedBy, wasDerivedFrom, wasAttributedTo

QUALITY CRITERION GLOSSARY (SQAaaS official names — indigo-dc/sqa-baseline v4.1):
- QC.Acc = Code Accessibility   : source code MUST be open, public, and in a VCS.
                                   NOT accessibility (a11y/WCAG). NOT accuracy.
- QC.Doc = Documentation        : docs treated as code; README, CONTRIBUTING etc. required.
- QC.Lic = Licensing            : OSI-compliant open-source license required (MIT, Apache…).
- QC.Sec = Security             : SAST tools (bandit) applied; no known vulnerabilities.
- QC.Sty = Code Style           : community style standards followed (flake8, rubocop…).
- QC.Ver = Semantic Versioning  : release tags MUST follow SemVer (e.g. v1.2.0).
- QC.Met = Code Metadata        : citation file required (CITATION.cff or codemeta.json).
- QC.Uni = Unit Testing         : unit tests MUST exist, pass, and reach 70% coverage.

BADGE LEVELS (SQAaaS stable criteria):
- Bronze: QC.Acc, QC.Doc, QC.Lic
- Silver: + QC.Ver, QC.Met
- Gold:   + QC.Sec, QC.Sty, QC.Uni

QC SCORE MEANING — never misinterpret these:
- 100%  = criterion FULLY PASSED (all subcriteria satisfied)
- 0%    = criterion COMPLETELY FAILED (no subcriteria passed) — this is BAD
- 50%   = criterion PARTIALLY passed
- assessment_id is a sequential history index (e.g. 110 = the 110th run),
  it is NOT a score and must never be presented as one.

"""

# Lookup map: tool name → callable (built once at module load, lightweight)
_TOOL_MAP = {t.name: t for t in ALL_TOOLS}

MAX_ITERATIONS  = 8     # max tool-call rounds per question
HISTORY_WINDOW  = 8     # keep last 4 turns (human+AI pairs) to limit token count
TOOL_OUT_LIMIT  = 1500  # max chars of tool output sent to LLM per call


class ProvAgent:
    """
    Stateful conversational agent with multi-turn memory.

    Usage:
        agent = ProvAgent('prov_output.json')
        result = agent.ask("What caused the latest regression?")
        print(result['answer'])
        print(result['tool_calls'])   # list of {tool, input, output}
    """

    def __init__(
        self,
        prov_path:          str,
        model_name:         str   = 'llama3.2',
        base_url:           str   = 'http://localhost:11434',
        provider:           str   = 'ollama',
        api_key:            str   = None,
        prov_output_dir:    str   = './Agent_provenance',
        human_label:        str   = 'User',
        human_role:         str   = 'Developer / Researcher',
        enable_telemetry:   bool  = True,
        telemetry_interval: float = 0.5,
    ):
        # Initialize telemetry state first so __del__ is safe even if __init__ fails early
        self._prov_output_dir     = prov_output_dir
        self._telemetry_dir       = Path(prov_output_dir) / 'telemetry_tracking'
        self._telemetry_json_path = self._telemetry_dir / 'telemetry_provenance.json'
        self._telemetry_observer  = None
        self._telemetry_closed    = True
        self._telemetry_artifacts = None

        load_provenance(prov_path)
        self._prov_path = prov_path
        self._model_name      = model_name
        self._base_url        = base_url
        self._provider        = provider.lower()
        self._api_key         = api_key or os.environ.get('GOOGLE_API_KEY')
        self._llm             = None   # created lazily on first ask()
        self._human_label     = human_label
        self._human_role      = human_role
        self._session_counter = 0
        self.chat_history: list = []
        print(f"[agent] provider={self._provider}  model={model_name}")

        if enable_telemetry:
            # Close any stale process-level observer (e.g. when re-instantiating in web mode)
            if get_active_observer is not None:
                existing = get_active_observer()
                if existing is not None and existing.is_running:
                    try:
                        end_tracking(observer=existing)
                    except Exception:
                        pass

            self._telemetry_dir.mkdir(parents=True, exist_ok=True)
            disk_path = Path(self._prov_output_dir).resolve().anchor or '/'
            self._telemetry_observer = init_tracking(
                interval_seconds=telemetry_interval,
                disk_path=disk_path,
                output_path=self._telemetry_json_path,
            )
            self._telemetry_closed = False

            weak_self = weakref.ref(self)

            def _atexit_close() -> None:
                inst = weak_self()
                if inst is not None:
                    inst.close()

            atexit.register(_atexit_close)

    def _get_llm(self):
        """Return the LLM with tools bound, creating it on first call."""
        if self._llm is None:
            if self._provider == 'google':
                try:
                    from langchain_google_genai import ChatGoogleGenerativeAI
                except ImportError:
                    raise ImportError(
                        "Run: pip install langchain-google-genai"
                    )
                if not self._api_key:
                    raise ValueError(
                        "Google API key required. Set GOOGLE_API_KEY in .env "
                        "or pass --api-key."
                    )
                llm = ChatGoogleGenerativeAI(
                    model       = self._model_name,
                    google_api_key = self._api_key,
                    temperature = 0,
                )
            else:
                import requests as _req
                try:
                    _req.get(f'{self._base_url}/api/tags', timeout=5)
                except Exception:
                    raise ConnectionError(
                        f"Ollama is not reachable at {self._base_url}. "
                        "Start it with: ollama serve"
                    )
                from langchain_ollama import ChatOllama
                llm = ChatOllama(
                    model              = self._model_name,
                    base_url           = self._base_url,
                    reasoning          = True,
                    temperature        = 0.5,
                    num_ctx            = 16384,
                    num_predict        = 4096,
                    keep_alive         = -1,
                    sync_client_kwargs = {'timeout': 600},
                )
            self._llm = llm.bind_tools(ALL_TOOLS)
            #print("---START LLM---")
            #print(self._llm)
            #print("---END LLM---")
        return self._llm

    def ask(self, question: str, on_token=None, prov_export_path: str = None) -> dict:
        """
        Ask one question. Returns dict:
            answer     : str   — final agent answer
            tool_calls : list  — [{tool, input, output}, ...]
            steps      : int   — number of tool calls made
            prov_path  : str   — path to exported W3C PROV-JSON document

        on_token: optional callable(str) — called with each text chunk as
                  the model streams the final answer.  When provided, the
                  terminal sees tokens appear live instead of waiting for
                  the full response.
        """
        llm = self._get_llm()

        # Inject per-question tool hints so small models pick the right tool.
        # Each entry: (trigger_phrases, tool_name)  — first match wins, order matters.
        _TOOL_HINTS = [
            # Most specific patterns first to avoid wrong routing.
            (
                # Subcriteria breakdown for a specific QC criterion
                ('subcriteria', 'sub-criteria', 'breakdown of qc', 'detail for qc'),
                'get_subcriteria_detail',
            ),
            (
                # Per-criterion trend (QC.* names are unambiguous)
                ('trend for qc', 'trend of qc',
                 'qc.acc', 'qc.doc', 'qc.lic', 'qc.sec',
                 'qc.sty', 'qc.ver', 'qc.met', 'qc.uni'),
                'get_qc_trend',
            ),
            (
                # General summary / overview of the whole repo
                ('overall summary', 'general summary', 'give me a summary',
                 'summary of this', 'overview of this', 'overview of the',
                 'summarize this', 'summarise this', 'tell me about this repo',
                 'what is this repository', 'about this repository',
                 'history of this', 'repository history',
                 'overall quality', 'quality history', 'quality overview',
                 'how is this repo', 'how has this repo', 'how did this repo'),
                'get_summary',
            ),
            (
                ('how do i fix', 'how to fix', 'how can i fix', 'how can i improve',
                 'how do i improve', 'how to improve', 'how to pass', 'how do i pass',
                 'fix hint', 'fix hints', 'what should i do to fix',
                 'what do i need to fix', 'recommendations for'),
                'get_fix_hints',
            ),
            (
                ('what failed', 'which tools failed', 'tool failures', 'what tools failed',
                 'tools that failed', 'failing tools', 'what is failing'),
                'get_tool_failures',
            ),
            (
                # Badge-path: what is needed to achieve a badge level
                ('what do i need for', 'what do i need to get',
                 'how to get', 'how to achieve',
                 'path to', 'missing for', 'what is missing for',
                 'how to reach', 'requirements for'),
                'get_badge_path',
            ),
            (
                ('regression', 'regressions', 'badge dropped', 'badge fell',
                 'quality dropped', 'went down'),
                'get_regressions',
            ),
            (
                # Overall quality velocity / direction (not a single criterion)
                ('is quality improving', 'is quality getting', 'quality velocity',
                 'rate of change', 'on track to reach',
                 'which criteria are improving', 'criteria improving',
                 'overall improving', 'overall getting'),
                'get_quality_velocity',
            ),
            (
                # Narrative / timeline of badge history
                ('badge journey', 'story of this project', 'story of the project',
                 'first reach', 'first achieved', 'project journey',
                 'when did this repo', 'when did the project',
                 'how long did it take', 'badge progression', 'badge timeline'),
                'get_badge_journey',
            ),
            (
                # Best sustained period / longest gold streak
                ('at its best', 'best quality', 'best period',
                 'longest gold streak', 'when was this project',
                 'when was the project', 'best sustained'),
                'find_best_period',
            ),
            (
                # All assessments for a specific badge level
                ('all gold badge', 'all silver badge', 'all bronze badge',
                 'show all gold', 'show all silver', 'show all bronze',
                 'gold badge assessments', 'silver badge assessments',
                 'bronze badge assessments'),
                'get_badge_history',
            ),
            (
                # Side-by-side comparison of two assessments
                ('compare the first', 'compare first', 'compare assessment',
                 'compare the last', 'first and last assessment',
                 'compare 2', 'compare two', 'differences between assessment',
                 'between assessment'),
                'compare_assessments',
            ),
        ]
        q_lower = question.lower()
        hint_tool = None
        for triggers, tool_name in _TOOL_HINTS:
            if any(t in q_lower for t in triggers):
                hint_tool = tool_name
                break

        if hint_tool:
            guided_question = (
                f'[TOOL HINT: You MUST call {hint_tool} — do not call any other tool first.]\n'
                + question
            )
        else:
            guided_question = question

        # Trim history to avoid growing context blowing up token count
        prior_history = self.chat_history[-HISTORY_WINDOW:]
        messages = (
            [SystemMessage(content=SYSTEM_PROMPT)]
            + prior_history
            + [HumanMessage(content=guided_question)]
        )

        # ── Provenance: begin AgentSession before executing loop ──────────
        self._session_counter += 1
        set_tracker(None)
        human_actor = add_human_actor(
            label=self._human_label,
            role=self._human_role,
        )
        ai_agent = add_ai_agent(
            label='ProvAgent',
            role='SQA Provenance Analyst',
            framework='langchain',
        )
        add_responsibility(delegate=ai_agent, responsible=human_actor)
        start_session(
            session_label=f'ProvAgent_Session_{self._session_counter}',
            description=f'SQA provenance query: {question[:120]}',
            agent=ai_agent,
            payload_storage_dir=self._prov_output_dir,
            custom_prices={'input_mtok': 0.15, 'output_mtok': 0.60}
        )

        prompt_artifact = log_prompt(
            label='user_prompt',
            user_prompt=guided_question,
            system_prompt=SYSTEM_PROMPT,
            description='User question and system prompt',
            agent=human_actor,
        )
        original_artifact = log_artifact(
            label = 'provenance_file',
            description="Provenance file loaded as background",
            filename=self._prov_path,
        )
        iter0_inputs = [prompt_artifact, original_artifact]
        if prior_history:
            memory_artifact = log_memory_record(
                label='conversation_history',
                description=_serialize_chat_history(prior_history),
                agent=ai_agent,
            )
            iter0_inputs.append(memory_artifact)

        tool_calls_log: list[dict] = []
        response = AIMessage(content='')
        prev_tool_actions: list = []
        prev_tool_outputs: list = []
        final_model_response_artifact = None
        session_ended = False

        try:
            for iteration in range(MAX_ITERATIONS):
                llm_inputs = iter0_inputs if iteration == 0 else prev_tool_outputs
                llm_prev_actions = [] if iteration == 0 else prev_tool_actions

                llm_action = log_start_model_inference(
                    label=f'llm_inference_{iteration}',
                    step_type=LifecycleStep.PLAN,
                    feedback_loop_iteration=iteration,
                    model_id=self._model_name,
                    model_provider=self._provider,
                    inference_config=extract_llm_config(self._llm),
                    agent=ai_agent,
                    inputs=llm_inputs,
                    prev_actions=llm_prev_actions,
                )

                try:
                    if on_token:
                        # Stream chunks; display content live, accumulate for tool detection
                        chunks = []
                        tool_call_seen = False
                        for chunk in track_llm_stream(llm_action, llm.stream(messages)):
                            chunks.append(chunk)
                            if getattr(chunk, 'tool_calls', None):
                                tool_call_seen = True
                            # Only stream text to user when no tool call is being built
                            if not tool_call_seen:
                                chunk_text = _message_text(chunk)
                                if chunk_text:
                                    on_token(chunk_text)
                        # Merge all chunks into one AIMessage
                        response = chunks[0] if chunks else AIMessage(content='')
                        for c in chunks[1:]:
                            try:
                                response = response + c
                            except Exception:
                                # chunk merge failed — carry on with what we have
                                #print("error merging chunks")
                                break

                        #print("---start response----")
                        #print(response)
                        #print("---end response----")

                    else:
                        response = llm.invoke(messages)
                except Exception as exc:
                    err_resp = log_model_response(
                        label=f'model_response_{iteration}_error',
                        response_content=str(exc),
                        finish_reason='error',
                        agent=ai_agent,
                        is_output_from=llm_action,
                    )
                    log_end_action(llm_action, outputs=[err_resp])
                    msg = str(exc)
                    if 'connect' in msg.lower() or 'connection' in msg.lower() or 'refused' in msg.lower():
                        raise ConnectionError(
                            f"Ollama lost connection at {self._base_url} — "
                            "is it still running? Try: ollama serve"
                        ) from exc
                    raise

                messages.append(response)

                #print("---START RESPONSE---")
                #print(response)
                #print("----FORMATTED----")
                #print(extract_llm_response(response))
                #print("---END RESPONSE---")

                # Provider-agnostic extraction of text, thinking, tool calls,
                # finish reason and token usage.
                resp_info = extract_llm_response(response)
                response_text = resp_info.text or ''

                # Prefer structured tool_calls; fall back to parsing text for
                # models that output JSON in their content instead of via the
                # function-calling protocol (e.g. smaller Ollama models).
                tool_calls = list(resp_info.tool_calls)
                if not tool_calls:
                    tool_calls = _extract_text_tool_calls(
                        response_text,
                        known_tools=set(_TOOL_MAP.keys()),
                        hint_tool=hint_tool,
                    )
                    # Filter to known tools only — ignore any hallucinated names
                    tool_calls = [tc for tc in tool_calls if tc['name'] in _TOOL_MAP]

                if not tool_calls:
                    llm_action.step_type = LifecycleStep.RESPOND

                llm_outputs = []
                if resp_info.thinking:
                    rt_art = log_reasoning_trace(
                        label=f'reasoning_trace_{iteration}',
                        reasoning_trace=resp_info.thinking,
                        agent=ai_agent,
                        is_output_from=llm_action,
                    )
                    llm_outputs.append(rt_art)

                model_resp_art = log_model_response(
                    label=f'model_response_{iteration}',
                    response_content=response_text,
                    tools_to_call=[tc.get('name', '') for tc in tool_calls if tc.get('name')],
                    finish_reason=resp_info.finish_reason,
                    agent=ai_agent,
                    is_output_from=llm_action,
                )
                llm_outputs.append(model_resp_art)

                log_end_action(
                    llm_action,
                    outputs=llm_outputs,
                    action_attrs=resp_info.usage,
                )
                final_model_response_artifact = model_resp_art

                if not tool_calls:
                    break   # model is done — final answer ready

                prev_tool_actions = []
                prev_tool_outputs = []

                # Execute each tool call, truncate output to keep tokens low
                for tc in tool_calls:
                    name    = tc.get('name', '')
                    args    = tc.get('args', {})
                    tc_id   = tc.get('id',   '')
                    tool    = _TOOL_MAP.get(name)

                    # Resolve __positional__ placeholder (Format 3 function-call style).
                    # Find the tool's first real parameter name and remap.
                    if args and '__positional__' in args and tool is not None:
                        try:
                            schema_props = tool.args_schema.schema().get('properties', {})
                            first_param  = next(iter(schema_props), None)
                            if first_param:
                                args = {first_param: args['__positional__']}
                        except Exception:
                            args = {}

                    tool_input_art = ToolInput(
                        label=f'{name}_input_{iteration}',
                        description=f'Arguments for tool {name}',
                        arguments=args if isinstance(args, dict) else {'input': args},
                        agent=ai_agent,
                    )
                    tool_action = log_start_tool(
                        label=f'tool_{name}_{iteration}',
                        step_type=LifecycleStep.ACT,
                        feedback_loop_iteration=iteration,
                        tool_name=name,
                        description=f'Invoke SQA provenance tool {name}',
                        agent=ai_agent,
                        inputs=[tool_input_art],
                        prev_actions=[llm_action],
                    )

                    if tool is not None:
                        try:
                            output = tool.invoke(args)
                            tool_status = 'success'
                        except Exception as exc:
                            err_out = ToolOutput(
                                label=f'{name}_output_{iteration}',
                                description=f'Error from tool {name}',
                                result=str(exc),
                                status='error',
                                agent=ai_agent,
                            )
                            log_end_action(tool_action, outputs=[err_out])
                            raise
                    else:
                        output = f"Unknown tool: {name}"
                        tool_status = 'error'

                    out_str = str(output)
                    tool_output_art = ToolOutput(
                        label=f'{name}_output_{iteration}',
                        description=f'Output from tool {name}',
                        result=out_str,
                        status=tool_status,
                        agent=ai_agent,
                    )
                    log_end_action(tool_action, outputs=[tool_output_art])
                    prev_tool_actions.append(tool_action)
                    prev_tool_outputs.append(tool_output_art)

                    tool_calls_log.append({
                        'tool':   name,
                        'input':  args,
                        'output': out_str[:2500] + ('...' if len(out_str) > 2500 else ''),
                    })

                    # Truncate before sending to LLM — reduces next-round token count
                    truncated = out_str[:TOOL_OUT_LIMIT]
                    if len(out_str) > TOOL_OUT_LIMIT:
                        truncated += f'\n[... {len(out_str) - TOOL_OUT_LIMIT} chars omitted]'

                    messages.append(ToolMessage(
                        content      = truncated,
                        tool_call_id = tc_id,
                        name         = name,
                    ))

            # ── Provenance: end AgentSession & export PROV-JSON ───────────
            end_session(
                artifact=final_model_response_artifact,
                output_justification=(
                    f'Answered user question in {len(tool_calls_log)} tool call(s). Tools invoked {[entry.get("tool") for entry in tool_calls_log if "tool" in entry]}'
                ),
            )
            session_ended = True
            target_path = (
                Path(prov_export_path)
                if prov_export_path
                else Path(self._prov_output_dir) / f'agent_prov_session_{self._session_counter}.json'
            )
            target_path.parent.mkdir(parents=True, exist_ok=True)
            exported_path = export_prov_json(target_path, indent=2)
        finally:
            if not session_ended:
                try:
                    end_session(
                        artifact=final_model_response_artifact,
                        output_justification='Session terminated due to an error during execution.',
                    )
                except Exception:
                    pass

        answer = _message_text(response)

        # Persist only Human + final AI messages — strip ToolMessages and
        # intermediate AIMessages that carried tool calls.  This keeps history
        # tokens small and prevents HISTORY_WINDOW filling up in one turn.
        self.chat_history = [
            m for m in messages[1:]
            if isinstance(m, (HumanMessage, AIMessage))
            and not getattr(m, 'tool_calls', None)
        ][-HISTORY_WINDOW:]

        return {
            'answer':     answer,
            'tool_calls': tool_calls_log,
            'steps':      len(tool_calls_log),
            'prov_path':  str(exported_path),
        }

    def reset(self) -> None:
        """Clear conversation history (LLM binding is kept)."""
        self.chat_history = []
        print('[agent] Conversation reset.')

    def close(self) -> dict | None:
        """
        Stop continuous telemetry tracking and export ``telemetry_provenance.json``
        inside ``<prov_output_dir>/telemetry_tracking/``.

        Idempotent — safe to call multiple times (e.g. via ``with``, ``atexit``,
        and ``__del__``).
        """
        if self._telemetry_closed or self._telemetry_observer is None:
            return self._telemetry_artifacts

        self._telemetry_closed = True
        self._telemetry_dir.mkdir(parents=True, exist_ok=True)

        telemetry_prov_path = end_tracking(
            path=self._telemetry_json_path,
            observer=self._telemetry_observer,
            capture_final=True,
        )
        print(f"[telemetry] Exported telemetry provenance to: {telemetry_prov_path}")

        self._telemetry_artifacts = {
            'telemetry_prov_path': str(telemetry_prov_path),
        }
        return self._telemetry_artifacts

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def __del__(self):
        if not getattr(self, '_telemetry_closed', True):
            try:
                self.close()
            except Exception:
                pass