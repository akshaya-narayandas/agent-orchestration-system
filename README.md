# Agent Orchestration System

In-process multi-agent task orchestration in pure Python: capability-based
routing to the least-loaded agent, schema-validated tool calls, retries with
exponential backoff, per-attempt timeouts, an explicit task state machine,
and a structured execution trace.

## What it does

- **Agents register with capabilities.** Each agent has an id, a name, a set
  of capability strings (e.g. `"summarise"`, `"calculate"`), and a handler
  callable. Duplicate ids are rejected; an empty capability set is allowed
  but such an agent is never routed to.
- **A router matches tasks to agents.** For a task's required capability,
  the orchestrator picks the least-loaded capable agent (fewest active
  tasks, then fewest tasks ever assigned, then earliest registration), so
  routing decisions are deterministic. If no agent is capable, the task is
  marked `FAILED` with a clear error instead of raising into batch runs.
- **Tools declare argument schemas.** Each tool argument has a type
  (`str`, `int`, `float`, `bool`, `list`, or `dict`), a required/optional
  flag, and an optional default. Every call is validated *before* the tool
  runs: missing required arguments, wrong types, unexpected arguments, and
  unknown tool names are rejected with clear errors. (`bool` is not
  accepted where `int` is declared, even though Python subclasses it;
  `int` is accepted where `float` is declared.)
- **Execution has retries, backoff, and timeouts.** A task gets
  `1 + max_retries` attempts, sleeping `base * 2**(attempt-1)` between
  attempts. An attempt that runs longer than the task's `timeout_seconds`
  (measured with the orchestrator's clock) is treated as timed out and its
  late result discarded; a handler raising `TimeoutError` is handled the
  same way.
- **Tasks follow a state machine.**
  `PENDING -> RUNNING -> SUCCEEDED / FAILED / TIMED_OUT`, with
  `RUNNING -> RETRYING -> RUNNING` for further attempts and
  `PENDING -> FAILED` when no agent is capable. Illegal transitions raise
  `IllegalTransitionError`.
- **Everything is traced.** Submissions, routing decisions, attempt
  starts/failures/timeouts, retry scheduling, and final outcomes are
  recorded as ordered, timestamped events that can be inspected
  programmatically or printed as text.
- **Deterministic timing.** The clock and sleeper are injectable, so tests
  (and the demo) use a fake/simulated clock and never actually sleep.

## Architecture

```mermaid
flowchart TD
    Caller["Caller submits Task<br/>(required capability, payload,<br/>max retries, timeout)"]
    Orch["Orchestrator"]
    Router{"Router: least-loaded<br/>agent with capability?"}
    Agents["AgentRegistry<br/>(agents + capabilities)"]
    Handler["Agent handler<br/>(plain Python callable)"]
    Tools["ToolRegistry<br/>(schema-validated calls)"]
    State["Task state machine<br/>PENDING / RUNNING / RETRYING<br/>SUCCEEDED / FAILED / TIMED_OUT"]
    Trace["ExecutionTrace<br/>(ordered events)"]

    Caller --> Orch
    Orch --> Router
    Agents --> Router
    Router -->|capable agent found| Handler
    Router -->|none capable| State
    Handler -->|validated tool calls| Tools
    Handler -->|result / exception / timeout| Orch
    Orch -->|retry with exponential backoff| Handler
    Orch --> State
    Orch --> Trace
```

## How to run

Requires Python 3.11+. No dependencies — standard library only.

Run the demo (sample agents/tools, see below):

```bash
python -m agent_orchestration.demo
```

Run the tests (54 tests):

```bash
python -m unittest discover -s tests -v
```

## Example usage

```python
from agent_orchestration import AgentRegistry, ArgumentSpec, Orchestrator, Task, ToolRegistry

tools = ToolRegistry()
tools.register("double", "Double a number.", lambda n: n * 2,
               schema={"n": ArgumentSpec(int)})

agents = AgentRegistry()
agents.register("calc-1", "Calculator", {"calculate"},
                lambda task, tools: tools.call("double", n=task.payload["n"]))

orchestrator = Orchestrator(agents=agents, tools=tools)
task = orchestrator.execute(Task(
    task_id="t1", title="Double 21", required_capability="calculate",
    payload={"n": 21}, max_retries=2, timeout_seconds=5.0,
))
print(task.state.value, task.result, task.assigned_agent_id)
# SUCCEEDED 42 calc-1
```

## Demo output

The demo runs a labelled **sample scenario**: a sample summariser agent, a
sample calculator agent, and a sample research agent (which simulates one
transient failure and succeeds on retry), plus one task no sample agent can
handle. The sample agents are plain Python functions — not LLM agents — and
the sample tools work on tiny in-memory data. The demo injects a simulated
clock/sleeper, so the 0.500s backoff appears in the trace without the demo
actually waiting. Real captured output of
`python -m agent_orchestration.demo`:

```text
Agent Orchestration System - sample demo
============================================================
Sample agents (plain Python functions, not LLM agents):
  - sample-summariser: Sample Summariser Agent [capabilities: summarise]
  - sample-calculator: Sample Calculator Agent [capabilities: calculate]
  - sample-researcher: Sample Research Agent (fails once, then succeeds) [capabilities: search]
Sample tools (arguments validated against declared schemas):
  - sample_calculator(operation: str (required), a: float (required), b: float (required)) - Sample tool: add or multiply two numbers.
  - sample_search(query: str (required), limit: int (optional)) - Sample tool: substring search over a tiny made-up corpus.
  - sample_word_count(text: str (required)) - Sample tool: count whitespace-separated words in text.

Running sample tasks...
------------------------------------------------------------
sample-task-1: capability='summarise' routed to sample-summariser -> SUCCEEDED (attempts: 1)
    result: Capability based routing sends each task to an ... (21 words in sample input)
sample-task-2: capability='calculate' routed to sample-calculator -> SUCCEEDED (attempts: 1)
    result: 42
sample-task-3: capability='search' routed to sample-researcher -> SUCCEEDED (attempts: 2)
    result: ['sample note: exponential backoff spaces out retries', 'sample note: capability routing matches tasks to agents']
sample-task-4: capability='translate' routed to no capable agent -> FAILED (attempts: 0)
    error:  no agent can handle capability 'translate' (task 'sample-task-4')

Sample scenario summary
------------------------------------------------------------
tasks run:      4
succeeded:      3
failed:         1
timed out:      0
total attempts: 4 (retries: 1)

Execution trace (simulated clock, so backoff did not really wait)
------------------------------------------------------------
#01 [+  0.000s] task_submitted     task=sample-task-1 - 'Summarise a sample paragraph' requires capability 'summarise' (max attempts: 1)
#02 [+  0.010s] agent_selected     task=sample-task-1 agent=sample-summariser - routed to 'Sample Summariser Agent' (least loaded of 1 capable agent(s))
#03 [+  0.020s] attempt_started    task=sample-task-1 agent=sample-summariser - attempt 1 of 1
#04 [+  0.040s] task_succeeded     task=sample-task-1 agent=sample-summariser duration=0.010s - succeeded on attempt 1
#05 [+  0.050s] task_submitted     task=sample-task-2 - 'Multiply two sample numbers' requires capability 'calculate' (max attempts: 1)
#06 [+  0.060s] agent_selected     task=sample-task-2 agent=sample-calculator - routed to 'Sample Calculator Agent' (least loaded of 1 capable agent(s))
#07 [+  0.070s] attempt_started    task=sample-task-2 agent=sample-calculator - attempt 1 of 1
#08 [+  0.090s] task_succeeded     task=sample-task-2 agent=sample-calculator duration=0.010s - succeeded on attempt 1
#09 [+  0.100s] task_submitted     task=sample-task-3 - 'Search the sample corpus (fails once, retries)' requires capability 'search' (max attempts: 3)
#10 [+  0.110s] agent_selected     task=sample-task-3 agent=sample-researcher - routed to 'Sample Research Agent (fails once, then succeeds)' (least loaded of 1 capable agent(s))
#11 [+  0.120s] attempt_started    task=sample-task-3 agent=sample-researcher - attempt 1 of 3
#12 [+  0.140s] attempt_failed     task=sample-task-3 agent=sample-researcher duration=0.010s - ConnectionError: simulated transient sample search failure
#13 [+  0.150s] retry_scheduled    task=sample-task-3 agent=sample-researcher - retrying after 0.500s backoff
#14 [+  0.660s] attempt_started    task=sample-task-3 agent=sample-researcher - attempt 2 of 3
#15 [+  0.680s] task_succeeded     task=sample-task-3 agent=sample-researcher duration=0.010s - succeeded on attempt 2
#16 [+  0.690s] task_submitted     task=sample-task-4 - 'Translate text (no sample agent can do this)' requires capability 'translate' (max attempts: 1)
#17 [+  0.700s] routing_failed     task=sample-task-4 - no agent can handle capability 'translate' (task 'sample-task-4')
```

In this included sample scenario: 4 tasks ran, 3 succeeded, 1 failed (no
capable sample agent), 0 timed out, across 4 total attempts with 1 retry.

## Project layout

```text
agent_orchestration/
    __init__.py       public API re-exports
    agents.py         Agent + AgentRegistry (capabilities, load counters)
    tools.py          Tool + ToolRegistry (argument schemas, validation)
    tasks.py          Task + TaskState state machine
    orchestrator.py   least-loaded router, retries/backoff/timeouts
    trace.py          ExecutionTrace (ordered structured events)
    demo.py           labelled sample agents/tools + sample scenario
tests/
    test_agents_and_tools.py
    test_tasks_and_trace.py
    test_orchestrator.py
```

## Limitations

- **In-process only.** Agents are Python callables in the same process;
  there is no distribution, networking, persistence, or queueing. Tasks run
  sequentially via `execute` / `execute_many` — there is no concurrency,
  so "least loaded" mainly balances assigned-task counts across runs.
- **Timeouts are cooperative.** An attempt's duration is checked against
  the timeout after the handler returns (or when it raises
  `TimeoutError`); a handler that blocks forever will block the
  orchestrator, because in-process code cannot be pre-empted safely.
- **Sample agents are not real LLM agents.** The demo's summariser,
  calculator, and research agents are deterministic sample functions over
  made-up sample data, included only to exercise routing, tool validation,
  and retries.
- **No persistence or recovery.** Task state and traces live in memory and
  are lost when the process exits.
- **Simple schemas.** Tool argument types are limited to `str`, `int`,
  `float`, `bool`, `list`, and `dict`, with no nested validation of list
  or dict contents.
- This is a learning/portfolio project, not a production orchestration
  framework.

## License

MIT — see [LICENSE](LICENSE).
