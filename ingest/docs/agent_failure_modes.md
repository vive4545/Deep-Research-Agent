# Where LLM-Based Agents Fail

A catalogue of the common failure modes of tool-using LLM agents, independent of
the specific control-loop architecture. Understanding these is the difference
between "I used an agent framework" and "I understand agent engineering."

## Reasoning / control failures
- **Infinite loops & non-termination:** the agent repeats actions without
  progress. Mitigation: hard iteration budget, loop detection, early stopping.
- **Premature stopping:** the agent concludes it is done before the answer is
  grounded. Mitigation: an explicit, strict sufficiency check with a confidence
  threshold.
- **Goal drift:** over a long run the agent loses track of the original
  objective. Mitigation: keep the question/sub-goals in persistent memory and
  re-anchor each step.

## Grounding / output failures
- **Hallucinated citations:** the agent cites sources that don't exist or don't
  support the claim. Mitigation: only allow citation of sources actually returned
  by tools; constrain the synthesizer to a provided source list.
- **Context overflow:** accumulated tool outputs blow the context window.
  Mitigation: truncate/chunk tool results, summarize findings into memory rather
  than carrying raw text.
- **Conflicting evidence handled poorly:** the agent silently picks one side.
  Mitigation: instruct synthesis to surface disagreement explicitly.

## Cost / reliability failures
- **Cost blowup:** unbounded loops or high token usage per step make runs
  expensive. Mitigation: iteration budgets, prompt caching of stable system
  prompts, cheaper models or lower effort for sub-tasks, structured (short)
  intermediate outputs.
- **Non-determinism:** the same question yields different trajectories. This is
  why agents need an **evaluation harness** — you cannot ship a non-deterministic
  system on vibes; you measure reliability against fixed expectations.

## Tool failures
- **Bad tool routing:** the agent picks the wrong tool for the sub-goal.
  Mitigation: precise tool descriptions that say *when* to use each tool.
- **Silent tool errors:** a tool returns an error blob the agent treats as data.
  Mitigation: explicit error flags on tool results and a reflector that notices.
