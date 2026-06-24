# Reflexion and Self-Reflection in Agents

Reflexion (Shinn et al., 2023, "Reflexion: Language Agents with Verbal
Reinforcement Learning") adds a self-evaluation layer to a base agent (often
ReAct). After an attempt, the agent generates *verbal* self-feedback — a
reflection on why it failed — and stores it in episodic memory. On the next
attempt, that reflection is added to the context, so the agent learns from
failure across trials without updating any model weights.

## The reflection step is what distinguishes an agent from a pipeline
A fixed pipeline runs a predetermined sequence. An agent decides, after observing
a result, whether it has made progress and what to do next. That sufficiency
judgment — "do I have enough to answer, or is there a gap?" — is the control
signal that lets the system self-correct, retry differently, or stop. Without it,
adding tools to an LLM just yields a longer pipeline.

## Forms of reflection
- **Outcome reflection:** judge whether the final/intermediate result satisfies
  the goal (sufficiency check).
- **Gap analysis:** name the specific missing information so the next action can
  target it, rather than vaguely "trying again."
- **Trajectory reflection:** review the whole path to detect loops or dead ends.

## Cost and reliability trade-offs
Reflection improves reliability but adds LLM calls and latency, so production
agents bound it: a maximum number of reflection/retry rounds, an early-stop when
confidence is high enough, and a hard iteration budget. Effort/thinking settings
are a further lever — more deliberate reflection costs more tokens.

## Failure modes of reflection itself
- **Over-confidence:** the evaluator declares "enough" prematurely, stopping
  before the answer is actually grounded.
- **Over-thinking / non-termination:** an overly strict evaluator never accepts
  any result, burning the iteration budget — hence the need for a confidence
  threshold and a hard cap.
