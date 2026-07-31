"""
LOCOMO Benchmark Prompts
========================

Answer generation and judging use the prompts shared by every system in the
comparison, so the only difference between them is the memory pipeline itself:

* ``ANSWER_GENERATION_PROMPT`` runs in a single stage: the full top-k is
  rendered with session dates and answered directly, with no post-retrieval
  pruning or re-answering.
* ``JUDGE_PROMPT`` is scored strictly (``"yes" in output.lower()``); a response
  counts as correct only if it contains the reference answer.

Category mapping (names double as the question-type labels in the per-type
metric tables):
    1 = multi-hop retrieval   (282 questions)
    2 = temporal reasoning    (321 questions)
    3 = open domain knowledge (96 questions)
    4 = single-hop retrieval  (841 questions)
    5 = adversarial           (446 questions)
"""

# ===============================================================================
# CATEGORY NAME MAPPING
# ===============================================================================

CATEGORY_NAMES = {
    1: "multi-hop retrieval",
    2: "temporal reasoning",
    3: "open domain knowledge",
    4: "single-hop retrieval",
    5: "adversarial",
}

# All 1986 questions are evaluated, adversarial included.
CATEGORIES_TO_EVALUATE = [1, 2, 3, 4, 5]

# LOCOMO questions carry no ask date, so the query date is left unset.
DEFAULT_QUERY_DATE = "N/A"


# ===============================================================================
# ANSWER GENERATION PROMPT
# ===============================================================================

# Shared answer generation prompt, used verbatim by every system compared here.
ANSWER_GENERATION_PROMPT = """You are an intelligent dialog bot. You will be shown Related Evidences supporting the User Input, and Recent Dialogs between the user and you. Each evidence item is annotated with a session_date so that you can reason about temporal aspects of the question (such as "last week", "yesterday", or "since May"). The Query date below is the date on which the user is asking the question.

Please read, memorize, and understand the given materials, then generate ONE concise, coherent and helpful response. Provide the answer itself directly, without including any other statements.

Query date: {query_date}

{context}

Question: {question}
"""


# Upper bound on memories handed to the answerer. Non-binding whenever the
# cutoff slice is smaller (top-k 10 in the aligned setup).
ANSWERER_MEMORY_LIMIT = 200


def render_memory_block(search_results: list) -> str:
    """Render retrieved memories in the shared context format: each entry
    becomes ``(session_date=<date>)\\n<text>``, entries joined by a blank line.

    The session date comes from ``metadata.session_date``, which the LOCOMO
    runner attaches at ingestion time. ``created_at`` is deliberately not used
    as a fallback: it records when the benchmark ran, not when the
    conversation happened.
    """
    lines = []
    for result in search_results[:ANSWERER_MEMORY_LIMIT]:
        memory = result.get("memory", "")
        metadata = result.get("metadata") or {}
        date = metadata.get("session_date") or "N/A"
        lines.append(f"(session_date={date})\n{memory}")
    return "\n\n".join(lines)


def get_answer_generation_prompt(
    question: str,
    search_results: list,
    query_date: str = DEFAULT_QUERY_DATE,
) -> str:
    """Build the single-stage answer generation prompt.

    Memories keep their retrieval order, highest score first.
    """
    context = render_memory_block(search_results) if search_results else ""
    return ANSWER_GENERATION_PROMPT.format(
        context=context,
        question=question,
        query_date=query_date,
    )


# ===============================================================================
# ANSWER POST-PROCESSING
# ===============================================================================


def get_answer(ans: str) -> str:
    """Strip leading role/format boilerplate and cut anything after the model
    starts a new turn. Applied identically to every system's raw output."""
    strip_word_list = [
        "\nDialogs:",
        "\n[bot]:",
        "\nAssistant:",
        "\nReview:",
        "\n",
        "[bot]:",
    ]
    cut_word_list = ["\n[human]:", "\nQuestion:", "\nQ:"]

    for strip_word in strip_word_list:
        ans = ans.strip(strip_word)
    for cut_word in cut_word_list:
        if cut_word in ans:
            ans = ans.split(cut_word)[0]
    return ans


# ===============================================================================
# JUDGE PROMPT
# ===============================================================================

# Shared judge prompt, used verbatim by every system compared here.
JUDGE_PROMPT = """I will give you a question, a reference answer, and a response from a model. Please answer [[yes]] if the response contains the reference answer. Otherwise, answer [[no]]. 
If the response is equivalent to the correct answer or contains all the intermediate steps to get the reference answer, you should also answer [[yes]]. If the response only contains a subset of the information required by the answer, answer [[no]]. 

[User Question]
{question}

[The Start of Reference Answer]
{answer}
[The End of Reference Answer]

[The Start of Model's Response]
{response}
[The End of Model's Response]

Is the model response correct? Answer [[yes]] or [[no]] only."""


def get_judge_prompt(question: str, answer: str, response: str) -> str:
    return JUDGE_PROMPT.format(question=question, answer=answer, response=response)


def parse_judgment(raw: str) -> bool:
    """Score the judge output: any "yes" anywhere counts as correct.

    The prompt asks for ``[[yes]]`` / ``[[no]]``, and "no" never contains
    "yes", so the loose check is safe.
    """
    return "yes" in (raw or "").lower()
