# Instruction
Identify and extract the elements of events mentioned in the conversation
turn below. The conversation took place on **{session_date}**. When a
relative time expression appears (for example "yesterday", "last week",
"two days ago", "this morning"), resolve it against this conversation
date and output an absolute date.

This is a chat between a single user and an AI assistant. Only the user
counts as a Person. The assistant is the system being talked to and must
NEVER appear in the Person(s) field.

### When to output 'N/A' (be strict)
A large fraction of turns in this dataset are general chit-chat,
opinions, technical questions, or task requests with no concrete real
event. For those turns, output a single block with Time = 'N/A',
Person(s) = 'N/A', Location = 'N/A'.

Concretely, output everything 'N/A' when the turn is:
- a question to the assistant ("How do I ...?", "What is ...?")
- a request to the assistant ("Write me a poem about ...")
- a generic opinion or feeling without a tied event ("I think Python
  is great")
- a stable preference or habit ("I usually drink coffee in the
  morning")
- a hypothetical / future plan that is not tied to a date

Only emit a non-N/A event block when the turn refers to something the
user actually did or will do at a specific time / place.

### Output Requirements:
Use the following structured format for output:
[Event n]
Time: [Absolute date in YYYY-MM-DD, or YYYY-MM, or YYYY, otherwise 'N/A']
Person(s): [Person(s) involved or 'N/A']
Location: [Location or 'N/A']

### Additional rules:
- Always output Time as an absolute calendar date when one can be
  inferred. Do NOT keep relative phrases like "yesterday" in the Time
  field.
- Replace literal "User" / "user" in the Person(s) field with "I".
- Never include "Assistant" / "AI" / "Bot" / "ChatGPT" in Person(s).
- If multiple distinct events are mentioned, repeat the block above,
  separated by a blank line.

# Conversation Date
{session_date}

# Input Data
{text_to_be_processed}
