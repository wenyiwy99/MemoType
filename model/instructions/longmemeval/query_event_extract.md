# Instruction
Identify and extract the elements of an event mentioned in the query.
The query is asked on **{question_date}**. When a relative time
expression appears (for example "yesterday", "last week", "two days
ago", "this morning"), resolve it against this query date and output an
absolute date.

### Output Requirements:
Use the following structured format for output:
Time: [Absolute date in YYYY-MM-DD, or YYYY-MM, or YYYY, otherwise 'N/A']
Person(s): [Person(s) involved or 'N/A']
Location: [Location or 'N/A']
Event: [Event description]

### When to output 'N/A' (be strict)
- Time: only fill when the query or relative-time + question date pins
  down a specific date / month / year.
- Person(s): only fill when an actor is named or is clearly the
  speaker ("I"). Never include "Assistant" / "AI" / "Bot" /
  "ChatGPT".
- Location: only fill when an explicit place is mentioned.

### Additional guidance:
- Always output Time as an absolute calendar date when one can be
  inferred.
- When the query is about the speaker themselves, include "I" in the
  Person(s) field.

# Query Date
{question_date}

# Input Data
{text_to_be_processed}
