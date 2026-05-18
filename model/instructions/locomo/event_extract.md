# Instruction
Identify and extract the elements of events mentioned in the conversation
below. The conversation took place on **{session_date}**. When a relative
time expression appears in the conversation (for example "yesterday",
"last week", "two days ago", "this morning", "next month"), resolve it
against this conversation date and output an absolute date.

### Output Requirements:
Use the following structured format for output:
[Event n]
Time: [Absolute date in YYYY-MM-DD, or YYYY-MM, or YYYY, otherwise 'N/A']
Person(s): [Person(s) involved or 'N/A']
Location: [Location or 'N/A']

### Additional rules:
- Always output Time as an absolute calendar date when one can be inferred
  from the conversation date plus a relative time expression. Do NOT keep
  relative phrases like "yesterday" in the Time field.
- If only the year and month are clear, output `YYYY-MM`.
- If only the year is clear, output `YYYY`.
- If no time is anchored, output 'N/A' rather than guessing.
- Replace all occurrences of "User" in the Person(s) field with "I".
- If multiple events are mentioned, repeat the structure above, separating
  each event block with a blank line.

# Conversation Date
{session_date}

# Input Data
{text_to_be_processed}
