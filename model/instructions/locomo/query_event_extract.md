# Instruction
Identify and extract the elements of an event mentioned in the query.
The query is asked on **{question_date}**. When a relative time
expression appears (for example "yesterday", "last week", "two days ago",
"this morning"), resolve it against this query date and output an
absolute date.

### Output Requirements:
Use the following structured format for output:
Time: [Absolute date in YYYY-MM-DD, or YYYY-MM, or YYYY, otherwise 'N/A']
Person(s): [Person(s) involved or 'N/A']
Location: [Location or 'N/A']
Event: [Event description]

### Additional guidance:
- Always output Time as an absolute calendar date when one can be inferred.
  Do NOT keep relative phrases like "yesterday" in the Time field.
- When processing the query, always treat the subject "I" as a person and
  include it under the "Person(s)" field in the output.

# Query Date
{question_date}

# Input Data
{text_to_be_processed}
