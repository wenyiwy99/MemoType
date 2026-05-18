# Instruction
Identify and extract the elements of an event or attribute mentioned in
the query. The query is asked on **{question_date}**.

The query targets a structured personal-knowledge profile (about
people, social relationships, life events, education, profession,
etc.). The query may ask either about a stable attribute (e.g.
occupation, hobby, residence, relationship) or about a concrete event
(e.g. graduation, marriage, a trip).

### Output Requirements:
Use the following structured format for output:
Time: [Absolute date in YYYY-MM-DD, YYYY-MM, YYYY, or 'N/A']
Person(s): [Person(s) involved or 'N/A']
Location: [Location or 'N/A']
Event: [Event or attribute description]

### Additional guidance:
- If the query asks about a stable attribute, leave Time as 'N/A' and
  fill the other fields as precisely as the query allows. The Event
  field should describe the attribute being asked about.
- If the query mentions a named person, put that name in Person(s).
- Never invent dates that are not implied by the query.

### Example 1
Query Date: unknown date
Query: "What is Wang Xiaoming's current occupation?"
Output:
Time: N/A
Person(s): Wang Xiaoming
Location: N/A
Event: current occupation

### Example 2
Query Date: unknown date
Query: "When did Li Ming graduate from Tsinghua?"
Output:
Time: N/A
Person(s): Li Ming
Location: Tsinghua
Event: graduation from Tsinghua

# Query Date
{question_date}

# Input Data
{text_to_be_processed}
