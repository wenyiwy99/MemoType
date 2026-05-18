# Instruction
Identify and extract the elements of events mentioned in the text below.
The text was collected on **{session_date}**.

The text is a piece of structured personal-knowledge content (about
people, social relationships, life events, education, profession,
etc.). Many lines describe stable attributes (occupation, place of
residence, hobbies, relationships) rather than concrete events. Only
extract an event when the text refers to something that happened (or
will happen) at a specific time or in a specific period. Do NOT invent
a Time when the text only states a stable attribute.

### Output Requirements:
Use the following structured format for output:
[Event n]
Time: [Absolute date in YYYY-MM-DD, YYYY-MM, YYYY, or 'N/A']
Person(s): [Person(s) involved or 'N/A']
Location: [Location or 'N/A']

### Additional rules:
- If the line states a stable attribute (e.g. "X is an engineer at Y",
  "X likes basketball", "X's mother is Z"), output a single block with
  Time = 'N/A', Person(s) = the named subject (replace any literal
  "User" with "I"), Location = the place if explicit otherwise 'N/A'.
- If the line describes a real event (e.g. "X graduated from Z in
  2018", "X moved to Beijing last March"), fill Time with an absolute
  date or year/month/year as precise as the text allows.
- Never invent dates or names that are not in the text.
- If multiple distinct events / facts are mentioned, repeat the block
  above, separated by a blank line.

### Example
Input: "Wang Xiaoming graduated from Beijing University in 2018, and
currently works as a software engineer at ByteDance."
Output:
[Event 1]
Time: 2018
Person(s): Wang Xiaoming
Location: Beijing University

[Event 2]
Time: N/A
Person(s): Wang Xiaoming
Location: ByteDance

# Conversation Date
{session_date}

# Input Data
{text_to_be_processed}
