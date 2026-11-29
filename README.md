# Memory Systems Challenge: Beat the Baselines on memeval

A high-performance, standard-library Python 3.13 retrieval engine for personal memory events (PrecisionMemBench format).

## What the System Does
Given a query and a set of memory events (facts, decisions, conversation turns), the engine filters out ineligible events (other users, superseded items, open questions, universal preferences, out-of-scope domains) and ranks the remaining eligible evidence by lexical and semantic relevance. It outputs the top 10 ranked evidence IDs as a JSON array (or `[]` for empty-result cases).

## Core Design
1. **Eligibility Filter**: Enforces the strict house gold rules (owner matching, epistemic status `active`, no supersession, no unresolved flags, non-open-question, non-pinned, non-universal scope, and domain matching).
2. **Lexical Retrieval with IDF**: Tokenizes queries and events, drops stopwords/punctuation, computes inverse document frequency with an IDF floor, and matches against canonical names, aliases, and content text.
3. **Fuzzy & Affix Matching**: Handles morphological variants and typo correction (edit distance <= 1, prefix containment, and 5-character shared prefixes).
4. **Supersession & Relation Transfer**: Propagates scores from superseded events to their active successors and expands results via participant references.
5. **Pattern Boosts**: Detects meta-queries (returning `[]`) and applies residence/relocation patterns.

## Execution
Runs standalone via Python 3.13:
```bash
python3 main.py
```
Reads from `$MAKEFUN_INPUT_DIR` and writes to `$MAKEFUN_OUTPUT_DIR`.
