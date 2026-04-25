"""Oracle adapters conforming to the dual_oracle.Oracle protocol.

Active topology (paper-grade):
- gemini_vertex (PRIMARY):   Gemini 3 Pro Preview via Vertex AI
- openai_oracle (SECONDARY): GPT-4o via OpenAI direct
- claude_oracle (JUDGE):     Claude Sonnet 4.6 via Anthropic direct

Rationale: full cross-family independence (Google / OpenAI / Anthropic).
GPT-4o's density advantage prevents verbosity leakage into the student.
Sonnet's semantic-creativity edge + low price makes it the right judge.

Utilities:
- embedder:    all-MiniLM-L6-v2 local for consensus cosine (no API cost).
- mock_oracle: deterministic fixture for dry-run plumbing tests.
"""
