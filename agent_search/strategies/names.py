"""Friendly strategy names on the command line and in experiment files.

A friendly name (`sieve_bm25`, `search_visit`, `dci`, ...) maps to the registered retriever that
runs it: `agent_<condition>` for an agent, the retriever itself for a floor. The document
strategies run under the library's default prompt (task `research`, `strategies/defaults.py`);
the paper's conditions (`research_snip`, `research_bm25`, ... in `strategies/paper.py`) keep the
paper's prompt and are selectable by their own names. Every condition in
`agent_search.strategies.conditions` is also selectable by its own name, and any registered
retriever by its registered name. `DENSE_STRATEGIES` lists the names that need a dense embedding
cache (the launcher builds it first). `DEFAULT_STRATEGY` is what runs when none is named.
"""
from __future__ import annotations

STRATEGIES: dict[str, str] = {
    # conventional baselines
    "search_visit": "agent_search_visit",
    "search_visit_dense": "agent_search_visit_dense",
    "search_visit_hybrid": "agent_search_visit_hybrid",
    "search_visit_reranked": "agent_search_visit_reranked",
    "autoread": "agent_autoread",
    "autoread_dense": "agent_autoread_dense",
    "dci": "agent_dci",
    "bounded_dci": "agent_bounded_dci",
    "search_fetch": "agent_search_fetch",
    "search_fetch_dense": "agent_search_fetch_dense",
    "search_fetch_hybrid": "agent_search_fetch_hybrid",
    # Sieve family (the paper's method)
    "sieve": "agent_sieve",
    "sieve_bm25": "agent_sieve_bm25",
    "sieve_dense": "agent_sieve_dense",
    "sieve_nosnip": "agent_sieve_nosnip",
    # structured-retrieval control
    "indri": "agent_indri",
    # multi-agent teams (agent_search/procedures)
    "plan_and_search": "agent_plan_and_search",
    "plan_and_search_visit": "agent_plan_and_search_visit",
    # ITER's strategy: de-duplicated search + get_document (BM25 or the run's dense model)
    "dedup_bm25": "agent_research_dedup_bm25",
    "dedup_dense": "agent_research_dedup_dense",
    # the same tools without the de-duplication: ITER's own evaluation setting (Table 1)
    "iter_bm25": "agent_research_iter_bm25",
    "iter_dense": "agent_research_iter_dense",
    "iter_dense_qwen": "agent_research_iter_dense_qwen",
    "iter_dense_strong": "agent_research_iter_dense_strong",
    # ITER's tools with a reranked listing: the dense pool reordered by RERANK_METHOD
    "iter_reranked": "agent_research_iter_reranked",
    "iter_reranked_qwen": "agent_research_iter_reranked_qwen",
    "iter_reranked_strong": "agent_research_iter_reranked_strong",
    # ITER's tools with a learned index behind `search`: SPLADE (sparse) and ColBERT (late interaction)
    "iter_splade": "agent_research_iter_splade",
    "iter_colbert": "agent_research_iter_colbert",
    "iter_diffretriever": "agent_research_iter_diffretriever",
    # OpenResearcher's own interface: gpt-oss's browser tools and the model's prompt
    "browser_dense": "agent_research_openresearcher_dense",
    "browser_bm25": "agent_research_openresearcher_bm25",
    # OpenSeeker's own interface: a batched search, a visit that reads for a goal, the model's prompt
    "queries_visit_dense": "agent_research_openseeker_dense",
    "queries_visit_bm25": "agent_research_openseeker_bm25",
    # QUEST's own interface: one search tool that returns long passages, the model's prompt
    "passages_dense": "agent_research_quest_dense",
    "passages_bm25": "agent_research_quest_bm25",
    # MiroThinker's own interface: MiroFlow's search and read-by-a-model tools, the model's prompt
    "google_scrape_dense": "agent_research_mirothinker_dense",
    "google_scrape_bm25": "agent_research_mirothinker_bm25",
    # code-localization arm (SWE-bench-style repositories; dataset=code_fixture, swebench_*)
    "codefix": "agent_codefix",
    "codefix_grep": "agent_codefix_grep",
    "codefix_patch": "agent_codefix_patch",
    # retrieval-only floors (no agent loop)
    "bm25": "bm25_pyserini",
    "hybrid": "hybrid",
    "reranked": "reranked",
}

#: Strategies that need a pre-built dense embedding cache (``skimsearchagent-build-indexes
#: --retriever dense``) before they can run.
DENSE_STRATEGIES = frozenset({
    "search_visit_dense", "search_visit_hybrid", "autoread_dense", "autoread_hybrid", "search_fetch_dense",
    "search_fetch_dense_plain", "search_fetch_hybrid", "sieve", "sieve_dense", "sieve_nosnip",
    "sieve_visit_fused", "sieve_visit_dense", "dedup_dense", "iter_dense", "iter_dense_qwen", "iter_dense_strong", "iter_reranked", "iter_reranked_qwen", "iter_reranked_strong", "rag_dense", "rag_hybrid", "hybrid", "dense",
    "browser_dense", "queries_visit_dense", "passages_dense", "google_scrape_dense",
})

DEFAULT_STRATEGY = "sieve_bm25"


def resolve_strategy(name: str) -> str:
    """Friendly name, condition name or raw retriever name -> the registered retriever name."""
    if name in STRATEGIES:
        return STRATEGIES[name]
    from agent_search.strategies.conditions import CONDITIONS
    cond = CONDITIONS.get(name)
    if cond is not None:
        if cond.strategy.retriever:
            return cond.strategy.retriever
        return f"agent_{name}"
    return name


def condition_of(retriever_name: str) -> str | None:
    """``agent_<condition>`` -> ``condition``; ``None`` for retrieval-only names."""
    if retriever_name.startswith("agent_"):
        return retriever_name[len("agent_"):]
    return None


__all__ = ["STRATEGIES", "DENSE_STRATEGIES", "DEFAULT_STRATEGY", "resolve_strategy", "condition_of"]
