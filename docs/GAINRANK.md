# GainRank

GainRank is a reranker for search agents. It is Qwen3-Reranker-0.6B fine-tuned to score a candidate by its
marginal gain: how much the candidate adds toward the main question on top of what the agent has already
read. A plain reranker reads the query and the document only, so a document scores the same every time;
GainRank also reads the agent's state, so a document the agent has read, or whose content it already knows,
drops. This page covers how it plugs into the library and how to run the experiment files of the paper.
The training code and the teacher labels are in [ielab/GainRank](https://github.com/ielab/GainRank).

## Models

Seven checkpoints on the Hugging Face Hub. The `main` branch is the checkpoint at the end of the single
training epoch; a `best` branch holds the checkpoint with the best validation nDCG@3.

| model | the input holds | target |
|---|---|---|
| `ielabgroup/GainRank-0.6B-V1-gain` | the current search | gain |
| `ielabgroup/GainRank-0.6B-V2-gain` | + the main question | gain |
| `ielabgroup/GainRank-0.6B-V3-gain` | + the agent's current reasoning | gain |
| `ielabgroup/GainRank-0.6B-V4-gain` | + the documents already read (title and the reasoning right after reading each), no current reasoning | gain |
| `ielabgroup/GainRank-0.6B-V5-gain` | the main question, the documents already read, the current reasoning and the current search | gain |
| `ielabgroup/GainRank-0.6B-V5-relevant` | as V5 | relevant |
| `ielabgroup/GainRank-0.6B-V5-covered` | as V5 | covered |

V5-gain is the main model and the default. Each checkpoint ships its own `student.py` (the input builder used
in training) and `student.json` (its version, target and Instruct).

## In the library

- `agent_search/retrievers/rerankers/gainrank.py`: `retrieval.rerank_method: gainrank`, with
  `retrieval.rerank_model:` a repo id above or a local copy of one. Each search scores the first stage's pool
  pointwise: the input is the agent state plus one candidate, built by the checkpoint's own `student.py`, so it
  matches training token for token. The score is logit("yes") - logit("no") at the last position.
- The agent state comes from the episode context (`agent_search.training.history.CURRENT`), which the loop and
  Responses drivers set: the main question, the reasoning of the turn that issued the search, the documents the
  agent opened earlier with the reasoning written right after each, and the search itself.
- BrowseComp-Plus documents open with YAML front matter; the training text reads `title\nbody`. `clean()` drops
  the front matter from candidates and read documents before scoring.
- A model served with a reasoning parser (Qwen3.5 under vLLM) has its thinking moved out of the reply.
  `agent_search/agent/backbone/openai_chat.py` keeps it in `LAST_REASONING`, and the loop puts it back into the
  episode context only, so GainRank sees it and the agent's own view does not change.
- `retrieval.rerank_batch_size` sets the candidates per forward pass (20). A batch that runs out of GPU memory is
  split in half and retried, and cuDNN attention is turned off (it fails on some long inputs; the other kernels
  compute the same scores).
- `tests/test_gainrank.py` covers front matter removal, the read list and the reasoning side channel.

## Run one cell

Install, stage BrowseComp-Plus, download the checkpoints and build the first stage's index as in
[BASELINES.md](BASELINES.md) ("Run one", steps 1 to 4), serve the agent (step 5), then:

```bash
F=configs/gainrank/table1_gainrank_versions/gainrank_v5.yaml
skimsearchagent validate $F
skimsearchagent run $F model.backend=api model.api_base=http://127.0.0.1:8000/v1
```

The agent, the retriever and the reranker can share one GPU when it has room for the agent's 131,072-token
window next to them. On an 80 GB card, serve the agent on its own GPU and run the cell on a second one. Long
runs split into shards and are judged as in BASELINES.md (steps 6 and 7).

## Experiment files

`configs/gainrank/` holds the experiment file of every cell in the paper, one folder per table:

| folder | what |
|---|---|
| `table1_gainrank_versions/` | Tongyi, Qwen3-Embedding-0.6B pool of 100: no reranker, Qwen3-Reranker-0.6B, the seven GainRank models, and `zero_shot_full_input` |
| `table2_first_stage_retrievers/<retriever>/` | Tongyi over BM25, SPLADE++, ColBERTv2, Qwen3-Embedding-0.6B, LRAT-0.6B, AgentIR-4B, ITER-0.6B and ITER-4B, each with no reranker, Qwen3-Reranker-0.6B and GainRank (bge-reranker-v2-m3 and monoT5-3B on the four main retrievers) |
| `table3_agents/<agent>/` | Qwen3-Embedding-0.6B pool, six agents (Tongyi, gpt-oss-20b and 120b, Qwen3.5-4B, 9B and 27B): no reranker, Qwen3-Reranker-0.6B and GainRank |
| `table4_infoseek/`, `table5_infoseek_agents/`, `table6_infoseek_gainrank_versions/` | the same on InfoSeek-Eval (300 questions, wiki-25-512) |

Notes:

- `zero_shot_full_input` is the base Qwen3-Reranker-0.6B, not fine-tuned, prompted exactly as GainRank V5-gain.
  Its `rerank_model` is a local folder holding Qwen/Qwen3-Reranker-0.6B's files plus `student.py` and
  `student.json` copied from `ielabgroup/GainRank-0.6B-V5-gain`.
- The gpt-oss files run through the Responses API (`model.driver: responses`); the Qwen3.5 files serve the model
  with a reasoning parser. Each file's `env.VLLM_ARGS` holds the extra `vllm serve` flags.
- The InfoSeek dense files set `dense_index: null`: build the wiki-25-512 index of each dense model first. On
  InfoSeek, ITER-0.6B is the released `ielabgroup/ITER-Qwen3-Embedding-0.6B`; the paper ran the checkpoint the
  ITER paper's wiki index was built with, which differs from it by at most 5e-4 per weight.
