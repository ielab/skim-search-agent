"""GainRank's input side, without the model: front matter removal, the read list from the
episode context, and the reasoning a reasoning parser split off (Qwen3.5) coming back."""
from agent_search.agent.backbone import openai_chat
from agent_search.retrievers.rerankers.gainrank import clean, read_state
from agent_search.training.history import QueryContext


def test_clean_drops_front_matter_after_the_title_line():
    text = "Syros Film School\n---\ntitle: Syros Film School\ndate: 2017-10-03\n---\nIt's a done deal."
    assert clean(text) == "Syros Film School\nIt's a done deal."


def test_clean_without_a_title_keeps_the_first_body_line_as_the_title():
    assert clean("---\ndate: 2017\n---\nFirst line\nmore") == "First line\nmore"


def test_clean_leaves_plain_text_alone():
    assert clean("Title\nbody") == "Title\nbody"


def test_read_state_lists_each_opened_document_once_in_order():
    ctx = QueryContext(question="q", text_of=lambda d: None)
    ctx.interactions = [{"query": "a", "visits": [("1", "T1\n---\nx: y\n---\nb1", "r1")]},
                        {"query": "b", "visits": [("2", "T2\nb2", ""), ("1", "T1\nb1", "again")]}]
    assert read_state(ctx) == [("1", "T1\nb1", "r1"), ("2", "T2\nb2", "")]


def test_split_off_reasoning_becomes_the_turns_reasoning():
    openai_chat.LAST_REASONING.set("I need the founding year.")
    ctx = QueryContext(question="q", text_of=lambda d: None)
    ctx.note(openai_chat.with_reasoning('<tool_call>{"name": "search"}</tool_call>'))
    assert ctx.current_reasoning == "I need the founding year."


def test_an_inline_think_block_wins_over_the_split_off_reasoning():
    openai_chat.LAST_REASONING.set("other")
    assert openai_chat.with_reasoning("<think>own</think> x") == "<think>own</think> x"
    openai_chat.LAST_REASONING.set("")
    assert openai_chat.with_reasoning("plain") == "plain"
