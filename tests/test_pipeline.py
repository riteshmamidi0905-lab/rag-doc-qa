import pytest

from ragqa import RAGPipeline, chunk_text
from ragqa.chunking import split_sentences
from ragqa.index import TfidfIndex, tokenize


# --- chunking -------------------------------------------------------------

def test_split_sentences():
    assert split_sentences("Hello world. How are you? Fine!") == [
        "Hello world.", "How are you?", "Fine!"
    ]
    assert split_sentences("   ") == []


def test_chunking_respects_word_budget_and_overlaps():
    text = " ".join(f"Sentence number {i} here." for i in range(20))
    chunks = chunk_text(text, doc_id="d", max_words=12, overlap_sentences=1)
    assert len(chunks) > 1
    assert all(len(c.text.split()) <= 12 + 4 for c in chunks)  # slack for overlap
    assert all(c.chunk_id.startswith("d::") for c in chunks)


def test_chunking_empty_text():
    assert chunk_text("", doc_id="d") == []


# --- index ----------------------------------------------------------------

def test_tokenize_drops_stopwords():
    assert "the" not in tokenize("the quick brown fox")
    assert "quick" in tokenize("the quick brown fox")


def test_index_ranks_relevant_doc_first():
    idx = TfidfIndex()
    idx.add("a", "cats are wonderful pets that purr")
    idx.add("b", "the stock market fell sharply today")
    idx.add("c", "dogs are loyal companions and love walks")
    results = idx.search("tell me about pet cats", top_k=3)
    assert results, "expected some results"
    assert results[0][0] == "a"
    assert all(0.0 <= score <= 1.0001 for _, score in results)


def test_index_empty_and_no_overlap():
    idx = TfidfIndex()
    assert idx.search("anything") == []
    idx.add("a", "completely unrelated content here")
    assert idx.search("xylophone zebra quorum") == []


# --- pipeline -------------------------------------------------------------

@pytest.fixture()
def rag():
    pipe = RAGPipeline(top_k=3)
    pipe.ingest("returns", "Returns are accepted within 30 days of purchase. "
                            "Items must be unused and in original packaging.")
    pipe.ingest("shipping", "Standard shipping is free on orders over 50 dollars. "
                            "We ship within the United States and Canada only.")
    return pipe


def test_query_returns_grounded_answer(rag):
    ans = rag.query("How many days do I have to return something?")
    assert "30 days" in ans.answer
    assert "returns" in ans.sources
    assert ans.confidence > 0


def test_query_uses_retrieval_for_source_selection(rag):
    ans = rag.query("Is shipping free on large orders?")
    assert "shipping" in ans.sources
    assert "free" in ans.answer.lower()


def test_query_before_ingest_is_safe():
    empty = RAGPipeline()
    ans = empty.query("anything?")
    assert ans.sources == []
    assert "No documents" in ans.answer


def test_custom_generator_is_used(rag):
    def fake_llm(question: str, context: str) -> str:
        return f"GEN[{question}] using {len(context)} chars of context"
    rag.generator = fake_llm
    ans = rag.query("What is the returns policy?")
    assert ans.answer.startswith("GEN[What is the returns policy?]")
    assert ans.sources  # retrieval still populated


def test_duplicate_chunk_ids_rejected():
    pipe = RAGPipeline()
    pipe.ingest("d", "Some sentence about topic one.")
    with pytest.raises(ValueError):
        # Re-ingesting the same doc_id produces colliding chunk ids.
        pipe.ingest("d", "Some sentence about topic one.")
