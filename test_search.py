from Logic.Search import SearchEngine
from Logic.indexer.indexes_enum import Indexes

# Initialize search engine with the path where indexes are stored
se = SearchEngine(path='indexes/')

# Run a sample query
results = se.search(
    query="magic school",
    method="lnc.ltc",
    weights={
        Indexes.DESCRIPTIONS: 1.0,
        Indexes.GENRES: 0.5,
        Indexes.CHARACTERS: 0.3
    },
    safe_ranking=True,   # use full index (slower but more accurate)
    max_results=10
)

# Print top 5 results
print("Top 5 results:")
for doc_id, score in results[:5]:
    print(f"  {doc_id}: {score:.4f}")