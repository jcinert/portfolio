import json
import argparse
from pathlib import Path
import pandas as pd
from config.settings import Settings
from retrieval.retriever import NewsRetriever


def load_golden_set(file_path: str) -> list:
    """
    Load the golden set from a JSONL file.
    """
    if not Path(file_path).exists():
        raise FileNotFoundError(f"Golden set file not found: {file_path}")

    eval_set = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                eval_set.append(json.loads(line))

    return eval_set


def evaluate_retriever(retriever: NewsRetriever, eval_set: list, k: int = 5, quiet: bool = False):
    """
    Evaluates the retriever against a golden set of questions.
    """
    results = []
    total_queries = len(eval_set)
    
    # Temporarily disable debug output during evaluation if quiet mode
    original_debug = retriever.settings.config.get('debug', False)
    if quiet:
        retriever.settings.config['debug'] = False

    try:
        for i, item in enumerate(eval_set, 1):
            query = item["query"]
            expected_ids = set(item["expected_doc_ids"])

            # Show progress indicator
            progress = (i / total_queries) * 100
            # Truncate query if too long for display
            display_query = query[:50] + "..." if len(query) > 50 else query
            print(f"\rProgress: {i}/{total_queries} ({progress:.1f}%) - Processing: {display_query}", end="", flush=True)

            # 1. Run the retriever
            retrieved_docs = retriever.search(query, k=k)
            # Use unique_id instead of document_id for consistency with processed data
            retrieved_ids = set(
                doc.metadata.get("unique_id")
                for doc in retrieved_docs
                if doc.metadata.get("unique_id")
            )

            # 2. Calculate metrics
            is_hit = not retrieved_ids.isdisjoint(expected_ids)

            reciprocal_rank = 0.0
            for rank, doc in enumerate(retrieved_docs, 1):
                if doc.metadata.get("unique_id") in expected_ids:
                    reciprocal_rank = 1 / rank
                    break  # Found the first relevant doc

            results.append(
                {
                    "query": query,
                    "hit": is_hit,
                    "reciprocal_rank": reciprocal_rank,
                    "retrieved_ids": list(retrieved_ids),
                    "expected_ids": list(expected_ids),
                }
            )

        # Clear the progress line
        print("\r" + " " * 100 + "\r", end="", flush=True)

    finally:
        # Restore original debug setting
        if quiet:
            retriever.settings.config['debug'] = original_debug

    # 3. Aggregate the results
    df = pd.DataFrame(results)
    hit_rate = df["hit"].mean()
    mrr = df["reciprocal_rank"].mean()

    print("--- Retriever Evaluation Results ---")
    print(f"Total Queries: {len(df)}")
    print(f"Hit Rate@{k}: {hit_rate:.2%}")
    print(f"Mean Reciprocal Rank (MRR)@{k}: {mrr:.3f}")
    print("\n--- Detailed Results ---")

    # Show first few results for inspection
    for i, row in df.head(10).iterrows():
        print(f"\nQuery {i + 1}: '{row['query']}'")
        print(f"  Hit: {row['hit']}")
        print(f"  MRR: {row['reciprocal_rank']:.3f}")
        print(f"  Expected: {row['expected_ids']}")
        print(f"  Retrieved: {row['retrieved_ids']}")

    if len(df) > 10:
        print(f"\n... and {len(df) - 10} more queries")

    return {
        "total_queries": len(df),
        "hit_rate": hit_rate,
        "mrr": mrr,
        "detailed_results": df,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the news retrieval system")
    parser.add_argument(
        "--golden-set",
        type=str,
        help="Path to golden set JSONL file (default from config)",
    )
    parser.add_argument(
        "--k",
        type=int,
        help="Number of results to retrieve for evaluation (default from config)",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuild vector store before evaluation",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress debug output during evaluation (cleaner progress display)",
    )
    args = parser.parse_args()

    try:
        # Load settings and initialize the retriever
        settings = Settings()
        retriever = NewsRetriever(settings)

        # Build or load vector store
        retriever.build_vector_store(force_rebuild=args.rebuild)

        # Determine golden set file path
        golden_set_file = args.golden_set or settings.get_evaluation_file_path(
            settings.golden_set_file
        )

        # Load the golden set
        print(f"Loading golden set from: {golden_set_file}")
        eval_set = load_golden_set(golden_set_file)
        print(f"Loaded {len(eval_set)} evaluation queries")

        # Determine k value
        k = args.k or settings.retrieval_k

        # Run the evaluation
        print(f"\nRunning evaluation with k={k}...")
        results = evaluate_retriever(retriever, eval_set, k=k, quiet=args.quiet)

        print("\n=== Summary ===")
        print(f"Hit Rate@{k}: {results['hit_rate']:.2%}")
        print(f"Mean Reciprocal Rank: {results['mrr']:.3f}")

    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please generate a golden set first using evaluation_generator.py")
    except Exception as e:
        print(f"Error: {e}")
        if settings.debug:
            import traceback

            traceback.print_exc()
