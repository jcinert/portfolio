"""
Command-line interface for the news retrieval system.
"""
import argparse
import json, os
from pathlib import Path
from config.settings import Settings
from retrieval.retriever import NewsRetriever


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(description="News Retrieval System")
    parser.add_argument("--env-file", help="Path to environment file (.env)")
    parser.add_argument("--config-file", help="Path to configuration file (config.json)")
    parser.add_argument("--query", help="Search query")
    parser.add_argument("--k", type=int, help="Number of results to return")
    parser.add_argument("--with-scores", action="store_true", help="Include similarity scores")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild vector store")
    parser.add_argument("--stats", action="store_true", help="Show system statistics")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    
    args = parser.parse_args()
    
    try:
        # Load settings
        settings = Settings(args.env_file, args.config_file)
        if args.debug:
            settings.config['debug'] = True
            
        # Initialize retriever
        retriever = NewsRetriever(settings)
        
        # Build or load vector store
        retriever.build_vector_store(force_rebuild=args.rebuild)
        
        # Handle different commands
        if args.stats:
            stats = retriever.get_stats()
            print("\n=== System Statistics ===")
            print(json.dumps(stats, indent=2, default=str))
        
        elif args.query:
            print(f"\n=== Search Results for: '{args.query}' ===")
            results = retriever.search(args.query, k=args.k, with_scores=args.with_scores)
            
            for i, doc in enumerate(results, 1):
                print(f"\n--- Result {i} ---")
                print(f"Headline: {doc.metadata.get('headline', 'N/A')}")
                print(f"URL: {doc.metadata.get('url', 'N/A')}")
                print(f"Category: {doc.metadata.get('category_unclean', 'N/A')}")
                if args.with_scores and 'similarity_score' in doc.metadata:
                    print(f"Score: {doc.metadata['similarity_score']:.4f}")
                print(f"Content Preview: {doc.page_content[:200]}...")
        
        else:
            # Interactive mode
            print("\n=== News Retrieval System ===")
            print("Enter search queries (type 'quit' to exit, 'stats' for statistics)")
            
            while True:
                query = input("\nSearch: ").strip()
                
                if query.lower() == 'quit':
                    break
                elif query.lower() == 'stats':
                    stats = retriever.get_stats()
                    print("\n=== System Statistics ===")
                    print(json.dumps(stats, indent=2, default=str))
                elif query:
                    results = retriever.search(query, k=args.k or 3)
                    
                    for i, doc in enumerate(results, 1):
                        print(f"\n--- Result {i} ---")
                        print(f"Headline: {doc.metadata.get('headline', 'N/A')}")
                        print(f"URL: {doc.metadata.get('url', 'N/A')}")
                        print(f"Category: {doc.metadata.get('category_unclean', 'N/A')}")
                        print(f"Content Preview: {doc.page_content[:200]}...")
    
    except Exception as e:
        print(f"Error: {e}")
        if settings.debug:
            import traceback
            traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())