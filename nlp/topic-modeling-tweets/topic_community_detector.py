import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer, util
from typing import List, Tuple, Dict, Optional
import time
from collections import Counter

class TopicCommunityDetector:
    """
    Fast Community Detection for finding the most repeated semantic topics
    in a large dataset using Sentence Transformers.
    """

    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        """
        Initialize the detector with a Sentence Transformer model.

        Args:
            model_name: Name of the SentenceTransformer model to use
                       'all-MiniLM-L6-v2' is fast and good for short texts
        """
        print(f"Loading SentenceTransformer model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.embeddings = None
        self.topics = None

    def prepare_topics_from_dataframe(self, df: pd.DataFrame, 
                                    id_col: str = 'id',
                                    topic_cols: List[str] = ['topic_1', 'topic_2', 'topic_3']) -> List[str]:
        """
        Extract and clean topics from a DataFrame with multiple topic columns.

        Args:
            df: DataFrame with id and topic columns
            id_col: Name of the ID column
            topic_cols: List of topic column names

        Returns:
            List of unique, non-empty topics
        """
        print(f"Preparing topics from DataFrame with {len(df)} rows...")

        all_topics = []
        topic_sources = {}  # Track which tweets each topic came from

        for idx, row in df.iterrows():
            tweet_id = row[id_col]
            for col in topic_cols:
                topic = row[col]
                # Clean and validate topic
                if pd.notna(topic) and str(topic).strip() and str(topic).strip().lower() != 'nan':
                    clean_topic = str(topic).strip()
                    all_topics.append(clean_topic)

                    # Track source
                    if clean_topic not in topic_sources:
                        topic_sources[clean_topic] = []
                    topic_sources[clean_topic].append(tweet_id)

        # Remove duplicates while preserving order
        unique_topics = list(dict.fromkeys(all_topics))

        print(f"Found {len(all_topics)} total topics, {len(unique_topics)} unique topics")
        print(f"Sample topics: {unique_topics[:10]}")

        self.topic_sources = topic_sources
        return unique_topics

    def encode_topics(self, topics: List[str], batch_size: int = 32, 
                     show_progress: bool = True) -> np.ndarray:
        """
        Encode topics into embeddings using the SentenceTransformer model.

        Args:
            topics: List of topic strings
            batch_size: Batch size for encoding (adjust based on memory)
            show_progress: Whether to show progress bar

        Returns:
            Numpy array of embeddings
        """
        print(f"Encoding {len(topics)} topics with batch_size={batch_size}")
        start_time = time.time()

        # Encode in batches to manage memory
        embeddings = self.model.encode(
            topics, 
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_tensor=False  # Return numpy array for memory efficiency
        )

        encoding_time = time.time() - start_time
        print(f"Encoding completed in {encoding_time:.2f} seconds")
        print(f"Embeddings shape: {embeddings.shape}")

        self.embeddings = embeddings
        self.topics = topics
        return embeddings

    def find_communities(self, threshold: float = 0.75, 
                        min_community_size: int = 10,
                        batch_size: int = 1024,
                        show_progress: bool = True) -> List[List[int]]:
        """
        Find communities using fast community detection algorithm.

        Args:
            threshold: Cosine similarity threshold (0.75 = 75% similarity)
                      Higher = more similar topics in same community
                      Lower = more diverse topics in same community  
            min_community_size: Minimum size for a community to be returned
            batch_size: Batch size for similarity computation
            show_progress: Whether to show progress during computation

        Returns:
            List of communities (each community is list of topic indices)
        """
        if self.embeddings is None:
            raise ValueError("Must encode topics first using encode_topics()")

        print(f"Finding communities with threshold={threshold}, min_size={min_community_size}")
        start_time = time.time()

        # Use sentence-transformers community detection
        communities = util.community_detection(
            self.embeddings,
            threshold=threshold,
            min_community_size=min_community_size,
            batch_size=batch_size,
            show_progress_bar=show_progress
        )

        detection_time = time.time() - start_time
        print(f"Community detection completed in {detection_time:.2f} seconds")
        print(f"Found {len(communities)} communities")

        return communities

    def get_top_communities(self, communities: List[List[int]], 
                           top_k: int = 3) -> List[Dict]:
        """
        Get the top K largest communities with detailed information.

        Args:
            communities: List of communities from find_communities()
            top_k: Number of top communities to return

        Returns:
            List of dictionaries with community information
        """
        if not communities:
            print("No communities found!")
            return []

        # Sort communities by size (descending)
        sorted_communities = sorted(communities, key=len, reverse=True)

        top_communities = []
        for i, community in enumerate(sorted_communities[:top_k]):
            # Get topics in this community
            community_topics = [self.topics[idx] for idx in community]

            # Find the central topic (first index in community list)
            central_topic_idx = community[0]
            central_topic = self.topics[central_topic_idx]

            # Count topic frequencies
            topic_counts = Counter(community_topics)

            # Calculate total tweet sources for this community
            total_sources = set()
            for topic in community_topics:
                if topic in self.topic_sources:
                    total_sources.update(self.topic_sources[topic])

            community_info = {
                'rank': i + 1,
                'size': len(community),
                'central_topic': central_topic,
                'topics': community_topics,
                'topic_counts': dict(topic_counts),
                'most_common_topics': topic_counts.most_common(10),
                'tweet_sources': len(total_sources),
                'indices': community
            }

            top_communities.append(community_info)

        return top_communities

    def analyze_and_report(self, df: pd.DataFrame, 
                          threshold: float = 0.75,
                          min_community_size: int = 10,
                          top_k: int = 3,
                          id_col: str = 'id',
                          topic_cols: List[str] = ['topic_1', 'topic_2', 'topic_3']) -> List[Dict]:
        """
        Complete analysis pipeline: prepare, encode, detect, and report.

        Args:
            df: Input DataFrame
            threshold: Similarity threshold for community detection
            min_community_size: Minimum community size
            top_k: Number of top communities to return
            id_col: Name of ID column
            topic_cols: List of topic column names

        Returns:
            List of top community information dictionaries
        """
        print("="*60)
        print("FAST COMMUNITY DETECTION FOR TOPIC CLUSTERING")
        print("="*60)

        # Step 1: Prepare topics
        topics = self.prepare_topics_from_dataframe(df, id_col, topic_cols)

        if len(topics) == 0:
            print("No valid topics found!")
            return []

        # Step 2: Encode topics
        self.encode_topics(topics)

        # Step 3: Find communities
        communities = self.find_communities(
            threshold=threshold,
            min_community_size=min_community_size
        )

        # Step 4: Get top communities
        top_communities = self.get_top_communities(communities, top_k)

        # Step 5: Report results
        self.print_report(top_communities)

        return top_communities

    def print_report(self, top_communities: List[Dict]):
        """Print a detailed report of the top communities."""
        print("\n" + "="*60)
        print("TOP REPEATED TOPICS (COMMUNITIES) REPORT")
        print("="*60)

        for community in top_communities:
            print(f"\n🏆 RANK #{community['rank']} - {community['size']} topics")
            print(f"📍 Central Topic: '{community['central_topic']}'")
            print(f"📊 From {community['tweet_sources']} different tweets")

            print("\n📝 Most Common Topics in this Community:")
            for topic, count in community['most_common_topics']:
                print(f"   • {topic} (appears {count} times)")

            if len(community['topics']) <= 20:
                print("\n📋 All Topics in Community:")
                for topic in community['topics']:
                    print(f"   - {topic}")
            else:
                print(f"\n📋 Community has {len(community['topics'])} total topics (showing top 10 above)")

            print("-" * 40)

# Example usage and testing
def create_sample_dataframe(n_rows: int = 1000) -> pd.DataFrame:
    """Create a sample DataFrame for testing."""
    import random

    # Sample topics that might appear in tweets
    sample_topics = [
        "climate change", "global warming", "renewable energy", "solar power",
        "machine learning", "artificial intelligence", "deep learning", "neural networks",
        "social media", "twitter", "facebook", "instagram", "tiktok",
        "covid-19", "pandemic", "vaccination", "health care", "medicine",
        "cryptocurrency", "bitcoin", "blockchain", "ethereum", "finance",
        "politics", "election", "democracy", "voting", "government",
        "sports", "football", "basketball", "soccer", "olympics",
        "technology", "innovation", "startup", "entrepreneur", "business",
        "education", "university", "students", "learning", "school",
        "food", "cooking", "recipe", "restaurant", "nutrition"
    ]

    data = []
    for i in range(n_rows):
        # Randomly select 1-3 topics, some can be None
        topics = [random.choice(sample_topics + [None, None]) for _ in range(3)]
        data.append({
            'id': f'tweet_{i+1}',
            'topic_1': topics[0],
            'topic_2': topics[1], 
            'topic_3': topics[2]
        })

    return pd.DataFrame(data)

# Demo function
def run_demo():
    """Run a complete demo of the community detection system."""
    print("Creating sample DataFrame...")
    df = create_sample_dataframe(n_rows=500)  # Smaller sample for demo

    print(f"Sample DataFrame shape: {df.shape}")
    print("\nFirst few rows:")
    print(df.head())

    # Initialize detector
    detector = TopicCommunityDetector(model_name='all-MiniLM-L6-v2')

    # Run analysis
    results = detector.analyze_and_report(
        df=df,
        threshold=0.75,  # 75% similarity threshold
        min_community_size=5,  # Smaller for demo
        top_k=3
    )

    return results, detector

if __name__ == "__main__":
    # Run the demo
    results, detector = run_demo()