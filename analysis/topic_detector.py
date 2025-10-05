"""
Topic detection module for identifying emerging topics in AI research.
Uses keyword extraction and frequency analysis.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Set
from collections import Counter
import re


class TopicDetector:
    """Detects emerging topics and trending keywords in AI research."""
    
    # Common stop words specific to academic papers
    STOP_WORDS = {
        'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from', 'has', 'he',
        'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the', 'to', 'was', 'will', 'with',
        'we', 'this', 'using', 'based', 'paper', 'propose', 'present', 'show', 'demonstrate',
        'new', 'novel', 'approach', 'method', 'methods', 'results', 'result', 'study',
        'via', 'can', 'our', 'their', 'these', 'also', 'such', 'which', 'than', 'more',
        'have', 'been', 'use', 'used', 'into', 'through', 'over', 'when', 'where'
    }
    
    # Domain-specific important terms
    IMPORTANT_TERMS = {
        'transformer', 'attention', 'diffusion', 'bert', 'gpt', 'llm', 'multimodal',
        'reinforcement', 'gan', 'vae', 'cnn', 'rnn', 'lstm', 'optimization',
        'neural', 'network', 'deep', 'learning', 'training', 'inference',
        'vision', 'language', 'speech', 'audio', 'image', 'video', 'text',
        'classification', 'detection', 'segmentation', 'generation', 'synthesis',
        'embedding', 'representation', 'feature', 'model', 'architecture',
        'self-supervised', 'unsupervised', 'supervised', 'semi-supervised',
        'zero-shot', 'few-shot', 'transfer', 'fine-tuning', 'pretraining'
    }
    
    def __init__(self, papers_df: pd.DataFrame):
        """
        Initialize with papers DataFrame.
        
        Args:
            papers_df: DataFrame with paper information (must have 'title' and 'summary')
        """
        self.papers_df = papers_df.copy()
        
        # Ensure published is datetime
        if 'published' in self.papers_df.columns:
            self.papers_df['published'] = pd.to_datetime(self.papers_df['published'])
    
    def extract_keywords(self, text: str, n_grams: int = 2) -> List[str]:
        """
        Extract keywords from text.
        
        Args:
            text: Text to extract keywords from
            n_grams: Maximum n-gram size
            
        Returns:
            List of keywords
        """
        if pd.isna(text):
            return []
        
        # Convert to lowercase and clean
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s-]', ' ', text)
        
        # Split into words
        words = text.split()
        
        keywords = []
        
        # Single words
        for word in words:
            if len(word) > 2 and word not in self.STOP_WORDS:
                keywords.append(word)
        
        # Bigrams
        if n_grams >= 2:
            for i in range(len(words) - 1):
                if words[i] not in self.STOP_WORDS or words[i] in self.IMPORTANT_TERMS:
                    bigram = f"{words[i]} {words[i+1]}"
                    keywords.append(bigram)
        
        # Trigrams
        if n_grams >= 3:
            for i in range(len(words) - 2):
                trigram = f"{words[i]} {words[i+1]} {words[i+2]}"
                keywords.append(trigram)
        
        return keywords
    
    def get_top_keywords(
        self, 
        subfield: str = None,
        top_n: int = 50,
        use_titles: bool = True,
        use_summaries: bool = True
    ) -> pd.DataFrame:
        """
        Get top keywords from papers.
        
        Args:
            subfield: Filter by subfield (None for all)
            top_n: Number of top keywords to return
            use_titles: Include titles in analysis
            use_summaries: Include summaries in analysis
            
        Returns:
            DataFrame with keyword frequencies
        """
        # Filter by subfield if specified
        if subfield:
            papers = self.papers_df[self.papers_df['subfield'] == subfield]
        else:
            papers = self.papers_df
        
        all_keywords = []
        
        # Extract from titles
        if use_titles and 'title' in papers.columns:
            for title in papers['title'].dropna():
                all_keywords.extend(self.extract_keywords(title, n_grams=2))
        
        # Extract from summaries
        if use_summaries and 'summary' in papers.columns:
            for summary in papers['summary'].dropna():
                all_keywords.extend(self.extract_keywords(summary, n_grams=2))
        
        # Count frequencies
        keyword_counts = Counter(all_keywords)
        
        # Filter out single character and very common terms
        filtered_counts = {
            k: v for k, v in keyword_counts.items() 
            if len(k) > 2 and v >= 3  # Minimum 3 occurrences
        }
        
        # Create DataFrame
        keywords_df = pd.DataFrame([
            {'keyword': k, 'frequency': v} 
            for k, v in filtered_counts.items()
        ])
        
        keywords_df = keywords_df.sort_values('frequency', ascending=False).head(top_n)
        
        return keywords_df
    
    def detect_emerging_topics(
        self, 
        recent_days: int = 90,
        historical_days: int = 365,
        min_growth_rate: float = 2.0
    ) -> pd.DataFrame:
        """
        Detect emerging topics by comparing recent vs historical frequency.
        
        Args:
            recent_days: Days to consider as "recent"
            historical_days: Days for historical comparison
            min_growth_rate: Minimum growth rate to consider as emerging
            
        Returns:
            DataFrame with emerging topics
        """
        from datetime import datetime, timedelta
        
        if 'published' not in self.papers_df.columns:
            raise ValueError("DataFrame must have 'published' column")
        
        now = datetime.now()
        recent_cutoff = now - timedelta(days=recent_days)
        historical_cutoff = now - timedelta(days=historical_days)
        
        # Get recent and historical papers
        recent_papers = self.papers_df[self.papers_df['published'] >= recent_cutoff]
        historical_papers = self.papers_df[
            (self.papers_df['published'] >= historical_cutoff) & 
            (self.papers_df['published'] < recent_cutoff)
        ]
        
        if len(recent_papers) == 0 or len(historical_papers) == 0:
            return pd.DataFrame()
        
        # Get keywords from both periods
        recent_keywords = []
        historical_keywords = []
        
        for title in recent_papers['title'].dropna():
            recent_keywords.extend(self.extract_keywords(title, n_grams=2))
        
        for title in historical_papers['title'].dropna():
            historical_keywords.extend(self.extract_keywords(title, n_grams=2))
        
        # Count frequencies
        recent_counts = Counter(recent_keywords)
        historical_counts = Counter(historical_keywords)
        
        # Calculate growth rates
        emerging_topics = []
        
        for keyword, recent_freq in recent_counts.items():
            if recent_freq < 5:  # Minimum threshold
                continue
            
            historical_freq = historical_counts.get(keyword, 0)
            
            # Normalize by paper count
            recent_rate = recent_freq / len(recent_papers) * 1000
            historical_rate = historical_freq / len(historical_papers) * 1000 if historical_freq > 0 else 0.1
            
            growth_rate = recent_rate / historical_rate
            
            if growth_rate >= min_growth_rate:
                emerging_topics.append({
                    'keyword': keyword,
                    'recent_frequency': recent_freq,
                    'historical_frequency': historical_freq,
                    'growth_rate': growth_rate,
                    'recent_rate_per_1k': recent_rate,
                    'historical_rate_per_1k': historical_rate
                })
        
        emerging_df = pd.DataFrame(emerging_topics)
        
        if not emerging_df.empty:
            emerging_df = emerging_df.sort_values('growth_rate', ascending=False)
        
        return emerging_df
    
    def get_subfield_specific_topics(self, top_n: int = 20) -> Dict[str, pd.DataFrame]:
        """
        Get top topics for each subfield.
        
        Args:
            top_n: Number of top topics per subfield
            
        Returns:
            Dictionary mapping subfield to top keywords DataFrame
        """
        subfield_topics = {}
        
        for subfield in self.papers_df['subfield'].unique():
            keywords_df = self.get_top_keywords(subfield=subfield, top_n=top_n)
            subfield_topics[subfield] = keywords_df
        
        return subfield_topics
    
    def compare_subfield_topics(self) -> pd.DataFrame:
        """
        Compare distinctive topics across subfields.
        
        Returns:
            DataFrame with subfield-specific distinctive terms
        """
        subfield_topics = self.get_subfield_specific_topics(top_n=30)
        
        # Find distinctive terms for each subfield
        distinctive = []
        
        for subfield, keywords_df in subfield_topics.items():
            if keywords_df.empty:
                continue
            
            # Get keywords from other subfields
            other_keywords = set()
            for other_subfield, other_df in subfield_topics.items():
                if other_subfield != subfield and not other_df.empty:
                    other_keywords.update(other_df['keyword'].tolist())
            
            # Find distinctive terms (appear in this subfield but not common in others)
            for _, row in keywords_df.iterrows():
                keyword = row['keyword']
                freq = row['frequency']
                
                # Check if keyword is distinctive
                if keyword not in other_keywords or freq > 20:
                    distinctive.append({
                        'subfield': subfield,
                        'keyword': keyword,
                        'frequency': freq
                    })
        
        distinctive_df = pd.DataFrame(distinctive)
        
        return distinctive_df
    
    def generate_topic_summary(self, top_n: int = 20) -> Dict:
        """
        Generate a summary of topics across all subfields.
        
        Args:
            top_n: Number of top topics to include
            
        Returns:
            Dictionary with topic summary
        """
        overall_keywords = self.get_top_keywords(top_n=top_n)
        emerging_topics = self.detect_emerging_topics()
        subfield_topics = self.get_subfield_specific_topics(top_n=10)
        
        summary = {
            'overall_top_keywords': overall_keywords.to_dict('records') if not overall_keywords.empty else [],
            'emerging_topics': emerging_topics.head(10).to_dict('records') if not emerging_topics.empty else [],
            'subfield_topics': {
                subfield: df.head(5).to_dict('records') 
                for subfield, df in subfield_topics.items() if not df.empty
            }
        }
        
        return summary


if __name__ == "__main__":
    # Example usage
    try:
        papers_df = pd.read_csv('data/arxiv_papers.csv')
        papers_df['published'] = pd.to_datetime(papers_df['published'])
        
        detector = TopicDetector(papers_df)
        
        print("=== Topic Detection Analysis ===\n")
        
        # Top keywords
        print("Top 20 Keywords Overall:")
        top_keywords = detector.get_top_keywords(top_n=20)
        print(top_keywords.to_string(index=False))
        print()
        
        # Emerging topics
        print("Emerging Topics (90-day trend):")
        emerging = detector.detect_emerging_topics(recent_days=90)
        if not emerging.empty:
            print(emerging.head(15).to_string(index=False))
        else:
            print("Not enough data to detect emerging topics")
        print()
        
        # Subfield-specific topics
        print("Top Topics by Subfield:")
        subfield_topics = detector.get_subfield_specific_topics(top_n=10)
        for subfield, keywords_df in subfield_topics.items():
            print(f"\n{subfield}:")
            print(keywords_df.head(5).to_string(index=False))
        
        # Save results
        top_keywords.to_csv('data/top_keywords.csv', index=False)
        if not emerging.empty:
            emerging.to_csv('data/emerging_topics.csv', index=False)
        
        print("\n\nTopic analysis saved to data/ directory")
        
    except FileNotFoundError:
        print("Please run arxiv_fetcher.py first to generate data/arxiv_papers.csv")
