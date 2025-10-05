"""
arXiv API data fetcher for AI research papers.
Fetches papers from various AI subfields using the arXiv API.
"""

import feedparser
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import time
import urllib.parse


class ArxivFetcher:
    """Fetches papers from arXiv API for various AI subfields."""
    
    BASE_URL = "http://export.arxiv.org/api/query"
    
    # AI subfield categories
    CATEGORIES = {
        'cs.CV': 'Computer Vision',
        'cs.CL': 'Natural Language Processing',
        'cs.LG': 'Machine Learning',
        'cs.AI': 'Artificial Intelligence',
        'cs.RO': 'Robotics',
        'cs.SD': 'Audio/Speech',
        'eess.AS': 'Audio & Speech Processing',
        'cs.NE': 'Neural & Evolutionary Computing'
    }
    
    def __init__(self):
        self.papers_cache = []
        
    def fetch_papers(
        self, 
        category: str, 
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        max_results: int = 1000
    ) -> pd.DataFrame:
        """
        Fetch papers from arXiv for a specific category.
        
        Args:
            category: arXiv category (e.g., 'cs.CV', 'cs.CL')
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            max_results: Maximum number of results to fetch
            
        Returns:
            DataFrame with paper information
        """
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365)).strftime('%Y%m%d')
        else:
            start_date = start_date.replace('-', '')
            
        if end_date is None:
            end_date = datetime.now().strftime('%Y%m%d')
        else:
            end_date = end_date.replace('-', '')
        
        # Build query with date range
        search_query = f"cat:{category} AND submittedDate:[{start_date} TO {end_date}]"
        
        papers = []
        start = 0
        batch_size = min(100, max_results)  # arXiv limits to 100 per request
        
        print(f"Fetching papers for {category} ({self.CATEGORIES.get(category, category)})...")
        
        while start < max_results:
            query_params = {
                'search_query': search_query,
                'start': start,
                'max_results': batch_size,
                'sortBy': 'submittedDate',
                'sortOrder': 'descending'
            }
            
            url = f"{self.BASE_URL}?{urllib.parse.urlencode(query_params)}"
            
            try:
                feed = feedparser.parse(url)
                
                if not feed.entries:
                    break
                    
                for entry in feed.entries:
                    paper_data = {
                        'id': entry.id.split('/abs/')[-1],
                        'title': entry.title.replace('\n', ' ').strip(),
                        'authors': ', '.join([author.name for author in entry.authors]),
                        'summary': entry.summary.replace('\n', ' ').strip(),
                        'published': datetime.strptime(entry.published, '%Y-%m-%dT%H:%M:%SZ'),
                        'updated': datetime.strptime(entry.updated, '%Y-%m-%dT%H:%M:%SZ'),
                        'category': category,
                        'subfield': self.CATEGORIES.get(category, category),
                        'link': entry.id,
                        'primary_category': entry.get('arxiv_primary_category', {}).get('term', category)
                    }
                    papers.append(paper_data)
                
                start += len(feed.entries)
                print(f"  Fetched {len(papers)} papers so far...")
                
                # Be nice to the API
                time.sleep(1)
                
                if len(feed.entries) < batch_size:
                    break
                    
            except Exception as e:
                print(f"Error fetching papers: {e}")
                break
        
        print(f"  Total: {len(papers)} papers fetched for {category}")
        
        df = pd.DataFrame(papers)
        self.papers_cache.extend(papers)
        
        return df
    
    def fetch_all_categories(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        max_results_per_category: int = 1000
    ) -> pd.DataFrame:
        """
        Fetch papers from all AI subfield categories.
        
        Args:
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            max_results_per_category: Max results per category
            
        Returns:
            DataFrame with all papers
        """
        all_papers = []
        
        for category in self.CATEGORIES.keys():
            df = self.fetch_papers(category, start_date, end_date, max_results_per_category)
            all_papers.append(df)
            time.sleep(2)  # Rate limiting
        
        combined_df = pd.concat(all_papers, ignore_index=True)
        
        # Remove duplicates (papers can be in multiple categories)
        combined_df = combined_df.drop_duplicates(subset=['id'], keep='first')
        
        return combined_df
    
    def save_to_csv(self, df: pd.DataFrame, filename: str = 'arxiv_papers.csv'):
        """Save DataFrame to CSV file."""
        df.to_csv(filename, index=False)
        print(f"Saved {len(df)} papers to {filename}")
    
    def get_monthly_stats(self, df: pd.DataFrame) -> pd.DataFrame:
        """Get monthly publication statistics per subfield."""
        df['month'] = df['published'].dt.to_period('M')
        stats = df.groupby(['month', 'subfield']).size().reset_index(name='count')
        return stats


if __name__ == "__main__":
    # Example usage
    fetcher = ArxivFetcher()
    
    # Fetch papers from the last 6 months
    start_date = (datetime.now() - timedelta(days=180)).strftime('%Y-%m-%d')
    end_date = datetime.now().strftime('%Y-%m-%d')
    
    # Fetch all categories
    df = fetcher.fetch_all_categories(start_date, end_date, max_results_per_category=500)
    
    # Save to CSV
    fetcher.save_to_csv(df, 'data/arxiv_papers.csv')
    
    # Display stats
    print(f"\nTotal papers: {len(df)}")
    print(f"\nPapers per subfield:")
    print(df['subfield'].value_counts())
    
    # Monthly stats
    monthly_stats = fetcher.get_monthly_stats(df)
    print(f"\nMonthly statistics saved")
    monthly_stats.to_csv('data/monthly_stats.csv', index=False)
