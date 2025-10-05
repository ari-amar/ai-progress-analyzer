"""
Papers with Code API fetcher for benchmark and SOTA data.
"""

import requests
import pandas as pd
from typing import List, Dict, Optional
import time


class PapersWithCodeFetcher:
    """Fetches benchmark and state-of-the-art results from Papers with Code."""
    
    BASE_URL = "https://paperswithcode.com/api/v1"
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'AI-Progress-Analyzer/1.0'
        })
    
    def fetch_papers(self, page: int = 1, items_per_page: int = 50) -> Dict:
        """
        Fetch papers from Papers with Code.
        
        Args:
            page: Page number
            items_per_page: Number of items per page
            
        Returns:
            API response as dictionary
        """
        url = f"{self.BASE_URL}/papers/"
        params = {
            'page': page,
            'items_per_page': items_per_page
        }
        
        try:
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            print(f"Error fetching papers: {e}")
            return {}
    
    def fetch_benchmarks(self) -> pd.DataFrame:
        """
        Fetch all benchmarks.
        
        Returns:
            DataFrame with benchmark information
        """
        url = f"{self.BASE_URL}/benchmarks/"
        benchmarks = []
        page = 1
        
        print("Fetching benchmarks from Papers with Code...")
        
        while True:
            try:
                params = {'page': page}
                response = self.session.get(url, params=params, timeout=30)
                response.raise_for_status()
                data = response.json()
                
                if not data.get('results'):
                    break
                
                for benchmark in data['results']:
                    benchmarks.append({
                        'name': benchmark.get('name'),
                        'url': benchmark.get('url'),
                        'description': benchmark.get('description', ''),
                        'dataset': benchmark.get('dataset'),
                        'task': benchmark.get('task')
                    })
                
                print(f"  Fetched {len(benchmarks)} benchmarks...")
                
                if not data.get('next'):
                    break
                    
                page += 1
                time.sleep(1)
                
            except Exception as e:
                print(f"Error fetching benchmarks: {e}")
                break
        
        print(f"  Total: {len(benchmarks)} benchmarks")
        return pd.DataFrame(benchmarks)
    
    def fetch_tasks(self) -> pd.DataFrame:
        """
        Fetch all tasks/problem areas.
        
        Returns:
            DataFrame with task information
        """
        url = f"{self.BASE_URL}/tasks/"
        tasks = []
        page = 1
        
        print("Fetching tasks from Papers with Code...")
        
        while True:
            try:
                params = {'page': page}
                response = self.session.get(url, params=params, timeout=30)
                response.raise_for_status()
                data = response.json()
                
                if not data.get('results'):
                    break
                
                for task in data['results']:
                    tasks.append({
                        'name': task.get('name'),
                        'description': task.get('description', ''),
                        'num_papers': task.get('num_papers', 0)
                    })
                
                print(f"  Fetched {len(tasks)} tasks...")
                
                if not data.get('next'):
                    break
                    
                page += 1
                time.sleep(1)
                
            except Exception as e:
                print(f"Error fetching tasks: {e}")
                break
        
        print(f"  Total: {len(tasks)} tasks")
        return pd.DataFrame(tasks)
    
    def fetch_sota_results(self, task: str = None, max_pages: int = 10) -> pd.DataFrame:
        """
        Fetch state-of-the-art results.
        
        Args:
            task: Optional task name to filter by
            max_pages: Maximum number of pages to fetch
            
        Returns:
            DataFrame with SOTA results
        """
        url = f"{self.BASE_URL}/sota/"
        results = []
        page = 1
        
        print(f"Fetching SOTA results{' for ' + task if task else ''}...")
        
        while page <= max_pages:
            try:
                params = {'page': page}
                if task:
                    params['task'] = task
                    
                response = self.session.get(url, params=params, timeout=30)
                response.raise_for_status()
                data = response.json()
                
                if not data.get('results'):
                    break
                
                for result in data['results']:
                    results.append({
                        'task': result.get('task'),
                        'dataset': result.get('dataset'),
                        'metric': result.get('metric'),
                        'value': result.get('value'),
                        'paper_title': result.get('paper', {}).get('title', ''),
                        'paper_url': result.get('paper', {}).get('url', ''),
                        'date': result.get('paper', {}).get('published', '')
                    })
                
                print(f"  Fetched {len(results)} SOTA results...")
                
                if not data.get('next'):
                    break
                    
                page += 1
                time.sleep(1)
                
            except Exception as e:
                print(f"Error fetching SOTA results: {e}")
                break
        
        print(f"  Total: {len(results)} SOTA results")
        return pd.DataFrame(results)
    
    def get_trending_papers(self, max_pages: int = 5) -> pd.DataFrame:
        """
        Get trending papers from Papers with Code.
        
        Args:
            max_pages: Maximum pages to fetch
            
        Returns:
            DataFrame with trending papers
        """
        papers = []
        
        print("Fetching trending papers...")
        
        for page in range(1, max_pages + 1):
            data = self.fetch_papers(page=page)
            
            if not data.get('results'):
                break
            
            for paper in data['results']:
                papers.append({
                    'id': paper.get('id'),
                    'title': paper.get('title'),
                    'arxiv_id': paper.get('arxiv_id'),
                    'url_abs': paper.get('url_abs'),
                    'url_pdf': paper.get('url_pdf'),
                    'stars': paper.get('stars', 0),
                    'published': paper.get('published')
                })
            
            print(f"  Fetched {len(papers)} papers...")
            time.sleep(1)
        
        print(f"  Total: {len(papers)} papers")
        return pd.DataFrame(papers)
    
    def save_to_csv(self, df: pd.DataFrame, filename: str):
        """Save DataFrame to CSV."""
        df.to_csv(filename, index=False)
        print(f"Saved {len(df)} records to {filename}")


if __name__ == "__main__":
    # Example usage
    fetcher = PapersWithCodeFetcher()
    
    # Fetch benchmarks
    benchmarks_df = fetcher.fetch_benchmarks()
    if not benchmarks_df.empty:
        fetcher.save_to_csv(benchmarks_df, 'data/benchmarks.csv')
    
    # Fetch tasks
    tasks_df = fetcher.fetch_tasks()
    if not tasks_df.empty:
        fetcher.save_to_csv(tasks_df, 'data/tasks.csv')
        
        # Show top tasks by number of papers
        print("\nTop 10 tasks by number of papers:")
        print(tasks_df.nlargest(10, 'num_papers')[['name', 'num_papers']])
    
    # Fetch some SOTA results
    sota_df = fetcher.fetch_sota_results(max_pages=3)
    if not sota_df.empty:
        fetcher.save_to_csv(sota_df, 'data/sota_results.csv')
    
    # Fetch trending papers
    trending_df = fetcher.get_trending_papers(max_pages=3)
    if not trending_df.empty:
        fetcher.save_to_csv(trending_df, 'data/trending_papers.csv')
