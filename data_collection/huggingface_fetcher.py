"""
Hugging Face Hub API fetcher for model trends and statistics.
"""

import requests
import pandas as pd
from typing import List, Dict, Optional
from datetime import datetime
import time


class HuggingFaceFetcher:
    """Fetches model and dataset statistics from Hugging Face Hub."""
    
    BASE_URL = "https://huggingface.co/api"
    
    # AI task categories
    TASK_CATEGORIES = [
        'text-classification',
        'token-classification',
        'question-answering',
        'translation',
        'summarization',
        'text-generation',
        'image-classification',
        'object-detection',
        'image-segmentation',
        'text-to-image',
        'image-to-text',
        'automatic-speech-recognition',
        'audio-classification',
        'text-to-speech',
        'reinforcement-learning',
        'robotics'
    ]
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'AI-Progress-Analyzer/1.0'
        })
    
    def fetch_models(
        self, 
        task: Optional[str] = None,
        sort: str = 'downloads',
        limit: int = 100
    ) -> pd.DataFrame:
        """
        Fetch models from Hugging Face Hub.
        
        Args:
            task: Filter by task (e.g., 'text-classification')
            sort: Sort by 'downloads', 'likes', or 'updated'
            limit: Maximum number of models to fetch
            
        Returns:
            DataFrame with model information
        """
        url = f"{self.BASE_URL}/models"
        models = []
        
        params = {
            'limit': min(limit, 100),  # API limit
            'sort': sort,
            'direction': -1  # Descending
        }
        
        if task:
            params['filter'] = task
        
        print(f"Fetching models{' for ' + task if task else ''} from Hugging Face...")
        
        try:
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            for model in data[:limit]:
                models.append({
                    'id': model.get('id', ''),
                    'task': task if task else model.get('pipeline_tag', 'unknown'),
                    'downloads': model.get('downloads', 0),
                    'likes': model.get('likes', 0),
                    'created_at': model.get('created_at', ''),
                    'last_modified': model.get('lastModified', ''),
                    'library': model.get('library_name', ''),
                    'tags': ','.join(model.get('tags', []))
                })
            
            print(f"  Fetched {len(models)} models")
            
        except Exception as e:
            print(f"Error fetching models: {e}")
        
        return pd.DataFrame(models)
    
    def fetch_models_by_tasks(self, limit_per_task: int = 50) -> pd.DataFrame:
        """
        Fetch top models across all task categories.
        
        Args:
            limit_per_task: Max models per task
            
        Returns:
            DataFrame with models from all tasks
        """
        all_models = []
        
        for task in self.TASK_CATEGORIES:
            df = self.fetch_models(task=task, limit=limit_per_task)
            all_models.append(df)
            time.sleep(1)  # Rate limiting
        
        combined_df = pd.concat(all_models, ignore_index=True)
        
        # Remove duplicates
        combined_df = combined_df.drop_duplicates(subset=['id'], keep='first')
        
        return combined_df
    
    def fetch_datasets(self, limit: int = 100) -> pd.DataFrame:
        """
        Fetch datasets from Hugging Face Hub.
        
        Args:
            limit: Maximum number of datasets
            
        Returns:
            DataFrame with dataset information
        """
        url = f"{self.BASE_URL}/datasets"
        datasets = []
        
        params = {
            'limit': min(limit, 100),
            'sort': 'downloads',
            'direction': -1
        }
        
        print("Fetching datasets from Hugging Face...")
        
        try:
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            for dataset in data[:limit]:
                datasets.append({
                    'id': dataset.get('id', ''),
                    'downloads': dataset.get('downloads', 0),
                    'likes': dataset.get('likes', 0),
                    'created_at': dataset.get('created_at', ''),
                    'last_modified': dataset.get('lastModified', ''),
                    'tags': ','.join(dataset.get('tags', []))
                })
            
            print(f"  Fetched {len(datasets)} datasets")
            
        except Exception as e:
            print(f"Error fetching datasets: {e}")
        
        return pd.DataFrame(datasets)
    
    def get_task_statistics(self, models_df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate statistics per task.
        
        Args:
            models_df: DataFrame with model information
            
        Returns:
            DataFrame with task statistics
        """
        stats = models_df.groupby('task').agg({
            'id': 'count',
            'downloads': 'sum',
            'likes': 'sum'
        }).reset_index()
        
        stats.columns = ['task', 'num_models', 'total_downloads', 'total_likes']
        stats = stats.sort_values('total_downloads', ascending=False)
        
        return stats
    
    def get_library_distribution(self, models_df: pd.DataFrame) -> pd.DataFrame:
        """
        Get distribution of models by library.
        
        Args:
            models_df: DataFrame with model information
            
        Returns:
            DataFrame with library distribution
        """
        lib_dist = models_df.groupby('library').agg({
            'id': 'count',
            'downloads': 'sum'
        }).reset_index()
        
        lib_dist.columns = ['library', 'num_models', 'total_downloads']
        lib_dist = lib_dist.sort_values('num_models', ascending=False)
        
        return lib_dist
    
    def get_trending_models(self, days: int = 30) -> pd.DataFrame:
        """
        Get recently updated/created models (trending).
        
        Args:
            days: Look at models from last N days
            
        Returns:
            DataFrame with trending models
        """
        df = self.fetch_models(sort='updated', limit=200)
        
        if df.empty:
            return df
        
        # Filter by date
        df['last_modified'] = pd.to_datetime(df['last_modified'], errors='coerce')
        cutoff_date = datetime.now() - pd.Timedelta(days=days)
        trending = df[df['last_modified'] >= cutoff_date]
        
        return trending.sort_values('downloads', ascending=False)
    
    def save_to_csv(self, df: pd.DataFrame, filename: str):
        """Save DataFrame to CSV."""
        df.to_csv(filename, index=False)
        print(f"Saved {len(df)} records to {filename}")


if __name__ == "__main__":
    # Example usage
    fetcher = HuggingFaceFetcher()
    
    # Fetch models across all tasks
    models_df = fetcher.fetch_models_by_tasks(limit_per_task=30)
    if not models_df.empty:
        fetcher.save_to_csv(models_df, 'data/huggingface_models.csv')
        
        # Task statistics
        task_stats = fetcher.get_task_statistics(models_df)
        print("\nTop 10 tasks by downloads:")
        print(task_stats.head(10))
        fetcher.save_to_csv(task_stats, 'data/task_statistics.csv')
        
        # Library distribution
        lib_dist = fetcher.get_library_distribution(models_df)
        print("\nTop libraries:")
        print(lib_dist.head(10))
        fetcher.save_to_csv(lib_dist, 'data/library_distribution.csv')
    
    # Fetch datasets
    datasets_df = fetcher.fetch_datasets(limit=100)
    if not datasets_df.empty:
        fetcher.save_to_csv(datasets_df, 'data/huggingface_datasets.csv')
    
    # Trending models
    trending_df = fetcher.get_trending_models(days=30)
    if not trending_df.empty:
        print(f"\nTrending models (last 30 days): {len(trending_df)}")
        fetcher.save_to_csv(trending_df, 'data/trending_models.csv')
