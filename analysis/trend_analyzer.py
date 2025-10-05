"""
Trend analysis module for AI research progress.
Analyzes growth rates, momentum, and trends across AI subfields.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from datetime import datetime, timedelta
from scipy import stats


class TrendAnalyzer:
    """Analyzes trends in AI research across subfields."""
    
    def __init__(self, papers_df: pd.DataFrame):
        """
        Initialize with papers DataFrame.
        
        Args:
            papers_df: DataFrame with paper information
        """
        self.papers_df = papers_df.copy()
        
        # Ensure published is datetime
        if 'published' in self.papers_df.columns:
            self.papers_df['published'] = pd.to_datetime(self.papers_df['published'])
    
    def calculate_monthly_trends(self) -> pd.DataFrame:
        """
        Calculate monthly publication trends per subfield.
        
        Returns:
            DataFrame with monthly counts per subfield
        """
        if 'published' not in self.papers_df.columns:
            raise ValueError("DataFrame must have 'published' column")
        
        # Create month column
        self.papers_df['month'] = self.papers_df['published'].dt.to_period('M')
        
        # Count papers per month per subfield
        monthly = self.papers_df.groupby(['month', 'subfield']).size().reset_index(name='count')
        monthly['month'] = monthly['month'].dt.to_timestamp()
        
        return monthly
    
    def calculate_growth_rates(self, window: int = 3) -> pd.DataFrame:
        """
        Calculate growth rates for each subfield.
        
        Args:
            window: Number of months for rolling average
            
        Returns:
            DataFrame with growth rates per subfield
        """
        monthly = self.calculate_monthly_trends()
        
        growth_data = []
        
        for subfield in monthly['subfield'].unique():
            subfield_data = monthly[monthly['subfield'] == subfield].sort_values('month')
            
            if len(subfield_data) < 2:
                continue
            
            # Calculate rolling average
            subfield_data['rolling_avg'] = subfield_data['count'].rolling(window=window, min_periods=1).mean()
            
            # Calculate month-over-month growth
            subfield_data['mom_growth'] = subfield_data['count'].pct_change() * 100
            
            # Calculate overall growth rate (linear regression)
            if len(subfield_data) >= 3:
                x = np.arange(len(subfield_data))
                y = subfield_data['count'].values
                slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
                
                avg_count = y.mean()
                monthly_growth_rate = (slope / avg_count * 100) if avg_count > 0 else 0
                
                growth_data.append({
                    'subfield': subfield,
                    'avg_monthly_papers': avg_count,
                    'monthly_growth_rate': monthly_growth_rate,
                    'r_squared': r_value ** 2,
                    'trend_strength': 'Strong' if abs(r_value) > 0.7 else 'Moderate' if abs(r_value) > 0.4 else 'Weak',
                    'total_papers': subfield_data['count'].sum(),
                    'recent_3mo_avg': subfield_data['count'].tail(3).mean(),
                    'early_3mo_avg': subfield_data['count'].head(3).mean()
                })
        
        growth_df = pd.DataFrame(growth_data)
        
        # Calculate acceleration (recent vs early period)
        if not growth_df.empty:
            growth_df['acceleration'] = ((growth_df['recent_3mo_avg'] - growth_df['early_3mo_avg']) / 
                                         growth_df['early_3mo_avg'] * 100)
            growth_df = growth_df.sort_values('monthly_growth_rate', ascending=False)
        
        return growth_df
    
    def identify_emerging_fields(self, acceleration_threshold: float = 20.0) -> pd.DataFrame:
        """
        Identify emerging vs mature fields based on growth patterns.
        
        Args:
            acceleration_threshold: Threshold for considering a field as emerging
            
        Returns:
            DataFrame with field classifications
        """
        growth_df = self.calculate_growth_rates()
        
        if growth_df.empty:
            return growth_df
        
        # Classify fields
        conditions = [
            (growth_df['acceleration'] > acceleration_threshold) & (growth_df['monthly_growth_rate'] > 5),
            (growth_df['monthly_growth_rate'] > 5),
            (growth_df['monthly_growth_rate'] > 0),
            (growth_df['monthly_growth_rate'] <= 0)
        ]
        
        categories = ['Emerging & Accelerating', 'Growing Steadily', 'Stable/Mature', 'Declining']
        
        growth_df['category'] = np.select(conditions, categories, default='Unknown')
        
        return growth_df
    
    def calculate_momentum_score(self) -> pd.DataFrame:
        """
        Calculate a momentum score combining growth rate, volume, and acceleration.
        
        Returns:
            DataFrame with momentum scores
        """
        growth_df = self.calculate_growth_rates()
        
        if growth_df.empty:
            return growth_df
        
        # Normalize metrics to 0-100 scale
        growth_df['volume_score'] = (growth_df['total_papers'] / growth_df['total_papers'].max() * 100)
        growth_df['growth_score'] = np.clip(growth_df['monthly_growth_rate'] * 2, 0, 100)
        growth_df['accel_score'] = np.clip(growth_df['acceleration'], 0, 100)
        
        # Calculate weighted momentum score
        growth_df['momentum_score'] = (
            growth_df['volume_score'] * 0.3 +
            growth_df['growth_score'] * 0.4 +
            growth_df['accel_score'] * 0.3
        )
        
        growth_df = growth_df.sort_values('momentum_score', ascending=False)
        
        return growth_df
    
    def compare_subfields(self) -> pd.DataFrame:
        """
        Compare all subfields across multiple metrics.
        
        Returns:
            Comprehensive comparison DataFrame
        """
        comparison = []
        
        for subfield in self.papers_df['subfield'].unique():
            subfield_papers = self.papers_df[self.papers_df['subfield'] == subfield]
            
            # Time range
            min_date = subfield_papers['published'].min()
            max_date = subfield_papers['published'].max()
            days_span = (max_date - min_date).days
            
            comparison.append({
                'subfield': subfield,
                'total_papers': len(subfield_papers),
                'date_range_start': min_date,
                'date_range_end': max_date,
                'days_coverage': days_span,
                'papers_per_day': len(subfield_papers) / days_span if days_span > 0 else 0,
                'unique_authors': len(set(','.join(subfield_papers['authors'].fillna('')).split(', ')))
            })
        
        comparison_df = pd.DataFrame(comparison)
        comparison_df = comparison_df.sort_values('total_papers', ascending=False)
        
        return comparison_df
    
    def get_recent_activity(self, days: int = 30) -> pd.DataFrame:
        """
        Get recent activity in the last N days.
        
        Args:
            days: Number of days to look back
            
        Returns:
            DataFrame with recent activity per subfield
        """
        cutoff_date = datetime.now() - timedelta(days=days)
        recent = self.papers_df[self.papers_df['published'] >= cutoff_date]
        
        activity = recent.groupby('subfield').size().reset_index(name='recent_papers')
        activity['papers_per_day'] = activity['recent_papers'] / days
        activity = activity.sort_values('recent_papers', ascending=False)
        
        return activity
    
    def generate_summary_report(self) -> Dict:
        """
        Generate a comprehensive summary report.
        
        Returns:
            Dictionary with summary statistics
        """
        growth_df = self.calculate_growth_rates()
        momentum_df = self.calculate_momentum_score()
        emerging_df = self.identify_emerging_fields()
        recent_df = self.get_recent_activity(days=30)
        
        report = {
            'total_papers': len(self.papers_df),
            'num_subfields': self.papers_df['subfield'].nunique(),
            'date_range': {
                'start': self.papers_df['published'].min().strftime('%Y-%m-%d'),
                'end': self.papers_df['published'].max().strftime('%Y-%m-%d')
            },
            'top_growing_fields': growth_df.head(3)[['subfield', 'monthly_growth_rate']].to_dict('records') if not growth_df.empty else [],
            'highest_momentum': momentum_df.head(3)[['subfield', 'momentum_score']].to_dict('records') if not momentum_df.empty else [],
            'emerging_fields': emerging_df[emerging_df['category'] == 'Emerging & Accelerating']['subfield'].tolist() if not emerging_df.empty else [],
            'most_active_recent': recent_df.head(3)[['subfield', 'recent_papers']].to_dict('records') if not recent_df.empty else []
        }
        
        return report


if __name__ == "__main__":
    # Example usage
    try:
        papers_df = pd.read_csv('data/arxiv_papers.csv')
        papers_df['published'] = pd.to_datetime(papers_df['published'])
        
        analyzer = TrendAnalyzer(papers_df)
        
        print("=== AI Subfield Progress Analysis ===\n")
        
        # Growth rates
        print("Growth Rates by Subfield:")
        growth_df = analyzer.calculate_growth_rates()
        print(growth_df[['subfield', 'monthly_growth_rate', 'total_papers', 'trend_strength']].to_string(index=False))
        print()
        
        # Momentum scores
        print("Momentum Scores:")
        momentum_df = analyzer.calculate_momentum_score()
        print(momentum_df[['subfield', 'momentum_score', 'category']].to_string(index=False))
        print()
        
        # Summary report
        print("Summary Report:")
        report = analyzer.generate_summary_report()
        for key, value in report.items():
            print(f"{key}: {value}")
        
        # Save results
        growth_df.to_csv('data/growth_analysis.csv', index=False)
        momentum_df.to_csv('data/momentum_analysis.csv', index=False)
        print("\nAnalysis saved to data/ directory")
        
    except FileNotFoundError:
        print("Please run arxiv_fetcher.py first to generate data/arxiv_papers.csv")
