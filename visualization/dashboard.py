"""
Interactive Streamlit dashboard for AI Progress Analyzer.
Visualizes trends, growth rates, and emerging topics across AI subfields.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os
from datetime import datetime, timedelta

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from analysis.trend_analyzer import TrendAnalyzer
from analysis.topic_detector import TopicDetector


# Page configuration
st.set_page_config(
    page_title="AI Subfield Progress Analyzer",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_data
def load_data():
    """Load all data files."""
    data = {}
    
    try:
        data['papers'] = pd.read_csv('data/arxiv_papers.csv')
        data['papers']['published'] = pd.to_datetime(data['papers']['published'])
    except FileNotFoundError:
        st.warning("arXiv papers data not found. Please run data_collection/arxiv_fetcher.py first.")
        data['papers'] = pd.DataFrame()
    
    # Load other datasets if available
    for filename, key in [
        ('data/benchmarks.csv', 'benchmarks'),
        ('data/tasks.csv', 'tasks'),
        ('data/huggingface_models.csv', 'models'),
        ('data/trending_papers.csv', 'trending')
    ]:
        try:
            data[key] = pd.read_csv(filename)
        except FileNotFoundError:
            data[key] = pd.DataFrame()
    
    return data


def main():
    """Main dashboard function."""
    
    st.title("🤖 AI Subfield Progress Analyzer")
    st.markdown("### Comprehensive analysis of AI research trends across multiple subfields")
    
    # Load data
    with st.spinner("Loading data..."):
        data = load_data()
    
    if data['papers'].empty:
        st.error("No data available. Please run the data collection scripts first.")
        st.info("Run: `python data_collection/arxiv_fetcher.py`")
        return
    
    # Sidebar
    st.sidebar.title("📊 Navigation")
    page = st.sidebar.radio(
        "Select Analysis",
        ["Overview", "Growth Trends", "Emerging Topics", "Subfield Comparison", "Benchmarks & Models"]
    )
    
    # Initialize analyzers
    analyzer = TrendAnalyzer(data['papers'])
    detector = TopicDetector(data['papers'])
    
    # Display selected page
    if page == "Overview":
        show_overview(data, analyzer)
    elif page == "Growth Trends":
        show_growth_trends(data, analyzer)
    elif page == "Emerging Topics":
        show_emerging_topics(data, detector)
    elif page == "Subfield Comparison":
        show_subfield_comparison(data, analyzer)
    elif page == "Benchmarks & Models":
        show_benchmarks_models(data)


def show_overview(data, analyzer):
    """Show overview page."""
    st.header("📈 Overview")
    
    # Summary statistics
    summary = analyzer.generate_summary_report()
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Papers", f"{summary['total_papers']:,}")
    
    with col2:
        st.metric("AI Subfields", summary['num_subfields'])
    
    with col3:
        st.metric("Date Range Start", summary['date_range']['start'])
    
    with col4:
        st.metric("Date Range End", summary['date_range']['end'])
    
    st.markdown("---")
    
    # Monthly trends chart
    st.subheader("📅 Papers Published Over Time")
    monthly_df = analyzer.calculate_monthly_trends()
    
    fig = px.line(
        monthly_df,
        x='month',
        y='count',
        color='subfield',
        title='Papers Published per Month by Subfield',
        labels={'month': 'Month', 'count': 'Number of Papers', 'subfield': 'Subfield'}
    )
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)
    
    # Papers by subfield
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Papers by Subfield")
        subfield_counts = data['papers']['subfield'].value_counts().reset_index()
        subfield_counts.columns = ['subfield', 'count']
        
        fig = px.bar(
            subfield_counts,
            x='subfield',
            y='count',
            title='Total Papers by Subfield',
            color='count',
            color_continuous_scale='Viridis'
        )
        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("🔥 Recent Activity (30 days)")
        recent_activity = analyzer.get_recent_activity(days=30)
        
        fig = px.bar(
            recent_activity,
            x='subfield',
            y='recent_papers',
            title='Recent Papers by Subfield',
            color='recent_papers',
            color_continuous_scale='Oranges'
        )
        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)


def show_growth_trends(data, analyzer):
    """Show growth trends page."""
    st.header("📈 Growth Trends Analysis")
    
    # Calculate metrics
    growth_df = analyzer.calculate_growth_rates()
    momentum_df = analyzer.calculate_momentum_score()
    emerging_df = analyzer.identify_emerging_fields()
    
    if growth_df.empty:
        st.warning("Not enough data to calculate growth trends.")
        return
    
    # Growth rate chart
    st.subheader("🚀 Monthly Growth Rates")
    
    fig = px.bar(
        growth_df,
        x='subfield',
        y='monthly_growth_rate',
        title='Monthly Growth Rate by Subfield (%)',
        color='monthly_growth_rate',
        color_continuous_scale='RdYlGn',
        labels={'monthly_growth_rate': 'Growth Rate (%)'}
    )
    fig.update_layout(xaxis_tickangle=-45, height=500)
    st.plotly_chart(fig, use_container_width=True)
    
    # Momentum scores
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("⚡ Momentum Scores")
        
        fig = px.bar(
            momentum_df.head(10),
            x='subfield',
            y='momentum_score',
            title='Top 10 Subfields by Momentum',
            color='momentum_score',
            color_continuous_scale='Plasma'
        )
        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("🌱 Field Categories")
        
        category_counts = emerging_df['category'].value_counts().reset_index()
        category_counts.columns = ['category', 'count']
        
        fig = px.pie(
            category_counts,
            values='count',
            names='category',
            title='Distribution of Field Maturity',
            color_discrete_sequence=px.colors.sequential.RdBu
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Detailed table
    st.subheader("📋 Detailed Growth Metrics")
    
    display_cols = ['subfield', 'monthly_growth_rate', 'total_papers', 
                    'avg_monthly_papers', 'acceleration', 'trend_strength', 'category']
    
    display_df = emerging_df[display_cols].copy()
    display_df['monthly_growth_rate'] = display_df['monthly_growth_rate'].round(2)
    display_df['avg_monthly_papers'] = display_df['avg_monthly_papers'].round(1)
    display_df['acceleration'] = display_df['acceleration'].round(2)
    
    st.dataframe(display_df, use_container_width=True, height=400)


def show_emerging_topics(data, detector):
    """Show emerging topics page."""
    st.header("🔍 Emerging Topics & Keywords")
    
    # Time range selector
    col1, col2 = st.columns(2)
    
    with col1:
        recent_days = st.slider("Recent Period (days)", 30, 180, 90)
    
    with col2:
        historical_days = st.slider("Historical Period (days)", 180, 730, 365)
    
    # Detect emerging topics
    with st.spinner("Analyzing topics..."):
        emerging_topics = detector.detect_emerging_topics(
            recent_days=recent_days,
            historical_days=historical_days,
            min_growth_rate=1.5
        )
        
        top_keywords = detector.get_top_keywords(top_n=30)
    
    # Emerging topics
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🚀 Fastest Growing Topics")
        
        if not emerging_topics.empty:
            fig = px.bar(
                emerging_topics.head(15),
                x='keyword',
                y='growth_rate',
                title=f'Top Emerging Topics ({recent_days}-day trend)',
                color='growth_rate',
                color_continuous_scale='Reds',
                labels={'growth_rate': 'Growth Rate (x)'}
            )
            fig.update_layout(xaxis_tickangle=-45, height=500)
            st.plotly_chart(fig, use_container_width=True)
            
            st.dataframe(
                emerging_topics.head(20)[['keyword', 'recent_frequency', 'growth_rate']],
                use_container_width=True,
                height=300
            )
        else:
            st.info("Not enough data to detect emerging topics.")
    
    with col2:
        st.subheader("🔥 Most Frequent Keywords")
        
        if not top_keywords.empty:
            fig = px.bar(
                top_keywords.head(20),
                x='keyword',
                y='frequency',
                title='Top 20 Keywords Overall',
                color='frequency',
                color_continuous_scale='Blues'
            )
            fig.update_layout(xaxis_tickangle=-45, height=500)
            st.plotly_chart(fig, use_container_width=True)
            
            st.dataframe(
                top_keywords.head(20),
                use_container_width=True,
                height=300
            )
        else:
            st.info("No keyword data available.")
    
    # Subfield-specific topics
    st.subheader("📚 Top Topics by Subfield")
    
    selected_subfield = st.selectbox(
        "Select Subfield",
        options=sorted(data['papers']['subfield'].unique())
    )
    
    subfield_keywords = detector.get_top_keywords(subfield=selected_subfield, top_n=20)
    
    if not subfield_keywords.empty:
        fig = px.bar(
            subfield_keywords,
            x='keyword',
            y='frequency',
            title=f'Top Keywords in {selected_subfield}',
            color='frequency',
            color_continuous_scale='Greens'
        )
        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)


def show_subfield_comparison(data, analyzer):
    """Show subfield comparison page."""
    st.header("⚖️ Subfield Comparison")
    
    comparison_df = analyzer.compare_subfields()
    
    if comparison_df.empty:
        st.warning("Not enough data for comparison.")
        return
    
    # Comparison metrics
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Total Papers")
        
        fig = px.bar(
            comparison_df.sort_values('total_papers', ascending=True),
            y='subfield',
            x='total_papers',
            orientation='h',
            title='Total Papers by Subfield',
            color='total_papers',
            color_continuous_scale='Viridis'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📈 Papers per Day")
        
        fig = px.bar(
            comparison_df.sort_values('papers_per_day', ascending=True),
            y='subfield',
            x='papers_per_day',
            orientation='h',
            title='Average Papers per Day',
            color='papers_per_day',
            color_continuous_scale='Oranges'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Detailed comparison table
    st.subheader("📋 Detailed Comparison")
    
    display_df = comparison_df.copy()
    display_df['papers_per_day'] = display_df['papers_per_day'].round(2)
    display_df['date_range_start'] = pd.to_datetime(display_df['date_range_start']).dt.strftime('%Y-%m-%d')
    display_df['date_range_end'] = pd.to_datetime(display_df['date_range_end']).dt.strftime('%Y-%m-%d')
    
    st.dataframe(display_df, use_container_width=True, height=400)


def show_benchmarks_models(data):
    """Show benchmarks and models page."""
    st.header("🏆 Benchmarks & Models")
    
    tab1, tab2, tab3 = st.tabs(["Tasks", "Benchmarks", "Models"])
    
    with tab1:
        if not data['tasks'].empty:
            st.subheader("📋 AI Tasks by Number of Papers")
            
            tasks_df = data['tasks'].sort_values('num_papers', ascending=False).head(20)
            
            fig = px.bar(
                tasks_df,
                x='name',
                y='num_papers',
                title='Top 20 AI Tasks',
                color='num_papers',
                color_continuous_scale='Blues'
            )
            fig.update_layout(xaxis_tickangle=-45, height=500)
            st.plotly_chart(fig, use_container_width=True)
            
            st.dataframe(data['tasks'].head(50), use_container_width=True, height=400)
        else:
            st.info("No tasks data available. Run data_collection/papers_with_code.py")
    
    with tab2:
        if not data['benchmarks'].empty:
            st.subheader("🎯 Available Benchmarks")
            st.dataframe(data['benchmarks'].head(100), use_container_width=True, height=600)
        else:
            st.info("No benchmarks data available. Run data_collection/papers_with_code.py")
    
    with tab3:
        if not data['models'].empty:
            st.subheader("🤗 Hugging Face Models")
            
            # Task distribution
            task_dist = data['models']['task'].value_counts().reset_index()
            task_dist.columns = ['task', 'count']
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig = px.pie(
                    task_dist.head(10),
                    values='count',
                    names='task',
                    title='Top 10 Tasks by Model Count'
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Top models by downloads
                top_models = data['models'].nlargest(10, 'downloads')
                
                fig = px.bar(
                    top_models,
                    x='id',
                    y='downloads',
                    title='Top 10 Models by Downloads',
                    color='downloads',
                    color_continuous_scale='Reds'
                )
                fig.update_layout(xaxis_tickangle=-45)
                st.plotly_chart(fig, use_container_width=True)
            
            st.dataframe(data['models'].head(100), use_container_width=True, height=400)
        else:
            st.info("No models data available. Run data_collection/huggingface_fetcher.py")


if __name__ == "__main__":
    main()
