# AI Subfield Progress Analyzer

A comprehensive system for analyzing and visualizing progress across all AI subfields using free APIs. Track publication trends, identify emerging topics, and compare research momentum across Computer Vision, NLP, Machine Learning, Robotics, and more.

## Features

- **Multi-Source Data Collection**: Fetches data from arXiv, Papers with Code, and Hugging Face Hub
- **Trend Analysis**: Calculate growth rates, momentum scores, and identify accelerating fields
- **Topic Detection**: Discover emerging topics and trending keywords using NLP techniques
- **Interactive Dashboard**: Beautiful Streamlit dashboard with multiple visualization pages
- **Comprehensive Coverage**: Tracks 8+ AI subfields including CV, NLP, ML, Robotics, Audio/Speech

## AI Subfields Tracked

- **cs.CV** - Computer Vision
- **cs.CL** - Natural Language Processing
- **cs.LG** - Machine Learning
- **cs.AI** - Artificial Intelligence (General)
- **cs.RO** - Robotics
- **cs.SD** - Sound/Audio
- **eess.AS** - Audio & Speech Processing
- **cs.NE** - Neural & Evolutionary Computing

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone or download this repository:
```bash
cd ai-progress-analyzer
```

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Step 1: Collect Data

Run the data collection scripts to fetch research papers and statistics:

#### Fetch arXiv Papers (Required)
```bash
python data_collection/arxiv_fetcher.py
```
This fetches papers from the last 6 months across all AI subfields. You can modify the script to adjust the date range.

#### Fetch Papers with Code Data (Optional)
```bash
python data_collection/papers_with_code.py
```
Fetches benchmarks, tasks, and SOTA results.

#### Fetch Hugging Face Models (Optional)
```bash
python data_collection/huggingface_fetcher.py
```
Fetches model statistics and trends from Hugging Face Hub.

**Note**: The data collection may take several minutes depending on the date range and number of papers.

### Step 2: Run Analysis (Optional)

You can run standalone analysis scripts:

```bash
# Analyze growth trends
python analysis/trend_analyzer.py

# Detect emerging topics
python analysis/topic_detector.py
```

### Step 3: Launch Dashboard

Start the interactive Streamlit dashboard:

```bash
streamlit run visualization/dashboard.py
```

The dashboard will open in your browser at `http://localhost:8501`

## Dashboard Features

### 1. Overview Page
- Summary statistics across all subfields
- Time series of papers published per month
- Distribution of papers by subfield
- Recent activity (last 30 days)

### 2. Growth Trends
- Monthly growth rates by subfield
- Momentum scores combining volume, growth, and acceleration
- Field maturity classification (Emerging, Growing, Stable, Declining)
- Detailed metrics table

### 3. Emerging Topics
- Fastest growing keywords and topics
- Most frequent keywords overall
- Subfield-specific topic analysis
- Adjustable time windows for trend detection

### 4. Subfield Comparison
- Side-by-side comparison of all subfields
- Total papers and papers per day metrics
- Coverage timeline for each subfield

### 5. Benchmarks & Models
- Top AI tasks by number of papers
- Available benchmarks from Papers with Code
- Hugging Face model statistics and trends

## Project Structure

```
ai-progress-analyzer/
├── data_collection/          # Data fetching modules
│   ├── arxiv_fetcher.py     # Fetch papers from arXiv API
│   ├── papers_with_code.py  # Fetch benchmarks and SOTA results
│   └── huggingface_fetcher.py # Fetch model statistics
├── analysis/                 # Analysis modules
│   ├── trend_analyzer.py    # Growth rate and momentum analysis
│   └── topic_detector.py    # Emerging topic detection
├── visualization/            # Dashboard
│   └── dashboard.py         # Streamlit interactive dashboard
├── data/                     # Data storage (created automatically)
│   ├── arxiv_papers.csv
│   ├── monthly_stats.csv
│   ├── benchmarks.csv
│   ├── tasks.csv
│   ├── huggingface_models.csv
│   └── ... (analysis results)
├── requirements.txt          # Python dependencies
└── README.md                # This file
```

## API Documentation

### arXiv API
- **URL**: http://export.arxiv.org/api/query
- **Rate Limit**: No strict limit, but requests are throttled to 1/second
- **Documentation**: https://arxiv.org/help/api/

### Papers with Code API
- **URL**: https://paperswithcode.com/api/v1
- **Rate Limit**: Reasonable use (1-2 requests/second)
- **Documentation**: https://paperswithcode.com/api/v1/docs/

### Hugging Face Hub API
- **URL**: https://huggingface.co/api
- **Rate Limit**: No authentication required for read access
- **Documentation**: https://huggingface.co/docs/hub/api

## Key Metrics Explained

### Growth Rate
Percentage change in paper volume over time, calculated using linear regression.

### Momentum Score
Composite score (0-100) combining:
- Volume (30%): Total paper count
- Growth (40%): Monthly growth rate
- Acceleration (30%): Recent vs historical growth

### Acceleration
Percentage change between recent 3-month average and early 3-month average.

### Emerging Topics
Keywords with significantly higher frequency in recent period vs historical period.

## Customization

### Adjust Date Range for Data Collection

Edit `data_collection/arxiv_fetcher.py`:
```python
# Change these lines at the bottom of the file
start_date = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')  # 1 year
end_date = datetime.now().strftime('%Y-%m-%d')
```

### Add More Subfields

Edit `data_collection/arxiv_fetcher.py` and add to the `CATEGORIES` dictionary:
```python
CATEGORIES = {
    'cs.CV': 'Computer Vision',
    'cs.CL': 'Natural Language Processing',
    # Add your custom categories here
}
```

### Modify Analysis Parameters

Edit `analysis/trend_analyzer.py` or `analysis/topic_detector.py` to adjust:
- Rolling window sizes
- Growth rate thresholds
- Topic emergence criteria

## Troubleshooting

### No data available error
- Make sure you've run `python data_collection/arxiv_fetcher.py` first
- Check that `data/arxiv_papers.csv` exists and has content

### API timeout errors
- The APIs occasionally have downtime or rate limiting
- Try running the scripts again after a few minutes
- Consider reducing the date range or number of results

### Module not found errors
- Ensure all dependencies are installed: `pip install -r requirements.txt`
- Make sure you're running from the project root directory

### Dashboard shows no visualizations
- Verify that data files exist in the `data/` directory
- Check the terminal for error messages
- Try refreshing the browser page

## Future Enhancements

Potential additions to the system:

- **Automated Updates**: Scheduled daily/weekly data collection
- **Prediction Models**: Forecast future publication trends
- **Citation Networks**: Analyze paper citation patterns
- **Geographic Analysis**: Map research by institution/country
- **Export Features**: Generate PDF/HTML reports
- **Email Alerts**: Notify when specific topics gain momentum
- **Comparison Tool**: Compare specific papers or authors

## Contributing

Feel free to fork this project and submit pull requests with improvements!

## License

MIT License - See LICENSE file for details

## Acknowledgments

- **arXiv** for providing open access to research papers
- **Papers with Code** for benchmark and SOTA tracking
- **Hugging Face** for model repository API
- **Streamlit** for the interactive dashboard framework

## Contact

For questions or suggestions, please open an issue on the project repository.

---

**Quick Start Command:**
```bash
pip install -r requirements.txt && python data_collection/arxiv_fetcher.py && streamlit run visualization/dashboard.py
```

Enjoy exploring AI research trends! 🚀
