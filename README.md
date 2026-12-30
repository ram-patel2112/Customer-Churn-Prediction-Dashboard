# European Bank Customer Churn Analytics

An interactive banking analytics project exploring customer retention, engagement, product usage and high-balance customer risk. The Streamlit app presents a four-page report based on the Power BI dashboard.

**[Open the live dashboard](https://customer-churn-prediction-dashboard-nvpyap5twgsgkmhpa4rgns.streamlit.app/)**

## Dashboard pages

| Page | What you can explore |
| --- | --- |
| **Overview** | Total customers, churned customers, churn and retention rates, retention status and churn by country |
| **Customer Profile** | Churn rates by age group, gender and tenure |
| **Engagement** | Customer counts and churn by product count, retention status by activity, and an activity/product churn matrix |
| **High-Value Risk** | High-balance customer KPIs, prioritized country and age segments, and recommended retention actions |

Use the **Geography**, **Gender** and **Activity** filters to explore segments across all four pages. Select **Clear filters** to return to the full dataset.

## Dataset at a glance

The included `European_Bank.csv` contains 10,000 customer records from France, Germany and Spain.

| Metric | Full dataset |
| --- | ---: |
| Customers | 10,000 |
| Churned customers | 2,037 |
| Churn rate | 20.37% |
| Retention rate | 79.63% |
| Active customer churn | 14.27% |
| Inactive customer churn | 26.85% |

The High-Value Risk page defines high balance as at or above the full dataset’s 75th balance percentile. The cutoff stays fixed when filters change. Results describe observed customer outcomes in the supplied snapshot.

## Technology

- **Python** and **Pandas** for data preparation and aggregation
- **Plotly** for interactive charts
- **Streamlit** for the web application
- **Matplotlib** for the activity/product matrix color scale
- **Power BI Desktop** for the companion report
- **Jupyter Notebook** for exploratory analysis

## Run locally

Use Python 3.11 or 3.12. From a terminal, clone the repository and enter its folder.

```bash
git clone https://github.com/ram-patel2112/Customer-Churn-Prediction-Dashboard.git
cd Customer-Churn-Prediction-Dashboard
```

Install dependencies and start the app.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local address printed by Streamlit. Keep `European_Bank.csv` and `dashboard_assets/` beside `app.py`.

## Project structure

```text
Customer-Churn-Prediction-Dashboard/
├── app.py                              Streamlit dashboard
├── requirements.txt                    Python dependencies
├── European_Bank.csv                    Customer dataset
├── .streamlit/
│   └── config.toml                     Streamlit theme
├── dashboard_assets/                   Dashboard header artwork
├── Customer_Churn_Analysis_Dashboard.pbix
├── Customer_Engagement_Analysis.ipynb    Exploratory analysis
└── README.md
```

## Deployment

The dashboard is available on [Streamlit Community Cloud](https://customer-churn-prediction-dashboard-nvpyap5twgsgkmhpa4rgns.streamlit.app/). To deploy your own copy, connect the GitHub repository to Streamlit Community Cloud and select `app.py` as the entrypoint.

Keep `requirements.txt`, `European_Bank.csv`, `.streamlit/config.toml` and `dashboard_assets/` in the repository. Use anonymized data and confirm you have permission to share it before publishing.

## Business use

The report helps retention teams compare churn across customer groups, review product-use patterns and prioritize segments for further investigation. Recommended actions are starting points for testing retention initiatives.
