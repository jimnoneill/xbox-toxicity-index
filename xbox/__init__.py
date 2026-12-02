"""
X-Box Pipeline: classifier scores and posting-rhythm analysis for congressional accounts.

Modules:
    data          Senator handle collection, post dataset loading
    classifiers   Multi-head text classification (sentiment, toxicity, etc.)
    embeddings    Embedding generation
    hygiene       Stream cleaning before the timing analyses
    temporal_v2   Rhythm descriptors
    location      Roll-call location model
    hawkes, pointprocess_models, binned_model, binned_model_b    Timing models
    forecast_p1, forecast_p2, forecast_p3                        Forecasting experiments
    kistner_ext   External replication on the 2009 to 2022 panel

See README.md for the module table.
"""

__version__ = "0.1.0"
