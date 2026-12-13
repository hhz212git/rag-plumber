"""Reports: the pipeline diagram data, failure and funnel tables, answer-claim 2x2 and a single-file HTML report."""

from .html import build_report
from .pipeline import pipeline_view
from .tables import FAILURE_POINTS, answer_2x2, failure_table, funnel_table

__all__ = ["FAILURE_POINTS", "answer_2x2", "build_report", "failure_table", "funnel_table", "pipeline_view"]
