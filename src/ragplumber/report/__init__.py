"""Reports: the verified funnel figure, failure table, answer-claim 2x2 and a single-file HTML report."""

from .funnel import funnel_figure
from .html import build_report
from .tables import FAILURE_POINTS, answer_2x2, failure_table, funnel_table

__all__ = ["FAILURE_POINTS", "answer_2x2", "build_report", "failure_table", "funnel_figure", "funnel_table"]
