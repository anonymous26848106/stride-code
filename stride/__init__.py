"""STRIDE: skeleton-tolerant re-selecting intervals for dynamic effects."""
from .method import IntervalResult, plugin, rescale, stride, stride_no_counts
from .skeleton import Skeleton

__all__ = ["IntervalResult", "Skeleton", "plugin", "rescale", "stride", "stride_no_counts"]
