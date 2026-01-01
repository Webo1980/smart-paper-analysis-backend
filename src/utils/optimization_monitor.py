import psutil
import torch
import numpy as np
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, time
import logging
from collections import deque, defaultdict
import json


logger = logging.getLogger(__name__)


@dataclass
class OptimizationMetrics:
    """Tracks optimization effectiveness metrics"""
    cache_hits: int = 0
    cache_misses: int = 0
    batch_sizes: deque = field(default_factory=lambda: deque(maxlen=1000))
    processing_times: deque = field(default_factory=lambda: deque(maxlen=1000))
    memory_usage: deque = field(default_factory=lambda: deque(maxlen=1000))
    error_counts: Dict[str, int] = field(default_factory=dict)
    optimization_scores: deque = field(default_factory=lambda: deque(maxlen=1000))


class OptimizationMonitor:
    """Monitors and analyzes optimization effectiveness"""

    def __init__(self, config):
        self.config = config
        self.metrics = OptimizationMetrics()
        self.start_time = datetime.now()
        self._setup_logging()

    def _setup_logging(self):
        self.logger = logging.getLogger(__name__)
        fh = logging.FileHandler('optimization_monitor.log')
        fh.setLevel(logging.INFO)
        self.logger.addHandler(fh)

    def log_cache_event(self, hit: bool):
        """Log cache hit/miss"""
        if hit:
            self.metrics.cache_hits += 1
        else:
            self.metrics.cache_misses += 1

    def log_batch_processing(self, batch_size: int, processing_time: float):
        """Log batch processing metrics"""
        self.metrics.batch_sizes.append(batch_size)
        self.metrics.processing_times.append(processing_time)

    def log_memory_usage(self, usage: float):
        """Log memory usage"""
        self.metrics.memory_usage.append(usage)

    def log_error(self, error_type: str):
        """Log optimization-related error"""
        self.metrics.error_counts[error_type] = self.metrics.error_counts.get(error_type, 0) + 1

    def calculate_optimization_score(self) -> float:
        """Calculate current optimization effectiveness score"""
        try:
            # Calculate component scores
            cache_score = self._calculate_cache_score()
            batch_score = self._calculate_batch_score()
            memory_score = self._calculate_memory_score()
            error_score = self._calculate_error_score()

            # Combine scores with weights
            weights = {
                'cache': 0.3,
                'batch': 0.3,
                'memory': 0.2,
                'error': 0.2
            }

            score = (
                    cache_score * weights['cache'] +
                    batch_score * weights['batch'] +
                    memory_score * weights['memory'] +
                    error_score * weights['error']
            )

            self.metrics.optimization_scores.append(score)
            return score

        except Exception as e:
            logger.error(f"Error calculating optimization score: {e}")
            return 0.0

    def _calculate_cache_score(self) -> float:
        """Calculate cache effectiveness score"""
        total = self.metrics.cache_hits + self.metrics.cache_misses
        if total == 0:
            return 0.0
        return self.metrics.cache_hits / total

    def _calculate_batch_score(self) -> float:
        """Calculate batch processing effectiveness score"""
        if not self.metrics.batch_sizes:
            return 0.0

        avg_batch_size = sum(self.metrics.batch_sizes) / len(self.metrics.batch_sizes)
        optimal_batch_size = self.config.processing.optimal_batch_size
        return min(avg_batch_size / optimal_batch_size, 1.0)

    def _calculate_memory_score(self) -> float:
        """Calculate memory usage effectiveness score"""
        if not self.metrics.memory_usage:
            return 0.0

        avg_memory = sum(self.metrics.memory_usage) / len(self.metrics.memory_usage)
        memory_limit = self.config.processing.memory_limit
        return 1.0 - (avg_memory / memory_limit)

    def _calculate_error_score(self) -> float:
        """Calculate error-free processing score"""
        total_errors = sum(self.metrics.error_counts.values())
        total_operations = len(self.metrics.processing_times)
        if total_operations == 0:
            return 1.0
        return 1.0 - (total_errors / total_operations)

    def get_optimization_report(self) -> Dict[str, Any]:
        """Generate comprehensive optimization report"""
        return {
            'timestamp': datetime.now().isoformat(),
            'duration': (datetime.now() - self.start_time).total_seconds(),
            'cache_effectiveness': {
                'hits': self.metrics.cache_hits,
                'misses': self.metrics.cache_misses,
                'hit_ratio': self._calculate_cache_score()
            },
            'batch_processing': {
                'average_size': sum(self.metrics.batch_sizes) / len(
                    self.metrics.batch_sizes) if self.metrics.batch_sizes else 0,
                'average_time': sum(self.metrics.processing_times) / len(
                    self.metrics.processing_times) if self.metrics.processing_times else 0
            },
            'memory_usage': {
                'average': sum(self.metrics.memory_usage) / len(
                    self.metrics.memory_usage) if self.metrics.memory_usage else 0,
                'max': max(self.metrics.memory_usage) if self.metrics.memory_usage else 0
            },
            'errors': dict(self.metrics.error_counts),
            'optimization_score': self.calculate_optimization_score(),
            'score_history': list(self.metrics.optimization_scores)
        }

    def save_report(self, filename: str):
        """Save optimization report to file"""
        report = self.get_optimization_report()
        with open(filename, 'w') as f:
            json.dump(report, f, indent=2)

    def log_optimization_metrics(
            self,
            processor_name: str,
            operation: str,
            start_time: float,
            batch_size: Optional[int] = None,
            cache_used: bool = False,
            memory_tracked: bool = True
    ):
        """Log comprehensive optimization metrics for an operation"""
        end_time = time.time()
        duration = end_time - start_time

        try:
            metrics = {
                'timestamp': end_time,
                'duration': duration,
                'processor': processor_name,
                'operation': operation
            }

            # Memory usage metrics
            if memory_tracked:
                process = psutil.Process()
                memory_info = process.memory_info()
                metrics.update({
                    'memory_rss': memory_info.rss,
                    'memory_vms': memory_info.vms,
                    'cpu_percent': process.cpu_percent()
                })

                # GPU metrics if available
                if torch.cuda.is_available():
                    metrics.update({
                        'gpu_memory_allocated': torch.cuda.memory_allocated(),
                        'gpu_memory_cached': torch.cuda.memory_cached(),
                        'gpu_utilization': torch.cuda.utilization()
                    })

            # Batch processing metrics
            if batch_size is not None:
                metrics.update({
                    'batch_size': batch_size,
                    'items_per_second': batch_size / duration if duration > 0 else 0
                })

            # Cache metrics
            if cache_used:
                self.log_cache_event(True)
                metrics['cache_hit'] = True

            # Store metrics
            self._store_metrics(metrics)
            self._update_optimization_analysis(metrics)

        except Exception as e:
            logger.error(f"Error logging optimization metrics: {e}")
            self.log_error('metric_logging_error')

    def _store_metrics(self, metrics: Dict[str, Any]):
        """Store metrics for analysis"""
        operation = metrics['operation']

        # Store in time-series format
        if operation not in self.metrics.operation_history:
            self.metrics.operation_history[operation] = deque(maxlen=1000)
        self.metrics.operation_history[operation].append(metrics)

        # Update running statistics
        if operation not in self.metrics.operation_stats:
            self.metrics.operation_stats[operation] = {
                'count': 0,
                'total_duration': 0,
                'min_duration': float('inf'),
                'max_duration': 0,
                'durations': deque(maxlen=100)  # for calculating moving average
            }

        stats = self.metrics.operation_stats[operation]
        duration = metrics['duration']
        stats['count'] += 1
        stats['total_duration'] += duration
        stats['min_duration'] = min(stats['min_duration'], duration)
        stats['max_duration'] = max(stats['max_duration'], duration)
        stats['durations'].append(duration)

    def analyze_performance_trends(self) -> Dict[str, Any]:
        """Analyze performance trends over time"""
        trends = {}

        for operation, history in self.metrics.operation_history.items():
            if not history:
                continue

            metrics_array = np.array([m['duration'] for m in history])
            timestamps = np.array([m['timestamp'] for m in history])

            trends[operation] = {
                'trend_coefficient': self._calculate_trend(timestamps, metrics_array),
                'moving_average': self._calculate_moving_average(metrics_array),
                'volatility': np.std(metrics_array) / np.mean(metrics_array) if len(metrics_array) > 1 else 0,
                'performance_stability': self._calculate_stability(metrics_array)
            }

        return trends

    def _calculate_trend(self, timestamps: np.ndarray, values: np.ndarray) -> float:
        """Calculate the trend coefficient using linear regression"""
        if len(timestamps) < 2:
            return 0.0

        try:
            # Normalize timestamps to start from 0
            timestamps = timestamps - timestamps[0]

            # Calculate linear regression coefficient
            coef = np.polyfit(timestamps, values, 1)[0]

            # Normalize by mean value to get relative trend
            mean_value = np.mean(values)
            if mean_value != 0:
                return coef / mean_value
            return 0.0

        except Exception as e:
            logger.error(f"Error calculating trend: {e}")
            return 0.0

    def _calculate_moving_average(self, values: np.ndarray, window: int = 10) -> List[float]:
        """Calculate moving average of values"""
        if len(values) < window:
            return values.tolist()

        return np.convolve(values, np.ones(window) / window, mode='valid').tolist()

    def _calculate_stability(self, values: np.ndarray) -> float:
        """Calculate performance stability score"""
        if len(values) < 2:
            return 1.0

        try:
            # Calculate coefficient of variation
            cv = np.std(values) / np.mean(values)

            # Convert to stability score (0-1)
            stability = 1 / (1 + cv)
            return min(max(stability, 0), 1)

        except Exception as e:
            logger.error(f"Error calculating stability: {e}")
            return 0.0

    def get_optimization_recommendations(self) -> List[Dict[str, Any]]:
        """Generate optimization recommendations based on metrics"""
        recommendations = []

        # Analyze cache effectiveness
        cache_hit_ratio = self._calculate_cache_score()
        if cache_hit_ratio < 0.7:
            recommendations.append({
                'component': 'cache',
                'issue': 'Low cache hit ratio',
                'current_value': cache_hit_ratio,
                'target': 0.7,
                'suggestion': 'Consider adjusting cache size or TTL values'
            })

        # Analyze batch processing
        for operation, stats in self.metrics.operation_stats.items():
            avg_duration = stats['total_duration'] / stats['count'] if stats['count'] > 0 else 0

            if 'batch_size' in stats and stats['batch_size'] < self.config.processing.optimal_batch_size:
                recommendations.append({
                    'component': 'batch_processing',
                    'operation': operation,
                    'issue': 'Sub-optimal batch size',
                    'current_value': stats['batch_size'],
                    'target': self.config.processing.optimal_batch_size,
                    'suggestion': 'Increase batch size to improve throughput'
                })

        # Analyze memory usage
        if self.metrics.memory_usage:
            avg_memory = sum(self.metrics.memory_usage) / len(self.metrics.memory_usage)
            memory_limit = self.config.processing.memory_limit

            if avg_memory > memory_limit * 0.9:
                recommendations.append({
                    'component': 'memory',
                    'issue': 'High memory usage',
                    'current_value': avg_memory,
                    'target': memory_limit * 0.8,
                    'suggestion': 'Consider implementing memory optimization strategies'
                })

        return recommendations

    def generate_detailed_report(self) -> Dict[str, Any]:
        """Generate detailed optimization report with trends and recommendations"""
        base_report = self.get_optimization_report()
        trends = self.analyze_performance_trends()
        recommendations = self.get_optimization_recommendations()

        return {
            **base_report,
            'performance_trends': trends,
            'recommendations': recommendations,
            'operation_stats': {
                op: {
                    'average_duration': stats['total_duration'] / stats['count'] if stats['count'] > 0 else 0,
                    'total_operations': stats['count'],
                    'min_duration': stats['min_duration'],
                    'max_duration': stats['max_duration'],
                    'recent_average': np.mean(list(stats['durations'])) if stats['durations'] else 0
                }
                for op, stats in self.metrics.operation_stats.items()
            }
        }

    async def start_continuous_monitoring(self, interval: float = 60.0):
        """Start continuous monitoring with periodic reporting"""
        while True:
            try:
                report = self.generate_detailed_report()
                self._log_monitoring_data(report)

                # Save report if significant changes detected
                if self._should_save_report(report):
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    self.save_report(f"optimization_report_{timestamp}.json")

                await asyncio.sleep(interval)

            except Exception as e:
                logger.error(f"Error in continuous monitoring: {e}")
                await asyncio.sleep(interval)

    def _should_save_report(self, report: Dict[str, Any]) -> bool:
        """Determine if report should be saved based on significant changes"""
        if not hasattr(self, 'last_saved_report'):
            self.last_saved_report = report
            return True

        # Check for significant changes in key metrics
        significant_changes = False

        for metric in ['cache_effectiveness', 'optimization_score']:
            if metric in report and metric in self.last_saved_report:
                current = report[metric]
                previous = self.last_saved_report[metric]

                if isinstance(current, dict):
                    # Compare dictionary values
                    for key in current:
                        if key in previous:
                            if abs(current[key] - previous[key]) > 0.1:  # 10% change
                                significant_changes = True
                                break
                else:
                    # Compare single values
                    if abs(current - previous) > 0.1:  # 10% change
                        significant_changes = True

        if significant_changes:
            self.last_saved_report = report
            return True

        return False