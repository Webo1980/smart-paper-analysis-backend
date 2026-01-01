import time
import asyncio
import psutil
import torch
from typing import Dict, Any, Callable, List, Optional
from dataclasses import dataclass, field
from datetime import datetime
import logging
import json
from pathlib import Path

from src.data_processing.llm_processor import LLMProcessor, OptimizedLLMProcessor

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkResult:
    """Stores results of a benchmark run"""
    name: str
    start_time: datetime
    end_time: Optional[datetime] = None
    duration: float = 0.0
    result: Any = None  # Add result field to store the actual function result
    memory_usage: Dict[str, float] = field(default_factory=dict)
    gpu_usage: Optional[Dict[str, float]] = field(default_factory=dict)
    throughput: float = 0.0
    latency: Dict[str, float] = field(default_factory=dict)
    error_rate: float = 0.0
    additional_metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'name': self.name,
            'start_time': self.start_time.isoformat(),
            'end_time': self.end_time.isoformat() if self.end_time else None,
            'duration': self.duration,
            'memory_usage': self.memory_usage,
            'gpu_usage': self.gpu_usage,
            'throughput': self.throughput,
            'latency': self.latency,
            'error_rate': self.error_rate,
            'additional_metrics': self.additional_metrics
        }


class PerformanceMonitor:
    """Monitors system performance during benchmarking"""

    def __init__(self):
        self.start_time = None
        self.measurements = []
        self.monitoring = False
        self._setup_monitoring()

    def _setup_monitoring(self):
        """Setup monitoring capabilities"""
        self.has_gpu = torch.cuda.is_available()
        self.process = psutil.Process()

    async def start_monitoring(self):
        """Start performance monitoring"""
        self.start_time = time.time()
        self.monitoring = True
        asyncio.create_task(self._monitor_continuously())

    async def stop_monitoring(self) -> Dict[str, float]:
        """Stop monitoring and return results"""
        self.monitoring = False
        duration = time.time() - self.start_time
        return self._calculate_statistics(duration)

    async def _monitor_continuously(self):
        """Continuously monitor system metrics"""
        while self.monitoring:
            try:
                cpu_percent = psutil.cpu_percent(interval=1)
                memory_info = self.process.memory_info()

                measurement = {
                    'timestamp': time.time(),
                    'cpu_percent': cpu_percent,
                    'memory_rss': memory_info.rss,
                    'memory_vms': memory_info.vms,
                }

                if self.has_gpu:
                    measurement['gpu_memory'] = torch.cuda.memory_allocated()
                    measurement['gpu_utilization'] = torch.cuda.utilization()

                self.measurements.append(measurement)
                await asyncio.sleep(0.1)  # Adjust frequency as needed

            except Exception as e:
                logger.error(f"Error in monitoring: {e}")
                await asyncio.sleep(1)

    def _calculate_statistics(self, duration: float) -> Dict[str, float]:
        """Calculate statistics from measurements"""
        if not self.measurements:
            return {}

        stats = {
            'duration': duration,
            'cpu_average': sum(m['cpu_percent'] for m in self.measurements) / len(self.measurements),
            'memory_max': max(m['memory_rss'] for m in self.measurements),
            'memory_average': sum(m['memory_rss'] for m in self.measurements) / len(self.measurements),
        }

        if self.has_gpu:
            stats.update({
                'gpu_memory_max': max(m['gpu_memory'] for m in self.measurements),
                'gpu_memory_average': sum(m['gpu_memory'] for m in self.measurements) / len(self.measurements),
                'gpu_utilization_average': sum(m['gpu_utilization'] for m in self.measurements) / len(self.measurements)
            })

        return stats


class Benchmarker:
    """Handles benchmarking of optimized processors"""

    def __init__(self, save_dir: str = "benchmarks"):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        self.monitor = PerformanceMonitor()
        self.results = []

    async def run_benchmark(
        self,
        name: str,
        func: Callable,
        args: tuple = (),
        kwargs: dict = None,
        iterations: int = 1,
        warmup_iterations: int = 1
    ) -> BenchmarkResult:
        """Run benchmark on a function"""
        kwargs = kwargs or {}
        result = BenchmarkResult(
            name=name,
            start_time=datetime.now()
        )

        try:
            # Warmup
            for _ in range(warmup_iterations):
                await func(*args, **kwargs)

            # Start monitoring
            await self.monitor.start_monitoring()

            # Run benchmark
            errors = 0
            latencies = []
            start_time = time.time()
            func_result = None  # Store the actual function result

            for i in range(iterations):
                try:
                    iter_start = time.time()
                    func_result = await func(*args, **kwargs)  # Store last result
                    latencies.append(time.time() - iter_start)
                except Exception as e:
                    logger.error(f"Error in iteration {i}: {e}")
                    errors += 1

            # Calculate metrics
            duration = time.time() - start_time
            stats = await self.monitor.stop_monitoring()

            result.end_time = datetime.now()
            result.duration = duration
            result.result = func_result  # Store the function result
            result.throughput = (iterations - errors) / duration
            result.error_rate = errors / iterations
            result.latency = {
                'min': min(latencies),
                'max': max(latencies),
                'avg': sum(latencies) / len(latencies)
            }
            result.memory_usage = {
                'max': stats.get('memory_max', 0),
                'average': stats.get('memory_average', 0)
            }
            if stats.get('gpu_memory_max'):
                result.gpu_usage = {
                    'memory_max': stats['gpu_memory_max'],
                    'memory_average': stats['gpu_memory_average'],
                    'utilization': stats['gpu_utilization_average']
                }

            self.results.append(result)
            self._save_result(result)

            return result

        except Exception as e:
            logger.error(f"Benchmark error: {e}")
            result.end_time = datetime.now()
            result.error_rate = 1.0
            return result

    def _save_result(self, result: BenchmarkResult):
        """Save benchmark result to file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = self.save_dir / f"benchmark_{result.name}_{timestamp}.json"

        with open(filename, 'w') as f:
            json.dump(result.to_dict(), f, indent=2)

    def compare_results(self, baseline_name: str, optimized_name: str) -> Dict[str, float]:
        """Compare baseline and optimized results"""
        baseline = next((r for r in self.results if r.name == baseline_name), None)
        optimized = next((r for r in self.results if r.name == optimized_name), None)

        if not baseline or not optimized:
            raise ValueError("Missing baseline or optimized results")

        return {
            'speedup': baseline.duration / optimized.duration,
            'memory_reduction': 1 - (optimized.memory_usage['average'] / baseline.memory_usage['average']),
            'throughput_improvement': (optimized.throughput / baseline.throughput) - 1,
            'latency_improvement': 1 - (optimized.latency['avg'] / baseline.latency['avg'])
        }


# Example usage:
async def benchmark_processors():
    benchmarker = Benchmarker()

    # Benchmark LLM Processor
    llm_baseline = LLMProcessor(config)
    llm_optimized = OptimizedLLMProcessor(config)

    # Run benchmarks
    await benchmarker.run_benchmark(
        name="llm_baseline",
        func=llm_baseline.process,
        args=("test prompt",),
        iterations=100
    )

    await benchmarker.run_benchmark(
        name="llm_optimized",
        func=llm_optimized.process,
        args=("test prompt",),
        iterations=100
    )

    # Compare results
    comparison = benchmarker.compare_results("llm_baseline", "llm_optimized")
    print(f"Optimization improvements: {comparison}")