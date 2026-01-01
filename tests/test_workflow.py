import asyncio
import json
from datetime import datetime
from src.utils.benchmarking import Benchmarker
from src.utils.visualization import MetricsVisualizer
from src.data_processing.rag_processor import OptimizedRAGProcessor
from src.data_processing.property_processor import PropertyProcessor
from src.utils.monitoring import PropertyProcessingMetrics
from src.data_processing.orkg_integration import ORKGIntegration
from src.config_loader import config


async def run_workflow_test():
    """Run complete workflow test with benchmarking and visualization"""

    # Initialize components
    benchmarker = Benchmarker(save_dir="../src/benchmark_results")
    visualizer = MetricsVisualizer(dark_mode=True)
    metrics = PropertyProcessingMetrics()

    # Sample paper content (replace with actual content)
    test_url = "YOUR_TEST_URL_OR_DOI"

    # Initialize processors
    orkg_integration = ORKGIntegration()
    rag_processor = OptimizedRAGProcessor(config)
    property_processor = PropertyProcessor(config)

    try:
        print("Starting workflow test...")

        # 1. Test template property extraction
        template_result = await benchmarker.run_benchmark(
            name="template_property_extraction",
            func=orkg_integration.fetch_template_properties,
            args=("template_id", None),  # Replace with actual template ID
            iterations=1
        )
        print(f"Template properties extracted in {template_result.duration:.2f}s")

        # 2. Test property description processing
        properties = template_result.data.get('properties', [])
        property_results = []

        for prop in properties:
            result = await benchmarker.run_benchmark(
                name=f"property_processing_{prop['id']}",
                func=property_processor.process_property,
                args=(prop['id'], {'text': 'sample text'}, metrics),
                iterations=1
            )
            property_results.append(result)

        print(f"Processed {len(property_results)} properties")

        # 3. Test RAG processing
        rag_result = await benchmarker.run_benchmark(
            name="rag_processing",
            func=rag_processor.process_paper_with_template,
            args=("paper content", "template", "research problem", "research field", metrics),
            iterations=1
        )
        print(f"RAG processing completed in {rag_result.duration:.2f}s")

        # Create visualizations
        print("Generating visualizations...")

        # Performance dashboard
        visualizer.create_performance_dashboard(
            metrics=metrics.get_summary(),
            save_path="visualizations/performance_dashboard.html"
        )

        # Trend analysis
        visualizer.create_trend_analysis_plot(
            metrics=metrics.get_summary(),
            save_path="visualizations/trend_analysis.png"
        )

        # Save benchmark results
        results_path = f"benchmark_results/workflow_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(results_path, 'w') as f:
            json.dump({
                'template_extraction': template_result.to_dict(),
                'property_processing': [r.to_dict() for r in property_results],
                'rag_processing': rag_result.to_dict()
            }, f, indent=2)

        print(f"Results saved to {results_path}")

        # Print optimization statistics
        print("\nOptimization Statistics:")
        print(json.dumps(rag_processor.get_optimization_stats(), indent=2))

        return {
            'success': True,
            'metrics': metrics.get_summary(),
            'benchmark_results': {
                'template_extraction': template_result.to_dict(),
                'property_processing': [r.to_dict() for r in property_results],
                'rag_processing': rag_result.to_dict()
            }
        }

    except Exception as e:
        print(f"Error in workflow test: {e}")
        return {
            'success': False,
            'error': str(e)
        }


# Run the test
if __name__ == "__main__":
    print("Starting workflow test with benchmarking and visualization...")
    result = asyncio.run(run_workflow_test())

    if result['success']:
        print("\nTest completed successfully!")
        print("\nSummary:")
        print(f"Total processing time: {result['metrics']['duration']:.2f}s")
        print(f"Properties processed: {result['metrics']['properties_found']}")
        print(f"Cache hit ratio: {result['metrics']['cache_effectiveness']['hit_ratio']:.2%}")
        print("\nCheck the visualization files in the 'visualizations' directory")
    else:
        print(f"\nTest failed: {result['error']}")