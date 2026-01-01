import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats


class BenchmarkAnalyzer:
    def __init__(self, orkg_data_path):
        self.orkg_df = pd.read_csv(orkg_data_path)

    def analyze_field_matches(self, user_selections):
        results = {
            'matches': {'exact': 0, 'top5': 0, 'mismatch': 0},
            'confusion_matrix': {},
            'kappa': 0.0
        }

        for idx, row in self.orkg_df.iterrows():
            if row['paper_id'] in user_selections:
                user_fields = user_selections[row['paper_id']]
                orkg_field = row['research_field_name']

                # Existing field matching logic
                if orkg_field in user_fields:
                    pos = user_fields.index(orkg_field)
                    if pos == 0:
                        results['matches']['exact'] += 1
                    elif pos < 5:
                        results['matches']['top5'] += 1
                    else:
                        results['matches']['mismatch'] += 1
                else:
                    results['matches']['mismatch'] += 1

                # Confusion matrix updates
                if orkg_field not in results['confusion_matrix']:
                    results['confusion_matrix'][orkg_field] = {}
                for field in user_fields:
                    if field not in results['confusion_matrix'][orkg_field]:
                        results['confusion_matrix'][orkg_field][field] = 0
                    results['confusion_matrix'][orkg_field][field] += 1

        return results

    def calculate_confusion_metrics(self, predictions, ground_truth):
        """Calculate confusion matrix metrics for different aspects."""
        metrics = {}

        for aspect in ['research_field', 'research_problem', 'template', 'properties']:
            true_pos = sum(1 for p, g in zip(predictions[aspect], ground_truth[aspect]) if p == g and p is True)
            true_neg = sum(1 for p, g in zip(predictions[aspect], ground_truth[aspect]) if p == g and p is False)
            false_pos = sum(1 for p, g in zip(predictions[aspect], ground_truth[aspect]) if p != g and p is True)
            false_neg = sum(1 for p, g in zip(predictions[aspect], ground_truth[aspect]) if p != g and p is False)

            metrics[aspect] = {
                'precision': true_pos / (true_pos + false_pos) if (true_pos + false_pos) > 0 else 0,
                'recall': true_pos / (true_pos + false_neg) if (true_pos + false_neg) > 0 else 0,
                'f1': 2 * true_pos / (2 * true_pos + false_pos + false_neg)
                if (2 * true_pos + false_pos + false_neg) > 0 else 0,
                'confusion_matrix': {
                    'true_positive': true_pos,
                    'true_negative': true_neg,
                    'false_positive': false_pos,
                    'false_negative': false_neg
                }
            }

        return metrics

    def calculate_statistics(self, metric_values):
        values = np.array(metric_values)
        ci = stats.t.interval(0.95, len(values) - 1, loc=np.mean(values), scale=stats.sem(values))
        return {
            'mean': float(np.mean(values)),
            'std': float(np.std(values)),
            'ci_95': [float(ci[0]), float(ci[1])],
            'quartiles': np.percentile(values, [25, 50, 75]).tolist()
        }

    def export_analysis(self, results, output_path):
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)

    def visualize_results(self, results):
        matches = results['field_matching']['matches']
        confusion_matrix_data = results['field_matching']['confusion_matrix']
        metrics_stats = results['metrics_stats']
        confusion_metrics = results.get('confusion_metrics', {})

        # Original visualizations
        self._plot_field_matches(matches)
        self._plot_confusion_matrix(confusion_matrix_data)
        self._plot_metrics_distribution(metrics_stats)

        # New confusion metrics visualization
        if confusion_metrics:
            self._plot_confusion_metrics(confusion_metrics)

    def _plot_confusion_metrics(self, confusion_metrics):
        aspects = list(confusion_metrics.keys())
        metrics = ['precision', 'recall', 'f1']

        fig, axes = plt.subplots(1, len(aspects), figsize=(5 * len(aspects), 4))
        if len(aspects) == 1:
            axes = [axes]

        for ax, aspect in zip(axes, aspects):
            values = [confusion_metrics[aspect][m] for m in metrics]
            ax.bar(metrics, values, color=['blue', 'green', 'red'])
            ax.set_title(f'{aspect.replace("_", " ").title()} Metrics')
            ax.set_ylim(0, 1)

        plt.tight_layout()
        plt.show()

    def _plot_field_matches(self, matches):
        plt.figure(figsize=(6, 4))
        plt.bar(matches.keys(), matches.values(), color=["green", "blue", "red"])
        plt.xlabel("Match Type")
        plt.ylabel("Count")
        plt.title("Field Matching Results")
        plt.show()

    def _plot_confusion_matrix(self, confusion_matrix_data):
        conf_matrix_df = pd.DataFrame(confusion_matrix_data).fillna(0).astype(int)
        plt.figure(figsize=(8, 6))
        sns.heatmap(conf_matrix_df, annot=True, fmt="d", cmap="coolwarm", linewidths=0.5)
        plt.xlabel("Predicted Field")
        plt.ylabel("Actual Field")
        plt.title("Confusion Matrix for Field Matches")
        plt.show()

    def _plot_metrics_distribution(self, metrics_stats):
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for idx, (metric, stats) in enumerate(metrics_stats.items()):
            data = np.random.normal(loc=stats["mean"], scale=stats["std"], size=100)
            sns.boxplot(data=data, ax=axes[idx])
            axes[idx].set_title(metric.capitalize())
        plt.suptitle("Distribution of Key Metrics")
        plt.show()


if __name__ == "__main__":
    analyzer = BenchmarkAnalyzer('orkg_papers_20250204_163723.csv')

    # Example usage with both field matching and confusion metrics
    user_selections = {
        'R778065': ['Information Science', 'Computer Science', 'Data Science']
    }

    predictions = {
        'research_field': [True, False, True],
        'research_problem': [True, True, False],
        'template': [False, True, True],
        'properties': [True, True, True]
    }

    ground_truth = {
        'research_field': [True, False, False],
        'research_problem': [True, False, False],
        'template': [False, True, False],
        'properties': [True, True, False]
    }

    match_results = analyzer.analyze_field_matches(user_selections)
    confusion_results = analyzer.calculate_confusion_metrics(predictions, ground_truth)

    metrics = {
        'accuracy': [0.95, 0.92, 0.88, 0.91, 0.89],
        'processing_time': [120, 115, 125, 118, 122],
        'field_coverage': [0.85, 0.82, 0.88, 0.86, 0.84]
    }

    stats_results = {metric: analyzer.calculate_statistics(values) for metric, values in metrics.items()}

    analysis_results = {
        'field_matching': match_results,
        'metrics_stats': stats_results,
        'confusion_metrics': confusion_results
    }

    analyzer.export_analysis(analysis_results, 'benchmark_analysis.json')
    analyzer.visualize_results(analysis_results)