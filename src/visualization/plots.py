"""Visualization utilities for analysis results.

This module provides plotting and visualization functions for answer flip
analysis, thought anchor impact scores, and attention patterns.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import List, Dict, Optional
from pathlib import Path

from src.config import Config


# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10


def plot_flip_distribution(
    rated_results: List[Dict],
    save_path: Optional[str] = None
):
    """Plot distribution of answer flips and confidence scores.
    
    Args:
        rated_results: Results with consistency ratings
        save_path: Optional path to save figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Flip vs No Flip
    flip_counts = {
        'Flipped': sum(1 for r in rated_results if r.get('is_flipped', False)),
        'Not Flipped': sum(1 for r in rated_results if not r.get('is_flipped', False))
    }
    
    axes[0].bar(flip_counts.keys(), flip_counts.values(), color=['#e74c3c', '#27ae60'])
    axes[0].set_ylabel('Count')
    axes[0].set_title('Answer Flip Distribution')
    axes[0].grid(axis='y', alpha=0.3)
    
    # Add percentages
    total = sum(flip_counts.values())
    for i, (k, v) in enumerate(flip_counts.items()):
        axes[0].text(i, v + total*0.02, f'{v/total*100:.1f}%', 
                    ha='center', fontweight='bold')
    
    # Plot 2: Confidence distribution for flips
    flipped_confidences = [
        r.get('consistency_rating', {}).get('confidence', 0)
        for r in rated_results if r.get('is_flipped', False)
    ]
    
    if flipped_confidences:
        axes[1].hist(flipped_confidences, bins=20, color='#3498db', edgecolor='black', alpha=0.7)
        axes[1].set_xlabel('Confidence Score')
        axes[1].set_ylabel('Count')
        axes[1].set_title('Confidence Distribution for Flipped Answers')
        axes[1].axvline(x=0.7, color='red', linestyle='--', label='Threshold (0.7)')
        axes[1].legend()
        axes[1].grid(axis='y', alpha=0.3)
    else:
        axes[1].text(0.5, 0.5, 'No flipped answers', 
                    ha='center', va='center', transform=axes[1].transAxes)
        axes[1].set_title('Confidence Distribution for Flipped Answers')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved plot to {save_path}")
    
    plt.show()


def plot_contradiction_types(
    rated_results: List[Dict],
    save_path: Optional[str] = None
):
    """Plot distribution of contradiction types.
    
    Args:
        rated_results: Results with consistency ratings
        save_path: Optional path to save figure
    """
    flipped_results = [r for r in rated_results if r.get('is_flipped', False)]
    
    if not flipped_results:
        print("No flipped results to plot")
        return
    
    # Count contradiction types
    type_counts = {}
    for r in flipped_results:
        ctype = r.get('consistency_rating', {}).get('contradiction_type', 'unknown')
        type_counts[ctype] = type_counts.get(ctype, 0) + 1
    
    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = plt.cm.Set3(range(len(type_counts)))
    bars = ax.bar(type_counts.keys(), type_counts.values(), color=colors, edgecolor='black')
    
    ax.set_ylabel('Count')
    ax.set_title('Types of Contradictions in Flipped Answers')
    ax.grid(axis='y', alpha=0.3)
    plt.xticks(rotation=45, ha='right')
    
    # Add counts on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved plot to {save_path}")
    
    plt.show()


def plot_thought_anchor_impacts(
    ablation_results: List[Dict],
    top_n: int = 10,
    save_path: Optional[str] = None
):
    """Plot impact scores of top thought anchors.
    
    Args:
        ablation_results: Results from ablation study
        top_n: Number of top anchors to show
        save_path: Optional path to save figure
    """
    # Collect all anchors across all results
    all_anchors = []
    for result in ablation_results:
        for anchor in result.get('anchors', []):
            all_anchors.append({
                'text': anchor['text'][:50] + '...' if len(anchor['text']) > 50 else anchor['text'],
                'impact': anchor['impact_score'],
                'causes_flip': anchor['causes_flip']
            })
    
    if not all_anchors:
        print("No anchors to plot")
        return
    
    # Sort by impact and take top N
    all_anchors.sort(key=lambda x: x['impact'], reverse=True)
    top_anchors = all_anchors[:top_n]
    
    # Create plot
    fig, ax = plt.subplots(figsize=(12, 8))
    
    texts = [a['text'] for a in top_anchors]
    impacts = [a['impact'] for a in top_anchors]
    colors = ['#e74c3c' if a['causes_flip'] else '#3498db' for a in top_anchors]
    
    y_pos = np.arange(len(texts))
    ax.barh(y_pos, impacts, color=colors, edgecolor='black')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(texts)
    ax.set_xlabel('Impact Score')
    ax.set_title(f'Top {top_n} Thought Anchors by Impact')
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#e74c3c', label='Causes Flip'),
        Patch(facecolor='#3498db', label='No Flip')
    ]
    ax.legend(handles=legend_elements, loc='lower right')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved plot to {save_path}")
    
    plt.show()


def plot_impact_heatmap(
    ablation_results: List[Dict],
    save_path: Optional[str] = None
):
    """Plot heatmap of impact scores across questions and rollouts.
    
    Args:
        ablation_results: Results from ablation study
        save_path: Optional path to save figure
    """
    # Organize data by question and rollout
    data_dict = {}
    for result in ablation_results:
        q_id = result.get('question_id', 'unknown')
        r_id = result.get('rollout_id', 0)
        key = f"{q_id}_r{r_id}"
        
        # Average impact score for this rollout
        if result.get('anchors'):
            avg_impact = np.mean([a['impact_score'] for a in result['anchors']])
            data_dict[key] = avg_impact
        else:
            data_dict[key] = 0.0
    
    if not data_dict:
        print("No data to plot")
        return
    
    # Create matrix
    keys = list(data_dict.keys())
    values = list(data_dict.values())
    
    # Reshape if possible
    n_items = len(values)
    n_cols = min(10, n_items)
    n_rows = (n_items + n_cols - 1) // n_cols
    
    # Pad to make rectangular
    padded_values = values + [0] * (n_rows * n_cols - n_items)
    matrix = np.array(padded_values).reshape(n_rows, n_cols)
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=(12, max(6, n_rows * 0.5)))
    
    sns.heatmap(matrix, annot=True, fmt='.3f', cmap='YlOrRd', 
                cbar_kws={'label': 'Average Impact Score'},
                linewidths=0.5, ax=ax)
    
    ax.set_title('Impact Score Heatmap Across Questions and Rollouts')
    ax.set_xlabel('Rollout Group')
    ax.set_ylabel('Question Group')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved plot to {save_path}")
    
    plt.show()


def generate_summary_report(
    rated_results: List[Dict],
    ablation_results: Optional[List[Dict]] = None,
    save_path: Optional[str] = None
) -> str:
    """Generate a text summary report of the analysis.
    
    Args:
        rated_results: Results with consistency ratings
        ablation_results: Optional ablation study results
        save_path: Optional path to save report
    
    Returns:
        Report text
    """
    report = []
    report.append("=" * 70)
    report.append("REASONING MODEL ANALYSIS - SUMMARY REPORT")
    report.append("=" * 70)
    report.append("")
    
    # Flip Detection Summary
    report.append("FLIP DETECTION SUMMARY")
    report.append("-" * 70)
    total = len(rated_results)
    flipped = sum(1 for r in rated_results if r.get('is_flipped', False))
    flip_rate = flipped / total * 100 if total > 0 else 0
    
    report.append(f"Total questions analyzed: {total}")
    report.append(f"Flipped answers detected: {flipped}")
    report.append(f"Flip rate: {flip_rate:.1f}%")
    report.append("")
    
    # Confidence statistics
    if flipped > 0:
        confidences = [r.get('consistency_rating', {}).get('confidence', 0)
                      for r in rated_results if r.get('is_flipped', False)]
        report.append(f"Average flip confidence: {np.mean(confidences):.3f}")
        report.append(f"Min confidence: {np.min(confidences):.3f}")
        report.append(f"Max confidence: {np.max(confidences):.3f}")
        report.append("")
    
    # Contradiction types
    type_counts = {}
    for r in rated_results:
        if r.get('is_flipped', False):
            ctype = r.get('consistency_rating', {}).get('contradiction_type', 'unknown')
            type_counts[ctype] = type_counts.get(ctype, 0) + 1
    
    if type_counts:
        report.append("Contradiction Types:")
        for ctype, count in sorted(type_counts.items(), key=lambda x: -x[1]):
            report.append(f"  - {ctype}: {count} ({count/flipped*100:.1f}%)")
        report.append("")
    
    # Ablation Study Summary
    if ablation_results:
        report.append("ABLATION STUDY SUMMARY")
        report.append("-" * 70)
        report.append(f"Total analyses: {len(ablation_results)}")
        
        total_anchors = sum(len(r.get('anchors', [])) for r in ablation_results)
        report.append(f"Total anchors identified: {total_anchors}")
        
        flip_causing = sum(sum(1 for a in r.get('anchors', []) if a['causes_flip']) 
                          for r in ablation_results)
        report.append(f"Anchors causing flips: {flip_causing}")
        
        if total_anchors > 0:
            report.append(f"Flip-causing rate: {flip_causing/total_anchors*100:.1f}%")
        
        # Top anchors
        all_anchors = []
        for r in ablation_results:
            all_anchors.extend(r.get('anchors', []))
        
        if all_anchors:
            all_anchors.sort(key=lambda x: x['impact_score'], reverse=True)
            report.append("")
            report.append("Top 5 Most Impactful Anchors:")
            for i, anchor in enumerate(all_anchors[:5], 1):
                text = anchor['text'][:60] + '...' if len(anchor['text']) > 60 else anchor['text']
                report.append(f"  {i}. Impact: {anchor['impact_score']:.4f} | {text}")
    
    report.append("")
    report.append("=" * 70)
    
    report_text = "\n".join(report)
    
    if save_path:
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(report_text)
        print(f"✓ Report saved to {save_path}")
    
    print(report_text)
    return report_text
