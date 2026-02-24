#!/usr/bin/env python
"""
Compare and evaluate inference results from different configurations.

This script compares:
1. With context vs Without context
2. Different LoRA adapters
3. With images vs Without images

Usage:
    python evaluate_inference_results.py --results-dir data/inference_results/
    python evaluate_inference_results.py --file1 results_with_context.json --file2 results_without_context.json
    python evaluate_inference_results.py --ground-truth data/fullfact_dataset/fullfact_with_reasoning.jsonl
"""

import argparse
import json
import os
import re
from typing import List, Dict, Tuple, Optional
from collections import defaultdict

# Text generation evaluation metrics
try:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    from nltk.tokenize import word_tokenize
    import nltk
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False
    print("Warning: nltk not available, BLEU score will be skipped")

try:
    from rouge_score import rouge_scorer
    ROUGE_AVAILABLE = True
except ImportError:
    ROUGE_AVAILABLE = False
    print("Warning: rouge-score not available, ROUGE will be skipped")


# ============== Ground Truth Loading ==============

def load_ground_truth_from_fullfact(path: str) -> Dict[str, Dict]:
    """
    Load ground truth data from fullfact_with_reasoning.jsonl.
    
    Returns:
        Dictionary mapping claim_id -> {claim, label, answer}
    """
    ground_truth = {}
    skipped = 0
    
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as e:
                skipped += 1
                if skipped <= 3:
                    print(f"  Warning: skipping line {line_num} (JSON error: {e})")
                continue
            claim_id = item.get('claim_id', '')
            ground_truth[claim_id] = {
                'claim': item.get('claim', ''),
                'label': item.get('label', ''),
                'answer': item.get('answer', ''),
                'image': item.get('image', '')
            }
    
    if skipped:
        print(f"  Warning: skipped {skipped} malformed lines out of {line_num}")
    
    return ground_truth


def load_ground_truth_from_test_data(path: str) -> Dict[str, Dict]:
    """
    Load ground truth from Qwen test data JSON.
    Extract claim_id from image filename.
    
    Returns:
        Dictionary mapping claim_id -> {claim, ground_truth}
    """
    ground_truth = {}
    
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    for item in data:
        try:
            messages = item['messages']
            user_content = messages[0]['content']
            assistant_content = messages[1]['content']
            
            # Extract image path and claim_id
            image_path = ''
            claim_text = ''
            for c in user_content:
                if c['type'] == 'image':
                    image_path = c['image']
                elif c['type'] == 'text':
                    text = c['text']
                    if 'Claim:' in text:
                        claim_text = text.split('Claim:')[1].split('\n')[0].strip()
            
            # Extract claim_id from image filename
            # Format: blur_HASH_0.png
            if image_path:
                filename = os.path.basename(image_path)
                match = re.search(r'blur_([a-f0-9]+)_', filename)
                if match:
                    claim_id = match.group(1)
                else:
                    # Use full filename as fallback
                    claim_id = filename
            else:
                claim_id = claim_text[:64]  # Use claim text as ID
            
            # Get ground truth answer
            gt_answer = ''
            for c in assistant_content:
                if c['type'] == 'text':
                    gt_answer = c['text']
                    break
            
            ground_truth[claim_id] = {
                'claim': claim_text,
                'ground_truth': gt_answer,
                'label': extract_verdict(gt_answer)
            }
            
        except (KeyError, IndexError) as e:
            continue
    
    return ground_truth


def extract_claim_id_from_prediction(prediction: Dict) -> str:
    """
    Extract claim_id from a prediction result.
    Try multiple sources: id field, claim text hash, image path.
    """
    # Direct id field
    if 'id' in prediction and prediction['id']:
        return prediction['id']
    
    # Extract from image_path if present
    image_path = prediction.get('image_path', '')
    if image_path:
        filename = os.path.basename(image_path)
        match = re.search(r'blur_([a-f0-9]+)_', filename)
        if match:
            return match.group(1)
    
    # Use claim text to match
    claim = prediction.get('claim', '')
    return claim  # Will be matched by claim text later


# ============== Text Generation Metrics (BLEU & ROUGE) ==============

def calculate_bleu_score(prediction: str, reference: str) -> Dict[str, float]:
    """
    Calculate BLEU score between prediction and reference.
    
    Returns:
        Dictionary with BLEU-1 through BLEU-4 scores
    """
    if not NLTK_AVAILABLE:
        return {'bleu_1': 0, 'bleu_2': 0, 'bleu_3': 0, 'bleu_4': 0}
    
    try:
        # Tokenize
        pred_tokens = word_tokenize(prediction.lower())
        ref_tokens = word_tokenize(reference.lower())
        
        if len(pred_tokens) == 0 or len(ref_tokens) == 0:
            return {'bleu_1': 0, 'bleu_2': 0, 'bleu_3': 0, 'bleu_4': 0}
        
        # Use smoothing to handle short sentences
        smoothie = SmoothingFunction().method1
        
        # Calculate BLEU scores with different n-gram weights
        bleu_1 = sentence_bleu([ref_tokens], pred_tokens, weights=(1, 0, 0, 0), smoothing_function=smoothie)
        bleu_2 = sentence_bleu([ref_tokens], pred_tokens, weights=(0.5, 0.5, 0, 0), smoothing_function=smoothie)
        bleu_3 = sentence_bleu([ref_tokens], pred_tokens, weights=(0.33, 0.33, 0.34, 0), smoothing_function=smoothie)
        bleu_4 = sentence_bleu([ref_tokens], pred_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie)
        
        return {
            'bleu_1': bleu_1,
            'bleu_2': bleu_2,
            'bleu_3': bleu_3,
            'bleu_4': bleu_4
        }
    except Exception as e:
        return {'bleu_1': 0, 'bleu_2': 0, 'bleu_3': 0, 'bleu_4': 0, 'error': str(e)}


def calculate_rouge_score(prediction: str, reference: str) -> Dict[str, float]:
    """
    Calculate ROUGE scores between prediction and reference.
    
    Returns:
        Dictionary with ROUGE-1, ROUGE-2, ROUGE-L scores (F1)
    """
    if not ROUGE_AVAILABLE:
        return {'rouge_1': 0, 'rouge_2': 0, 'rouge_l': 0}
    
    try:
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        scores = scorer.score(reference, prediction)
        
        return {
            'rouge_1': scores['rouge1'].fmeasure,
            'rouge_2': scores['rouge2'].fmeasure,
            'rouge_l': scores['rougeL'].fmeasure
        }
    except Exception as e:
        return {'rouge_1': 0, 'rouge_2': 0, 'rouge_l': 0, 'error': str(e)}


def calculate_text_generation_metrics(
    predictions: List[str], 
    references: List[str]
) -> Dict[str, float]:
    """
    Calculate aggregate BLEU and ROUGE scores for a list of predictions.
    
    Args:
        predictions: List of predicted texts
        references: List of reference (ground truth) texts
    
    Returns:
        Dictionary with average BLEU and ROUGE scores
    """
    if len(predictions) != len(references):
        return {'error': 'Prediction and reference lists have different lengths'}
    
    if len(predictions) == 0:
        return {'error': 'Empty prediction list'}
    
    # Aggregate scores
    bleu_scores = {'bleu_1': [], 'bleu_2': [], 'bleu_3': [], 'bleu_4': []}
    rouge_scores = {'rouge_1': [], 'rouge_2': [], 'rouge_l': []}
    
    for pred, ref in zip(predictions, references):
        # Calculate BLEU
        bleu = calculate_bleu_score(pred, ref)
        for k in bleu_scores.keys():
            if k in bleu:
                bleu_scores[k].append(bleu[k])
        
        # Calculate ROUGE
        rouge = calculate_rouge_score(pred, ref)
        for k in rouge_scores.keys():
            if k in rouge:
                rouge_scores[k].append(rouge[k])
    
    # Calculate averages
    avg_metrics = {}
    
    for k, v in bleu_scores.items():
        avg_metrics[f'avg_{k}'] = sum(v) / len(v) if v else 0
    
    for k, v in rouge_scores.items():
        avg_metrics[f'avg_{k}'] = sum(v) / len(v) if v else 0
    
    avg_metrics['num_samples'] = len(predictions)
    avg_metrics['nltk_available'] = NLTK_AVAILABLE
    avg_metrics['rouge_available'] = ROUGE_AVAILABLE
    
    return avg_metrics


def load_results(path: str) -> List[Dict]:
    """Load inference results from JSON file."""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def extract_verdict(text: str) -> str:
    """
    Extract verdict (True/False/Misleading/etc.) from prediction text.
    Returns normalized verdict string.
    """
    text_lower = text.lower().strip()
    
    # Check for explicit verdicts at the start
    if text_lower.startswith('true'):
        return 'TRUE'
    elif text_lower.startswith('false'):
        return 'FALSE'
    elif text_lower.startswith('misleading'):
        return 'MISLEADING'
    elif text_lower.startswith('mixture') or text_lower.startswith('mixed'):
        return 'MIXED'
    elif text_lower.startswith('unverifiable') or text_lower.startswith('unproven'):
        return 'UNVERIFIABLE'
    
    # Check for verdict patterns anywhere in text
    verdict_patterns = [
        (r'\b(is|are|was|were)\s+true\b', 'TRUE'),
        (r'\b(is|are|was|were)\s+false\b', 'FALSE'),
        (r'\b(is|are|was|were)\s+misleading\b', 'MISLEADING'),
        (r'\bverdict[:\s]+true\b', 'TRUE'),
        (r'\bverdict[:\s]+false\b', 'FALSE'),
        (r'\bthe claim is true\b', 'TRUE'),
        (r'\bthe claim is false\b', 'FALSE'),
        (r'\bthis claim is true\b', 'TRUE'),
        (r'\bthis claim is false\b', 'FALSE'),
    ]
    
    for pattern, verdict in verdict_patterns:
        if re.search(pattern, text_lower):
            return verdict
    
    return 'UNKNOWN'


def extract_ground_truth_verdict(text: str) -> str:
    """Extract verdict from ground truth text."""
    return extract_verdict(text)


def calculate_metrics(predictions: List[str], references: List[str]) -> Dict:
    """
    Calculate evaluation metrics.
    
    Returns:
        Dictionary with accuracy, precision, recall, F1 for each class
    """
    # Verdict distribution
    pred_dist = defaultdict(int)
    ref_dist = defaultdict(int)
    
    for p in predictions:
        pred_dist[p] += 1
    for r in references:
        ref_dist[r] += 1
    
    # Accuracy (exact match on verdict)
    correct = sum(1 for p, r in zip(predictions, references) if p == r)
    total = len(predictions)
    accuracy = correct / total if total > 0 else 0
    
    # Per-class metrics
    classes = set(predictions + references)
    class_metrics = {}
    
    for cls in classes:
        tp = sum(1 for p, r in zip(predictions, references) if p == cls and r == cls)
        fp = sum(1 for p, r in zip(predictions, references) if p == cls and r != cls)
        fn = sum(1 for p, r in zip(predictions, references) if p != cls and r == cls)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        class_metrics[cls] = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'count': ref_dist[cls]
        }
    
    return {
        'accuracy': accuracy,
        'correct': correct,
        'total': total,
        'prediction_distribution': dict(pred_dist),
        'reference_distribution': dict(ref_dist),
        'class_metrics': class_metrics
    }


def compare_two_results(
    results1: List[Dict],
    results2: List[Dict],
    name1: str = "Config 1",
    name2: str = "Config 2"
) -> Dict:
    """
    Compare two sets of inference results.
    
    Returns:
        Comparison statistics and differences
    """
    # Build index by claim
    index1 = {r.get('claim', ''): r for r in results1}
    index2 = {r.get('claim', ''): r for r in results2}
    
    common_claims = set(index1.keys()) & set(index2.keys())
    
    differences = []
    agreements = 0
    
    for claim in common_claims:
        r1 = index1[claim]
        r2 = index2[claim]
        
        pred1 = r1.get('prediction', '')
        pred2 = r2.get('prediction', '')
        
        verdict1 = extract_verdict(pred1)
        verdict2 = extract_verdict(pred2)
        
        if verdict1 == verdict2:
            agreements += 1
        else:
            differences.append({
                'claim': claim[:100] + '...' if len(claim) > 100 else claim,
                f'{name1}_verdict': verdict1,
                f'{name2}_verdict': verdict2,
                f'{name1}_preview': pred1[:200] + '...' if len(pred1) > 200 else pred1,
                f'{name2}_preview': pred2[:200] + '...' if len(pred2) > 200 else pred2,
            })
    
    return {
        'total_common': len(common_claims),
        'agreements': agreements,
        'disagreements': len(differences),
        'agreement_rate': agreements / len(common_claims) if common_claims else 0,
        'only_in_1': len(set(index1.keys()) - set(index2.keys())),
        'only_in_2': len(set(index2.keys()) - set(index1.keys())),
        'differences': differences[:20]  # Limit to first 20 differences
    }


def evaluate_with_ground_truth(
    results: List[Dict], 
    ground_truth: Optional[Dict[str, Dict]] = None
) -> Dict:
    """
    Evaluate results against ground truth.
    
    Args:
        results: List of prediction results
        ground_truth: Optional external ground truth dictionary (claim_id -> data)
    """
    predictions = []
    references = []
    matched_items = []
    unmatched_items = []
    
    # Build claim text index for ground truth (for fuzzy matching)
    gt_by_claim = {}
    if ground_truth:
        for claim_id, data in ground_truth.items():
            claim_text = data.get('claim', '').lower().strip()
            gt_by_claim[claim_text] = {**data, 'claim_id': claim_id}
    
    for r in results:
        pred = extract_verdict(r.get('prediction', ''))
        ref = None
        matched_gt = None
        
        # Try to find ground truth
        # Method 1: Direct id match
        claim_id = extract_claim_id_from_prediction(r)
        if ground_truth and claim_id in ground_truth:
            matched_gt = ground_truth[claim_id]
            ref = matched_gt.get('label', '')
        
        # Method 2: Match by claim text
        if ref is None and ground_truth:
            claim_text = r.get('claim', '').lower().strip()
            if claim_text in gt_by_claim:
                matched_gt = gt_by_claim[claim_text]
                ref = matched_gt.get('label', '')
            else:
                # Fuzzy match - check if claim is contained
                for gt_claim, gt_data in gt_by_claim.items():
                    if claim_text in gt_claim or gt_claim in claim_text:
                        matched_gt = gt_data
                        ref = matched_gt.get('label', '')
                        break
        
        # Method 3: Use inline ground_truth field
        if ref is None and 'ground_truth' in r and r['ground_truth']:
            ref = extract_verdict(r['ground_truth'])
        
        if ref:
            predictions.append(pred)
            references.append(ref.upper() if ref else 'UNKNOWN')
            matched_items.append({
                'claim': r.get('claim', '')[:100],
                'pred': pred,
                'ref': ref,
                'match': pred == ref.upper()
            })
        else:
            unmatched_items.append(r.get('claim', '')[:100])
    
    if not predictions:
        return {
            'error': 'No ground truth matches found',
            'unmatched_count': len(unmatched_items),
            'unmatched_samples': unmatched_items[:5]
        }
    
    metrics = calculate_metrics(predictions, references)
    metrics['matched_count'] = len(predictions)
    metrics['unmatched_count'] = len(unmatched_items)
    
    # Calculate macro-averaged and weighted-averaged F1
    if 'class_metrics' in metrics:
        f1_values = []
        weighted_f1_num = 0
        weighted_f1_den = 0
        for cls, cm in metrics['class_metrics'].items():
            f1_values.append(cm['f1'])
            weighted_f1_num += cm['f1'] * cm['count']
            weighted_f1_den += cm['count']
        metrics['macro_f1'] = sum(f1_values) / len(f1_values) if f1_values else 0
        metrics['weighted_f1'] = weighted_f1_num / weighted_f1_den if weighted_f1_den > 0 else 0
    
    # Calculate BLEU and ROUGE using the same matched GT from above
    prediction_texts = []
    reference_texts = []
    
    for item in matched_items:
        claim_text = item['claim'].lower().strip()
        # Find the original result and its matched GT answer
        for r in results:
            if r.get('claim', '')[:100] == item['claim'][:100]:
                pred_text = r.get('prediction', '')
                ref_text = ''
                # Find GT answer by claim_id first
                claim_id = extract_claim_id_from_prediction(r)
                if ground_truth and claim_id in ground_truth:
                    ref_text = ground_truth[claim_id].get('answer', '')
                # Fallback: match by claim text
                if not ref_text and ground_truth:
                    rc = r.get('claim', '').lower().strip()
                    for gid, gdata in ground_truth.items():
                        gc = gdata.get('claim', '').lower().strip()
                        if rc == gc or rc in gc or gc in rc:
                            ref_text = gdata.get('answer', '')
                            break
                if pred_text and ref_text:
                    prediction_texts.append(pred_text)
                    reference_texts.append(ref_text)
                break
    
    # Calculate text generation metrics
    if prediction_texts and reference_texts:
        text_metrics = calculate_text_generation_metrics(prediction_texts, reference_texts)
        metrics['text_generation_metrics'] = text_metrics
        metrics['text_eval_samples'] = len(prediction_texts)
    else:
        metrics['text_generation_metrics'] = {'error': 'No matching prediction-reference pairs found'}
        metrics['text_eval_samples'] = 0
    
    # Add sample predictions for review
    metrics['sample_matches'] = matched_items[:10]
    if unmatched_items:
        metrics['unmatched_samples'] = unmatched_items[:5]
    
    return metrics


def analyze_context_impact(results: List[Dict]) -> Dict:
    """
    Analyze the impact of context on predictions.
    """
    with_context = []
    without_context = []
    
    for r in results:
        # Check multiple indicators of context usage
        has_context = r.get('has_context', False)
        context_used = r.get('context_used', '')
        if not has_context and context_used:
            # context_used == 'None' or empty means no context
            has_context = context_used not in ('None', '', 'No external evidence available.')
        if not has_context:
            has_context = r.get('num_sources', 0) > 0 and context_used not in ('None', '')
        
        if has_context:
            with_context.append(r)
        else:
            without_context.append(r)
    
    return {
        'with_context_count': len(with_context),
        'without_context_count': len(without_context),
        'avg_sources_used': sum(r.get('num_sources', 0) for r in results) / len(results) if results else 0
    }


def generate_report(
    results_files: Dict[str, str],
    output_path: Optional[str] = None,
    ground_truth: Optional[Dict[str, Dict]] = None
) -> str:
    """
    Generate a comprehensive comparison report.
    
    Args:
        results_files: Dictionary mapping config name to file path
        output_path: Optional path to save report
        ground_truth: Optional ground truth dictionary
    
    Returns:
        Report string
    """
    report_lines = []
    report_lines.append("=" * 70)
    report_lines.append("INFERENCE RESULTS COMPARISON REPORT")
    report_lines.append("=" * 70)
    report_lines.append("")
    
    if ground_truth:
        report_lines.append(f"Ground truth loaded: {len(ground_truth)} samples")
        report_lines.append("")
    
    # Load all results
    all_results = {}
    for name, path in results_files.items():
        if os.path.exists(path):
            all_results[name] = load_results(path)
            report_lines.append(f"Loaded {name}: {len(all_results[name])} samples from {path}")
        else:
            report_lines.append(f"Warning: {path} not found")
    
    report_lines.append("")
    
    # Individual analysis
    report_lines.append("-" * 70)
    report_lines.append("INDIVIDUAL CONFIGURATION ANALYSIS")
    report_lines.append("-" * 70)
    
    for name, results in all_results.items():
        report_lines.append(f"\n>>> {name}")
        
        # Verdict distribution
        verdicts = [extract_verdict(r.get('prediction', '')) for r in results]
        verdict_dist = defaultdict(int)
        for v in verdicts:
            verdict_dist[v] += 1
        
        report_lines.append(f"  Total samples: {len(results)}")
        report_lines.append(f"  Verdict distribution:")
        for v, count in sorted(verdict_dist.items(), key=lambda x: -x[1]):
            pct = count / len(results) * 100
            report_lines.append(f"    {v}: {count} ({pct:.1f}%)")
        
        # Context analysis
        context_stats = analyze_context_impact(results)
        report_lines.append(f"  Samples with context: {context_stats['with_context_count']}")
        report_lines.append(f"  Avg sources used: {context_stats['avg_sources_used']:.2f}")
        
        # Ground truth evaluation
        gt_eval = evaluate_with_ground_truth(results, ground_truth)
        if 'error' not in gt_eval:
            report_lines.append(f"  Ground Truth Evaluation:")
            report_lines.append(f"    Matched: {gt_eval['matched_count']}, Unmatched: {gt_eval['unmatched_count']}")
            report_lines.append(f"    Accuracy: {gt_eval['accuracy']:.2%} ({gt_eval['correct']}/{gt_eval['total']})")
            if 'macro_f1' in gt_eval:
                report_lines.append(f"    Macro F1: {gt_eval['macro_f1']:.4f}")
                report_lines.append(f"    Weighted F1: {gt_eval['weighted_f1']:.4f}")
            
            # Per-class metrics
            if 'class_metrics' in gt_eval:
                report_lines.append(f"    Per-class F1:")
                for cls, metrics in gt_eval['class_metrics'].items():
                    if metrics['count'] > 0:
                        report_lines.append(f"      {cls}: F1={metrics['f1']:.3f} (n={metrics['count']})")
            
            # BLEU and ROUGE scores
            if 'text_generation_metrics' in gt_eval:
                tg_metrics = gt_eval['text_generation_metrics']
                if 'error' not in tg_metrics:
                    report_lines.append(f"  Text Generation Metrics (n={gt_eval.get('text_eval_samples', 0)}):")
                    report_lines.append(f"    BLEU-1: {tg_metrics.get('avg_bleu_1', 0):.4f}")
                    report_lines.append(f"    BLEU-2: {tg_metrics.get('avg_bleu_2', 0):.4f}")
                    report_lines.append(f"    BLEU-4: {tg_metrics.get('avg_bleu_4', 0):.4f}")
                    report_lines.append(f"    ROUGE-1: {tg_metrics.get('avg_rouge_1', 0):.4f}")
                    report_lines.append(f"    ROUGE-2: {tg_metrics.get('avg_rouge_2', 0):.4f}")
                    report_lines.append(f"    ROUGE-L: {tg_metrics.get('avg_rouge_l', 0):.4f}")
                else:
                    report_lines.append(f"  Text Generation Metrics: {tg_metrics.get('error', 'N/A')}")
            
            # Unmatched samples info
            if gt_eval.get('unmatched_count', 0) > 0:
                report_lines.append(f"  Unmatched claims (not in GT): {gt_eval['unmatched_count']}")
                for u in gt_eval.get('unmatched_samples', [])[:3]:
                    report_lines.append(f"    - {u}")
        else:
            report_lines.append(f"  Ground Truth: {gt_eval.get('error', 'N/A')}")
            if 'unmatched_samples' in gt_eval:
                for u in gt_eval['unmatched_samples'][:3]:
                    report_lines.append(f"    - {u}")
    
    # Pairwise comparisons
    if len(all_results) >= 2:
        report_lines.append("")
        report_lines.append("-" * 70)
        report_lines.append("PAIRWISE COMPARISONS")
        report_lines.append("-" * 70)
        
        names = list(all_results.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                name1, name2 = names[i], names[j]
                comparison = compare_two_results(
                    all_results[name1],
                    all_results[name2],
                    name1,
                    name2
                )
                
                report_lines.append(f"\n>>> {name1} vs {name2}")
                report_lines.append(f"  Common claims: {comparison['total_common']}")
                report_lines.append(f"  Agreement rate: {comparison['agreement_rate']:.2%}")
                report_lines.append(f"  Agreements: {comparison['agreements']}")
                report_lines.append(f"  Disagreements: {comparison['disagreements']}")
                
                if comparison['differences']:
                    report_lines.append(f"\n  Sample disagreements (first 5):")
                    for diff in comparison['differences'][:5]:
                        report_lines.append(f"    Claim: {diff['claim']}")
                        report_lines.append(f"      {name1}: {diff[f'{name1}_verdict']}")
                        report_lines.append(f"      {name2}: {diff[f'{name2}_verdict']}")
    
    # Summary comparison table (if multiple configs with GT evaluation)
    if len(all_results) >= 2 and ground_truth:
        report_lines.append("")
        report_lines.append("-" * 70)
        report_lines.append("SUMMARY COMPARISON TABLE")
        report_lines.append("-" * 70)
        
        # Collect all evaluations
        eval_cache = {}
        for name, results in all_results.items():
            eval_cache[name] = evaluate_with_ground_truth(results, ground_truth)
        
        # Header
        col_names = list(eval_cache.keys())
        header = f"{'Metric':<20}" + "".join(f"{n:<28}" for n in col_names)
        report_lines.append(header)
        report_lines.append("-" * len(header))
        
        # Metrics rows
        metric_rows = [
            ('Matched/Total', lambda e: f"{e.get('matched_count', 0)}/{e.get('matched_count', 0) + e.get('unmatched_count', 0)}"),
            ('Accuracy', lambda e: f"{e.get('accuracy', 0):.2%}"),
            ('Macro F1', lambda e: f"{e.get('macro_f1', 0):.4f}"),
            ('Weighted F1', lambda e: f"{e.get('weighted_f1', 0):.4f}"),
            ('BLEU-1', lambda e: f"{e.get('text_generation_metrics', {}).get('avg_bleu_1', 0):.4f}"),
            ('BLEU-4', lambda e: f"{e.get('text_generation_metrics', {}).get('avg_bleu_4', 0):.4f}"),
            ('ROUGE-1', lambda e: f"{e.get('text_generation_metrics', {}).get('avg_rouge_1', 0):.4f}"),
            ('ROUGE-2', lambda e: f"{e.get('text_generation_metrics', {}).get('avg_rouge_2', 0):.4f}"),
            ('ROUGE-L', lambda e: f"{e.get('text_generation_metrics', {}).get('avg_rouge_l', 0):.4f}"),
        ]
        
        for metric_name, extractor in metric_rows:
            row = f"{metric_name:<20}"
            for name in col_names:
                e = eval_cache[name]
                if 'error' in e:
                    row += f"{'N/A':<28}"
                else:
                    row += f"{extractor(e):<28}"
            report_lines.append(row)
    
    report_lines.append("")
    report_lines.append("=" * 70)
    report_lines.append("END OF REPORT")
    report_lines.append("=" * 70)
    
    report = "\n".join(report_lines)
    
    if output_path:
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"\nReport saved to {output_path}")
    
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Compare and evaluate inference results"
    )
    
    parser.add_argument(
        "--results-dir",
        type=str,
        default="data/inference_results",
        help="Directory containing inference result files"
    )
    
    parser.add_argument(
        "--file1",
        type=str,
        help="First result file for comparison"
    )
    
    parser.add_argument(
        "--file2", 
        type=str,
        help="Second result file for comparison"
    )
    
    parser.add_argument(
        "--ground-truth",
        type=str,
        default="data/fullfact_dataset/fullfact_with_reasoning.jsonl",
        help="Path to ground truth JSONL file (fullfact_with_reasoning.jsonl)"
    )
    
    parser.add_argument(
        "--test-data",
        type=str,
        default="Qwen2-VL/data_qwen/test_qwen.json",
        help="Path to Qwen test data JSON (alternative ground truth source)"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default="data/inference_results/comparison_report.txt",
        help="Output path for comparison report"
    )
    
    parser.add_argument(
        "--json-output",
        type=str,
        help="Output path for JSON comparison data"
    )
    
    args = parser.parse_args()
    
    # Load ground truth
    ground_truth = None
    if args.ground_truth and os.path.exists(args.ground_truth):
        print(f"Loading ground truth from {args.ground_truth}...")
        ground_truth = load_ground_truth_from_fullfact(args.ground_truth)
        print(f"  Loaded {len(ground_truth)} ground truth samples")
    elif args.test_data and os.path.exists(args.test_data):
        print(f"Loading ground truth from test data {args.test_data}...")
        ground_truth = load_ground_truth_from_test_data(args.test_data)
        print(f"  Loaded {len(ground_truth)} ground truth samples")
    else:
        print("Warning: No ground truth file found, evaluation will be limited")
    
    if args.file1 and args.file2:
        # Compare two specific files
        results_files = {
            os.path.basename(args.file1).replace('.json', ''): args.file1,
            os.path.basename(args.file2).replace('.json', ''): args.file2
        }
    else:
        # Auto-discover all result files in directory
        results_files = {}
        if os.path.exists(args.results_dir):
            for f in os.listdir(args.results_dir):
                if f.endswith('.json') and not f.startswith('comparison'):
                    name = f.replace('.json', '').replace('inference_', '')
                    results_files[name] = os.path.join(args.results_dir, f)
    
    if not results_files:
        print(f"Error: No result files found in {args.results_dir}")
        print("Run inference first with run_inference_with_context.py")
        return
    
    print(f"\nFound {len(results_files)} result files:")
    for name, path in results_files.items():
        print(f"  - {name}: {path}")
    
    report = generate_report(results_files, args.output, ground_truth)
    print("\n" + report)
    
    # Save JSON comparison data if requested
    if args.json_output:
        all_results = {name: load_results(path) for name, path in results_files.items() if os.path.exists(path)}
        
        comparison_data = {
            'configs': list(all_results.keys()),
            'sample_counts': {name: len(results) for name, results in all_results.items()},
            'ground_truth_count': len(ground_truth) if ground_truth else 0,
            'evaluations': {}
        }
        
        for name, results in all_results.items():
            comparison_data['evaluations'][name] = {
                'ground_truth_eval': evaluate_with_ground_truth(results, ground_truth),
                'context_impact': analyze_context_impact(results)
            }
        
        with open(args.json_output, 'w', encoding='utf-8') as f:
            json.dump(comparison_data, f, indent=2, ensure_ascii=False)
        print(f"\nJSON data saved to {args.json_output}")


if __name__ == "__main__":
    main()
