"""Optional historical explanation metrics. Use resource-free tokenization."""

from statistics import mean


def calculate_bleu_score(prediction, reference):
    from nltk.tokenize import wordpunct_tokenize
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

    ref = wordpunct_tokenize(reference.lower())
    hyp = wordpunct_tokenize(prediction.lower())
    return {
        f"bleu_{n}": sentence_bleu(
            [ref], hyp, weights=(1 / n,) * n, smoothing_function=SmoothingFunction().method1
        )
        if ref and hyp
        else 0
        for n in range(1, 5)
    }


def calculate_rouge_score(prediction, reference):
    from rouge_score.rouge_scorer import RougeScorer

    scores = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True).score(
        reference, prediction
    )
    return {"rouge_" + k[-1].lower(): v.fmeasure for k, v in scores.items()}


def calculate_text_generation_metrics(predictions, references):
    if not predictions or len(predictions) != len(references):
        raise ValueError("invalid text comparison")
    rows = [
        {**calculate_bleu_score(a, b), **calculate_rouge_score(a, b)}
        for a, b in zip(predictions, references)
    ]
    return {"num_samples": len(rows), **{"avg_" + k: mean(r[k] for r in rows) for k in rows[0]}}
