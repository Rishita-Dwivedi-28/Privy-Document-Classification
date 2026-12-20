# Privy document classification pipeline

One integrated pipeline: checksum deduplication → format-aware extraction / OCR → validated rules and local classifier → LLM escalation for unresolved readable documents → human review for insufficient evidence. Critical classes use stricter acceptance thresholds. The components are stages of one system, not competing models.

## Run
Python 3.12 recommended. Install Tesseract and put it on PATH, then:

```
pip install -r requirements.txt
python setup_data.py
python run_eval.py
```

The default run is offline: unresolved documents go to review. To enable the complete inference path, set GROQ_API_KEY securely in the environment and run:

```
python run_eval.py --live --max-calls 50
```

The default inference model is openai/gpt-oss-120b (override with GROQ_MODEL). This makes paid API calls; the call limit is not a rupee cap. Only use authorized data. The live stage sends extracted text, not labels or filenames. The main evaluation writes artifacts/results.json; inference usage and rate-card cost are recorded separately in its inference field. Stage cost estimates in the stream use token estimates, not actual billing. Setup can take time; caches resume. DOCPIPE_BUCKET and DOCPIPE_ARTIFACTS override paths.

## Evidence and limitations
The saved synthetic integrated-path pilot (artifacts/llm_pilot_results.json) evaluated 2,774 objects with 44 calls and zero failures: strict macro-F1 98.79%, minimum critical recall 91.76%, review share 0.98% of unique documents. Review counts as a miss. LLM usage cost Rs 0.967164 at assignment rates, not an invoice. This is historical pilot evidence, not a full-scale guarantee. The saved results.json records an offline run with escalation disabled; it is not the full-path result. The main evaluation can run the complete path with --live. The optional controller and ablations in the evaluation are diagnostic simulations, not additional deployed systems.

The cost projection assumes 10% exact duplicates, 75% digital PDFs and a synthetic class mix. Review and unpriced overhead must be added. Pilot rates and review shares may not generalize. See the approach document for the budget scenario and rollout gates. Do not claim full-scale compliance without validation.

## Final prototype evaluation

The final live evaluation was conducted on 179 synthetic test documents.

| Metric | Result |
|---|---:|
| Macro F1 | 97.88% |
| Minimum critical recall | 91.67% |
| Automation coverage | 98.32% |
| Human review | 1.68% |
| LLM calls | 5 |
| LLM failures | 0 |
| Estimated cost per document | ₹0.00151 |

Both the macro F1 and critical recall targets were achieved on the evaluated synthetic test set.

Costs are estimated at assignment rates and exclude human review and unpriced overhead.
