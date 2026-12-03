"""FactLens: a reproducible, leakage-audited fake-news style classifier.

Pipeline order (each step is its own module):

    data.load_isot        -> schema validation, quarantine of bad rows
    cleaning.build_document -> strip publisher / dateline / typography cues
    dedup.deduplicate     -> exact + near-duplicate removal (MinHash LSH), before any split
    splits                -> stratified and month-grouped holdouts / CV
    modeling              -> candidate search with CV, Platt calibration
    metrics / explain / topics -> evaluation and explanations
    registry              -> versioned artifact with model card + metrics
    api / monitoring      -> FastAPI service, prediction log, drift check
"""

__version__ = "2.0.0"
