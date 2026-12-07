"""The lesson-00 "Your turn" exercise (docs/learning/00-architecture.md §8) as a test oracle.

5 models (model 0 = main model), 1 rejected person, 6 families. The lesson's worked
answers (agreement, group agreement, gate outcome) were computed by hand and by the
teacher's toy script, independently of verireason's code.
"""

import numpy as np

from verireason.reasons.taxonomy import Taxonomy

LESSON_F = np.array(
    [
        [0.40, 0.10, 0.35, -0.05, 0.30, 0.05],  # model 0 = main model
        [0.38, 0.12, 0.33, 0.02, 0.10, 0.20],
        [0.15, 0.30, 0.36, 0.01, 0.28, 0.04],
        [0.41, 0.05, 0.30, -0.02, 0.33, 0.06],
        [0.20, 0.25, 0.31, 0.00, 0.12, 0.22],
    ],
    dtype=np.float32,
)[:, np.newaxis, :]  # [5 models, 1 applicant, 6 families]


def lesson_taxonomy() -> Taxonomy:
    """The exercise's 6 columns; credit history = repayment or debt, affordability = loan
    vs income or income level; bureau score and other are opaque."""

    def family(fid, group, sayable):
        return {
            "id": fid,
            "label_en": f"the {fid.replace('_', ' ')} factor",
            "coarse_group": group,
            "features": [fid.upper()],
            "sayable": sayable,
            "protected": False,
            "allowed_tips": [],
            "aliases": [fid.replace("_", "-")],
        }

    return Taxonomy.model_validate(
        {
            "version": "tax-lesson",
            "coarse_groups": [
                {"id": "credit_history", "label_en": "your credit history", "aliases": ["ch"]},
                {"id": "affordability", "label_en": "affordability", "aliases": ["aff"]},
            ],
            "generic": {"label_en": "the overall assessment", "aliases": ["overall"]},
            "dropped_columns": [],
            "families": [
                family("repayment", "credit_history", True),
                family("existing_debt", "credit_history", True),
                family("loan_vs_income", "affordability", True),
                family("income_level", "affordability", True),
                family("bureau_score", None, False),
                family("other", None, False),
            ],
        }
    )
