"""Reason taxonomy: which family each feature belongs to, and what may be said about it.

Why this module exists (ARCHITECTURE C5): a rejection letter states *families* of reasons
("your record of repaying past loans on time"), not raw columns. Each family's label must
be a true description of every feature in it, and some families may not be stated at all
(opaque scores, other people's defaults, protected attributes). Those rules live in
configs/taxonomy.yaml; this module loads them and refuses a file that breaks them.

Why validate at load time: a wrong taxonomy produces wrong letters silently. Every check
here runs when the file is loaded (and map_features when the feature list is known), so
a mistake stops the batch or the service start-up, never a single request.

Why Pydantic: the YAML shape is fixed (ARCHITECTURE §5.1) and `extra="forbid"` turns a
typo such as `sayble:` into an error instead of a silently ignored key.
"""

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator


class TaxonomyError(ValueError):
    """The taxonomy file, or a feature list checked against it, breaks a C5 rule."""


class CoarseGroup(BaseModel):
    """A coarse label used when a sayable family is unstable (ARCHITECTURE §5.4)."""

    model_config = ConfigDict(extra="forbid")
    id: str
    label_en: str
    aliases: list[str]


class Generic(BaseModel):
    """The last-resort wording when nothing more specific is stable."""

    model_config = ConfigDict(extra="forbid")
    label_en: str
    aliases: list[str]


class Family(BaseModel):
    """One reason family. `features` holds exact column names or "^...$" regexes."""

    model_config = ConfigDict(extra="forbid")
    id: str
    label_en: str
    coarse_group: str | None
    features: list[str]
    sayable: bool
    protected: bool
    allowed_tips: list[str]
    aliases: list[str]


class Taxonomy(BaseModel):
    """The whole taxonomy file, checked against the C5 / §5.1 rules on construction."""

    model_config = ConfigDict(extra="forbid")
    version: str
    coarse_groups: list[CoarseGroup]
    generic: Generic
    dropped_columns: list[str]
    families: list[Family]

    @model_validator(mode="after")
    def check_rules(self) -> "Taxonomy":
        """Every rule that can be checked without knowing the model's feature list."""
        family_ids = [f.id for f in self.families]
        group_ids = [g.id for g in self.coarse_groups]
        if len(set(family_ids)) != len(family_ids):
            raise ValueError(f"duplicate family id in {family_ids}")
        if len(set(group_ids)) != len(group_ids):
            raise ValueError(f"duplicate coarse group id in {group_ids}")

        for family in self.families:
            if family.sayable:
                # A sayable family must have a coarse fallback (§5.3 uses group(f)).
                if family.coarse_group not in group_ids:
                    raise ValueError(
                        f"{family.id}: coarse_group {family.coarse_group!r} is not one of "
                        f"{group_ids}"
                    )
            else:
                # Opaque families skip the coarse level and never give advice (R1-01).
                if family.coarse_group is not None:
                    raise ValueError(f"{family.id}: an opaque family needs coarse_group: null")
                if family.allowed_tips:
                    raise ValueError(f"{family.id}: an opaque family may not have tips")
            if family.protected and family.sayable:
                raise ValueError(f"{family.id}: a protected family can never be sayable")
            for pattern in family.features:
                if is_regex(pattern):
                    try:
                        re.compile(pattern)
                    except re.error as err:
                        raise ValueError(f"{family.id}: bad regex {pattern!r}: {err}") from err

        # Aliases are the verifier's vocabulary: one phrase must point to one place.
        owner: dict[str, str] = {}
        alias_lists = [(f.id, f.aliases) for f in self.families]
        alias_lists += [(g.id, g.aliases) for g in self.coarse_groups]
        alias_lists.append(("generic", self.generic.aliases))
        for place, aliases in alias_lists:
            for alias in aliases:
                key = alias.strip().lower()
                if key in owner:
                    raise ValueError(f"alias {alias!r} used by both {owner[key]} and {place}")
                owner[key] = place

        # The verifier reads an alias in a letter as a claim about its owner, so our own
        # wording must not contain another place's alias, or a correct letter would be
        # flagged as citing that place (review R1-03). Whole words, case-insensitive.
        texts = [(f.id, t) for f in self.families for t in [f.label_en, *f.allowed_tips]]
        texts += [(g.id, g.label_en) for g in self.coarse_groups]
        texts.append(("generic", self.generic.label_en))
        for place, text in texts:
            for alias, alias_owner in owner.items():
                if alias_owner == place:
                    continue
                if re.search(rf"\b{re.escape(alias)}\b", text, re.IGNORECASE):
                    raise ValueError(f"{place}: {text!r} contains {alias_owner} alias {alias!r}")
        return self


def is_regex(pattern: str) -> bool:
    """A feature entry written as "^...$" is a regex; anything else is an exact name."""
    return pattern.startswith("^") and pattern.endswith("$")


def load_taxonomy(path: str | Path) -> Taxonomy:
    """Read and validate configs/taxonomy.yaml; any problem raises TaxonomyError."""
    try:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return Taxonomy.model_validate(data)
    except (yaml.YAMLError, ValidationError) as err:
        raise TaxonomyError(f"invalid taxonomy {path}: {err}") from err


def families_matching(name: str, tax: Taxonomy) -> list[str]:
    """Ids of every family (protected included) with an entry that matches `name`.

    Returning all matches, not the first, is what lets callers detect double mapping.
    """
    matches = []
    for family in tax.families:
        for pattern in family.features:
            if is_regex(pattern):
                hit = re.match(pattern, name) is not None
            else:
                hit = pattern == name
            if hit:
                matches.append(family.id)
                break
    return matches


def map_features(feature_names: list[str], tax: Taxonomy) -> dict[str, str]:
    """{model feature: family id}. Raises TaxonomyError if a feature matches no family,
    more than one family, or the protected family (a protected column must never be a
    model input, DEC-04 = A).

    All problems are collected and raised together, so one run shows every fix needed.
    """
    protected_ids = {f.id for f in tax.families if f.protected}
    mapping = {}
    problems = []
    for name in feature_names:
        matches = families_matching(name, tax)
        if len(matches) != 1:
            problems.append(f"{name} matches {len(matches)} families {matches}")
        elif matches[0] in protected_ids:
            problems.append(f"{name} is in protected family {matches[0]}")
        else:
            mapping[name] = matches[0]
    if problems:
        raise TaxonomyError("feature mapping failed: " + "; ".join(problems))
    return mapping


def family_index(tax: Taxonomy) -> list[str]:
    """The fixed column order of family matrices (C6): non-protected families, YAML order.

    The protected family is left out because no model feature can belong to it, so its
    column would always be zero.
    """
    return [f.id for f in tax.families if not f.protected]
