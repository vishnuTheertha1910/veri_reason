"""Tests for the reason taxonomy (ARCHITECTURE C5, BUILD_PLAN Task 2.1)."""

import re
from pathlib import Path

import pandas as pd
import pytest
import yaml

from verireason.config import load_config
from verireason.data.features import AGGREGATE_COLUMNS, build_application_features
from verireason.reasons.taxonomy import (
    TaxonomyError,
    families_matching,
    family_index,
    load_taxonomy,
    map_features,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TAXONOMY_PATH = REPO_ROOT / "configs" / "taxonomy.yaml"
FIXTURE_CSV = REPO_ROOT / "tests" / "fixtures" / "mini_application.csv"

# build_application_features (Step 1) adds 6 columns one by one; on this 1-row, 122-column
# frame pandas warns that the frame is fragmented. Harmless for a name check; the warning
# itself is noted for Step 1's owner in the Step 2 report.
pytestmark = pytest.mark.filterwarnings("ignore::pandas.errors.PerformanceWarning")

# The 122 application_train.csv columns, in file order (DATA_PLAN §3.1). Written from the
# public dataset's documented layout; test_real_header_matches_expected_columns checks this
# list against the real CSV header once it is downloaded.
BUILDING_MEASURES = [
    "APARTMENTS",
    "BASEMENTAREA",
    "YEARS_BEGINEXPLUATATION",
    "YEARS_BUILD",
    "COMMONAREA",
    "ELEVATORS",
    "ENTRANCES",
    "FLOORSMAX",
    "FLOORSMIN",
    "LANDAREA",
    "LIVINGAPARTMENTS",
    "LIVINGAREA",
    "NONLIVINGAPARTMENTS",
    "NONLIVINGAREA",
]
APPLICATION_TRAIN_COLUMNS = (
    [
        "SK_ID_CURR",
        "TARGET",
        "NAME_CONTRACT_TYPE",
        "CODE_GENDER",
        "FLAG_OWN_CAR",
        "FLAG_OWN_REALTY",
        "CNT_CHILDREN",
        "AMT_INCOME_TOTAL",
        "AMT_CREDIT",
        "AMT_ANNUITY",
        "AMT_GOODS_PRICE",
        "NAME_TYPE_SUITE",
        "NAME_INCOME_TYPE",
        "NAME_EDUCATION_TYPE",
        "NAME_FAMILY_STATUS",
        "NAME_HOUSING_TYPE",
        "REGION_POPULATION_RELATIVE",
        "DAYS_BIRTH",
        "DAYS_EMPLOYED",
        "DAYS_REGISTRATION",
        "DAYS_ID_PUBLISH",
        "OWN_CAR_AGE",
        "FLAG_MOBIL",
        "FLAG_EMP_PHONE",
        "FLAG_WORK_PHONE",
        "FLAG_CONT_MOBILE",
        "FLAG_PHONE",
        "FLAG_EMAIL",
        "OCCUPATION_TYPE",
        "CNT_FAM_MEMBERS",
        "REGION_RATING_CLIENT",
        "REGION_RATING_CLIENT_W_CITY",
        "WEEKDAY_APPR_PROCESS_START",
        "HOUR_APPR_PROCESS_START",
        "REG_REGION_NOT_LIVE_REGION",
        "REG_REGION_NOT_WORK_REGION",
        "LIVE_REGION_NOT_WORK_REGION",
        "REG_CITY_NOT_LIVE_CITY",
        "REG_CITY_NOT_WORK_CITY",
        "LIVE_CITY_NOT_WORK_CITY",
        "ORGANIZATION_TYPE",
        "EXT_SOURCE_1",
        "EXT_SOURCE_2",
        "EXT_SOURCE_3",
    ]
    + [f"{m}_{s}" for s in ["AVG", "MODE", "MEDI"] for m in BUILDING_MEASURES]
    + [
        "FONDKAPREMONT_MODE",
        "HOUSETYPE_MODE",
        "TOTALAREA_MODE",
        "WALLSMATERIAL_MODE",
        "EMERGENCYSTATE_MODE",
        "OBS_30_CNT_SOCIAL_CIRCLE",
        "DEF_30_CNT_SOCIAL_CIRCLE",
        "OBS_60_CNT_SOCIAL_CIRCLE",
        "DEF_60_CNT_SOCIAL_CIRCLE",
        "DAYS_LAST_PHONE_CHANGE",
    ]
    + [f"FLAG_DOCUMENT_{i}" for i in range(2, 22)]
    + [f"AMT_REQ_CREDIT_BUREAU_{p}" for p in ["HOUR", "DAY", "WEEK", "MON", "QRT", "YEAR"]]
)


@pytest.fixture(scope="module")
def tax():
    return load_taxonomy(TAXONOMY_PATH)


@pytest.fixture(scope="module")
def cfg():
    return load_config(REPO_ROOT / "configs" / "default.yaml")


def model_feature_names(app: pd.DataFrame, cfg: dict) -> list[str]:
    """The model's feature names for these raw columns: the real Step 1 feature code
    (application features + ratios + anomaly flag) plus the 14 history aggregates."""
    feats = build_application_features(app, cfg)
    return list(feats.columns) + AGGREGATE_COLUMNS


def assert_every_column_accounted_for(raw_columns, model_features, tax) -> None:
    """ARCHITECTURE C5 test: each raw column is exactly one of model feature, protected
    member or dropped, and every model feature maps to exactly one (non-protected) family."""
    dropped = set(tax.dropped_columns)
    protected_ids = {f.id for f in tax.families if f.protected}
    for col in raw_columns:
        roles = []
        if col in model_features:
            roles.append("feature")
        if col in dropped:
            roles.append("dropped")
        if set(families_matching(col, tax)) & protected_ids:
            roles.append("protected")
        assert len(roles) == 1, f"{col}: roles {roles}"
    mapping = map_features(model_features, tax)
    assert set(mapping) == set(model_features)


def one_row_application(columns: list[str]) -> pd.DataFrame:
    """A 1-row raw application with the given columns; the values do not matter for names."""
    return pd.DataFrame({col: [1.0] for col in columns})


# --- structure of the real taxonomy -------------------------------------------------------


def test_real_taxonomy_has_13_families_and_3_coarse_groups(tax):
    assert len(tax.families) == 13
    assert [g.id for g in tax.coarse_groups] == [
        "credit_history",
        "affordability",
        "application_profile",
    ]


def test_expected_column_list_has_122_unique_names():
    assert len(APPLICATION_TRAIN_COLUMNS) == 122
    assert len(set(APPLICATION_TRAIN_COLUMNS)) == 122


def test_every_application_train_column_is_accounted_for(tax, cfg):
    app = one_row_application(APPLICATION_TRAIN_COLUMNS)
    features = model_feature_names(app, cfg)
    assert_every_column_accounted_for(APPLICATION_TRAIN_COLUMNS, features, tax)
    # 122 - 2 (id, label) - 5 protected - 2 dropped + 1 anomaly flag + 4 ratios + 14 aggregates
    assert len(features) == 132


def test_fixture_csv_columns_are_accounted_for(tax, cfg):
    app = pd.read_csv(FIXTURE_CSV)
    features = model_feature_names(app, cfg)
    assert_every_column_accounted_for(list(app.columns), features, tax)


@pytest.mark.data
def test_real_header_matches_expected_columns(tax, cfg):
    """Runs only when the real Kaggle CSV is in data/raw (skipped otherwise)."""
    path = Path(cfg["paths"]["data_dir"]) / "raw" / "application_train.csv"
    if not path.exists():
        pytest.skip(f"{path} not downloaded yet")
    app = pd.read_csv(path, nrows=1000)
    assert sorted(app.columns) == sorted(APPLICATION_TRAIN_COLUMNS)
    assert_every_column_accounted_for(list(app.columns), model_feature_names(app, cfg), tax)


def test_protected_family_members_are_exactly_the_protected_columns(tax, cfg):
    protected = [f for f in tax.families if f.protected]
    assert len(protected) == 1
    assert protected[0].features == cfg["features"]["protected"]


def test_protected_family_has_no_model_features(tax, cfg):
    features = model_feature_names(one_row_application(APPLICATION_TRAIN_COLUMNS), cfg)
    mapping = map_features(features, tax)
    assert "personal_demographics" not in mapping.values()


def test_aliases_are_unique(tax):
    aliases = [a.lower() for f in tax.families for a in f.aliases]
    aliases += [a.lower() for g in tax.coarse_groups for a in g.aliases]
    aliases += [a.lower() for a in tax.generic.aliases]
    assert len(aliases) == len(set(aliases))


def test_no_label_or_tip_contains_a_foreign_alias(tax):
    """R1-03: the verifier (Step 6) reads any alias as a claim about its owner, so the
    template's own wording must not contain another family's or group's alias. The rule
    runs at load time; this checks the real file says what we think, at word boundaries."""
    owners = {f.id: f.aliases for f in tax.families}
    owners.update({g.id: g.aliases for g in tax.coarse_groups})
    owners["generic"] = tax.generic.aliases
    texts = [(f.id, t) for f in tax.families for t in [f.label_en, *f.allowed_tips]]
    texts += [(g.id, g.label_en) for g in tax.coarse_groups]
    texts.append(("generic", tax.generic.label_en))
    for place, text in texts:
        for owner, aliases in owners.items():
            if owner == place:
                continue
            for alias in aliases:
                assert not re.search(rf"\b{re.escape(alias)}\b", text, re.IGNORECASE), (
                    f"{place}: {text!r} contains {owner} alias {alias!r}"
                )


def test_opaque_families_have_no_tips_and_no_coarse_group(tax):
    opaque = [f for f in tax.families if not f.sayable]
    assert {f.id for f in opaque} == {"credit_bureau_score", "other", "personal_demographics"}
    for family in opaque:
        assert family.allowed_tips == []
        assert family.coarse_group is None


def test_no_social_circle_column_is_sayable(tax):
    social = [c for c in APPLICATION_TRAIN_COLUMNS if c.endswith("_SOCIAL_CIRCLE")]
    assert len(social) == 4
    mapping = map_features(social, tax)
    sayable = {f.id for f in tax.families if f.sayable}
    assert not set(mapping.values()) & sayable


def test_region_rating_columns_are_in_other(tax):
    """DEC-14 = B."""
    mapping = map_features(["REGION_RATING_CLIENT", "REGION_RATING_CLIENT_W_CITY"], tax)
    assert set(mapping.values()) == {"other"}


def test_family_index_is_yaml_order_without_protected(tax):
    index = family_index(tax)
    assert len(index) == 12
    assert "personal_demographics" not in index
    assert index[0] == "repayment_history"


# --- map_features errors -----------------------------------------------------------------


def test_unmapped_feature_raises(tax):
    with pytest.raises(TaxonomyError, match="NOT_A_COLUMN"):
        map_features(["AMT_CREDIT", "NOT_A_COLUMN"], tax)


def test_protected_column_as_model_feature_raises(tax):
    with pytest.raises(TaxonomyError, match="CODE_GENDER"):
        map_features(["CODE_GENDER"], tax)


def test_double_mapped_feature_raises(tmp_path):
    data = yaml.safe_load(TAXONOMY_PATH.read_text(encoding="utf-8"))
    data["families"][1]["features"].append("INST_COUNT")  # already in repayment_history
    path = tmp_path / "tax.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(TaxonomyError, match="INST_COUNT"):
        map_features(["INST_COUNT"], load_taxonomy(path))


# --- bad YAML raises at load time ---------------------------------------------------------


def write_modified(tmp_path, change) -> Path:
    """Copy the real taxonomy, apply `change` to the parsed dict, write it to tmp_path."""
    data = yaml.safe_load(TAXONOMY_PATH.read_text(encoding="utf-8"))
    change(data)
    path = tmp_path / "tax.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def family(data: dict, family_id: str) -> dict:
    return next(f for f in data["families"] if f["id"] == family_id)


def set_tips_on_opaque(data):
    family(data, "other")["allowed_tips"] = ["Do something."]


def set_group_on_opaque(data):
    family(data, "credit_bureau_score")["coarse_group"] = "credit_history"


def remove_group_from_sayable(data):
    family(data, "assets")["coarse_group"] = None


def unknown_group(data):
    family(data, "assets")["coarse_group"] = "no_such_group"


def duplicate_alias_across_families(data):
    family(data, "assets")["aliases"].append("Repayment")  # case-insensitive clash


def alias_clashes_with_coarse_group(data):
    family(data, "assets")["aliases"].append("credit history")


def alias_clashes_with_generic(data):
    family(data, "assets")["aliases"].append("overall assessment")


def label_contains_foreign_alias(data):
    # "your income" is an income_level alias (R1-03: this was the real defect)
    family(data, "loan_vs_income")["label_en"] = "the loan compared with your income"


def tip_contains_coarse_alias(data):
    family(data, "housing_residence")["allowed_tips"] = [
        "Make sure the address details in your application are up to date."
    ]


def coarse_label_contains_family_alias(data):
    data["coarse_groups"][0]["label_en"] = "your credit history and repayment"


def protected_and_sayable(data):
    family(data, "personal_demographics")["sayable"] = True
    family(data, "personal_demographics")["coarse_group"] = "application_profile"


def duplicate_family_id(data):
    family(data, "assets")["id"] = "income_level"


def bad_regex(data):
    family(data, "assets")["features"].append("^FLAG_OWN_(CAR$")


def unknown_key(data):
    family(data, "assets")["sayble"] = True  # typo must not pass silently


def missing_field(data):
    del family(data, "assets")["label_en"]


@pytest.mark.parametrize(
    "change",
    [
        set_tips_on_opaque,
        set_group_on_opaque,
        remove_group_from_sayable,
        unknown_group,
        duplicate_alias_across_families,
        alias_clashes_with_coarse_group,
        alias_clashes_with_generic,
        label_contains_foreign_alias,
        tip_contains_coarse_alias,
        coarse_label_contains_family_alias,
        protected_and_sayable,
        duplicate_family_id,
        bad_regex,
        unknown_key,
        missing_field,
    ],
)
def test_invalid_taxonomy_raises(tmp_path, change):
    with pytest.raises(TaxonomyError):
        load_taxonomy(write_modified(tmp_path, change))


def test_unparseable_yaml_raises(tmp_path):
    path = tmp_path / "tax.yaml"
    path.write_text("families: [unclosed\n", encoding="utf-8")
    with pytest.raises(TaxonomyError):
        load_taxonomy(path)
