from monarchy_democracy import classify


def test_known_monarchies():
    assert classify.regime_leaf("GBR") == classify.CMC
    assert classify.regime_leaf("SAU") == classify.ABS
    assert classify.regime_leaf("JOR") == classify.SCM
    assert classify.regime_leaf("JPN") == classify.CMC


def test_known_republics():
    assert classify.regime_leaf("USA") == classify.PRES
    assert classify.regime_leaf("DEU") == classify.PARL
    assert classify.regime_leaf("FRA") == classify.SEMI
    assert classify.regime_leaf("CHN") == classify.ONE
    assert classify.regime_leaf("IRN") == classify.THEO


def test_unknown_returns_none():
    assert classify.regime_leaf("ZZZ") is None


def test_family_and_branch_consistency():
    for leaf in classify.LEAF_LABEL:
        assert leaf in classify.LEAF_FAMILY
        assert leaf in classify.LEAF_BRANCH
        assert classify.LEAF_FAMILY[leaf] in {"Monarchy", "Republic", "Other"}


def test_build_frame_columns_and_monarchy_flag():
    frame = classify.build_classification_frame()
    expected = {
        "iso3", "leaf", "regime_label", "regime_short",
        "family", "branch", "is_monarchy", "monarchy_type",
    }
    assert expected.issubset(frame.columns)
    gbr = frame.loc[frame["iso3"] == "GBR"].iloc[0]
    assert bool(gbr["is_monarchy"]) is True
    assert gbr["monarchy_type"] == "Constitutional"
    usa = frame.loc[frame["iso3"] == "USA"].iloc[0]
    assert bool(usa["is_monarchy"]) is False
    assert usa["monarchy_type"] == "NA"


def test_classify_from_text():
    assert classify.classify_from_government_text("Republic", "Semi-presidential") == classify.SEMI
    assert classify.classify_from_government_text("Republic", "Parliamentary") == classify.PARL
    assert classify.classify_from_government_text("Republic", "Presidential") == classify.PRES
    assert classify.classify_from_government_text("Absolute monarchy", "") == classify.ABS
    assert classify.classify_from_government_text("Provisional", "Military junta") == classify.PROV
