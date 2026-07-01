from monarchy_democracy.resolve import to_iso3


def test_plain_names():
    assert to_iso3("United States") == "USA"
    assert to_iso3("Germany") == "DEU"
    assert to_iso3("Japan") == "JPN"


def test_tricky_names():
    assert to_iso3("South Korea") == "KOR"
    assert to_iso3("Russia") == "RUS"
    assert to_iso3("Czechia") == "CZE"
    assert to_iso3("Turkey") == "TUR"
    assert to_iso3("Cote d'Ivoire") == "CIV"
    assert to_iso3("DR Congo") == "COD"
    assert to_iso3("Congo (Brazzaville)") == "COG"
    assert to_iso3("Eswatini") == "SWZ"


def test_footnotes_and_whitespace():
    assert to_iso3("  France[1] ") == "FRA"
    assert to_iso3("United Kingdom*") == "GBR"


def test_unresolvable():
    assert to_iso3("") is None
    assert to_iso3("Not A Country 123") is None
