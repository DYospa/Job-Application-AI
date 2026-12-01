from ai.skills import extract_skills, normalize_skill_list


def test_finds_common_tech_skills():
    found = extract_skills("Built models in Python with scikit-learn and PySpark on AWS; SQL and Tableau.")
    for skill in ["Python", "scikit-learn", "Spark", "AWS", "SQL", "Tableau"]:
        assert skill in found


def test_single_letter_languages_only_in_skill_lists():
    assert {"R", "C"} <= set(extract_skills("Languages: Python, R, C, Java"))
    assert "R" not in extract_skills("Our R&D team is growing")
    assert "C" not in extract_skills("Plan A, plan B and plan C")


def test_everyday_words_are_not_skills():
    found = extract_skills("Put your thoughts into word form; our epic sales operations run in spring.")
    assert not {"Microsoft Office", "EHR", "Sales", "Operations Management", "Spring"} & set(found)


def test_aliases_map_to_one_name():
    assert extract_skills("postgres") == ["PostgreSQL"]
    assert extract_skills("sklearn") == ["scikit-learn"]


def test_normalize_keeps_unknown_items():
    out = normalize_skill_list(["python", "Underwater basket weaving", "SQL"])
    assert out[0] == "Python" and "SQL" in out and "Underwater basket weaving" in out
