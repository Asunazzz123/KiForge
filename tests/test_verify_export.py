from book_pipeline.verify_export import inserted_numbers, matches, sequence


def test_label_split_uses_actual_membership():
    records = {str(i):dict(id=str(i), number=str(i), book="fourier", source_pages=[180],
                           prompt_latex="exercise") for i in (9,14,10)}
    assert inserted_numbers(records, {"9"}, {"14"})[0]["cross_split"]
    assert not inserted_numbers(records, {"9"}, set())[0]["cross_split"]
    records["14"]["source_pages"] = [181]
    assert not inserted_numbers(records, {"9"}, {"14"})


def test_sequence_and_normalized_match():
    assert [n for n,_ in sequence("1. A\n23. 试证明\n24.设\n25、求")] == [23,24,25]
    assert matches({"q":"ＡBC defghijklmn"}, {"b":"xxxabcde fghijklmn"}, .65)[0]["ratio"] == 1
