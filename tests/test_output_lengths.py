from rail_extract import output_lengths as O

# one character is one token in these tests
encode = list
decode = "".join


def test_cap_cuts_only_outputs_that_would_not_have_finished():
    assert O.truncate("abcd", 5, encode, decode) == "abcd"  # 4 tokens and the end token
    assert O.truncate("abcd", 4, encode, decode) == "abcd"  # text complete, end token cut
    assert O.truncate("abcd", 3, encode, decode) == "abc"


def test_first_json_drops_what_follows_the_first_complete_object():
    assert O.first_json('{"a": [1]}}') == '{"a": [1]}'
    assert O.first_json('{"a": 1}') == '{"a": 1}'
    assert O.first_json('{"a": ') == '{"a": '  # never completed: left alone


def test_batch_use_counts_waiting_slots():
    u = O.batch_use([1, 10, 2, 4], 2, total_s=7.0)
    assert u["steps"] == 14  # 10 + 4
    assert u["slots_used"] == 17 / 28
    assert u["seconds_per_step"] == 0.5


def test_length_summary():
    s = O.length_summary([6, 6, 6, 300, 2048])
    assert s["p50"] == 6 and s["max"] == 2048 and s["total"] == 2366
    assert s["at_limit"] == 1
