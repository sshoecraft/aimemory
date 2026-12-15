"""The "was it used" detector: distinctive words in the reply, minus what the
request already said; abstentions; the restated-block guard."""

from aimemory import terms, used


class Row:
    """The fields the detector reads off a memory."""

    def __init__(self, id, text, kind="utterance"):
        self.id = id
        self.text = text
        self.kind = kind


def stats_over(texts):
    stats = terms.TermStats()
    for text in texts:
        stats.add_text(text)
    return stats


FILLER = [f"we talked about ordinary thing number {n} with the usual words" for n in range(60)]


def store_stats(*texts):
    return stats_over(list(texts) + FILLER)


def labels_by_id(labels):
    return {label.memory_id: label.value for label in labels}


def test_reply_using_a_memory_labels_it_and_not_the_others():
    a = Row(1, "The deploy goes through the blue-green script on bastion-7.")
    b = Row(2, "Grandma's lasagna recipe needs ricotta and nutmeg.")
    stats = store_stats(a.text, b.text)
    labels = used.detect([a, b], "Run the blue-green script from bastion-7, then verify.",
                         "how do I deploy?", stats)
    assert labels_by_id(labels) == {1: 1, 2: 0}


def test_words_the_request_already_showed_prove_nothing():
    a = Row(1, "The deploy goes through the blue-green script on bastion-7.")
    stats = store_stats(a.text)
    # The question itself names every distinctive word of the memory: the
    # reply could have copied them from the question.
    question = "Should the deploy use the blue-green script on bastion-7?"
    labels = used.detect([a], "Yes, the blue-green script on bastion-7.", question, stats)
    assert labels[0].value is None and labels[0].reason == "too few distinctive"


def test_preferences_and_thin_memories_abstain():
    pref = Row(1, "I prefer terse answers without bullet points.", kind="preference")
    thin = Row(2, "ok sounds good to me")
    stats = store_stats(pref.text, thin.text)
    labels = used.detect([pref, thin], "terse answers ok", "question", stats)
    assert [label.value for label in labels] == [None, None]


def test_truncated_or_empty_reply_abstains():
    a = Row(1, "The deploy goes through the blue-green script on bastion-7.")
    stats = store_stats(a.text)
    assert used.detect([a], "", "q", stats)[0].value is None
    assert used.detect([a], "blue-green bastion-7", "q", stats,
                       finish_reason="length")[0].value is None


def test_a_reply_that_restates_the_whole_block_labels_nothing():
    rows = [Row(i, f"Fact {i}: the {w} service listens on port {9000 + i} in rack-{w}.")
            for i, w in enumerate(["amber", "birch", "cedar", "delta", "ember"], 1)]
    stats = store_stats(*(r.text for r in rows))
    reply = " ".join(r.text for r in rows)
    labels = used.detect(rows, reply, "list everything", stats)
    assert all(label.value is None for label in labels)
    assert {label.reason for label in labels} == {"restated block"}


def test_a_tool_argument_quoting_the_memory_is_a_strong_match():
    a = Row(1, "The staging bucket is s3://acme-staging-eu-west-1/builds for release artifacts.")
    b = Row(2, "Lunch on Fridays is at the noodle place on Kerr street.")
    stats = store_stats(a.text, b.text)
    labels = used.detect([a, b], "", "upload the build", stats,
                         tool_args=[{"bucket": "s3://acme-staging-eu-west-1/builds"}])
    by_id = {label.memory_id: label for label in labels}
    assert by_id[1].value == 1 and by_id[1].reason == "strong"
    assert by_id[2].value == 0


def test_a_tool_argument_the_request_already_showed_is_no_match():
    # An agent acting on the stock it was just shown passes the ticker and its
    # usual order text again; a memory that also holds them was not used.
    a = Row(1, "Closed a long of 360 LAES: opened at 4.38, closed at 3.97, realized "
               "-151.23 USD net of commissions.", kind="event")
    b = Row(2, "Task 141 expired without acting: BUY 150 YEXT LMT limit 9.33 when bid >= 9.31 "
               "and spread <= 0.02 until 12:32.", kind="event")
    stats = store_stats(a.text, b.text)
    request = "quote LAES: last 4.13, bid 4.12. Your template: spread <= 0.02, flatten_at 15:50 ET"
    labels = used.detect([a, b], "", request, stats,
                         tool_args=[{"contract": {"symbol": "LAES"}, "stop_loss": 4.03,
                                     "when": ["spread <= 0.02"], "quantity": 1500}])
    assert labels_by_id(labels) == {1: 0, 2: 0}
    assert all(label.reason != "strong" for label in labels)


def test_a_short_or_generic_tool_argument_is_no_match():
    a = Row(1, "Closed a long of 100 SPWR held 1 min; realized -18.01 USD on 2000 shares "
               "of volume.", kind="event")
    stats = store_stats(a.text)
    labels = used.detect([a], "", "scan for movers", stats,
                         tool_args=[{"bar_size": "1 min", "rows": 2000, "spread": "0.06"}])
    assert labels[0].reason != "strong"


def test_a_word_two_memories_share_is_split_between_them():
    a = Row(1, "The orion cluster runs the billing jobs nightly at 02:00.")
    b = Row(2, "The orion cluster hosts the search index replicas.")
    stats = store_stats(a.text, b.text)
    # "orion" alone is shared: half a credit each, not enough for either.
    labels = used.detect([a, b], "That would be orion.", "which cluster?", stats)
    assert labels_by_id(labels) == {1: 0, 2: 0}
    labels = used.detect([a, b], "orion, nightly billing at 02:00", "which cluster?", stats)
    assert labels_by_id(labels)[1] == 1


def test_tokens_keep_compounds_and_their_parts():
    tokens = terms.tokens("Deploy v2.33.2 from release/next at 02:00, three times.")
    for expected in ("v2.33.2", "release/next", "release", "next", "02:00", "3"):
        assert expected in tokens
