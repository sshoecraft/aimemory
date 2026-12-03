from aimemory import text


def parts(source, spans):
    return [source[s:e] for s, e in spans]


def test_sentences_respect_versions_abbreviations_and_bullets():
    source = ("We moved the indexer off Redis last week. It is on Postgres now! "
              "See v2.33.2 e.g. file.py for details.\n\n- first bullet\n- second bullet")
    assert parts(source, text.sentences(source)) == [
        "We moved the indexer off Redis last week.",
        "It is on Postgres now!",
        "See v2.33.2 e.g. file.py for details.",
        "- first bullet",
        "- second bullet",
    ]


def test_code_fences_stay_whole():
    source = "Run this:\n```\nmake test. Then deploy.\n```\nDone now."
    got = parts(source, text.sentences(source))
    assert "```\nmake test. Then deploy.\n```" in got


def test_short_message_is_one_chunk_and_long_is_grouped():
    short = "B-tree, on (user_id, status). Keep it."
    assert parts(short, text.chunks(short, 600)) == [short]
    long_text = " ".join(f"Sentence number {i} is here." for i in range(60))
    chunks = parts(long_text, text.chunks(long_text, 200))
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    # Nothing lost or reordered: the chunks are the text.
    assert " ".join(chunks) == long_text


PAGE = """STATUS
  This page says what is true now. It is shown whenever something
  has happened that needs an answer: a goal was finished or became
  impossible.

YOUR GOALS
    3  CLOSE ticket=6181 -- close Disk full on build-2  [open]
    4  WORK ticket=76 -- do the steps of Rotate the staging certificates  [open]

SERVICES
  queue-worker, 30 replicas, {n} s since last heartbeat: degraded
  billing-api, 10 replicas, 67 s since last heartbeat: healthy
""" + "\n".join(f"  Filler row {i}, 1 replica, 21 s since last heartbeat, idle" for i in range(30))


def test_every_line_stands_alone():
    # A heading's lowercase items stay separate rows: glued to the heading they
    # made one row that changed, and was stored again, every turn.
    page = PAGE.format(n=13) + "\n\nWHAT CAME OF YOUR LAST ANSWER\n  goal 67 added: CLOSE ticket=62\n" \
        "  goal 68 added: CLOSE ticket=88\n"
    got = parts(page, text.lines(page))
    assert "WHAT CAME OF YOUR LAST ANSWER" in got
    assert "goal 67 added: CLOSE ticket=62" in got and "goal 68 added: CLOSE ticket=88" in got
    assert "3  CLOSE ticket=6181 -- close Disk full on build-2  [open]" in got
    assert "has happened that needs an answer: a goal was finished or became" in got


def test_a_changed_line_moves_no_other_chunk():
    # A long message that comes back with one line changed: every other chunk
    # must be the same text, so the store keeps it once.
    before = parts(PAGE.format(n=13), text.chunks(PAGE.format(n=13), 600))
    after = parts(PAGE.format(n=14), text.chunks(PAGE.format(n=14), 600))
    assert len(before) == len(after)
    changed = [(a, b) for a, b in zip(before, after) if a != b]
    assert changed == [("queue-worker, 30 replicas, 13 s since last heartbeat: degraded",
                        "queue-worker, 30 replicas, 14 s since last heartbeat: degraded")]


def test_spans_are_slices_of_the_original():
    source = "  Leading space. Trailing space.  "
    for start, end in text.chunks(source, 10):
        assert source[start:end] == source[start:end].strip()


def test_secrets_refused_and_mentions_kept():
    assert text.secret_reason("my password is hunter22") == "credential assignment"
    assert text.secret_reason("api_key = abcd1234efgh") == "credential assignment"
    assert text.secret_reason("use sk-abcdefghijklmnopqrstuvwxyz123") == "openai-style key"
    assert text.secret_reason("AKIAABCDEFGHIJKLMNOP is the key id") == "aws access key"
    assert text.secret_reason("postgres://admin:s3cret@db.local/app") == "url credentials"
    assert text.secret_reason("-----BEGIN RSA PRIVATE KEY-----") == "private key block"
    # Talking about credentials is not a credential.
    assert text.secret_reason("rotate the api key monthly") == ""
    assert text.secret_reason("I reset my password yesterday") == ""


def test_more_credential_forms_are_refused():
    refused = [
        "pw: tulip-77",
        "my pw is Tulip77!",
        "la contraseña es gato1234",
        "the password for the wiki is tulip7",
        "the password for the staging db was 'correct horse battery staple'",
        "AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMIK7MDENGbPxRfiCYEXAMPLEKEY",
        "export GITHUB_TOKEN=abc123def456",
        "db_password = x9!x9!x9",
        "the PIN is 4417",
        "password: hunter",                 # after a colon the next word is the value
    ]
    for line in refused:
        assert text.secret_reason(line) == "credential assignment", line


def test_prose_about_credentials_is_kept():
    kept = [
        "I need a password to log in to the wiki",
        "the password is expired.",
        "passwords are stored hashed",
        "the token is expired",
        "the password for the wiki is in the vault",
        "my password manager is great",
        "fixed in 3f2a9c1d8e7b6a5f4e3d2c1b0a9f8e7d6c5b4a39",      # a git commit id
        "spinning up the new pinned build",
    ]
    for line in kept:
        assert text.secret_reason(line) == "", line
    assert text.secret_reason("a" * 41 + " is the key") == "long hex"


def test_redact_keeps_the_name_and_drops_the_value():
    assert text.redact("ok, the password for the wiki is tulip7. thanks") == \
        "ok, the password for the wiki is [redacted] thanks"
    assert text.redact("DB_PASSWORD='s3cr3t!' and API_KEY=sk-abcdefghijklmnopqrstuvwxyz12") == \
        "DB_PASSWORD=[redacted] and API_KEY=[redacted]"
    assert text.redact("call postgres://admin:s3cret@db.local/app") == \
        "call [redacted]db.local/app"
    assert text.redact("nothing secret here") == "nothing secret here"
    assert text.redact_value({"args": ["token: abc123xyz", 3], "n": None}) == \
        {"args": ["token: [redacted]", 3], "n": None}
    block = "key:\n-----BEGIN RSA PRIVATE KEY-----\nMIIE\nabc\n-----END RSA PRIVATE KEY-----\nend"
    assert text.redact(block) == "key:\n[redacted]\nend"


def test_relative_times_at_line_ends_are_trimmed():
    assert text.strip_relative_times("Bob: meet at the docks (35 s ago)") == \
        "Bob: meet at the docks"
    assert text.strip_relative_times("Ann: on my way (2 min ago)\nBob: ok (just now)") == \
        "Ann: on my way\nBob: ok"
    assert text.strip_relative_times("deploy finished - 3 hours ago") == "deploy finished"
    # Only at the end of a line, and only a relative time.
    assert text.strip_relative_times("(5 min ago) was when it broke") == \
        "(5 min ago) was when it broke"
    assert text.strip_relative_times("we met (in 2019)") == "we met (in 2019)"


def test_merge_spans_joins_adjacent():
    source = "One. Two. Three."
    spans = text.sentences(source)
    assert parts(source, text.merge_spans(spans[:2], source)) == ["One. Two."]
