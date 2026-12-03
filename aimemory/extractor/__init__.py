"""The extractor: the one optional model aimemory may run, at most one per system.

It decides which sentences of a user's message are worth keeping, and labels
them from a fixed set. It never writes text: every backend answers with sentence
slot numbers and labels, and the library stores the user's own words for the
slots it keeps.

    aimemory-extractor serve       run the daemon (one per system: flock + socket)
    aimemory-extractor fetch       download the configured model, sha256-checked
    aimemory-extractor status      what a running daemon reports

Importing this package imports nothing heavy. The library only ever uses
`protocol`, `paths` and `client`, which are stdlib; backends load inside the
daemon process.
"""
