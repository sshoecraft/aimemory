"""The pattern docs/embedding.md describes, run end to end: an app that writes
its own prompts writes targeted memories, searches with a cue, and reports
outcomes. If this breaks, the doc is wrong."""

from aimemory import MemorySystem

PAGE = """TASK PAGE
  STEP 1. Read every numbered item under OPEN ITEMS.
  STEP 2. Answer every item with a call.
OPEN ITEMS
  1. Owner said: do you remember me?
"""


def test_targeted_writes_cue_search_outcomes_and_a_shared_identity(tmp_path, config, embedder):
    agent = MemorySystem.open(str(tmp_path / "mem" / "agent1.db"), identity="agent1",
                              embedder=embedder, config=config, background=False)
    team = agent.for_identity("team", database=str(tmp_path / "mem" / "team.db"))
    try:
        team.remember("Owner said: my name is Dana Reyes", kind="utterance", attribution="user")
        agent.remember("Ticket 112 is open: build-2 disk is full", key="ticket:112",
                       attribution="observed")
        agent.remember("Ticket 112 is closed after clearing the build cache", key="ticket:112",
                       attribution="observed")
        agent.remember("Closed ticket 112 (build-2 disk full) by clearing the build cache",
                       kind="event", attribution="observed")

        # The keyed fact has one live value.
        assert [m.text for m in agent.all() if m.key == "ticket:112"] == \
            ["Ticket 112 is closed after clearing the build cache"]

        # Searched with the cue, the shared identity answers who the owner is.
        block = team.context("Owner said: do you remember me?", present=PAGE)
        assert block is not None and "Dana" in block.text

        # Nothing the prompt already says comes back.
        agent.remember("STEP 2. Answer every item with a call.", attribution="observed")
        block = agent.context("Answer every item with a call", present=PAGE,
                              episode="goal:7")
        assert block is None or "Answer every item" not in block.text

        # An outcome on the episode is accepted and credited.
        agent.context("What happened with ticket 112?", present=PAGE, episode="goal:7")
        assert agent.outcome("goal:7", "success")
    finally:
        team.close()
        agent.close()
