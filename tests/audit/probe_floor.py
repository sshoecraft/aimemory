"""Which memories pass the 0.51 floor for unrelated/short cues. Scratch only."""
import os, sys, tempfile, time
sys.path.insert(0, "/src/aimemory")
from aimemory import Config, MemorySystem, embed
WORK = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(__file__)))
e = embed.build()
cfg = Config(); cfg.use_extractor = False; cfg.learn = False; cfg.explore = 0.0
m = MemorySystem.open(os.path.join(WORK, "f.db"), identity="u", embedder=e, config=cfg, background=False)
for f in ["The zxqv-7731 build flag breaks the ARM release.",
          "Ticket INC-48213 was caused by the nightly cron on db7.",
          "Our on-call rotation changes every Monday at 9am.",
          "I prefer short answers with code first.",
          "The staging host is called wren and runs Debian 13.",
          "My daughter's birthday is in March.",
          "We use Terraform for all cloud infrastructure."]:
    m.remember(f)
for q in ["zxqv-7731", "hello", "what's the weather like today?", "write me a haiku about autumn",
          "thanks!", "can you summarize this article for me", "what time is it in Tokyo"]:
    b = m.context(q)
    print(f"{q!r:45} -> {[(x.text[:28], round(x.cosine,3)) for x in (b.memories if b else [])]}")
t = time.perf_counter(); [e.embed_query("What is the staging host called?") for _ in range(20)]
print(f"embed_query short x20 mean {(time.perf_counter()-t)/20*1000:.1f} ms")
