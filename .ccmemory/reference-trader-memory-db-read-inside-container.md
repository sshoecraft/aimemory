---
name: reference-trader-memory-db-read-inside-container
description: The smallcaps trader's aimemory store is in WAL mode inside a colima VM container; read it only via docker exec, never open it from the Mac
metadata:
  type: reference
---

The smallcaps trader's aimemory store is the only deployment learning from real traffic. It lives in container `smallcaps-memory` (Docker context `colima-ib`, on Steve's Mac), at /home/aitrader/.local/state/aitrader/memory/memory.db. The Mac side of the mount is ~/smallcaps/.local/state/aitrader/memory/memory.db.

**Never open it from the Mac.** It is in WAL mode and the memory service writes it inside the colima VM. WAL readers share the -shm with the writer, and the VM boundary breaks that.

Read it from inside the container instead, with the container's own aimemory (it's baked into the image):
`docker --context colima-ib exec -i smallcaps-memory python3 - <<'E' ... E`
with `MemorySystem.open(db, identity="trader", with_embedder=False, background=False)`, then `learning_stats()` / `stats()`.

aimemory reaches that container only through the aitrader image build (Dockerfile refreshes it at the newest commit). That step is cached unless aitrader's code changed, so a pip install inside the container is lost on the next deploy. Location and procedure come from the smallcaps session.
