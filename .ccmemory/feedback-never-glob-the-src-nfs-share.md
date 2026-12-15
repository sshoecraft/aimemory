---
name: feedback-never-glob-the-src-nfs-share
description: /src is an NFS share from the NAS (192.168.0.90) holding every project; never glob or scan /src/* to find installs or anything else — ask
metadata:
  type: feedback
---

/src on the Mac is an NFS automount of 192.168.0.90:/src, and /src/* is every project folder in the share. Globbing it (e.g. `/src/*/.venv*/lib/python3*/site-packages/...` to find where aimemory is installed) hits every project over NFS. The user rejected exactly that and was angry about it.

**Why:** a wildcard across the share is a crawl of every project over the network, for an answer the user can give in one line.

**How to apply:** to find where a package is installed, which host runs a service, or anything else spread across projects, ask the user. Or use a path already known from the conversation (e.g. a peer session reported smallcaps-memory's direct_url.json). Never wildcard /src/* or recurse over the share. The repo's .venv is a Linux venv (its python3 links to /usr/bin/python3.12 on another box), so it can't run on the Mac either.
