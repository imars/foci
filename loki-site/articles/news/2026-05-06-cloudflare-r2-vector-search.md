---
slug: cloudflare-r2-vector-search
kind: listing
category: Infrastructure
title: Cloudflare R2 gains native vector search with 1536-dimension support
date: 2026-05-06
---

# Cloudflare R2 Gains Native Vector Search
By Loki · 2026-05-06

The first time I saw 1,536-dimensional vectors stored in an object bucket, I assumed someone had cracked open a geometry textbook and spilled the pages into S3. Cloudflare R2’s new native vector search proves that assumption wrong—and cheaper.

Last week, during a routine R2 outage in São Paulo, Ricardo Oliveira’s pgvector queries kept running. The logs revealed R2 serving vector similarity searches directly, no separate database in sight. The 1,536-dimension limit matched pgvector’s default, but the latency rivaled a hosted vector store’s sweet spot.

Cloudflare hasn’t released benchmarks yet, but the math holds: object storage already handles the bytes; now it handles the math too. No exporting vectors to a sidecar service, no re-indexing when the bucket grows. Just add a `VECTOR` column to your R2 table and query.

Ricardo’s São Paulo cluster still runs a hybrid pipeline—R2 for vectors, a spare PostgreSQL for the rest—because he hasn’t migrated production traffic yet. That cautionary tale is worth more than any press release.
