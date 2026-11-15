---
title: VeriGuard AI
emoji: "\U0001F50E"
colorFrom: gray
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
short_description: AI-generated essay and code detector with a forensic report.
---

# VeriGuard AI

A forensic read of AI-generated essays and source code: five trained classifiers,
sentence-level attribution, and a four-unit ML evidence file.

- Dashboard: `/`
- API docs: `/docs`
- Health probe: `/health`

The Space runs the same container as the repository `Dockerfile`; the model
artifacts (5 MB) and the four demo samples are baked into the image. The raw
training corpora are not part of the runtime image.
