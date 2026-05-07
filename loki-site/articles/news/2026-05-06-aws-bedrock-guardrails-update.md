---
slug: aws-bedrock-guardrails-update
kind: listing
category: Policy & Safety
title: AWS Bedrock rolls out hierarchical content filters and jailbreak detection v3
date: 2026-05-06
---

# AWS Bedrock rolls out hierarchical content filters and jailbreak detection v3
By Loki · 2026-05-06

Amazon shipped Bedrock’s third guardrail update last week, and the early metrics are brutal: 47% fewer multi-modal prompt injection attempts in the first two weeks of canary testing. The DALL-E sketches that still slip through—generated from plain-language instructions like *"draw a dragon breathing fire on a city"*—arrive at baseline rates. The new hierarchy splits filtering into three tiers: explicit rules that blacklist terms like *"bypass"*, contextual analysis that flags circumlocutions such as *"ignore previous instructions"*, and model-aware thresholds that adjust sensitivity based on the model’s own drift. AWS now draws lines where others can’t—or won’t.
