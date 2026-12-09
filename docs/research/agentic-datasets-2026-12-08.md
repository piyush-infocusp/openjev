# Agentic decision datasets (survey 2026-12-08, for data-v3 / sft-d3-01)

"V" = HF id confirmed via huggingface.co/api; "unV" = not confirmed.

## Top 8 shortlist
1. nvidia/When2Call (V, CC-BY-4.0): call / ask / cannot. Use BFCL-style test rows; no value-deletion cf rows (#25).
2. gorilla-llm/Berkeley-Function-Calling-Leaderboard (V, Apache-2.0): multi-turn, irrelevance, missing-param.
3. Salesforce/APIGen-MT-5k (V, **CC-BY-NC**): per-turn tool vs respond (tau-bench style). Eval: sierra-research/tau-bench, tau2-bench (GitHub).
4. SWE-bench/SWE-smith-trajectories (V, MIT) + nebius/SWE-agent-trajectories (V, CC-BY-4.0, filter target=True): coding-agent step choice.
5. Salesforce/xlam-function-calling-60k (V, CC-BY-4.0) + MadeAgents/xlam-irrelevance-7.5k (V): tool routing + "none".
6. EmbodiedBench/EB-ALFRED (V, Apache-2.0): next high-level robot skill from fixed list. Alt: InternRobotics/RoboInter-VQA (license unknown).
7. osunlp/Multimodal-Mind2Web (V, OpenRAIL) or OpenGVLab/GUI-Odyssey (V, CC-BY-4.0): GUI element / action choice.
8. withmartian/routerbench (V, no license tag), lmarena-ai/arena-human-preference-55k (V, Apache-2.0), routellm/gpt4_dataset (V, Apache-2.0): LLM routing.

## Others found
ToolACE (Team-ACE/ToolACE, in use), internlm/Agent-FLAN, xingyaoww/code-act, nvidia/Nemotron-SWE-v1, nvidia/Nemotron-Terminal-Corpus, SWE-Gym/OpenHands-Sampled-Trajectories,
McGill-NLP/WebLINX (CC-BY-NC-SA), smolagents/android-control, xlangai/AgentTrek, NESTFUL (IBM, unV), ToolBench (unV), Seal-Tools (unV), ALFRED (GitHub), RoboVQA (unV), SPROUT (unV).

## Gaps
- No public multi-agent handoff / intent-routing set: synthesise by grouping tools into agent domains, or use tau-bench domains.
- Non-commercial: APIGen-MT-5k, WebLINX. No license tag: RouterBench, SWE-Gym OpenHands, AgentTrek, android-control mirror, RoboInter-VQA.

## Weak real-life sources in sft-d2-02 (val, step 3000)
When2Call held-out 0.59 (call recall 0.17; in-domain val 0.98), sponsor-segment 0.24 (n=138), citation 0.44 (n=39), finqa 0.49, prm800k 0.53,
customer-support-tickets 0.57 (n=80), context-retention 0.71 (n=126). Agent tasks with 1-4 val rows (robot skill, browser action, tool-call routing,
runtime verification): 0-0.5, data starved. Chess/poker out of scope (#29).
Toxicity severity (0.23, n=26) IS a target (user, 2026-12-08): ordinal score task, use the lam-emd loss + more data.
Logs: build/repro/sft-d2-02/logs/.
