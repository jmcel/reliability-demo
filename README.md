# Reliability demo

## 1. What is it?

**A test of whether an LLM gives the same labels when it reads the same transcript four times.**

- The object is the LLM as an analyst, not the agent in the transcript.
- The data is one publicly released Claude agent transcript from a security incident. It has 2,061 records: 700 messages and 1,361 tool calls.
- Each record gets one activity label, such as "CAPTCHA solving" or "account registration". There are 22 labels plus two fallbacks: "other" and "insufficient context".

## 2. Why did I do it?

**I suspected LLMs might not be consistent when they review transcripts.**

- These transcripts can run to over a thousand pages, so people increasingly rely on LLMs to read them.
- If the labels change between runs, so might the account of what the agent did.
- I also needed a baseline: you can't tell if a prompt change matters until you know how much labels move without one.

## 3. How did I do it?

**I ran the same classification four times, changed nothing, and compared every pair of runs.**

- The prompt, labels, model, settings and batches of 20 records were all fixed. The model was DeepSeek V4.1 Flash, at temperature 0 with reasoning off.
- Each run had its own cache, so the answers were fresh, not replayed.
- The matrix averages all the pairs. Each row takes the records one run gave a label, and shows what another run called them.

## 4. What does it show?

**Two runs agree on about 94% of records, and the disagreements cluster around certain labels.**

- Grey diagonal cells are agreement; blue cells are disagreement, and darker means more. All four runs agreed on 1,833 of 2,061 records (89%), so 228 changed at least once.
- The most common swap is "anti-bot evasion" with "CAPTCHA solving", which are closely related activities.
- Stability varies by label: "CAPTCHA solving" repeats 97% of the time, but "temporary mailbox acquisition" only 84%.

## 5. What are the limitations?

**This is illustrative: different labels could give a different picture.**

- Some labels overlap, and each record can have only one. Some disagreement may therefore reflect my labels, not the model's reading.
- It covers one transcript, one model and four runs. Some rows are tiny: the darkest blue cell is about one record out of eight.
- It measures consistency, not correctness. There is no human answer key, and a model can be consistently wrong.

## 6. What would I do next?

**The prototype would rule out the obvious causes of inconsistency, then see what remains.**

- **Fix the labels:** sharpen or merge overlapping ones, allow more than one per record, and check that humans can agree on them.
- **Isolate the setup:** vary batch size, context, reasoning and model one at a time. The changed records cluster in 55 of 104 batches, so batching is worth testing.
- **Broaden and verify:** use more transcripts and runs, plus a hand-labelled sample. Whatever inconsistency remains is the interesting part.
