# What fails in a small RAG system, and why

## Setup
25 Wikipedia articles on space missions and 56 questions: 32 single-fact, 8 near-duplicate, 8 multi-hop, 8 unanswerable. Embedder: granite-embedding-small-english-r2 with exact FAISS search. Answers: gpt-oss-120b (Groq). Judge: gemini-flash-lite-latest.

## Results
Retrieval was tested on 24 setups. Answers were fully evaluated on one: 256-token chunks, 12.5% overlap, top 5.

| chunk | overlap | k | hit@k | recall@k | MRR | faithfulness | correctness | abstain acc. (unans.) | false abstain |
|---|---|---|---|---|---|---|---|---|---|
| 256 | 0.125 | 5 | 0.85 (0.75–0.96) | 0.80 | 0.54 | 0.97 (0.92–1.00) | 0.88 (0.77–0.96) | 1.00 | 0.12 |

- A correct passage was in the top 5 for 41 of 48 answerable questions (0.85).
- All 8 unanswerable questions were correctly refused.
- No answer was graded incorrect when a correct passage had been retrieved. 4 of the 6 "NOT FOUND" failures were multi-hop questions.

Comparison on the same 43 questions (no unanswerable ones):

| chunk | overlap | k | hit@k | recall@k | MRR | faithfulness | correctness | abstain acc. (unans.) | false abstain |
|---|---|---|---|---|---|---|---|---|---|
| 256 | 0.125 | 5 | 0.86 (0.74–0.95) | 0.83 | 0.52 | 0.96 (0.91–1.00) | 0.91 (0.81–0.98) | – | 0.09 |
| 512 | 0.125 | 3 | 0.70 (0.56–0.81) | 0.66 | 0.46 | 0.98 (0.94–1.00) | 0.88 (0.79–0.98) | – | 0.09 |

**Main finding:** With 256-token chunks and top 5, the system answered 42 of 48 answerable questions, and all 42 were graded correct. The other 6 were all "NOT FOUND", so it failed by refusing, not by giving wrong answers. Retrieval hit rate was also a poor guide to correctness. On the shared 43 questions it dropped from 0.86 to 0.70 between the two setups, while correctness only moved from 0.91 to 0.88, well within the confidence intervals. Some questions were answered correctly without the labelled passage, as in failure 3 below.

## What failed and why
1. **One article took every slot (m03, m06, m07).** Asked whether Galileo or Juno reached Jupiter first, all 5 passages came from the Juno article. The question was embedded once, so nothing made the search cover both spacecraft. The model said NOT FOUND, which was right given what it saw.
2. **Right articles, wrong passage (m01).** For the time between Sputnik 1 and Vostok 1, both articles were retrieved, but not the Vostok 1 passage labelled as holding its launch date.
3. **A correct answer counted as a retrieval miss (s18).** Juno's arrival date was answered correctly, but the labelled passage was not retrieved. Two other retrieved passages state the date, so the hit rate understates retrieval here.
4. **Extra detail (s19).** Asked why Galileo was crashed into Jupiter, the model added that "Earth microbes" might have survived on the probe. The judge found no support for this, and I agree: it is plausible, but the text does not say it.

## Can the judge be trusted?
I labelled 20 judge verdicts (15 supported, 5 unsupported), with AI help on the first. Raw agreement was 0.75 and Cohen's kappa was 0.00, because I marked every claim as supported. I then reviewed the 5 disagreements with AI help, no longer blind to the judge's answers. The judge was right on 3, where the retrieved text didn't state a detail in the claim (for example, that Perseverance carried Ingenuity). It was too strict on 2, for example rejecting "walk on the Moon" when the text said "land on the Moon". With so few labels, this is weak evidence about how reliable the judge is.

## Limitations
- Groq's free daily token limit stopped the run at 99 of 280 planned answers, so I cannot say which chunk size gives the best answers.
- The 43-question comparison changes chunk size and top-k together, so it cannot separate their effects.
- The set is small, with one topic and only 8 multi-hop questions.

## AI tools used
Claude wrote the code, the test questions and most of this page. I ran the experiments, labelled the claims (with AI help on the first) and reviewed the failure cases with AI help.

## Next step
Split multi-hop questions into one search per entity, then measure whether multi-hop recall improves.