# Presentation Script: Simple Version

CS 5370 term project · A Small Transformer for the Vesta Ring Visitor Permit Office · Sanbaj Ansari, Manish Gautam, Suraj Pandey, Gaurav Rayamajhi

**How to use it:** read the "Say" text for each slide in your own natural voice. You don't need to memorise it word for word. The whole script takes about 11 minutes at a calm pace, plus about 2 minutes for the live demo, so it fits the 15-minute slot.

| Order | Presenter | Slides | Part | About |
|---|---|---|---|---|
| 1 | Sanbaj Ansari | 1–6 | Introduction and dataset | 3 min |
| 2 | Manish Gautam | 7–9 | Tokenizer and model | 2 min |
| 3 | Suraj Pandey | 10–14 | Training and results | 2.5 min |
| 4 | Gaurav Rayamajhi | 15–22 | Research and limitations | 3 min |
| 5 | Sanbaj Ansari | 23–24 | Live demo and summary | 2.5 min |

**Tips:** look at the audience, not the screen; point at the chart or table when the script mentions it; pause briefly when you hand over to the next speaker.

---

## Sanbaj Ansari: Introduction and dataset (slides 1–6)

### Slide 1 · Title

**Say:** Good morning, everyone. We are Sanbaj, Manish, Suraj and Gaurav. Our project is a small language model that we built from scratch. We made up a space-station office, created text about it, and trained a model to learn that text and answer questions about it. I'll start with the data, and then Manish, Suraj and Gaurav will each take one part.

### Slide 2 · Project overview

**Say:** Here is the whole project on one slide. First, we wrote 43 facts about our made-up office. Second, we turned those facts into 1,000 documents. Third, we built our own tokenizer and our own model. Fourth, we trained the model, which took about five minutes. Fifth, we fine-tuned it to answer questions. And last, we studied how it learns facts while it trains.

### Slide 3 · The Visitor Permit Office

**Say:** Our made-up place is Vesta Ring Station, a space station. We kept it small and picked just one office: the Visitor Permit Office. It sells the four permits in this table. Each one has its own price, time limit and card colour. One simple rule helped us a lot: every number belongs to only one fact. So if the model says "24 hours", we know it means the Day Pass.

### Slide 4 · Generating the corpus

**Say:** To get training text, we used AI to write 1,000 documents. A script decided what each document should be, like an email, a chat or a rule book, and which facts it should mention. Then every document was checked automatically: no made-up numbers, enough facts, and the right length. All 1,000 passed. That gives us about 240,000 tokens, and every fact appears in at least 84 documents.

### Slide 5 · One fact, many voices

**Say:** The assignment asked us to write the same facts in many different ways. Here is one fact, that a Transit Permit lasts 72 hours, written as a rule, a help-desk chat, a visitor guide and a forum post. Seeing the same fact in many styles is how a small model learns it.

### Slide 6 · Splits and evaluation sets

**Say:** We split the documents 80, 10, 10 into training, validation and test. To test what the model knows, we wrote two extra sets before training and never trained on them: 86 questions, where each fact is asked in two different ways, and 44 fill-in-the-blank sentences like "A Day Pass costs…". Now Manish will explain the tokenizer and the model.

---

## Manish Gautam: Tokenizer and model (slides 7–9)

### Slide 7 · Byte-level BPE tokenizer

**Say:** Thank you. A model can't read words; it reads numbers called tokens. We wrote our own tokenizer using byte-pair encoding. It starts with the 256 basic bytes, then keeps joining the most common pairs into bigger pieces, until we have 2,048 tokens. Why keep it so small? Every token needs its own row of numbers inside the model. With GPT-2's 50,000 tokens, that part alone would be three times bigger than our whole model.

### Slide 8 · Decoder-only Transformer

**Say:** This is our model. It is the same design as GPT, just much smaller. Each token becomes a vector, and we add its position. Then it goes through four blocks. Each block has attention, where each word looks at the words before it, and a small feed-forward network. At the end, the model gives a score to every token in the vocabulary, and the highest score is its guess for the next token. In total, it has 3.7 million parameters.

### Slide 9 · Causal multi-head attention

**Say:** Attention is the key part. Each word makes three vectors: a query, which is what it is looking for; a key, which is what it contains; and a value, which is what it passes on. We compare queries with keys to decide how much each word looks at the others. The most important rule is the mask: a word can only look at words before it, never after. So when the model predicts "40", it has only seen "A Day Pass costs". We run four of these heads at the same time. Now Suraj will talk about training.

---

## Suraj Pandey: Training and results (slides 10–14)

### Slide 10 · Pretraining

**Say:** Thank you. In pretraining, the model simply learns to guess the next token. We trained for 2,000 steps, about five minutes on a laptop GPU. This chart shows how we chose the model size. The bigger model, in orange, started memorising the training text, so its validation loss went back up. Our smaller model, in blue, kept improving, so we kept it. It ended with a perplexity of 8.3, which means it is usually choosing between about 8 likely tokens.

### Slide 11 · Pretrained model samples

**Say:** Here is what the model writes after pretraining. It sounds natural and stays on topic, and the first example is fully correct. The most common mistake is mixing up facts: we asked how long a Research Permit lasts, and it gave the price instead. Still, it completes 41 of our 44 fill-in-the-blank sentences correctly.

### Slide 12 · Fine-tuning for question answering

**Say:** Next, we taught it to answer questions. We used 237 question-and-answer pairs, written as "Question:" and then "Answer:". The trick is that the model is only graded on the answer part, not on the question. We also used a very small learning rate, because a big one made the model forget how to write.

### Slide 13 · Before and after fine-tuning

**Say:** Here are the results on the same 86 questions, before and after. Overall, it went from 43 to 64 percent correct. The big jump was on questions worded like the training questions: from 44 to 79 percent. On new wordings, it only went from 42 to 49 percent. The cost is that it forgot a little of its general writing.

### Slide 14 · What improved and what did not

**Say:** On the left is a win: before, it gave a random true fact; after, it tells you exactly where to buy the permit. On the right is a failure: asked about opening hours in new words, it saw "permit office" and gave the office's location instead. Now Gaurav will present our research question.

---

## Gaurav Rayamajhi: Research and limitations (slides 15–22)

### Slide 15 · Research question

**Say:** Thank you. Our research question is: how does the model learn facts during training, and what does fine-tuning add? We saved the model every 100 steps, 21 copies in total, and tested every copy on the same questions.

### Slide 16 · Method

**Say:** For each fact, we found the point in training where the model gets it right and stays right. We call that the learned step; in this example, it is step 1,100. Then we compared it with two things in the training text: how often the fact is mentioned, and how clearly the two words just before the answer point to it. For example, "Pass costs" is followed by "40" almost every time.

### Slide 17 · Finding 1: When facts are stored

**Say:** Finding one: the model learns facts early. By step 400 out of 2,000, it already gets 86 percent of the facts right. After that, the loss keeps going down, but the model is not learning new facts. It is just getting better at writing style.

### Slide 18 · Finding 2: What sets the order

**Say:** Finding two: what decides which facts are learned first? Not how often a fact is mentioned. What matters is whether the words right before the answer point clearly to it. A fact like "reported within 12 hours" is learned very early. Permit prices come later, because "Permit costs" can be followed by several different prices.

### Slide 19 · Finding 3: Word order

**Say:** Finding three: the model only learns facts in the order they are written. Three facts were never learned, and all three were asked backwards. The text says "Station Security carries out random checks", but the test asked "random checks are carried out by…". Big language models have the same problem; it is called the reversal curse.

### Slide 20 · Finding 4: Answering vs storing

**Say:** Finding four: knowing a fact is not the same as answering a question about it. For 22 facts, the model could finish the sentence but could not answer the question. Its answers also kept changing from one saved copy to the next.

### Slide 21 · Finding 5: What fine-tuning changes

**Say:** Finding five: fine-tuning mostly helps the model use what it already knows. It added 31 points on familiar questions. And it worked best on facts the model had already learned in pretraining: 78 percent correct, compared with 43 percent for facts it had never got right.

### Slide 22 · Limitations and future work

**Say:** Our project has some limits: small test sets, only one training run, and simple keyword scoring. Next time, we would test every fact in both directions, and mix normal text into fine-tuning so the model forgets less. Now Sanbaj will show the model running.

---

## Sanbaj Ansari: Live demo and summary (slides 23–24)

### Slide 23 · Running the model (live demo)

**Say:** Thank you. Everything needed to run the model is saved with it, so it runs without retraining, and when we re-ran everything we got exactly the same results. Let me show you. First, the pretrained model continues "A Day Pass costs". It says "40 credits", which is right. Now the fine-tuned model. I'll ask it a question it has never seen: "I have a two-day layover between ships. Which permit should I get?" It answers with the Transit Permit, which is correct.

**Type these in the terminal** (in the project folder):

```
python scripts/generate.py --ckpt checkpoints/pretrain --prompt "A Day Pass costs" --temperature 0
python scripts/generate.py --ckpt checkpoints/sft --qa --prompt "I have a two-day layover between ships. Which permit should I get?"
```

**Expected output:** first "… 40 credits. It is valid for 24 hours and costs 40 credits.", then "A Transit Permit is for travellers changing ships and is limited to the docks and the Concourse."

**Backup question** if something goes wrong: "My application was rejected. What can I do?" → "You can appeal, a rejected application must be appealed within 7 days." Run both commands once before class: the first run loads slowly.

### Slide 24 · Summary

**Say:** To sum up: we built a small GPT-style model from scratch, and after five minutes of training it completes 41 of our 44 fact sentences. It learns facts early, in the order the text makes them easy to predict, and only in the direction they are written. And fine-tuning mostly helps it use what it already knows. Thank you. We are happy to take your questions.

---

## Q&A round: likely questions and simple answers

Anyone can answer any question; the name in brackets is who should usually take it. Keep answers short: one or two sentences, then stop.

### About the data (Sanbaj)

- **Why did you make up an organisation instead of using real data?** So we know exactly what the model should know. Every fact comes only from our text, so we can check every answer automatically.
- **Why only one office and 43 facts?** The assignment says a small model learns best from a few facts repeated many times, not from lots of different facts.
- **Who wrote the 1,000 documents?** AI wrote them (Claude Sonnet, inside Claude Code), following our plan. Every document was checked automatically, and we disclose this in our AI use statement.
- **How do you know the AI didn't invent facts?** A checker rejects any number that is not in our 43 facts. The final corpus has none.
- **Isn't 240,000 tokens very small?** Yes, on purpose. Every fact still appears in at least 84 documents, which is enough repetition for a small model.
- **Could the model just memorise the test questions?** No. We wrote the test questions before training and never trained on them, and we checked that none of them copies a training question.

### About the tokenizer and model (Manish)

- **Did you use a pretrained model or a library like Hugging Face?** No. We wrote the tokenizer and the model ourselves using basic PyTorch operations, and trained from random weights.
- **What is a token?** A small piece of text, like a word or part of a word. The model reads and writes tokens, not letters.
- **Why 2,048 tokens and not 50,000 like GPT-2?** Each token needs its own row of numbers in the model. 50,000 tokens would make that part three times bigger than our whole model, and most of those tokens never appear in our text.
- **What does attention do, in simple words?** It lets each word look back at earlier words and decide which ones matter for predicting the next word.
- **Why can a word only look backwards?** Because the model's job is to predict the next word. If it could look ahead, it would just copy the answer.
- **Why four heads?** Each head can focus on something different, for example one on the permit name and one on the nearest number.
- **Why divide by the square root of 64?** It keeps the attention scores from getting too large, which keeps training stable.
- **How many parameters, and where are they?** 3.7 million. More than half are in the feed-forward layers.

### About training and results (Suraj)

- **How long did training take?** About five minutes of pretraining and one minute of fine-tuning on a laptop GPU.
- **What is perplexity?** A measure of how unsure the model is. Ours is 8.3, so on average it is choosing between about 8 likely next tokens.
- **Why not use the bigger model?** It memorised the training text and did worse on new text. With this little data, the smaller model works better.
- **Is your model overfitting?** A little. Training loss is lower than validation loss, so we use dropout and keep the checkpoint with the best validation loss.
- **What does "graded only on the answer" mean?** During fine-tuning, the question part is ignored when computing the loss, so the model learns to answer, not to write questions.
- **Why did new wordings improve so little?** We only had 237 training questions, so the model learned familiar question patterns. With new words, it often picks the wrong fact.
- **What is catastrophic forgetting?** When learning a new task makes the model worse at its old one. Ours forgot a little: its text perplexity went from 8.3 to 11.1.
- **How do you score an answer as right?** Each question has key words that must appear in the answer, for example "72 hours". We also report word overlap with the correct answer, because key words alone are a bit generous.

### About the research (Gaurav)

- **What was your research question again?** How the model learns facts during training, and what fine-tuning adds. We tested 21 saved copies of the model.
- **Why didn't frequency matter?** We balanced the data on purpose, so most facts appear a similar number of times. In more uneven data, frequency would probably matter.
- **What is the reversal curse?** If a model learns "A leads to B", it does not automatically learn "B leads back to A". Our model learned "Security carries out checks" but not "checks are carried out by Security".
- **How sure are you about these findings?** They come from one training run and small test sets, so they are suggestive, not final. We say this in our limitations.
- **What would you do next?** Test every fact in both directions, include reversed sentences in training, and run several training runs.

### General (team lead or anyone)

- **What was the hardest part?** Getting the model to answer new wordings, and choosing a fine-tuning learning rate that didn't make it forget.
- **How did you use AI tools?** Claude Code wrote most of the code and the test data and helped draft the report. AI also wrote the documents. We planned the project, checked the results and can explain every part, and we disclose all of it in our AI use statement.
- **Can we run your model ourselves?** Yes. The checkpoints include everything needed, and one command runs it on a normal laptop CPU in a few seconds.
- **What happens if you ask it something outside the topic, like "What is the capital of France?"** It answers with a fact about the permit office, because that is all it knows.
- **If you could change one thing, what would it be?** Write each fact in both word orders, so the model can answer questions from either direction.

### If you don't know an answer

Say: "That's a good question. We didn't test that directly, but our best guess is …" or hand it to a teammate: "Gaurav worked on that part; Gaurav?"
