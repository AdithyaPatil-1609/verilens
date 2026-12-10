# Five labelled samples from Fakeddit

These are real rows from the training set, copied out of
`train/data/fakeddit_images/`. Every one is labelled OUT_OF_CONTEXT by a
human annotator in the original dataset.

Upload any of them at localhost:8000 and VeriLens will show the card
"This photo is in our labelled dataset" - because the whole corpus is
stored in Neo4j under each image's perceptual hash, so it recognises them.

| file | caption in the dataset | label | Fakeddit sub-type |
|---|---|---|---|
| `1_be582r.jpg` | "the writing of the united states constitution" | OUT_OF_CONTEXT | misleading content |
| `2_7h1sy7.jpg` | "mitch mcconnell and a lobbyist collaborating on tax reform legislation" | OUT_OF_CONTEXT | misleading content |
| `3_cpvjh3.jpg` | "a peaceful protester loses an eye to police brutality hong kong" | OUT_OF_CONTEXT | misleading content |
| `4_8h9ndd.jpg` | "john hurt on the set of spaceballs" | OUT_OF_CONTEXT | misleading content |
| `5_7wefwn.jpg` | "found this happy little guy while touring the coliseum" | OUT_OF_CONTEXT | misleading content |

Source: Nakamura, K., Levy, S. and Wang, W.Y., "r/Fakeddit: A New Multimodal
Benchmark Dataset for Fine-grained Fake News Detection", LREC 2020, pp. 6149-6157.
